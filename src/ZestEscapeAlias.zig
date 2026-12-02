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

const SplitStep = struct {
    call_inst: Air.Inst.Index,
    side: u1,
    epoch: u64 = 0,
};

const SplitPair = struct {
    left: []const Place,
    right: []const Place,
    is_mut: bool,
};

const FieldPath = struct {
    path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    len: u8 = 0,
};

const StoredPlace = struct {
    field_path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    field_len: u8 = 0,
    place: Place,
};

const StoredSplitPair = struct {
    field_path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    field_len: u8 = 0,
    pair: SplitPair,
};

const Place = struct {
    root: PlaceRoot,
    field_path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    field_len: u8 = 0,
    field_truncated: bool = false,
    outer_ranges: [8]SliceRange = @splat(.{ .start = null, .end = null }),
    outer_len: u8 = 0,
    slice_range: ?SliceRange = null,
    range_unanchored: bool = false,
    last_range_is_elem_subarray: bool = false,
    splits: [4]SplitStep = @splat(.{ .call_inst = @enumFromInt(0), .side = 0, .epoch = 0 }),
    split_len: u8 = 0,
    is_container_slice: bool = false,
    pending_elem_offset: ?u64 = null,
    has_pending_offset: bool = false,

    fn pushOuterRange(self: Place, r: SliceRange) Place {
        var next = self;
        if (next.outer_len < next.outer_ranges.len) {
            next.outer_ranges[next.outer_len] = r;
            next.outer_len += 1;
        } else {
            next.range_unanchored = true;
        }
        return next;
    }

    fn promoteSliceRange(self: Place) Place {
        var next = self;
        var overflowed = false;
        if (next.slice_range) |sr| {
            overflowed = next.outer_len >= next.outer_ranges.len;
            next = next.pushOuterRange(sr);
            next.slice_range = null;
        } else if (next.range_unanchored) {
            overflowed = next.outer_len >= next.outer_ranges.len;
            next = next.pushOuterRange(.{ .start = null, .end = null });
        }
        if (!overflowed) {
            next.range_unanchored = false;
        }
        next.last_range_is_elem_subarray = false;
        return next;
    }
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
    stored_field_path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    stored_field_len: u8 = 0,
    is_opaque_composite: bool = false,
    is_two_phase: bool = false,
    is_mal_alias: bool = false,
    spill_origin_inst: ?Air.Inst.Index = null,
};

const AllocState = struct {
    escape_provs: []const EscapeSource = &.{},
    stored_places: []const Place = &.{},
    stored_field_places: []const StoredPlace = &.{},
    stored_opaque_field_places: []const Place = &.{},
    stored_split_pairs: []const StoredSplitPair = &.{},
    stored_borrows: []const Borrow = &.{},
    out_slice_paths: []const FieldPath = &.{},
    arg_target: bool = false,
    global_target: ?InternPool.Nav.Index = null,
    spill_src_alloc: ?u32 = null,
    spill_parent_insts: []const Air.Inst.Index = &.{},
    is_out_slice: bool = false,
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
    cur_body: []const Air.Inst.Index = &.{},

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
    inst_places: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Place) = .empty,
    inst_opaque_field_places: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Place) = .empty,
    inst_split_pair: std.AutoHashMapUnmanaged(Air.Inst.Index, SplitPair) = .empty,
    inst_nested_split_pairs: std.AutoHashMapUnmanaged(Air.Inst.Index, []const StoredSplitPair) = .empty,
    inst_field_borrows: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Borrow) = .empty,
    inst_out_slice_paths: std.AutoHashMapUnmanaged(Air.Inst.Index, []const FieldPath) = .empty,
    inst_arg_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    inst_global_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, InternPool.Nav.Index) = .empty,
    inst_borrow_parent: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index) = .empty,
    inst_spill_parents: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Air.Inst.Index) = .empty,
    inst_alloc_borrow_src: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    inst_agg_elems: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Air.Inst.Ref) = .empty,
    dbg_val_named_insts: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    readonly_mal_insts: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,

    // Block/loop join state for flow-sensitive escape & borrow propagation
    block_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, ?AnalysisState) = .empty,
    block_res_escape: std.AutoHashMapUnmanaged(Air.Inst.Index, []const EscapeSource) = .empty,
    block_res_places: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Place) = .empty,
    block_res_opaque_field_places: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Place) = .empty,
    block_res_split_pair: std.AutoHashMapUnmanaged(Air.Inst.Index, ?SplitPair) = .empty,
    block_res_nested_split_pairs: std.AutoHashMapUnmanaged(Air.Inst.Index, []const StoredSplitPair) = .empty,
    block_res_field_borrows: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Borrow) = .empty,
    block_res_out_slice_paths: std.AutoHashMapUnmanaged(Air.Inst.Index, []const FieldPath) = .empty,
    block_res_borrow_parent: std.AutoHashMapUnmanaged(Air.Inst.Index, ?Air.Inst.Index) = .empty,
    block_res_arg_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    block_res_global_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, ?InternPool.Nav.Index) = .empty,
    block_res_agg_elems: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Air.Inst.Ref) = .empty,
    block_res_has_borrow: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    loop_repeats: std.AutoHashMapUnmanaged(Air.Inst.Index, ?AnalysisState) = .empty,
    cur_split_epoch: u64 = 0,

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
                sb.place.field_len != 0 or
                sb.place.slice_range != null or
                sb.place.range_unanchored or
                sb.place.outer_len != 0 or
                sb.place.split_len != 0 or
                sb.stored_field_len != 0 or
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
        while (depth < 8) : (depth += 1) {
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

    /// Returns true when a mutable intermediate pointer/slice flows along a pure single-use
    /// derivation chain directly into a non-many immutable pointer/slice (`*const`/`[]const`)
    /// whose pointee cannot contain mutable pointers or slices.
    fn isImmediateReadOnlyCoercionChain(self: *const Checker, inst: Air.Inst.Index, cur_pos: u32) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur = inst;
        var pos = cur_pos;
        var depth: usize = 0;
        while (depth < 12) : (depth += 1) {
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
        while (depth < 8) : (depth += 1) {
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

    fn activateTwoPhaseChain(self: *const Checker, state: *AnalysisState, ref: Air.Inst.Ref) void {
        var cur_inst = ref.toIndex();
        var depth: u8 = 0;
        while (cur_inst) |ci| : (depth += 1) {
            if (depth >= 16) break;
            for (state.borrows.items) |*b| {
                if (b.is_two_phase and b.def_inst == ci) {
                    b.is_two_phase = false;
                }
            }
            cur_inst = self.inst_borrow_parent.get(ci);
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

    fn isPoisonOrNone(ty: Type) bool {
        const raw = ty.toIntern();
        return raw == .none or raw == .generic_poison_type or raw == .undef;
    }

    fn isStructNamed(ty: Type, zcu: *const Zcu, suffix: []const u8) bool {
        if (isPoisonOrNone(ty)) return false;
        const ip = &zcu.intern_pool;
        if (ip.indexToKey(ty.toIntern()) != .struct_type) return false;
        const fqn = ip.loadStructType(ty.toIntern()).fqn.toSlice(ip);
        return std.mem.eql(u8, fqn, suffix) or
            (fqn.len > suffix.len and fqn[fqn.len - suffix.len - 1] == '.' and std.mem.endsWith(u8, fqn, suffix));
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

    fn isStdModNav(zcu: *Zcu, nav: InternPool.Nav.Index) bool {
        const file_idx = zcu.navFileScopeIndex(nav);
        return zcu.fileByIndex(file_idx).mod == zcu.std_mod;
    }

    fn isStdZestStructType(ty: Type, zcu: *Zcu, prefix: []const u8) bool {
        const u = unwrapOptAndErr(ty, zcu);
        if (isPoisonOrNone(u)) return false;
        const ip = &zcu.intern_pool;
        if (ip.indexToKey(u.toIntern()) != .struct_type) return false;
        const ns = u.getNamespace(zcu).unwrap() orelse return false;
        const file = zcu.namespacePtr(ns).fileScope(zcu);
        if (file.mod != zcu.std_mod) return false;
        const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
        return fqnMatchesPrefix(fqn, prefix);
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

    fn isStdThreadType(ty: Type, zcu: *Zcu) bool {
        if (!isStructNamed(ty, zcu, "Thread")) return false;
        const ns = ty.getNamespace(zcu).unwrap() orelse return false;
        return zcu.namespacePtr(ns).fileScope(zcu).mod == zcu.std_mod;
    }

    fn unwrapOptAndErr(ty: Type, zcu: *const Zcu) Type {
        var cur = ty;
        while (!isPoisonOrNone(cur)) {
            switch (cur.zigTypeTag(zcu)) {
                .optional => cur = cur.optionalChild(zcu),
                .error_union => cur = cur.errorUnionPayload(zcu),
                else => return cur,
            }
        }
        return cur;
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
        if (isPoisonOrNone(ty)) return false;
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

    fn typeCanContainMutablePtrOrSlice(ty: Type, zcu: *const Zcu) bool {
        return typeCanContainMutablePtrOrSliceDepth(ty, zcu, 0);
    }

    fn typeCanContainMutablePtrOrSliceDepth(ty: Type, zcu: *const Zcu, depth: u8) bool {
        if (isPoisonOrNone(ty)) return false;
        if (depth >= 8) return true;
        return switch (ty.zigTypeTag(zcu)) {
            .pointer => {
                const child = ty.childType(zcu);
                if (child.zigTypeTag(zcu) == .@"fn") return false;
                if (ty.ptrIsMutable(zcu)) return true;
                return typeCanContainMutablePtrOrSliceDepth(child, zcu, depth + 1);
            },
            .optional => typeCanContainMutablePtrOrSliceDepth(ty.optionalChild(zcu), zcu, depth + 1),
            .error_union => typeCanContainMutablePtrOrSliceDepth(ty.errorUnionPayload(zcu), zcu, depth + 1),
            .array, .vector => typeCanContainMutablePtrOrSliceDepth(ty.childType(zcu), zcu, depth + 1),
            .@"struct" => {
                if (ty.isTuple(zcu)) {
                    const tuple = zcu.intern_pool.indexToKey(ty.toIntern()).tuple_type;
                    for (tuple.types.get(&zcu.intern_pool)) |fty_ip| {
                        if (typeCanContainMutablePtrOrSliceDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                    }
                    return false;
                }
                const n = ty.structFieldCount(zcu);
                for (0..n) |i| {
                    if (typeCanContainMutablePtrOrSliceDepth(ty.fieldType(i, zcu), zcu, depth + 1)) return true;
                }
                return false;
            },
            .@"union" => {
                const union_obj = zcu.intern_pool.loadUnionType(ty.toIntern());
                for (union_obj.field_types.get(&zcu.intern_pool)) |fty_ip| {
                    if (typeCanContainMutablePtrOrSliceDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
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
                    if (p.last_range_is_elem_subarray) {
                        p = p.promoteSliceRange();
                    }
                    const elem_ty: Type = .fromInterned(ip.typeOf(ip_idx));
                    const u_elem = unwrapOptAndErr(elem_ty, zcu);
                    const is_subarray = isTypedPtrOrSlice(elem_ty, zcu) and
                        u_elem.childType(zcu).zigTypeTag(zcu) == .array;
                    p.slice_range = .{ .start = e.index, .end = e.index +| 1 };
                    p.last_range_is_elem_subarray = is_subarray;
                    return p;
                },
                .eu_payload => |base| return ipPtrToPlace(zcu, base, depth + 1),
                .opt_payload => |base| return ipPtrToPlace(zcu, base, depth + 1),
                else => return null,
            },
            .slice => |sl| {
                var p = ipPtrToPlace(zcu, sl.ptr, depth + 1) orelse return null;
                if (p.last_range_is_elem_subarray) {
                    p = p.promoteSliceRange();
                }
                const len_c = getConstU64(zcu, .fromIntern(sl.len));
                const s: u64 = if (p.slice_range) |sr| (sr.start orelse 0) else 0;
                p.slice_range = .{
                    .start = s,
                    .end = if (len_c) |l| s +| l else null,
                };
                p.last_range_is_elem_subarray = false;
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

    fn mergeEscapeLists(self: *const Checker, a: []const EscapeSource, b: []const EscapeSource) Allocator.Error![]const EscapeSource {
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

    fn fieldPathEql(a: [8]u32, alen: u8, b: [8]u32, blen: u8) bool {
        if (alen != blen) return false;
        for (0..alen) |i| {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    fn fieldPathHasPrefix(prefix: [8]u32, plen: u8, full: [8]u32, flen: u8) bool {
        if (plen > flen) return false;
        for (0..plen) |i| {
            if (prefix[i] != full[i]) return false;
        }
        return true;
    }

    fn placeEql(a: Place, b: Place) bool {
        if (!rootsEqual(a.root, b.root)) return false;
        if (!fieldPathEql(a.field_path, a.field_len, b.field_path, b.field_len)) return false;
        if (a.outer_len != b.outer_len) return false;
        for (0..a.outer_len) |i| {
            if (!std.meta.eql(a.outer_ranges[i], b.outer_ranges[i])) return false;
        }
        if (a.split_len != b.split_len) return false;
        for (0..a.split_len) |i| {
            if (a.splits[i].call_inst != b.splits[i].call_inst or
                a.splits[i].epoch != b.splits[i].epoch or
                a.splits[i].side != b.splits[i].side) return false;
        }
        if (a.range_unanchored != b.range_unanchored) return false;
        return std.meta.eql(a.slice_range, b.slice_range);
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

    fn mergeSplitPairs(self: *const Checker, a: ?SplitPair, b: ?SplitPair) Allocator.Error!?SplitPair {
        const av = a orelse return b;
        const bv = b orelse return a;
        return .{
            .left = try self.mergePlaceLists(av.left, bv.left),
            .right = try self.mergePlaceLists(av.right, bv.right),
            .is_mut = av.is_mut or bv.is_mut,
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
                if (fieldPathEql(ex.field_path, ex.field_len, sb.field_path, sb.field_len)) {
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

    fn aggTypeArity(self: *const Checker, ty: Type, fallback: usize) usize {
        const u = unwrapOptAndErr(ty, self.zcu);
        if (isPoisonOrNone(u)) return fallback;
        return switch (u.zigTypeTag(self.zcu)) {
            .@"struct" => u.structFieldCount(self.zcu),
            .array, .vector => @intCast(u.arrayLen(self.zcu)),
            .@"union" => 1,
            else => fallback,
        };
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

    fn borrowSameKey(a: Borrow, b: Borrow) bool {
        if (a.def_inst != b.def_inst or a.is_mut != b.is_mut or a.is_slice != b.is_slice or
            a.scope_inst != b.scope_inst or a.is_opaque_composite != b.is_opaque_composite or
            a.is_two_phase != b.is_two_phase or a.is_mal_alias != b.is_mal_alias or
            a.spill_origin_inst != b.spill_origin_inst) return false;
        if (!fieldPathEql(a.stored_field_path, a.stored_field_len, b.stored_field_path, b.stored_field_len)) return false;
        return placeEql(a.place, b.place);
    }

    fn mergeStoredFieldPlaces(self: *const Checker, a: []const StoredPlace, b: []const StoredPlace) Allocator.Error![]const StoredPlace {
        if (b.len == 0) return a;
        if (a.len == 0) return try self.arena.dupe(StoredPlace, b);
        var list: std.ArrayList(StoredPlace) = .empty;
        try list.appendSlice(self.arena, a);
        for (b) |item| {
            var found = false;
            for (list.items) |ex| {
                if (fieldPathEql(ex.field_path, ex.field_len, item.field_path, item.field_len) and
                    placeEql(ex.place, item.place))
                {
                    found = true;
                    break;
                }
            }
            if (!found) try list.append(self.arena, item);
        }
        return list.items;
    }

    fn mergeOutSlicePaths(self: *const Checker, a: []const FieldPath, b: []const FieldPath) Allocator.Error![]const FieldPath {
        if (b.len == 0) return a;
        if (a.len == 0) return try self.arena.dupe(FieldPath, b);
        var list: std.ArrayList(FieldPath) = .empty;
        try list.appendSlice(self.arena, a);
        for (b) |item| {
            var found = false;
            for (list.items) |ex| {
                if (fieldPathEql(ex.path, ex.len, item.path, item.len)) {
                    found = true;
                    break;
                }
            }
            if (!found) try list.append(self.arena, item);
        }
        return list.items;
    }

    fn mergeBorrowLists(self: *Checker, a: []const Borrow, b: []const Borrow) Allocator.Error![]const Borrow {
        if (b.len == 0) return a;
        if (a.len == 0) return try self.arena.dupe(Borrow, b);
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
            const prev_plen = d.stored_places.len;
            d.stored_places = try self.mergePlaceLists(d.stored_places, s.stored_places);
            if (d.stored_places.len != prev_plen) changed = true;

            const prev_fplen = d.stored_field_places.len;
            d.stored_field_places = try self.mergeStoredFieldPlaces(d.stored_field_places, s.stored_field_places);
            if (d.stored_field_places.len != prev_fplen) changed = true;

            const prev_oplen = d.stored_opaque_field_places.len;
            d.stored_opaque_field_places = try self.mergePlaceLists(d.stored_opaque_field_places, s.stored_opaque_field_places);
            if (d.stored_opaque_field_places.len != prev_oplen) changed = true;

            const m_ssp = try self.mergeStoredSplitPairs(d.stored_split_pairs, s.stored_split_pairs);
            if (m_ssp.changed) changed = true;
            d.stored_split_pairs = m_ssp.items;

            const prev_oslen = d.out_slice_paths.len;
            d.out_slice_paths = try self.mergeOutSlicePaths(d.out_slice_paths, s.out_slice_paths);
            if (d.out_slice_paths.len != prev_oslen) changed = true;

            if (d.spill_src_alloc == null and s.spill_src_alloc != null) {
                d.spill_src_alloc = s.spill_src_alloc;
                changed = true;
            }
            if (s.spill_parent_insts.len > 0) {
                var merged_sp: std.ArrayList(Air.Inst.Index) = .empty;
                try merged_sp.appendSlice(self.arena, d.spill_parent_insts);
                var sp_added = false;
                for (s.spill_parent_insts) |sp| {
                    var seen = false;
                    for (merged_sp.items) |ex| {
                        if (ex == sp) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen and merged_sp.items.len < 8) {
                        try merged_sp.append(self.arena, sp);
                        sp_added = true;
                    }
                }
                if (sp_added) {
                    d.spill_parent_insts = merged_sp.items;
                    changed = true;
                }
            }
            if (s.is_out_slice and !d.is_out_slice) {
                d.is_out_slice = true;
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

    fn getOpaqueFieldPlaces(self: *const Checker, ref: Air.Inst.Ref) []const Place {
        const inst = ref.toIndex() orelse return &.{};
        return self.inst_opaque_field_places.get(inst) orelse &.{};
    }

    fn isUnadornedOwnedCallBuf(p: Place) bool {
        return p.root == .call_buf and p.field_len == 0 and p.slice_range == null and !p.range_unanchored and p.outer_len == 0 and p.split_len == 0;
    }

    fn stripUnadornedCallBufs(self: *const Checker, ps: []const Place) Allocator.Error![]const Place {
        var has_call_buf = false;
        for (ps) |p| {
            if (isUnadornedOwnedCallBuf(p)) {
                has_call_buf = true;
                break;
            }
        }
        if (!has_call_buf) return ps;
        var out: std.ArrayList(Place) = .empty;
        for (ps) |p| {
            if (!isUnadornedOwnedCallBuf(p)) {
                try out.append(self.arena, p);
            }
        }
        return out.items;
    }

    fn appendMalAliasBorrows(
        self: *Checker,
        state: *AnalysisState,
        aidx: u32,
        parent_inst: ?Air.Inst.Index,
        field_path: [8]u32,
        field_len: u8,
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
                .stored_field_path = field_path,
                .stored_field_len = field_len,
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
        if (depth >= 16 or isPoisonOrNone(ty)) return false;
        const u = unwrapOptAndErr(ty, zcu);
        if (isPoisonOrNone(u)) return false;
        if (isMultiArrayListStruct(u, zcu)) return true;
        return switch (u.zigTypeTag(zcu)) {
            .array => typeContainsMultiArrayListDepth(u.childType(zcu), zcu, depth + 1),
            .@"struct" => {
                if (u.isTuple(zcu)) {
                    const ip = &zcu.intern_pool;
                    const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                    for (tuple.types.get(ip)) |fty_ip| {
                        if (typeContainsMultiArrayListDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                    }
                    return false;
                }
                const n = u.structFieldCount(zcu);
                for (0..n) |i| {
                    if (typeContainsMultiArrayListDepth(u.fieldType(i, zcu), zcu, depth + 1)) return true;
                }
                return false;
            },
            else => false,
        };
    }

    fn appendFieldIndexToPlace(raw_p: Place, field_idx: u32) Place {
        var p = if (raw_p.slice_range != null or raw_p.range_unanchored)
            raw_p.promoteSliceRange()
        else
            raw_p;
        if (p.field_len < p.field_path.len) {
            p.field_path[p.field_len] = field_idx;
            p.field_len += 1;
        } else {
            p.field_truncated = true;
        }
        return p;
    }

    fn appendRangeToPlace(raw_p: Place, range: SliceRange) Place {
        var p = raw_p;
        if (p.slice_range != null or p.range_unanchored) {
            p = p.promoteSliceRange();
        }
        p.slice_range = range;
        p.last_range_is_elem_subarray = true;
        return p;
    }

    fn collectMultiArrayListAliasBorrows(
        self: *const Checker,
        ty: Type,
        cur_place: Place,
        sb_path: [8]u32,
        sb_len: u8,
        parent_inst: ?Air.Inst.Index,
        out: *std.ArrayList(Borrow),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 8 or isPoisonOrNone(ty)) return;
        const u = unwrapOptAndErr(ty, self.zcu);
        if (isPoisonOrNone(u)) return;
        if (isMultiArrayListStruct(u, self.zcu)) {
            try out.append(self.arena, .{
                .def_inst = null,
                .parent_inst = parent_inst,
                .place = cur_place,
                .is_mut = true,
                .is_slice = false,
                .scope_inst = null,
                .has_been_used = true,
                .loc = self.currentLoc(),
                .stored_field_path = sb_path,
                .stored_field_len = sb_len,
                .is_opaque_composite = true,
                .is_mal_alias = true,
            });
            return;
        }
        if (sb_len >= sb_path.len) return;
        switch (u.zigTypeTag(self.zcu)) {
            .array => {
                const len = u.arrayLen(self.zcu);
                const child = u.childType(self.zcu);
                if (!typeContainsMultiArrayListDepth(child, self.zcu, depth + 1)) return;
                if (len <= 8) {
                    for (0..@intCast(len)) |idx| {
                        var next_path = sb_path;
                        next_path[sb_len] = @intCast(idx);
                        const next_place = appendRangeToPlace(cur_place, .{ .start = @intCast(idx), .end = @intCast(idx + 1) });
                        try self.collectMultiArrayListAliasBorrows(child, next_place, next_path, sb_len + 1, parent_inst, out, depth + 1);
                    }
                } else {
                    const next_place = appendRangeToPlace(cur_place, .{ .start = null, .end = null });
                    try out.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = parent_inst,
                        .place = next_place,
                        .is_mut = true,
                        .is_slice = false,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_field_path = sb_path,
                        .stored_field_len = sb_len,
                        .is_opaque_composite = true,
                        .is_mal_alias = true,
                    });
                }
            },
            .@"struct" => {
                if (u.isTuple(self.zcu)) {
                    const ip = &self.zcu.intern_pool;
                    const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                    for (tuple.types.get(ip), 0..) |fty_ip, fi| {
                        const fty: Type = .fromInterned(fty_ip);
                        if (!typeContainsMultiArrayListDepth(fty, self.zcu, depth + 1)) continue;
                        var next_path = sb_path;
                        next_path[sb_len] = @intCast(fi);
                        const next_place = appendFieldIndexToPlace(cur_place, @intCast(fi));
                        try self.collectMultiArrayListAliasBorrows(fty, next_place, next_path, sb_len + 1, parent_inst, out, depth + 1);
                    }
                    return;
                }
                const n = u.structFieldCount(self.zcu);
                for (0..n) |fi| {
                    const fty = u.fieldType(fi, self.zcu);
                    if (!typeContainsMultiArrayListDepth(fty, self.zcu, depth + 1)) continue;
                    var next_path = sb_path;
                    next_path[sb_len] = @intCast(fi);
                    const next_place = appendFieldIndexToPlace(cur_place, @intCast(fi));
                    try self.collectMultiArrayListAliasBorrows(fty, next_place, next_path, sb_len + 1, parent_inst, out, depth + 1);
                }
            },
            else => {},
        }
    }

    fn propagateAllocatorArgEscape(self: *Checker, inst: Air.Inst.Index, args: []const Air.Inst.Ref) Allocator.Error!void {
        const ip = &self.zcu.intern_pool;
        var mem_alloc_arg_count: usize = 0;
        var arena_src: ?EscapeSource = null;
        for (args) |arg| {
            const arg_ty = unwrapOptAndErr(self.air.typeOf(arg, ip), self.zcu);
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
    }

    fn getSplitPair(self: *const Checker, ref: Air.Inst.Ref) ?SplitPair {
        const inst = ref.toIndex() orelse return null;
        return self.inst_split_pair.get(inst);
    }

    fn getNestedSplitPairs(self: *const Checker, ref: Air.Inst.Ref) []const StoredSplitPair {
        const inst = ref.toIndex() orelse return &.{};
        return self.inst_nested_split_pairs.get(inst) orelse &.{};
    }

    fn getFieldBorrows(self: *const Checker, ref: Air.Inst.Ref) []const Borrow {
        const inst = ref.toIndex() orelse return &.{};
        return self.inst_field_borrows.get(inst) orelse &.{};
    }

    fn getOutSlicePaths(self: *const Checker, ref: Air.Inst.Ref) []const FieldPath {
        const inst = ref.toIndex() orelse return &.{};
        return self.inst_out_slice_paths.get(inst) orelse &.{};
    }

    fn mergeBlockJoin(
        self: *Checker,
        block_inst: Air.Inst.Index,
        state: *const AnalysisState,
        result_ref: Air.Inst.Ref,
    ) Allocator.Error!void {
        const slot = self.block_joins.getPtr(block_inst) orelse return;
        const res_esc = self.getEscape(result_ref);
        const res_places = self.getPlaces(result_ref);
        const res_opaque_fp = self.getOpaqueFieldPlaces(result_ref);
        const res_split = self.getSplitPair(result_ref);
        const res_nested_sp = self.getNestedSplitPairs(result_ref);
        const res_field_borrows = self.getFieldBorrows(result_ref);
        const res_out_slice_paths = self.getOutSlicePaths(result_ref);
        const res_arg = self.isArgPtr(result_ref);
        const res_global = self.getGlobalNav(result_ref);
        const res_ty = self.air.typeOf(result_ref, &self.zcu.intern_pool);
        const res_agg = if (result_ref.toIndex()) |ri| (self.inst_agg_elems.get(ri) orelse &.{}) else &.{};
        const res_arity = self.aggTypeArity(res_ty, res_agg.len);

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
                if (isUnadornedOwnedCallBuf(b.place)) continue;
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

        if (slot.*) |*existing| {
            _ = try self.joinStateInto(existing, &cloned);
            if (self.block_res_escape.getPtr(block_inst)) |ep| {
                ep.* = try self.mergeEscapeLists(ep.*, res_esc);
            }
            if (self.block_res_places.getPtr(block_inst)) |pp| {
                pp.* = try self.mergePlaceLists(pp.*, res_places);
            }
            if (self.block_res_opaque_field_places.getPtr(block_inst)) |ofp| {
                ofp.* = try self.mergePlaceLists(ofp.*, res_opaque_fp);
            }
            if (self.block_res_split_pair.getPtr(block_inst)) |sp| {
                sp.* = try self.mergeSplitPairs(sp.*, res_split);
            }
            if (self.block_res_nested_split_pairs.getPtr(block_inst)) |nsp| {
                const m_nsp = try self.mergeStoredSplitPairs(nsp.*, res_nested_sp);
                nsp.* = m_nsp.items;
            }
            if (self.block_res_field_borrows.getPtr(block_inst)) |fbp| {
                fbp.* = try self.mergeBorrowLists(fbp.*, res_field_borrows);
            }
            if (self.block_res_out_slice_paths.getPtr(block_inst)) |osp| {
                osp.* = try self.mergeOutSlicePaths(osp.*, res_out_slice_paths);
            }
            if (self.block_res_borrow_parent.getPtr(block_inst)) |bp| {
                if (bp.* == null) bp.* = result_ref.toIndex();
            }
            if (self.block_res_arg_ptr.getPtr(block_inst)) |ap| {
                ap.* = ap.* or res_arg;
            }
            if (self.block_res_global_ptr.getPtr(block_inst)) |gp| {
                if (gp.* == null) gp.* = res_global;
            }
            if (self.block_res_agg_elems.getPtr(block_inst)) |ap| {
                const agg_arity = if (res_arity > 0) res_arity else ap.*.len;
                ap.* = try self.mergeRefChunks(ap.*, res_agg, agg_arity);
            }
            if (self.block_res_has_borrow.getPtr(block_inst)) |hb| {
                hb.* = hb.* or res_has_borrow;
            }
        } else {
            const init_agg = try self.mergeRefChunks(&.{}, res_agg, res_arity);
            slot.* = cloned;
            try self.block_res_escape.put(self.arena, block_inst, res_esc);
            try self.block_res_places.put(self.arena, block_inst, res_places);
            try self.block_res_opaque_field_places.put(self.arena, block_inst, res_opaque_fp);
            try self.block_res_split_pair.put(self.arena, block_inst, res_split);
            try self.block_res_nested_split_pairs.put(self.arena, block_inst, res_nested_sp);
            try self.block_res_field_borrows.put(self.arena, block_inst, res_field_borrows);
            try self.block_res_out_slice_paths.put(self.arena, block_inst, res_out_slice_paths);
            try self.block_res_borrow_parent.put(self.arena, block_inst, result_ref.toIndex());
            try self.block_res_arg_ptr.put(self.arena, block_inst, res_arg);
            try self.block_res_global_ptr.put(self.arena, block_inst, res_global);
            try self.block_res_agg_elems.put(self.arena, block_inst, init_agg);
            try self.block_res_has_borrow.put(self.arena, block_inst, res_has_borrow);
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
        res_places: []const Place,
        res_opaque_field_places: []const Place,
        res_split: ?SplitPair,
        res_nested_split_pairs: []const StoredSplitPair,
        res_field_borrows: []const Borrow,
        res_out_slice_paths: []const FieldPath,
        res_borrow_parent: ?Air.Inst.Index,
        res_arg: bool,
        res_global: ?InternPool.Nav.Index,
        res_agg: []const Air.Inst.Ref,
        res_has_borrow: bool,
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
                .res_places = self.block_res_places.get(inst) orelse &.{},
                .res_opaque_field_places = self.block_res_opaque_field_places.get(inst) orelse &.{},
                .res_split = self.block_res_split_pair.get(inst) orelse null,
                .res_nested_split_pairs = self.block_res_nested_split_pairs.get(inst) orelse &.{},
                .res_field_borrows = self.block_res_field_borrows.get(inst) orelse &.{},
                .res_out_slice_paths = self.block_res_out_slice_paths.get(inst) orelse &.{},
                .res_borrow_parent = self.block_res_borrow_parent.get(inst) orelse null,
                .res_arg = self.block_res_arg_ptr.get(inst) orelse false,
                .res_global = self.block_res_global_ptr.get(inst) orelse null,
                .res_agg = self.block_res_agg_elems.get(inst) orelse &.{},
                .res_has_borrow = self.block_res_has_borrow.get(inst) orelse false,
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
            try self.block_res_places.put(self.arena, sj.inst, sj.res_places);
            try self.block_res_opaque_field_places.put(self.arena, sj.inst, sj.res_opaque_field_places);
            try self.block_res_split_pair.put(self.arena, sj.inst, sj.res_split);
            try self.block_res_nested_split_pairs.put(self.arena, sj.inst, sj.res_nested_split_pairs);
            try self.block_res_field_borrows.put(self.arena, sj.inst, sj.res_field_borrows);
            try self.block_res_out_slice_paths.put(self.arena, sj.inst, sj.res_out_slice_paths);
            try self.block_res_borrow_parent.put(self.arena, sj.inst, sj.res_borrow_parent);
            try self.block_res_arg_ptr.put(self.arena, sj.inst, sj.res_arg);
            try self.block_res_global_ptr.put(self.arena, sj.inst, sj.res_global);
            try self.block_res_agg_elems.put(self.arena, sj.inst, sj.res_agg);
            try self.block_res_has_borrow.put(self.arena, sj.inst, sj.res_has_borrow);
        }
    }

    // -----------------------------------------------------------------------
    // Place & Borrow Helpers
    // -----------------------------------------------------------------------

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
        if (a.start != null and a.end != null and a.start.? == a.end.?) return false;
        if (b.start != null and b.end != null and b.start.? == b.end.?) return false;
        if (a.start != null and a.end != null and a.start.? > a.end.?) return true;
        if (b.start != null and b.end != null and b.start.? > b.end.?) return true;
        if (a.end != null and b.start != null and a.end.? <= b.start.?) return false;
        if (b.end != null and a.start != null and b.end.? <= a.start.?) return false;
        return true;
    }

    fn pushSplit(base: Place, call_inst: Air.Inst.Index, side: u1, epoch: u64) Place {
        var next = base;
        if (next.split_len < next.splits.len) {
            next.splits[next.split_len] = .{ .call_inst = call_inst, .side = side, .epoch = epoch };
            next.split_len += 1;
        }
        return next;
    }

    fn placesOverlap(a: Place, b: Place) bool {
        if (!rootsEqual(a.root, b.root)) return false;

        var a_ranges: [9]SliceRange = undefined;
        var a_rlen: usize = 0;
        for (a.outer_ranges[0..a.outer_len]) |r| {
            a_ranges[a_rlen] = r;
            a_rlen += 1;
        }
        if (a.slice_range) |sr| {
            a_ranges[a_rlen] = sr;
            a_rlen += 1;
        }

        var b_ranges: [9]SliceRange = undefined;
        var b_rlen: usize = 0;
        for (b.outer_ranges[0..b.outer_len]) |r| {
            b_ranges[b_rlen] = r;
            b_rlen += 1;
        }
        if (b.slice_range) |sr| {
            b_ranges[b_rlen] = sr;
            b_rlen += 1;
        }

        const range_common = @min(a_rlen, b_rlen);
        for (0..range_common) |i| {
            if (!rangesOverlap(a_ranges[i], b_ranges[i])) return false;
        }

        const split_common = @min(a.split_len, b.split_len);
        for (0..split_common) |i| {
            if (a.splits[i].call_inst != b.splits[i].call_inst or
                a.splits[i].epoch != b.splits[i].epoch) break;
            if (a.splits[i].side != b.splits[i].side) return false;
        }

        const common = @min(a.field_len, b.field_len);
        for (0..common) |i| {
            if (a.field_path[i] != b.field_path[i]) return false;
        }
        if (a.field_len != b.field_len) return true;

        return true;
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

            if (self.inst_borrow_parent.get(cur)) |bp| {
                if (sp < stack.len) {
                    stack[sp] = bp;
                    sp += 1;
                }
            }
            if (self.inst_spill_parents.get(cur)) |sps| {
                for (sps) |sp_inst| {
                    if (sp >= stack.len) break;
                    stack[sp] = sp_inst;
                    sp += 1;
                }
            }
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

    fn resolveOrigCalleeNav(zcu: *const Zcu, callee: Air.Inst.Ref) ?InternPool.Nav.Index {
        const ip = &zcu.intern_pool;
        const ip_idx = callee.toInterned() orelse return null;
        const Value = @import("Value.zig");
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

    fn isZestSplitAt(zcu: *Zcu, callee: Air.Inst.Ref) bool {
        const orig_nav = resolveOrigCalleeNav(zcu, callee) orelse return false;
        if (!isStdModNav(zcu, orig_nav)) return false;
        const ip = &zcu.intern_pool;
        const orig_obj = ip.getNav(orig_nav);
        const fqn = orig_obj.fqn.toSlice(ip);
        return std.mem.eql(u8, fqn, "zest.splitAt") or
            std.mem.endsWith(u8, fqn, ".zest.splitAt") or
            std.mem.eql(u8, fqn, "zest.splitAtConst") or
            std.mem.endsWith(u8, fqn, ".zest.splitAtConst");
    }

    const OutSliceCallKind = enum {
        none,
        init,
        written,
        written_mut,
        mut_method,
    };

    fn classifyOutSliceCall(
        zcu: *Zcu,
        air: *const Air,
        callee: Air.Inst.Ref,
        args: []const Air.Inst.Ref,
        ret_ty: Type,
    ) OutSliceCallKind {
        const orig_nav = resolveOrigCalleeNav(zcu, callee) orelse return .none;
        if (!isStdModNav(zcu, orig_nav)) return .none;
        const ip = &zcu.intern_pool;
        const name = ip.getNav(orig_nav).name.toSlice(ip);
        if (std.mem.eql(u8, name, "init") and args.len >= 1 and isStdZestStructType(ret_ty, zcu, "zest.OutSlice(")) {
            return .init;
        }
        if (args.len >= 1) {
            const recv_ty = unwrapOptAndErr(air.typeOf(args[0], ip), zcu);
            if (!isPoisonOrNone(recv_ty) and recv_ty.zigTypeTag(zcu) == .pointer and
                isStdZestStructType(recv_ty.childType(zcu), zcu, "zest.OutSlice("))
            {
                if (std.mem.eql(u8, name, "written")) return .written;
                if (std.mem.eql(u8, name, "writtenMut")) return .written_mut;
                if (std.mem.eql(u8, name, "append") or
                    std.mem.eql(u8, name, "appendSlice") or
                    std.mem.eql(u8, name, "reset"))
                {
                    return .mut_method;
                }
            }
        }
        return .none;
    }

    const PoolCallKind = enum {
        none,
        get,
        get_mut,
    };

    fn classifyBoundedArrayCallImpl(
        zcu: *Zcu,
        air: *const Air,
        callee: Air.Inst.Ref,
        args: []const Air.Inst.Ref,
    ) BoundedArrayCallKind {
        if (args.len < 1) return .none;
        const orig_nav = resolveOrigCalleeNav(zcu, callee) orelse return .none;
        if (!isStdModNav(zcu, orig_nav)) return .none;
        const ip = &zcu.intern_pool;
        const recv_ty = unwrapOptAndErr(air.typeOf(args[0], ip), zcu);
        if (isPoisonOrNone(recv_ty) or recv_ty.zigTypeTag(zcu) != .pointer) return .none;
        if (!isStdZestStructType(recv_ty.childType(zcu), zcu, "zest.BoundedArray(")) return .none;
        const name = ip.getNav(orig_nav).name.toSlice(ip);
        if (std.mem.eql(u8, name, "slice")) return .slice;
        if (std.mem.eql(u8, name, "constSlice")) return .const_slice;
        if (std.mem.eql(u8, name, "get")) return .get;
        if (std.mem.eql(u8, name, "pop")) return .pop;
        if (std.mem.eql(u8, name, "orderedRemove")) return .ordered_remove;
        if (std.mem.eql(u8, name, "swapRemove")) return .swap_remove;
        if (std.mem.eql(u8, name, "append")) return .append;
        if (std.mem.eql(u8, name, "appendAssumeCapacity")) return .append_assume_capacity;
        if (std.mem.eql(u8, name, "appendSlice")) return .append_slice;
        if (std.mem.eql(u8, name, "set")) return .set;
        if (std.mem.eql(u8, name, "clear")) return .clear;
        return .none;
    }

    const OutSliceBacking = struct {
        esc: []const EscapeSource,
        places: []const Place,
        arg_target: bool,
        global_target: ?InternPool.Nav.Index,
    };

    const VisitedAlloc = struct {
        aidx: u32,
        filter_fp: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        filter_len: u8 = 0,
        has_range: bool = false,
        range_start: ?u64 = null,
        range_end: ?u64 = null,
        outer_ranges: [8]SliceRange = @splat(.{ .start = null, .end = null }),
        outer_len: u8 = 0,
        range_unanchored: bool = false,
    };

    fn markVisitedAlloc(self: *const Checker, visited: *std.ArrayList(VisitedAlloc), aidx: u32, filter_place: ?Place) Allocator.Error!bool {
        const flen: u8 = if (filter_place) |fp| fp.field_len else 0;
        const has_range = if (filter_place) |fp| (fp.slice_range != null or fp.range_unanchored or fp.outer_len > 0) else false;
        const rs: ?u64 = if (filter_place) |fp| (if (fp.slice_range) |sr| sr.start else null) else null;
        const re: ?u64 = if (filter_place) |fp| (if (fp.slice_range) |sr| sr.end else null) else null;
        const olen: u8 = if (filter_place) |fp| fp.outer_len else 0;
        const runanch: bool = if (filter_place) |fp| fp.range_unanchored else false;

        for (visited.items) |v| {
            if (v.aidx == aidx and v.filter_len == flen and v.has_range == has_range and
                v.range_start == rs and v.range_end == re and
                v.outer_len == olen and v.range_unanchored == runanch and
                (flen == 0 or std.mem.eql(u32, v.filter_fp[0..flen], filter_place.?.field_path[0..flen])) and
                blk: {
                    for (0..olen) |i| {
                        if (!std.meta.eql(v.outer_ranges[i], filter_place.?.outer_ranges[i])) break :blk false;
                    }
                    break :blk true;
                })
            {
                return false;
            }
        }
        var entry: VisitedAlloc = .{
            .aidx = aidx,
            .filter_len = flen,
            .has_range = has_range,
            .range_start = rs,
            .range_end = re,
            .outer_len = olen,
            .range_unanchored = runanch,
        };
        if (flen > 0) {
            @memcpy(entry.filter_fp[0..flen], filter_place.?.field_path[0..flen]);
        }
        if (olen > 0) {
            @memcpy(entry.outer_ranges[0..olen], filter_place.?.outer_ranges[0..olen]);
        }
        try visited.append(self.arena, entry);
        return true;
    }

    fn ptrTypeForcesReadonly(self: *const Checker, ty: Type) bool {
        const u = unwrapOptAndErr(ty, self.zcu);
        if (isPoisonOrNone(u)) return false;
        if (!isTypedPtrOrSlice(u, self.zcu)) {
            return !typeCanContainMutablePtrOrSlice(u, self.zcu);
        }
        if (isMutablePtrOrSlice(u, self.zcu)) return false;
        const child = unwrapOptAndErr(u.childType(self.zcu), self.zcu);
        return !typeCanContainMutablePtrOrSlice(child, self.zcu);
    }

    fn borrowForcesReadonly(self: *const Checker, b: Borrow) bool {
        if (b.is_mut) return false;
        const di = b.def_inst orelse return false;
        return self.ptrTypeForcesReadonly(self.air.typeOfIndex(di, &self.zcu.intern_pool));
    }

    fn storedBorrowForcesReadonly(self: *const Checker, sb: Borrow) bool {
        if (sb.is_mut) return false;
        const pi = sb.parent_inst orelse return false;
        return self.ptrTypeForcesReadonly(self.air.typeOf(pi.toRef(), &self.zcu.intern_pool));
    }

    fn hasOnlyReadOnlyOpaqueStoredBorrow(
        self: *const Checker,
        stored_borrows: []const Borrow,
        pp_opt: ?Place,
        aidx: u32,
    ) bool {
        var saw_ro = false;
        for (stored_borrows) |sb| {
            if (!sb.is_opaque_composite or sb.is_mal_alias) continue;
            if (pp_opt) |pp| {
                const m = self.matchStoredPathAtPlace(aidx, sb.stored_field_path, sb.stored_field_len, pp, true, false);
                if (!m.matched) continue;
            } else if (sb.stored_field_len != 0) {
                continue;
            }
            if (sb.is_mut) return false;
            saw_ro = true;
        }
        return saw_ro;
    }

    fn prependZeroToStoredMatch(m: *StoredPathMatch) bool {
        var truncated = false;
        if (m.rem_len < m.rem_path.len) {
            var j: usize = m.rem_len;
            while (j > 0) : (j -= 1) {
                m.rem_path[j] = m.rem_path[j - 1];
            }
            m.rem_path[0] = 0;
            m.rem_len += 1;
        } else {
            var j: usize = m.rem_path.len - 1;
            while (j > 0) : (j -= 1) {
                m.rem_path[j] = m.rem_path[j - 1];
            }
            m.rem_path[0] = 0;
            truncated = true;
        }
        return truncated;
    }

    const StoredPathMatch = struct {
        matched: bool,
        rem_path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        rem_len: u8 = 0,
    };

    fn matchStoredPathAtPlace(
        self: *const Checker,
        aidx: u32,
        sb_path: [8]u32,
        sb_len: u8,
        pp: Place,
        is_opaque: bool,
        match_whole_zero: bool,
    ) StoredPathMatch {
        const has_range = pp.slice_range != null or pp.range_unanchored or pp.outer_len > 0;
        if (!has_range) {
            if (sb_len == 0 and match_whole_zero) return .{ .matched = true };
            if (sb_len >= pp.field_len and fieldPathHasPrefix(pp.field_path, pp.field_len, sb_path, sb_len)) {
                var rem_path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
                const rem_len = sb_len - pp.field_len;
                for (0..rem_len) |i| {
                    rem_path[i] = sb_path[pp.field_len + i];
                }
                return .{ .matched = true, .rem_path = rem_path, .rem_len = rem_len };
            }
            if (is_opaque and sb_len < pp.field_len and
                fieldPathHasPrefix(sb_path, sb_len, pp.field_path, pp.field_len))
            {
                return .{ .matched = true };
            }
            return .{ .matched = false };
        }

        if (sb_len == 0 or aidx >= self.allocs.items.len) {
            return .{ .matched = true };
        }

        var ranges: [9]SliceRange = undefined;
        var r_len: usize = 0;
        for (pp.outer_ranges[0..pp.outer_len]) |r| {
            ranges[r_len] = r;
            r_len += 1;
        }
        if (pp.slice_range) |sr| {
            ranges[r_len] = sr;
            r_len += 1;
        } else if (pp.range_unanchored) {
            ranges[r_len] = .{ .start = null, .end = null };
            r_len += 1;
        }

        const ip = &self.zcu.intern_pool;
        const alloc_ptr_ty = self.air.typeOfIndex(self.allocs.items[aidx].inst, ip);
        if (isPoisonOrNone(alloc_ptr_ty) or alloc_ptr_ty.zigTypeTag(self.zcu) != .pointer) return .{ .matched = true };
        var cur_ty = alloc_ptr_ty.childType(self.zcu);

        var f_idx: usize = 0;
        var r_idx: usize = 0;
        var i: usize = 0;
        while (i < sb_len) : (i += 1) {
            if (f_idx >= pp.field_len and r_idx >= r_len) break;
            cur_ty = unwrapOptAndErr(cur_ty, self.zcu);
            if (isPoisonOrNone(cur_ty)) break;
            switch (cur_ty.zigTypeTag(self.zcu)) {
                .@"struct" => {
                    if (f_idx < pp.field_len) {
                        if (sb_path[i] != pp.field_path[f_idx]) return .{ .matched = false };
                        f_idx += 1;
                    }
                    const field_idx = sb_path[i];
                    if (cur_ty.isTuple(self.zcu)) {
                        const tuple = ip.indexToKey(cur_ty.toIntern()).tuple_type;
                        if (field_idx >= tuple.types.len) break;
                        cur_ty = .fromInterned(tuple.types.get(ip)[field_idx]);
                    } else {
                        if (field_idx >= cur_ty.structFieldCount(self.zcu)) break;
                        cur_ty = cur_ty.fieldType(field_idx, self.zcu);
                    }
                },
                .@"union" => {
                    if (f_idx < pp.field_len) {
                        if (sb_path[i] != pp.field_path[f_idx]) return .{ .matched = false };
                        f_idx += 1;
                    }
                    const field_idx = sb_path[i];
                    const union_obj = ip.loadUnionType(cur_ty.toIntern());
                    const field_types = union_obj.field_types.get(ip);
                    if (field_idx >= field_types.len) break;
                    cur_ty = .fromInterned(field_types[field_idx]);
                },
                .array, .vector => {
                    if (r_idx < r_len) {
                        const r = ranges[r_idx];
                        if (r.start != null and r.end != null and r.start.? <= r.end.?) {
                            if (sb_path[i] < r.start.? or sb_path[i] >= r.end.?) return .{ .matched = false };
                        }
                        r_idx += 1;
                    }
                    cur_ty = cur_ty.childType(self.zcu);
                },
                else => break,
            }
        }

        var rem_path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
        const rem_len: u8 = @intCast(sb_len - i);
        for (0..rem_len) |j| {
            rem_path[j] = sb_path[i + j];
        }
        return .{ .matched = true, .rem_path = rem_path, .rem_len = rem_len };
    }

    const BuiltStoredPath = struct {
        path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        len: u8 = 0,
        slot_ty: ?Type = null,
    };

    fn buildStoredPathForPlace(self: *const Checker, aidx: u32, dst_place: Place) ?BuiltStoredPath {
        if (dst_place.range_unanchored or dst_place.field_truncated) return null;
        if (aidx >= self.allocs.items.len) return null;

        var ranges: [9]SliceRange = undefined;
        var r_len: usize = 0;
        for (dst_place.outer_ranges[0..dst_place.outer_len]) |r| {
            ranges[r_len] = r;
            r_len += 1;
        }
        if (dst_place.slice_range) |sr| {
            ranges[r_len] = sr;
            r_len += 1;
        }

        const ip = &self.zcu.intern_pool;
        const alloc_ptr_ty = self.air.typeOfIndex(self.allocs.items[aidx].inst, ip);
        if (isPoisonOrNone(alloc_ptr_ty) or alloc_ptr_ty.zigTypeTag(self.zcu) != .pointer) return null;
        var cur_ty = alloc_ptr_ty.childType(self.zcu);

        if (r_len == 0 and dst_place.field_len == 0) {
            return .{ .slot_ty = cur_ty };
        }

        var out: BuiltStoredPath = .{};
        var f_idx: usize = 0;
        var r_idx: usize = 0;

        while (f_idx < dst_place.field_len or r_idx < r_len) {
            if (out.len >= out.path.len) return null;
            cur_ty = unwrapOptAndErr(cur_ty, self.zcu);
            if (isPoisonOrNone(cur_ty)) return null;
            switch (cur_ty.zigTypeTag(self.zcu)) {
                .@"struct" => {
                    if (f_idx >= dst_place.field_len) return null;
                    const field_idx = dst_place.field_path[f_idx];
                    f_idx += 1;
                    out.path[out.len] = field_idx;
                    out.len += 1;
                    if (cur_ty.isTuple(self.zcu)) {
                        const tuple = ip.indexToKey(cur_ty.toIntern()).tuple_type;
                        if (field_idx >= tuple.types.len) return null;
                        cur_ty = .fromInterned(tuple.types.get(ip)[field_idx]);
                    } else {
                        if (field_idx >= cur_ty.structFieldCount(self.zcu)) return null;
                        cur_ty = cur_ty.fieldType(field_idx, self.zcu);
                    }
                },
                .@"union" => {
                    if (f_idx >= dst_place.field_len) return null;
                    const field_idx = dst_place.field_path[f_idx];
                    f_idx += 1;
                    out.path[out.len] = field_idx;
                    out.len += 1;
                    const union_obj = ip.loadUnionType(cur_ty.toIntern());
                    const field_types = union_obj.field_types.get(ip);
                    if (field_idx >= field_types.len) return null;
                    cur_ty = .fromInterned(field_types[field_idx]);
                },
                .array, .vector => {
                    if (r_idx >= r_len) return null;
                    const r = ranges[r_idx];
                    r_idx += 1;
                    if (r.start == null or r.end == null or r.start.? +| 1 != r.end.?) return null;
                    const elem_idx = std.math.cast(u32, r.start.?) orelse return null;
                    out.path[out.len] = elem_idx;
                    out.len += 1;
                    cur_ty = cur_ty.childType(self.zcu);
                },
                else => return null,
            }
        }

        if (f_idx != dst_place.field_len or r_idx != r_len) return null;
        out.slot_ty = cur_ty;
        return out;
    }

    fn collectOutSliceBacking(
        self: *const Checker,
        state: *const AnalysisState,
        recv: Air.Inst.Ref,
    ) Allocator.Error!OutSliceBacking {
        var out_esc = self.getEscape(recv);
        var out_places: []const Place = self.getOpaqueFieldPlaces(recv);
        var out_arg = self.isArgPtr(recv);
        var out_global = self.getGlobalNav(recv);

        for (self.getPlaces(recv)) |pp| {
            if (pp.root == .local_alloc and pp.root.local_alloc < state.allocs.len) {
                const aidx = pp.root.local_alloc;
                const as = state.allocs[aidx];
                out_esc = try self.mergeEscapeLists(out_esc, as.escape_provs);
                if (as.arg_target) out_arg = true;
                if (out_global == null) out_global = as.global_target;
                const has_range = pp.slice_range != null or pp.range_unanchored or pp.outer_len > 0;
                if (pp.field_len == 0 and !has_range) {
                    out_places = try self.mergePlaceLists(out_places, as.stored_places);
                    out_places = try self.mergePlaceLists(out_places, as.stored_opaque_field_places);
                } else if (has_range and as.stored_opaque_field_places.len > 0) {
                    out_places = try self.mergePlaceLists(out_places, as.stored_opaque_field_places);
                }
                for (as.stored_field_places) |sfp| {
                    if ((pp.field_len == 0 and !has_range) or
                        self.matchStoredPathAtPlace(aidx, sfp.field_path, sfp.field_len, pp, false, true).matched)
                    {
                        const single = [1]Place{sfp.place};
                        out_places = try self.mergePlaceLists(out_places, &single);
                    }
                }
                for (as.stored_borrows) |sb| {
                    if ((pp.field_len == 0 and !has_range) or
                        self.matchStoredPathAtPlace(aidx, sb.stored_field_path, sb.stored_field_len, pp, sb.is_opaque_composite, true).matched)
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

    fn classifyPoolCall(
        zcu: *Zcu,
        air: *const Air,
        callee: Air.Inst.Ref,
        args: []const Air.Inst.Ref,
    ) PoolCallKind {
        if (args.len < 2) return .none;
        const orig_nav = resolveOrigCalleeNav(zcu, callee) orelse return .none;
        if (!isStdModNav(zcu, orig_nav)) return .none;
        const ip = &zcu.intern_pool;
        const recv_ty = unwrapOptAndErr(air.typeOf(args[0], ip), zcu);
        if (isPoisonOrNone(recv_ty) or recv_ty.zigTypeTag(zcu) != .pointer) return .none;
        if (!isStdZestStructType(recv_ty.childType(zcu), zcu, "zest.Pool(")) return .none;
        const name = ip.getNav(orig_nav).name.toSlice(ip);
        if (std.mem.eql(u8, name, "get")) return .get;
        if (std.mem.eql(u8, name, "getMut")) return .get_mut;
        return .none;
    }

    fn isMultiArrayListStruct(ty: Type, zcu: *Zcu) bool {
        const u = unwrapOptAndErr(ty, zcu);
        if (isPoisonOrNone(u) or !isStdZestStructType(u, zcu, "multi_array_list.MultiArrayList(")) return false;
        const ip = &zcu.intern_pool;
        const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
        return std.mem.endsWith(u8, fqn, ")");
    }

    fn isMultiArrayListSliceStruct(ty: Type, zcu: *Zcu) bool {
        if (isPoisonOrNone(ty) or !isStdZestStructType(ty, zcu, "multi_array_list.MultiArrayList(")) return false;
        const ip = &zcu.intern_pool;
        const fqn = ip.loadStructType(ty.toIntern()).fqn.toSlice(ip);
        return std.mem.endsWith(u8, fqn, ").Slice");
    }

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
        const Value = @import("Value.zig");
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

    fn isDerivedFromAllocBorrow(self: *const Checker, state: *const AnalysisState, child_ref: Air.Inst.Ref, aidx: u32) bool {
        if (aidx >= state.allocs.len) return false;
        const has_stored = state.allocs[aidx].stored_borrows.len > 0 or
            state.allocs[aidx].stored_opaque_field_places.len > 0 or
            state.allocs[aidx].stored_split_pairs.len > 0 or
            state.allocs[aidx].is_out_slice or
            state.allocs[aidx].out_slice_paths.len > 0;
        const tags = self.air.instructions.items(.tag);
        const ip = &self.zcu.intern_pool;

        var cur_opt = child_ref.toIndex();
        var guard: usize = 0;
        while (cur_opt) |cur| : (guard += 1) {
            if (self.inst_alloc_borrow_src.get(cur)) |src_aidx| {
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

    const OverwriteTarget = struct {
        aidx: u32,
        field_path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        field_len: u8 = 0,
        is_whole: bool = false,

        fn matchesStoredBorrow(self: OverwriteTarget, target_aidx: u32, sb: Borrow) bool {
            if (target_aidx != self.aidx) return false;
            if (self.is_whole) return true;
            return sb.stored_field_len >= self.field_len and
                fieldPathHasPrefix(self.field_path, self.field_len, sb.stored_field_path, sb.stored_field_len);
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

        var rev_path: [8]u32 = undefined;
        var rev_len: u8 = 0;
        var chain: [16]Air.Inst.Index = undefined;
        var chain_len: usize = 0;

        var cur_ref = bin_op.lhs;
        var found_aidx: ?u32 = null;
        var steps: usize = 0;
        while (steps < 16) : (steps += 1) {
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
                    if (rev_len >= rev_path.len) return null;
                    rev_path[rev_len] = switch (ctag) {
                        .struct_field_ptr_index_0 => 0,
                        .struct_field_ptr_index_1 => 1,
                        .struct_field_ptr_index_2 => 2,
                        .struct_field_ptr_index_3 => 3,
                        else => unreachable,
                    };
                    rev_len += 1;
                    cur_ref = cdata.ty_op.operand;
                },
                .struct_field_ptr => {
                    if (rev_len >= rev_path.len) return null;
                    rev_path[rev_len] = self.air.extraData(Air.StructField, cdata.ty_pl.payload).data.field_index;
                    rev_len += 1;
                    cur_ref = self.air.extraData(Air.StructField, cdata.ty_pl.payload).data.struct_operand;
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

        var out: OverwriteTarget = .{
            .aidx = aidx,
            .field_len = rev_len,
            .is_whole = rev_len == 0,
        };
        for (0..rev_len) |i| {
            out.field_path[i] = rev_path[rev_len - 1 - i];
        }

        const ot_place: Place = .{
            .root = .{ .local_alloc = aidx },
            .field_path = out.field_path,
            .field_len = out.field_len,
        };
        for (state.borrows.items) |b| {
            if (b.def_inst) |di| {
                if (isInstOnChain(chain[0..chain_len], di) or isInstOnChain(val_chain[0..val_chain_len], di)) continue;
                if (!self.isLiveInFuture(di, earliest_pos)) continue;
            }
            if (placesOverlap(b.place, ot_place)) return null;
        }
        for (state.allocs, 0..) |as, other_aidx| {
            if (other_aidx == aidx or other_aidx >= self.allocs.items.len) continue;
            if (!self.allocs.items[other_aidx].has_dbg_name) continue;
            if (!self.isLiveInFuture(self.allocs.items[other_aidx].inst, earliest_pos)) continue;
            for (as.stored_borrows) |sb| {
                if (placesOverlap(sb.place, ot_place)) return null;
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
            // NamedDirectBorrow: if this is a direct write through the same alloc (no other borrows), allow it.
            if (is_direct_write and new_place.root == .local_alloc and b.place.root == .local_alloc and
                new_place.root.local_alloc == b.place.root.local_alloc and new_place.field_len == 0 and b.place.field_len == 0)
            {
                return true;
            }
        }
        return false;
    }

    fn placeHasSoaColumn(p: Place) bool {
        const soa_col_base: u32 = 0x8000_0000;
        for (p.field_path[0..p.field_len]) |f| {
            if (f >= soa_col_base) return true;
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
        if (!report_errors or !self.cur_is_zest) return;

        const new_effective_mut = if (is_two_phase_reserve) false else new_is_mut;

        // Check active SSA & NamedDirect borrows (direct overlaps first, then nested stored_borrows)
        for (state.borrows.items) |b| {
            if (self.shouldSkipActiveBorrow(b, new_place, new_is_mut, new_ref, is_direct_write, is_call_arg, skip_copy_dest_ref, cur_pos)) continue;
            if (!placesOverlap(b.place, new_place)) continue;
            const b_effective_mut = if (b.is_two_phase) false else b.is_mut;
            if (!b_effective_mut and !new_effective_mut) continue;
            return self.reportConflictForBorrow(b, new_place, new_is_mut, new_is_slice and !is_two_phase_reserve, is_direct_write, is_call_arg);
        }

        for (state.borrows.items) |b| {
            if (self.shouldSkipActiveBorrow(b, new_place, new_is_mut, new_ref, is_direct_write, is_call_arg, skip_copy_dest_ref, cur_pos)) continue;
            if (placesOverlap(b.place, new_place)) continue;
            if (b.place.root == .local_alloc) {
                const inner_aidx = b.place.root.local_alloc;
                if (inner_aidx < state.allocs.len and inner_aidx < self.allocs.items.len and
                    state.allocs[inner_aidx].stored_borrows.len > 0)
                {
                    var visited: std.ArrayList(VisitedAlloc) = .empty;
                    const outer_ro = if (b.is_two_phase) true else self.borrowForcesReadonly(b);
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
                        !placeHasSoaColumn(b.place),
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
                false,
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
        if (pp.field_truncated) return false;
        const built = self.buildStoredPathForPlace(target_aidx, pp) orelse return false;
        return fieldPathEql(built.path, built.len, sb.stored_field_path, sb.stored_field_len);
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
        if (depth >= 16 or target_aidx >= state.allocs.len or target_aidx >= self.allocs.items.len) return false;
        if (!(try self.markVisitedAlloc(visited, target_aidx, filter_place))) return false;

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
                if (!self.matchStoredPathAtPlace(target_aidx, sb.stored_field_path, sb.stored_field_len, fp, sb.is_opaque_composite, true).matched) {
                    continue;
                }
            }
            const sb_effective_mut = if (outer_force_readonly or sb.is_two_phase) false else sb.is_mut;
            if (placesOverlap(sb.place, new_place)) {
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
                    const sb_force_readonly = self.storedBorrowForcesReadonly(sb);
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
        if (depth >= 16 or target_aidx >= state.allocs.len or target_aidx >= self.allocs.items.len) return false;
        if (!(try self.markVisitedAlloc(visited, target_aidx, filter_place))) return false;

        for (state.allocs[target_aidx].stored_borrows) |sb| {
            if (depth == 0) {
                if (!include_mal_aliases and sb.is_mal_alias) continue;
                if (overwrite_target) |ot| {
                    if (ot.matchesStoredBorrow(target_aidx, sb)) continue;
                }
            }
            if (filter_place) |fp| {
                if (!self.matchStoredPathAtPlace(target_aidx, sb.stored_field_path, sb.stored_field_len, fp, sb.is_opaque_composite, true).matched) {
                    continue;
                }
            }
            const sb_effective_mut = if (outer_force_readonly or sb.is_two_phase) false else sb.is_mut;
            if (placesOverlap(sb.place, read_place)) {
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
                    const sb_force_readonly = self.storedBorrowForcesReadonly(sb);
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
        if (!report_errors or !self.cur_is_zest) return;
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
                b.place.field_len == 0 and read_place.field_len == 0)
            {
                // Reading through `p.*` (NamedDirectBorrow) or after `p`'s last write
                b.has_been_used = true;
                continue;
            }
            if (placesOverlap(b.place, read_place)) {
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
                        self.borrowForcesReadonly(b.*),
                        read_place,
                        !placeHasSoaColumn(b.place),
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
        if (depth >= 16 or start_aidx >= state.allocs.len) return;
        if (!(try self.markVisitedAlloc(visited, start_aidx, filter_place))) return;

        const direct_places = self.getPlaces(ref);
        for (state.allocs[start_aidx].stored_borrows) |sb| {
            if (isUnadornedOwnedCallBuf(sb.place) and !sb.is_mal_alias) continue;
            if (filter_place) |fp| {
                if (!self.matchStoredPathAtPlace(start_aidx, sb.stored_field_path, sb.stored_field_len, fp, sb.is_opaque_composite, true).matched) {
                    continue;
                }
            }
            const eff_mut = if (force_readonly) false else sb.is_mut;
            var already_in_direct = false;
            for (direct_places) |dp| {
                if (placeEql(dp, sb.place)) {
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
                });
            }
            if (sb.place.root == .local_alloc) {
                const next_ro = force_readonly or self.storedBorrowForcesReadonly(sb);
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
        if (include_opaque_slice and (filter_place == null or filter_place.?.field_len == 0)) {
            for (state.allocs[start_aidx].stored_opaque_field_places) |op| {
                if (isUnadornedOwnedCallBuf(op)) continue;
                var already_emitted = false;
                for (state.allocs[start_aidx].stored_borrows) |sb| {
                    if (sb.is_opaque_composite and placeEql(sb.place, op)) {
                        already_emitted = true;
                        break;
                    }
                }
                if (!already_emitted) {
                    for (out.items) |existing| {
                        if (existing.arg_pos == arg_pos and existing.ref == ref and placeEql(existing.place, op)) {
                            already_emitted = true;
                            break;
                        }
                    }
                }
                if (already_emitted) continue;
                try out.append(self.arena, .{
                    .place = op,
                    .is_mut = !force_readonly,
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
        if (depth >= 64) return;
        const unwrapped_ty = unwrapOptAndErr(ty, self.zcu);
        if (isTypedPtrOrSlice(unwrapped_ty, self.zcu)) {
            const ptr_is_mut = isMutablePtrOrSlice(unwrapped_ty, self.zcu);
            const ptr_is_slice = unwrapped_ty.isSlice(self.zcu);
            const is_ptr_to_val = !ptr_is_slice and unwrapped_ty.zigTypeTag(self.zcu) == .pointer;
            const elem_ty = unwrapOptAndErr(unwrapped_ty.childType(self.zcu), self.zcu);
            const is_mal_slice_ptr = is_ptr_to_val and unwrapped_ty.ptrSize(self.zcu) == .one and
                (isMultiArrayListSliceStruct(elem_ty, self.zcu) or isMultiArrayListStruct(elem_ty, self.zcu));
            const force_readonly = !ptr_is_mut and !typeCanContainMutablePtrOrSlice(elem_ty, self.zcu);
            var visited: std.ArrayList(VisitedAlloc) = .empty;
            if (is_ptr_to_val) {
                if (ref.toIndex()) |ri| {
                    if (self.inst_alloc_borrow_src.get(ri)) |src_aidx| {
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
            }
            for (self.getPlaces(ref)) |p| {
                try out.append(self.arena, .{
                    .place = p,
                    .is_mut = ptr_is_mut,
                    .is_slice = ptr_is_slice or p.slice_range != null or p.range_unanchored,
                    .ref = ref,
                    .arg_pos = arg_pos,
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
        if (isStdZestStructType(ty, self.zcu, "zest.OutSlice(")) {
            const out_ps = try self.mergePlaceLists(self.getPlaces(ref), self.getOpaqueFieldPlaces(ref));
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
        var handled_direct = false;
        if (self.inst_split_pair.get(inst)) |sp| {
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
        if (self.inst_opaque_field_places.get(inst)) |ofp| {
            handled_direct = true;
            const is_readonly_mal = self.readonly_mal_insts.contains(inst);
            const has_mut = !is_readonly_mal and typeCanContainMutablePtrOrSlice(ty, self.zcu);
            for (ofp) |op| {
                try out.append(self.arena, .{
                    .place = op,
                    .is_mut = has_mut,
                    .is_slice = true,
                    .ref = ref,
                    .arg_pos = arg_pos,
                });
            }
        }
        if (self.inst_nested_split_pairs.get(inst)) |nsps| {
            handled_direct = true;
            for (nsps) |nssp| {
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
        if (self.inst_field_borrows.get(inst)) |fbs| {
            handled_direct = true;
            var visited: std.ArrayList(VisitedAlloc) = .empty;
            for (fbs) |fb| {
                try out.append(self.arena, .{
                    .place = fb.place,
                    .is_mut = fb.is_mut,
                    .is_slice = fb.is_slice,
                    .ref = ref,
                    .arg_pos = arg_pos,
                });
                if (fb.place.root == .local_alloc) {
                    try self.collectAllocInnerBorrows(
                        state,
                        fb.place.root.local_alloc,
                        fb.place,
                        ref,
                        arg_pos,
                        false,
                        self.storedBorrowForcesReadonly(fb),
                        true,
                        out,
                        0,
                        &visited,
                    );
                }
            }
        }
        if (self.inst_agg_elems.get(inst)) |elems| {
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
            if (self.inst_alloc_borrow_src.get(inst)) |src_aidx| {
                if (src_aidx < state.allocs.len) {
                    var visited: std.ArrayList(VisitedAlloc) = .empty;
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
        base_path: [8]u32,
        base_len: u8,
        side_idx: u32,
    ) Allocator.Error!void {
        var side_path = base_path;
        var side_len = base_len;
        if (side_len < side_path.len) {
            side_path[side_len] = side_idx;
            side_len += 1;
        }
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
                .stored_field_path = side_path,
                .stored_field_len = side_len,
            });
        }
    }

    fn isWholeAllocPlace(self: *const Checker, aidx: u32, p: Place) bool {
        if (p.root != .local_alloc or p.root.local_alloc != aidx) return false;
        if (p.field_len != 0 or p.field_truncated or p.outer_len != 0 or p.range_unanchored) return false;
        const sr = p.slice_range orelse return true;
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
                state.allocs[dst_aidx].stored_field_places = try self.mergeStoredFieldPlaces(state.allocs[dst_aidx].stored_field_places, src_state.stored_field_places);
                state.allocs[dst_aidx].stored_opaque_field_places = try self.mergePlaceLists(state.allocs[dst_aidx].stored_opaque_field_places, src_state.stored_opaque_field_places);
                const m_ssp = try self.mergeStoredSplitPairs(state.allocs[dst_aidx].stored_split_pairs, src_state.stored_split_pairs);
                state.allocs[dst_aidx].stored_split_pairs = m_ssp.items;
                state.allocs[dst_aidx].stored_borrows = try self.mergeBorrowLists(state.allocs[dst_aidx].stored_borrows, src_state.stored_borrows);
                state.allocs[dst_aidx].out_slice_paths = try self.mergeOutSlicePaths(state.allocs[dst_aidx].out_slice_paths, src_state.out_slice_paths);
            }
            if (self.allocChildType(src_aidx)) |src_ty| {
                if (typeContainsMultiArrayList(src_ty, self.zcu)) {
                    var mal_sb: std.ArrayList(Borrow) = .empty;
                    try self.collectMultiArrayListAliasBorrows(src_ty, sp, .{ 0, 0, 0, 0, 0, 0, 0, 0 }, 0, null, &mal_sb, 0);
                    if (mal_sb.items.len > 0) {
                        state.allocs[dst_aidx].stored_borrows = try self.mergeBorrowLists(state.allocs[dst_aidx].stored_borrows, mal_sb.items);
                    }
                }
            }
            return;
        }

        const src_built_opt: ?BuiltStoredPath = if (src_whole)
            .{ .slot_ty = self.allocChildType(src_aidx) }
        else
            self.buildStoredPathForPlace(src_aidx, sp);
        const dst_built_opt: ?BuiltStoredPath = if (dst_whole)
            .{ .slot_ty = self.allocChildType(dst_aidx) }
        else
            self.buildStoredPathForPlace(dst_aidx, dp);

        const same_slot_ty = if (src_built_opt != null and dst_built_opt != null and
            src_built_opt.?.slot_ty != null and dst_built_opt.?.slot_ty != null)
            unwrapOptAndErr(src_built_opt.?.slot_ty.?, self.zcu).toIntern() ==
                unwrapOptAndErr(dst_built_opt.?.slot_ty.?, self.zcu).toIntern()
        else
            false;

        if (same_slot_ty) {
            const dst_built = dst_built_opt.?;
            var remapped_sb: std.ArrayList(Borrow) = .empty;
            for (src_state.stored_borrows) |sb| {
                const m = if (src_whole)
                    StoredPathMatch{ .matched = true, .rem_path = sb.stored_field_path, .rem_len = sb.stored_field_len }
                else
                    self.matchStoredPathAtPlace(src_aidx, sb.stored_field_path, sb.stored_field_len, sp, sb.is_opaque_composite, true);
                if (!m.matched) continue;
                var remapped = sb;
                remapped.stored_field_path = m.rem_path;
                remapped.stored_field_len = m.rem_len;
                if (sb.is_opaque_composite and m.rem_len == 0) {
                    remapped.is_opaque_composite = true;
                }
                try self.appendRemappedPathBorrow(&remapped_sb, dst_built.path, dst_built.len, remapped, false);
            }
            if (src_whole) {
                for (src_state.stored_opaque_field_places) |op| {
                    try remapped_sb.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = null,
                        .place = op,
                        .is_mut = true,
                        .is_slice = true,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_field_path = dst_built.path,
                        .stored_field_len = dst_built.len,
                        .is_opaque_composite = true,
                    });
                }
            }
            if (src_built_opt.?.slot_ty) |st| {
                if (typeContainsMultiArrayList(st, self.zcu)) {
                    try self.collectMultiArrayListAliasBorrows(st, sp, dst_built.path, dst_built.len, null, &remapped_sb, 0);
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
                const m = if (src_whole)
                    StoredPathMatch{ .matched = true, .rem_path = sfp.field_path, .rem_len = sfp.field_len }
                else
                    self.matchStoredPathAtPlace(src_aidx, sfp.field_path, sfp.field_len, sp, false, true);
                if (!m.matched) continue;
                if (@as(usize, dst_built.len) + @as(usize, m.rem_len) <= dst_built.path.len) {
                    var full_path = dst_built.path;
                    for (0..m.rem_len) |i| {
                        full_path[dst_built.len + i] = m.rem_path[i];
                    }
                    try remapped_fp.append(self.arena, .{
                        .field_path = full_path,
                        .field_len = dst_built.len + m.rem_len,
                        .place = sfp.place,
                    });
                }
            }
            if (remapped_fp.items.len > 0) {
                state.allocs[dst_aidx].stored_field_places = try self.mergeStoredFieldPlaces(
                    state.allocs[dst_aidx].stored_field_places,
                    remapped_fp.items,
                );
            }

            var remapped_ssp: std.ArrayList(StoredSplitPair) = .empty;
            for (src_state.stored_split_pairs) |ssp| {
                const m = if (src_whole)
                    StoredPathMatch{ .matched = true, .rem_path = ssp.field_path, .rem_len = ssp.field_len }
                else
                    self.matchStoredPathAtPlace(src_aidx, ssp.field_path, ssp.field_len, sp, false, true);
                if (!m.matched) continue;
                if (@as(usize, dst_built.len) + @as(usize, m.rem_len) <= dst_built.path.len) {
                    var full_path = dst_built.path;
                    for (0..m.rem_len) |i| {
                        full_path[dst_built.len + i] = m.rem_path[i];
                    }
                    try remapped_ssp.append(self.arena, .{
                        .field_path = full_path,
                        .field_len = dst_built.len + m.rem_len,
                        .pair = ssp.pair,
                    });
                }
            }
            if (remapped_ssp.items.len > 0) {
                const m_ssp = try self.mergeStoredSplitPairs(state.allocs[dst_aidx].stored_split_pairs, remapped_ssp.items);
                state.allocs[dst_aidx].stored_split_pairs = m_ssp.items;
            }

            var remapped_osp: std.ArrayList(FieldPath) = .empty;
            for (src_state.out_slice_paths) |osp| {
                const m = if (src_whole)
                    StoredPathMatch{ .matched = true, .rem_path = osp.path, .rem_len = osp.len }
                else
                    self.matchStoredPathAtPlace(src_aidx, osp.path, osp.len, sp, false, true);
                if (!m.matched) continue;
                var full: FieldPath = .{
                    .path = dst_built.path,
                    .len = @intCast(@min(@as(usize, dst_built.len) + @as(usize, m.rem_len), dst_built.path.len)),
                };
                const rem = full.len - dst_built.len;
                for (0..rem) |i| {
                    full.path[dst_built.len + i] = m.rem_path[i];
                }
                try remapped_osp.append(self.arena, full);
            }
            if (remapped_osp.items.len > 0) {
                state.allocs[dst_aidx].out_slice_paths = try self.mergeOutSlicePaths(
                    state.allocs[dst_aidx].out_slice_paths,
                    remapped_osp.items,
                );
            }
            return;
        }

        const dst_prefix: [8]u32 = if (dst_built_opt) |db| db.path else .{ 0, 0, 0, 0, 0, 0, 0, 0 };
        const dst_prefix_len: u8 = if (dst_built_opt) |db| db.len else 0;
        var opaque_sb: std.ArrayList(Borrow) = .empty;
        for (src_state.stored_borrows) |sb| {
            const m = if (src_whole)
                StoredPathMatch{ .matched = true }
            else
                self.matchStoredPathAtPlace(src_aidx, sb.stored_field_path, sb.stored_field_len, sp, sb.is_opaque_composite, true);
            if (!m.matched) continue;
            var copy = sb;
            copy.stored_field_path = dst_prefix;
            copy.stored_field_len = dst_prefix_len;
            copy.is_opaque_composite = true;
            try opaque_sb.append(self.arena, copy);
        }
        for (src_state.stored_opaque_field_places) |op| {
            try opaque_sb.append(self.arena, .{
                .def_inst = null,
                .parent_inst = null,
                .place = op,
                .is_mut = true,
                .is_slice = true,
                .scope_inst = null,
                .has_been_used = true,
                .loc = self.currentLoc(),
                .stored_field_path = dst_prefix,
                .stored_field_len = dst_prefix_len,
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
                    .stored_field_path = dst_prefix,
                    .stored_field_len = dst_prefix_len,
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
        state.allocs[dst_aidx].stored_opaque_field_places = try self.mergePlaceLists(
            state.allocs[dst_aidx].stored_opaque_field_places,
            src_state.stored_opaque_field_places,
        );
        if (src_whole) {
            state.allocs[dst_aidx].stored_opaque_field_places = try self.mergePlaceLists(
                state.allocs[dst_aidx].stored_opaque_field_places,
                src_state.stored_places,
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
        const src_has_mut_ptr = typeCanContainMutablePtrOrSlice(src_elem_ty, self.zcu);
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
                        const single = [1]Place{sp};
                        state.allocs[dst_aidx].stored_opaque_field_places = try self.mergePlaceLists(
                            state.allocs[dst_aidx].stored_opaque_field_places,
                            &single,
                        );
                        const sb = [1]Borrow{.{
                            .def_inst = null,
                            .parent_inst = rhs.toIndex(),
                            .place = sp,
                            .is_mut = src_has_mut_ptr,
                            .is_slice = true,
                            .scope_inst = null,
                            .has_been_used = true,
                            .loc = self.currentLoc(),
                            .stored_field_path = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
                            .stored_field_len = 0,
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
        base_path: [8]u32,
        base_len: u8,
        ref: Air.Inst.Ref,
        ref_ty: Type,
        allow_top_ptr_store: bool,
    ) Allocator.Error!void {
        const clamped_len: u8 = @min(base_len, @as(u8, base_path.len));
        var prefix_path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
        for (0..clamped_len) |i| {
            prefix_path[i] = base_path[i];
        }

        if (isStdZestStructType(ref_ty, self.zcu, "zest.OutSlice(")) {
            if (clamped_len == 0) state.allocs[aidx].is_out_slice = true;
            const osp_entry = [1]FieldPath{.{ .path = prefix_path, .len = clamped_len }};
            state.allocs[aidx].out_slice_paths = try self.mergeOutSlicePaths(state.allocs[aidx].out_slice_paths, &osp_entry);
        } else if (self.getOutSlicePaths(ref).len > 0) {
            const osp_entry = [1]FieldPath{.{ .path = prefix_path, .len = clamped_len }};
            state.allocs[aidx].out_slice_paths = try self.mergeOutSlicePaths(state.allocs[aidx].out_slice_paths, &osp_entry);
        }

        if (!allow_top_ptr_store and clamped_len == 0 and isTypedPtrOrSlice(ref_ty, self.zcu)) return;

        const ref_is_mal = isMultiArrayListStruct(ref_ty, self.zcu);
        var caps: std.ArrayList(CallArgPlace) = .empty;
        try self.collectCallArgPlaces(state, ref, ref_ty, &caps, 0, 0);
        if (caps.items.len > 0) {
            if (ref_is_mal) {
                var ps: std.ArrayList(Place) = .empty;
                for (caps.items) |cap| {
                    try ps.append(self.arena, cap.place);
                }
                try self.appendMalAliasBorrows(state, aidx, ref.toIndex(), prefix_path, clamped_len, ps.items);
            } else {
                var new_sb: std.ArrayList(Borrow) = .empty;
                for (caps.items) |cap| {
                    try new_sb.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = cap.ref.toIndex() orelse ref.toIndex(),
                        .place = cap.place,
                        .is_mut = cap.is_mut,
                        .is_slice = cap.is_slice,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_field_path = prefix_path,
                        .stored_field_len = clamped_len,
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
        base_path: [8]u32,
        base_len: u8,
        fb: Borrow,
        strip_first: bool,
    ) Allocator.Error!void {
        const start_i: usize = if (strip_first) 1 else 0;
        if (strip_first and (fb.stored_field_len == 0 or fb.stored_field_path[0] != 0)) {
            if (!fb.is_opaque_composite) return;
        }
        const sub_len: usize = if (fb.stored_field_len > start_i) fb.stored_field_len - start_i else 0;
        var copy = fb;
        copy.stored_field_path = base_path;
        if (@as(usize, base_len) + sub_len <= base_path.len) {
            for (0..sub_len) |i| {
                copy.stored_field_path[base_len + i] = fb.stored_field_path[start_i + i];
            }
            copy.stored_field_len = @intCast(@as(usize, base_len) + sub_len);
        } else {
            const rem = base_path.len - base_len;
            for (0..rem) |i| {
                copy.stored_field_path[base_len + i] = fb.stored_field_path[start_i + i];
            }
            copy.stored_field_len = @intCast(base_path.len);
            copy.is_opaque_composite = true;
        }
        try out.append(self.arena, copy);
    }

    fn storeSingleArrayElemRef(
        self: *Checker,
        state: *AnalysisState,
        aidx: u32,
        base_path: [8]u32,
        base_len: u8,
        ref: Air.Inst.Ref,
        elem_ty: Type,
        cur_pos: u32,
    ) Allocator.Error!void {
        if (ref.toIndex()) |ri| {
            if (self.inst_agg_elems.get(ri)) |elems| {
                if (elems.len == 1) {
                    return self.storeCompositeRef(
                        state,
                        aidx,
                        base_path,
                        base_len,
                        elems[0],
                        elem_ty,
                        true,
                        cur_pos,
                        0,
                    );
                }
            }
        }

        const elem_is_mal = isMultiArrayListStruct(elem_ty, self.zcu);
        const ofp = self.getOpaqueFieldPlaces(ref);
        if (ofp.len > 0) {
            if (elem_is_mal) {
                try self.appendMalAliasBorrows(state, aidx, ref.toIndex(), base_path, base_len, ofp);
            } else {
                const has_mut = typeCanContainMutablePtrOrSlice(elem_ty, self.zcu);
                var new_sb: std.ArrayList(Borrow) = .empty;
                for (ofp) |op| {
                    try new_sb.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = ref.toIndex(),
                        .place = op,
                        .is_mut = has_mut,
                        .is_slice = true,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_field_path = base_path,
                        .stored_field_len = base_len,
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
            var overflow_sb: std.ArrayList(Borrow) = .empty;
            for (nsps) |nssp| {
                if (nssp.field_len == 0 or nssp.field_path[0] != 0) continue;
                const sub_len = nssp.field_len - 1;
                if (@as(usize, base_len) + sub_len <= base_path.len) {
                    var full_path = base_path;
                    for (0..sub_len) |i| {
                        full_path[base_len + i] = nssp.field_path[1 + i];
                    }
                    try remapped_nsps.append(self.arena, .{
                        .field_path = full_path,
                        .field_len = @intCast(@as(usize, base_len) + sub_len),
                        .pair = nssp.pair,
                    });
                } else {
                    var trunc_path = base_path;
                    const rem = base_path.len - base_len;
                    for (0..rem) |i| {
                        trunc_path[base_len + i] = nssp.field_path[1 + i];
                    }
                    for (nssp.pair.left) |lp| {
                        try overflow_sb.append(self.arena, .{
                            .def_inst = null,
                            .parent_inst = ref.toIndex(),
                            .place = lp,
                            .is_mut = nssp.pair.is_mut,
                            .is_slice = true,
                            .scope_inst = null,
                            .has_been_used = true,
                            .loc = self.currentLoc(),
                            .stored_field_path = trunc_path,
                            .stored_field_len = @intCast(base_path.len),
                            .is_opaque_composite = true,
                        });
                    }
                    for (nssp.pair.right) |rp| {
                        try overflow_sb.append(self.arena, .{
                            .def_inst = null,
                            .parent_inst = ref.toIndex(),
                            .place = rp,
                            .is_mut = nssp.pair.is_mut,
                            .is_slice = true,
                            .scope_inst = null,
                            .has_been_used = true,
                            .loc = self.currentLoc(),
                            .stored_field_path = trunc_path,
                            .stored_field_len = @intCast(base_path.len),
                            .is_opaque_composite = true,
                        });
                    }
                }
            }
            if (remapped_nsps.items.len > 0) {
                const m_ssp = try self.mergeStoredSplitPairs(state.allocs[aidx].stored_split_pairs, remapped_nsps.items);
                state.allocs[aidx].stored_split_pairs = m_ssp.items;
            }
            if (overflow_sb.items.len > 0) {
                state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                    state.allocs[aidx].stored_borrows,
                    overflow_sb.items,
                );
            }
        }

        const fbs = self.getFieldBorrows(ref);
        if (fbs.len > 0) {
            var remapped_fbs: std.ArrayList(Borrow) = .empty;
            for (fbs) |fb| {
                try self.appendRemappedPathBorrow(&remapped_fbs, base_path, base_len, fb, true);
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
            var remapped_osps: std.ArrayList(FieldPath) = .empty;
            for (osps) |osp| {
                if (osp.len == 0 or osp.path[0] != 0) continue;
                const sub_len = osp.len - 1;
                var full: FieldPath = .{ .path = base_path, .len = @intCast(@min(@as(usize, base_len) + sub_len, base_path.len)) };
                const rem = full.len - base_len;
                for (0..rem) |i| {
                    full.path[base_len + i] = osp.path[1 + i];
                }
                try remapped_osps.append(self.arena, full);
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
        base_path: [8]u32,
        base_len: u8,
        ref: Air.Inst.Ref,
        ref_ty: Type,
        allow_top_ptr_store: bool,
        cur_pos: u32,
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 8) {
            return self.storeOpaqueCompositeRef(
                state,
                aidx,
                base_path,
                base_len,
                ref,
                ref_ty,
                allow_top_ptr_store,
            );
        }
        const ip = &self.zcu.intern_pool;
        const alloc_inst = self.allocs.items[aidx].inst;

        if (self.getSplitPair(ref)) |sp| {
            const entry = [1]StoredSplitPair{.{
                .field_path = base_path,
                .field_len = base_len,
                .pair = sp,
            }};
            const m_ssp = try self.mergeStoredSplitPairs(state.allocs[aidx].stored_split_pairs, &entry);
            state.allocs[aidx].stored_split_pairs = m_ssp.items;
            if (depth == 0 and base_len == 0) {
                if (ref.toIndex()) |ri| {
                    try self.inst_borrow_parent.put(self.arena, alloc_inst, ri);
                }
            }
            var new_sb: std.ArrayList(Borrow) = .empty;
            try self.appendSplitSideBorrows(&new_sb, sp.left, sp.is_mut, ref.toIndex(), base_path, base_len, 0);
            try self.appendSplitSideBorrows(&new_sb, sp.right, sp.is_mut, ref.toIndex(), base_path, base_len, 1);
            state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                state.allocs[aidx].stored_borrows,
                new_sb.items,
            );
            if (depth == 0 and base_len == 0 and self.cur_is_zest and self.isLiveInFuture(alloc_inst, cur_pos)) {
                for (new_sb.items) |item| {
                    var live_b = item;
                    live_b.def_inst = alloc_inst;
                    live_b.scope_inst = self.currentScopeInst();
                    try state.borrows.append(self.arena, live_b);
                }
            }
        }

        if (isStdZestStructType(ref_ty, self.zcu, "zest.OutSlice(")) {
            if (base_len == 0) state.allocs[aidx].is_out_slice = true;
            const osp_entry = [1]FieldPath{.{ .path = base_path, .len = base_len }};
            state.allocs[aidx].out_slice_paths = try self.mergeOutSlicePaths(state.allocs[aidx].out_slice_paths, &osp_entry);

            const ref_places = try self.mergePlaceLists(self.getPlaces(ref), self.getOpaqueFieldPlaces(ref));
            if (ref_places.len > 0) {
                var new_fp: std.ArrayList(StoredPlace) = .empty;
                var new_sb: std.ArrayList(Borrow) = .empty;
                for (ref_places) |rp| {
                    try new_fp.append(self.arena, .{
                        .field_path = base_path,
                        .field_len = base_len,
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
                        .stored_field_path = base_path,
                        .stored_field_len = base_len,
                        .is_opaque_composite = true,
                    });
                }
                state.allocs[aidx].stored_field_places = try self.mergeStoredFieldPlaces(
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
            if (isMultiArrayListStruct(ref_ty, self.zcu)) {
                try self.appendMalAliasBorrows(state, aidx, ref.toIndex(), base_path, base_len, ofp);
            } else {
                const is_readonly_mal = if (ref.toIndex()) |ri| self.readonly_mal_insts.contains(ri) else false;
                const has_mut = !is_readonly_mal and typeCanContainMutablePtrOrSlice(ref_ty, self.zcu);
                var new_sb: std.ArrayList(Borrow) = .empty;
                for (ofp) |op| {
                    try new_sb.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = ref.toIndex(),
                        .place = op,
                        .is_mut = has_mut,
                        .is_slice = true,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_field_path = base_path,
                        .stored_field_len = base_len,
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
            var overflow_sb: std.ArrayList(Borrow) = .empty;
            for (nsps) |nssp| {
                if (@as(usize, base_len) + @as(usize, nssp.field_len) <= base_path.len) {
                    var full_path = base_path;
                    for (0..nssp.field_len) |i| {
                        full_path[base_len + i] = nssp.field_path[i];
                    }
                    try remapped_nsps.append(self.arena, .{
                        .field_path = full_path,
                        .field_len = base_len + nssp.field_len,
                        .pair = nssp.pair,
                    });
                } else {
                    var trunc_path = base_path;
                    const rem = base_path.len - base_len;
                    for (0..rem) |i| {
                        trunc_path[base_len + i] = nssp.field_path[i];
                    }
                    for (nssp.pair.left) |lp| {
                        try overflow_sb.append(self.arena, .{
                            .def_inst = null,
                            .parent_inst = ref.toIndex(),
                            .place = lp,
                            .is_mut = nssp.pair.is_mut,
                            .is_slice = true,
                            .scope_inst = null,
                            .has_been_used = true,
                            .loc = self.currentLoc(),
                            .stored_field_path = trunc_path,
                            .stored_field_len = @intCast(base_path.len),
                            .is_opaque_composite = true,
                        });
                    }
                    for (nssp.pair.right) |rp| {
                        try overflow_sb.append(self.arena, .{
                            .def_inst = null,
                            .parent_inst = ref.toIndex(),
                            .place = rp,
                            .is_mut = nssp.pair.is_mut,
                            .is_slice = true,
                            .scope_inst = null,
                            .has_been_used = true,
                            .loc = self.currentLoc(),
                            .stored_field_path = trunc_path,
                            .stored_field_len = @intCast(base_path.len),
                            .is_opaque_composite = true,
                        });
                    }
                }
            }
            if (remapped_nsps.items.len > 0) {
                const m_ssp = try self.mergeStoredSplitPairs(state.allocs[aidx].stored_split_pairs, remapped_nsps.items);
                state.allocs[aidx].stored_split_pairs = m_ssp.items;
            }
            if (overflow_sb.items.len > 0) {
                state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                    state.allocs[aidx].stored_borrows,
                    overflow_sb.items,
                );
            }
        }

        const fbs = self.getFieldBorrows(ref);
        if (fbs.len > 0) {
            var remapped_fbs: std.ArrayList(Borrow) = .empty;
            for (fbs) |fb| {
                try self.appendRemappedPathBorrow(&remapped_fbs, base_path, base_len, fb, false);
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
            var remapped_osps: std.ArrayList(FieldPath) = .empty;
            for (osps) |osp| {
                var full: FieldPath = .{
                    .path = base_path,
                    .len = @intCast(@min(@as(usize, base_len) + @as(usize, osp.len), base_path.len)),
                };
                const rem = full.len - base_len;
                for (0..rem) |i| {
                    full.path[base_len + i] = osp.path[i];
                }
                try remapped_osps.append(self.arena, full);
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
                        .is_slice = unwrapOptAndErr(ref_ty, self.zcu).isSlice(self.zcu) or rp.slice_range != null or rp.range_unanchored,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_field_path = base_path,
                        .stored_field_len = base_len,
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
            if (self.inst_agg_elems.get(ri)) |elems| {
                if (base_len < base_path.len) {
                    const is_union_init = self.air.instructions.items(.tag)[@backingInt(ri)] == .union_init;
                    const union_field_idx: u32 = if (is_union_init)
                        self.air.extraData(Air.UnionInit, self.air.instructions.items(.data)[@backingInt(ri)].ty_pl.payload).data.field_index
                    else
                        0;
                    const u_ref_ty = unwrapOptAndErr(ref_ty, self.zcu);
                    const raw_arity = self.aggTypeArity(ref_ty, elems.len);
                    const arity: usize = if (raw_arity > 0 and elems.len % raw_arity == 0) raw_arity else elems.len;
                    for (elems, 0..) |el, ei| {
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
                        var sub_path = base_path;
                        sub_path[base_len] = field_idx;
                        const sub_len = base_len + 1;
                        try self.storeCompositeRef(
                            state,
                            aidx,
                            sub_path,
                            sub_len,
                            el,
                            elem_ty,
                            allow_top_ptr_store,
                            cur_pos,
                            depth + 1,
                        );
                    }
                } else {
                    try self.storeOpaqueCompositeRef(
                        state,
                        aidx,
                        base_path,
                        base_len,
                        ref,
                        ref_ty,
                        allow_top_ptr_store,
                    );
                }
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
                        try self.setInstPlace(inst, .{
                            .root = .{ .param = data.arg.zir_param_index },
                        });
                    } else if (isMultiArrayListStruct(ty, self.zcu) or
                        isMultiArrayListSliceStruct(unwrapOptAndErr(ty, self.zcu), self.zcu))
                    {
                        try self.inst_arg_ptr.put(self.arena, inst, true);
                        const single = try self.arena.alloc(Place, 1);
                        single[0] = .{ .root = .{ .param = data.arg.zir_param_index } };
                        try self.inst_opaque_field_places.put(self.arena, inst, single);
                    }
                },
                .runtime_nav_ptr => {
                    try self.inst_global_ptr.put(self.arena, inst, data.ty_nav.nav);
                    try self.setInstPlace(inst, .{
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
                    try self.setEscape(inst, self.getEscape(op));
                    if (self.isArgPtr(op)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(op)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (self.getSplitPair(op)) |sp| try self.inst_split_pair.put(self.arena, inst, sp);
                    const nsp = self.getNestedSplitPairs(op);
                    if (nsp.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, nsp);
                    const fb = self.getFieldBorrows(op);
                    if (fb.len > 0) try self.inst_field_borrows.put(self.arena, inst, fb);
                    const osp = self.getOutSlicePaths(op);
                    if (osp.len > 0) try self.inst_out_slice_paths.put(self.arena, inst, osp);
                    const ofp = self.getOpaqueFieldPlaces(op);
                    if (ofp.len > 0) try self.inst_opaque_field_places.put(self.arena, inst, ofp);
                    if (op.toIndex()) |op_inst| {
                        try self.inst_borrow_parent.put(self.arena, inst, op_inst);
                        if (self.inst_agg_elems.get(op_inst)) |elems| {
                            try self.inst_agg_elems.put(self.arena, inst, elems);
                        }
                        if (typeCanContainPtrOrSlice(air.typeOfIndex(inst, ip), self.zcu)) {
                            if (self.inst_alloc_borrow_src.get(op_inst)) |src_aidx| {
                                try self.inst_alloc_borrow_src.put(self.arena, inst, src_aidx);
                            }
                        }
                    }

                    const base_places = self.getPlaces(op);
                    if (base_places.len > 0) {
                        const res_ty = air.typeOfIndex(inst, ip);
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = base_place;
                            if (tag == .ptr_cast) {
                                if (res_ty.zigTypeTag(self.zcu) == .pointer) {
                                    const ptr_info = res_ty.ptrInfo(self.zcu);
                                    if (ptr_info.flags.size == .many) {
                                        if (new_place.last_range_is_elem_subarray) {
                                            new_place = new_place.promoteSliceRange();
                                        }
                                        if (new_place.range_unanchored) {
                                            new_place.slice_range = null;
                                            new_place.has_pending_offset = false;
                                            new_place.pending_elem_offset = null;
                                        } else if (!new_place.has_pending_offset) {
                                            new_place.has_pending_offset = true;
                                            new_place.pending_elem_offset = if (new_place.slice_range) |sr| sr.start else 0;
                                        }
                                    } else if (ptr_info.flags.size == .one) {
                                        const child = Type.fromInterned(ptr_info.child);
                                        if (child.zigTypeTag(self.zcu) == .array and new_place.has_pending_offset and !new_place.range_unanchored) {
                                            const arr_len = child.arrayLen(self.zcu);
                                            const s = new_place.pending_elem_offset;
                                            new_place.slice_range = .{
                                                .start = s,
                                                .end = if (s) |sv| sv +| arr_len else null,
                                            };
                                            new_place.last_range_is_elem_subarray = false;
                                            new_place.has_pending_offset = false;
                                        }
                                    }
                                }
                            } else if (tag == .array_to_slice) {
                                if (new_place.last_range_is_elem_subarray) {
                                    new_place = new_place.promoteSliceRange();
                                }
                                if (new_place.range_unanchored) {
                                    new_place.slice_range = null;
                                    new_place.has_pending_offset = false;
                                    new_place.pending_elem_offset = null;
                                } else if (new_place.slice_range == null) {
                                    const op_ty = air.typeOf(op, ip);
                                    if (op_ty.zigTypeTag(self.zcu) == .pointer) {
                                        const child = op_ty.childType(self.zcu);
                                        if (child.zigTypeTag(self.zcu) == .array) {
                                            new_place.slice_range = .{
                                                .start = 0,
                                                .end = child.arrayLen(self.zcu),
                                            };
                                            new_place.last_range_is_elem_subarray = false;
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
                        if (self.cur_is_zest and (tag == .ptr_cast or tag == .bit_cast or tag == .addrspace_cast) and
                            base_places.len == 1 and
                            first_base.root == .local_alloc and first_base.field_len == 0 and
                            first_base.root.local_alloc < state.allocs.len and
                            first_base.root.local_alloc < self.allocs.items.len and
                            !self.allocs.items[first_base.root.local_alloc].has_dbg_name and
                            state.allocs[first_base.root.local_alloc].stored_borrows.len > 0 and
                            self.isLiveInFuture(inst, cur_pos))
                        {
                            entered_spill_prop = true;
                            const spill_aidx = first_base.root.local_alloc;
                            if (self.isUnnamedCompilerParamSpillCast(inst, res_ty, spill_aidx, state.allocs[spill_aidx].stored_borrows)) {
                                const src_aidx = state.allocs[spill_aidx].spill_src_alloc orelse spill_aidx;
                                try self.inst_alloc_borrow_src.put(self.arena, inst, src_aidx);
                            } else {
                                const is_named_const_spill = self.dbg_val_named_insts.contains(inst) and self.ptrTypeForcesReadonly(res_ty);
                                var propagated = false;
                                for (state.allocs[spill_aidx].stored_borrows) |sb| {
                                    if (sb.is_mal_alias) continue;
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
                                        .is_mut = if (is_named_const_spill) false else sb.is_mut,
                                        .is_slice = sb.is_slice,
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = true,
                                        .loc = sb.loc,
                                        .spill_origin_inst = sb.parent_inst,
                                    });
                                }
                                if (!propagated and self.ptrTypeForcesReadonly(res_ty)) {
                                    entered_spill_prop = false;
                                }
                            }
                        }
                        if (!entered_spill_prop and self.cur_is_zest and tag != .error_cast and
                            unwrapped_res.zigTypeTag(self.zcu) == .pointer and
                            unwrapped_res.ptrSize(self.zcu) != .many and
                            isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const op_is_readonly_mal = if (op.toIndex()) |oi| self.readonly_mal_insts.contains(oi) else false;
                            if (op_is_readonly_mal) {
                                try self.readonly_mal_insts.put(self.arena, inst, {});
                            }
                            const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                            const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| air.unwrapCall(cc).args[0] else null;
                            const is_mut = !op_is_readonly_mal and copy_src_call == null and isMutablePtrOrSlice(res_ty, self.zcu);
                            if (!(is_mut and self.isImmediateReadOnlyCoercionChain(inst, cur_pos))) {
                                self.pruneDeadBorrows(state, cur_pos);
                                for (out_places.items) |new_place| {
                                    if (isUnadornedOwnedCallBuf(new_place)) continue;
                                    const is_slice = unwrapped_res.isSlice(self.zcu) or new_place.slice_range != null or new_place.range_unanchored;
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
                                    if (isUnadornedOwnedCallBuf(new_place)) continue;
                                    const is_slice = unwrapped_res.isSlice(self.zcu) or new_place.slice_range != null or new_place.range_unanchored;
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
                    try self.setEscape(inst, self.getEscape(op));
                    if (self.isArgPtr(op)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(op)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (op.toIndex()) |op_inst| try self.inst_borrow_parent.put(self.arena, inst, op_inst);
                    const base_places = self.getPlaces(op);
                    if (base_places.len > 0) {
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = if (base_place.last_range_is_elem_subarray)
                                base_place.promoteSliceRange()
                            else
                                base_place;
                            if (new_place.range_unanchored) {
                                new_place.slice_range = null;
                                new_place.has_pending_offset = false;
                                new_place.pending_elem_offset = null;
                            } else {
                                new_place.has_pending_offset = true;
                                new_place.pending_elem_offset = if (new_place.slice_range) |sr| sr.start else 0;
                            }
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

                    try self.setEscape(inst, self.getEscape(op));
                    if (self.isArgPtr(op)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(op)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (op.toIndex()) |op_inst| try self.inst_borrow_parent.put(self.arena, inst, op_inst);

                    const base_places = self.getPlaces(op);
                    if (base_places.len > 0) {
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = if (base_place.slice_range != null or base_place.range_unanchored)
                                base_place.promoteSliceRange()
                            else
                                base_place;
                            if (new_place.field_len < new_place.field_path.len) {
                                new_place.field_path[new_place.field_len] = field_idx;
                                new_place.field_len += 1;
                            } else {
                                new_place.field_truncated = true;
                            }
                            try out_places.append(self.arena, new_place);
                        }
                        try self.setInstPlaces(inst, out_places.items);

                        const res_ty = air.typeOfIndex(inst, ip);
                        const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                        const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| air.unwrapCall(cc).args[0] else null;
                        const is_mut = isMutablePtrOrSlice(res_ty, self.zcu) and copy_src_call == null and !self.isUnnamedSliceFieldPtrReadOnly(inst);
                        if (self.cur_is_zest and isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoadChain(inst, cur_pos) and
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
                    try self.setEscape(inst, self.getEscape(bin.lhs));
                    if (self.isArgPtr(bin.lhs)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(bin.lhs)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (bin.lhs.toIndex()) |lhs_inst| try self.inst_borrow_parent.put(self.arena, inst, lhs_inst);
                    const base_places = self.getPlaces(bin.lhs);
                    if (base_places.len > 0) {
                        const delta = getConstU64(self.zcu, bin.rhs);
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = base_place;
                            if (new_place.range_unanchored) {
                                new_place.slice_range = null;
                                new_place.has_pending_offset = false;
                                new_place.pending_elem_offset = null;
                            } else {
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
                            }
                            try out_places.append(self.arena, new_place);
                        }
                        try self.setInstPlaces(inst, out_places.items);
                    }
                },
                .slice => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.setEscape(inst, self.getEscape(bin.lhs));
                    if (self.isArgPtr(bin.lhs)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(bin.lhs)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (bin.lhs.toIndex()) |lhs_inst| try self.inst_borrow_parent.put(self.arena, inst, lhs_inst);
                    const base_places = self.getPlaces(bin.lhs);
                    if (base_places.len > 0) {
                        const len_const = getConstU64(self.zcu, bin.rhs);
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = if (base_place.last_range_is_elem_subarray)
                                base_place.promoteSliceRange()
                            else
                                base_place;
                            if (new_place.range_unanchored) {
                                new_place.slice_range = null;
                                new_place.has_pending_offset = false;
                                new_place.pending_elem_offset = null;
                            } else {
                                const s = if (new_place.has_pending_offset)
                                    new_place.pending_elem_offset
                                else if (new_place.slice_range) |sr|
                                    sr.start
                                else
                                    null;
                                new_place.slice_range = .{
                                    .start = s,
                                    .end = if (s != null and len_const != null) s.? +| len_const.? else null,
                                };
                                new_place.has_pending_offset = false;
                            }
                            new_place.last_range_is_elem_subarray = false;
                            try out_places.append(self.arena, new_place);
                        }
                        try self.setInstPlaces(inst, out_places.items);

                        const res_ty = air.typeOfIndex(inst, ip);
                        const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                        const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| air.unwrapCall(cc).args[0] else null;
                        const is_mut = isMutablePtrOrSlice(res_ty, self.zcu) and copy_src_call == null;
                        if (self.cur_is_zest and isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoadChain(inst, cur_pos) and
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
                    try self.setEscape(inst, self.getEscape(bin.lhs));
                    if (self.isArgPtr(bin.lhs)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(bin.lhs)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (bin.lhs.toIndex()) |lhs_inst| try self.inst_borrow_parent.put(self.arena, inst, lhs_inst);

                    const res_ty = air.typeOfIndex(inst, ip);
                    const is_subarray = isTypedPtrOrSlice(res_ty, self.zcu) and
                        unwrapOptAndErr(res_ty, self.zcu).childType(self.zcu).zigTypeTag(self.zcu) == .array;
                    const base_places = self.getPlaces(bin.lhs);
                    if (base_places.len > 0) {
                        const idx_const = getConstU64(self.zcu, bin.rhs);
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |bp| {
                            var new_place = if (bp.last_range_is_elem_subarray)
                                bp.promoteSliceRange()
                            else
                                bp;
                            if (new_place.range_unanchored) {
                                new_place.slice_range = null;
                                new_place.has_pending_offset = false;
                                new_place.pending_elem_offset = null;
                            } else {
                                const base_start: ?u64 = if (new_place.slice_range) |sr|
                                    sr.start
                                else if (new_place.has_pending_offset)
                                    new_place.pending_elem_offset
                                else
                                    0;
                                if (base_start != null and idx_const != null) {
                                    const elem = base_start.? +| idx_const.?;
                                    new_place.slice_range = .{ .start = elem, .end = elem +| 1 };
                                } else {
                                    new_place.slice_range = .{ .start = null, .end = null };
                                }
                                new_place.has_pending_offset = false;
                            }
                            new_place.last_range_is_elem_subarray = is_subarray;
                            try out_places.append(self.arena, new_place);
                        }
                        try self.setInstPlaces(inst, out_places.items);

                        const is_mut = isMutablePtrOrSlice(res_ty, self.zcu);
                        if (self.cur_is_zest and isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoadChain(inst, cur_pos) and
                            !(is_mut and self.isImmediateReadOnlyCoercionChain(inst, cur_pos)) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const is_two_phase = is_mut and self.isTwoPhaseCandidate(inst, cur_pos);
                            self.pruneDeadBorrows(state, cur_pos);
                            for (out_places.items) |new_place| {
                                const is_slice = new_place.slice_range != null or new_place.range_unanchored;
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
                                const is_slice = new_place.slice_range != null or new_place.range_unanchored;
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
                    const merged = try self.mergeEscapeLists(self.getEscape(bin.lhs), self.getEscape(bin.rhs));
                    try self.setEscape(inst, merged);
                    const merged_p = try self.mergePlaceLists(self.getPlaces(bin.lhs), self.getPlaces(bin.rhs));
                    try self.setInstPlaces(inst, merged_p);
                    const merged_ofp = try self.mergePlaceLists(self.getOpaqueFieldPlaces(bin.lhs), self.getOpaqueFieldPlaces(bin.rhs));
                    if (merged_ofp.len > 0) try self.inst_opaque_field_places.put(self.arena, inst, merged_ofp);
                    if (try self.mergeSplitPairs(self.getSplitPair(bin.lhs), self.getSplitPair(bin.rhs))) |sp| {
                        try self.inst_split_pair.put(self.arena, inst, sp);
                    }
                    const m_nsp = try self.mergeStoredSplitPairs(self.getNestedSplitPairs(bin.lhs), self.getNestedSplitPairs(bin.rhs));
                    if (m_nsp.items.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, m_nsp.items);
                    const merged_fb = try self.mergeBorrowLists(self.getFieldBorrows(bin.lhs), self.getFieldBorrows(bin.rhs));
                    if (merged_fb.len > 0) try self.inst_field_borrows.put(self.arena, inst, merged_fb);
                    const merged_osp = try self.mergeOutSlicePaths(self.getOutSlicePaths(bin.lhs), self.getOutSlicePaths(bin.rhs));
                    if (merged_osp.len > 0) try self.inst_out_slice_paths.put(self.arena, inst, merged_osp);
                    const l_agg = if (bin.lhs.toIndex()) |li| (self.inst_agg_elems.get(li) orelse &.{}) else &.{};
                    const r_agg = if (bin.rhs.toIndex()) |ri| (self.inst_agg_elems.get(ri) orelse &.{}) else &.{};
                    if (l_agg.len > 0 or r_agg.len > 0) {
                        const sel_ty = air.typeOfIndex(inst, ip);
                        const arity = self.aggTypeArity(sel_ty, @max(l_agg.len, r_agg.len));
                        const merged_agg = try self.mergeRefChunks(l_agg, r_agg, arity);
                        if (merged_agg.len > 0) try self.inst_agg_elems.put(self.arena, inst, merged_agg);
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

                    if (self.cur_is_zest and self.isLiveInFuture(inst, cur_pos)) {
                        var elem_caps: std.ArrayList(CallArgPlace) = .empty;
                        for (elems) |elem| {
                            try self.collectCallArgPlaces(state, elem, air.typeOf(elem, ip), &elem_caps, 0, 0);
                        }
                        if (report_errors) {
                            for (elem_caps.items, 0..) |ai, i| {
                                for (elem_caps.items[i + 1 ..]) |aj| {
                                    if (ai.arg_pos == aj.arg_pos and
                                        ai.chunk_root != null and ai.chunk_root == aj.chunk_root and
                                        ai.chunk_idx != aj.chunk_idx) continue;
                                    if (!ai.is_mut and !aj.is_mut) continue;
                                    if (!placesOverlap(ai.place, aj.place)) continue;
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
                    try self.setEscape(inst, self.getEscape(ui.init));
                    const single = try self.arena.alloc(Air.Inst.Ref, 1);
                    single[0] = ui.init;
                    try self.inst_agg_elems.put(self.arena, inst, single);
                },
                .splat => {
                    const op = data.ty_op.operand;
                    try self.setEscape(inst, self.getEscape(op));
                    const single = try self.arena.alloc(Air.Inst.Ref, 1);
                    single[0] = op;
                    try self.inst_agg_elems.put(self.arena, inst, single);
                    if (self.isArgPtr(op)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(op)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                },
                .array_elem_val => {
                    const lhs = data.bin_op.lhs;
                    try self.setEscape(inst, self.getEscape(lhs));
                    const res_ty = air.typeOfIndex(inst, ip);
                    var out_esc: []const EscapeSource = &.{};
                    var out_places: []const Place = &.{};
                    var out_opaque_fp: []const Place = &.{};
                    var out_split: ?SplitPair = null;
                    var out_nested_sp: []const StoredSplitPair = &.{};
                    var out_field_borrows: []const Borrow = &.{};
                    var out_out_slice_paths: []const FieldPath = &.{};

                    const lhs_ofp = self.getOpaqueFieldPlaces(lhs);
                    if (lhs_ofp.len > 0) {
                        if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                            out_places = try self.mergePlaceLists(out_places, lhs_ofp);
                        } else if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                            out_opaque_fp = try self.mergePlaceLists(out_opaque_fp, lhs_ofp);
                        }
                    }

                    if (lhs.toIndex()) |agg_inst| {
                        const idx_opt = getConstU64(self.zcu, data.bin_op.rhs);
                        if (self.inst_nested_split_pairs.get(agg_inst)) |nsps| {
                            var shifted_nsps: std.ArrayList(StoredSplitPair) = .empty;
                            for (nsps) |nssp| {
                                if (nssp.field_len > 0 and (idx_opt == null or nssp.field_path[0] == idx_opt.?)) {
                                    if (nssp.field_len == 1) {
                                        out_split = try self.mergeSplitPairs(out_split, nssp.pair);
                                    } else {
                                        var shifted: StoredSplitPair = .{
                                            .field_len = nssp.field_len - 1,
                                            .pair = nssp.pair,
                                        };
                                        for (0..shifted.field_len) |i| {
                                            shifted.field_path[i] = nssp.field_path[i + 1];
                                        }
                                        try shifted_nsps.append(self.arena, shifted);
                                    }
                                }
                            }
                            if (shifted_nsps.items.len > 0) {
                                const m_nsp = try self.mergeStoredSplitPairs(out_nested_sp, shifted_nsps.items);
                                out_nested_sp = m_nsp.items;
                            }
                        }
                        if (self.inst_field_borrows.get(agg_inst)) |fbs| {
                            var shifted_fbs: std.ArrayList(Borrow) = .empty;
                            for (fbs) |fb| {
                                if (fb.stored_field_len > 0 and (idx_opt == null or fb.stored_field_path[0] == idx_opt.?)) {
                                    if (fb.stored_field_len == 1) {
                                        if (fb.is_opaque_composite) {
                                            if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                                const single = [1]Place{fb.place};
                                                out_places = try self.mergePlaceLists(out_places, &single);
                                            } else if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                                const single = [1]Place{fb.place};
                                                out_opaque_fp = try self.mergePlaceLists(out_opaque_fp, &single);
                                            }
                                        } else if (isTypedPtrOrSlice(res_ty, self.zcu) or
                                            isStdZestStructType(res_ty, self.zcu, "zest.OutSlice("))
                                        {
                                            const single = [1]Place{fb.place};
                                            out_places = try self.mergePlaceLists(out_places, &single);
                                        }
                                    } else {
                                        var shifted = fb;
                                        shifted.stored_field_len -= 1;
                                        for (0..shifted.stored_field_len) |i| {
                                            shifted.stored_field_path[i] = fb.stored_field_path[i + 1];
                                        }
                                        shifted.stored_field_path[shifted.stored_field_len] = 0;
                                        try shifted_fbs.append(self.arena, shifted);
                                    }
                                }
                            }
                            if (shifted_fbs.items.len > 0) {
                                out_field_borrows = try self.mergeBorrowLists(out_field_borrows, shifted_fbs.items);
                            }
                        }
                        if (self.inst_out_slice_paths.get(agg_inst)) |osps| {
                            var shifted_osps: std.ArrayList(FieldPath) = .empty;
                            for (osps) |osp| {
                                if (osp.len > 1 and (idx_opt == null or osp.path[0] == idx_opt.?)) {
                                    var shifted: FieldPath = .{ .len = osp.len - 1 };
                                    for (0..shifted.len) |i| {
                                        shifted.path[i] = osp.path[i + 1];
                                    }
                                    try shifted_osps.append(self.arena, shifted);
                                }
                            }
                            if (shifted_osps.items.len > 0) {
                                out_out_slice_paths = try self.mergeOutSlicePaths(out_out_slice_paths, shifted_osps.items);
                            }
                        }
                        if (self.inst_agg_elems.get(agg_inst)) |elems| {
                            const raw_arity = self.aggTypeArity(air.typeOf(lhs, ip), elems.len);
                            const arity: usize = if (raw_arity > 0 and elems.len % raw_arity == 0) raw_arity else elems.len;
                            if (idx_opt) |idx_u64| {
                                if (arity > 0 and idx_u64 < arity) {
                                    var k: usize = @intCast(idx_u64);
                                    while (k < elems.len) : (k += arity) {
                                        const elem = elems[k];
                                        out_esc = try self.mergeEscapeLists(out_esc, self.getEscape(elem));
                                        out_places = try self.mergePlaceLists(out_places, self.getPlaces(elem));
                                        out_opaque_fp = try self.mergePlaceLists(out_opaque_fp, self.getOpaqueFieldPlaces(elem));
                                        out_split = try self.mergeSplitPairs(out_split, self.getSplitPair(elem));
                                        const m_nsp = try self.mergeStoredSplitPairs(out_nested_sp, self.getNestedSplitPairs(elem));
                                        out_nested_sp = m_nsp.items;
                                        out_field_borrows = try self.mergeBorrowLists(out_field_borrows, self.getFieldBorrows(elem));
                                        out_out_slice_paths = try self.mergeOutSlicePaths(out_out_slice_paths, self.getOutSlicePaths(elem));
                                    }
                                }
                            } else {
                                for (elems) |elem| {
                                    out_esc = try self.mergeEscapeLists(out_esc, self.getEscape(elem));
                                    out_places = try self.mergePlaceLists(out_places, self.getPlaces(elem));
                                    out_opaque_fp = try self.mergePlaceLists(out_opaque_fp, self.getOpaqueFieldPlaces(elem));
                                    out_split = try self.mergeSplitPairs(out_split, self.getSplitPair(elem));
                                    const m_nsp = try self.mergeStoredSplitPairs(out_nested_sp, self.getNestedSplitPairs(elem));
                                    out_nested_sp = m_nsp.items;
                                    out_field_borrows = try self.mergeBorrowLists(out_field_borrows, self.getFieldBorrows(elem));
                                    out_out_slice_paths = try self.mergeOutSlicePaths(out_out_slice_paths, self.getOutSlicePaths(elem));
                                }
                            }
                        }
                    }

                    try self.setEscape(inst, out_esc);
                    try self.setInstPlaces(inst, out_places);
                    if (out_opaque_fp.len > 0) try self.inst_opaque_field_places.put(self.arena, inst, out_opaque_fp);
                    if (out_split) |sp| try self.inst_split_pair.put(self.arena, inst, sp);
                    if (out_nested_sp.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, out_nested_sp);
                    if (out_field_borrows.len > 0) try self.inst_field_borrows.put(self.arena, inst, out_field_borrows);
                    if (out_out_slice_paths.len > 0) try self.inst_out_slice_paths.put(self.arena, inst, out_out_slice_paths);
                },
                .agg_field_val => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    if (sf.struct_operand.toIndex()) |agg_inst| {
                        const res_ty = air.typeOfIndex(inst, ip);
                        var out_places: []const Place = &.{};
                        var out_opaque_fp: []const Place = &.{};
                        var out_esc: []const EscapeSource = self.getEscape(sf.struct_operand);
                        var out_arg = self.isArgPtr(sf.struct_operand);
                        var out_global = self.getGlobalNav(sf.struct_operand);
                        var out_split: ?SplitPair = null;
                        var out_nested_sp: std.ArrayList(StoredSplitPair) = .empty;
                        var out_field_borrows: std.ArrayList(Borrow) = .empty;
                        var out_out_slice_paths: std.ArrayList(FieldPath) = .empty;
                        var saw_split_part = false;
                        var split_is_mut = false;

                        if (self.inst_split_pair.get(agg_inst)) |sp| {
                            if (sf.field_index == 0 or sf.field_index == 1) {
                                const part_places = if (sf.field_index == 0) sp.left else sp.right;
                                out_places = try self.mergePlaceLists(out_places, part_places);
                                saw_split_part = true;
                                split_is_mut = sp.is_mut;
                            }
                        }
                        if (self.inst_opaque_field_places.get(agg_inst)) |ofp| {
                            if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                out_places = try self.mergePlaceLists(out_places, ofp);
                            } else if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                out_opaque_fp = try self.mergePlaceLists(out_opaque_fp, ofp);
                            }
                        }
                        if (self.inst_nested_split_pairs.get(agg_inst)) |nsps| {
                            for (nsps) |nssp| {
                                if (nssp.field_len > 0 and nssp.field_path[0] == sf.field_index) {
                                    if (nssp.field_len == 1) {
                                        out_split = try self.mergeSplitPairs(out_split, nssp.pair);
                                    } else {
                                        var shifted: StoredSplitPair = .{
                                            .field_len = nssp.field_len - 1,
                                            .pair = nssp.pair,
                                        };
                                        for (0..shifted.field_len) |i| {
                                            shifted.field_path[i] = nssp.field_path[i + 1];
                                        }
                                        try out_nested_sp.append(self.arena, shifted);
                                    }
                                }
                            }
                        }
                        if (self.inst_field_borrows.get(agg_inst)) |fbs| {
                            for (fbs) |fb| {
                                if (fb.stored_field_len > 0 and fb.stored_field_path[0] == sf.field_index) {
                                    if (fb.stored_field_len == 1) {
                                        if (fb.is_opaque_composite) {
                                            if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                                const single = [1]Place{fb.place};
                                                out_places = try self.mergePlaceLists(out_places, &single);
                                            } else if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                                const single = [1]Place{fb.place};
                                                out_opaque_fp = try self.mergePlaceLists(out_opaque_fp, &single);
                                            }
                                        } else if (isTypedPtrOrSlice(res_ty, self.zcu) or
                                            isStdZestStructType(res_ty, self.zcu, "zest.OutSlice("))
                                        {
                                            const single = [1]Place{fb.place};
                                            out_places = try self.mergePlaceLists(out_places, &single);
                                        }
                                    } else {
                                        var shifted = fb;
                                        shifted.stored_field_len -= 1;
                                        for (0..shifted.stored_field_len) |i| {
                                            shifted.stored_field_path[i] = fb.stored_field_path[i + 1];
                                        }
                                        shifted.stored_field_path[shifted.stored_field_len] = 0;
                                        try out_field_borrows.append(self.arena, shifted);
                                    }
                                }
                            }
                        }
                        if (self.inst_out_slice_paths.get(agg_inst)) |osps| {
                            for (osps) |osp| {
                                if (osp.len > 0 and osp.path[0] == sf.field_index) {
                                    var shifted: FieldPath = .{ .len = osp.len - 1 };
                                    for (0..shifted.len) |i| {
                                        shifted.path[i] = osp.path[i + 1];
                                    }
                                    try out_out_slice_paths.append(self.arena, shifted);
                                }
                            }
                        }
                        if (self.inst_agg_elems.get(agg_inst)) |elems| {
                            const raw_arity = self.aggTypeArity(air.typeOf(sf.struct_operand, ip), elems.len);
                            const arity: usize = if (raw_arity > 0 and elems.len % raw_arity == 0) raw_arity else elems.len;
                            if (arity > 0) {
                                for (elems, 0..) |elem, k| {
                                    if (k % arity == sf.field_index) {
                                        out_esc = try self.mergeEscapeLists(out_esc, self.getEscape(elem));
                                        out_places = try self.mergePlaceLists(out_places, self.getPlaces(elem));
                                        out_opaque_fp = try self.mergePlaceLists(out_opaque_fp, self.getOpaqueFieldPlaces(elem));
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
                                                 if (self.inst_alloc_borrow_src.get(ei)) |sa| {
                                                     try self.inst_alloc_borrow_src.put(self.arena, inst, sa);
                                                 }
                                             }
                                         }
                                    }
                                }
                            }
                        }

                        try self.setEscape(inst, out_esc);
                        if (out_arg) try self.inst_arg_ptr.put(self.arena, inst, true);
                        if (out_global) |gn| try self.inst_global_ptr.put(self.arena, inst, gn);
                        if (out_opaque_fp.len > 0) try self.inst_opaque_field_places.put(self.arena, inst, out_opaque_fp);
                        if (out_split) |sp| try self.inst_split_pair.put(self.arena, inst, sp);
                        if (out_nested_sp.items.len > 0) {
                            try self.inst_nested_split_pairs.put(self.arena, inst, out_nested_sp.items);
                        }
                        if (out_field_borrows.items.len > 0) {
                            try self.inst_field_borrows.put(self.arena, inst, out_field_borrows.items);
                        }
                        if (out_out_slice_paths.items.len > 0) {
                            try self.inst_out_slice_paths.put(self.arena, inst, out_out_slice_paths.items);
                        }
                        try self.inst_borrow_parent.put(self.arena, inst, agg_inst);

                        if (out_places.len > 0) {
                            try self.setInstPlaces(inst, out_places);
                            if (self.cur_is_zest and isTypedPtrOrSlice(res_ty, self.zcu) and
                                self.isLiveInFuture(inst, cur_pos) and
                                !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                            {
                                const is_mut = isMutablePtrOrSlice(res_ty, self.zcu);
                                self.pruneDeadBorrows(state, cur_pos);
                                for (out_places) |part_place| {
                                    const is_slice = saw_split_part or unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or part_place.slice_range != null or part_place.range_unanchored;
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
                                    const is_slice = saw_split_part or unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or part_place.slice_range != null or part_place.range_unanchored;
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

                        // Before checking rhs borrow conflicts, retire the overwritten slot's own prior stored_borrow/split_pair
                        if (!is_may_alias and dst_place.root == .local_alloc) {
                            const aidx = dst_place.root.local_alloc;
                            if (aidx < state.allocs.len) {
                                const built_opt = self.buildStoredPathForPlace(aidx, dst_place);
                                const alloc_inst = self.allocs.items[aidx].inst;
                                if (built_opt) |built| {
                                    if (built.len == 0) {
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
                                                if (sb.stored_field_len >= built.len and
                                                    fieldPathHasPrefix(built.path, built.len, sb.stored_field_path, sb.stored_field_len))
                                                {
                                                    continue;
                                                }
                                                try kept.append(self.arena, sb);
                                            }
                                            state.allocs[aidx].stored_borrows = kept.items;
                                        }
                                        var b_write: usize = 0;
                                        for (state.borrows.items) |b| {
                                            if (b.def_inst == alloc_inst and b.stored_field_len >= built.len and
                                                fieldPathHasPrefix(built.path, built.len, b.stored_field_path, b.stored_field_len))
                                            {
                                                continue;
                                            }
                                            state.borrows.items[b_write] = b;
                                            b_write += 1;
                                        }
                                        state.borrows.items.len = b_write;
                                        if (state.allocs[aidx].stored_field_places.len > 0) {
                                            var kept_fp: std.ArrayList(StoredPlace) = .empty;
                                            for (state.allocs[aidx].stored_field_places) |sfp| {
                                                if (sfp.field_len >= built.len and
                                                    fieldPathHasPrefix(built.path, built.len, sfp.field_path, sfp.field_len))
                                                {
                                                    continue;
                                                }
                                                try kept_fp.append(self.arena, sfp);
                                            }
                                            state.allocs[aidx].stored_field_places = kept_fp.items;
                                        }
                                        if (state.allocs[aidx].out_slice_paths.len > 0) {
                                            var kept_osp: std.ArrayList(FieldPath) = .empty;
                                            for (state.allocs[aidx].out_slice_paths) |osp| {
                                                if (osp.len >= built.len and
                                                    fieldPathHasPrefix(built.path, built.len, osp.path, osp.len))
                                                {
                                                    continue;
                                                }
                                                try kept_osp.append(self.arena, osp);
                                            }
                                            state.allocs[aidx].out_slice_paths = kept_osp.items;
                                        }
                                        if (state.allocs[aidx].stored_split_pairs.len > 0) {
                                            var kept_sp: std.ArrayList(StoredSplitPair) = .empty;
                                            var mat_sb: std.ArrayList(Borrow) = .empty;
                                            for (state.allocs[aidx].stored_split_pairs) |ssp| {
                                                if (ssp.field_len >= built.len and
                                                    fieldPathHasPrefix(built.path, built.len, ssp.field_path, ssp.field_len))
                                                {
                                                    continue;
                                                }
                                                if (ssp.field_len < built.len and
                                                    fieldPathHasPrefix(ssp.field_path, ssp.field_len, built.path, built.len))
                                                {
                                                    const side_idx = built.path[ssp.field_len];
                                                    if (side_idx == 0 or side_idx == 1) {
                                                        const other_side: u32 = 1 - side_idx;
                                                        const surviving = if (other_side == 0) ssp.pair.left else ssp.pair.right;
                                                        try self.appendSplitSideBorrows(&mat_sb, surviving, ssp.pair.is_mut, null, ssp.field_path, ssp.field_len, other_side);
                                                        if (built.len > ssp.field_len + 1) {
                                                            const partial = if (side_idx == 0) ssp.pair.left else ssp.pair.right;
                                                            try self.appendSplitSideBorrows(&mat_sb, partial, ssp.pair.is_mut, null, ssp.field_path, ssp.field_len, side_idx);
                                                        }
                                                        continue;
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
                    }

                    // If storing a typed pointer/slice into a named slot or partial field, check rhs for borrow conflicts
                    const rhs_ty = air.typeOf(rhs, ip);
                    if (isTypedPtrOrSlice(rhs_ty, self.zcu)) {
                        var should_check_rhs = dst_places.len == 0;
                        for (dst_places) |dp| {
                            if (dp.root != .local_alloc or
                                dp.field_len > 0 or
                                dp.slice_range != null or
                                dp.range_unanchored or
                                dp.outer_len > 0 or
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
                                    unwrapOptAndErr(rhs_ty, self.zcu).isSlice(self.zcu) or rp.slice_range != null or rp.range_unanchored,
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
                    const rhs_is_out_slice = isStdZestStructType(rhs_ty, self.zcu, "zest.OutSlice(");
                    const rhs_is_mal = isMultiArrayListStruct(rhs_ty, self.zcu);
                    const rhs_ofp = self.getOpaqueFieldPlaces(rhs);
                    for (dst_places) |dst_place| {
                        if (dst_place.root != .local_alloc) continue;
                        const aidx = dst_place.root.local_alloc;
                        if (aidx >= state.allocs.len) continue;
                        const rhs_esc = self.getEscape(rhs);
                        const is_whole = !is_may_alias and dst_place.field_len == 0 and dst_place.slice_range == null and !dst_place.range_unanchored and dst_place.outer_len == 0;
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
                                    if (self.inst_alloc_borrow_src.get(ri)) |sa| break :blk sa;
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
                                    cur_ref = self.inst_borrow_parent.get(ri);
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
                            if (is_may_alias and dst_place.field_len == 0 and dst_place.slice_range == null and !dst_place.range_unanchored and dst_place.outer_len == 0) {
                                state.allocs[aidx].stored_places = try self.mergePlaceLists(
                                    state.allocs[aidx].stored_places,
                                    rhs_places,
                                );
                                state.allocs[aidx].stored_opaque_field_places = try self.mergePlaceLists(
                                    state.allocs[aidx].stored_opaque_field_places,
                                    rhs_ofp,
                                );
                            }
                        }

                        if (self.buildStoredPathForPlace(aidx, dst_place)) |built| {
                            const is_single_subarray_store = if (built.slot_ty) |st| blk: {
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
                                    built.path,
                                    built.len,
                                    rhs,
                                    built.slot_ty.?,
                                    cur_pos,
                                );
                            } else {
                                try self.storeCompositeRef(
                                    state,
                                    aidx,
                                    built.path,
                                    built.len,
                                    rhs,
                                    rhs_ty,
                                    true,
                                    cur_pos,
                                    0,
                                );
                            }
                        } else if (dst_place.field_truncated) {
                            try self.storeOpaqueCompositeRef(
                                state,
                                aidx,
                                dst_place.field_path,
                                dst_place.field_len,
                                rhs,
                                rhs_ty,
                                true,
                            );
                        } else if (isTypedPtrOrSlice(rhs_ty, self.zcu) or rhs_is_out_slice) {
                            try self.storeCompositeRef(
                                state,
                                aidx,
                                .{ 0, 0, 0, 0, 0, 0, 0, 0 },
                                0,
                                rhs,
                                rhs_ty,
                                true,
                                cur_pos,
                                0,
                            );
                        } else {
                            var caps: std.ArrayList(CallArgPlace) = .empty;
                            try self.collectCallArgPlaces(state, rhs, rhs_ty, &caps, 0, 0);
                            if (caps.items.len > 0) {
                                if (rhs_is_mal) {
                                    var ps: std.ArrayList(Place) = .empty;
                                    for (caps.items) |cap| {
                                        try ps.append(self.arena, cap.place);
                                    }
                                    try self.appendMalAliasBorrows(state, aidx, rhs.toIndex(), .{ 0, 0, 0, 0, 0, 0, 0, 0 }, 0, ps.items);
                                } else {
                                    var new_sb: std.ArrayList(Borrow) = .empty;
                                    for (caps.items) |cap| {
                                        try new_sb.append(self.arena, .{
                                            .def_inst = null,
                                            .parent_inst = rhs.toIndex(),
                                            .place = cap.place,
                                            .is_mut = cap.is_mut,
                                            .is_slice = cap.is_slice,
                                            .scope_inst = null,
                                            .has_been_used = true,
                                            .loc = self.currentLoc(),
                                            .stored_field_path = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
                                            .stored_field_len = 0,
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
                    if (tag == .memcpy and report_errors and self.cur_is_zest) {
                        for (dst_places) |dp| {
                            for (src_places) |sp| {
                                if (placesOverlap(dp, sp)) {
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
                    if (report_errors and self.cur_is_zest) {
                        self.pruneDeadBorrows(state, cur_pos);
                        for (self.getPlaces(lhs)) |dst_place| {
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
                    if (ptr.toIndex()) |p_inst| {
                        const ptr_ty = air.typeOf(ptr, ip);
                        var has_two_named_aliases = false;
                        if (self.dbg_val_named_insts.contains(p_inst) and
                            !isMutablePtrOrSlice(ptr_ty, self.zcu) and
                            self.isLiveInFuture(p_inst, cur_pos) and
                            typeCanContainMutablePtrOrSlice(res_ty, self.zcu))
                        {
                            for (ptr_places) |pp| {
                                if (pp.root == .local_alloc and pp.field_len == 0 and pp.root.local_alloc < state.allocs.len) {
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
                            try self.inst_borrow_parent.put(self.arena, inst, p_inst);
                        }
                    }

                    var loaded_places: []const Place = &.{};
                    var loaded_opaque_fp: []const Place = &.{};
                    var loaded_split_pair: ?SplitPair = null;
                    var loaded_nested_sp: std.ArrayList(StoredSplitPair) = .empty;
                    var loaded_field_borrows: std.ArrayList(Borrow) = .empty;
                    var loaded_out_slice_paths: std.ArrayList(FieldPath) = .empty;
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
                                if (!is_named and pp.field_len == 0 and state.allocs[aidx].spill_parent_insts.len > 0) {
                                    try self.inst_spill_parents.put(self.arena, inst, state.allocs[aidx].spill_parent_insts);
                                }
                                if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                    if (!is_named and state.allocs[aidx].spill_src_alloc != null) {
                                        try self.inst_alloc_borrow_src.put(self.arena, inst, state.allocs[aidx].spill_src_alloc.?);
                                    } else if (state.allocs[aidx].stored_borrows.len > 0 or state.allocs[aidx].stored_split_pairs.len > 0) {
                                        try self.inst_alloc_borrow_src.put(self.arena, inst, aidx);
                                    }
                                    try self.setEscape(inst, state.allocs[aidx].escape_provs);
                                    if (state.allocs[aidx].arg_target) {
                                        try self.inst_arg_ptr.put(self.arena, inst, true);
                                    }
                                    if (state.allocs[aidx].global_target) |gn| {
                                        try self.inst_global_ptr.put(self.arena, inst, gn);
                                    }
                                    if (pp.field_len == 0 and pp.slice_range == null and !pp.range_unanchored and pp.outer_len == 0) {
                                        loaded_places = try self.mergePlaceLists(loaded_places, state.allocs[aidx].stored_places);
                                        if (state.allocs[aidx].stored_opaque_field_places.len > 0) {
                                            loaded_opaque_fp = try self.mergePlaceLists(loaded_opaque_fp, state.allocs[aidx].stored_opaque_field_places);
                                            if (self.hasOnlyReadOnlyOpaqueStoredBorrow(state.allocs[aidx].stored_borrows, null, aidx)) {
                                                pp_confirmed_ro_opaque = true;
                                                loaded_opaque_saw_ro = true;
                                            } else {
                                                loaded_opaque_all_ro = false;
                                            }
                                        }
                                    }
                                }

                                const has_range = pp.slice_range != null or pp.range_unanchored or pp.outer_len > 0;
                                if (!has_range) {
                                    for (state.allocs[aidx].stored_split_pairs) |ssp| {
                                        if (fieldPathEql(pp.field_path, pp.field_len, ssp.field_path, ssp.field_len)) {
                                            loaded_split_pair = try self.mergeSplitPairs(loaded_split_pair, ssp.pair);
                                        } else if (tag == .load and ssp.field_len > pp.field_len and
                                            fieldPathHasPrefix(pp.field_path, pp.field_len, ssp.field_path, ssp.field_len))
                                        {
                                            var remapped: StoredSplitPair = .{
                                                .field_len = ssp.field_len - pp.field_len,
                                                .pair = ssp.pair,
                                            };
                                            for (0..remapped.field_len) |i| {
                                                remapped.field_path[i] = ssp.field_path[pp.field_len + i];
                                            }
                                            try loaded_nested_sp.append(self.arena, remapped);
                                        } else if (tag == .load and isTypedPtrOrSlice(res_ty, self.zcu) and
                                            pp.field_len == ssp.field_len + 1 and
                                            fieldPathHasPrefix(ssp.field_path, ssp.field_len, pp.field_path, pp.field_len))
                                        {
                                            const part_idx = pp.field_path[ssp.field_len];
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
                                }
                                if (tag == .load and isTypedPtrOrSlice(res_ty, self.zcu) and (pp.field_len > 0 or has_range)) {
                                    var pp_saw_opaque_fp = false;
                                    var pp_matched_non_mut_sb = false;
                                    if (state.allocs[aidx].stored_opaque_field_places.len > 0) {
                                        loaded_places = try self.mergePlaceLists(loaded_places, state.allocs[aidx].stored_opaque_field_places);
                                        saw_stored_slice = true;
                                        pp_matched_stored = true;
                                        pp_saw_opaque_fp = true;
                                    }
                                    for (state.allocs[aidx].stored_borrows) |sb| {
                                        const m = self.matchStoredPathAtPlace(aidx, sb.stored_field_path, sb.stored_field_len, pp, sb.is_opaque_composite, false);
                                        if (m.matched and (m.rem_len == 0 or sb.is_opaque_composite)) {
                                            const single = [1]Place{sb.place};
                                            loaded_places = try self.mergePlaceLists(loaded_places, &single);
                                            saw_stored_slice = true;
                                            pp_matched_stored = true;
                                            const sb_eff_mut = if (sb.is_opaque_composite and self.ptrTypeForcesReadonly(res_ty)) false else sb.is_mut;
                                            if (sb_eff_mut) {
                                                saw_stored_slice_mut = true;
                                            } else {
                                                pp_matched_non_mut_sb = true;
                                            }
                                        }
                                    }
                                    if (pp_saw_opaque_fp and !pp_matched_non_mut_sb and !self.ptrTypeForcesReadonly(res_ty)) {
                                        saw_stored_slice_mut = true;
                                    }
                                } else if (tag == .load and !isTypedPtrOrSlice(res_ty, self.zcu) and typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                    const u_res_ty = unwrapOptAndErr(res_ty, self.zcu);
                                    const is_unit_subarray_slice_load = !pp.last_range_is_elem_subarray and
                                        pp.slice_range != null and
                                        pp.slice_range.?.start != null and
                                        pp.slice_range.?.end != null and
                                        pp.slice_range.?.start.? +| 1 == pp.slice_range.?.end.? and
                                        !isPoisonOrNone(u_res_ty) and
                                        u_res_ty.zigTypeTag(self.zcu) == .array and
                                        u_res_ty.arrayLen(self.zcu) == 1;
                                    if (has_range) {
                                        for (state.allocs[aidx].stored_split_pairs) |ssp| {
                                            var m = self.matchStoredPathAtPlace(aidx, ssp.field_path, ssp.field_len, pp, false, false);
                                            if (!m.matched) continue;
                                            if (is_unit_subarray_slice_load) {
                                                _ = prependZeroToStoredMatch(&m);
                                            }
                                            if (m.rem_len == 0) {
                                                loaded_split_pair = try self.mergeSplitPairs(loaded_split_pair, ssp.pair);
                                            } else {
                                                try loaded_nested_sp.append(self.arena, .{
                                                    .field_path = m.rem_path,
                                                    .field_len = m.rem_len,
                                                    .pair = ssp.pair,
                                                });
                                            }
                                        }
                                    }
                                    if (state.allocs[aidx].stored_opaque_field_places.len > 0) {
                                        const add_ofp = if (pp.field_len > 0 and isMultiArrayListStruct(res_ty, self.zcu))
                                            try self.stripUnadornedCallBufs(state.allocs[aidx].stored_opaque_field_places)
                                        else
                                            state.allocs[aidx].stored_opaque_field_places;
                                        if (add_ofp.len > 0) {
                                            loaded_opaque_fp = try self.mergePlaceLists(loaded_opaque_fp, add_ofp);
                                            if (self.hasOnlyReadOnlyOpaqueStoredBorrow(state.allocs[aidx].stored_borrows, pp, aidx)) {
                                                pp_confirmed_ro_opaque = true;
                                                loaded_opaque_saw_ro = true;
                                            } else {
                                                loaded_opaque_all_ro = false;
                                            }
                                        }
                                    }
                                    for (state.allocs[aidx].stored_field_places) |sfp| {
                                        const m = self.matchStoredPathAtPlace(aidx, sfp.field_path, sfp.field_len, pp, false, false);
                                        if (m.matched and m.rem_len == 0 and
                                            isStdZestStructType(res_ty, self.zcu, "zest.OutSlice("))
                                        {
                                            const single = [1]Place{sfp.place};
                                            loaded_places = try self.mergePlaceLists(loaded_places, &single);
                                        }
                                    }
                                    for (state.allocs[aidx].stored_borrows) |sb| {
                                        var m = self.matchStoredPathAtPlace(aidx, sb.stored_field_path, sb.stored_field_len, pp, sb.is_opaque_composite, false);
                                        if (!m.matched) continue;
                                        const truncated = if (is_unit_subarray_slice_load) prependZeroToStoredMatch(&m) else false;
                                        if (m.rem_len == 0) {
                                            if (sb.is_opaque_composite) {
                                                if (pp.field_len > 0 and isMultiArrayListStruct(res_ty, self.zcu) and
                                                    sb.stored_field_len == 0 and isUnadornedOwnedCallBuf(sb.place))
                                                {
                                                    continue;
                                                }
                                                const single = [1]Place{sb.place};
                                                loaded_opaque_fp = try self.mergePlaceLists(loaded_opaque_fp, &single);
                                                if (sb.is_mut) {
                                                    loaded_opaque_all_ro = false;
                                                } else {
                                                    pp_confirmed_ro_opaque = true;
                                                    loaded_opaque_saw_ro = true;
                                                }
                                            } else if (isStdZestStructType(res_ty, self.zcu, "zest.OutSlice(")) {
                                                const single = [1]Place{sb.place};
                                                loaded_places = try self.mergePlaceLists(loaded_places, &single);
                                            }
                                        } else {
                                            var remapped = sb;
                                            remapped.stored_field_len = m.rem_len;
                                            remapped.stored_field_path = m.rem_path;
                                            if (truncated) remapped.is_opaque_composite = true;
                                            try loaded_field_borrows.append(self.arena, remapped);
                                        }
                                    }
                                    for (state.allocs[aidx].out_slice_paths) |osp| {
                                        var m = self.matchStoredPathAtPlace(aidx, osp.path, osp.len, pp, false, false);
                                        if (m.matched) {
                                            if (is_unit_subarray_slice_load) {
                                                _ = prependZeroToStoredMatch(&m);
                                            }
                                            try loaded_out_slice_paths.append(self.arena, .{
                                                .path = m.rem_path,
                                                .len = m.rem_len,
                                            });
                                        }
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

                        if (isMultiArrayListStruct(res_ty, self.zcu)) {
                            const single = [1]Place{pp};
                            loaded_opaque_fp = try self.mergePlaceLists(loaded_opaque_fp, &single);
                        } else if (tag == .load and typeContainsMultiArrayList(res_ty, self.zcu)) {
                            try self.collectMultiArrayListAliasBorrows(res_ty, pp, .{ 0, 0, 0, 0, 0, 0, 0, 0 }, 0, inst, &loaded_field_borrows, 0);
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
                        try self.inst_opaque_field_places.put(self.arena, inst, loaded_opaque_fp);
                        if (loaded_opaque_all_ro and loaded_opaque_saw_ro and
                            isMultiArrayListSliceStruct(unwrapOptAndErr(res_ty, self.zcu), self.zcu))
                        {
                            try self.readonly_mal_insts.put(self.arena, inst, {});
                        }
                    }
                    if (loaded_split_pair) |lsp| {
                        try self.inst_split_pair.put(self.arena, inst, lsp);
                    }
                    if (loaded_nested_sp.items.len > 0) {
                        const m_nsp = try self.mergeStoredSplitPairs(&.{}, loaded_nested_sp.items);
                        try self.inst_nested_split_pairs.put(self.arena, inst, m_nsp.items);
                    }
                    if (loaded_field_borrows.items.len > 0) {
                        const m_fb = try self.mergeBorrowLists(&.{}, loaded_field_borrows.items);
                        try self.inst_field_borrows.put(self.arena, inst, m_fb);
                    }
                    if (loaded_out_slice_paths.items.len > 0) {
                        const m_osp = try self.mergeOutSlicePaths(&.{}, loaded_out_slice_paths.items);
                        try self.inst_out_slice_paths.put(self.arena, inst, m_osp);
                    }

                    if ((saw_split_part or saw_stored_slice) and loaded_places.len > 0) {
                        try self.setInstPlaces(inst, loaded_places);
                        for (read_check_places.items) |rcp| {
                            try self.checkReadConflictWithOverwrite(state, ptr, rcp, null, cur_pos, report_errors);
                        }
                        if (self.cur_is_zest and self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoad(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                            const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| air.unwrapCall(cc).args[0] else null;
                            const is_mut = copy_src_call == null and if (!saw_split_part and saw_stored_slice)
                                saw_stored_slice_mut
                            else
                                isMutablePtrOrSlice(res_ty, self.zcu);
                            self.pruneDeadBorrows(state, cur_pos);
                            for (loaded_places) |part_place| {
                                const is_slice = saw_split_part or unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or part_place.slice_range != null or part_place.range_unanchored;
                                try self.checkBorrowConflictWithOverwrite(
                                    state,
                                    part_place,
                                    is_mut,
                                    is_slice,
                                    inst.toRef(),
                                    false,
                                    false,
                                    null,
                                    skip_copy_dest_ref,
                                    cur_pos,
                                    report_errors,
                                );
                            }
                            for (loaded_places) |part_place| {
                                const is_slice = saw_split_part or unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or part_place.slice_range != null or part_place.range_unanchored;
                                try state.borrows.append(self.arena, .{
                                    .def_inst = inst,
                                    .parent_inst = ptr.toIndex(),
                                    .place = part_place,
                                    .is_mut = is_mut,
                                    .is_slice = is_slice,
                                    .scope_inst = self.currentScopeInst(),
                                    .has_been_used = true,
                                    .loc = self.currentLoc(),
                                });
                            }
                        }
                    } else if (tag == .load and isTypedPtrOrSlice(res_ty, self.zcu) and res_ty.isSlice(self.zcu) and
                        ptr_places.len > 0 and blk: {
                        for (ptr_places) |pp| {
                            if (pp.field_len > 0) break :blk true;
                        }
                        break :blk false;
                    }) {
                        var cont_places: std.ArrayList(Place) = .empty;
                        for (ptr_places) |pp| {
                            var cont_place = pp;
                            if (pp.field_len > 0) cont_place.is_container_slice = true;
                            try cont_places.append(self.arena, cont_place);
                        }
                        try self.setInstPlaces(inst, cont_places.items);
                        if (self.cur_is_zest and self.isLiveInFuture(inst, cur_pos)) {
                            const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                            const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| air.unwrapCall(cc).args[0] else null;
                            const is_mut = isMutablePtrOrSlice(res_ty, self.zcu) and copy_src_call == null and !self.isSliceResultReadOnly(inst);
                            const is_two_phase = is_mut and self.isTwoPhaseCandidate(inst, cur_pos);
                            self.pruneDeadBorrows(state, cur_pos);
                            for (cont_places.items) |cont_place| {
                                try self.checkBorrowConflictEx(
                                    state,
                                    cont_place,
                                    is_mut,
                                    true,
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
                                try state.borrows.append(self.arena, .{
                                    .def_inst = inst,
                                    .parent_inst = ptr.toIndex(),
                                    .place = cont_place,
                                    .is_mut = is_mut,
                                    .is_slice = true,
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
                                        const base_place = if (pp.slice_range != null or pp.range_unanchored)
                                            pp.promoteSliceRange()
                                        else
                                            pp;
                                        if (base_place.field_len < base_place.field_path.len) {
                                            for (0..nfields) |fi| {
                                                const fname = (u_res_ty.structFieldName(fi, self.zcu).unwrap() orelse continue).toSlice(ip);
                                                if (!std.mem.eql(u8, fname, "len") and !std.mem.eql(u8, fname, "capacity")) continue;
                                                var hp = base_place;
                                                hp.field_path[hp.field_len] = @intCast(fi);
                                                hp.field_len += 1;
                                                try header_places.append(self.arena, hp);
                                            }
                                        } else {
                                            var hp = base_place;
                                            hp.field_truncated = true;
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
                },
                .slice_elem_val, .ptr_elem_val => {
                    const base = data.bin_op.lhs;
                    const index = data.bin_op.rhs;
                    const res_ty = air.typeOfIndex(inst, ip);
                    const idx_opt = getConstU64(self.zcu, index);
                    for (self.getPlaces(base)) |raw_bp| {
                        const bp = if (raw_bp.last_range_is_elem_subarray)
                            raw_bp.promoteSliceRange()
                        else
                            raw_bp;
                        if (bp.root == .local_alloc and bp.root.local_alloc < state.allocs.len and
                            typeCanContainPtrOrSlice(res_ty, self.zcu))
                        {
                            const aidx = bp.root.local_alloc;
                            try self.setEscape(inst, state.allocs[aidx].escape_provs);
                            if (state.allocs[aidx].arg_target) try self.inst_arg_ptr.put(self.arena, inst, true);
                            if (state.allocs[aidx].global_target) |gn| try self.inst_global_ptr.put(self.arena, inst, gn);
                        }
                        var elem_place = bp;
                        if (elem_place.range_unanchored) {
                            elem_place.slice_range = null;
                            elem_place.has_pending_offset = false;
                            elem_place.pending_elem_offset = null;
                        } else {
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
                        }
                        elem_place.last_range_is_elem_subarray = false;
                        try self.checkReadConflict(state, base, elem_place, cur_pos, report_errors);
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

                    if (isZestSplitAt(self.zcu, call.callee) and call.args.len >= 1) {
                        const slice_arg = call.args[0];
                        try self.setEscape(inst, self.getEscape(slice_arg));
                        if (self.isArgPtr(slice_arg)) try self.inst_arg_ptr.put(self.arena, inst, true);
                        if (self.getGlobalNav(slice_arg)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);

                        const fallback = [1]Place{.{ .root = .{ .call_buf = inst } }};
                        const base_places = self.getPlaces(slice_arg);
                        const srcs = if (base_places.len > 0) base_places else &fallback;
                        const mid_const = if (call.args.len >= 2) getConstU64(self.zcu, call.args[1]) else null;
                        var left_list: std.ArrayList(Place) = .empty;
                        var right_list: std.ArrayList(Place) = .empty;

                        for (srcs) |raw_bp| {
                            const bp = if (raw_bp.last_range_is_elem_subarray)
                                raw_bp.promoteSliceRange()
                            else
                                raw_bp;
                            var left_place = pushSplit(bp, inst, 0, self.cur_split_epoch);
                            var right_place = pushSplit(bp, inst, 1, self.cur_split_epoch);

                            var anchored_right = false;
                            if (mid_const) |mid_val| {
                                if (!bp.range_unanchored) {
                                    if (bp.slice_range) |sr| {
                                        if (sr.start) |bs| {
                                            const split_pt = if (sr.end) |be| @min(be, bs +| mid_val) else bs +| mid_val;
                                            left_place.slice_range = .{
                                                .start = bs,
                                                .end = split_pt,
                                            };
                                            right_place.slice_range = .{
                                                .start = split_pt,
                                                .end = sr.end,
                                            };
                                            anchored_right = true;
                                        }
                                    }
                                }
                            }
                            if (!anchored_right) {
                                right_place.slice_range = null;
                                right_place.range_unanchored = true;
                                right_place.has_pending_offset = false;
                                right_place.pending_elem_offset = null;
                                if (bp.range_unanchored) {
                                    left_place.slice_range = null;
                                    left_place.range_unanchored = true;
                                    left_place.has_pending_offset = false;
                                    left_place.pending_elem_offset = null;
                                }
                            }
                            try left_list.append(self.arena, left_place);
                            try right_list.append(self.arena, right_place);
                        }

                        try self.inst_split_pair.put(self.arena, inst, .{
                            .left = left_list.items,
                            .right = right_list.items,
                            .is_mut = isMutablePtrOrSlice(air.typeOf(slice_arg, ip), self.zcu),
                        });
                        if (slice_arg.toIndex()) |sai| {
                            try self.inst_borrow_parent.put(self.arena, inst, sai);
                        }
                    } else if (out_slice_kind != .none) {
                        switch (out_slice_kind) {
                            .init => {
                                const buf_arg = call.args[0];
                                try self.setEscape(inst, self.getEscape(buf_arg));
                                if (self.isArgPtr(buf_arg)) try self.inst_arg_ptr.put(self.arena, inst, true);
                                if (self.getGlobalNav(buf_arg)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                                try self.setInstPlaces(inst, self.getPlaces(buf_arg));
                                if (buf_arg.toIndex()) |bai| {
                                    try self.inst_borrow_parent.put(self.arena, inst, bai);
                                }
                            },
                            .written, .written_mut => {
                                const recv = call.args[0];
                                const backing = try self.collectOutSliceBacking(state, recv);
                                try self.setEscape(inst, backing.esc);
                                if (backing.arg_target) try self.inst_arg_ptr.put(self.arena, inst, true);
                                if (backing.global_target) |gn| try self.inst_global_ptr.put(self.arena, inst, gn);
                                const fallback = [1]Place{.{ .root = .{ .call_buf = inst } }};
                                const out_ps = if (backing.places.len > 0) backing.places else &fallback;
                                try self.setInstPlaces(inst, out_ps);
                                if (recv.toIndex()) |ri| {
                                    try self.inst_borrow_parent.put(self.arena, inst, ri);
                                }
                                for (self.getPlaces(recv)) |rp| {
                                    if (rp.root == .local_alloc and rp.root.local_alloc < state.allocs.len) {
                                        const as = state.allocs[rp.root.local_alloc];
                                        var is_os = as.is_out_slice;
                                        if (!is_os) {
                                            for (as.out_slice_paths) |osp| {
                                                if (rp.field_len == 0 or
                                                    fieldPathEql(rp.field_path, rp.field_len, osp.path, osp.len))
                                                {
                                                    is_os = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if (is_os) {
                                            try self.inst_alloc_borrow_src.put(self.arena, inst, rp.root.local_alloc);
                                            break;
                                        }
                                    }
                                }
                                pending_borrow_places = out_ps;
                                pending_borrow_ref = recv;
                                pending_borrow_is_mut = (out_slice_kind == .written_mut);
                                pending_borrow_is_slice = true;
                            },
                            .mut_method => {
                                const recv = call.args[0];
                                const backing = try self.collectOutSliceBacking(state, recv);
                                out_slice_mut_backing = backing.places;
                            },
                            .none => unreachable,
                        }
                    } else if (pool_kind != .none or ba_kind == .slice or ba_kind == .const_slice) {
                        const recv = call.args[0];
                        try self.setEscape(inst, self.getEscape(recv));
                        if (self.isArgPtr(recv)) try self.inst_arg_ptr.put(self.arena, inst, true);
                        if (self.getGlobalNav(recv)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                        const fallback = [1]Place{.{ .root = .{ .call_buf = inst } }};
                        const recv_ps = self.getPlaces(recv);
                        const out_ps = if (recv_ps.len > 0) recv_ps else &fallback;
                        try self.setInstPlaces(inst, out_ps);
                        if (recv.toIndex()) |ri| {
                            try self.inst_borrow_parent.put(self.arena, inst, ri);
                        }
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
                            try self.setEscape(inst, elem_esc);
                            if (elem_arg_target) try self.inst_arg_ptr.put(self.arena, inst, true);
                            if (elem_global_target) |gn| try self.inst_global_ptr.put(self.arena, inst, gn);
                            if (elem_places.len > 0) {
                                try self.setInstPlaces(inst, elem_places);
                            } else {
                                try self.setInstPlace(inst, .{ .root = .{ .call_buf = inst } });
                            }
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
                                var store_esc: []const EscapeSource = &.{};
                                var store_places: []const Place = &.{};
                                var store_arg_target = false;
                                var store_global_target: ?InternPool.Nav.Index = null;
                                if (ba_kind == .append_slice) {
                                    for (self.getPlaces(elem_arg)) |ep| {
                                        if (ep.root == .local_alloc and ep.root.local_alloc < state.allocs.len) {
                                            const as = state.allocs[ep.root.local_alloc];
                                            store_esc = try self.mergeEscapeLists(store_esc, as.escape_provs);
                                            store_places = try self.mergePlaceLists(store_places, as.stored_places);
                                            if (as.arg_target) store_arg_target = true;
                                            if (store_global_target == null) store_global_target = as.global_target;
                                        }
                                    }
                                    store_places = try self.mergePlaceLists(store_places, self.getOpaqueFieldPlaces(elem_arg));
                                } else {
                                    store_esc = self.getEscape(elem_arg);
                                    store_places = self.getPlaces(elem_arg);
                                    store_arg_target = self.isArgPtr(elem_arg);
                                    store_global_target = self.getGlobalNav(elem_arg);
                                }
                                try self.checkEscapeProvsAgainstDest(state, recv, store_esc, report_errors);
                                for (self.getPlaces(recv)) |pp| {
                                    if (pp.root == .local_alloc and pp.root.local_alloc < state.allocs.len) {
                                        const aidx = pp.root.local_alloc;
                                        state.allocs[aidx].escape_provs = try self.mergeEscapeLists(state.allocs[aidx].escape_provs, store_esc);
                                        state.allocs[aidx].stored_places = try self.mergePlaceLists(state.allocs[aidx].stored_places, store_places);
                                        if (store_arg_target) state.allocs[aidx].arg_target = true;
                                        if (state.allocs[aidx].global_target == null) state.allocs[aidx].global_target = store_global_target;
                                    }
                                }
                            }
                        }
                    } else if (ba_kind == .clear) {
                        const recv_ps = self.getPlaces(call.args[0]);
                        if (recv_ps.len == 1 and recv_ps[0].root == .local_alloc and
                            recv_ps[0].field_len == 0 and recv_ps[0].slice_range == null and
                            !recv_ps[0].range_unanchored and recv_ps[0].outer_len == 0 and
                            recv_ps[0].root.local_alloc < state.allocs.len)
                        {
                            const aidx = recv_ps[0].root.local_alloc;
                            state.allocs[aidx].escape_provs = &.{};
                            state.allocs[aidx].stored_places = &.{};
                        }
                    } else if (mal_field_idx) |field_idx| {
                        const recv = call.args[0];
                        try self.setEscape(inst, self.getEscape(recv));
                        if (self.isArgPtr(recv)) try self.inst_arg_ptr.put(self.arena, inst, true);
                        if (self.getGlobalNav(recv)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                        var backing_ps = try self.mergePlaceLists(self.getPlaces(recv), self.getOpaqueFieldPlaces(recv));
                        if (backing_ps.len == 0) {
                            if (recv.toIndex()) |ri| {
                                if (tags[@backingInt(ri)] == .load) {
                                    backing_ps = self.getPlaces(datas[@backingInt(ri)].ty_op.operand);
                                }
                            }
                        }
                        const fallback = [1]Place{.{ .root = .{ .call_buf = inst } }};
                        const srcs = if (backing_ps.len > 0) backing_ps else &fallback;
                        const soa_col_base: u32 = 0x8000_0000;
                        var out_ps: std.ArrayList(Place) = .empty;
                        for (srcs) |bp| {
                            var p = if (bp.slice_range != null or bp.range_unanchored) bp.promoteSliceRange() else bp;
                            if (p.field_len < p.field_path.len) {
                                p.field_path[p.field_len] = soa_col_base + field_idx;
                                p.field_len += 1;
                            } else {
                                p.field_truncated = true;
                            }
                            try out_ps.append(self.arena, p);
                        }
                        mal_items_places = out_ps.items;
                        try self.setInstPlaces(inst, mal_items_places);
                        if (recv.toIndex()) |ri| {
                            try self.inst_borrow_parent.put(self.arena, inst, ri);
                        }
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
                        var backing_ps = try self.mergePlaceLists(self.getPlaces(recv), self.getOpaqueFieldPlaces(recv));
                        if (backing_ps.len == 0) {
                            if (recv.toIndex()) |ri| {
                                if (tags[@backingInt(ri)] == .load) {
                                    src_ref = datas[@backingInt(ri)].ty_op.operand;
                                    backing_ps = self.getPlaces(src_ref);
                                }
                            }
                        }
                        if (backing_ps.len == 0) {
                            const single = try self.arena.alloc(Place, 1);
                            single[0] = .{ .root = .{ .call_buf = inst } };
                            backing_ps = single;
                        }
                        try self.setEscape(inst, try self.mergeEscapeLists(self.getEscape(recv), self.getEscape(src_ref)));
                        if (self.isArgPtr(recv) or self.isArgPtr(src_ref)) try self.inst_arg_ptr.put(self.arena, inst, true);
                        if (self.getGlobalNav(recv) orelse self.getGlobalNav(src_ref)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                        try self.inst_opaque_field_places.put(self.arena, inst, backing_ps);
                        if (recv.toIndex()) |ri| {
                            try self.inst_borrow_parent.put(self.arena, inst, ri);
                        }
                        pending_borrow_places = backing_ps;
                        pending_borrow_ref = recv;
                        const mal_val_readonly = self.isMultiArrayListSliceResultReadOnly(inst);
                        if (mal_val_readonly) {
                            try self.readonly_mal_insts.put(self.arena, inst, {});
                        }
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
                            try self.propagateAllocatorArgEscape(inst, call.args);
                            const single = try self.arena.alloc(Place, 1);
                            single[0] = .{ .root = .{ .call_buf = inst } };
                            try self.inst_opaque_field_places.put(self.arena, inst, single);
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
                        try self.propagateAllocatorArgEscape(inst, call.args);
                        if (isTypedPtrOrSlice(ret_ty, self.zcu)) {
                            // Give heap-allocated slices/ptrs their own PlaceRoot so @memcpy/sub-slicing works,
                            // and retire any stale borrows from earlier loop iterations of this call site.
                            try self.clearBorrowsForRoot(state, .{ .call_buf = inst });
                            try self.setInstPlace(inst, .{
                                .root = .{ .call_buf = inst },
                            });
                        } else if (!isStdThreadType(unwrapped_ret, self.zcu)) {
                            // Non-splitAt call returning a composite value containing pointers/slices:
                            // conservatively track pointer/slice args (or call_buf) so distinct fields of a
                            // spoofed or opaque return struct cannot silently alias each other.
                            var opaque_ps: []const Place = &.{};
                            var arg_caps: std.ArrayList(CallArgPlace) = .empty;
                            for (call.args, 0..) |arg, arg_idx| {
                                const arg_ty = air.typeOf(arg, ip);
                                if (isMemAllocatorType(unwrapOptAndErr(arg_ty, self.zcu), self.zcu)) continue;
                                arg_caps.clearRetainingCapacity();
                                try self.collectCallArgPlaces(state, arg, arg_ty, &arg_caps, 0, @intCast(arg_idx));
                                for (arg_caps.items) |cap| {
                                    const single = [1]Place{cap.place};
                                    opaque_ps = try self.mergePlaceLists(opaque_ps, &single);
                                }
                            }
                            if (opaque_ps.len == 0) {
                                const single = try self.arena.alloc(Place, 1);
                                single[0] = .{ .root = .{ .call_buf = inst } };
                                opaque_ps = single;
                            }
                            try self.inst_opaque_field_places.put(self.arena, inst, opaque_ps);
                        }
                    }

                    // 2. Check aliasing between arguments of the call AND against active live borrows
                    if (self.cur_is_zest) {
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
                                                if (placeEql(bp, p)) {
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
                                } else {
                                    try self.collectCallArgPlaces(state, arg, air.typeOf(arg, ip), &arg_places, 0, @intCast(arg_idx));
                                }
                            }

                            const is_copy_overlap_safe = self.isStdMemCopyOverlapSafeCall(call.callee, call.args);
                            for (arg_places.items, 0..) |ai, i| {
                                for (arg_places.items[i + 1 ..]) |aj| {
                                    if (ai.arg_pos == aj.arg_pos and
                                        ai.chunk_root != null and ai.chunk_root == aj.chunk_root and
                                        ai.chunk_idx != aj.chunk_idx) continue;
                                    if (is_copy_overlap_safe and !ai.is_inner_borrow and !aj.is_inner_borrow and
                                        ((ai.arg_pos == 0 and aj.arg_pos == 1) or
                                            (ai.arg_pos == 1 and aj.arg_pos == 0))) continue;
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

                                // Check against existing live borrows (e.g. `list.append` while `list.items` is live).
                                // `MultiArrayList.items(.col)` produces a new slice borrow rather than passing an
                                // existing borrow as a call arg, so overlapping slices report `zest.alias.slice_overlap`.
                                const skip_copy_dest_ref: ?Air.Inst.Ref = if (is_copy_overlap_safe and ai.arg_pos == 1 and call.args.len >= 1)
                                    call.args[0]
                                else
                                    null;
                                try self.checkBorrowConflictWithOverwrite(
                                    state,
                                    ai.place,
                                    ai.is_mut,
                                    ai.is_slice,
                                    ai.ref,
                                    false,
                                    !(ai.arg_pos == 0 and mal_items_places.len > 0),
                                    call_overwrite_target,
                                    skip_copy_dest_ref,
                                    cur_pos,
                                    report_errors,
                                );
                            }

                            if (mal_val_kind == .none) {
                                for (out_slice_mut_backing) |bp| {
                                    try self.checkBorrowConflictWithOverwrite(
                                        state,
                                        bp,
                                        out_slice_mut_is_mut,
                                        true,
                                        call.args[0],
                                        false,
                                        true,
                                        call_overwrite_target,
                                        null,
                                        cur_pos,
                                        report_errors,
                                    );
                                }
                            }
                        }

                        if (self.isStdMemCopyCall(call.callee, call.args)) {
                            try self.propagatePtrBearingCopy(state, call.args[0], call.args[1], report_errors);
                        }

                        if (pending_borrow_places.len > 0 and self.isLiveInFuture(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            for (pending_borrow_places) |bp| {
                                try self.checkBorrowConflictWithOverwrite(
                                    state,
                                    bp,
                                    pending_borrow_is_mut,
                                    pending_borrow_is_slice,
                                    pending_borrow_ref,
                                    false,
                                    false,
                                    call_overwrite_target,
                                    null,
                                    cur_pos,
                                    report_errors,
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
                    try self.block_joins.put(self.arena, inst, null);
                    try self.block_res_escape.put(self.arena, inst, &.{});
                    try self.block_res_places.put(self.arena, inst, &.{});
                    try self.block_res_opaque_field_places.put(self.arena, inst, &.{});
                    try self.block_res_split_pair.put(self.arena, inst, null);
                    try self.block_res_nested_split_pairs.put(self.arena, inst, &.{});
                    try self.block_res_field_borrows.put(self.arena, inst, &.{});
                    try self.block_res_out_slice_paths.put(self.arena, inst, &.{});
                    try self.block_res_borrow_parent.put(self.arena, inst, null);
                    try self.block_res_arg_ptr.put(self.arena, inst, false);
                    try self.block_res_global_ptr.put(self.arena, inst, null);
                    try self.block_res_agg_elems.put(self.arena, inst, &.{});
                    try self.block_res_has_borrow.put(self.arena, inst, false);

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
                    const res_places = self.block_res_places.fetchRemove(inst).?.value;
                    const res_opaque_fp = self.block_res_opaque_field_places.fetchRemove(inst).?.value;
                    const res_split = self.block_res_split_pair.fetchRemove(inst).?.value;
                    const res_nested_sp = self.block_res_nested_split_pairs.fetchRemove(inst).?.value;
                    const res_field_borrows = self.block_res_field_borrows.fetchRemove(inst).?.value;
                    const res_out_slice_paths = self.block_res_out_slice_paths.fetchRemove(inst).?.value;
                    const res_bp = self.block_res_borrow_parent.fetchRemove(inst).?.value;
                    const res_arg = self.block_res_arg_ptr.fetchRemove(inst).?.value;
                    const res_global = self.block_res_global_ptr.fetchRemove(inst).?.value;
                    const res_agg = self.block_res_agg_elems.fetchRemove(inst).?.value;
                    const res_has_borrow = self.block_res_has_borrow.fetchRemove(inst).?.value;
                    const join_opt = self.block_joins.fetchRemove(inst).?.value;
                    if (join_opt) |join_state| {
                        state.* = join_state;
                        popScopeBorrows(state, inst);
                        try self.setEscape(inst, res_esc);
                        try self.setInstPlaces(inst, res_places);
                        if (res_opaque_fp.len > 0) try self.inst_opaque_field_places.put(self.arena, inst, res_opaque_fp);
                        if (res_split) |rsp| try self.inst_split_pair.put(self.arena, inst, rsp);
                        if (res_nested_sp.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, res_nested_sp);
                        if (res_field_borrows.len > 0) try self.inst_field_borrows.put(self.arena, inst, res_field_borrows);
                        if (res_out_slice_paths.len > 0) try self.inst_out_slice_paths.put(self.arena, inst, res_out_slice_paths);
                        if (res_bp) |rbp| try self.inst_borrow_parent.put(self.arena, inst, rbp);
                        if (res_arg) try self.inst_arg_ptr.put(self.arena, inst, true);
                        if (res_global) |rg| try self.inst_global_ptr.put(self.arena, inst, rg);
                        if (res_agg.len > 0) try self.inst_agg_elems.put(self.arena, inst, res_agg);

                        if (self.cur_is_zest and self.isLiveInFuture(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const blk_ty = air.typeOfIndex(inst, ip);
                            if (res_has_borrow and res_places.len > 0 and isTypedPtrOrSlice(blk_ty, self.zcu)) {
                                const is_mut = isMutablePtrOrSlice(blk_ty, self.zcu);
                                for (res_places) |rp| {
                                    if (isUnadornedOwnedCallBuf(rp)) continue;
                                    const is_slice = unwrapOptAndErr(blk_ty, self.zcu).isSlice(self.zcu) or rp.slice_range != null or rp.range_unanchored;
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = inst,
                                        .parent_inst = res_bp,
                                        .place = rp,
                                        .is_mut = is_mut,
                                        .is_slice = is_slice,
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = true,
                                        .loc = self.currentLoc(),
                                    });
                                }
                            } else if (res_split) |rsp| {
                                for (rsp.left) |lp| {
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = inst,
                                        .parent_inst = res_bp,
                                        .place = lp,
                                        .is_mut = rsp.is_mut,
                                        .is_slice = true,
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = true,
                                        .loc = self.currentLoc(),
                                    });
                                }
                                for (rsp.right) |rp| {
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = inst,
                                        .parent_inst = res_bp,
                                        .place = rp,
                                        .is_mut = rsp.is_mut,
                                        .is_slice = true,
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = true,
                                        .loc = self.currentLoc(),
                                    });
                                }
                            } else if (res_opaque_fp.len > 0 and
                                isMultiArrayListSliceStruct(unwrapOptAndErr(blk_ty, self.zcu), self.zcu))
                            {
                                for (res_opaque_fp) |op| {
                                    if (isUnadornedOwnedCallBuf(op)) continue;
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = inst,
                                        .parent_inst = res_bp,
                                        .place = op,
                                        .is_mut = true,
                                        .is_slice = true,
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = true,
                                        .loc = self.currentLoc(),
                                    });
                                }
                            }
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
                    try self.block_res_escape.put(self.arena, inst, &.{});
                    try self.block_res_places.put(self.arena, inst, &.{});
                    try self.block_res_opaque_field_places.put(self.arena, inst, &.{});
                    try self.block_res_split_pair.put(self.arena, inst, null);
                    try self.block_res_nested_split_pairs.put(self.arena, inst, &.{});
                    try self.block_res_field_borrows.put(self.arena, inst, &.{});
                    try self.block_res_out_slice_paths.put(self.arena, inst, &.{});
                    try self.block_res_borrow_parent.put(self.arena, inst, null);
                    try self.block_res_arg_ptr.put(self.arena, inst, false);
                    try self.block_res_global_ptr.put(self.arena, inst, null);
                    try self.block_res_agg_elems.put(self.arena, inst, &.{});
                    try self.block_res_has_borrow.put(self.arena, inst, false);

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
                    const res_places = self.block_res_places.fetchRemove(inst).?.value;
                    const res_opaque_fp = self.block_res_opaque_field_places.fetchRemove(inst).?.value;
                    const res_split = self.block_res_split_pair.fetchRemove(inst).?.value;
                    const res_nested_sp = self.block_res_nested_split_pairs.fetchRemove(inst).?.value;
                    const res_field_borrows = self.block_res_field_borrows.fetchRemove(inst).?.value;
                    const res_out_slice_paths = self.block_res_out_slice_paths.fetchRemove(inst).?.value;
                    const res_bp = self.block_res_borrow_parent.fetchRemove(inst).?.value;
                    const res_arg = self.block_res_arg_ptr.fetchRemove(inst).?.value;
                    const res_global = self.block_res_global_ptr.fetchRemove(inst).?.value;
                    const res_agg = self.block_res_agg_elems.fetchRemove(inst).?.value;
                    const res_has_borrow = self.block_res_has_borrow.fetchRemove(inst).?.value;
                    const join_opt = self.block_joins.fetchRemove(inst).?.value;
                    if (join_opt) |join_state| {
                        state.* = join_state;
                        popScopeBorrows(state, inst);
                        try self.setEscape(inst, res_esc);
                        try self.setInstPlaces(inst, res_places);
                        if (res_opaque_fp.len > 0) try self.inst_opaque_field_places.put(self.arena, inst, res_opaque_fp);
                        if (res_split) |rsp| try self.inst_split_pair.put(self.arena, inst, rsp);
                        if (res_nested_sp.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, res_nested_sp);
                        if (res_field_borrows.len > 0) try self.inst_field_borrows.put(self.arena, inst, res_field_borrows);
                        if (res_out_slice_paths.len > 0) try self.inst_out_slice_paths.put(self.arena, inst, res_out_slice_paths);
                        if (res_bp) |rbp| try self.inst_borrow_parent.put(self.arena, inst, rbp);
                        if (res_arg) try self.inst_arg_ptr.put(self.arena, inst, true);
                        if (res_global) |rg| try self.inst_global_ptr.put(self.arena, inst, rg);
                        if (res_agg.len > 0) try self.inst_agg_elems.put(self.arena, inst, res_agg);

                        if (self.cur_is_zest and self.isLiveInFuture(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const blk_ty = air.typeOfIndex(inst, ip);
                            if (res_has_borrow and res_places.len > 0 and isTypedPtrOrSlice(blk_ty, self.zcu)) {
                                const is_mut = isMutablePtrOrSlice(blk_ty, self.zcu);
                                for (res_places) |rp| {
                                    if (isUnadornedOwnedCallBuf(rp)) continue;
                                    const is_slice = unwrapOptAndErr(blk_ty, self.zcu).isSlice(self.zcu) or rp.slice_range != null or rp.range_unanchored;
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = inst,
                                        .parent_inst = res_bp,
                                        .place = rp,
                                        .is_mut = is_mut,
                                        .is_slice = is_slice,
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = true,
                                        .loc = self.currentLoc(),
                                    });
                                }
                            } else if (res_split) |rsp| {
                                for (rsp.left) |lp| {
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = inst,
                                        .parent_inst = res_bp,
                                        .place = lp,
                                        .is_mut = rsp.is_mut,
                                        .is_slice = true,
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = true,
                                        .loc = self.currentLoc(),
                                    });
                                }
                                for (rsp.right) |rp| {
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = inst,
                                        .parent_inst = res_bp,
                                        .place = rp,
                                        .is_mut = rsp.is_mut,
                                        .is_slice = true,
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = true,
                                        .loc = self.currentLoc(),
                                    });
                                }
                            } else if (res_opaque_fp.len > 0 and
                                isMultiArrayListSliceStruct(unwrapOptAndErr(blk_ty, self.zcu), self.zcu))
                            {
                                for (res_opaque_fp) |op| {
                                    if (isUnadornedOwnedCallBuf(op)) continue;
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = inst,
                                        .parent_inst = res_bp,
                                        .place = op,
                                        .is_mut = true,
                                        .is_slice = true,
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = true,
                                        .loc = self.currentLoc(),
                                    });
                                }
                            }
                        }
                    } else if (exit == .terminated) {
                        return .terminated;
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.setEscape(inst, self.getEscape(tr.error_union));
                    try self.setInstPlaces(inst, self.getPlaces(tr.error_union));
                    const tr_ofp = self.getOpaqueFieldPlaces(tr.error_union);
                    if (tr_ofp.len > 0) try self.inst_opaque_field_places.put(self.arena, inst, tr_ofp);
                    if (self.getSplitPair(tr.error_union)) |sp| try self.inst_split_pair.put(self.arena, inst, sp);
                    const tr_nsp = self.getNestedSplitPairs(tr.error_union);
                    if (tr_nsp.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, tr_nsp);
                    const tr_fb = self.getFieldBorrows(tr.error_union);
                    if (tr_fb.len > 0) try self.inst_field_borrows.put(self.arena, inst, tr_fb);
                    const tr_osp = self.getOutSlicePaths(tr.error_union);
                    if (tr_osp.len > 0) try self.inst_out_slice_paths.put(self.arena, inst, tr_osp);
                    if (self.isArgPtr(tr.error_union)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (tr.error_union.toIndex()) |eu_inst| {
                        try self.inst_borrow_parent.put(self.arena, inst, eu_inst);
                        if (self.inst_agg_elems.get(eu_inst)) |elems| try self.inst_agg_elems.put(self.arena, inst, elems);
                        if (typeCanContainPtrOrSlice(air.typeOfIndex(inst, ip), self.zcu)) {
                            if (self.inst_alloc_borrow_src.get(eu_inst)) |sa| try self.inst_alloc_borrow_src.put(self.arena, inst, sa);
                        }
                    }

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
                    try self.setInstPlaces(inst, self.getPlaces(tp.error_union_ptr));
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

pub const BoundedArrayCallKind = enum {
    none,
    slice,
    const_slice,
    get,
    pop,
    ordered_remove,
    swap_remove,
    append,
    append_assume_capacity,
    append_slice,
    set,
    clear,
};

pub fn classifyBoundedArrayCall(
    zcu: *Zcu,
    air: *const Air,
    callee: Air.Inst.Ref,
    args: []const Air.Inst.Ref,
) BoundedArrayCallKind {
    return Checker.classifyBoundedArrayCallImpl(zcu, air, callee, args);
}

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
