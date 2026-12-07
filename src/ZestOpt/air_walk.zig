//! Exhaustive AIR operand traversal helpers for ZestOpt.

const std = @import("std");

const Air = @import("../Air.zig");
const Zcu = @import("../Zcu.zig");

pub fn forEachOperand(
    opt: anytype,
    inst: Air.Inst.Index,
    comptime cb: fn (@TypeOf(opt), *Air.Inst.Ref) void,
) void {
    forEachOperandAir(opt.pt.zcu, opt.air, inst, opt, cb);
}

pub fn forEachOperandAir(
    zcu: *const Zcu,
    air: *Air,
    inst: Air.Inst.Index,
    ctx: anytype,
    comptime cb: fn (@TypeOf(ctx), *Air.Inst.Ref) void,
) void {
    const ip = &zcu.intern_pool;
    const tag = air.instructions.items(.tag)[@backingInt(inst)];
    const data_ptr = &air.instructions.items(.data)[@backingInt(inst)];

    switch (tag) {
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
            cb(ctx, &data_ptr.bin_op.lhs);
            cb(ctx, &data_ptr.bin_op.rhs);
        },

        .arg,
        .alloc,
        .ret_ptr,
        .breakpoint,
        .dbg_stmt,
        .dbg_empty_stmt,
        .ret_addr,
        .frame_addr,
        .wasm_memory_size,
        .err_return_trace,
        .save_err_return_trace_index,
        .runtime_nav_ptr,
        .c_va_start,
        .work_item_id,
        .work_group_size,
        .work_group_id,
        .trap,
        .unreach,
        .block,
        .dbg_inline_block,
        .loop,
        .repeat,
        => {},

        .inferred_alloc, .inferred_alloc_comptime => unreachable,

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
        .c_va_arg,
        .c_va_copy,
        .abs,
        => {
            cb(ctx, &data_ptr.ty_op.operand);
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
        .set_err_return_trace,
        .c_va_end,
        .ret,
        .ret_safe,
        .ret_load,
        => {
            cb(ctx, &data_ptr.un_op);
        },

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
            const payload = data_ptr.ty_pl.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(air.extra.items[payload..][0..2]);
            cb(ctx, &refs[0]);
            cb(ctx, &refs[1]);
        },

        .dbg_var_ptr,
        .dbg_var_val,
        .dbg_arg_inline,
        .cond_br,
        .switch_br,
        .loop_switch_br,
        .@"try",
        .try_cold,
        .wasm_memory_grow,
        => {
            cb(ctx, &data_ptr.pl_op.operand);
        },

        .try_ptr, .try_ptr_cold => {
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload]);
            cb(ctx, ref_ptr);
        },

        .prefetch => {
            cb(ctx, &data_ptr.prefetch.ptr);
        },

        .call, .call_always_tail, .call_never_tail, .call_never_inline => {
            cb(ctx, &data_ptr.pl_op.operand);
            const payload = data_ptr.pl_op.payload;
            const args_len = air.extra.items[payload];
            const args: []Air.Inst.Ref = @ptrCast(air.extra.items[payload + 1 ..][0..args_len]);
            for (args) |*arg| cb(ctx, arg);
        },

        .select, .mul_add, .legalize_vec_store_elem => {
            cb(ctx, &data_ptr.pl_op.operand);
            const payload = data_ptr.pl_op.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(air.extra.items[payload..][0..2]);
            cb(ctx, &refs[0]);
            cb(ctx, &refs[1]);
        },

        .shuffle_one => {
            const mask_len: u32 = data_ptr.ty_pl.ty.vectorLen(zcu);
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload + mask_len]);
            cb(ctx, ref_ptr);
        },

        .shuffle_two => {
            const mask_len: u32 = data_ptr.ty_pl.ty.vectorLen(zcu);
            const payload = data_ptr.ty_pl.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(air.extra.items[payload + mask_len ..][0..2]);
            cb(ctx, &refs[0]);
            cb(ctx, &refs[1]);
        },

        .reduce, .reduce_optimized => {
            cb(ctx, &data_ptr.reduce.operand);
        },

        .cmp_vector, .cmp_vector_optimized => {
            // Air.VectorCmp = { lhs: Inst.Ref, rhs: Inst.Ref, op: CompareOperator }
            const payload = data_ptr.ty_pl.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(air.extra.items[payload..][0..2]);
            cb(ctx, &refs[0]);
            cb(ctx, &refs[1]);
        },

        .aggregate_init => {
            const ty_pl = data_ptr.ty_pl;
            const len = @as(usize, @intCast(ty_pl.ty.arrayLenIp(ip)));
            const elems: []Air.Inst.Ref = @ptrCast(air.extra.items[ty_pl.payload..][0..len]);
            for (elems) |*e| cb(ctx, e);
        },

        .union_init => {
            // Air.UnionInit = { field_index: u32, init: Inst.Ref }
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload + 1]);
            cb(ctx, ref_ptr);
        },

        .struct_field_ptr, .agg_field_val, .spirv_runtime_array_len => {
            // Air.StructField = { struct_operand: Inst.Ref, field_index: u32 }
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload]);
            cb(ctx, ref_ptr);
        },

        .field_parent_ptr => {
            // Air.FieldParentPtr = { field_ptr: Inst.Ref, field_index: u32 }
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload]);
            cb(ctx, ref_ptr);
        },

        .cmpxchg_strong, .cmpxchg_weak => {
            // Air.Cmpxchg = { ptr: Inst.Ref, expected_value: Inst.Ref, new_value: Inst.Ref, ... }
            const payload = data_ptr.ty_pl.payload;
            const refs: *[3]Air.Inst.Ref = @ptrCast(air.extra.items[payload..][0..3]);
            cb(ctx, &refs[0]);
            cb(ctx, &refs[1]);
            cb(ctx, &refs[2]);
        },

        .atomic_load => {
            cb(ctx, &data_ptr.atomic_load.ptr);
        },

        .atomic_rmw => {
            // pl_op.operand = ptr; extra Air.AtomicRmw = { operand: Inst.Ref, ... }
            cb(ctx, &data_ptr.pl_op.operand);
            const payload = data_ptr.pl_op.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload]);
            cb(ctx, ref_ptr);
        },

        .br, .switch_dispatch => {
            cb(ctx, &data_ptr.br.operand);
        },

        .assembly => {
            const unwrapped = air.unwrapAsm(inst);
            // Outputs and inputs are stored in `air.extra.items` right after `Air.Asm` header.
            const payload = data_ptr.ty_pl.payload;
            const extra_hdr = air.extraData(Air.Asm, payload);
            var extra_i = extra_hdr.end;
            for (0..unwrapped.outputs.len) |_| {
                const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[extra_i]);
                if (ref_ptr.* != .none) cb(ctx, ref_ptr);
                extra_i += 1;
            }
            for (0..unwrapped.inputs.len) |_| {
                const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[extra_i]);
                cb(ctx, ref_ptr);
                extra_i += 1;
            }
        },

        .legalize_compiler_rt_call => {
            const payload = data_ptr.legalize_compiler_rt_call.payload;
            const args_len = air.extra.items[payload];
            const args: []Air.Inst.Ref = @ptrCast(air.extra.items[payload + 1 ..][0..args_len]);
            for (args) |*arg| cb(ctx, arg);
        },
    }
}
