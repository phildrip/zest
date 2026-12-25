//! Human-readable Cranelift-style text printer for ZestSSA IR.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const SlotId = ir.SlotId;
const Cfg = cfg_mod.Cfg;

fn writeInstId(w: *std.Io.Writer, id: InstId) std.Io.Writer.Error!void {
    if (id == .none) {
        try w.writeAll("v_none");
    } else {
        try w.print("v{d}", .{id.index()});
    }
}

fn writeBlockId(w: *std.Io.Writer, id: BlockId) std.Io.Writer.Error!void {
    if (id == .none) {
        try w.writeAll("bb_none");
    } else {
        try w.print("bb{d}", .{id.index()});
    }
}

fn writeSlotId(w: *std.Io.Writer, id: SlotId) std.Io.Writer.Error!void {
    if (id == .none) {
        try w.writeAll("ss_none");
    } else {
        try w.print("ss{d}", .{id.index()});
    }
}

fn writeSignedOff(w: *std.Io.Writer, off: i32) std.Io.Writer.Error!void {
    if (off > 0) {
        try w.print("+{d}", .{off});
    } else if (off < 0) {
        try w.print("{d}", .{off});
    }
}

pub fn writeFunc(
    w: *std.Io.Writer,
    func: *const Func,
    cfg_opt: ?*const Cfg,
) std.Io.Writer.Error!void {
    if (cfg_opt) |cfg| {
        assert(cfg.block_count == func.blocks.items.len);
    }

    try w.print("fn @{s}(", .{func.name});
    if (func.blocks.items.len > 0) {
        for (func.blocks.items[0].params.items, 0..) |pid, i| {
            if (i > 0) try w.writeAll(", ");
            try writeInstId(w, pid);
            if (pid != .none and pid.index() < func.insts.items.len) {
                const p = func.instConst(pid);
                try w.print(": {s}", .{@tagName(p.ty)});
                if (func.zest_verified and i < 64) {
                    const bit = @as(u64, 1) << @intCast(i);
                    if ((func.param_const_ro_mask & bit) != 0) {
                        try w.writeAll(" const_ro");
                    } else if ((func.param_mut_noalias_mask & bit) != 0) {
                        try w.writeAll(" mut_noalias");
                    }
                }
            }
        }
    }
    try w.writeAll(")");
    if (func.ret_types.items.len == 1) {
        try w.print(" -> {s}", .{@tagName(func.ret_types.items[0])});
    } else if (func.ret_types.items.len > 1) {
        try w.writeAll(" -> (");
        for (func.ret_types.items, 0..) |rt, i| {
            if (i > 0) try w.writeAll(", ");
            try w.writeAll(@tagName(rt));
        }
        try w.writeAll(")");
    }
    try w.print(" ; ptr={d}b {s}", .{ func.target.ptr_bits, @tagName(func.target.endian) });
    if (func.zest_verified) try w.writeAll(" zest_verified");
    try w.writeAll("\n{\n");

    if (func.slots.items.len > 0) {
        try w.writeAll("  stack_slots:\n");
        for (func.slots.items, 0..) |slot, si| {
            try w.print("    ss{d}: size={d} align={d}", .{ si, slot.size, slot.alignment });
            if (slot.is_arg_area) try w.writeAll(" arg_area");
            if (slot.escaped) try w.writeAll(" escaped");
            try w.writeAll("\n");
        }
    }
    if (func.gpu_shared_slots.items.len > 0) {
        try w.writeAll("  gpu_shared_slots:\n");
        for (func.gpu_shared_slots.items, 0..) |slot, si| {
            try w.print("    sh{d}: [{d}]{s} align={d}\n", .{ si, slot.len, @tagName(slot.elem_ty), slot.alignment });
        }
    }

    for (func.blocks.items, 0..) |*blk, bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        try w.print("  bb{d}", .{bi});
        if (blk.params.items.len > 0) {
            try w.writeAll("(");
            for (blk.params.items, 0..) |pid, pi| {
                if (pi > 0) try w.writeAll(", ");
                try writeInstId(w, pid);
                if (pid != .none and pid.index() < func.insts.items.len) {
                    const p = func.instConst(pid);
                    try w.print(": {s}", .{@tagName(p.ty)});
                }
            }
            try w.writeAll(")");
        }
        try w.writeAll(":");
        if (cfg_opt) |cfg| {
            if (cfg.isReachable(bb)) {
                try w.writeAll(" ; preds=[");
                for (cfg.preds(bb), 0..) |pbb, pi| {
                    if (pi > 0) try w.writeAll(", ");
                    try writeBlockId(w, pbb);
                }
                try w.writeAll("]");
                if (cfg.idom[bi] != .none) {
                    try w.writeAll(" idom=");
                    try writeBlockId(w, cfg.idom[bi]);
                }
                if (cfg.loop_depth[bi] > 0) {
                    try w.print(" loop_depth={d}", .{cfg.loop_depth[bi]});
                }
            } else {
                try w.writeAll(" ; unreachable");
            }
        }
        try w.writeAll("\n");

        for (blk.insts.items) |iid| {
            try w.writeAll("    ");
            try writeInst(w, func, iid);
            try w.writeAll("\n");
        }
    }
    try w.writeAll("}\n");
}

fn writeArgList(w: *std.Io.Writer, args: []const InstId) std.Io.Writer.Error!void {
    try w.writeAll("(");
    for (args, 0..) |a, i| {
        if (i > 0) try w.writeAll(", ");
        try writeInstId(w, a);
    }
    try w.writeAll(")");
}

pub fn writeInst(w: *std.Io.Writer, func: *const Func, iid: InstId) std.Io.Writer.Error!void {
    if (iid == .none or iid.index() >= func.insts.items.len) {
        try writeInstId(w, iid);
        try w.writeAll(" = <invalid>");
        return;
    }
    const inst = func.instConst(iid);
    if (inst.ty != .void) {
        try writeInstId(w, iid);
        try w.print(": {s} = ", .{@tagName(inst.ty)});
    }
    try w.writeAll(@tagName(inst.op));

    switch (inst.op) {
        .block_param => try w.print(" #{d}", .{inst.data.param_index}),
        .iconst => try w.print(" {d}", .{inst.data.imm64}),
        .fconst => try w.print(" 0x{x}", .{inst.data.imm64}),
        .vzero, .undef, .trap, .unreach => {},
        .vsplat => {
            try w.print(" .{s} ", .{@tagName(inst.data.vsplat.elem)});
            try writeInstId(w, inst.data.vsplat.a);
        },
        .vbin => {
            try w.print(" {s}.{s} ", .{ @tagName(inst.data.vbin.op), @tagName(inst.data.vbin.elem) });
            try writeInstId(w, inst.data.vbin.a);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.vbin.b);
        },
        .vreduce => {
            try w.print(" {s}.{s} ", .{ @tagName(inst.data.vred.op), @tagName(inst.data.vred.elem) });
            try writeInstId(w, inst.data.vred.a);
        },
        .vextract => {
            try w.print(" .{s}[{d}] ", .{ @tagName(inst.data.vextract.elem), inst.data.vextract.lane });
            try writeInstId(w, inst.data.vextract.a);
        },
        .vinsert => {
            try w.print(" .{s}[{d}] ", .{ @tagName(inst.data.vinsert.elem), inst.data.vinsert.lane });
            try writeInstId(w, inst.data.vinsert.vec);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.vinsert.val);
        },
        .vload_ext => {
            const vl = inst.data.vload_ext;
            try w.print(" {s}.{s}->{s} [", .{ if (vl.signed) "sext" else "zext", @tagName(vl.src_elem), @tagName(vl.dst_elem) });
            try writeInstId(w, vl.ptr);
            try writeSignedOff(w, vl.off);
            try w.print("] align={d}", .{vl.flags.alignment()});
        },
        .vfma => {
            try w.print(" .{s} ", .{@tagName(inst.data.vfma.elem)});
            try writeInstId(w, inst.data.vfma.a);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.vfma.b);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.vfma.c);
        },
        .vcmp => {
            const vc = inst.data.vcmp;
            try w.print(" {s}.{d}.{s} ", .{ if (vc.is_float) "f" else "i", vc.cond, @tagName(vc.elem) });
            try writeInstId(w, vc.a);
            try w.writeAll(", ");
            try writeInstId(w, vc.b);
        },
        .vselect => {
            try w.print(" .{s} ", .{@tagName(inst.data.vselect.elem)});
            try writeInstId(w, inst.data.vselect.mask);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.vselect.t);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.vselect.f);
        },
        .vmovemask => {
            try w.writeAll(" ");
            try writeInstId(w, inst.data.un.a);
        },
        .vshufb => {
            try w.writeAll(" ");
            try writeInstId(w, inst.data.bin.a);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.bin.b);
        },
        .vshift_imm => {
            const vs = inst.data.vshift_imm;
            try w.print(" .{s}.{s} ", .{ @tagName(vs.op), @tagName(vs.elem) });
            try writeInstId(w, vs.a);
            try w.print(", {d}", .{vs.amt});
        },
        .stack_addr => {
            try w.writeAll(" ");
            try writeSlotId(w, inst.data.slot_off.slot);
            if (inst.data.slot_off.off != 0) {
                try w.print("+{d}", .{inst.data.slot_off.off});
            }
        },
        .sym_addr, .tls_addr => {
            try w.print(" {s}#{d}", .{ @tagName(inst.data.sym.kind), inst.data.sym.id });
            if (inst.data.sym.is_extern) try w.writeAll(" extern");
        },
        .arg_addr => try w.print(" +{d}", .{inst.data.param_index}),
        .call_arg_addr => try w.print(" +{d}", .{inst.data.param_index}),
        .ret_addr, .a64_isb => {},
        .load => {
            try w.writeAll(" [");
            try writeInstId(w, inst.data.load.ptr);
            try writeSignedOff(w, inst.data.load.off);
            try w.print("] align={d}", .{inst.data.load.flags.alignment()});
            if (inst.data.load.flags.addr_space != .generic) try w.print(" addrspace={s}", .{@tagName(inst.data.load.flags.addr_space)});
            if (inst.data.load.flags.is_volatile) try w.writeAll(" volatile");
            if (inst.data.load.flags.is_atomic) try w.writeAll(" atomic");
        },
        .store => {
            try w.writeAll(" [");
            try writeInstId(w, inst.data.store.ptr);
            try writeSignedOff(w, inst.data.store.off);
            try w.writeAll("], ");
            try writeInstId(w, inst.data.store.val);
            try w.print(" align={d}", .{inst.data.store.flags.alignment()});
            if (inst.data.store.flags.addr_space != .generic) try w.print(" addrspace={s}", .{@tagName(inst.data.store.flags.addr_space)});
            if (inst.data.store.flags.is_volatile) try w.writeAll(" volatile");
            if (inst.data.store.flags.is_atomic) try w.writeAll(" atomic");
        },
        .memcpy, .memmove, .memset => {
            try w.writeAll(" ");
            try writeInstId(w, inst.data.mem_op.dst);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.mem_op.src_or_byte);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.mem_op.len);
            try w.print(" align={d}", .{inst.data.mem_op.flags.alignment()});
            if (inst.data.mem_op.flags.is_volatile) try w.writeAll(" volatile");
            if (inst.data.mem_op.flags.is_atomic) try w.writeAll(" atomic");
        },
        .neg,
        .bit_not,
        .asm_barrier,
        .a64_xpaclri,
        .a64_capture_context,
        .clz,
        .ctz,
        .popcnt,
        .bswap,
        .bit_reverse,
        .fneg,
        .fabs,
        .fsqrt,
        .ffloor,
        .fceil,
        .ftrunc,
        .fround,
        .fround_even,
        .fexp,
        .zext,
        .sext,
        .trunc,
        .bitcast,
        .int_to_float_s,
        .int_to_float_u,
        .float_to_int_s,
        .float_to_int_u,
        .float_cast,
        .f16_to_f32,
        .ptr_to_int,
        .int_to_ptr,
        .call_ret2,
        .a64_aesmc,
        .a64_aesimc,
        => {
            try w.writeAll(" ");
            try writeInstId(w, inst.data.un.a);
        },
        .a64_sha256su0,
        .a64_aese,
        .a64_aesd,
        .a64_pmull,
        .a64_pmull2,
        .a64_tbl,
        .a64_ext12,
        .add,
        .sub,
        .mul,
        .mul_hi_u,
        .mul_hi_s,
        .div_u,
        .div_s,
        .rem_u,
        .rem_s,
        .bit_and,
        .bit_or,
        .bit_xor,
        .shl,
        .shr_u,
        .shr_s,
        .rotl,
        .rotr,
        .ptr_add,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fmin,
        .fmax,
        .gpu_pack_f16x2,
        => {
            try w.writeAll(" ");
            try writeInstId(w, inst.data.bin.a);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.bin.b);
        },
        .icmp => {
            try w.print(" {s} ", .{@tagName(inst.data.icmp.cond)});
            try writeInstId(w, inst.data.icmp.a);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.icmp.b);
        },
        .fcmp => {
            try w.print(" {s} ", .{@tagName(inst.data.fcmp.cond)});
            try writeInstId(w, inst.data.fcmp.a);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.fcmp.b);
        },
        .select => {
            try w.writeAll(" ");
            try writeInstId(w, inst.data.select.cond);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.select.t);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.select.f);
        },
        .fma, .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
            try w.writeAll(" ");
            try writeInstId(w, inst.data.fma.a);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.fma.b);
            try w.writeAll(", ");
            try writeInstId(w, inst.data.fma.c);
        },
        .gpu_builtin => try w.print(" {s}", .{@tagName(inst.data.gpu_builtin)}),
        .gpu_push_const => try w.print(" +{d}", .{inst.data.gpu_push_const}),
        .gpu_shared_ptr => {
            try w.print(" sh{d}", .{inst.data.slot_off.slot.index()});
            if (inst.data.slot_off.off != 0) try w.print("+{d}", .{inst.data.slot_off.off});
        },
        .gpu_barrier => try w.print(" {s}", .{@tagName(inst.data.gpu_barrier)}),
        .gpu_subgroup => {
            try w.print(" {s} ", .{@tagName(inst.data.gpu_subgroup.op)});
            try writeInstId(w, inst.data.gpu_subgroup.a);
        },
        .gpu_mma => {
            try w.print(" {s} (", .{@tagName(inst.data.gpu_mma.kind)});
            for (func.extraInsts(inst.data.gpu_mma.args), 0..) |aid, idx| {
                if (idx > 0) try w.writeAll(", ");
                try writeInstId(w, aid);
            }
            try w.writeAll(")");
        },
        .gpu_mma_extract => {
            try w.writeAll(" ");
            try writeInstId(w, inst.data.gpu_mma_extract.mma);
            try w.print("[{d}]", .{inst.data.gpu_mma_extract.lane});
        },
        .gpu_cp_async => {
            const cp = inst.data.gpu_cp_async;
            try w.print(" {s} [", .{@tagName(cp.mode)});
            try writeInstId(w, cp.dst_shared);
            try w.writeAll("], [");
            try writeInstId(w, cp.src_global);
            try w.writeAll("]");
        },
        .gpu_cp_async_ctl => {
            const ctl = inst.data.gpu_cp_async_ctl;
            try w.print(" {s}", .{@tagName(ctl.op)});
            if (ctl.op == .wait_group) try w.print(" {d}", .{ctl.count});
        },
        .gpu_ldmatrix => {
            const lm = inst.data.gpu_ldmatrix;
            try w.print(" {s} [", .{@tagName(lm.kind)});
            try writeInstId(w, lm.ptr);
            try w.writeAll("]");
        },
        .gpu_ldmatrix_extract => {
            try w.writeAll(" ");
            try writeInstId(w, inst.data.gpu_ldmatrix_extract.tok);
            try w.print("[{d}]", .{inst.data.gpu_ldmatrix_extract.lane});
        },
        .gpu_atomic => {
            const at = inst.data.gpu_atomic;
            try w.print(" {s} [", .{@tagName(at.op)});
            try writeInstId(w, at.ptr);
            try w.writeAll("], ");
            try writeInstId(w, at.val);
            if (at.flags.addr_space != .generic) try w.print(" addrspace={s}", .{@tagName(at.flags.addr_space)});
        },
        .atomic_rmw => {
            const at = inst.data.atomic_rmw;
            try w.print(" {s} [", .{@tagName(at.op)});
            try writeInstId(w, at.ptr);
            try w.writeAll("], ");
            try writeInstId(w, at.val);
        },
        .atomic_cmpxchg => {
            const cx = inst.data.atomic_cmpxchg;
            try w.print(" {s} [", .{if (cx.is_weak) "weak" else "strong"});
            try writeInstId(w, cx.ptr);
            try w.writeAll("], ");
            try writeInstId(w, cx.expected);
            try w.writeAll(", ");
            try writeInstId(w, cx.new_val);
        },
        .call => {
            try w.print(" {s}#{d}", .{ @tagName(inst.data.call.sym_kind), inst.data.call.sym_id });
            try writeArgList(w, func.extraInsts(inst.data.call.args));
            if (inst.data.call.cc != 0) try w.print(" cc={d}", .{inst.data.call.cc});
            if (inst.data.call.sysv_varargs_fp_count.count()) |fp_n| {
                try w.print(" sysv_varargs_fp={d}", .{fp_n});
            }
        },
        .call_indirect => {
            try w.writeAll(" ");
            try writeArgList(w, func.extraInsts(inst.data.call.args));
            if (inst.data.call.cc != 0) try w.print(" cc={d}", .{inst.data.call.cc});
            if (inst.data.call.sysv_varargs_fp_count.count()) |fp_n| {
                try w.print(" sysv_varargs_fp={d}", .{fp_n});
            }
        },
        .jmp => {
            try w.writeAll(" ");
            try writeBlockId(w, inst.data.jmp.target);
            try writeArgList(w, func.extraInsts(inst.data.jmp.args));
        },
        .br_if => {
            const br = func.getBrIf(inst.data.br_if.payload);
            try w.writeAll(" ");
            try writeInstId(w, inst.data.br_if.cond);
            try w.writeAll(", ");
            try writeBlockId(w, br.then_bb);
            try writeArgList(w, func.extraInsts(br.then_args));
            try w.writeAll(", ");
            try writeBlockId(w, br.else_bb);
            try writeArgList(w, func.extraInsts(br.else_args));
        },
        .br_table => {
            const view = func.getBrTable(inst.data.br_table.payload);
            try w.writeAll(" ");
            try writeInstId(w, inst.data.br_table.val);
            try w.writeAll(" [");
            for (0..view.case_count) |ci| {
                if (ci > 0) try w.writeAll(", ");
                const c = view.caseAt(func, @intCast(ci));
                if (c.lo == c.hi) {
                    try w.print("{d}=>", .{c.lo});
                } else {
                    try w.print("{d}..={d}=>", .{ c.lo, c.hi });
                }
                try writeBlockId(w, c.target);
                try writeArgList(w, func.extraInsts(c.args));
            }
            if (view.case_count > 0) try w.writeAll(", ");
            try w.writeAll("_=>");
            try writeBlockId(w, view.default_bb);
            try writeArgList(w, func.extraInsts(view.default_args));
            try w.writeAll("]");
        },
        .ret => {
            const vals = func.extraInsts(inst.data.ret.vals);
            if (vals.len > 0) {
                try w.writeAll(" ");
                for (vals, 0..) |v, i| {
                    if (i > 0) try w.writeAll(", ");
                    try writeInstId(w, v);
                }
            }
        },
    }
}
