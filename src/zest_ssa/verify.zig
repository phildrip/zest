//! Ruthless structural, type, CFG, and SSA dominance verifier for ZestSSA.
//!
//! Intended to run after `lower_air` and after every optimization pass during
//! testing and Debug builds so compiler bugs fail fast at the exact pass that
//! introduced them.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ExtraRange = ir.ExtraRange;
const ScalarType = ir.ScalarType;
const Cfg = cfg_mod.Cfg;

pub const VerifyError = error{
    EmptyFunction,
    InvalidTargetConfig,
    EntryBlockHasPredecessor,
    MissingTerminator,
    MidBlockTerminator,
    InvalidBlockParamPlacement,
    InvalidBlockParamIndex,
    DuplicateInstPlacement,
    InstBlockMismatch,
    InvalidBlockTarget,
    InvalidInstRef,
    InvalidSlotRef,
    InvalidExtraRange,
    VoidValueUse,
    BlockArgCountMismatch,
    BlockArgTypeMismatch,
    UseDoesNotDominate,
    TypeMismatch,
    InvalidImmediate,
    InvalidSwitchCaseRange,
    RetArityMismatch,
    RetTypeMismatch,
    InvalidZestMetadata,
} || Allocator.Error;

pub fn verify(gpa: Allocator, func: *const Func) VerifyError!void {
    if (func.target.ptr_bits != 32 and func.target.ptr_bits != 64) return error.InvalidTargetConfig;
    if (func.blocks.items.len == 0) return error.EmptyFunction;
    if (func.blocks.items.len >= std.math.maxInt(u32)) return error.InvalidBlockTarget;
    if (func.insts.items.len >= std.math.maxInt(u32)) return error.InvalidInstRef;
    if (func.slots.items.len >= std.math.maxInt(u32)) return error.InvalidSlotRef;
    if (func.extra.items.len > std.math.maxInt(u32)) return error.InvalidExtraRange;

    for (func.slots.items) |slot| {
        if (slot.alignment == 0 or !std.math.isPowerOfTwo(slot.alignment)) {
            return error.InvalidSlotRef;
        }
    }
    if (func.gpu_shared_slots.items.len >= std.math.maxInt(u32)) return error.InvalidSlotRef;
    for (func.gpu_shared_slots.items) |slot| {
        if (slot.len == 0 or slot.elem_ty == .void or slot.elem_ty.isVector()) {
            return error.InvalidSlotRef;
        }
        if (slot.alignment == 0 or !std.math.isPowerOfTwo(slot.alignment)) {
            return error.InvalidSlotRef;
        }
    }

    const num_blocks = func.blocks.items.len;
    const num_insts = func.insts.items.len;

    // 1. Validate all block/instruction placement & uniqueness across ALL blocks first
    // (before Cfg.compute so malformed terminators or out-of-range block IDs fail cleanly).
    const seen_inst = try gpa.alloc(bool, num_insts);
    defer gpa.free(seen_inst);
    @memset(seen_inst, false);

    // Per-instruction position within its block: params get 0..params.len-1, body insts get params.len..
    const inst_pos = try gpa.alloc(u32, num_insts);
    defer gpa.free(inst_pos);
    @memset(inst_pos, std.math.maxInt(u32));

    for (func.blocks.items, 0..) |*blk, bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        var pos: u32 = 0;

        for (blk.params.items, 0..) |pid, pi| {
            if (pid == .none or pid.index() >= num_insts) return error.InvalidInstRef;
            const idx = pid.index();
            if (seen_inst[idx]) return error.DuplicateInstPlacement;
            seen_inst[idx] = true;
            inst_pos[idx] = pos;
            pos += 1;

            const inst = &func.insts.items[idx];
            if (inst.op != .block_param) return error.InvalidBlockParamPlacement;
            if (inst.ty == .void) return error.TypeMismatch;
            if (inst.block != bb) return error.InstBlockMismatch;
            if (inst.data.param_index != pi) return error.InvalidBlockParamIndex;
        }

        // Validate Core Zest parameter metadata once entry block parameters are verified.
        if (bi == 0) {
            const combined = func.param_const_ro_mask | func.param_mut_noalias_mask;
            if (!func.zest_verified and combined != 0) return error.InvalidZestMetadata;
            if ((func.param_const_ro_mask & func.param_mut_noalias_mask) != 0) return error.InvalidZestMetadata;
            var rem_bits = combined;
            while (rem_bits != 0) {
                const bit_idx: usize = @ctz(rem_bits);
                rem_bits &= rem_bits - 1;
                if (bit_idx >= blk.params.items.len) return error.InvalidZestMetadata;
                const p_inst = func.instConst(blk.params.items[bit_idx]);
                if (p_inst.ty != .ptr) return error.InvalidZestMetadata;
            }
            for (func.param_deref, 0..) |dinfo, di| {
                if (dinfo.bytes == 0 and dinfo.align_log2 == 0) continue;
                if (dinfo.bytes == 0) return error.InvalidZestMetadata;
                if (!func.zest_verified) return error.InvalidZestMetadata;
                if (di >= blk.params.items.len) return error.InvalidZestMetadata;
                if (func.instConst(blk.params.items[di]).ty != .ptr) return error.InvalidZestMetadata;
            }
            for (func.param_slice_len, 0..) |len_idx, di| {
                if (len_idx == 0xff) continue;
                if (di >= blk.params.items.len or len_idx >= blk.params.items.len or len_idx == di) {
                    return error.InvalidZestMetadata;
                }
                if (func.instConst(blk.params.items[di]).ty != .ptr) return error.InvalidZestMetadata;
                if (func.instConst(blk.params.items[len_idx]).ty != func.target.ptrIntType()) return error.InvalidZestMetadata;
            }
        }

        if (blk.insts.items.len == 0) return error.MissingTerminator;
        for (blk.insts.items, 0..) |iid, ii| {
            if (iid == .none or iid.index() >= num_insts) return error.InvalidInstRef;
            const idx = iid.index();
            if (seen_inst[idx]) return error.DuplicateInstPlacement;
            seen_inst[idx] = true;
            inst_pos[idx] = pos;
            pos += 1;

            const inst = &func.insts.items[idx];
            if (inst.op == .block_param) return error.InvalidBlockParamPlacement;
            if (inst.block != bb) return error.InstBlockMismatch;

            const is_last = (ii + 1 == blk.insts.items.len);
            if (inst.op.isTerminator() and !is_last) return error.MidBlockTerminator;
            if (!inst.op.isTerminator() and is_last) return error.MissingTerminator;

            if (inst.op == .call_ret2) {
                if (ii == 0) return error.TypeMismatch;
                const prev_id = blk.insts.items[ii - 1];
                const prev = func.instConst(prev_id);
                if (inst.data.un.a != prev_id) return error.TypeMismatch;
                if (prev.op != .call and prev.op != .call_indirect) return error.TypeMismatch;
                if (inst.ty == .void or prev.ty == .void) return error.TypeMismatch;
            }

            try verifyExtraBounds(func, inst, num_blocks);
        }
    }

    // 2. Compute CFG & dominators.
    var cfg = try Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);

    // 3. Verify EVERY block's operand refs, types, switch tables, and edge args
    // (including unreachable blocks so downstream printers/passes never crash),
    // and enforce strict SSA dominance on all reachable blocks.
    const entry_bb = BlockId.fromIndex(0);
    for (func.blocks.items, 0..) |*blk, bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const is_reachable = cfg.isReachable(bb);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            const use_pos = inst_pos[iid.index()];

            const OpCtx = struct {
                func: *const Func,
                cfg: *const Cfg,
                inst_pos: []const u32,
                use_bb: BlockId,
                use_pos: u32,
                use_op: ir.Opcode,
                is_reachable: bool,
                num_insts: usize,
            };
            var octx: OpCtx = .{
                .func = func,
                .cfg = &cfg,
                .inst_pos = inst_pos,
                .use_bb = bb,
                .use_pos = use_pos,
                .use_op = inst.op,
                .is_reachable = is_reachable,
                .num_insts = num_insts,
            };
            try func.forEachOperand(inst, &octx, VerifyError, struct {
                fn cb(c: *OpCtx, op_id: InstId) VerifyError!void {
                    if (op_id == .none or op_id.index() >= c.num_insts) return error.InvalidInstRef;
                    const op_idx = op_id.index();
                    const def_pos = c.inst_pos[op_idx];
                    if (def_pos == std.math.maxInt(u32)) return error.InvalidInstRef;
                    const def = c.func.instConst(op_id);
                    if (def.ty == .void) return error.VoidValueUse;
                    // Opaque `.gpu_mma` / `.gpu_ldmatrix` tokens may only be consumed by their matching extract op.
                    if (def.op == .gpu_mma and c.use_op != .gpu_mma_extract) return error.TypeMismatch;
                    if (def.op == .gpu_ldmatrix and c.use_op != .gpu_ldmatrix_extract) return error.TypeMismatch;
                    if (!c.is_reachable) return;
                    if (!c.cfg.isReachable(def.block)) return error.UseDoesNotDominate;
                    if (def.block == c.use_bb) {
                        if (def_pos >= c.use_pos) return error.UseDoesNotDominate;
                    } else {
                        if (!c.cfg.strictlyDominates(def.block, c.use_bb)) return error.UseDoesNotDominate;
                    }
                }
            }.cb);

            try verifyInstTypes(gpa, func, inst);

            if (inst.op.isTerminator()) {
                const EdgeCtx = struct {
                    func: *const Func,
                    entry: BlockId,
                };
                var ectx: EdgeCtx = .{ .func = func, .entry = entry_bb };
                try func.forEachSuccEdge(inst, &ectx, VerifyError, struct {
                    fn cb(c: *EdgeCtx, target: BlockId, args_range: ExtraRange) VerifyError!void {
                        if (target == c.entry) return error.EntryBlockHasPredecessor;
                        const target_blk = c.func.blockConst(target);
                        const edge_args = c.func.extraInsts(args_range);
                        if (edge_args.len != target_blk.params.items.len) {
                            return error.BlockArgCountMismatch;
                        }
                        for (edge_args, target_blk.params.items) |arg_id, param_id| {
                            const arg_inst = c.func.instConst(arg_id);
                            if (arg_inst.op == .gpu_mma or arg_inst.op == .gpu_ldmatrix) return error.TypeMismatch;
                            if (arg_inst.ty != c.func.instConst(param_id).ty) {
                                return error.BlockArgTypeMismatch;
                            }
                        }
                    }
                }.cb);
            }
        }
    }
}

fn checkExtraRange(func: *const Func, range: ExtraRange) VerifyError!void {
    const end = @as(u64, range.start) + @as(u64, range.len);
    if (end > func.extra.items.len) return error.InvalidExtraRange;
}

fn verifyExtraBounds(func: *const Func, inst: *const Inst, num_blocks: usize) VerifyError!void {
    switch (inst.op) {
        .jmp => {
            if (inst.data.jmp.target == .none or inst.data.jmp.target.index() >= num_blocks) {
                return error.InvalidBlockTarget;
            }
            try checkExtraRange(func, inst.data.jmp.args);
        },
        .br_if => {
            if (@as(u64, inst.data.br_if.payload) + 6 > func.extra.items.len) {
                return error.InvalidExtraRange;
            }
            const br = func.getBrIf(inst.data.br_if.payload);
            if (br.then_bb == .none or br.then_bb.index() >= num_blocks) return error.InvalidBlockTarget;
            if (br.else_bb == .none or br.else_bb.index() >= num_blocks) return error.InvalidBlockTarget;
            try checkExtraRange(func, br.then_args);
            try checkExtraRange(func, br.else_args);
        },
        .br_table => {
            if (@as(u64, inst.data.br_table.payload) + 4 > func.extra.items.len) {
                return error.InvalidExtraRange;
            }
            const view = func.getBrTable(inst.data.br_table.payload);
            if (view.default_bb == .none or view.default_bb.index() >= num_blocks) {
                return error.InvalidBlockTarget;
            }
            try checkExtraRange(func, view.default_args);
            const table_end = @as(u64, view.cases_base) + @as(u64, view.case_count) * 7;
            if (table_end > func.extra.items.len) return error.InvalidExtraRange;
            for (0..view.case_count) |ci| {
                const c = view.caseAt(func, @intCast(ci));
                if (c.lo > c.hi) return error.InvalidSwitchCaseRange;
                if (c.target == .none or c.target.index() >= num_blocks) return error.InvalidBlockTarget;
                try checkExtraRange(func, c.args);
            }
        },
        .call => {
            if (inst.data.call.sym_kind == .extern_sym and inst.data.call.sym_id >= func.extern_syms.items.len) {
                return error.InvalidInstRef;
            }
            try checkExtraRange(func, inst.data.call.args);
        },
        .call_indirect => try checkExtraRange(func, inst.data.call.args),
        .gpu_mma => try checkExtraRange(func, inst.data.gpu_mma.args),
        .ret => try checkExtraRange(func, inst.data.ret.vals),
        else => {},
    }
}

fn verifyInstTypes(gpa: Allocator, func: *const Func, inst: *const Inst) VerifyError!void {
    const target = func.target;
    switch (inst.op) {
        .block_param => unreachable,
        .iconst => {
            if (!inst.ty.isInt()) return error.TypeMismatch;
            const bits = inst.ty.bitSize(target);
            if (bits < 64) {
                const mask = (@as(u64, 1) << @intCast(bits)) - 1;
                if (inst.data.imm64 > mask) return error.InvalidImmediate;
            }
        },
        .fconst => {
            if (!inst.ty.isFloat()) return error.TypeMismatch;
        },
        .vzero => {
            if (!inst.ty.isVector()) return error.TypeMismatch;
        },
        .vsplat => {
            if (!inst.ty.isVector()) return error.TypeMismatch;
            if (func.instConst(inst.data.vsplat.a).ty != inst.data.vsplat.elem.scalarType()) return error.TypeMismatch;
        },
        .vbin => {
            if (!inst.ty.isVector()) return error.TypeMismatch;
            if (func.instConst(inst.data.vbin.a).ty != inst.ty) return error.TypeMismatch;
            if (func.instConst(inst.data.vbin.b).ty != inst.ty) return error.TypeMismatch;
            if (inst.data.vbin.elem == .f32 or inst.data.vbin.elem == .f64) {
                switch (inst.data.vbin.op) {
                    .add, .sub, .mul => {},
                    else => return error.TypeMismatch,
                }
            }
        },
        .vreduce => {
            const src_ty = func.instConst(inst.data.vred.a).ty;
            if (!src_ty.isVector()) return error.TypeMismatch;
            if (inst.data.vred.elem == .f32 or inst.data.vred.elem == .f64) return error.TypeMismatch;
            if (inst.ty != inst.data.vred.elem.scalarType()) return error.TypeMismatch;
        },
        .vextract => {
            const vx = inst.data.vextract;
            const src_ty = func.instConst(vx.a).ty;
            if (!src_ty.isVector()) return error.TypeMismatch;
            const lanes: u32 = (if (src_ty == .v256) @as(u32, 32) else @as(u32, 16)) / vx.elem.byteSize();
            if (vx.lane >= lanes) return error.InvalidImmediate;
            if (inst.ty != vx.elem.scalarType()) return error.TypeMismatch;
        },
        .vinsert => {
            const vi = inst.data.vinsert;
            if (!inst.ty.isVector()) return error.TypeMismatch;
            if (func.instConst(vi.vec).ty != inst.ty) return error.TypeMismatch;
            if (func.instConst(vi.val).ty != vi.elem.scalarType()) return error.TypeMismatch;
            const lanes: u32 = (if (inst.ty == .v256) @as(u32, 32) else @as(u32, 16)) / vi.elem.byteSize();
            if (vi.lane >= lanes) return error.InvalidImmediate;
        },
        .vload_ext => {
            const vl = inst.data.vload_ext;
            if (!inst.ty.isVector()) return error.TypeMismatch;
            if (func.instConst(vl.ptr).ty != .ptr) return error.TypeMismatch;
            if (vl.src_elem == .f32 or vl.src_elem == .f64 or vl.dst_elem == .f32 or vl.dst_elem == .f64) return error.TypeMismatch;
            if (vl.src_elem.byteSize() >= vl.dst_elem.byteSize()) return error.TypeMismatch;
        },
        .vfma => {
            const vf = inst.data.vfma;
            if (!inst.ty.isVector()) return error.TypeMismatch;
            if (vf.elem != .f32 and vf.elem != .f64) return error.TypeMismatch;
            if (func.instConst(vf.a).ty != inst.ty or func.instConst(vf.b).ty != inst.ty or func.instConst(vf.c).ty != inst.ty) {
                return error.TypeMismatch;
            }
        },
        .vcmp => {
            const vc = inst.data.vcmp;
            if (!inst.ty.isVector()) return error.TypeMismatch;
            if (func.instConst(vc.a).ty != inst.ty or func.instConst(vc.b).ty != inst.ty) return error.TypeMismatch;
            const elem_is_float = vc.elem == .f32 or vc.elem == .f64;
            if (vc.is_float != elem_is_float) return error.TypeMismatch;
        },
        .vselect => {
            const vs = inst.data.vselect;
            if (!inst.ty.isVector()) return error.TypeMismatch;
            if (func.instConst(vs.mask).ty != inst.ty or func.instConst(vs.t).ty != inst.ty or func.instConst(vs.f).ty != inst.ty) {
                return error.TypeMismatch;
            }
        },
        .vmovemask => {
            if (inst.ty != .i32) return error.TypeMismatch;
            if (!func.instConst(inst.data.un.a).ty.isVector()) return error.TypeMismatch;
        },
        .vshufb => {
            if (!inst.ty.isVector()) return error.TypeMismatch;
            if (func.instConst(inst.data.bin.a).ty != inst.ty or func.instConst(inst.data.bin.b).ty != inst.ty) {
                return error.TypeMismatch;
            }
        },
        .vshift_imm => {
            const vs = inst.data.vshift_imm;
            if (!inst.ty.isVector()) return error.TypeMismatch;
            if (func.instConst(vs.a).ty != inst.ty) return error.TypeMismatch;
            switch (vs.elem) {
                .i16, .i32, .i64 => {},
                else => return error.TypeMismatch,
            }
            if (vs.amt >= vs.elem.bitWidth()) return error.InvalidImmediate;
        },
        .undef => {
            if (inst.ty == .void) return error.TypeMismatch;
        },
        .stack_addr => {
            if (inst.ty != .ptr) return error.TypeMismatch;
            const slot = inst.data.slot_off.slot;
            if (slot == .none or slot.index() >= func.slots.items.len) return error.InvalidSlotRef;
        },
        .sym_addr => {
            if (inst.ty != .ptr) return error.TypeMismatch;
            if (inst.data.sym.kind == .uav and inst.data.sym.id >= func.uavs.items.len) {
                return error.InvalidInstRef;
            }
            if (inst.data.sym.kind == .lazy_sym and inst.data.sym.id >= func.lazy_syms.items.len) {
                return error.InvalidInstRef;
            }
            if (inst.data.sym.kind == .extern_sym and inst.data.sym.id >= func.extern_syms.items.len) {
                return error.InvalidInstRef;
            }
        },
        .tls_addr => {
            if (inst.ty != .ptr) return error.TypeMismatch;
            if (inst.data.sym.kind != .nav) return error.InvalidInstRef;
        },
        .arg_addr, .call_arg_addr, .ret_addr => {
            if (inst.ty != .ptr) return error.TypeMismatch;
        },
        .a64_isb => {
            if (inst.ty != .void) return error.TypeMismatch;
        },
        .asm_barrier => {
            if (inst.ty != .void) return error.TypeMismatch;
            if (func.instConst(inst.data.un.a).ty == .void) return error.TypeMismatch;
        },
        .a64_xpaclri => {
            if (inst.ty != .i64 and inst.ty != .ptr) return error.TypeMismatch;
            if (func.instConst(inst.data.un.a).ty != inst.ty) return error.TypeMismatch;
        },
        .a64_capture_context => {
            if (inst.ty != .void) return error.TypeMismatch;
            if (func.instConst(inst.data.un.a).ty != .ptr) return error.TypeMismatch;
        },
        .load => {
            if (inst.ty == .void) return error.TypeMismatch;
            if (func.instConst(inst.data.load.ptr).ty != .ptr) return error.TypeMismatch;
            if (inst.data.load.flags.is_atomic) {
                if (inst.ty == .i1 or inst.ty.isVector()) return error.TypeMismatch;
                if (inst.data.load.flags.alignment() < inst.ty.byteSize(target)) return error.TypeMismatch;
            }
        },
        .store => {
            if (inst.ty != .void) return error.TypeMismatch;
            if (func.instConst(inst.data.store.ptr).ty != .ptr) return error.TypeMismatch;
            const val_ty = func.instConst(inst.data.store.val).ty;
            if (val_ty == .void) return error.TypeMismatch;
            if (inst.data.store.flags.is_atomic) {
                if (val_ty == .i1 or val_ty.isVector()) return error.TypeMismatch;
                if (inst.data.store.flags.alignment() < val_ty.byteSize(target)) return error.TypeMismatch;
            }
        },
        .memcpy, .memmove => {
            if (inst.ty != .void) return error.TypeMismatch;
            if (inst.data.mem_op.flags.is_atomic) return error.TypeMismatch;
            if (func.instConst(inst.data.mem_op.dst).ty != .ptr) return error.TypeMismatch;
            if (func.instConst(inst.data.mem_op.src_or_byte).ty != .ptr) return error.TypeMismatch;
            if (func.instConst(inst.data.mem_op.len).ty != target.ptrIntType()) return error.TypeMismatch;
        },
        .memset => {
            if (inst.ty != .void) return error.TypeMismatch;
            if (inst.data.mem_op.flags.is_atomic) return error.TypeMismatch;
            if (func.instConst(inst.data.mem_op.dst).ty != .ptr) return error.TypeMismatch;
            if (func.instConst(inst.data.mem_op.src_or_byte).ty != .i8) return error.TypeMismatch;
            if (func.instConst(inst.data.mem_op.len).ty != target.ptrIntType()) return error.TypeMismatch;
        },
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
        => {
            if (!inst.ty.isInt()) return error.TypeMismatch;
            if (func.instConst(inst.data.bin.a).ty != inst.ty) return error.TypeMismatch;
            if (func.instConst(inst.data.bin.b).ty != inst.ty) return error.TypeMismatch;
        },
        .neg, .bit_not, .clz, .ctz, .popcnt, .bswap, .bit_reverse => {
            if (!inst.ty.isInt()) return error.TypeMismatch;
            if (func.instConst(inst.data.un.a).ty != inst.ty) return error.TypeMismatch;
        },
        .ptr_add => {
            if (inst.ty != .ptr) return error.TypeMismatch;
            if (func.instConst(inst.data.bin.a).ty != .ptr) return error.TypeMismatch;
            if (func.instConst(inst.data.bin.b).ty != target.ptrIntType()) return error.TypeMismatch;
        },
        .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax => {
            if (!inst.ty.isFloat()) return error.TypeMismatch;
            if (func.instConst(inst.data.bin.a).ty != inst.ty) return error.TypeMismatch;
            if (func.instConst(inst.data.bin.b).ty != inst.ty) return error.TypeMismatch;
        },
        .fneg, .fabs, .fsqrt, .ffloor, .fceil, .ftrunc, .fround, .fround_even, .fexp => {
            if (!inst.ty.isFloat()) return error.TypeMismatch;
            if (func.instConst(inst.data.un.a).ty != inst.ty) return error.TypeMismatch;
        },
        .f16_to_f32 => {
            if (inst.ty != .f32) return error.TypeMismatch;
            const aty = func.instConst(inst.data.un.a).ty;
            if (aty != .i16 and aty != .i32) return error.TypeMismatch;
        },
        .gpu_pack_f16x2 => {
            if (inst.ty != .i32) return error.TypeMismatch;
            if (func.instConst(inst.data.bin.a).ty != .f32) return error.TypeMismatch;
            if (func.instConst(inst.data.bin.b).ty != .f32) return error.TypeMismatch;
        },
        .icmp => {
            if (inst.ty != .i1) return error.TypeMismatch;
            const aty = func.instConst(inst.data.icmp.a).ty;
            const bty = func.instConst(inst.data.icmp.b).ty;
            if (aty != bty) return error.TypeMismatch;
            if (!aty.isInt() and aty != .ptr) return error.TypeMismatch;
        },
        .fcmp => {
            if (inst.ty != .i1) return error.TypeMismatch;
            const aty = func.instConst(inst.data.fcmp.a).ty;
            const bty = func.instConst(inst.data.fcmp.b).ty;
            if (aty != bty or !aty.isFloat()) return error.TypeMismatch;
        },
        .select => {
            if (inst.ty == .void) return error.TypeMismatch;
            if (func.instConst(inst.data.select.cond).ty != .i1) return error.TypeMismatch;
            if (func.instConst(inst.data.select.t).ty != inst.ty) return error.TypeMismatch;
            if (func.instConst(inst.data.select.f).ty != inst.ty) return error.TypeMismatch;
        },
        .a64_aesmc, .a64_aesimc => {
            if (inst.ty != .v128) return error.TypeMismatch;
            if (func.instConst(inst.data.un.a).ty != .v128) return error.TypeMismatch;
        },
        .a64_sha256su0, .a64_aese, .a64_aesd, .a64_pmull, .a64_pmull2, .a64_tbl, .a64_ext12 => {
            if (inst.ty != .v128) return error.TypeMismatch;
            if (func.instConst(inst.data.bin.a).ty != .v128) return error.TypeMismatch;
            if (func.instConst(inst.data.bin.b).ty != .v128) return error.TypeMismatch;
        },
        .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
            if (inst.ty != .v128) return error.TypeMismatch;
            if (func.instConst(inst.data.fma.a).ty != .v128) return error.TypeMismatch;
            if (func.instConst(inst.data.fma.b).ty != .v128) return error.TypeMismatch;
            if (func.instConst(inst.data.fma.c).ty != .v128) return error.TypeMismatch;
        },
        .fma => {
            if (!inst.ty.isFloat()) return error.TypeMismatch;
            if (func.instConst(inst.data.fma.a).ty != inst.ty) return error.TypeMismatch;
            if (func.instConst(inst.data.fma.b).ty != inst.ty) return error.TypeMismatch;
            if (func.instConst(inst.data.fma.c).ty != inst.ty) return error.TypeMismatch;
        },
        .zext, .sext => {
            const src_ty = func.instConst(inst.data.un.a).ty;
            if (!src_ty.isInt() or !inst.ty.isInt()) return error.TypeMismatch;
            if (src_ty.bitSize(target) >= inst.ty.bitSize(target)) return error.TypeMismatch;
        },
        .trunc => {
            const src_ty = func.instConst(inst.data.un.a).ty;
            if (!src_ty.isInt() or !inst.ty.isInt()) return error.TypeMismatch;
            if (src_ty.bitSize(target) <= inst.ty.bitSize(target)) return error.TypeMismatch;
        },
        .bitcast => {
            const src_ty = func.instConst(inst.data.un.a).ty;
            if (src_ty == .void or inst.ty == .void) return error.TypeMismatch;
            if (src_ty == .ptr or inst.ty == .ptr) return error.TypeMismatch;
            if (src_ty == inst.ty) return error.TypeMismatch;
            if (src_ty.bitSize(target) != inst.ty.bitSize(target)) return error.TypeMismatch;
        },
        .int_to_float_s, .int_to_float_u => {
            const src_ty = func.instConst(inst.data.un.a).ty;
            if (!src_ty.isInt() or !inst.ty.isFloat()) return error.TypeMismatch;
        },
        .float_to_int_s, .float_to_int_u => {
            const src_ty = func.instConst(inst.data.un.a).ty;
            if (!src_ty.isFloat() or !inst.ty.isInt()) return error.TypeMismatch;
        },
        .float_cast => {
            const src_ty = func.instConst(inst.data.un.a).ty;
            if (!src_ty.isFloat() or !inst.ty.isFloat()) return error.TypeMismatch;
            if (src_ty == inst.ty) return error.TypeMismatch;
        },
        .ptr_to_int => {
            if (func.instConst(inst.data.un.a).ty != .ptr) return error.TypeMismatch;
            if (!inst.ty.isInt()) return error.TypeMismatch;
        },
        .int_to_ptr => {
            if (!func.instConst(inst.data.un.a).ty.isInt()) return error.TypeMismatch;
            if (inst.ty != .ptr) return error.TypeMismatch;
        },
        .gpu_builtin => {
            if (inst.ty != .i32) return error.TypeMismatch;
        },
        .gpu_push_const => {
            if (inst.ty == .void or inst.ty.isVector()) return error.TypeMismatch;
        },
        .gpu_shared_ptr => {
            if (inst.ty != .ptr) return error.TypeMismatch;
            const slot = inst.data.slot_off.slot;
            if (slot == .none or slot.index() >= func.gpu_shared_slots.items.len) return error.InvalidSlotRef;
        },
        .gpu_barrier => {
            if (inst.ty != .void) return error.TypeMismatch;
        },
        .gpu_subgroup => {
            const sg = inst.data.gpu_subgroup;
            const src_ty = func.instConst(sg.a).ty;
            if (src_ty != inst.ty) return error.TypeMismatch;
            switch (sg.op) {
                .fadd, .fmax, .fmin => if (!inst.ty.isFloat()) return error.TypeMismatch,
                .quad_add, .quad_max => if (inst.ty != .f32) return error.TypeMismatch,
                .iadd, .smax, .umax => if (!inst.ty.isInt() or inst.ty == .i1 or inst.ty == .i128) return error.TypeMismatch,
                .broadcast_first => if (inst.ty == .void or inst.ty.isVector() or inst.ty == .ptr) return error.TypeMismatch,
            }
        },
        .gpu_mma => {
            if (inst.ty != .i64) return error.TypeMismatch;
            const args = func.extraInsts(inst.data.gpu_mma.args);
            switch (inst.data.gpu_mma.kind) {
                .m16n8k16_f16_f32 => {
                    if (args.len != 10) return error.TypeMismatch;
                    for (args[0..6]) |aid| {
                        if (func.instConst(aid).ty != .i32) return error.TypeMismatch;
                    }
                    for (args[6..10]) |cid| {
                        if (func.instConst(cid).ty != .f32) return error.TypeMismatch;
                    }
                },
            }
        },
        .gpu_mma_extract => {
            const ex = inst.data.gpu_mma_extract;
            if (inst.ty != .f32 or ex.lane >= 4) return error.TypeMismatch;
            if (func.instConst(ex.mma).op != .gpu_mma) return error.TypeMismatch;
        },
        .gpu_cp_async => {
            const cp = inst.data.gpu_cp_async;
            if (inst.ty != .void) return error.TypeMismatch;
            if (func.instConst(cp.dst_shared).ty != .ptr) return error.TypeMismatch;
            if (func.instConst(cp.src_global).ty != .ptr) return error.TypeMismatch;
        },
        .gpu_cp_async_ctl => {
            const ctl = inst.data.gpu_cp_async_ctl;
            if (inst.ty != .void) return error.TypeMismatch;
            if (ctl.op == .commit_group and ctl.count != 0) return error.TypeMismatch;
        },
        .gpu_ldmatrix => {
            const lm = inst.data.gpu_ldmatrix;
            if (inst.ty != .i64) return error.TypeMismatch;
            if (func.instConst(lm.ptr).ty != .ptr) return error.TypeMismatch;
        },
        .gpu_ldmatrix_extract => {
            const ex = inst.data.gpu_ldmatrix_extract;
            if (inst.ty != .i32) return error.TypeMismatch;
            const tok_inst = func.instConst(ex.tok);
            if (tok_inst.op != .gpu_ldmatrix) return error.TypeMismatch;
            if (ex.lane >= tok_inst.data.gpu_ldmatrix.kind.numRegs()) return error.TypeMismatch;
        },
        .gpu_atomic => {
            const at = inst.data.gpu_atomic;
            if (func.instConst(at.ptr).ty != .ptr) return error.TypeMismatch;
            if (func.instConst(at.val).ty != inst.ty) return error.TypeMismatch;
            switch (inst.ty) {
                .i32, .i64 => {},
                else => return error.TypeMismatch,
            }
            if (at.flags.addr_space != .generic and at.flags.addr_space != .global and at.flags.addr_space != .shared) {
                return error.TypeMismatch;
            }
        },
        .atomic_rmw => {
            const at = inst.data.atomic_rmw;
            if (func.instConst(at.ptr).ty != .ptr) return error.TypeMismatch;
            if (func.instConst(at.val).ty != inst.ty) return error.TypeMismatch;
            switch (inst.ty) {
                .i8, .i16, .i32, .i64 => {},
                .ptr => if (at.op != .xchg) return error.TypeMismatch,
                else => return error.TypeMismatch,
            }
            if (!at.flags.is_atomic) return error.TypeMismatch;
            if (at.flags.alignment() < inst.ty.byteSize(func.target)) return error.TypeMismatch;
        },
        .atomic_cmpxchg => {
            const cx = inst.data.atomic_cmpxchg;
            if (func.instConst(cx.ptr).ty != .ptr) return error.TypeMismatch;
            if (func.instConst(cx.expected).ty != inst.ty) return error.TypeMismatch;
            if (func.instConst(cx.new_val).ty != inst.ty) return error.TypeMismatch;
            switch (inst.ty) {
                .i8, .i16, .i32, .i64, .ptr => {},
                else => return error.TypeMismatch,
            }
            if (!cx.flags.is_atomic) return error.TypeMismatch;
            if (cx.flags.alignment() < inst.ty.byteSize(func.target)) return error.TypeMismatch;
        },
        .call => {
            try verifySysVVarArgs(func, inst, false);
        },
        .call_indirect => {
            const args = func.extraInsts(inst.data.call.args);
            if (args.len == 0) return error.TypeMismatch;
            if (func.instConst(args[0]).ty != .ptr) return error.TypeMismatch;
            try verifySysVVarArgs(func, inst, true);
        },
        .call_ret2 => {
            if (inst.ty == .void) return error.TypeMismatch;
        },
        .jmp => {
            if (inst.ty != .void) return error.TypeMismatch;
        },
        .br_if => {
            if (inst.ty != .void) return error.TypeMismatch;
            if (func.instConst(inst.data.br_if.cond).ty != .i1) return error.TypeMismatch;
        },
        .br_table => {
            if (inst.ty != .void) return error.TypeMismatch;
            const disc_ty = func.instConst(inst.data.br_table.val).ty;
            if (!disc_ty.isInt()) return error.TypeMismatch;
            const disc_bits = disc_ty.bitSize(target);
            if (disc_bits > 64) return error.TypeMismatch;
            const max_val: u64 = if (disc_bits == 64)
                std.math.maxInt(u64)
            else
                (@as(u64, 1) << @intCast(disc_bits)) - 1;
            const view = func.getBrTable(inst.data.br_table.payload);
            if (view.case_count > 0) {
                const Range = struct { lo: u64, hi: u64 };
                const ranges = try gpa.alloc(Range, view.case_count);
                defer gpa.free(ranges);
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    if (c.lo > c.hi or c.hi > max_val) return error.InvalidSwitchCaseRange;
                    ranges[ci] = .{ .lo = c.lo, .hi = c.hi };
                }
                std.mem.sort(Range, ranges, {}, struct {
                    fn lessThan(_: void, a: Range, b: Range) bool {
                        return a.lo < b.lo;
                    }
                }.lessThan);
                for (1..ranges.len) |ri| {
                    if (ranges[ri].lo <= ranges[ri - 1].hi) return error.InvalidSwitchCaseRange;
                }
            }
        },
        .ret => {
            if (inst.ty != .void) return error.TypeMismatch;
            const vals = func.extraInsts(inst.data.ret.vals);
            if (vals.len != func.ret_types.items.len) return error.RetArityMismatch;
            for (vals, func.ret_types.items) |v, expected_ty| {
                if (func.instConst(v).ty != expected_ty) return error.RetTypeMismatch;
            }
        },
        .trap, .unreach => {
            if (inst.ty != .void) return error.TypeMismatch;
        },
    }
}

/// Validates x86_64 System V AMD64 C variadic call metadata (`sysv_varargs_fp_count`).
///
/// Why: Under SysV AMD64 ABI §3.5.7, `%al` must be an upper bound (`fp_reg_args <= fp_n <= 8`)
/// on the number of SSE vector register arguments passed in `xmm0..xmm7`, and is only valid on
/// `.x86_64_sysv` calls. Under-counting silently drops variadic FP arguments in the callee.
fn verifySysVVarArgs(func: *const Func, inst: *const Inst, is_indirect: bool) VerifyError!void {
    const fp_n = inst.data.call.sysv_varargs_fp_count.count() orelse return;
    if (fp_n > 8) return error.InvalidImmediate;
    if (inst.data.call.cc != @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv)) {
        return error.InvalidImmediate;
    }
    const raw_args = func.extraInsts(inst.data.call.args);
    const call_args = if (is_indirect) raw_args[1..] else raw_args;
    var fp_reg_args: u8 = 0;
    for (call_args) |arg_id| {
        if (func.instConst(arg_id).ty.isFloat()) {
            fp_reg_args +|= 1;
        }
    }
    if (fp_n < fp_reg_args) return error.InvalidImmediate;
}
