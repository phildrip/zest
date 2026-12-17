//! AArch64 instruction selector (`ir.Func` -> `mach.VFunc` + `IselResult`) for ZestSSA.
//!
//! Why: Translates target-independent ZestSSA IR into three-address AArch64 virtual
//! machine instructions (`A64Op`) ready for shared `mach.splitCriticalEdges`,
//! `mach_licm`, and `regalloc.allocate`. Keeping this module decoupled from Zig's
//! `codegen/aarch64/Mir.zig` lets standalone unit tests in `src/zest_ssa/test.zig`
//! exercise full ISel + regalloc in milliseconds.
//!
//! How: Exploits AArch64's orthogonal 3-address register file (zero two-address
//! `tied` constraints), fuses `icmp`/`fcmp` into `br_if` and `select`, folds 12-bit
//! immediate arithmetic and constant shift counts, and conservatively returns
//! `error.Unsupported` for unmodeled types (`i128`, vectors) or ops (atomics) so
//! `ZestSsa.tryGenerateAarch64` falls back safely to Zig's native `Select.zig`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const mach = @import("../../mach.zig");
const a64_target = @import("target.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MemFlags = ir.MemFlags;
const SymKind = ir.SymKind;

const VFunc = mach.VFunc;
const VReg = mach.VReg;
const MBlockId = mach.MBlockId;
const RegClass = mach.RegClass;
const PhysReg = mach.PhysReg;
const Operand = mach.Operand;

pub const IselError = error{
    Unsupported,
} || Allocator.Error;

/// Feature flags for AArch64 instruction selection.
pub const IselOptions = struct {
    /// True iff error return tracing is enabled (currently unsupported on AArch64 Wave A1).
    any_error_tracing: bool = false,
};

/// AArch64 virtual machine opcodes stored in `VInst.arch_op`.
///
/// Every ALU/FP/compare/select op uses unconstrained 3-address operands (`def, use, use`),
/// letting `regalloc` freely reuse dying inputs without forced two-address moves.
pub const A64Op = enum(u16) {
    /// Pseudo-instruction defining fixed entry ABI argument registers (`x0..x7`, `v0..v7`).
    entry_args,
    /// Register-to-register move (`mov rd, rn` / `fmov sd/dd, sn/dn`).
    mov,
    /// Materialize 64-bit integer immediate (`movz`/`movn`/`movk`), rematerializable.
    mov_imm,
    /// Materialize 32-bit float constant (`payload` = index into `f32_consts`), rematerializable.
    fconst_f32,
    /// Materialize 64-bit float constant (`payload` = index into `f64_consts`), rematerializable.
    fconst_f64,
    /// Compute `sp + slot_offset + off` (`payload` = index into `slot_addrs`), rematerializable.
    stack_addr,
    /// Compute `sp + total_frame + arg_off` (`payload` = `arg_off`), rematerializable.
    arg_addr,
    /// Compute `sp + call_arg_off` (`payload` = `call_arg_off`), rematerializable.
    call_arg_addr,
    /// Materialize symbol address (`adrp` + `add`/`ldr`, `payload` = index into `syms`), rematerializable.
    sym_addr,

    // Memory
    /// Load scalar from `[base + off]` (`payload` = index into `mem_ops`).
    load,
    /// Store scalar to `[base + off]` (`payload` = index into `mem_ops`).
    store,
    /// Inline memory copy (`dst, src, len` -> clobbers `x16`/`x17`, `payload` = const len or `0xffff_ffff`).
    memcpy,
    /// Inline overlapping memory move (`dst, src, len`).
    memmove,
    /// Inline memory fill (`dst, byte, len`).
    memset,

    // Integer arithmetic & bitwise (3-address: ops = [def, lhs, rhs] or [def, src])
    add,
    add_imm, // payload = u12 immediate (0..4095)
    sub,
    sub_imm, // payload = u12 immediate (0..4095)
    mul,
    mul_hi_u,
    mul_hi_s,
    div_u,
    div_s,
    rem_u,
    rem_s,
    bit_and,
    bit_or,
    bit_xor,
    shl,
    shl_imm, // payload = shift amount (0..63)
    shr_u,
    shr_u_imm,
    shr_s,
    shr_s_imm,
    rotl,
    rotr,
    rotr_imm, // payload = rotate amount (0..63)
    clz,
    ctz,
    popcnt,
    bswap,
    neg,
    bit_not,

    // Floating point (3-address: ops = [def, lhs, rhs] or [def, src])
    fadd,
    fsub,
    fmul,
    fdiv,
    fma, // ops = [def, a, b, c] -> (a * b) + c (`fmadd`)
    fneg,
    fabs,
    fsqrt,
    fmin,
    fmax,

    // Comparisons & conditional select
    icmp, // payload = CmpPayload index, ops = [def(i1), lhs, rhs]
    icmp_imm, // payload = CmpImmPayload index, ops = [def(i1), lhs]
    fcmp, // payload = FCmpPayload index, ops = [def(i1), lhs, rhs]
    select, // ops = [def, cond, t, f] (GP or FP)
    select_cmp, // payload = CmpPayload index, ops = [def, lhs, rhs, t, f]
    select_cmp_imm, // payload = CmpImmPayload index, ops = [def, lhs, t, f]

    // Casts & conversions (ops = [def, src], payload = CastPayload index)
    zext,
    sext,
    trunc,
    bitcast,
    int_to_float_s,
    int_to_float_u,
    float_to_int_s,
    float_to_int_u,
    float_cast,

    // Calls
    call_direct, // payload = CallPayload index
    call_indirect, // payload = CallPayload index; first `.use` is callee ptr

    // Terminators
    jmp, // payload = target MBlockId
    br_if, // payload = BrIfPayload index; ops = [use(cond)]
    br_cmp, // payload = BrCmpPayload index; ops = [use(lhs), use(rhs)]
    br_cmp_imm, // payload = BrCmpImmPayload index; ops = [use(lhs)]
    br_fcmp, // payload = BrFCmpPayload index; ops = [use(lhs), use(rhs)]
    br_table, // payload = BrTablePayload index; ops = [use(val)]
    ret, // ops = [use(ret0), ...]; fixed to x0/x1 or v0/v1
    trap,
};

pub const SlotAddrPayload = struct {
    slot: ir.SlotId,
    off: u32,
};

pub const SymPayload = struct {
    kind: SymKind,
    id: u32,
};

pub const MemPayload = struct {
    off: i32,
    ty: ScalarType,
    flags: MemFlags,
};

pub const CmpPayload = struct {
    cond: ICmpCond,
    ty: ScalarType,
};

pub const CmpImmPayload = struct {
    cond: ICmpCond,
    ty: ScalarType,
    imm: u12,
};

pub const FCmpPayload = struct {
    cond: FCmpCond,
    ty: ScalarType,
};

pub const CastPayload = struct {
    src_ty: ScalarType,
    dst_ty: ScalarType,
};

pub const CallPayload = struct {
    sym_kind: SymKind,
    sym_id: u32,
    ret_count: u8,
};

pub const BrIfPayload = struct {
    then_bb: MBlockId,
    else_bb: MBlockId,
};

pub const BrCmpPayload = struct {
    cond: ICmpCond,
    ty: ScalarType,
    then_bb: MBlockId,
    else_bb: MBlockId,
};

pub const BrCmpImmPayload = struct {
    cond: ICmpCond,
    ty: ScalarType,
    imm: u12,
    then_bb: MBlockId,
    else_bb: MBlockId,
};

pub const BrFCmpPayload = struct {
    cond: FCmpCond,
    ty: ScalarType,
    then_bb: MBlockId,
    else_bb: MBlockId,
};

pub const BrTableCase = struct {
    lo: u64,
    hi: u64,
    target: MBlockId,
};

pub const BrTablePayload = struct {
    ty: ScalarType,
    default_bb: MBlockId,
    cases_start: u32,
    cases_len: u32,
};

/// Auxiliary payload tables produced alongside `VFunc` during AArch64 ISel.
pub const IselResult = struct {
    vfunc: VFunc,
    imms: std.ArrayListUnmanaged(u64) = .empty,
    f32_consts: std.ArrayListUnmanaged(u32) = .empty,
    f64_consts: std.ArrayListUnmanaged(u64) = .empty,
    slot_addrs: std.ArrayListUnmanaged(SlotAddrPayload) = .empty,
    syms: std.ArrayListUnmanaged(SymPayload) = .empty,
    mem_ops: std.ArrayListUnmanaged(MemPayload) = .empty,
    cmps: std.ArrayListUnmanaged(CmpPayload) = .empty,
    cmp_imms: std.ArrayListUnmanaged(CmpImmPayload) = .empty,
    fcmps: std.ArrayListUnmanaged(FCmpPayload) = .empty,
    casts: std.ArrayListUnmanaged(CastPayload) = .empty,
    calls: std.ArrayListUnmanaged(CallPayload) = .empty,
    br_ifs: std.ArrayListUnmanaged(BrIfPayload) = .empty,
    br_cmps: std.ArrayListUnmanaged(BrCmpPayload) = .empty,
    br_cmp_imms: std.ArrayListUnmanaged(BrCmpImmPayload) = .empty,
    br_fcmps: std.ArrayListUnmanaged(BrFCmpPayload) = .empty,
    br_tables: std.ArrayListUnmanaged(BrTablePayload) = .empty,
    br_table_cases: std.ArrayListUnmanaged(BrTableCase) = .empty,
    /// Per-IR-slot flag: true iff at least one `stack_addr` referenced this slot.
    slot_used: []bool = &.{},
    /// True iff any direct or indirect call was selected in this function.
    has_calls: bool = false,

    pub fn deinit(self: *IselResult, gpa: Allocator) void {
        self.vfunc.deinit(gpa);
        self.imms.deinit(gpa);
        self.f32_consts.deinit(gpa);
        self.f64_consts.deinit(gpa);
        self.slot_addrs.deinit(gpa);
        self.syms.deinit(gpa);
        self.mem_ops.deinit(gpa);
        self.cmps.deinit(gpa);
        self.cmp_imms.deinit(gpa);
        self.fcmps.deinit(gpa);
        self.casts.deinit(gpa);
        self.calls.deinit(gpa);
        self.br_ifs.deinit(gpa);
        self.br_cmps.deinit(gpa);
        self.br_cmp_imms.deinit(gpa);
        self.br_fcmps.deinit(gpa);
        self.br_tables.deinit(gpa);
        self.br_table_cases.deinit(gpa);
        if (self.slot_used.len > 0) gpa.free(self.slot_used);
        self.* = undefined;
    }
};

/// Maps an SSA `ScalarType` to its AArch64 `RegClass`, or `null` if unsupported in Wave A1.
pub fn scalarRegClass(ty: ScalarType) ?RegClass {
    return switch (ty) {
        .i1, .i8, .i16, .i32, .i64, .ptr => .gp,
        .f32, .f64 => .fp,
        .void, .i128, .v128, .v256 => null,
    };
}

/// Maps an SSA `ScalarType` to its register storage byte size, or `null` if unsupported.
pub fn scalarByteSize(ty: ScalarType) ?u8 {
    return switch (ty) {
        .i1, .i8 => 1,
        .i16 => 2,
        .i32, .f32 => 4,
        .i64, .f64, .ptr => 8,
        .void, .i128, .v128, .v256 => null,
    };
}

/// Selects AArch64 virtual machine instructions for `func`.
pub fn select(
    gpa: Allocator,
    func: *const Func,
    cfg: *const cfg_mod.Cfg,
    opts: IselOptions,
) IselError!IselResult {
    if (opts.any_error_tracing) return error.Unsupported;
    if (func.target.ptr_bits != 64 or func.target.endian != .little) return error.Unsupported;
    if (func.abi_cc != .auto and func.abi_cc != .aapcs64) return error.Unsupported;

    var out: IselResult = .{
        .vfunc = VFunc.init(func.name, a64_target.aapcs64_target_desc),
    };
    errdefer out.deinit(gpa);

    const num_blocks = func.blocks.items.len;
    const num_insts = func.insts.items.len;

    out.slot_used = try gpa.alloc(bool, func.slots.items.len);
    @memset(out.slot_used, false);

    // Pre-create 1:1 machine blocks matching IR BlockId indices.
    for (0..num_blocks) |bi| {
        const mb = try out.vfunc.addBlock(gpa);
        assert(mb.index() == bi);
        const mblk = &out.vfunc.blocks.items[mb.index()];
        mblk.loop_depth = @intCast(@min(cfg.loop_depth[bi], std.math.maxInt(u16)));
        const ir_blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        if (ir_blk.terminator()) |tid| {
            const top = func.instConst(tid).op;
            if (top == .trap or top == .unreach) mblk.is_cold = true;
        }
    }

    const inst_vreg = try gpa.alloc(VReg, num_insts);
    defer gpa.free(inst_vreg);
    @memset(inst_vreg, .none);

    // Entry block parameters -> fixed AAPCS64 GP (`x0..x7`) / FP (`v0..v7`) registers.
    {
        const entry_blk = func.blockConst(BlockId.fromIndex(0));
        var entry_ops: std.ArrayListUnmanaged(Operand) = .empty;
        defer entry_ops.deinit(gpa);
        var gp_i: usize = 0;
        var fp_i: usize = 0;
        for (entry_blk.params.items) |pid| {
            const pty = func.instConst(pid).ty;
            const rc = scalarRegClass(pty) orelse return error.Unsupported;
            const bs = scalarByteSize(pty) orelse return error.Unsupported;
            const preg: PhysReg = switch (rc) {
                .gp => blk: {
                    if (gp_i >= a64_target.int_param_regs.len) return error.Unsupported;
                    const r = a64_target.int_param_regs[gp_i];
                    gp_i += 1;
                    break :blk r;
                },
                .fp => blk: {
                    if (fp_i >= a64_target.fp_param_regs.len) return error.Unsupported;
                    const r = a64_target.fp_param_regs[fp_i];
                    fp_i += 1;
                    break :blk r;
                },
            };
            const vr = try out.vfunc.addVReg(gpa, rc, bs);
            inst_vreg[pid.index()] = vr;
            try entry_ops.append(gpa, .{
                .vreg = vr,
                .kind = .def,
                .constraint = .{ .fixed = preg },
            });
        }
        if (entry_ops.items.len > 0) {
            _ = try out.vfunc.appendInst(gpa, MBlockId.fromIndex(0), @backingInt(A64Op.entry_args), entry_ops.items, .{});
        }
    }

    // Non-entry block parameters -> MBlock params.
    for (1..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const mb = MBlockId.fromIndex(@intCast(bi));
        for (blk.params.items) |pid| {
            const pty = func.instConst(pid).ty;
            const rc = scalarRegClass(pty) orelse return error.Unsupported;
            const bs = scalarByteSize(pty) orelse return error.Unsupported;
            const vr = try out.vfunc.addBlockParam(gpa, mb, rc, bs);
            inst_vreg[pid.index()] = vr;
        }
    }

    // Count SSA uses so single-use `icmp`/`fcmp` can be fused directly into `br_if`/`select`.
    const use_counts = try gpa.alloc(u32, num_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);
    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items) |iid| {
            countInstUses(func, iid, use_counts);
        }
    }

    const fused_cmp = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_cmp);
    @memset(fused_cmp, false);

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.op == .br_if) {
                const cid = inst.data.br_if.cond;
                const cinst = func.instConst(cid);
                if ((cinst.op == .icmp or cinst.op == .fcmp) and
                    cinst.block == bid and use_counts[cid.index()] == 1)
                {
                    fused_cmp[cid.index()] = true;
                }
            } else if (inst.op == .select) {
                const cid = inst.data.select.cond;
                const cinst = func.instConst(cid);
                if (cinst.op == .icmp and cinst.block == bid and use_counts[cid.index()] == 1) {
                    fused_cmp[cid.index()] = true;
                }
            }
        }
    }

    var ctx: Ctx = .{
        .gpa = gpa,
        .func = func,
        .out = &out,
        .inst_vreg = inst_vreg,
        .fused_cmp = fused_cmp,
    };

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        const mb = MBlockId.fromIndex(bid.index());
        var ii: usize = 0;
        while (ii < blk.insts.items.len) : (ii += 1) {
            const iid = blk.insts.items[ii];
            const inst = func.instConst(iid);
            if (fused_cmp[iid.index()]) continue;

            // Pair `call` / `call_indirect` with immediately following `call_ret2`.
            var ret2_id: InstId = .none;
            if ((inst.op == .call or inst.op == .call_indirect) and
                ii + 1 < blk.insts.items.len and
                func.instConst(blk.insts.items[ii + 1]).op == .call_ret2)
            {
                ret2_id = blk.insts.items[ii + 1];
                ii += 1;
            }

            try ctx.selectInst(mb, iid, ret2_id);
        }
    }

    return out;
}

const Ctx = struct {
    gpa: Allocator,
    func: *const Func,
    out: *IselResult,
    inst_vreg: []VReg,
    fused_cmp: []const bool,

    fn defVReg(self: *Ctx, iid: InstId) IselError!VReg {
        if (self.inst_vreg[iid.index()] != .none) return self.inst_vreg[iid.index()];
        const ty = self.func.instConst(iid).ty;
        const rc = scalarRegClass(ty) orelse return error.Unsupported;
        const bs = scalarByteSize(ty) orelse return error.Unsupported;
        const vr = try self.out.vfunc.addVReg(self.gpa, rc, bs);
        self.inst_vreg[iid.index()] = vr;
        return vr;
    }

    fn useVReg(self: *Ctx, iid: InstId) IselError!VReg {
        const vr = self.inst_vreg[iid.index()];
        if (vr == .none) return error.Unsupported;
        return vr;
    }

    fn constU12(self: *const Ctx, iid: InstId, ty: ScalarType) ?u12 {
        const inst = self.func.instConst(iid);
        if (inst.op != .iconst) return null;
        const val = maskForType(inst.data.imm64, ty);
        if (val <= 4095) return @intCast(val);
        return null;
    }

    fn constShiftAmt(self: *const Ctx, iid: InstId, ty: ScalarType) ?u6 {
        const inst = self.func.instConst(iid);
        if (inst.op != .iconst) return null;
        const width: u64 = switch (ty) {
            .i1, .i8 => 8,
            .i16 => 16,
            .i32 => 32,
            .i64, .ptr => 64,
            else => return null,
        };
        const amt = inst.data.imm64;
        if (amt < width) return @intCast(amt);
        return null;
    }

    fn addEdgeFromRange(self: *Ctx, mb: MBlockId, target: BlockId, args_range: ir.ExtraRange) IselError!void {
        const arg_ids = self.func.extraInsts(args_range);
        var vargs: std.ArrayListUnmanaged(VReg) = .empty;
        defer vargs.deinit(self.gpa);
        try vargs.ensureTotalCapacity(self.gpa, arg_ids.len);
        for (arg_ids) |aid| {
            vargs.appendAssumeCapacity(try self.useVReg(aid));
        }
        try self.out.vfunc.addEdge(self.gpa, mb, MBlockId.fromIndex(target.index()), vargs.items);
    }

    fn selectInst(self: *Ctx, mb: MBlockId, iid: InstId, ret2_id: InstId) IselError!void {
        const inst = self.func.instConst(iid);
        const gpa = self.gpa;
        const vf = &self.out.vfunc;

        switch (inst.op) {
            .block_param => unreachable,

            .iconst => {
                const dst = try self.defVReg(iid);
                const idx: u32 = @intCast(self.out.imms.items.len);
                try self.out.imms.append(gpa, maskForType(inst.data.imm64, inst.ty));
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.mov_imm), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .undef => {
                const dst = try self.defVReg(iid);
                if (inst.ty == .f32) {
                    const idx: u32 = @intCast(self.out.f32_consts.items.len);
                    try self.out.f32_consts.append(gpa, 0);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.fconst_f32), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                    vf.insts.items[vid.index()].payload = idx;
                } else if (inst.ty == .f64) {
                    const idx: u32 = @intCast(self.out.f64_consts.items.len);
                    try self.out.f64_consts.append(gpa, 0);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.fconst_f64), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                    vf.insts.items[vid.index()].payload = idx;
                } else {
                    const idx: u32 = @intCast(self.out.imms.items.len);
                    try self.out.imms.append(gpa, 0);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.mov_imm), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                    vf.insts.items[vid.index()].payload = idx;
                }
            },

            .fconst => {
                const dst = try self.defVReg(iid);
                if (inst.ty == .f32) {
                    const idx: u32 = @intCast(self.out.f32_consts.items.len);
                    try self.out.f32_consts.append(gpa, @truncate(inst.data.imm64));
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.fconst_f32), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                    vf.insts.items[vid.index()].payload = idx;
                } else if (inst.ty == .f64) {
                    const idx: u32 = @intCast(self.out.f64_consts.items.len);
                    try self.out.f64_consts.append(gpa, inst.data.imm64);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.fconst_f64), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                    vf.insts.items[vid.index()].payload = idx;
                } else return error.Unsupported;
            },

            .stack_addr => {
                const slot_idx = inst.data.slot_off.slot.index();
                if (self.func.slots.items[slot_idx].alignment > 16) return error.Unsupported;
                self.out.slot_used[slot_idx] = true;
                const dst = try self.defVReg(iid);
                const idx: u32 = @intCast(self.out.slot_addrs.items.len);
                try self.out.slot_addrs.append(gpa, .{
                    .slot = inst.data.slot_off.slot,
                    .off = inst.data.slot_off.off,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.stack_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .arg_addr => {
                const dst = try self.defVReg(iid);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.arg_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                vf.insts.items[vid.index()].payload = inst.data.param_index;
            },

            .call_arg_addr => {
                const dst = try self.defVReg(iid);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.call_arg_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                vf.insts.items[vid.index()].payload = inst.data.param_index;
            },

            .sym_addr => {
                if (inst.data.sym.kind != .nav and inst.data.sym.kind != .uav) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const idx: u32 = @intCast(self.out.syms.items.len);
                try self.out.syms.append(gpa, .{
                    .kind = inst.data.sym.kind,
                    .id = inst.data.sym.id,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.sym_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .load => {
                if (inst.data.load.flags.is_atomic) return error.Unsupported;
                if (scalarRegClass(inst.ty) == null) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const base = try self.useVReg(inst.data.load.ptr);
                const idx: u32 = @intCast(self.out.mem_ops.items.len);
                try self.out.mem_ops.append(gpa, .{
                    .off = inst.data.load.off,
                    .ty = inst.ty,
                    .flags = inst.data.load.flags,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.load), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = base, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
            },

            .store => {
                if (inst.data.store.flags.is_atomic) return error.Unsupported;
                const val_ty = self.func.instConst(inst.data.store.val).ty;
                if (scalarRegClass(val_ty) == null) return error.Unsupported;
                const base = try self.useVReg(inst.data.store.ptr);
                const val = try self.useVReg(inst.data.store.val);
                const idx: u32 = @intCast(self.out.mem_ops.items.len);
                try self.out.mem_ops.append(gpa, .{
                    .off = inst.data.store.off,
                    .ty = val_ty,
                    .flags = inst.data.store.flags,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.store), &.{
                    .{ .vreg = base, .kind = .use },
                    .{ .vreg = val, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
            },

            .memcpy, .memmove, .memset => {
                if (inst.data.mem_op.flags.is_atomic) return error.Unsupported;
                const dst_vr = try self.useVReg(inst.data.mem_op.dst);
                const src_vr = try self.useVReg(inst.data.mem_op.src_or_byte);
                const len_vr = try self.useVReg(inst.data.mem_op.len);
                const op: A64Op = switch (inst.op) {
                    .memcpy => .memcpy,
                    .memmove => .memmove,
                    .memset => .memset,
                    else => unreachable,
                };
                // Emitter uses an extra scratch GP (`x16` + `x17`) plus a third temp GP
                // for loop counter/index, so fix dst/src/len to non-overlapping regs or
                // reserve a temp clobber (`x9`, `x10`, `x11`) so inputs are never mutated!
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst_vr, .kind = .use },
                    .{ .vreg = src_vr, .kind = .use },
                    .{ .vreg = len_vr, .kind = .use },
                }, .{});
                // Clobber `x9, x10, x11` as emitter-owned loop temporaries (caller-saved, never live across).
                vf.insts.items[vid.index()].clobbers_gp = a64_target.gp.x9.mask() | a64_target.gp.x10.mask() | a64_target.gp.x11.mask();
            },

            .add, .ptr_add => {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                if (self.constU12(inst.data.bin.b, inst.ty)) |imm12| {
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.add_imm), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = lhs, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = imm12;
                    return;
                }
                if (self.constU12(inst.data.bin.a, inst.ty)) |imm12| {
                    const rhs = try self.useVReg(inst.data.bin.b);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.add_imm), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = rhs, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = imm12;
                    return;
                }
                const rhs = try self.useVReg(inst.data.bin.b);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.add), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .sub => {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                if (self.constU12(inst.data.bin.b, inst.ty)) |imm12| {
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.sub_imm), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = lhs, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = imm12;
                    return;
                }
                const rhs = try self.useVReg(inst.data.bin.b);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.sub), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .mul, .mul_hi_u, .mul_hi_s, .bit_and, .bit_or, .bit_xor => {
                if ((inst.op == .mul_hi_u or inst.op == .mul_hi_s) and inst.ty != .i64) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                const rhs = try self.useVReg(inst.data.bin.b);
                const op: A64Op = switch (inst.op) {
                    .mul => .mul,
                    .mul_hi_u => .mul_hi_u,
                    .mul_hi_s => .mul_hi_s,
                    .bit_and => .bit_and,
                    .bit_or => .bit_or,
                    .bit_xor => .bit_xor,
                    else => unreachable,
                };
                _ = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .div_u, .div_s, .rem_u, .rem_s => {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                const rhs = try self.useVReg(inst.data.bin.b);
                const op: A64Op = switch (inst.op) {
                    .div_u => .div_u,
                    .div_s => .div_s,
                    .rem_u => .rem_u,
                    .rem_s => .rem_s,
                    else => unreachable,
                };
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = @backingInt(inst.ty);
            },

            .shl, .shr_u, .shr_s => {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                if (inst.ty == .i32 or inst.ty == .i64 or inst.ty == .ptr) {
                    if (self.constShiftAmt(inst.data.bin.b, inst.ty)) |amt| {
                        const op_imm: A64Op = switch (inst.op) {
                            .shl => .shl_imm,
                            .shr_u => .shr_u_imm,
                            .shr_s => .shr_s_imm,
                            else => unreachable,
                        };
                        const vid = try vf.appendInst(gpa, mb, @backingInt(op_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = lhs, .kind = .use },
                        }, .{ .flags = .{ .is_hoistable = true } });
                        vf.insts.items[vid.index()].payload = amt;
                        return;
                    }
                }
                const rhs = try self.useVReg(inst.data.bin.b);
                const op: A64Op = switch (inst.op) {
                    .shl => .shl,
                    .shr_u => .shr_u,
                    .shr_s => .shr_s,
                    else => unreachable,
                };
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(inst.ty);
            },

            .rotl, .rotr => {
                if (inst.ty != .i32 and inst.ty != .i64 and inst.ty != .i8 and inst.ty != .i16) {
                    return error.Unsupported;
                }
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                if (inst.ty == .i32 or inst.ty == .i64) {
                    if (self.constShiftAmt(inst.data.bin.b, inst.ty)) |amt| {
                        const width: u6 = if (inst.ty == .i64) 63 else 31;
                        const eff_rotr: u6 = if (inst.op == .rotr)
                            amt
                        else if (amt == 0)
                            0
                        else
                            @intCast((@as(u7, width) + 1 - amt) & width);
                        const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.rotr_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = lhs, .kind = .use },
                        }, .{ .flags = .{ .is_hoistable = true } });
                        vf.insts.items[vid.index()].payload = eff_rotr;
                        return;
                    }
                }
                const rhs = try self.useVReg(inst.data.bin.b);
                const op: A64Op = if (inst.op == .rotl) .rotl else .rotr;
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(inst.ty);
            },

            .clz, .ctz, .popcnt, .bswap, .neg, .bit_not => {
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                const op: A64Op = switch (inst.op) {
                    .clz => .clz,
                    .ctz => .ctz,
                    .popcnt => .popcnt,
                    .bswap => .bswap,
                    .neg => .neg,
                    .bit_not => .bit_not,
                    else => unreachable,
                };
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(inst.ty);
            },

            .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax => {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                const rhs = try self.useVReg(inst.data.bin.b);
                const op: A64Op = switch (inst.op) {
                    .fadd => .fadd,
                    .fsub => .fsub,
                    .fmul => .fmul,
                    .fdiv => .fdiv,
                    .fmin => .fmin,
                    .fmax => .fmax,
                    else => unreachable,
                };
                _ = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .fma => {
                const dst = try self.defVReg(iid);
                const a = try self.useVReg(inst.data.fma.a);
                const b = try self.useVReg(inst.data.fma.b);
                const c = try self.useVReg(inst.data.fma.c);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.fma), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a, .kind = .use },
                    .{ .vreg = b, .kind = .use },
                    .{ .vreg = c, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .fneg, .fabs, .fsqrt => {
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                const op: A64Op = switch (inst.op) {
                    .fneg => .fneg,
                    .fabs => .fabs,
                    .fsqrt => .fsqrt,
                    else => unreachable,
                };
                _ = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .icmp => {
                const lhs_ty = self.func.instConst(inst.data.icmp.a).ty;
                if (scalarRegClass(lhs_ty) != .gp) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.icmp.a);
                if (self.constU12(inst.data.icmp.b, lhs_ty)) |imm12| {
                    const idx: u32 = @intCast(self.out.cmp_imms.items.len);
                    try self.out.cmp_imms.append(gpa, .{
                        .cond = inst.data.icmp.cond,
                        .ty = lhs_ty,
                        .imm = imm12,
                    });
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.icmp_imm), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = lhs, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = idx;
                    return;
                }
                const rhs = try self.useVReg(inst.data.icmp.b);
                const idx: u32 = @intCast(self.out.cmps.items.len);
                try self.out.cmps.append(gpa, .{
                    .cond = inst.data.icmp.cond,
                    .ty = lhs_ty,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.icmp), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .fcmp => {
                const lhs_ty = self.func.instConst(inst.data.fcmp.a).ty;
                if (lhs_ty != .f32 and lhs_ty != .f64) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.fcmp.a);
                const rhs = try self.useVReg(inst.data.fcmp.b);
                const idx: u32 = @intCast(self.out.fcmps.items.len);
                try self.out.fcmps.append(gpa, .{
                    .cond = inst.data.fcmp.cond,
                    .ty = lhs_ty,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.fcmp), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .select => {
                if (scalarRegClass(inst.ty) == null) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const t_vr = try self.useVReg(inst.data.select.t);
                const f_vr = try self.useVReg(inst.data.select.f);
                const cid = inst.data.select.cond;
                if (self.fused_cmp[cid.index()]) {
                    const cinst = self.func.instConst(cid);
                    assert(cinst.op == .icmp);
                    const lhs_ty = self.func.instConst(cinst.data.icmp.a).ty;
                    if (scalarRegClass(lhs_ty) != .gp) return error.Unsupported;
                    const lhs = try self.useVReg(cinst.data.icmp.a);
                    if (self.constU12(cinst.data.icmp.b, lhs_ty)) |imm12| {
                        const idx: u32 = @intCast(self.out.cmp_imms.items.len);
                        try self.out.cmp_imms.append(gpa, .{
                            .cond = cinst.data.icmp.cond,
                            .ty = lhs_ty,
                            .imm = imm12,
                        });
                        const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.select_cmp_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = lhs, .kind = .use },
                            .{ .vreg = t_vr, .kind = .use },
                            .{ .vreg = f_vr, .kind = .use },
                        }, .{ .flags = .{ .is_hoistable = true } });
                        vf.insts.items[vid.index()].payload = idx;
                        return;
                    }
                    const rhs = try self.useVReg(cinst.data.icmp.b);
                    const idx: u32 = @intCast(self.out.cmps.items.len);
                    try self.out.cmps.append(gpa, .{
                        .cond = cinst.data.icmp.cond,
                        .ty = lhs_ty,
                    });
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.select_cmp), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = lhs, .kind = .use },
                        .{ .vreg = rhs, .kind = .use },
                        .{ .vreg = t_vr, .kind = .use },
                        .{ .vreg = f_vr, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = idx;
                    return;
                }
                const cond_vr = try self.useVReg(cid);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.select), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = cond_vr, .kind = .use },
                    .{ .vreg = t_vr, .kind = .use },
                    .{ .vreg = f_vr, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .zext,
            .sext,
            .trunc,
            .bitcast,
            .int_to_float_s,
            .int_to_float_u,
            .float_to_int_s,
            .float_to_int_u,
            .float_cast,
            .ptr_to_int,
            .int_to_ptr,
            => {
                const src_id = inst.data.un.a;
                const src_ty = self.func.instConst(src_id).ty;
                if (scalarRegClass(src_ty) == null or scalarRegClass(inst.ty) == null) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(src_id);
                if (inst.op == .ptr_to_int or inst.op == .int_to_ptr) {
                    _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.mov), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = src, .kind = .use },
                    }, .{ .flags = .{ .is_move = true, .is_hoistable = true } });
                    return;
                }
                const idx: u32 = @intCast(self.out.casts.items.len);
                try self.out.casts.append(gpa, .{
                    .src_ty = src_ty,
                    .dst_ty = inst.ty,
                });
                const op: A64Op = switch (inst.op) {
                    .zext => .zext,
                    .sext => .sext,
                    .trunc => .trunc,
                    .bitcast => .bitcast,
                    .int_to_float_s => .int_to_float_s,
                    .int_to_float_u => .int_to_float_u,
                    .float_to_int_s => .float_to_int_s,
                    .float_to_int_u => .float_to_int_u,
                    .float_cast => .float_cast,
                    else => unreachable,
                };
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = (inst.op != .float_to_int_s and inst.op != .float_to_int_u) } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .call, .call_indirect => {
                self.out.has_calls = true;
                const is_indirect = (inst.op == .call_indirect);
                if (!is_indirect and inst.data.call.sym_kind != .nav) return error.Unsupported;

                var ops: std.ArrayListUnmanaged(Operand) = .empty;
                defer ops.deinit(gpa);

                const arg_ids = self.func.extraInsts(inst.data.call.args);
                var start_arg: usize = 0;
                if (is_indirect) {
                    if (arg_ids.len == 0) return error.Unsupported;
                    const callee_vr = try self.useVReg(arg_ids[0]);
                    // Callee pointer in any GP reg; regalloc guarantees no overlap with fixed arg regs.
                    try ops.append(gpa, .{ .vreg = callee_vr, .kind = .use, .constraint = .any });
                    start_arg = 1;
                }

                var gp_i: usize = 0;
                var fp_i: usize = 0;
                for (arg_ids[start_arg..]) |aid| {
                    const aty = self.func.instConst(aid).ty;
                    const rc = scalarRegClass(aty) orelse return error.Unsupported;
                    const vr = try self.useVReg(aid);
                    const preg: PhysReg = switch (rc) {
                        .gp => blk: {
                            if (gp_i >= a64_target.int_param_regs.len) return error.Unsupported;
                            const r = a64_target.int_param_regs[gp_i];
                            gp_i += 1;
                            break :blk r;
                        },
                        .fp => blk: {
                            if (fp_i >= a64_target.fp_param_regs.len) return error.Unsupported;
                            const r = a64_target.fp_param_regs[fp_i];
                            fp_i += 1;
                            break :blk r;
                        },
                    };
                    try ops.append(gpa, .{ .vreg = vr, .kind = .use, .constraint = .{ .fixed = preg } });
                }

                var ret_count: u8 = 0;
                if (inst.ty != .void) {
                    const ret_rc = scalarRegClass(inst.ty) orelse return error.Unsupported;
                    const ret_vr = try self.defVReg(iid);
                    const ret_preg: PhysReg = switch (ret_rc) {
                        .gp => a64_target.int_return_regs[0],
                        .fp => a64_target.fp_return_regs[0],
                    };
                    try ops.append(gpa, .{ .vreg = ret_vr, .kind = .def, .constraint = .{ .fixed = ret_preg } });
                    ret_count = 1;
                }
                if (ret2_id != .none) {
                    const r2_ty = self.func.instConst(ret2_id).ty;
                    const r2_rc = scalarRegClass(r2_ty) orelse return error.Unsupported;
                    const r2_vr = try self.defVReg(ret2_id);
                    const r2_preg: PhysReg = switch (r2_rc) {
                        .gp => a64_target.int_return_regs[1],
                        .fp => a64_target.fp_return_regs[1],
                    };
                    try ops.append(gpa, .{ .vreg = r2_vr, .kind = .def, .constraint = .{ .fixed = r2_preg } });
                    ret_count = 2;
                }

                const idx: u32 = @intCast(self.out.calls.items.len);
                try self.out.calls.append(gpa, .{
                    .sym_kind = inst.data.call.sym_kind,
                    .sym_id = inst.data.call.sym_id,
                    .ret_count = ret_count,
                });
                const vid = try vf.appendInst(
                    gpa,
                    mb,
                    @backingInt(if (is_indirect) A64Op.call_indirect else A64Op.call_direct),
                    ops.items,
                    .{ .flags = .{ .is_call = true } },
                );
                const vi = &vf.insts.items[vid.index()];
                vi.payload = idx;
                vi.clobbers_gp = a64_target.call_clobbers_gp;
                vi.clobbers_fp = a64_target.call_clobbers_fp;
            },

            .call_ret2 => unreachable,

            .jmp => {
                const target_mb = MBlockId.fromIndex(inst.data.jmp.target.index());
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
                vf.insts.items[vid.index()].payload = target_mb.index();
                try self.addEdgeFromRange(mb, inst.data.jmp.target, inst.data.jmp.args);
            },

            .br_if => {
                const br = self.func.getBrIf(inst.data.br_if.payload);
                const then_mb = MBlockId.fromIndex(br.then_bb.index());
                const else_mb = MBlockId.fromIndex(br.else_bb.index());
                const cid = inst.data.br_if.cond;

                if (self.fused_cmp[cid.index()]) {
                    const cinst = self.func.instConst(cid);
                    if (cinst.op == .icmp) {
                        const lhs_ty = self.func.instConst(cinst.data.icmp.a).ty;
                        if (scalarRegClass(lhs_ty) != .gp) return error.Unsupported;
                        const lhs = try self.useVReg(cinst.data.icmp.a);
                        if (self.constU12(cinst.data.icmp.b, lhs_ty)) |imm12| {
                            const idx: u32 = @intCast(self.out.br_cmp_imms.items.len);
                            try self.out.br_cmp_imms.append(gpa, .{
                                .cond = cinst.data.icmp.cond,
                                .ty = lhs_ty,
                                .imm = imm12,
                                .then_bb = then_mb,
                                .else_bb = else_mb,
                            });
                            const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.br_cmp_imm), &.{
                                .{ .vreg = lhs, .kind = .use },
                            }, .{ .flags = .{ .is_terminator = true } });
                            vf.insts.items[vid.index()].payload = idx;
                        } else {
                            const rhs = try self.useVReg(cinst.data.icmp.b);
                            const idx: u32 = @intCast(self.out.br_cmps.items.len);
                            try self.out.br_cmps.append(gpa, .{
                                .cond = cinst.data.icmp.cond,
                                .ty = lhs_ty,
                                .then_bb = then_mb,
                                .else_bb = else_mb,
                            });
                            const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.br_cmp), &.{
                                .{ .vreg = lhs, .kind = .use },
                                .{ .vreg = rhs, .kind = .use },
                            }, .{ .flags = .{ .is_terminator = true } });
                            vf.insts.items[vid.index()].payload = idx;
                        }
                    } else {
                        assert(cinst.op == .fcmp);
                        const lhs_ty = self.func.instConst(cinst.data.fcmp.a).ty;
                        if (lhs_ty != .f32 and lhs_ty != .f64) return error.Unsupported;
                        const lhs = try self.useVReg(cinst.data.fcmp.a);
                        const rhs = try self.useVReg(cinst.data.fcmp.b);
                        const idx: u32 = @intCast(self.out.br_fcmps.items.len);
                        try self.out.br_fcmps.append(gpa, .{
                            .cond = cinst.data.fcmp.cond,
                            .ty = lhs_ty,
                            .then_bb = then_mb,
                            .else_bb = else_mb,
                        });
                        const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.br_fcmp), &.{
                            .{ .vreg = lhs, .kind = .use },
                            .{ .vreg = rhs, .kind = .use },
                        }, .{ .flags = .{ .is_terminator = true } });
                        vf.insts.items[vid.index()].payload = idx;
                    }
                } else {
                    const cond_vr = try self.useVReg(cid);
                    const idx: u32 = @intCast(self.out.br_ifs.items.len);
                    try self.out.br_ifs.append(gpa, .{
                        .then_bb = then_mb,
                        .else_bb = else_mb,
                    });
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.br_if), &.{
                        .{ .vreg = cond_vr, .kind = .use },
                    }, .{ .flags = .{ .is_terminator = true } });
                    vf.insts.items[vid.index()].payload = idx;
                }

                try self.addEdgeFromRange(mb, br.then_bb, br.then_args);
                try self.addEdgeFromRange(mb, br.else_bb, br.else_args);
            },

            .br_table => {
                const view = self.func.getBrTable(inst.data.br_table.payload);
                const val_ty = self.func.instConst(inst.data.br_table.val).ty;
                if (scalarRegClass(val_ty) != .gp) return error.Unsupported;
                const val_vr = try self.useVReg(inst.data.br_table.val);

                const cases_start: u32 = @intCast(self.out.br_table_cases.items.len);
                const default_mb = MBlockId.fromIndex(view.default_bb.index());
                try self.addEdgeFromRange(mb, view.default_bb, view.default_args);

                var ci: u32 = 0;
                while (ci < view.case_count) : (ci += 1) {
                    const c = view.caseAt(self.func, ci);
                    try self.out.br_table_cases.append(gpa, .{
                        .lo = c.lo,
                        .hi = c.hi,
                        .target = MBlockId.fromIndex(c.target.index()),
                    });
                    try self.addEdgeFromRange(mb, c.target, c.args);
                }

                const idx: u32 = @intCast(self.out.br_tables.items.len);
                try self.out.br_tables.append(gpa, .{
                    .ty = val_ty,
                    .default_bb = default_mb,
                    .cases_start = cases_start,
                    .cases_len = @intCast(view.case_count),
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.br_table), &.{
                    .{ .vreg = val_vr, .kind = .use },
                }, .{ .flags = .{ .is_terminator = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .ret => {
                const rvals = self.func.extraInsts(inst.data.ret.vals);
                var ops: [2]Operand = undefined;
                if (rvals.len > 2) return error.Unsupported;
                var gp_i: usize = 0;
                var fp_i: usize = 0;
                for (rvals, 0..) |rv, i| {
                    const rty = self.func.instConst(rv).ty;
                    const rc = scalarRegClass(rty) orelse return error.Unsupported;
                    const vr = try self.useVReg(rv);
                    const preg: PhysReg = switch (rc) {
                        .gp => blk: {
                            if (gp_i >= a64_target.int_return_regs.len) return error.Unsupported;
                            const r = a64_target.int_return_regs[gp_i];
                            gp_i += 1;
                            break :blk r;
                        },
                        .fp => blk: {
                            if (fp_i >= a64_target.fp_return_regs.len) return error.Unsupported;
                            const r = a64_target.fp_return_regs[fp_i];
                            fp_i += 1;
                            break :blk r;
                        },
                    };
                    ops[i] = .{ .vreg = vr, .kind = .use, .constraint = .{ .fixed = preg } };
                }
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.ret), ops[0..rvals.len], .{
                    .flags = .{
                        .is_terminator = true,
                        .is_ret = true,
                    },
                });
            },

            .trap, .unreach => {
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.trap), &.{}, .{ .flags = .{ .is_terminator = true } });
            },

            // Vector ops are deferred to Wave A2 (NEON auto-vectorization).
            .vzero,
            .vsplat,
            .vbin,
            .vreduce,
            .vextract,
            .vinsert,
            .vload_ext,
            .vfma,
            .vcmp,
            .vselect,
            .vmovemask,
            .vshufb,
            => return error.Unsupported,
        }
    }
};

fn maskForType(val: u64, ty: ScalarType) u64 {
    return switch (ty) {
        .i1 => val & 1,
        .i8 => val & 0xff,
        .i16 => val & 0xffff,
        .i32 => val & 0xffff_ffff,
        .i64, .ptr => val,
        else => val,
    };
}

fn countInstUses(func: *const Func, iid: InstId, counts: []u32) void {
    const inst = func.instConst(iid);
    switch (inst.op) {
        .block_param, .iconst, .fconst, .undef, .stack_addr, .sym_addr, .arg_addr, .call_arg_addr, .trap, .unreach, .vzero => {},
        .load => counts[inst.data.load.ptr.index()] += 1,
        .store => {
            counts[inst.data.store.ptr.index()] += 1;
            counts[inst.data.store.val.index()] += 1;
        },
        .memcpy, .memmove, .memset => {
            counts[inst.data.mem_op.dst.index()] += 1;
            counts[inst.data.mem_op.src_or_byte.index()] += 1;
            counts[inst.data.mem_op.len.index()] += 1;
        },
        .add, .sub, .mul, .mul_hi_u, .mul_hi_s, .div_u, .div_s, .rem_u, .rem_s, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s, .rotl, .rotr, .ptr_add, .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax => {
            counts[inst.data.bin.a.index()] += 1;
            counts[inst.data.bin.b.index()] += 1;
        },
        .clz, .ctz, .popcnt, .bswap, .neg, .bit_not, .fneg, .fabs, .fsqrt, .zext, .sext, .trunc, .bitcast, .int_to_float_s, .int_to_float_u, .float_to_int_s, .float_to_int_u, .float_cast, .ptr_to_int, .int_to_ptr => {
            counts[inst.data.un.a.index()] += 1;
        },
        .fma => {
            counts[inst.data.fma.a.index()] += 1;
            counts[inst.data.fma.b.index()] += 1;
            counts[inst.data.fma.c.index()] += 1;
        },
        .icmp => {
            counts[inst.data.icmp.a.index()] += 1;
            counts[inst.data.icmp.b.index()] += 1;
        },
        .fcmp => {
            counts[inst.data.fcmp.a.index()] += 1;
            counts[inst.data.fcmp.b.index()] += 1;
        },
        .select => {
            counts[inst.data.select.cond.index()] += 1;
            counts[inst.data.select.t.index()] += 1;
            counts[inst.data.select.f.index()] += 1;
        },
        .call, .call_indirect => {
            for (func.extraInsts(inst.data.call.args)) |aid| counts[aid.index()] += 1;
        },
        .call_ret2 => {},
        .jmp => {
            for (func.extraInsts(inst.data.jmp.args)) |aid| counts[aid.index()] += 1;
        },
        .br_if => {
            counts[inst.data.br_if.cond.index()] += 1;
            const br = func.getBrIf(inst.data.br_if.payload);
            for (func.extraInsts(br.then_args)) |aid| counts[aid.index()] += 1;
            for (func.extraInsts(br.else_args)) |aid| counts[aid.index()] += 1;
        },
        .br_table => {
            counts[inst.data.br_table.val.index()] += 1;
            const view = func.getBrTable(inst.data.br_table.payload);
            for (func.extraInsts(view.default_args)) |aid| counts[aid.index()] += 1;
            var ci: u32 = 0;
            while (ci < view.case_count) : (ci += 1) {
                const c = view.caseAt(func, ci);
                for (func.extraInsts(c.args)) |aid| counts[aid.index()] += 1;
            }
        },
        .ret => {
            for (func.extraInsts(inst.data.ret.vals)) |aid| counts[aid.index()] += 1;
        },
        .vsplat => counts[inst.data.vsplat.a.index()] += 1,
        .vbin => {
            counts[inst.data.vbin.a.index()] += 1;
            counts[inst.data.vbin.b.index()] += 1;
        },
        .vreduce => counts[inst.data.vred.a.index()] += 1,
        .vextract => counts[inst.data.vextract.a.index()] += 1,
        .vinsert => {
            counts[inst.data.vinsert.vec.index()] += 1;
            counts[inst.data.vinsert.val.index()] += 1;
        },
        .vload_ext => counts[inst.data.vload_ext.ptr.index()] += 1,
        .vfma => {
            counts[inst.data.vfma.a.index()] += 1;
            counts[inst.data.vfma.b.index()] += 1;
            counts[inst.data.vfma.c.index()] += 1;
        },
        .vcmp => {
            counts[inst.data.vcmp.a.index()] += 1;
            counts[inst.data.vcmp.b.index()] += 1;
        },
        .vselect => {
            counts[inst.data.vselect.mask.index()] += 1;
            counts[inst.data.vselect.t.index()] += 1;
            counts[inst.data.vselect.f.index()] += 1;
        },
        .vmovemask => counts[inst.data.un.a.index()] += 1,
        .vshufb => {
            counts[inst.data.bin.a.index()] += 1;
            counts[inst.data.bin.b.index()] += 1;
        },
    }
}
