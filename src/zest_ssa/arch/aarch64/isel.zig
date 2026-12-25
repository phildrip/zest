//! AArch64 instruction selector (`ir.Func` -> `mach.VFunc` + `IselResult`) for ZestSSA.
//!
//! Why: Translates target-independent ZestSSA IR into three-address AArch64 virtual
//! machine instructions (`A64Op`) ready for shared `mach.splitCriticalEdges`,
//! `mach_licm`, and `regalloc.allocate`. Keeping this module decoupled from Zig's
//! `codegen/aarch64/Mir.zig` lets standalone unit tests in `src/zest_ssa/test.zig`
//! exercise full ISel + regalloc in milliseconds.
//!
//! How: Exploits AArch64's orthogonal 3-address register file (zero two-address
//! `tied` constraints on scalar ops; `.tied` only on in-place NEON `vinsert`,
//! `vfma`, and `vselect`), fuses `icmp`/`fcmp` into `br_if` and `select`, folds
//! 12-bit immediate arithmetic and constant shift counts, supports 128-bit NEON
//! (`v128`) vectors, and conservatively returns `error.Unsupported` for unmodeled
//! types (`i128`, `v256`) or ops (atomics, `vmovemask`, `vshufb`) so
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
    /// Load return address (`[x29, #8]` when framed, `x30` when frameless), rematerializable.
    ret_addr,
    /// Compiler value/memory barrier (keeps `use[0]` live, emits 0 instructions).
    asm_barrier,
    /// AArch64 instruction synchronization barrier (`isb sy` = `0xd5033fdf`).
    a64_isb,
    /// AArch64 pointer-authentication strip (`hint #7` / `xpaclri` preserving `lr`).
    a64_xpaclri,
    /// AArch64 CPU context snapshot (`x0..x30`, `sp`, `pc` into `cpu_context.Aarch64`).
    a64_capture_context,
    /// AArch64 SHA-256 schedule update 0 (`sha256su0 vD.4s, vN.4s`).
    a64_sha256su0,
    /// AArch64 SHA-256 schedule update 1 (`sha256su1 vD.4s, vN.4s, vM.4s`).
    a64_sha256su1,
    /// AArch64 SHA-256 hash update part 1 (`sha256h qD, qN, vM.4s`).
    a64_sha256h,
    /// AArch64 SHA-256 hash update part 2 (`sha256h2 qD, qN, vM.4s`).
    a64_sha256h2,
    /// AArch64 AES single-round encryption (`aese vD.16b, vN.16b`, RMW `vD`).
    a64_aese,
    /// AArch64 AES single-round decryption (`aesd vD.16b, vN.16b`, RMW `vD`).
    a64_aesd,
    /// AArch64 AES MixColumns (`aesmc vD.16b, vN.16b`).
    a64_aesmc,
    /// AArch64 AES Inverse MixColumns (`aesimc vD.16b, vN.16b`).
    a64_aesimc,
    /// AArch64 64x64->128 polynomial multiply low (`pmull vD.1q, vN.1d, vM.1d`).
    a64_pmull,
    /// AArch64 64x64->128 polynomial multiply high (`pmull2 vD.1q, vN.2d, vM.2d`).
    a64_pmull2,
    /// AArch64 single-register 16-byte table lookup (`tbl vD.16b, {vN.16b}, vM.16b`).
    a64_tbl,
    /// AArch64 16-byte extract with immediate `#12` (`ext vD.16b, vN.16b, vM.16b, #12`).
    a64_ext12,
    /// Materialize symbol address (`adrp` + `add`/`ldr`, `payload` = index into `syms`), rematerializable.
    sym_addr,
    /// Resolve Darwin Mach-O TLV descriptor (`adrp x0`/`ldr x0`/`ldr x16, [x0]`/`blr x16`,
    /// `payload` = index into `syms`). Not rematerializable: calls `_tlv_get_addr`.
    tls_addr,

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
    /// Atomic read-modify-write via ARMv8-A `ldaxr`/`stlxr` loop (`payload` = index into `atomic_rmw_ops`).
    /// Operands are fixed (`dst=x0, ptr=x1, val=x2`) so `dst` never aliases `ptr` or `val` across retries.
    atomic_rmw,
    /// Atomic compare-and-exchange via ARMv8-A strong `ldaxr`/`stlxr`/`clrex` loop
    /// (`payload` = index into `atomic_cmpxchg_ops`).
    /// Operands are fixed (`dst=x0, ptr=x1, expected=x2, new_val=x3`) so retries never clobber inputs.
    atomic_cmpxchg,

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
    bit_reverse,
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
    frintm,
    frintp,
    frintz,
    frinta,
    frintn,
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

    // SIMD vectors (NEON `v128`)
    /// Zero 128-bit vector register (`movi vD.16b, #0`), rematerializable.
    vzero,
    /// Broadcast scalar lane into all lanes of `v128` (`dup`). Payload = `VecElem`.
    vsplat,
    /// Element-wise binary NEON op. Payload = `(VecBinOp << 8) | VecElem`.
    vbin,
    /// Horizontal integer reduction to scalar GP reg. Payload = `(VecRedOp << 8) | VecElem`.
    vreduce,
    /// Extract scalar lane from `v128`. Payload = `(lane << 8) | VecElem`.
    vextract,
    /// Insert scalar into `v128` lane (def tied to use[0]=vec). Payload = `(lane << 8) | VecElem`.
    vinsert,
    /// Contiguous widening integer load into `v128`. Payload = index into `vload_ext_ops`.
    vload_ext,
    /// Packed `f32`/`f64` fused multiply-add `(a * b) + c` (def tied to use[2]=c). Payload = `VecElem`.
    vfma,
    /// Lane-wise compare -> all-1s/all-0s mask. Payload = `(cond << 8) | (is_float << 4) | VecElem`.
    vcmp,
    /// Lane-wise blend `mask ? t : f` (`bsl`, def tied to use[0]=mask). Payload = `VecElem`.
    vselect,
    /// Extract MSB of each byte lane of `v128` into low 16 bits of `i32` (`ushr` + SWAR).
    vmovemask,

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
    is_extern: bool = false,
};

pub const MemPayload = struct {
    off: i32,
    ty: ScalarType,
    flags: MemFlags,
};

pub const AtomicRmwPayload = struct {
    op: ir.AtomicRmwOp,
    ty: ScalarType,
    flags: MemFlags,
};

pub const AtomicCmpxchgPayload = struct {
    is_weak: bool,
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

pub const VLoadExtPayload = struct {
    src_elem: ir.VecElem,
    dst_elem: ir.VecElem,
    signed: bool,
    flags: MemFlags,
    off: i32,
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
    atomic_rmw_ops: std.ArrayListUnmanaged(AtomicRmwPayload) = .empty,
    atomic_cmpxchg_ops: std.ArrayListUnmanaged(AtomicCmpxchgPayload) = .empty,
    cmps: std.ArrayListUnmanaged(CmpPayload) = .empty,
    cmp_imms: std.ArrayListUnmanaged(CmpImmPayload) = .empty,
    fcmps: std.ArrayListUnmanaged(FCmpPayload) = .empty,
    casts: std.ArrayListUnmanaged(CastPayload) = .empty,
    calls: std.ArrayListUnmanaged(CallPayload) = .empty,
    vload_ext_ops: std.ArrayListUnmanaged(VLoadExtPayload) = .empty,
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
        self.atomic_rmw_ops.deinit(gpa);
        self.atomic_cmpxchg_ops.deinit(gpa);
        self.cmps.deinit(gpa);
        self.cmp_imms.deinit(gpa);
        self.fcmps.deinit(gpa);
        self.casts.deinit(gpa);
        self.calls.deinit(gpa);
        self.vload_ext_ops.deinit(gpa);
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

/// Maps an SSA `ScalarType` to its AArch64 `RegClass`, or `null` if unsupported.
/// `v128` shares the 32-register NEON/FP bank (`.fp`); `v256` stays unsupported on NEON.
pub fn scalarRegClass(ty: ScalarType) ?RegClass {
    return switch (ty) {
        .i1, .i8, .i16, .i32, .i64, .ptr => .gp,
        .f32, .f64, .v128 => .fp,
        .void, .i128, .v256 => null,
    };
}

/// Maps an SSA `ScalarType` to its register storage byte size, or `null` if unsupported.
pub fn scalarByteSize(ty: ScalarType) ?u8 {
    return switch (ty) {
        .i1, .i8 => 1,
        .i16 => 2,
        .i32, .f32 => 4,
        .i64, .f64, .ptr => 8,
        .v128 => 16,
        .void, .i128, .v256 => null,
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
    if (func.gpu_shared_slots.items.len > 0) return error.Unsupported;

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
        for (entry_blk.params.items, 0..) |pid, pi| {
            const pty = func.instConst(pid).ty;
            const rc = scalarRegClass(pty) orelse return error.Unsupported;
            const bs = scalarByteSize(pty) orelse return error.Unsupported;
            // On AAPCS64, the hidden `sret` pointer arrives in `x8` without consuming `x0..x7`.
            const preg: PhysReg = if (pi == 0 and func.a64_sret) blk: {
                if (rc != .gp) return error.Unsupported;
                break :blk a64_target.gp.x8;
            } else switch (rc) {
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
                } else if (inst.ty == .v128) {
                    _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.vzero), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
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
                const slot_align = self.func.slots.items[slot_idx].alignment;
                if (slot_align > 32768 or (slot_align != 0 and !std.math.isPowerOfTwo(slot_align))) return error.Unsupported;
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

            .ret_addr => {
                const dst = try self.defVReg(iid);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.ret_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
            },

            .asm_barrier => {
                const src = try self.useVReg(inst.data.un.a);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.asm_barrier), &.{
                    .{ .vreg = src, .kind = .use },
                }, .{});
            },

            .a64_isb => {
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.a64_isb), &.{}, .{});
            },

            .a64_xpaclri => {
                if (inst.ty != .i64 and inst.ty != .ptr) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.a64_xpaclri), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .a64_capture_context => {
                if (self.func.instConst(inst.data.un.a).ty != .ptr) return error.Unsupported;
                const base = try self.useVReg(inst.data.un.a);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.a64_capture_context), &.{
                    .{ .vreg = base, .kind = .use },
                }, .{});
            },

            .a64_aesmc, .a64_aesimc => {
                if (inst.ty != .v128) return error.Unsupported;
                const a64_op: A64Op = if (inst.op == .a64_aesmc) .a64_aesmc else .a64_aesimc;
                const dst = try self.defVReg(iid);
                const a = try self.useVReg(inst.data.un.a);
                _ = try vf.appendInst(gpa, mb, @backingInt(a64_op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .a64_sha256su0, .a64_aese, .a64_aesd, .a64_pmull, .a64_pmull2, .a64_tbl, .a64_ext12 => {
                if (inst.ty != .v128) return error.Unsupported;
                const a64_op: A64Op = switch (inst.op) {
                    .a64_sha256su0 => .a64_sha256su0,
                    .a64_aese => .a64_aese,
                    .a64_aesd => .a64_aesd,
                    .a64_pmull => .a64_pmull,
                    .a64_pmull2 => .a64_pmull2,
                    .a64_tbl => .a64_tbl,
                    .a64_ext12 => .a64_ext12,
                    else => unreachable,
                };
                const dst = try self.defVReg(iid);
                const a = try self.useVReg(inst.data.bin.a);
                const b = try self.useVReg(inst.data.bin.b);
                _ = try vf.appendInst(gpa, mb, @backingInt(a64_op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a, .kind = .use },
                    .{ .vreg = b, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
                if (inst.ty != .v128) return error.Unsupported;
                const a64_op: A64Op = switch (inst.op) {
                    .a64_sha256su1 => .a64_sha256su1,
                    .a64_sha256h => .a64_sha256h,
                    .a64_sha256h2 => .a64_sha256h2,
                    else => unreachable,
                };
                const dst = try self.defVReg(iid);
                const a = try self.useVReg(inst.data.fma.a);
                const b = try self.useVReg(inst.data.fma.b);
                const c = try self.useVReg(inst.data.fma.c);
                _ = try vf.appendInst(gpa, mb, @backingInt(a64_op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a, .kind = .use },
                    .{ .vreg = b, .kind = .use },
                    .{ .vreg = c, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .sym_addr => {
                if (inst.data.sym.kind != .nav and inst.data.sym.kind != .uav and inst.data.sym.kind != .lazy_sym) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const idx: u32 = @intCast(self.out.syms.items.len);
                try self.out.syms.append(gpa, .{
                    .kind = inst.data.sym.kind,
                    .id = inst.data.sym.id,
                    .is_extern = inst.data.sym.is_extern,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.sym_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .tls_addr => {
                if (inst.data.sym.kind != .nav) return error.Unsupported;
                self.out.has_calls = true;
                const dst = try self.defVReg(iid);
                const idx: u32 = @intCast(self.out.syms.items.len);
                try self.out.syms.append(gpa, .{
                    .kind = inst.data.sym.kind,
                    .id = inst.data.sym.id,
                    .is_extern = inst.data.sym.is_extern,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.tls_addr), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .fixed = a64_target.gp.x0 } },
                }, .{ .flags = .{ .is_call = true } });
                const vi = &vf.insts.items[vid.index()];
                vi.payload = idx;
                vi.clobbers_gp = a64_target.call_clobbers_gp;
                vi.clobbers_fp = a64_target.call_clobbers_fp;
            },

            .load => {
                if (inst.data.load.flags.is_atomic) {
                    if ((!inst.ty.isInt() and inst.ty != .ptr) or inst.ty == .i1 or inst.ty == .i128) return error.Unsupported;
                    if (inst.data.load.flags.alignment() < inst.ty.byteSize(self.func.target)) return error.Unsupported;
                }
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
                const val_ty = self.func.instConst(inst.data.store.val).ty;
                if (inst.data.store.flags.is_atomic) {
                    if ((!val_ty.isInt() and val_ty != .ptr) or val_ty == .i1 or val_ty == .i128) return error.Unsupported;
                    if (inst.data.store.flags.alignment() < val_ty.byteSize(self.func.target)) return error.Unsupported;
                }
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

            .atomic_rmw => {
                const at = inst.data.atomic_rmw;
                switch (inst.ty) {
                    .i8, .i16, .i32, .i64 => {},
                    .ptr => if (at.op != .xchg) return error.Unsupported,
                    else => return error.Unsupported,
                }
                if (!at.flags.is_atomic) return error.Unsupported;
                if (at.flags.alignment() < inst.ty.byteSize(self.func.target)) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const ptr_vr = try self.useVReg(at.ptr);
                const val_vr = try self.useVReg(at.val);
                const idx: u32 = @intCast(self.out.atomic_rmw_ops.items.len);
                try self.out.atomic_rmw_ops.append(gpa, .{
                    .op = at.op,
                    .ty = inst.ty,
                    .flags = at.flags,
                });
                // Fix `dst=x0, ptr=x1, val=x2` so `ldaxr` cannot clobber `ptr` or `val` before `stlxr` succeeds.
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.atomic_rmw), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .fixed = a64_target.gp.x0 } },
                    .{ .vreg = ptr_vr, .kind = .use, .constraint = .{ .fixed = a64_target.gp.x1 } },
                    .{ .vreg = val_vr, .kind = .use, .constraint = .{ .fixed = a64_target.gp.x2 } },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
            },

            .atomic_cmpxchg => {
                const cx = inst.data.atomic_cmpxchg;
                switch (inst.ty) {
                    .i8, .i16, .i32, .i64, .ptr => {},
                    else => return error.Unsupported,
                }
                if (!cx.flags.is_atomic) return error.Unsupported;
                if (cx.flags.alignment() < inst.ty.byteSize(self.func.target)) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const ptr_vr = try self.useVReg(cx.ptr);
                const exp_vr = try self.useVReg(cx.expected);
                const new_vr = try self.useVReg(cx.new_val);
                const idx: u32 = @intCast(self.out.atomic_cmpxchg_ops.items.len);
                try self.out.atomic_cmpxchg_ops.append(gpa, .{
                    .is_weak = cx.is_weak,
                    .ty = inst.ty,
                    .flags = cx.flags,
                });
                // Fix `dst=x0, ptr=x1, expected=x2, new_val=x3` so `ldaxr` never clobbers inputs across retries.
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.atomic_cmpxchg), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .fixed = a64_target.gp.x0 } },
                    .{ .vreg = ptr_vr, .kind = .use, .constraint = .{ .fixed = a64_target.gp.x1 } },
                    .{ .vreg = exp_vr, .kind = .use, .constraint = .{ .fixed = a64_target.gp.x2 } },
                    .{ .vreg = new_vr, .kind = .use, .constraint = .{ .fixed = a64_target.gp.x3 } },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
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

            .clz, .ctz, .popcnt, .bswap, .bit_reverse, .neg, .bit_not => {
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                const op: A64Op = switch (inst.op) {
                    .clz => .clz,
                    .ctz => .ctz,
                    .popcnt => .popcnt,
                    .bswap => .bswap,
                    .bit_reverse => .bit_reverse,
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

            .fneg, .fabs, .fsqrt, .ffloor, .fceil, .ftrunc, .fround, .fround_even => {
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                const op: A64Op = switch (inst.op) {
                    .fneg => .fneg,
                    .fabs => .fabs,
                    .fsqrt => .fsqrt,
                    .ffloor => .frintm,
                    .fceil => .frintp,
                    .ftrunc => .frintz,
                    .fround => .frinta,
                    .fround_even => .frintn,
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
                if (scalarRegClass(inst.ty) == null or inst.ty == .v128) return error.Unsupported;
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
                // Only identity `v128 <-> v128` bitcasts are supported on NEON.
                if ((src_ty == .v128 or inst.ty == .v128) and (inst.op != .bitcast or src_ty != .v128 or inst.ty != .v128)) {
                    return error.Unsupported;
                }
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
                if (inst.data.call.sysv_varargs_fp_count != .none) return error.Unsupported;
                self.out.has_calls = true;
                const is_indirect = (inst.op == .call_indirect);
                if (!is_indirect and inst.data.call.sym_kind != .nav and inst.data.call.sym_kind != .extern_sym) return error.Unsupported;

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

                const is_a64_sret = inst.data.call.flags.is_a64_sret;
                var gp_i: usize = 0;
                var fp_i: usize = 0;
                for (arg_ids[start_arg..], 0..) |aid, ai| {
                    const aty = self.func.instConst(aid).ty;
                    const rc = scalarRegClass(aty) orelse return error.Unsupported;
                    const vr = try self.useVReg(aid);
                    // On AAPCS64, the hidden `sret` pointer is passed in `x8` without consuming `x0..x7`.
                    const preg: PhysReg = if (ai == 0 and is_a64_sret) blk: {
                        if (rc != .gp) return error.Unsupported;
                        break :blk a64_target.gp.x8;
                    } else switch (rc) {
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
                // Wide `v128` call-clobbering of `v8..v15` is modeled by `TargetDesc.fp_call_clobbers_wide`
                // in `regalloc`, keeping scalar `d8..d15` callee-saved and avoiding spurious saves.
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

            // NEON 128-bit vector operations (`v128`).
            .vzero => {
                if (inst.ty != .v128) return error.Unsupported;
                const dst = try self.defVReg(iid);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.vzero), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
            },

            .vsplat => {
                const vs = inst.data.vsplat;
                if (inst.ty != .v128 or self.func.instConst(vs.a).ty != vs.elem.scalarType()) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(vs.a);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vsplat), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(vs.elem);
            },

            .vbin => {
                const vb = inst.data.vbin;
                if (inst.ty != .v128 or
                    self.func.instConst(vb.a).ty != .v128 or
                    self.func.instConst(vb.b).ty != .v128)
                {
                    return error.Unsupported;
                }
                if (vb.elem == .f32 or vb.elem == .f64) {
                    switch (vb.op) {
                        .add, .sub, .mul => {},
                        else => return error.Unsupported,
                    }
                }
                // ARMv8-A NEON has no 64-bit integer lane multiply (`MUL v.2d`).
                if (vb.op == .mul and vb.elem == .i64) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(vb.a);
                const b_v = try self.useVReg(vb.b);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vbin), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, @backingInt(vb.op)) << 8) | @backingInt(vb.elem);
            },

            .vreduce => {
                const vr = inst.data.vred;
                if (self.func.instConst(vr.a).ty != .v128) return error.Unsupported;
                if (vr.elem == .f32 or vr.elem == .f64) return error.Unsupported;
                if (inst.ty != vr.elem.scalarType()) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(vr.a);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vreduce), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, @backingInt(vr.op)) << 8) | @backingInt(vr.elem);
            },

            .vextract => {
                const vx = inst.data.vextract;
                if (self.func.instConst(vx.a).ty != .v128) return error.Unsupported;
                if (inst.ty != vx.elem.scalarType()) return error.Unsupported;
                if (vx.lane >= 16 / vx.elem.byteSize()) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(vx.a);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vextract), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, vx.lane) << 8) | @backingInt(vx.elem);
            },

            .vinsert => {
                const vin = inst.data.vinsert;
                if (inst.ty != .v128 or self.func.instConst(vin.vec).ty != .v128) return error.Unsupported;
                if (self.func.instConst(vin.val).ty != vin.elem.scalarType()) return error.Unsupported;
                if (vin.lane >= 16 / vin.elem.byteSize()) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const vec_v = try self.useVReg(vin.vec);
                const val_v = try self.useVReg(vin.val);
                // `INS Vd.T[lane], Rn` updates `Vd` in place; tie def to `vec` to avoid copies.
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vinsert), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = vec_v, .kind = .use },
                    .{ .vreg = val_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, vin.lane) << 8) | @backingInt(vin.elem);
            },

            .vload_ext => {
                const vl = inst.data.vload_ext;
                if (inst.ty != .v128 or vl.flags.is_atomic or self.func.instConst(vl.ptr).ty != .ptr) return error.Unsupported;
                if (vl.src_elem == .f32 or vl.src_elem == .f64 or vl.dst_elem == .f32 or vl.dst_elem == .f64) return error.Unsupported;
                if (vl.src_elem.byteSize() >= vl.dst_elem.byteSize()) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const base = try self.useVReg(vl.ptr);
                const idx: u32 = @intCast(self.out.vload_ext_ops.items.len);
                try self.out.vload_ext_ops.append(gpa, .{
                    .src_elem = vl.src_elem,
                    .dst_elem = vl.dst_elem,
                    .signed = vl.signed,
                    .flags = vl.flags,
                    .off = vl.off,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vload_ext), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = base, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
            },

            .vfma => {
                const vfm = inst.data.vfma;
                if (inst.ty != .v128 or (vfm.elem != .f32 and vfm.elem != .f64) or
                    self.func.instConst(vfm.a).ty != .v128 or
                    self.func.instConst(vfm.b).ty != .v128 or
                    self.func.instConst(vfm.c).ty != .v128)
                {
                    return error.Unsupported;
                }
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(vfm.a);
                const b_v = try self.useVReg(vfm.b);
                const c_v = try self.useVReg(vfm.c);
                // `FMLA Vd.T, Vn.T, Vm.T` accumulates `Vd += Vn * Vm`; tie def to `c` (operand 3).
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vfma), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 3 } },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                    .{ .vreg = c_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(vfm.elem);
            },

            .vcmp => {
                const vc = inst.data.vcmp;
                if (inst.ty != .v128 or
                    self.func.instConst(vc.a).ty != .v128 or
                    self.func.instConst(vc.b).ty != .v128)
                {
                    return error.Unsupported;
                }
                if (vc.is_float) {
                    if (vc.elem != .f32 and vc.elem != .f64) return error.Unsupported;
                    if (vc.cond >= @typeInfo(FCmpCond).@"enum".field_names.len) return error.Unsupported;
                } else {
                    if (vc.elem == .f32 or vc.elem == .f64) return error.Unsupported;
                    if (vc.cond >= @typeInfo(ICmpCond).@"enum".field_names.len) return error.Unsupported;
                }
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(vc.a);
                const b_v = try self.useVReg(vc.b);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vcmp), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, vc.cond) << 8) | (@as(u32, @intFromBool(vc.is_float)) << 4) | @backingInt(vc.elem);
            },

            .vselect => {
                const vs = inst.data.vselect;
                if (inst.ty != .v128 or
                    self.func.instConst(vs.mask).ty != .v128 or
                    self.func.instConst(vs.t).ty != .v128 or
                    self.func.instConst(vs.f).ty != .v128)
                {
                    return error.Unsupported;
                }
                const dst = try self.defVReg(iid);
                const mask_v = try self.useVReg(vs.mask);
                const t_v = try self.useVReg(vs.t);
                const f_v = try self.useVReg(vs.f);
                // `BSL Vd.16b, Vn.16b, Vm.16b` overwrites `mask` in place; tie def to `mask` (operand 1).
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vselect), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = mask_v, .kind = .use },
                    .{ .vreg = t_v, .kind = .use },
                    .{ .vreg = f_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(vs.elem);
            },

            .vmovemask => {
                if (inst.ty != .i32 or self.func.instConst(inst.data.un.a).ty != .v128) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.vmovemask), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            // x86-specific SIMD ops and GPU compute ops are not lowered on AArch64.
            .vshufb,
            .vshift_imm,
            .gpu_builtin,
            .gpu_push_const,
            .gpu_shared_ptr,
            .gpu_barrier,
            .gpu_subgroup,
            .gpu_mma,
            .gpu_mma_extract,
            .gpu_cp_async,
            .gpu_cp_async_ctl,
            .gpu_ldmatrix,
            .gpu_ldmatrix_extract,
            .gpu_atomic,
            .fexp,
            .f16_to_f32,
            .gpu_pack_f16x2,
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
        .block_param, .iconst, .fconst, .undef, .stack_addr, .sym_addr, .tls_addr, .arg_addr, .call_arg_addr, .ret_addr, .a64_isb, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .trap, .unreach, .vzero => {},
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
        .a64_sha256su0, .a64_aese, .a64_aesd, .a64_pmull, .a64_pmull2, .a64_tbl, .a64_ext12, .add, .sub, .mul, .mul_hi_u, .mul_hi_s, .div_u, .div_s, .rem_u, .rem_s, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s, .rotl, .rotr, .ptr_add, .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax, .gpu_pack_f16x2 => {
            counts[inst.data.bin.a.index()] += 1;
            counts[inst.data.bin.b.index()] += 1;
        },
        .clz, .ctz, .popcnt, .bswap, .bit_reverse, .neg, .bit_not, .asm_barrier, .a64_xpaclri, .a64_capture_context, .a64_aesmc, .a64_aesimc, .fneg, .fabs, .fsqrt, .ffloor, .fceil, .ftrunc, .fround, .fround_even, .fexp, .f16_to_f32, .zext, .sext, .trunc, .bitcast, .int_to_float_s, .int_to_float_u, .float_to_int_s, .float_to_int_u, .float_cast, .ptr_to_int, .int_to_ptr => {
            counts[inst.data.un.a.index()] += 1;
        },
        .fma, .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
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
        .vshift_imm => counts[inst.data.vshift_imm.a.index()] += 1,
        .gpu_subgroup => counts[inst.data.gpu_subgroup.a.index()] += 1,
        .gpu_mma => {
            for (func.extraInsts(inst.data.gpu_mma.args)) |aid| counts[aid.index()] += 1;
        },
        .gpu_mma_extract => counts[inst.data.gpu_mma_extract.mma.index()] += 1,
        .gpu_cp_async => {
            counts[inst.data.gpu_cp_async.dst_shared.index()] += 1;
            counts[inst.data.gpu_cp_async.src_global.index()] += 1;
        },
        .gpu_cp_async_ctl => {},
        .gpu_ldmatrix => counts[inst.data.gpu_ldmatrix.ptr.index()] += 1,
        .gpu_ldmatrix_extract => counts[inst.data.gpu_ldmatrix_extract.tok.index()] += 1,
        .gpu_atomic => {
            counts[inst.data.gpu_atomic.ptr.index()] += 1;
            counts[inst.data.gpu_atomic.val.index()] += 1;
        },
        .atomic_rmw => {
            counts[inst.data.atomic_rmw.ptr.index()] += 1;
            counts[inst.data.atomic_rmw.val.index()] += 1;
        },
        .atomic_cmpxchg => {
            counts[inst.data.atomic_cmpxchg.ptr.index()] += 1;
            counts[inst.data.atomic_cmpxchg.expected.index()] += 1;
            counts[inst.data.atomic_cmpxchg.new_val.index()] += 1;
        },
    }
}
