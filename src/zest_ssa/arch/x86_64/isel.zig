//! x86_64 Instruction Selection (v1) for ZestSSA.
//!
//! Lowers target-independent `ir.Func` into `mach.VFunc` with x86_64 `X86Op`
//! tags and explicit `RegConstraint`s (`tied`, `fixed`, `any`), ready for
//! target-independent `regalloc.allocate` and `emit_mir.emitMir`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const mach = @import("../../mach.zig");
const xtarget = @import("target.zig");
const frame_layout = @import("frame_layout.zig");
const func_cache = @import("../../func_cache.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const VReg = mach.VReg;
const MBlockId = mach.MBlockId;
const RegClass = mach.RegClass;
const Operand = mach.Operand;

pub const IselError = error{
    Unsupported,
} || Allocator.Error;

pub const X86Op = enum(u16) {
    entry_args,
    mov_imm, // def0 = imms64[payload], GP
    fconst_bits, // def0 = imms64[payload], FP (32 or 64 bit)
    stack_addr, // def0 = &slot + disp (mem_ops[payload])
    sym_addr, // def0 = lea [rip + nav] (syms[payload])
    sym_uav, // def0 = lea [rip + uav] (func.uavs[payload])
    arg_addr, // def0 = lea [rbp + 16 + payload]
    call_arg_addr, // def0 = lea [rsp + payload]
    load, // def0 = [use0 + disp] (mem_ops[payload], reg base)
    load_slot, // def0 = [rbp - slot + disp] (mem_ops[payload], slot base)
    load_sib, // def0 = [use0 + use1*scale + disp] (mem_ops[payload], SIB)
    load_rip, // def0 = [rip + nav/uav + disp] (mem_ops[payload], direct global load)
    store, // [use0 + disp] = use1 (mem_ops[payload], reg base)
    store_slot, // [rbp - slot + disp] = use0 (mem_ops[payload], slot base)
    store_sib, // [use0 + use1*scale + disp] = use2 (mem_ops[payload], SIB)
    store_rip, // [rip + nav + disp] = use0 (mem_ops[payload], direct non-extern global store)
    store_imm, // [use0 + disp] = imm32 (store_imm_ops[payload], reg base)
    store_slot_imm, // [rbp - slot + disp] = imm32 (store_imm_ops[payload], slot base)
    store_sib_imm, // [use0 + use1*scale + disp] = imm32 (store_imm_ops[payload], SIB)
    store_imm_rip, // [rip + nav + disp] = imm32 (store_imm_ops[payload], direct non-extern global imm store)
    rep_movsb, // rdi=dst, rsi=src, rcx=len; clobbers rdi|rsi|rcx
    rep_stosb, // rdi=dst, rax=byte, rcx=len; clobbers rdi|rax|rcx
    rep_stosq_const, // rdi=dst; imms64[payload]=len (byte 0); clobbers rdi|rax|rcx
    rep_stosq_zero, // rdi=dst, rcx=len (byte 0); compact 18B rep stosq + rep stosb tail; clobbers rdi|rax|rcx|r10
    call_memcpy, // C ABI call to extern `memcpy(dst, src, len)` (SysV rdi/rsi/rdx, Win64 rcx/rdx/r8)
    call_memmove, // C ABI call to extern `memmove(dst, src, len)` (SysV rdi/rsi/rdx, Win64 rcx/rdx/r8)
    call_memset, // C ABI call to extern `memset(dst, byte, len)` (SysV rdi/esi/rdx, Win64 rcx/edx/r8; payload=is_win64)
    movbe_load, // Big-endian fused load: def0 = bswap([mem]) (16/32/64-bit, payload -> mem_ops)
    movbe_store, // Big-endian fused store: [mem] = bswap(val) (16/32/64-bit, payload -> mem_ops)

    // 3-address non-destructive GP ALU (zero tied-operand copies!)
    lea_add, // def0 = use0 + use1 (32/64-bit)
    lea_add_imm, // def0 = use0 + imm32 (32/64-bit, payload -> imms64)
    lea_scale, // def0 = use0 + use0*scale (payload = 2/4/8 for *3/*5/*9)
    lea_sib, // def0 = use0 + use1*scale + disp (64-bit/ptr, payload -> mem_ops)
    imul_imm, // def0 = use0 * imm32 (32/64-bit, payload -> imms64)
    rorx_imm, // BMI2 3-addr rotate right: def0 = rotr(use0, payload) (32/64-bit)
    shlx, // BMI2 3-addr flag-free logical shift left: def0 = use0 << use1 (32/64-bit, any count reg)
    shrx, // BMI2 3-addr flag-free logical shift right: def0 = use0 >>u use1 (32/64-bit, any count reg)
    sarx, // BMI2 3-addr flag-free arithmetic shift right: def0 = use0 >>s use1 (32/64-bit, any count reg)
    andn, // BMI1 3-addr bit-clear: def0 = (~use0) & use1 (32/64-bit)
    blsr, // BMI1 2-addr non-destructive reset lowest set bit: def0 = use0 & (use0 - 1) (32/64-bit)
    blsi, // BMI1 2-addr non-destructive extract lowest set bit: def0 = use0 & (-use0) (32/64-bit)
    blsmsk, // BMI1 2-addr non-destructive mask up to lowest set bit: def0 = use0 ^ (use0 - 1) (32/64-bit)
    bextr, // BMI1 3-addr bit-field extract: def0 = bextr(use0=src, use1=ctrl) (32/64-bit)
    bzhi, // BMI2 3-addr zero high bits: def0 = bzhi(use0=src, use1=index) (32/64-bit)
    gp_alu_mem, // def0(tied to use0) = alu(use0, [use1 + disp] or [rbp - slot + disp])
    gp_alu_sib, // def0(tied to use0) = alu(use0, [use1 + use2*scale + disp] or [uav + use1*scale + disp])
    gp_rmw_mem, // [use0 + disp] or [rbp - slot + disp] op= imm32 / reg (gp_rmw_mem_ops[payload])
    gp_rmw_sib, // [use0 + use1*scale + disp] op= imm32 / reg (gp_rmw_mem_ops[payload])

    // 2-address GP ALU (def0 tied to use0)
    add,
    add_imm,
    sub,
    sub_imm,
    imul,
    bit_and,
    bit_and_imm,
    bit_or,
    bit_or_imm,
    bit_xor,
    bit_xor_imm,
    shl_cl, // def0 tied to use0, use1 fixed rcx
    shr_cl,
    sar_cl,
    shl_imm,
    shr_imm,
    sar_imm,
    rol_cl,
    ror_cl,
    rol_imm,
    ror_imm,
    neg,
    bit_not,
    bool_not, // xor r8, 1
    bswap,
    clz, // ABM/LZCNT: def0 = lzcnt(use0) (32/64-bit)
    clz_bsr, // Baseline x86_64 fallback: bsr + cmove(63/127) + xor(31/63) (32/64-bit)
    ctz, // BMI1: def0 = tzcnt(use0) (32/64-bit)
    ctz_bsf, // Baseline x86_64 fallback: bsf + cmove(32/64) (32/64-bit)
    popcnt,

    // Fixed-reg division/remainder/wide-mul
    div_u,
    div_s,
    rem_u,
    rem_s,
    mul_hi_u, // def0=rdx, use0=rax, use1=any; clobbers rax|rdx
    mul_hi_s, // def0=rdx, use0=rax, use1=any; clobbers rax|rdx
    mul_wide_u, // def0(lo)=rax, def1(hi)=rdx, use0=rax, use1=any; clobbers rax|rdx
    mulx_u, // BMI2: def0(hi)=any, def1(lo)=any, use0=rdx, use1=any (zero clobbers!)

    // Casts
    zext,
    sext,
    trunc,
    trunc_i1, // mov + and 1
    bitcast_gp_to_fp,
    bitcast_fp_to_gp,
    int_to_float_s,
    int_to_float_u,
    float_to_int_s,
    float_to_int_u,
    float_cast,

    // FP ALU (3-address VEX when has_avx, 2-address tied to use0 otherwise)
    fadd,
    fsub,
    fmul,
    fdiv,
    fp_min, // IEEE-754 (v)minss/sd: def0 = (src1 < src2) ? src1 : src2 (SSE2 tied to src1)
    fp_max, // IEEE-754 (v)maxss/sd: def0 = (src1 > src2) ? src1 : src2 (SSE2 tied to src1)
    fma, // def0(tied to use0=a) = a * b + c (vfmadd132ss/sd: regs[0]*regs[2] + regs[3])
    fneg,
    fabs,
    fsqrt,

    // SIMD vectors (v128 SSE2 / v256 AVX2)
    vzero,
    vsplat,
    vbin,
    vbin_mem, // def0(v256) = vbin(use0(v256), [use1(base) + disp])
    vbin_sib, // def0(v256) = vbin(use0(v256), [use1(base) + use2(idx)*scale + disp])
    vreduce,
    vextract, // def0(scalar) = lane `payload>>8` of use0(vec)
    vinsert, // def0(tied to use0=vec) = insert use1(scalar) at lane `payload>>8`
    vload_ext_mem, // def0(vec) = zext/sext load from [use0(base) + disp] or [rbp - slot + disp]
    vload_ext_sib, // def0(vec) = zext/sext load from [use0(base) + use1(idx)*scale + disp]
    vfma, // def0(tied to use0=a) = a * b + c (vfmadd132ps/pd)
    vcmp, // def0(vec mask) = cmp(use0, use1)
    vselect, // def0(vec) = blend(mask=use0, t=use1, f=use2)
    vmovemask, // def0(gp i32) = [v]pmovmskb(use0(vec)) (SSE2/AVX v128, AVX2 v256)
    vshufb, // def0(vec) = [v]pshufb(use0(vec), use1(vec)) (SSSE3/AVX v128, AVX2 v256)
    vshift_imm, // def0(vec) = [v]psll/psrl/psra(use0(vec), imm8) (SSE2/AVX v128, AVX2 v256)

    // Comparisons & select
    icmp, // def0(i1) = cmp(use0, use1)
    icmp_imm, // def0(i1) = cmp(use0, imm32)
    fcmp, // def0(i1) = ucomi(use0, use1)
    select_gp, // def0(tied to use2=f) = use0(cond) ? use1(t) : use2(f)
    cmp_select_gp, // def0(tied to op2=f) = cmp(op3, op4) ? op1(t) : op2(f)
    cmp_imm_select_gp, // def0(tied to op2=f) = cmp(op3, imm32) ? op1(t) : op2(f)
    select_fp, // def0(tied to use1=t) = use0(cond) ? use1(t) : use2(f)

    // Calls & control flow
    call_nav,
    call_indirect,
    /// Indirect call directly through a memory operand (`call *mem`), eliminating a load + temp reg.
    call_indirect_mem,
    /// Sibling direct tail call: emits full epilogue + optional SysV `%al` + `jmp nav`.
    tail_call_nav,
    /// Sibling indirect tail call: emits full epilogue + optional SysV `%al` + `jmp *%reg` / retpoline thunk.
    tail_call_indirect,
    /// Sibling indirect tail call directly through a memory operand (`jmp *mem`, caller-saved base/idx).
    tail_call_indirect_mem,
    jmp,
    br_if, // use0(i1) != 0 -> succ[0] else succ[1]
    br_if_icmp, // cmp(use0, use1) -> succ[0] else succ[1]
    br_if_icmp_imm, // cmp(use0, imm32) -> succ[0] else succ[1]
    br_if_icmp_mem, // cmp(use0, [use1 + disp]) -> succ[0] else succ[1]
    br_if_icmp_sib, // cmp(use0, [use1 + use2*scale + disp]) -> succ[0] else succ[1]
    br_if_icmp_mem_imm, // cmp([use0 + disp] or [rbp - slot + disp], imm32) -> succ[0] else succ[1]
    br_if_icmp_sib_imm, // cmp([use0 + use1*scale + disp] or [rbp - slot + use0*scale + disp], imm32) -> succ[0] else succ[1]
    br_if_cmp_rip_imm, // cmp([rip + nav/uav + disp], imm32) -> succ[0] else succ[1]
    br_if_test_mem_imm, // test([use0 + disp] or [rbp - slot + disp], imm) jz/jnz -> succ[0] else succ[1]
    br_if_test_sib_imm, // test([use0 + use1*scale + disp] or [rbp - slot + use0*scale + disp], imm) jz/jnz -> succ[0] else succ[1]
    br_if_test_imm, // test(use0, use0) jns/js (sign bit) or test(use0, imm) jz/jnz -> succ[0] else succ[1]
    br_if_bt_imm, // bt $imm8, use0 (bit 32..62 of i64); jc/jnc -> succ[0] else succ[1]
    br_if_bt_reg, // bt use0, use1 (variable bit test of i32/i64); jc/jnc -> succ[0] else succ[1]
    br_if_fcmp, // ucomi(use0, use1) -> succ[0] else succ[1]
    /// Fused 64-bit bitmask membership branch:
    /// `cmp use0, imm32; ja succ[1]; bt use1, use0; jc succ[0] else succ[1]`.
    br_if_bt,
    /// Materializes the RIP-relative base address of the function's 4-byte PC-relative
    /// jump table (`lea table(%rip), dst`). Pure and marked `is_hoistable` so `mach_licm`
    /// hoists it out of dispatch loops into the preheader.
    lea_table_base, // def0(gp64) = &mir.table[0]
    br_table, // use0(int)[, use1(gp64 table_base)] -> br_tables[payload]
    ret,
    trap,
    unreach,
};

pub const NONE_UAV: u32 = std.math.maxInt(u32);

pub const MemOp = struct {
    slot: ir.SlotId = .none,
    disp: i32 = 0,
    byte_size: u8 = 8,
    scale: u8 = 1,
    is_fp: bool = false,
    /// When `true` on GP `load`/`load_slot`/`load_sib`/`load_rip`, emit `movsx` instead of `movzx`
    /// to fuse `sext(load.{i8,i16,i32})` into a single load-and-sign-extend instruction.
    is_signed: bool = false,
    /// When `!= NONE_UAV`, `load_sib` / `gp_alu_sib` addresses `ssa_func.uavs[uav_id]`
    /// directly via an absolute 32-bit symbol SIB (`disp32(,%idx,scale)`) with zero base
    /// register (enabled strictly for non-PIC small-model ELF targets).
    uav_id: u32 = NONE_UAV,
    /// When `!= NONE_UAV`, `load_sib` / `gp_alu_sib` addresses non-extern `.nav` symbol
    /// `@fromBackingInt(nav_id)` directly via an absolute 32-bit symbol SIB (`sym+disp(,%idx,scale)`).
    nav_id: u32 = NONE_UAV,
};

pub const CmpOp = struct {
    slot: ir.SlotId = .none,
    is_fp: bool = false,
    is_sign_bit: bool = false,
    icond: ICmpCond = .eq,
    fcond: FCmpCond = .oeq,
    byte_size: u8 = 8,
    scale: u8 = 1,
    disp: i32 = 0,
    imm32: i32 = 0,
    /// When `!= NONE_UAV`, `br_if_cmp_rip_imm` compares against `ssa_func.uavs[uav_id] + disp`.
    uav_id: u32 = NONE_UAV,
    /// When `!= NONE_UAV`, `br_if_cmp_rip_imm` compares against non-extern `.nav` symbol + disp.
    nav_id: u32 = NONE_UAV,
};

pub const CastOp = struct {
    src_bytes: u8,
    dst_bytes: u8,
    signed: bool = false,
    /// True iff `src` is a 32-bit GP value whose x86_64 producer is proven to write a
    /// 32-bit GP destination (unconditionally zero-extending bits `[63:32]`), and all
    /// regalloc transfers (`movl` 4B `load_spill`, `movq` `move_reg`) preserve zero-extension.
    /// Allows `emit_mir` to elide redundant `movl r32, r32` when `dst == src`.
    src_zero_ext_32: bool = false,
    /// True iff `src` is a 1B or 2B GP value whose x86_64 producer is proven to have already
    /// zero-extended all 64 bits (e.g. `trunc(clz/ctz/popcnt)` whose value lies in `0..64`,
    /// zero-extending loads, or small `iconst`). Preserves true `src_bytes` for spill folding
    /// while letting `emit_mir` elide redundant `movzbl`/`movzwl` when `dst == src`.
    src_zero_ext_narrow: bool = false,
};

pub const BrTableCase = struct {
    lo: u64,
    hi: u64,
    succ_idx: u32,
};

pub const BrTableData = struct {
    byte_size: u8,
    /// True iff the switch value is proven zero-extended to all 64 bits in its physical
    /// GP register (bits `[byte_size*8 .. 63]` are guaranteed zero across blocks,
    /// `move_reg`, and `load_spill`), allowing `emit_mir` to omit redundant
    /// `movzbl`/`movzwl`/`movl` before jump-table range-checking and indexing.
    val_is_zext: bool = false,
    cases_start: u32,
    cases_len: u32,
};

pub const VecMemOp = struct {
    vop: ir.VecBinOp,
    elem: ir.VecElem,
    mem: MemOp,
};

pub const VecLoadExtOp = struct {
    src_elem: ir.VecElem,
    dst_elem: ir.VecElem,
    signed: bool,
    mem: MemOp,
};

pub const GpAluMemKind = enum(u8) {
    add,
    sub,
    bit_and,
    bit_or,
    bit_xor,
};

pub const GpAluMemOp = struct {
    kind: GpAluMemKind,
    mem: MemOp,
};

/// Payload for fused memory-destination read-modify-write instructions (`gp_rmw_mem`, `gp_rmw_sib`):
/// `[mem] op= imm32` (when `is_imm == true`) or `[mem] op= reg` (last operand when `is_imm == false`).
pub const GpRmwMemOp = struct {
    kind: GpAluMemKind,
    mem: MemOp,
    is_imm: bool = false,
    imm32: i32 = 0,
};

pub const JumpTableMeta = struct {
    min_lo: u64,
    table_len: usize,
};

/// Shared density heuristic deciding whether a `br_table` lowers to a compact 4-byte
/// PC-relative jump table rather than a branch/bitmask chain.
///
/// Gated on distinct non-default target blocks (not raw range span) so 2-target
/// character-class switches stay compact range checks, while dense multi-arm dispatch
/// switches (e.g. JSON/AST/bytecode lexers) get an O(1) indirect jump table.
pub fn shouldUseJumpTable(
    cases: []const BrTableCase,
    succs: []const mach.MEdge,
    default_bb: mach.MBlockId,
    byte_size: u8,
) ?JumpTableMeta {
    if (cases.len < 5) return null;
    switch (byte_size) {
        1, 2, 4, 8 => {},
        else => return null,
    }
    var min_lo: u64 = std.math.maxInt(u64);
    var max_hi: u64 = 0;
    // Since `span < 512` (`table_len <= 512`), 48 distinct targets already guarantees
    // `48 * 12 = 576 >= table_len`, so a fixed stack buffer is exact with zero heap allocs.
    var seen_targets: [48]mach.MBlockId = undefined;
    var distinct_targets: usize = 0;
    for (cases) |c| {
        if (c.lo > c.hi) return null;
        if (c.lo < min_lo) min_lo = c.lo;
        if (c.hi > max_hi) max_hi = c.hi;
        const tgt = succs[c.succ_idx].target;
        if (tgt != default_bb and distinct_targets < seen_targets.len) {
            var found = false;
            for (seen_targets[0..distinct_targets]) |st| {
                if (st == tgt) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                seen_targets[distinct_targets] = tgt;
                distinct_targets += 1;
            }
        }
    }
    if (distinct_targets < 5) return null;
    if (min_lo > std.math.maxInt(i32)) return null;
    const span: u64 = max_hi - min_lo;
    if (span >= 512) return null;
    const table_len: usize = @intCast(span + 1);
    if (distinct_targets * 20 < table_len) return null;
    return .{ .min_lo = min_lo, .table_len = table_len };
}

pub const IselOptions = struct {
    any_error_tracing: bool = false,
    has_lzcnt: bool = false,
    has_bmi: bool = false,
    has_bmi2: bool = false,
    has_popcnt: bool = false,
    has_ssse3: bool = false,
    has_sse4_1: bool = false,
    has_avx: bool = false,
    has_avx2: bool = false,
    has_fma: bool = false,
    needs_stack_probe: bool = false,
    /// Enables direct `[uav_sym + idx*scale + disp]` SIB addressing (non-PIC small-model ELF
    /// only, where `Emit.zig` lowers `.uav` SIB operands to `R_X86_64_32S` disp32 relocations).
    allow_abs_sym_sib: bool = false,
    use_sysv_auto_regs: bool = false,
    /// When `false` (e.g. `-sse2` / `+soft_float` kernel code), `isel` avoids all XMM/YMM/FP
    /// register usage: 16B/32B inline copies/zero-inits lower to GP `movq` chunks, and any
    /// reachable float/vector SSA value rejects cleanly with `error.Unsupported`.
    has_sse2: bool = true,
    /// True iff the target's C calling convention is Microsoft x64 (`.x86_64_win`, used on
    /// both Windows and UEFI), governing synthesized C-ABI helper calls like `call_memmove`.
    c_abi_is_win64: bool = false,
    /// When `true` and `frame_layout.canOmitFramePointer` proves `has_frame == false`,
    /// unlocks `%rbp` as a 6th callee-saved GP register in the selected `TargetDesc`.
    omit_frame_pointer: bool = false,
    /// Enables 1-cycle fused big-endian `movbe` loads/stores (`bswap(load)` / `store(bswap)`).
    has_movbe: bool = false,
    /// True when the CPU supports Fast Short REP MOVSB (`.fsrm`, Zen 3 / Ice Lake+), keeping
    /// non-volatile `.memcpy` as compact 5B `rep movsb` with zero PLT/caller-save spill overhead.
    has_fsrm: bool = false,
};

/// Payload for direct `X86Op.call_nav` machine instructions.
///
/// Why: Bundles the target `Nav` ID alongside optional x86_64 SysV C variadic SSE-register
/// count (`%al`) in one flat 8-byte entry with zero extra side-table allocations.
pub const CallNavOp = struct {
    nav_id: u32,
    sysv_varargs_fp_count: ir.SysVVarArgsFpCount = .none,
};

/// Encodes optional SysV C variadic SSE-register count into `VInst.payload` for
/// `X86Op.call_indirect` (`0` = non-varargs so default payload stays non-varargs;
/// `1..9` = varargs with `payload - 1` SSE register arguments in `xmm0..xmm7`).
pub inline fn encodeCallIndirectVarArgs(fp: ir.SysVVarArgsFpCount) u32 {
    return if (fp.count()) |n| @as(u32, n) + 1 else 0;
}

/// Decodes `X86Op.call_indirect`'s `VInst.payload` back into `ir.SysVVarArgsFpCount`.
pub inline fn decodeCallIndirectVarArgs(payload: u32) ir.SysVVarArgsFpCount {
    if (payload == 0) return .none;
    assert(payload <= 9);
    return ir.SysVVarArgsFpCount.fromCount(@intCast(payload - 1));
}

/// Packs `(mem_idx, varargs_fp_count)` into a single 32-bit `VInst.payload` for
/// `X86Op.call_indirect_mem` / `X86Op.tail_call_indirect_mem` (28-bit `mem_ops` index +
/// 4-bit encoded SysV varargs FP count).
pub inline fn encodeCallIndirectMemPayload(mem_idx: u32, fp: ir.SysVVarArgsFpCount) u32 {
    assert(mem_idx < (@as(u32, 1) << 28));
    return (encodeCallIndirectVarArgs(fp) << 28) | mem_idx;
}

pub inline fn decodeCallIndirectMemPayload(payload: u32) struct { mem_idx: u32, varargs: ir.SysVVarArgsFpCount } {
    return .{
        .mem_idx = payload & ((@as(u32, 1) << 28) - 1),
        .varargs = decodeCallIndirectVarArgs(payload >> 28),
    };
}

/// Payload for direct immediate-to-memory stores (`store_imm`, `store_slot_imm`, `store_sib_imm`):
/// `movb/movw/movl/movq $imm32, [mem]`.
pub const StoreImmOp = struct {
    mem: MemOp,
    imm32: i32,
};

pub const IselResult = struct {
    vfunc: mach.VFunc,
    imms64: std.ArrayListUnmanaged(u64) = .empty,
    mem_ops: std.ArrayListUnmanaged(MemOp) = .empty,
    store_imm_ops: std.ArrayListUnmanaged(StoreImmOp) = .empty,
    vbin_mem_ops: std.ArrayListUnmanaged(VecMemOp) = .empty,
    vload_ext_ops: std.ArrayListUnmanaged(VecLoadExtOp) = .empty,
    gp_alu_mem_ops: std.ArrayListUnmanaged(GpAluMemOp) = .empty,
    gp_rmw_mem_ops: std.ArrayListUnmanaged(GpRmwMemOp) = .empty,
    cmp_ops: std.ArrayListUnmanaged(CmpOp) = .empty,
    cast_ops: std.ArrayListUnmanaged(CastOp) = .empty,
    br_tables: std.ArrayListUnmanaged(BrTableData) = .empty,
    br_table_cases: std.ArrayListUnmanaged(BrTableCase) = .empty,
    call_navs: std.ArrayListUnmanaged(CallNavOp) = .empty,
    sym_navs: std.ArrayListUnmanaged(u32) = .empty,
    has_calls: bool = false,
    outgoing_calls: frame_layout.OutgoingCalls = .none,
    min_call_stack_bytes: u32 = 0,
    has_arg_addr: bool = false,

    pub fn deinit(self: *IselResult, gpa: Allocator) void {
        self.vfunc.deinit(gpa);
        self.imms64.deinit(gpa);
        self.mem_ops.deinit(gpa);
        self.store_imm_ops.deinit(gpa);
        self.vbin_mem_ops.deinit(gpa);
        self.vload_ext_ops.deinit(gpa);
        self.gp_alu_mem_ops.deinit(gpa);
        self.gp_rmw_mem_ops.deinit(gpa);
        self.cmp_ops.deinit(gpa);
        self.cast_ops.deinit(gpa);
        self.br_tables.deinit(gpa);
        self.br_table_cases.deinit(gpa);
        self.call_navs.deinit(gpa);
        self.sym_navs.deinit(gpa);
    }
};

fn scalarRegClass(ty: ScalarType) ?RegClass {
    return switch (ty) {
        .i1, .i8, .i16, .i32, .i64, .ptr => .gp,
        .f32, .f64, .v128, .v256 => .fp,
        .void, .i128 => null,
    };
}

/// Returns true iff `val_id` is an `.i32` SSA value whose x86_64 MIR lowering ALWAYS writes
/// its 32-bit GP destination register via an x86-64 32-bit GP instruction (which architecturally
/// zeros bits `[63:32]`), making a subsequent `zext(i32 -> i64)` a no-op when `dst == src`.
///
/// Why: Hot indexing loops (`base64_encode`, `crc32c_slice8`, `radix_sort_u32`) compute 32-bit
/// shifts/masks (`shrl`/`andl`) and zero-extend to `usize` for table lookup, emitting redundant
/// `movl %r8d, %r8d` instructions when `zext` is lowered blindly.
/// How: Strictly allowlists 32-bit GP ops whose x86_64 lowering unconditionally writes `r32`.
/// Conservatively returns `false` for `.param` (ABI upper 32 bits undefined), `.trunc`,
/// `.bitcast`, `.call*`, `.select`, `.icmp`/`.fcmp`, `.vextract`, and variable-count legacy
/// shifts/rotates (where `cl & 31 == 0` is a no-op that may not write the destination register).
fn isGuaranteedZeroExt32(func: *const Func, val_id: InstId, opts: IselOptions) bool {
    const src = func.instConst(val_id);
    if (src.ty != .i32) return false;
    return switch (src.op) {
        .iconst,
        .load,
        .add,
        .sub,
        .mul,
        .div_u,
        .div_s,
        .rem_u,
        .rem_s,
        .bit_and,
        .bit_or,
        .bit_xor,
        .neg,
        .bit_not,
        .bswap,
        .clz,
        .ctz,
        .popcnt,
        .zext,
        .sext,
        .trunc,
        .vmovemask,
        => true,
        .shl, .shr_u, .shr_s => blk: {
            // `selectInst` lowers constant-count shifts via legacy `shl/shr/sar r32, imm8`
            // even when `has_bmi2 == true`, so `(imm & 31) == 0` is an architectural no-op
            // that leaves bits `[63:32]` dirty; only variable-count shifts use BMI2 `shlx/shrx/sarx`.
            const b = func.instConst(src.data.bin.b);
            if (b.op == .iconst) break :blk (b.data.imm64 & 31) != 0;
            break :blk opts.has_bmi2;
        },
        .rotl, .rotr => blk: {
            const b = func.instConst(src.data.bin.b);
            if (b.op != .iconst) break :blk false;
            break :blk opts.has_bmi2 or (b.data.imm64 & 31) != 0;
        },
        else => false,
    };
}

/// Proves with bounded recursion that a 64-bit integer SSA value already has bits `[63:32]`
/// equal to zero on x86_64, allowing `trunc(i64 -> i32)` to elide `movl r32, r32` when
/// `dst == src` (e.g. `and(x, 0xf)` -> `trunc(i32)` -> `zext(i64)` in `pfree`).
fn isUpper32Zero64(func: *const Func, val_id: InstId, opts: IselOptions, depth: u8) bool {
    const inst = func.instConst(val_id);
    if (inst.ty == .i32) return isGuaranteedZeroExt32(func, val_id, opts);
    if (inst.ty != .i64) return false;
    return switch (inst.op) {
        .iconst => inst.data.imm64 <= std.math.maxInt(u32),
        .zext => blk: {
            const src_ty = func.instConst(inst.data.un.a).ty;
            break :blk src_ty == .i1 or src_ty == .i8 or src_ty == .i16 or src_ty == .i32;
        },
        .clz, .ctz, .popcnt, .vmovemask => true,
        .bit_and => depth > 0 and
            (isUpper32Zero64(func, inst.data.bin.a, opts, depth - 1) or
                isUpper32Zero64(func, inst.data.bin.b, opts, depth - 1)),
        .bit_or, .bit_xor => depth > 0 and
            isUpper32Zero64(func, inst.data.bin.a, opts, depth - 1) and
            isUpper32Zero64(func, inst.data.bin.b, opts, depth - 1),
        .shr_u => blk: {
            const b = func.instConst(inst.data.bin.b);
            break :blk b.op == .iconst and b.data.imm64 >= 32 and b.data.imm64 < 64;
        },
        .select => depth > 0 and
            isUpper32Zero64(func, inst.data.select.t, opts, depth - 1) and
            isUpper32Zero64(func, inst.data.select.f, opts, depth - 1),
        else => false,
    };
}

/// Returns true iff an individual SSA instruction `val_id` of width 1, 2, or 4 bytes is
/// guaranteed to produce a zero-extended 64-bit value in its x86_64 GP register (all bits
/// `[width*8 .. 63]` are zero, preserved across regalloc `movq` `move_reg` and `movzx`/`movl`
/// `load_spill`). Conservative: returns `false` for ABI entry params, narrow ALU ops (`andb`/
/// `addb`/`subb`), and PIC `load_rip` of `i8`/`i16` (which emits unextended `movb`/`movw`).
fn isGuaranteedZeroExt64Single(func: *const Func, val_id: InstId, opts: IselOptions) bool {
    const src = func.instConst(val_id);
    return switch (src.ty) {
        .i32 => isGuaranteedZeroExt32(func, val_id, opts),
        .i8, .i16 => switch (src.op) {
            .load => !isUnextLoadRip(func, src, opts),
            .zext => true,
            .iconst => blk: {
                const max_v: u64 = if (src.ty == .i8) 0xff else 0xffff;
                break :blk src.data.imm64 <= max_v;
            },
            .trunc => blk: {
                // `clz`/`ctz`/`popcnt` on `.i32`/`.i64` always produce an exact value in
                // `[0, 64]` with bits `[63:8]` guaranteed zero; `.trunc` to `i8`/`i16`
                // copies all 64 bits (`movq`) or coalesces away, and narrow `load_spill`
                // reloads with `movzx`, so zero-extension holds across registers and spills.
                const inner = func.instConst(src.data.un.a);
                break :blk (inner.op == .clz or inner.op == .ctz or inner.op == .popcnt) and
                    (inner.ty == .i32 or inner.ty == .i64);
            },
            else => false,
        },
        else => false,
    };
}

/// Cross-block zero-extension proof for `br_table` indices (`i8`/`i16`/`i32`).
/// Extends `isGuaranteedZeroExt64Single` to non-entry block parameters whose every incoming
/// non-self edge passes a value proven zero-extended by `isGuaranteedZeroExt64Single`.
fn isGuaranteedZeroExt64(func: *const Func, cfg: *const cfg_mod.Cfg, val_id: InstId, opts: IselOptions) bool {
    if (isGuaranteedZeroExt64Single(func, val_id, opts)) return true;
    const src = func.instConst(val_id);
    if (src.op != .block_param) return false;
    if (src.ty != .i8 and src.ty != .i16 and src.ty != .i32) return false;
    const bb = src.block;
    if (bb == .none or bb.index() == 0) return false;
    const param_idx = src.data.param_index;
    const preds = cfg.preds(bb);
    if (preds.len == 0) return false;

    var saw_non_self = false;
    for (preds) |p| {
        const ptid = func.blockConst(p).terminator() orelse return false;
        const pterm = func.instConst(ptid);
        switch (pterm.op) {
            .jmp => {
                if (pterm.data.jmp.target != bb) continue;
                const args = func.extraInsts(pterm.data.jmp.args);
                if (param_idx >= args.len) return false;
                const arg = args[param_idx];
                if (arg != val_id) {
                    if (!isGuaranteedZeroExt64Single(func, arg, opts)) return false;
                    saw_non_self = true;
                }
            },
            .br_if => {
                const br = func.getBrIf(pterm.data.br_if.payload);
                const edges = [2]struct { tgt: BlockId, args: ir.ExtraRange }{
                    .{ .tgt = br.then_bb, .args = br.then_args },
                    .{ .tgt = br.else_bb, .args = br.else_args },
                };
                for (edges) |e| {
                    if (e.tgt != bb) continue;
                    const args = func.extraInsts(e.args);
                    if (param_idx >= args.len) return false;
                    const arg = args[param_idx];
                    if (arg != val_id) {
                        if (!isGuaranteedZeroExt64Single(func, arg, opts)) return false;
                        saw_non_self = true;
                    }
                }
            },
            .br_table => {
                const view = func.getBrTable(pterm.data.br_table.payload);
                if (view.default_bb == bb) {
                    const args = func.extraInsts(view.default_args);
                    if (param_idx >= args.len) return false;
                    const arg = args[param_idx];
                    if (arg != val_id) {
                        if (!isGuaranteedZeroExt64Single(func, arg, opts)) return false;
                        saw_non_self = true;
                    }
                }
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    if (c.target != bb) continue;
                    const args = func.extraInsts(c.args);
                    if (param_idx >= args.len) return false;
                    const arg = args[param_idx];
                    if (arg != val_id) {
                        if (!isGuaranteedZeroExt64Single(func, arg, opts)) return false;
                        saw_non_self = true;
                    }
                }
            },
            else => return false,
        }
    }
    return saw_non_self;
}

fn scalarByteSize(ty: ScalarType) ?u8 {
    return switch (ty) {
        .i1, .i8 => 1,
        .i16 => 2,
        .i32, .f32 => 4,
        .i64, .ptr, .f64 => 8,
        .v128 => 16,
        .v256 => 32,
        .void, .i128 => null,
    };
}

const AsciiMovemaskMatch = struct {
    vec_id: InstId,
    /// `.eq` tests `[v]pmovmskb(vec) == 0` (all bytes `< 128`); `.ne` tests `!= 0` (any byte `>= 128`).
    cond: ICmpCond,
};

/// Matches an unsigned byte-range `icmp` comparing `vreduce .umax .i8 v` against the ASCII
/// sign-bit boundary (`< 128`, `<= 127`, `>= 128`, `> 127`, or commuted forms), lowering to
/// a single `[v]pmovmskb` + zero test instead of a horizontal max reduction.
fn matchAsciiVreduceCmp(func: *const Func, ci: *const ir.Inst, opts: IselOptions) ?AsciiMovemaskMatch {
    if (ci.op != .icmp) return null;
    const a = ci.data.icmp.a;
    const b = ci.data.icmp.b;
    const a_inst = func.instConst(a);
    const b_inst = func.instConst(b);

    var eff_cond = ci.data.icmp.cond;
    const vred_inst: *const ir.Inst = if (a_inst.op == .vreduce)
        a_inst
    else if (b_inst.op == .vreduce) blk: {
        eff_cond = eff_cond.swap();
        break :blk b_inst;
    } else return null;
    const c_id: InstId = if (a_inst.op == .vreduce) b else a;
    const c_inst = func.instConst(c_id);
    if (c_inst.op != .iconst or c_inst.ty != .i8) return null;

    const vr = vred_inst.data.vred;
    if (vr.op != .umax or vr.elem != .i8) return null;
    const vec_ty = func.instConst(vr.a).ty;
    if (vec_ty == .v256 and !opts.has_avx2) return null;
    if (vec_ty != .v128 and vec_ty != .v256) return null;

    const imm = c_inst.data.imm64;
    const out_cond: ICmpCond = switch (eff_cond) {
        .ult => if (imm == 128) .eq else return null,
        .ule => if (imm == 127) .eq else return null,
        .uge => if (imm == 128) .ne else return null,
        .ugt => if (imm == 127) .ne else return null,
        else => return null,
    };
    return .{ .vec_id = vr.a, .cond = out_cond };
}

fn isVbinSupported(op: ir.VecBinOp, elem: ir.VecElem, ty: ScalarType, opts: IselOptions) bool {
    if (ty == .v256 and !opts.has_avx2) return false;
    return switch (elem) {
        .f32, .f64 => switch (op) {
            .add, .sub, .mul => true,
            else => false,
        },
        .i8 => switch (op) {
            .add, .sub, .bit_and, .bit_or, .bit_xor, .umin, .umax => true,
            .smin, .smax => ty == .v256 or opts.has_avx or opts.has_sse4_1,
            .mul => false,
        },
        .i16 => switch (op) {
            .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .smin, .smax => true,
            .umin, .umax => ty == .v256 or opts.has_avx or opts.has_sse4_1,
        },
        .i32 => switch (op) {
            .add, .sub, .bit_and, .bit_or, .bit_xor => true,
            .mul, .smin, .smax, .umin, .umax => ty == .v256 or opts.has_avx or opts.has_sse4_1,
        },
        .i64 => switch (op) {
            .add, .sub, .bit_and, .bit_or, .bit_xor => true,
            .mul, .smin, .smax, .umin, .umax => false,
        },
    };
}

fn fitsI32(val: u64, byte_size: u8) ?i32 {
    switch (byte_size) {
        1 => return @as(i8, @bitCast(@as(u8, @truncate(val)))),
        2 => return @as(i16, @bitCast(@as(u16, @truncate(val)))),
        4 => return @as(i32, @bitCast(@as(u32, @truncate(val)))),
        8 => {
            const s: i64 = @bitCast(val);
            if (s >= std.math.minInt(i32) and s <= std.math.maxInt(i32)) {
                return @intCast(s);
            }
            return null;
        },
        else => return null,
    }
}

pub fn select(
    gpa: Allocator,
    func: *const Func,
    cfg: *const cfg_mod.Cfg,
    opts: IselOptions,
) IselError!IselResult {
    if (func.target.ptr_bits != 64 or func.target.endian != .little) return error.Unsupported;
    if (func.blocks.items.len == 0) return error.Unsupported;
    if (func.gpu_shared_slots.items.len > 0) return error.Unsupported;

    // Validate live stack slots fit the rbp-relative 16B-aligned frame model.
    // Both POSIX and Windows support up to 256 KiB frames (Windows prologues emit stack probes).
    // Note: non-escaping 32B vector slots promoted by `mem2reg` have `size == 0` and are skipped;
    // any surviving >16B-aligned slot falls back to `CodeGen` so `*align(32)` addresses stay exact.
    const max_slot_frame: u64 = 262144;
    var total_slot_bytes: u64 = 0;
    for (func.slots.items) |slot| {
        if (slot.size == 0) continue;
        if (slot.alignment > 16 or slot.size > max_slot_frame) return error.Unsupported;
        const al: u64 = @max(slot.alignment, 1);
        total_slot_bytes = std.mem.alignForward(u64, total_slot_bytes + slot.size, al);
        if (total_slot_bytes > max_slot_frame) return error.Unsupported;
    }

    // Validate return types for `.auto` ABI.
    if (func.ret_types.items.len > 2) return error.Unsupported;
    if (func.ret_types.items.len == 2) {
        if (func.ret_types.items[0] != .ptr or func.ret_types.items[1] != .i64) return error.Unsupported;
    } else if (func.ret_types.items.len == 1) {
        if (scalarRegClass(func.ret_types.items[0]) == null) return error.Unsupported;
    }

    // Kernel GP-only mode (`-sse2` / `+soft_float`): reject any reachable float/vector IR
    // cleanly so downstream regalloc/emit_mir never touch XMM/YMM/x87 state.
    if (!opts.has_sse2) {
        for (func.ret_types.items) |rt| {
            if (rt.isFloat() or rt.isVector()) return error.Unsupported;
        }
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| {
                const pty = func.instConst(pid).ty;
                if (pty.isFloat() or pty.isVector()) return error.Unsupported;
            }
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                if (inst.ty.isFloat() or inst.ty.isVector()) return error.Unsupported;
                const FpChecker = struct {
                    f: *const Func,
                    fn visit(c: *@This(), ref: InstId) error{Unsupported}!void {
                        const rty = c.f.instConst(ref).ty;
                        if (rty.isFloat() or rty.isVector()) return error.Unsupported;
                    }
                };
                var chk: FpChecker = .{ .f = func };
                try func.forEachOperand(inst, &chk, error{Unsupported}, FpChecker.visit);
            }
        }
    }

    const allow_rbp = @import("frame_layout.zig").canOmitFramePointer(func, opts.omit_frame_pointer, opts.needs_stack_probe);
    const target_desc = switch (func.abi_cc) {
        .sysv => if (allow_rbp) xtarget.sysv_target_desc_omit_fp else xtarget.sysv_target_desc,
        .win64 => if (allow_rbp) xtarget.win64_target_desc_omit_fp else xtarget.win64_target_desc,
        .auto => if (opts.use_sysv_auto_regs)
            (if (opts.any_error_tracing)
                (if (allow_rbp) xtarget.auto_target_desc_kernel_err_trace_omit_fp else xtarget.auto_target_desc_kernel_err_trace)
            else
                (if (allow_rbp) xtarget.auto_target_desc_kernel_omit_fp else xtarget.auto_target_desc_kernel))
        else if (opts.any_error_tracing)
            (if (allow_rbp) xtarget.auto_target_desc_err_trace_omit_fp else xtarget.auto_target_desc_err_trace)
        else
            (if (allow_rbp) xtarget.auto_target_desc_omit_fp else xtarget.auto_target_desc),
        .aapcs64 => return error.Unsupported,
    };

    var out: IselResult = .{
        .vfunc = mach.VFunc.init(func.name, target_desc),
    };
    errdefer out.deinit(gpa);

    const num_insts = func.insts.items.len;
    const num_blocks = func.blocks.items.len;

    // Count reachable uses of each SSA value for single-use and multi-use cmp-br fusion.
    const use_counts = try gpa.alloc(u32, num_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);
    const cmp_fusible_uses = try gpa.alloc(u32, num_insts);
    defer gpa.free(cmp_fusible_uses);
    @memset(cmp_fusible_uses, 0);

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            const UseCounter = struct {
                counts: []u32,
                fn visit(c: *@This(), ref: InstId) error{}!void {
                    c.counts[ref.index()] +|= 1;
                }
            };
            var c: UseCounter = .{ .counts = use_counts };
            func.forEachOperand(inst, &c, error{}, UseCounter.visit) catch unreachable;
            if (inst.op == .br_if) {
                cmp_fusible_uses[inst.data.br_if.cond.index()] +|= 1;
            } else if (inst.op == .select and scalarRegClass(inst.ty) == .gp) {
                cmp_fusible_uses[inst.data.select.cond.index()] +|= 1;
            }
        }
    }

    // Create 1:1 MBlocks matching ir.Func BlockIds.
    for (0..num_blocks) |bi| {
        const mb = try out.vfunc.addBlock(gpa);
        assert(mb.index() == bi);
        const mb_ptr = out.vfunc.block(mb);
        mb_ptr.loop_depth = @intCast(@min(cfg.loop_depth[bi], std.math.maxInt(u16)));
        if (func.blockConst(BlockId.fromIndex(@intCast(bi))).terminator()) |tid| {
            const top = func.instConst(tid).op;
            if (top == .trap or top == .unreach) {
                mb_ptr.is_cold = true;
            }
        }
    }

    // Map each SSA InstId -> VReg.
    const inst_vreg = try gpa.alloc(VReg, num_insts);
    defer gpa.free(inst_vreg);
    @memset(inst_vreg, .none);

    // Pre-allocate VRegs for all block parameters:
    // - bb0 params are mapped to fixed `.auto`, `.x86_64_sysv`, or `.x86_64_win` entry ABI regs.
    // - bb1..bbN params become MBlock params.
    const param_gprs: []const mach.PhysReg = switch (func.abi_cc) {
        .sysv => &xtarget.sysv_int_param_regs,
        .win64 => &xtarget.win64_int_param_regs,
        .auto => if (opts.use_sysv_auto_regs)
            (if (opts.any_error_tracing) xtarget.auto_int_param_regs_kernel[0..7] else &xtarget.auto_int_param_regs_kernel)
        else if (opts.any_error_tracing)
            xtarget.auto_int_param_regs[0..7]
        else
            &xtarget.auto_int_param_regs,
        .aapcs64 => unreachable,
    };
    const max_gp_params: usize = param_gprs.len;
    {
        const entry_blk = func.blockConst(BlockId.fromIndex(0));
        var entry_ops: std.ArrayListUnmanaged(Operand) = .empty;
        defer entry_ops.deinit(gpa);

        var gp_i: usize = 0;
        var fp_i: usize = 0;
        var win64_pos: usize = 0;
        for (entry_blk.params.items) |pid| {
            const pty = func.instConst(pid).ty;
            if (pty == .v256 and !opts.has_avx2) return error.Unsupported;
            const rc = scalarRegClass(pty) orelse return error.Unsupported;
            const bs = scalarByteSize(pty) orelse return error.Unsupported;
            const preg = if (func.abi_cc == .win64) blk: {
                if (win64_pos >= 4) return error.Unsupported;
                const r = switch (rc) {
                    .gp => xtarget.win64_int_param_regs[win64_pos],
                    .fp => xtarget.win64_fp_param_regs[win64_pos],
                };
                win64_pos += 1;
                break :blk r;
            } else switch (rc) {
                .gp => blk: {
                    if (gp_i >= max_gp_params) return error.Unsupported;
                    const r = param_gprs[gp_i];
                    gp_i += 1;
                    break :blk r;
                },
                .fp => blk: {
                    if (fp_i >= xtarget.auto_sse_param_regs.len) return error.Unsupported;
                    const r = xtarget.auto_sse_param_regs[fp_i];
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
            _ = try out.vfunc.appendInst(gpa, MBlockId.fromIndex(0), @backingInt(X86Op.entry_args), entry_ops.items, .{});
        }
    }

    for (1..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const mb = MBlockId.fromIndex(@intCast(bi));
        for (blk.params.items) |pid| {
            const pty = func.instConst(pid).ty;
            if (pty == .v256 and !opts.has_avx2) return error.Unsupported;
            const rc = scalarRegClass(pty) orelse return error.Unsupported;
            const bs = scalarByteSize(pty) orelse return error.Unsupported;
            const vr = try out.vfunc.addBlockParam(gpa, mb, rc, bs);
            inst_vreg[pid.index()] = vr;
        }
    }

    // Track fused compare instructions and fused zext(load) so they aren't emitted twice.
    const fused_cmp = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_cmp);
    @memset(fused_cmp, false);

    const fused_zext_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_zext_load);
    @memset(fused_zext_load, false);
    const fused_cmp_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_cmp_load);
    @memset(fused_cmp_load, false);
    const fused_cmp_ext = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_cmp_ext);
    @memset(fused_cmp_ext, false);
    const br_if_mem_imm = try gpa.alloc(BrIfMemImm, num_insts);
    defer gpa.free(br_if_mem_imm);
    @memset(br_if_mem_imm, .{});

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items, 0..) |iid, ii| {
            const inst = func.instConst(iid);
            if (inst.op == .stack_addr and func.slots.items[inst.data.slot_off.slot.index()].alignment > 16) {
                return error.Unsupported;
            }
            if ((inst.op == .zext or inst.op == .sext) and ii > 0) {
                const src_id = inst.data.un.a;
                if (blk.insts.items[ii - 1] == src_id and use_counts[src_id.index()] == 1) {
                    const src_inst = func.instConst(src_id);
                    const src_ok = src_inst.op == .load and (src_inst.ty == .i8 or src_inst.ty == .i16 or src_inst.ty == .i32);
                    const dst_ok = if (inst.op == .sext)
                        (inst.ty == .i32 or inst.ty == .i64) and (scalarByteSize(src_inst.ty) orelse 8) < (scalarByteSize(inst.ty) orelse 0)
                    else
                        true;
                    if (src_ok and dst_ok and !isUnextLoadRip(func, src_inst, opts)) {
                        const is_pic_sym = inst.op == .sext and !opts.allow_abs_sym_sib and
                            matchDirectSymLoad(func, src_inst.data.load.ptr, src_inst.data.load.off, scalarByteSize(src_inst.ty) orelse 8, false) != null;
                        if (!is_pic_sym) {
                            fused_zext_load[src_id.index()] = true;
                        }
                    }
                }
            }
            if (inst.op == .icmp and use_counts[iid.index()] > 1 and
                cmp_fusible_uses[iid.index()] == use_counts[iid.index()])
            {
                // Multi-use GP `icmp` consumed exclusively by `br_if`/`select`:
                // rematerializing `cmp; jcc`/`cmovcc` at each use eliminates `setcc`, `test`,
                // and the materialized `i1` live range.
                // - `icmp(reg, imm32)` always has `<= 0` net GP register pressure.
                // - `icmp(reg, reg)` is fused when at least one operand is already used
                //   elsewhere (`use_counts > 1`, e.g. `pos < len` in loops) so we never
                //   replace 1 `i1` flag with 2 otherwise-dead GP registers across blocks.
                // Exclude `matchAsciiVreduceCmp` so `vpmovmskb` is never duplicated.
                const lhs_ty = func.instConst(inst.data.icmp.a).ty;
                if (scalarRegClass(lhs_ty) == .gp and matchAsciiVreduceCmp(func, inst, opts) == null) {
                    if (scalarByteSize(lhs_ty)) |bs| {
                        const has_imm = constI32Func(func, inst.data.icmp.b, bs) != null or
                            constI32Func(func, inst.data.icmp.a, bs) != null;
                        const shared_op = use_counts[inst.data.icmp.a.index()] > 1 or
                            use_counts[inst.data.icmp.b.index()] > 1;
                        if (has_imm or shared_op) {
                            fused_cmp[iid.index()] = true;
                        }
                    }
                }
            }
            if (inst.op == .select and scalarRegClass(inst.ty) == .gp) {
                const cond_id = inst.data.select.cond;
                const cond_inst = func.instConst(cond_id);
                if (cond_inst.op == .icmp and cond_inst.block == bid and use_counts[cond_id.index()] == 1) {
                    const lhs_ty = func.instConst(cond_inst.data.icmp.a).ty;
                    if (scalarByteSize(lhs_ty) != null) {
                        fused_cmp[cond_id.index()] = true;
                    }
                }
            }
        }
        if (blk.insts.items.len > 0) {
            const term_id = blk.insts.items[blk.insts.items.len - 1];
            const term = func.instConst(term_id);
            if (term.op == .br_if) {
                const cond_id = term.data.br_if.cond;
                const cond_inst = func.instConst(cond_id);
                if (cond_inst.block == bid and use_counts[cond_id.index()] == 1 and
                    (cond_inst.op == .icmp or cond_inst.op == .fcmp))
                {
                    fused_cmp[cond_id.index()] = true;
                    if (cond_inst.op == .icmp) {
                        const lhs_ty = func.instConst(cond_inst.data.icmp.a).ty;
                        if (lhs_ty != .i1 and scalarRegClass(lhs_ty) == .gp) {
                            if (scalarByteSize(lhs_ty)) |bs| {
                                // Rank 5: fused `br_if(icmp(load [mem] | zext/sext(load [mem]), iconst))`
                                // -> single `cmp $imm, [mem]; jcc` (never using static `.uav`/`.nav` SIB
                                // because trailing immediates would shift the disp32 relocation offset!).
                                if (matchBrIfMemImmCandidate(func, cond_inst, bid, use_counts)) |cand| {
                                    if (isBarrierFreeBetween(func, blk.insts.items, cand.ld, blk.insts.items.len - 1)) {
                                        fused_zext_load[cand.ld.index()] = false;
                                        fused_cmp_load[cand.ld.index()] = true;
                                        if (cand.ext != .none) fused_cmp_ext[cand.ext.index()] = true;
                                        br_if_mem_imm[cond_id.index()] = cand;
                                    }
                                } else if (matchBrIfTestMemImmCandidate(func, cond_inst, bid, use_counts)) |cand| {
                                    if (isBarrierFreeBetween(func, blk.insts.items, cand.ld, blk.insts.items.len - 1)) {
                                        fused_zext_load[cand.ld.index()] = false;
                                        fused_cmp_load[cand.ld.index()] = true;
                                        if (cand.ext != .none) fused_cmp_ext[cand.ext.index()] = true;
                                        if (cand.bit_and != .none) fused_cmp_ext[cand.bit_and.index()] = true;
                                        br_if_mem_imm[cond_id.index()] = cand;
                                    }
                                } else if (constI32Func(func, cond_inst.data.icmp.b, bs) == null and
                                    constI32Func(func, cond_inst.data.icmp.a, bs) == null)
                                {
                                    const cands = [2]InstId{ cond_inst.data.icmp.b, cond_inst.data.icmp.a };
                                    for (cands) |cand_id| {
                                        const ci_ld = func.instConst(cand_id);
                                        if (ci_ld.op != .load or ci_ld.block != bid or use_counts[cand_id.index()] != 1) continue;
                                        if (fused_zext_load[cand_id.index()] or ci_ld.ty != lhs_ty) continue;
                                        if (ci_ld.data.load.flags.is_volatile or ci_ld.data.load.flags.is_atomic) continue;
                                        if (matchMemAddr(func, ci_ld.data.load.ptr, ci_ld.data.load.off, use_counts) == .stack) continue;
                                        if (isBarrierFreeBetween(func, blk.insts.items, cand_id, blk.insts.items.len - 1)) {
                                            fused_cmp_load[cand_id.index()] = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if (cond_inst.block == bid and use_counts[cond_id.index()] == 1) {
                    // Wave F4.2: Direct boolean memory test `br_if(load.i1 [mem])` -> `cmpb $0, [mem]; jne/je`
                    // (e.g. PostgreSQL `MemoryContextReset`'s `if (!context->isReset)`), and bit-0 test
                    // `br_if(trunc(load.{i8,i16,i32,i64} [mem], .i1))` -> `testb $1, [mem]; jne/je`.
                    // Guarded identically to `matchBrIfMemImmCandidate` (single-use, same block,
                    // non-volatile/non-atomic, zero barriers between load and `br_if`).
                    if (cond_inst.op == .load and cond_inst.ty == .i1 and
                        !cond_inst.data.load.flags.is_volatile and !cond_inst.data.load.flags.is_atomic and
                        isBarrierFreeBetween(func, blk.insts.items, cond_id, blk.insts.items.len - 1))
                    {
                        fused_cmp[cond_id.index()] = true;
                        fused_zext_load[cond_id.index()] = false;
                        fused_cmp_load[cond_id.index()] = true;
                        br_if_mem_imm[cond_id.index()] = .{
                            .ld = cond_id,
                            .cond = .ne,
                            .byte_size = 1,
                            .imm32 = 0,
                        };
                    } else if (cond_inst.op == .trunc and cond_inst.ty == .i1 and func.target.endian == .little) {
                        const ld_id = cond_inst.data.un.a;
                        const ld = func.instConst(ld_id);
                        if (ld.op == .load and ld.block == bid and use_counts[ld_id.index()] == 1 and
                            (ld.ty == .i8 or ld.ty == .i16 or ld.ty == .i32 or ld.ty == .i64) and
                            !ld.data.load.flags.is_volatile and !ld.data.load.flags.is_atomic and
                            isBarrierFreeBetween(func, blk.insts.items, ld_id, blk.insts.items.len - 1))
                        {
                            fused_cmp[cond_id.index()] = true;
                            fused_zext_load[ld_id.index()] = false;
                            fused_cmp_load[ld_id.index()] = true;
                            br_if_mem_imm[cond_id.index()] = .{
                                .ld = ld_id,
                                .is_bit_test = true,
                                .cond = .ne,
                                .byte_size = 1,
                                .imm32 = 1,
                            };
                        }
                    }
                }
            }
        }
    }

    // Fuse `call_indirect(load(addr), ...)` -> `call_indirect_mem` / `tail_call_indirect_mem`.
    const call_mem_ld = try gpa.alloc(InstId, num_insts);
    defer gpa.free(call_mem_ld);
    @memset(call_mem_ld, .none);
    {
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            const insts = blk.insts.items;
            for (insts, 0..) |iid, ci| {
                const inst = func.instConst(iid);
                if (inst.op != .call_indirect) continue;
                const raw_args = func.extraInsts(inst.data.call.args);
                if (raw_args.len == 0) continue;
                const ld_id = raw_args[0];
                const ld = func.instConst(ld_id);
                if (ld.op != .load or ld.block != bid or use_counts[ld_id.index()] != 1) continue;
                if (ld.ty != .ptr and ld.ty != .i64) continue;
                if (ld.data.load.flags.is_volatile or ld.data.load.flags.is_atomic) continue;
                if (fused_zext_load[ld_id.index()] or fused_cmp_load[ld_id.index()]) continue;
                if (!isBarrierFreeBetween(func, insts, ld_id, ci)) continue;
                const addr = matchMemAddr(func, ld.data.load.ptr, ld.data.load.off, use_counts);
                const is_sib = switch (addr) {
                    .reg, .reg_disp => false,
                    .sib => |s| blk_sib: {
                        if (s.base == s.index) continue;
                        break :blk_sib true;
                    },
                    .stack, .stack_sib => continue,
                };
                const sysv_varargs = inst.data.call.sysv_varargs_fp_count;
                const is_tail_pos = (!opts.any_error_tracing and !func.a64_sret and func.call_stack_bytes == 0) and ci + 2 == insts.len;
                // Forbid `tail_call_indirect_mem` when the function has any stack slots so a
                // pointer derived from a local slot (e.g. `select(&slotA, &slotB)`) cannot be
                // dereferenced after the epilogue pops the frame. Pure dispatchers (`pfree`,
                // `repalloc_extended`) have `slots.len == 0` and still fuse to `jmp *mem`.
                if (is_tail_pos and func.slots.items.len > 0) continue;
                const is_sysv_call = inst.data.call.cc == @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
                if (sysv_varargs != .none) continue;
                if (is_tail_pos) {
                    // Check exact caller-saved register budget for `tail_call_indirect_mem`:
                    // SysV non-varargs has `rax, r11` (2); `.auto` needs 1 or 2 unused caller-saved int param regs.
                    if (!is_sysv_call) {
                        const call_int_regs: []const mach.PhysReg = if (opts.use_sysv_auto_regs)
                            &xtarget.auto_int_param_regs_kernel
                        else
                            &xtarget.auto_int_param_regs;
                        var gp_i: usize = 0;
                        for (raw_args[1..]) |a| {
                            if (scalarRegClass(func.instConst(a).ty) == .gp) gp_i += 1;
                        }
                        const need: usize = if (is_sib) 2 else 1;
                        if (gp_i + need > call_int_regs.len) continue;
                    }
                }
                fused_cmp_load[ld_id.index()] = true;
                call_mem_ld[iid.index()] = ld_id;
            }
        }
    }

    // AVX2 `vbin(reg, load256)` memory-operand fusion (VEX 256-bit loads do NOT require alignment!).
    const fused_vbin_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_vbin_load);
    @memset(fused_vbin_load, false);
    const vbin_fused_mem = try gpa.alloc(InstId, num_insts);
    defer gpa.free(vbin_fused_mem);
    @memset(vbin_fused_mem, .none);

    if (opts.has_avx2) {
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            const insts = blk.insts.items;
            for (insts, 0..) |iid, cur_pos| {
                const inst = func.instConst(iid);
                if (inst.op != .vbin or inst.ty != .v256) continue;
                const vb = inst.data.vbin;
                if (!isVbinSupported(vb.op, vb.elem, .v256, opts)) continue;
                const is_comm = vb.op != .sub;
                const cands: [2]InstId = if (is_comm) .{ vb.b, vb.a } else .{ vb.b, .none };
                for (cands) |cand_id| {
                    if (cand_id == .none) continue;
                    const ci_ld = func.instConst(cand_id);
                    if (ci_ld.op != .load or ci_ld.ty != .v256 or ci_ld.block != bid) continue;
                    if (use_counts[cand_id.index()] != 1) continue;
                    if (ci_ld.data.load.flags.is_volatile or ci_ld.data.load.flags.is_atomic) continue;
                    if (fused_zext_load[cand_id.index()] or fused_cmp_load[cand_id.index()] or fused_vbin_load[cand_id.index()]) continue;
                    if (matchMemAddr(func, ci_ld.data.load.ptr, ci_ld.data.load.off, use_counts) == .stack) continue;
                    var cand_pos: ?usize = null;
                    for (insts[0..cur_pos], 0..) |bi_id, bi_idx| {
                        if (bi_id == cand_id) {
                            cand_pos = bi_idx;
                            break;
                        }
                    }
                    if (cand_pos) |pos| {
                        var safe = true;
                        for (insts[pos + 1 .. cur_pos]) |mid_id| {
                            const mid = func.instConst(mid_id);
                            switch (mid.op) {
                                .store, .memcpy, .memmove, .memset, .call, .call_indirect, .call_ret2, .div_u, .div_s, .rem_u, .rem_s, .float_to_int_s, .float_to_int_u, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context, .trap, .unreach => {
                                    safe = false;
                                    break;
                                },
                                .load => {
                                    if (mid.data.load.flags.is_volatile or mid.data.load.flags.is_atomic) {
                                        safe = false;
                                        break;
                                    }
                                },
                                .vload_ext => {
                                    if (mid.data.vload_ext.flags.is_volatile or mid.data.vload_ext.flags.is_atomic) {
                                        safe = false;
                                        break;
                                    }
                                },
                                else => {},
                            }
                        }
                        if (safe) {
                            fused_vbin_load[cand_id.index()] = true;
                            vbin_fused_mem[iid.index()] = cand_id;
                            break;
                        }
                    }
                }
            }
        }
    }

    // GP memory-destination RMW fusion: `ld = load [addr]; op = alu(ld, rhs); store [addr], op`
    // (same block, single-use `ld` & `op`, non-volatile/non-atomic, exact same `(ptr, off)`,
    // and zero intervening stores/calls/barriers/traps) -> single `add/sub/and/or/xor [mem], imm/reg`.
    // Runs BEFORE `gp_alu_fused_mem` so histogram loops (`counts[b] += 1`) fuse all 3 ops into 1!
    const fused_rmw_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_rmw_load);
    @memset(fused_rmw_load, false);
    const fused_rmw_alu = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_rmw_alu);
    @memset(fused_rmw_alu, false);
    const rmw_store_match = try gpa.alloc(RmwStoreInfo, num_insts);
    defer gpa.free(rmw_store_match);
    @memset(rmw_store_match, .{});

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        const insts = blk.insts.items;
        for (insts, 0..) |st_id, st_pos| {
            const st_inst = func.instConst(st_id);
            if (st_inst.op != .store) continue;
            if (st_inst.data.store.flags.is_volatile or st_inst.data.store.flags.is_atomic) continue;
            const alu_id = st_inst.data.store.val;
            const alu_inst = func.instConst(alu_id);
            if (alu_inst.block != bid or use_counts[alu_id.index()] != 1) continue;
            if (alu_inst.ty != .i32 and alu_inst.ty != .i64) continue;
            const is_comm = switch (alu_inst.op) {
                .add, .bit_and, .bit_or, .bit_xor => true,
                .sub => false,
                else => continue,
            };
            const cands: [2]struct { ld: InstId, rhs: InstId } = if (is_comm) .{
                .{ .ld = alu_inst.data.bin.a, .rhs = alu_inst.data.bin.b },
                .{ .ld = alu_inst.data.bin.b, .rhs = alu_inst.data.bin.a },
            } else .{
                .{ .ld = alu_inst.data.bin.a, .rhs = alu_inst.data.bin.b },
                .{ .ld = .none, .rhs = .none },
            };
            for (cands) |cand| {
                if (cand.ld == .none) continue;
                const ld_inst = func.instConst(cand.ld);
                if (ld_inst.op != .load or ld_inst.ty != alu_inst.ty or ld_inst.block != bid) continue;
                if (use_counts[cand.ld.index()] != 1) continue;
                if (ld_inst.data.load.flags.is_volatile or ld_inst.data.load.flags.is_atomic) continue;
                if (ld_inst.data.load.ptr != st_inst.data.store.ptr or ld_inst.data.load.off != st_inst.data.store.off) continue;
                if (fused_zext_load[cand.ld.index()] or fused_cmp_load[cand.ld.index()] or
                    fused_vbin_load[cand.ld.index()] or fused_rmw_load[cand.ld.index()]) continue;

                var ld_pos_opt: ?usize = null;
                for (insts[0..st_pos], 0..) |bi_id, bi_idx| {
                    if (bi_id == cand.ld) {
                        ld_pos_opt = bi_idx;
                        break;
                    }
                }
                const ld_pos = ld_pos_opt orelse continue;
                var safe = true;
                for (insts[ld_pos + 1 .. st_pos]) |mid_id| {
                    const mid = func.instConst(mid_id);
                    switch (mid.op) {
                        .store, .memcpy, .memmove, .memset, .call, .call_indirect, .call_ret2, .div_u, .div_s, .rem_u, .rem_s, .float_to_int_s, .float_to_int_u, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context, .trap, .unreach => {
                            safe = false;
                            break;
                        },
                        .load => if (mid.data.load.flags.is_volatile or mid.data.load.flags.is_atomic) {
                            safe = false;
                            break;
                        },
                        .vload_ext => if (mid.data.vload_ext.flags.is_volatile or mid.data.vload_ext.flags.is_atomic) {
                            safe = false;
                            break;
                        },
                        else => {},
                    }
                }
                if (safe) {
                    fused_rmw_load[cand.ld.index()] = true;
                    fused_rmw_alu[alu_id.index()] = true;
                    rmw_store_match[st_id.index()] = .{
                        .ld = cand.ld,
                        .alu = alu_id,
                        .rhs = cand.rhs,
                    };
                    break;
                }
            }
        }
    }

    // GP `alu(reg, load32/64)` memory-operand fusion (`add`/`sub`/`and`/`or`/`xor`
    // directly against `[base + idx*scale + disp]`, `[base + disp]`, or `[rbp - slot + disp]`).
    const fused_gp_alu_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_gp_alu_load);
    @memset(fused_gp_alu_load, false);
    const gp_alu_fused_mem = try gpa.alloc(InstId, num_insts);
    defer gpa.free(gp_alu_fused_mem);
    @memset(gp_alu_fused_mem, .none);

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        const insts = blk.insts.items;
        for (insts, 0..) |iid, cur_pos| {
            if (fused_rmw_alu[iid.index()]) continue;
            const inst = func.instConst(iid);
            if (inst.ty != .i32 and inst.ty != .i64) continue;
            const is_comm = switch (inst.op) {
                .add, .bit_and, .bit_or, .bit_xor => true,
                .sub => false,
                else => continue,
            };
            // Let BMI1 `blsr`/`blsi`/`blsmsk`, `andn`, and BMI2 `bzhi` handle bit-manipulation idioms
            // rather than fusing a load into `and`/`xor`.
            if (matchBmi1Bls(func, inst, opts) != null or matchAndn(func, inst, opts) != null or matchBzhi(func, inst, opts, use_counts) != null) continue;
            const bs = scalarByteSize(inst.ty) orelse continue;
            // If either operand already folds as an immediate, keep immediate encoding
            // (so `add(1, single_use_load)` never gets fused before `matchIndexDelta` peels it).
            if (constI32Func(func, inst.data.bin.b, bs) != null or
                (is_comm and constI32Func(func, inst.data.bin.a, bs) != null)) continue;
            const cands: [2]InstId = if (is_comm) .{ inst.data.bin.b, inst.data.bin.a } else .{ inst.data.bin.b, .none };
            for (cands) |cand_id| {
                if (cand_id == .none) continue;
                const ci_ld = func.instConst(cand_id);
                if (ci_ld.op != .load or ci_ld.ty != inst.ty or ci_ld.block != bid) continue;
                if (use_counts[cand_id.index()] != 1) continue;
                if (ci_ld.data.load.flags.is_volatile or ci_ld.data.load.flags.is_atomic) continue;
                if (fused_zext_load[cand_id.index()] or fused_cmp_load[cand_id.index()] or
                    fused_vbin_load[cand_id.index()] or fused_gp_alu_load[cand_id.index()] or
                    fused_rmw_load[cand_id.index()]) continue;
                var cand_pos: ?usize = null;
                for (insts[0..cur_pos], 0..) |bi_id, bi_idx| {
                    if (bi_id == cand_id) {
                        cand_pos = bi_idx;
                        break;
                    }
                }
                if (cand_pos) |pos| {
                    var safe = true;
                    for (insts[pos + 1 .. cur_pos]) |mid_id| {
                        const mid = func.instConst(mid_id);
                        switch (mid.op) {
                            .store, .memcpy, .memmove, .memset, .call, .call_indirect, .call_ret2, .div_u, .div_s, .rem_u, .rem_s, .float_to_int_s, .float_to_int_u, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context, .trap, .unreach => {
                                safe = false;
                                break;
                            },
                            .load => {
                                if (mid.data.load.flags.is_volatile or mid.data.load.flags.is_atomic) {
                                    safe = false;
                                    break;
                                }
                            },
                            .vload_ext => {
                                if (mid.data.vload_ext.flags.is_volatile or mid.data.vload_ext.flags.is_atomic) {
                                    safe = false;
                                    break;
                                }
                            },
                            else => {},
                        }
                    }
                    if (safe) {
                        fused_gp_alu_load[cand_id.index()] = true;
                        gp_alu_fused_mem[iid.index()] = cand_id;
                        break;
                    }
                }
            }
        }
    }

    // Fused big-endian `movbe` load/store matching (when `opts.has_movbe`, 16/32/64-bit,
    // non-volatile, non-atomic, same block, single-use, barrier-free).
    // Match `movbe_load` first and forbid `movbe_store` from claiming a `bswap` whose
    // source load is already fused into `movbe_load`, preventing a dropped load on
    // `store(dst, bswap(load(src)))`.
    const fused_bswap_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_bswap_load);
    @memset(fused_bswap_load, false);
    const fused_bswap_store = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_bswap_store);
    @memset(fused_bswap_store, false);
    const movbe_store_bswap = try gpa.alloc(InstId, num_insts);
    defer gpa.free(movbe_store_bswap);
    @memset(movbe_store_bswap, .none);

    if (opts.has_movbe) {
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            const insts = blk.insts.items;
            for (insts, 0..) |iid, cur_pos| {
                const inst = func.instConst(iid);
                if (inst.op == .bswap and (inst.ty == .i32 or inst.ty == .i64)) {
                    const ld_id = inst.data.un.a;
                    const ld = func.instConst(ld_id);
                    if (ld.op == .load and ld.ty == inst.ty and ld.block == bid and
                        use_counts[ld_id.index()] == 1 and
                        !ld.data.load.flags.is_volatile and !ld.data.load.flags.is_atomic and
                        !fused_zext_load[ld_id.index()] and !fused_cmp_load[ld_id.index()] and
                        !fused_vbin_load[ld_id.index()] and !fused_gp_alu_load[ld_id.index()] and
                        !fused_rmw_load[ld_id.index()] and !fused_bswap_load[ld_id.index()] and
                        isBarrierFreeBetween(func, insts, ld_id, cur_pos))
                    {
                        fused_bswap_load[ld_id.index()] = true;
                    }
                } else if (inst.op == .store and !inst.data.store.flags.is_volatile and !inst.data.store.flags.is_atomic and
                    rmw_store_match[iid.index()].alu == .none)
                {
                    const bs_id = inst.data.store.val;
                    const bs_inst = func.instConst(bs_id);
                    if (bs_inst.op == .bswap and (bs_inst.ty == .i16 or bs_inst.ty == .i32 or bs_inst.ty == .i64) and
                        bs_inst.block == bid and use_counts[bs_id.index()] == 1 and
                        !fused_bswap_load[bs_inst.data.un.a.index()] and
                        !fused_bswap_store[bs_id.index()])
                    {
                        fused_bswap_store[bs_id.index()] = true;
                        movbe_store_bswap[iid.index()] = bs_id;
                    }
                }
            }
        }
    }

    // Pre-scan for existing calls so leaf functions never become non-leaf solely to call
    // `memcpy`/`memset` (preserving push-free fast paths on tiny helpers like `pq_writeint32`).
    var func_has_calls = false;
    for (cfg.rpo) |bid| {
        for (func.blockConst(bid).insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.op == .call or inst.op == .call_indirect or inst.op == .call_ret2 or
                (inst.op == .memmove and matchSmallConstMemmove(func, inst, use_counts) == null))
            {
                func_has_calls = true;
                break;
            }
        }
        if (func_has_calls) break;
    }

    // Backward demand worklist: compute the exact set of SSA instructions whose VRegs
    // are actually needed after immediate folding, stack_addr folding, SIB fusion,
    // cmp->br_if fusion, and zext(load) fusion. Dead constants/addresses are elided!
    const needed = try gpa.alloc(bool, num_insts);
    defer gpa.free(needed);
    @memset(needed, false);

    {
        var work: std.ArrayListUnmanaged(InstId) = .empty;
        defer work.deinit(gpa);

        const DemandHelper = struct {
            needed: []bool,
            use_counts: []const u32,
            work: *std.ArrayListUnmanaged(InstId),
            gpa: Allocator,

            fn mark(self: *@This(), id: InstId) Allocator.Error!void {
                if (id == .none) return;
                if (!self.needed[id.index()]) {
                    self.needed[id.index()] = true;
                    try self.work.append(self.gpa, id);
                }
            }

            fn markAddr(self: *@This(), f: *const Func, ptr_id: InstId, base_off: i32) Allocator.Error!void {
                switch (matchMemAddr(f, ptr_id, base_off, self.use_counts)) {
                    .stack => {},
                    .stack_sib => |s| try self.mark(s.index),
                    .sib => |s| {
                        try self.mark(s.base);
                        try self.mark(s.index);
                    },
                    .reg_disp => |rd| try self.mark(rd.base),
                    .reg => |r| try self.mark(r),
                }
            }

            fn markReadAddr(self: *@This(), f: *const Func, ptr_id: InstId, base_off: i32, allow_sym_sib: bool) Allocator.Error!void {
                if (allow_sym_sib) {
                    if (matchStaticSymSib(f, ptr_id, base_off, self.use_counts)) |ss| {
                        try self.mark(ss.index);
                        return;
                    }
                }
                try self.markAddr(f, ptr_id, base_off);
            }
        };
        var dh: DemandHelper = .{ .needed = needed, .use_counts = use_counts, .work = &work, .gpa = gpa };
        const fusion_pre: FusionInfo = .{
            .cfg = cfg,
            .fused_cmp = fused_cmp,
            .fused_zext_load = fused_zext_load,
            .fused_cmp_load = fused_cmp_load,
            .fused_cmp_ext = fused_cmp_ext,
            .br_if_mem_imm = br_if_mem_imm,
            .fused_vbin_load = fused_vbin_load,
            .fused_gp_alu_load = fused_gp_alu_load,
            .fused_rmw_load = fused_rmw_load,
            .fused_rmw_alu = fused_rmw_alu,
            .fused_bswap_load = fused_bswap_load,
            .fused_bswap_store = fused_bswap_store,
            .movbe_store_bswap = movbe_store_bswap,
            .rmw_store_alu = rmw_store_match,
            .vbin_fused_mem = vbin_fused_mem,
            .gp_alu_fused_mem = gp_alu_fused_mem,
            .call_mem_ld = call_mem_ld,
            .use_counts = use_counts,
            .opts = opts,
            .func_has_calls = func_has_calls,
        };

        // Seed block params and all side-effecting / root instructions in reachable blocks.
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| needed[pid.index()] = true;
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                const is_root = switch (inst.op) {
                    .store,
                    .memcpy,
                    .memmove,
                    .memset,
                    .call,
                    .call_indirect,
                    .call_ret2,
                    .div_u,
                    .div_s,
                    .rem_u,
                    .rem_s,
                    .gpu_barrier,
                    .gpu_subgroup,
                    .gpu_mma,
                    .gpu_cp_async,
                    .gpu_cp_async_ctl,
                    .gpu_ldmatrix,
                    .gpu_atomic,
                    .atomic_rmw,
                    .atomic_cmpxchg,
                    .asm_barrier,
                    .a64_isb,
                    .a64_capture_context,
                    .jmp,
                    .br_if,
                    .br_table,
                    .ret,
                    .trap,
                    .unreach,
                    => true,
                    .load => !fused_zext_load[iid.index()] and !fused_cmp_load[iid.index()] and !fused_vbin_load[iid.index()] and !fused_gp_alu_load[iid.index()] and !fused_rmw_load[iid.index()] and !fused_bswap_load[iid.index()],
                    .vload_ext => true,
                    .zext, .sext => fused_zext_load[inst.data.un.a.index()],
                    .bswap => fused_bswap_load[inst.data.un.a.index()],
                    .vbin => vbin_fused_mem[iid.index()] != .none,
                    .add, .sub, .bit_and, .bit_or, .bit_xor => gp_alu_fused_mem[iid.index()] != .none,
                    else => false,
                };
                if (is_root) try dh.mark(iid);
            }
        }

        while (work.items.len > 0) {
            const iid = work.pop().?;
            const inst = func.instConst(iid);
            switch (inst.op) {
                .block_param, .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .tls_addr, .arg_addr, .call_arg_addr, .ret_addr, .a64_isb, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_cp_async_ctl, .trap, .unreach => {},
                .asm_barrier, .a64_xpaclri, .a64_capture_context => try dh.mark(inst.data.un.a),
                .gpu_subgroup => try dh.mark(inst.data.gpu_subgroup.a),
                .gpu_pack_f16x2 => {
                    try dh.mark(inst.data.bin.a);
                    try dh.mark(inst.data.bin.b);
                },
                .gpu_mma => {
                    for (func.extraInsts(inst.data.gpu_mma.args)) |aid| try dh.mark(aid);
                },
                .gpu_mma_extract => try dh.mark(inst.data.gpu_mma_extract.mma),
                .gpu_cp_async => {
                    try dh.mark(inst.data.gpu_cp_async.dst_shared);
                    try dh.mark(inst.data.gpu_cp_async.src_global);
                },
                .gpu_ldmatrix => try dh.mark(inst.data.gpu_ldmatrix.ptr),
                .gpu_ldmatrix_extract => try dh.mark(inst.data.gpu_ldmatrix_extract.tok),
                .gpu_atomic => {
                    try dh.mark(inst.data.gpu_atomic.ptr);
                    try dh.mark(inst.data.gpu_atomic.val);
                },
                .atomic_rmw => {
                    try dh.mark(inst.data.atomic_rmw.ptr);
                    try dh.mark(inst.data.atomic_rmw.val);
                },
                .atomic_cmpxchg => {
                    try dh.mark(inst.data.atomic_cmpxchg.ptr);
                    try dh.mark(inst.data.atomic_cmpxchg.expected);
                    try dh.mark(inst.data.atomic_cmpxchg.new_val);
                },
                .load => {
                    const bs = scalarByteSize(inst.ty) orelse 8;
                    if (!inst.ty.isFloat() and !inst.ty.isVector() and
                        matchDirectSymLoad(func, inst.data.load.ptr, inst.data.load.off, bs, opts.allow_abs_sym_sib) != null)
                    {
                        // Direct RIP-relative global load (`mov sym(%rip), dst`) needs no base reg.
                    } else {
                        const allow_uav = opts.allow_abs_sym_sib and !inst.ty.isFloat() and !inst.ty.isVector();
                        try dh.markReadAddr(func, inst.data.load.ptr, inst.data.load.off, allow_uav);
                    }
                },
                .vload_ext => try dh.markAddr(func, inst.data.vload_ext.ptr, inst.data.vload_ext.off),
                .store => {
                    const rmw = rmw_store_match[iid.index()];
                    const movbe_bs = movbe_store_bswap[iid.index()];
                    const store_val_ty = func.instConst(inst.data.store.val).ty;
                    const store_bs = scalarByteSize(store_val_ty) orelse 8;
                    const is_direct_rip_store = rmw.alu == .none and movbe_bs == .none and
                        !store_val_ty.isFloat() and !store_val_ty.isVector() and
                        matchDirectSymStore(func, inst.data.store.ptr, inst.data.store.off, store_bs) != null;
                    if (!is_direct_rip_store) {
                        try dh.markAddr(func, inst.data.store.ptr, inst.data.store.off);
                    }
                    if (rmw.alu != .none) {
                        const alu_ty = func.instConst(rmw.alu).ty;
                        const bs = scalarByteSize(alu_ty) orelse 8;
                        if (constI32Func(func, rmw.rhs, bs) == null) {
                            try dh.mark(rmw.rhs);
                        }
                    } else if (movbe_bs != .none) {
                        try dh.mark(func.instConst(movbe_bs).data.un.a);
                    } else if (storeImm32(func, inst.data.store.val) == null) {
                        try dh.mark(inst.data.store.val);
                    }
                },
                .memcpy => {
                    if (matchSmallConstMemcpy(func, inst, use_counts)) |m| {
                        if (m.len > 0) {
                            try dh.markAddr(func, inst.data.mem_op.dst, 0);
                            try dh.markAddr(func, inst.data.mem_op.src_or_byte, 0);
                        }
                    } else {
                        try dh.mark(inst.data.mem_op.dst);
                        try dh.mark(inst.data.mem_op.src_or_byte);
                        try dh.mark(inst.data.mem_op.len);
                    }
                },
                .memmove => {
                    if (matchSmallConstMemmove(func, inst, use_counts)) |m| {
                        if (m.len > 0) {
                            try dh.markAddr(func, inst.data.mem_op.dst, 0);
                            try dh.markAddr(func, inst.data.mem_op.src_or_byte, 0);
                        }
                    } else {
                        try dh.mark(inst.data.mem_op.dst);
                        try dh.mark(inst.data.mem_op.src_or_byte);
                        try dh.mark(inst.data.mem_op.len);
                    }
                },
                .memset => {
                    if (matchSmallZeroMemset(func, inst, use_counts)) |m| {
                        if (m.len > 0) {
                            try dh.markAddr(func, inst.data.mem_op.dst, 0);
                        }
                    } else {
                        try dh.mark(inst.data.mem_op.dst);
                        try dh.mark(inst.data.mem_op.src_or_byte);
                        try dh.mark(inst.data.mem_op.len);
                    }
                },
                .bswap => {
                    const src_id = inst.data.un.a;
                    if (fused_bswap_load[src_id.index()]) {
                        const ld = func.instConst(src_id);
                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                    } else {
                        try dh.mark(src_id);
                    }
                },
                .zext, .sext => {
                    const src_id = inst.data.un.a;
                    if (fused_zext_load[src_id.index()]) {
                        const ld = func.instConst(src_id);
                        const bs = scalarByteSize(ld.ty) orelse 8;
                        const allow_sym = opts.allow_abs_sym_sib or inst.op == .zext;
                        if (!allow_sym or matchDirectSymLoad(func, ld.data.load.ptr, ld.data.load.off, bs, opts.allow_abs_sym_sib) == null) {
                            try dh.markReadAddr(func, ld.data.load.ptr, ld.data.load.off, opts.allow_abs_sym_sib);
                        }
                    } else {
                        try dh.mark(src_id);
                    }
                },
                .call_indirect => {
                    const raw_args = func.extraInsts(inst.data.call.args);
                    if (raw_args.len > 0 and call_mem_ld[iid.index()] == raw_args[0]) {
                        const ld = func.instConst(raw_args[0]);
                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                        for (raw_args[1..]) |a| try dh.mark(a);
                    } else {
                        for (raw_args) |a| try dh.mark(a);
                    }
                },
                .add, .ptr_add, .sub, .bit_and, .bit_or, .bit_xor => {
                    const fused_ld = gp_alu_fused_mem[iid.index()];
                    if (fused_ld != .none) {
                        const other = if (inst.data.bin.a == fused_ld) inst.data.bin.b else inst.data.bin.a;
                        try dh.mark(other);
                        const ld = func.instConst(fused_ld);
                        try dh.markReadAddr(func, ld.data.load.ptr, ld.data.load.off, opts.allow_abs_sym_sib);
                    } else if (matchBmi1Bls(func, inst, opts)) |bls| {
                        try dh.mark(bls.src);
                    } else if (matchBzhi(func, inst, opts, use_counts)) |bz| {
                        try dh.mark(bz.src);
                        try dh.mark(bz.n);
                    } else if (matchAndn(func, inst, opts)) |an| {
                        try dh.mark(an.not_src);
                        try dh.mark(an.other);
                    } else if (matchBextr(func, cfg, inst, opts, use_counts)) |bx| {
                        try dh.mark(bx.src);
                    } else if (matchLeaSib(func, inst, use_counts, gp_alu_fused_mem)) |ls| {
                        try dh.mark(ls.base);
                        try dh.mark(ls.index);
                    } else {
                        try dh.mark(inst.data.bin.a);
                        const bs = scalarByteSize(inst.ty) orelse 8;
                        if (constI32Func(func, inst.data.bin.b, bs) == null) {
                            try dh.mark(inst.data.bin.b);
                        }
                    }
                },
                .mul => {
                    try dh.mark(inst.data.bin.a);
                    const bs = scalarByteSize(inst.ty) orelse 8;
                    const can_fold_mul = (inst.ty == .i32 or inst.ty == .i64) and constI32Func(func, inst.data.bin.b, bs) != null;
                    if (!can_fold_mul) try dh.mark(inst.data.bin.b);
                },
                .shl, .shr_u, .shr_s, .rotl, .rotr => {
                    try dh.mark(inst.data.bin.a);
                    if (func.instConst(inst.data.bin.b).op != .iconst) {
                        try dh.mark(stripRedundantShiftCount(func, inst, fusion_pre));
                    }
                },
                .int_to_ptr => {
                    // Constant `int_to_ptr(iconst)` (e.g. `null`) is lowered directly as a
                    // rematerializable `mov_imm`, so its inner `iconst` is not needed.
                    if (func.instConst(inst.data.un.a).op != .iconst) {
                        try dh.mark(inst.data.un.a);
                    }
                },
                .icmp => {
                    if (matchAsciiVreduceCmp(func, inst, opts)) |am| {
                        try dh.mark(am.vec_id);
                    } else {
                        const bs = scalarByteSize(func.instConst(inst.data.icmp.a).ty) orelse 8;
                        if (constI32Func(func, inst.data.icmp.b, bs) != null) {
                            try dh.mark(inst.data.icmp.a);
                        } else if (constI32Func(func, inst.data.icmp.a, bs) != null) {
                            try dh.mark(inst.data.icmp.b);
                        } else {
                            try dh.mark(inst.data.icmp.a);
                            try dh.mark(inst.data.icmp.b);
                        }
                    }
                },
                .select => {
                    const cond_id = inst.data.select.cond;
                    if (matchFpMinMaxSelect(func, inst) != null) {
                        // IEEE-754 bit-exact `(v)minss/sd`/`(v)maxss/sd` consumes only `t` and `f`,
                        // leaving single-use `fcmp` unreferenced and dead-eliminated!
                    } else if (fused_cmp[cond_id.index()]) {
                        const ci = func.instConst(cond_id);
                        if (matchAsciiVreduceCmp(func, ci, opts)) |am| {
                            try dh.mark(am.vec_id);
                        } else {
                            const bs = scalarByteSize(func.instConst(ci.data.icmp.a).ty) orelse 8;
                            if (constI32Func(func, ci.data.icmp.b, bs) != null) {
                                try dh.mark(ci.data.icmp.a);
                            } else if (constI32Func(func, ci.data.icmp.a, bs) != null) {
                                try dh.mark(ci.data.icmp.b);
                            } else {
                                try dh.mark(ci.data.icmp.a);
                                try dh.mark(ci.data.icmp.b);
                            }
                        }
                    } else {
                        try dh.mark(cond_id);
                    }
                    try dh.mark(inst.data.select.t);
                    try dh.mark(inst.data.select.f);
                },
                .br_if => {
                    const cond_id = inst.data.br_if.cond;
                    if (matchBitmaskBranch(func, cond_id)) |bt| {
                        try dh.mark(bt.diff);
                        try dh.mark(bt.mask);
                    } else if (fused_cmp[cond_id.index()]) {
                        const bmi = br_if_mem_imm[cond_id.index()];
                        if (bmi.ld != .none) {
                            const ld = func.instConst(bmi.ld);
                            if (bmi.is_bit_test or matchDirectSymCmpImm(func, ld.data.load.ptr, ld.data.load.off, bmi.byte_size) == null) {
                                try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                            }
                        } else {
                            const ci = func.instConst(cond_id);
                            if (ci.op == .icmp) {
                                if (matchBitTestRegBranch(func, ci, fusion_pre)) |btr| {
                                    try dh.mark(btr.src);
                                    try dh.mark(btr.bit_idx);
                                } else if (matchBitTestBranch(func, ci, use_counts, gp_alu_fused_mem)) |btb| {
                                    try dh.mark(btb.src);
                                } else if (matchBtImmBranch(func, ci, use_counts, gp_alu_fused_mem)) |btb| {
                                    try dh.mark(btb.src);
                                } else if (matchAsciiVreduceCmp(func, ci, opts)) |am| {
                                    try dh.mark(am.vec_id);
                                } else {
                                    const bs = scalarByteSize(func.instConst(ci.data.icmp.a).ty) orelse 8;
                                    if (constI32Func(func, ci.data.icmp.b, bs) != null) {
                                        try dh.mark(ci.data.icmp.a);
                                    } else if (constI32Func(func, ci.data.icmp.a, bs) != null) {
                                        try dh.mark(ci.data.icmp.b);
                                    } else if (fused_cmp_load[ci.data.icmp.b.index()]) {
                                        try dh.mark(ci.data.icmp.a);
                                        const ld = func.instConst(ci.data.icmp.b);
                                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                                    } else if (fused_cmp_load[ci.data.icmp.a.index()]) {
                                        try dh.mark(ci.data.icmp.b);
                                        const ld = func.instConst(ci.data.icmp.a);
                                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                                    } else {
                                        try dh.mark(ci.data.icmp.a);
                                        try dh.mark(ci.data.icmp.b);
                                    }
                                }
                            } else {
                                try dh.mark(ci.data.fcmp.a);
                                try dh.mark(ci.data.fcmp.b);
                            }
                        }
                    } else {
                        try dh.mark(cond_id);
                    }
                    const br = func.getBrIf(inst.data.br_if.payload);
                    for (func.extraInsts(br.then_args)) |a| try dh.mark(a);
                    for (func.extraInsts(br.else_args)) |a| try dh.mark(a);
                },
                .vbin => {
                    const fused_ld = vbin_fused_mem[iid.index()];
                    if (fused_ld != .none) {
                        const other = if (inst.data.vbin.a == fused_ld) inst.data.vbin.b else inst.data.vbin.a;
                        try dh.mark(other);
                        const ld = func.instConst(fused_ld);
                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                    } else {
                        try dh.mark(inst.data.vbin.a);
                        try dh.mark(inst.data.vbin.b);
                    }
                },
                else => {
                    try func.forEachOperand(inst, &dh, Allocator.Error, DemandHelper.mark);
                },
            }
        }
    }

    // Pre-allocate VRegs ONLY for needed value-producing instructions in reachable blocks.
    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items) |iid| {
            if (!needed[iid.index()] or fused_cmp[iid.index()] or fused_zext_load[iid.index()] or fused_cmp_load[iid.index()] or fused_cmp_ext[iid.index()] or fused_vbin_load[iid.index()] or fused_gp_alu_load[iid.index()] or fused_bswap_load[iid.index()] or fused_bswap_store[iid.index()]) continue;
            const inst = func.instConst(iid);
            if (inst.ty == .void) continue;
            if (inst.ty == .v256 and !opts.has_avx2) return error.Unsupported;
            const rc = scalarRegClass(inst.ty) orelse return error.Unsupported;
            const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
            inst_vreg[iid.index()] = try out.vfunc.addVReg(gpa, rc, bs);
        }
    }

    // Pair same-block or dominating-block 64-bit `mul(a, b)` + `mul_hi_u(a, b)` (in either
    // operand or instruction order) into a single widening multiply (`mulx` on BMI2 or `mul`).
    // Why: `Wyhash.final2` and 128-bit widening multiplies often have `mul` and `mul_hi_u`
    // separated across a dominating block and a dominated block after CFG/LICM transforms;
    // emitting `mulx_u` at the dominating site defines both `lo` and `hi` in one instruction
    // while preserving SSA dominance for all uses of the skipped partner.
    const fused_mul_partner = try gpa.alloc(InstId, num_insts);
    defer gpa.free(fused_mul_partner);
    @memset(fused_mul_partner, .none);
    const fused_mul_skip = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_mul_skip);
    @memset(fused_mul_skip, false);

    {
        var mul_insts: std.ArrayListUnmanaged(InstId) = .empty;
        defer mul_insts.deinit(gpa);
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            for (blk.insts.items) |iid| {
                if (!needed[iid.index()]) continue;
                const inst = func.instConst(iid);
                if (inst.ty == .i64 and (inst.op == .mul or inst.op == .mul_hi_u)) {
                    try mul_insts.append(gpa, iid);
                }
            }
        }
        // RPO order guarantees any dominating block appears before every block it dominates,
        // and within the same block instructions appear in program order.
        for (mul_insts.items, 0..) |iid, i| {
            if (fused_mul_partner[iid.index()] != .none or fused_mul_skip[iid.index()]) continue;
            const inst = func.instConst(iid);
            const want_op: ir.Opcode = if (inst.op == .mul) .mul_hi_u else .mul;
            const a = inst.data.bin.a;
            const b = inst.data.bin.b;
            if (inst_vreg[a.index()] == .none or inst_vreg[b.index()] == .none) continue;
            const dom_bb = inst.block;
            for (mul_insts.items[i + 1 ..]) |pid| {
                if (fused_mul_partner[pid.index()] != .none or fused_mul_skip[pid.index()]) continue;
                const p = func.instConst(pid);
                if (p.op != want_op) continue;
                const same_ops = (p.data.bin.a == a and p.data.bin.b == b) or
                    (p.data.bin.a == b and p.data.bin.b == a);
                if (!same_ops) continue;
                if (p.block == dom_bb or cfg.strictlyDominates(dom_bb, p.block)) {
                    fused_mul_partner[iid.index()] = pid;
                    fused_mul_skip[pid.index()] = true;
                    break;
                }
            }
        }
    }

    // Compute exact cross-block SSA `live_out` bitsets so commutative 2-address `swap_tied`
    // checks true machine-level operand liveness after the instruction instead of global `use_counts`.
    const fusion: FusionInfo = .{
        .cfg = cfg,
        .fused_cmp = fused_cmp,
        .fused_zext_load = fused_zext_load,
        .fused_cmp_load = fused_cmp_load,
        .fused_cmp_ext = fused_cmp_ext,
        .br_if_mem_imm = br_if_mem_imm,
        .fused_vbin_load = fused_vbin_load,
        .fused_gp_alu_load = fused_gp_alu_load,
        .fused_rmw_load = fused_rmw_load,
        .fused_rmw_alu = fused_rmw_alu,
        .fused_bswap_load = fused_bswap_load,
        .fused_bswap_store = fused_bswap_store,
        .movbe_store_bswap = movbe_store_bswap,
        .rmw_store_alu = rmw_store_match,
        .vbin_fused_mem = vbin_fused_mem,
        .gp_alu_fused_mem = gp_alu_fused_mem,
        .call_mem_ld = call_mem_ld,
        .use_counts = use_counts,
        .opts = opts,
        .func_has_calls = func_has_calls,
    };
    var liveness = try computeCrossBlockLiveness(gpa, func, cfg, needed, fusion);
    defer liveness.deinit(gpa);

    // Determine whether this function is safe for sibling tail-call elimination:
    // - No escaped stack slot and no materialized (`needed`) `stack_addr` (so no pointer to the
    //   caller's stack frame can ever escape into a tail-callee after the epilogue unwinds `rsp`).
    // - No stack-passed outgoing call arguments (`call_stack_bytes == 0` and no `call_arg_addr`).
    // - No error-return tracing (`!opts.any_error_tracing`) and no `a64_sret`.
    var func_allows_tail_call = !opts.any_error_tracing and !func.a64_sret and func.call_stack_bytes == 0;
    if (func_allows_tail_call) {
        for (func.slots.items) |slot| {
            if (slot.escaped) {
                func_allows_tail_call = false;
                break;
            }
        }
    }
    if (func_allows_tail_call) {
        for (cfg.rpo) |bid| {
            for (func.blockConst(bid).insts.items) |iid| {
                const inst = func.instConst(iid);
                if (inst.op == .call_arg_addr or (inst.op == .stack_addr and needed[iid.index()])) {
                    func_allows_tail_call = false;
                    break;
                }
            }
            if (!func_allows_tail_call) break;
        }
    }

    // Lower each reachable block in RPO order.
    var ctx: Ctx = .{
        .gpa = gpa,
        .func = func,
        .cfg = cfg,
        .out = &out,
        .inst_vreg = inst_vreg,
        .fused_cmp = fused_cmp,
        .fused_zext_load = fused_zext_load,
        .fused_cmp_load = fused_cmp_load,
        .fused_bswap_load = fused_bswap_load,
        .movbe_store_bswap = movbe_store_bswap,
        .br_if_mem_imm = br_if_mem_imm,
        .vbin_fused_mem = vbin_fused_mem,
        .gp_alu_fused_mem = gp_alu_fused_mem,
        .rmw_store_match = rmw_store_match,
        .call_mem_ld = call_mem_ld,
        .use_counts = use_counts,
        .fused_mul_partner = fused_mul_partner,
        .fusion = fusion,
        .liveness = &liveness,
        .opts = opts,
        .func_allows_tail_call = func_allows_tail_call,
        .func_has_calls = func_has_calls,
    };

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        const mb = MBlockId.fromIndex(bid.index());
        var ii: usize = 0;
        while (ii < blk.insts.items.len) : (ii += 1) {
            const iid = blk.insts.items[ii];
            if (!needed[iid.index()] or fused_cmp[iid.index()] or fused_zext_load[iid.index()] or fused_cmp_load[iid.index()] or fused_cmp_ext[iid.index()] or fused_vbin_load[iid.index()] or fused_gp_alu_load[iid.index()] or fused_rmw_load[iid.index()] or fused_rmw_alu[iid.index()] or fused_bswap_load[iid.index()] or fused_bswap_store[iid.index()] or fused_mul_skip[iid.index()]) continue;
            if (func_allows_tail_call and ii + 2 == blk.insts.items.len and
                try ctx.tryLowerTailCall(mb, iid, blk.insts.items[ii + 1]))
            {
                // Consumed both `.call`/`.call_indirect` and the immediately following `.ret`/`.jmp`.
                ii += 1;
                continue;
            }
            const ret2_id: ?InstId = if (ii + 1 < blk.insts.items.len and
                func.instConst(blk.insts.items[ii + 1]).op == .call_ret2)
            blk: {
                ii += 1;
                break :blk blk.insts.items[ii];
            } else null;
            try ctx.lowerInst(bid, mb, blk, ii, iid, ret2_id);
        }
    }

    // Stamp `allow_scratch_gp_temp` from a single audited allowlist of x86_64 opcodes
    // whose `emit_mir` lowering never reads or clobbers `r10`, enabling `regalloc.legalizeInst`
    // to use `r10` as a single GP temp before emergency-spilling a live-through GP register.
    for (out.vfunc.insts.items) |*vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (x86OpAllowsScratchGpTemp(xop)) {
            vi.flags.allow_scratch_gp_temp = true;
        }
    }

    return out;
}

/// Conservative allowlist of x86_64 VInst opcodes guaranteed NEVER to read or clobber
/// `r10` (`xtarget.gp.r10`) internally during `emit_mir.emitVInst`.
///
/// Explicitly excludes every op that touches `r10` internally (`fconst_bits`, `div_*`,
/// `rem_*`, `clz_bsr`, `ctz_bsf`, `int_to_float_*`, `float_to_int_*`, `fneg`, `fabs`,
/// `vreduce`, `fcmp`, `br_if_fcmp`, `br_table`), plus all calls, string ops, and terminators.
fn x86OpAllowsScratchGpTemp(xop: X86Op) bool {
    return switch (xop) {
        .mov_imm,
        .load,
        .load_slot,
        .load_sib,
        .load_rip,
        .movbe_load,
        .store,
        .store_slot,
        .store_sib,
        .store_rip,
        .movbe_store,
        .store_imm,
        .store_slot_imm,
        .store_sib_imm,
        .store_imm_rip,
        .lea_add,
        .lea_add_imm,
        .lea_scale,
        .lea_sib,
        .imul_imm,
        .rorx_imm,
        .shlx,
        .shrx,
        .sarx,
        .andn,
        .blsr,
        .blsi,
        .blsmsk,
        .bextr,
        .bzhi,
        .fp_min,
        .fp_max,
        .gp_alu_mem,
        .gp_alu_sib,
        .gp_rmw_mem,
        .gp_rmw_sib,
        .add,
        .add_imm,
        .sub,
        .sub_imm,
        .imul,
        .bit_and,
        .bit_and_imm,
        .bit_or,
        .bit_or_imm,
        .bit_xor,
        .bit_xor_imm,
        .shl_cl,
        .shr_cl,
        .sar_cl,
        .shl_imm,
        .shr_imm,
        .sar_imm,
        .rol_cl,
        .ror_cl,
        .rol_imm,
        .ror_imm,
        .neg,
        .bit_not,
        .bool_not,
        .bswap,
        .clz,
        .ctz,
        .popcnt,
        .zext,
        .sext,
        .trunc,
        .trunc_i1,
        .bitcast_gp_to_fp,
        .bitcast_fp_to_gp,
        => true,
        else => false,
    };
}

const SmallZeroMemsetMatch = struct {
    len: u32,
    addr: MemAddrMatch,
};

const SmallConstMemcpyMatch = struct {
    len: u32,
    dst_addr: MemAddrMatch,
    src_addr: MemAddrMatch,
};

fn memAddrDispFits(addr: MemAddrMatch, len: u32) bool {
    if (len == 0) return true;
    const base_disp: i32 = switch (addr) {
        .stack => |st| st.disp,
        .stack_sib => |s| s.disp,
        .sib => |s| s.disp,
        .reg_disp => |rd| rd.disp,
        .reg => 0,
    };
    const end_disp = std.math.add(i32, base_disp, @intCast(len)) catch return false;
    if (addr == .stack_sib and (end_disp < -(1 << 24) or end_disp > (1 << 24))) return false;
    return true;
}

/// Returns `{ .len, .dst_addr, .src_addr }` when `inst` is a non-volatile, non-atomic
/// `.memcpy` with constant length `0 <= len <= 256` and valid `i32` displacement ranges
/// on both source and destination — eligible for fast inline unaligned chunked copy
/// (`32B` AVX2 / `16B` SSE2 / `8/4/2/1B` GP) instead of `rep movsb`.
fn matchSmallConstMemcpy(func: *const Func, inst: *const ir.Inst, use_counts: []const u32) ?SmallConstMemcpyMatch {
    if (inst.op != .memcpy) return null;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return null;
    const len_i = func.instConst(inst.data.mem_op.len);
    if (len_i.op != .iconst or len_i.data.imm64 > 256) return null;
    const len: u32 = @intCast(len_i.data.imm64);
    const dst_addr = matchMemAddr(func, inst.data.mem_op.dst, 0, use_counts);
    const src_addr = matchMemAddr(func, inst.data.mem_op.src_or_byte, 0, use_counts);
    if (!memAddrDispFits(dst_addr, len) or !memAddrDispFits(src_addr, len)) return null;
    return .{ .len = len, .dst_addr = dst_addr, .src_addr = src_addr };
}

/// Returns `{ .len, .dst_addr, .src_addr }` when `inst` is a non-volatile, non-atomic
/// `.memmove` with constant length `0 <= len <= 32` and valid `i32` displacement ranges
/// on both source and destination — eligible for overlap-safe inline lowering that loads
/// ALL source chunks into registers before issuing ANY destination store.
fn matchSmallConstMemmove(func: *const Func, inst: *const ir.Inst, use_counts: []const u32) ?SmallConstMemcpyMatch {
    if (inst.op != .memmove) return null;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return null;
    const len_i = func.instConst(inst.data.mem_op.len);
    if (len_i.op != .iconst or len_i.data.imm64 > 32) return null;
    const len: u32 = @intCast(len_i.data.imm64);
    const dst_addr = matchMemAddr(func, inst.data.mem_op.dst, 0, use_counts);
    const src_addr = matchMemAddr(func, inst.data.mem_op.src_or_byte, 0, use_counts);
    if (!memAddrDispFits(dst_addr, len) or !memAddrDispFits(src_addr, len)) return null;
    return .{ .len = len, .dst_addr = dst_addr, .src_addr = src_addr };
}

/// Returns `{ .len, .addr }` when `inst` is a non-volatile, non-atomic `.memset` with
/// constant byte `0`, constant length `0 <= len <= 256`, and displacement range that fits
/// in signed `i32` — eligible for fast inline unaligned zero-store lowering instead of
/// `rep stosb`. Shared by both `DemandHelper` and `lowerInst` so demand marking and
/// lowering can never diverge.
fn matchSmallZeroMemset(func: *const Func, inst: *const ir.Inst, use_counts: []const u32) ?SmallZeroMemsetMatch {
    if (inst.op != .memset) return null;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return null;
    const byte_i = func.instConst(inst.data.mem_op.src_or_byte);
    const len_i = func.instConst(inst.data.mem_op.len);
    if (byte_i.op != .iconst or (byte_i.data.imm64 & 0xff) != 0) return null;
    if (len_i.op != .iconst or len_i.data.imm64 > 256) return null;
    const len: u32 = @intCast(len_i.data.imm64);
    const addr = matchMemAddr(func, inst.data.mem_op.dst, 0, use_counts);
    if (len > 0) {
        const base_disp: i32 = switch (addr) {
            .stack => |st| st.disp,
            .stack_sib => |s| s.disp,
            .sib => |s| s.disp,
            .reg_disp => |rd| rd.disp,
            .reg => 0,
        };
        const end_disp = std.math.add(i32, base_disp, @intCast(len)) catch return null;
        if (addr == .stack_sib and (end_disp < -(1 << 24) or end_disp > (1 << 24))) return null;
    }
    return .{ .len = len, .addr = addr };
}

/// Returns true when lowering a `.memcpy` via a 5-byte C ABI `call memcpy` is legal and
/// profitable: hosted SSE2+ target without hardware FSRM (Fast Short REP MOVSB), function
/// already has calls (keeps leaf helpers leaf with compact 5B `rep movsb`), no error-return
/// tracing, non-volatile/non-atomic, and not inside `compiler_rt`'s own `memcpy`.
fn canEmitCallMemcpy(func: *const Func, inst: *const ir.Inst, opts: IselOptions, func_has_calls: bool) bool {
    if (!func_has_calls or !opts.has_sse2 or opts.has_fsrm or opts.any_error_tracing) return false;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return false;
    return !func_cache.isMemcpySelfName(func.name);
}

/// Returns true when lowering a non-zero dynamic or `> 256B` constant `.memset` via a 5-byte
/// C ABI `call memset` is legal and profitable. Variable-length zero fills stay on the compact
/// 18B GP `rep_stosq_zero` loop so neither leaf allocators (`palloc0`) nor pure-Zig binaries
/// (whose `memset` binds to `compiler_rt.fastMemset`) regress.
fn canEmitCallMemset(func: *const Func, inst: *const ir.Inst, opts: IselOptions, func_has_calls: bool) bool {
    if (!func_has_calls or !opts.has_sse2 or opts.any_error_tracing) return false;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return false;
    if (matchVarZeroMemset(func, inst)) return false;
    const len_i = func.instConst(inst.data.mem_op.len);
    if (len_i.op == .iconst and len_i.data.imm64 <= 256) return false;
    return !func_cache.isMemsetSelfName(func.name);
}

/// Matches a non-volatile, non-atomic `.memset` with constant byte `0` and constant
/// length `len > 256` (lowered to `rep_stosq` + `stosd/w/b` tail, 8x fewer iterations
/// than `rep_stosb` and 100% GP-only).
fn matchWideConstZeroMemset(func: *const Func, inst: *const ir.Inst) ?u64 {
    if (inst.op != .memset) return null;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return null;
    const byte_i = func.instConst(inst.data.mem_op.src_or_byte);
    const len_i = func.instConst(inst.data.mem_op.len);
    if (byte_i.op != .iconst or (byte_i.data.imm64 & 0xff) != 0) return null;
    if (len_i.op != .iconst or len_i.data.imm64 <= 256) return null;
    return len_i.data.imm64;
}

/// Matches a non-volatile, non-atomic variable-length `.memset` with constant byte `0`
/// (lowered to `rep_stosq` + `(len & 7)` `rep_stosb` tail, 100% GP-only).
fn matchVarZeroMemset(func: *const Func, inst: *const ir.Inst) bool {
    if (inst.op != .memset) return false;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return false;
    const byte_i = func.instConst(inst.data.mem_op.src_or_byte);
    if (byte_i.op != .iconst or (byte_i.data.imm64 & 0xff) != 0) return false;
    const len_i = func.instConst(inst.data.mem_op.len);
    return len_i.op != .iconst;
}

const BitmaskBranchMatch = struct {
    diff: InstId,
    mask: InstId,
    span: i32,
    byte_size: u8,
};

/// Matches a 64-bit bitmask membership test feeding `br_if`:
///   `and(icmp_ule(d, span), icmp_ne(and(shr_u(mask, d [or d & 63]), 1), 0))`
/// (with `span <= 63`, `d` of type `.i64`/`.i32`, `mask` of type `.i64`, and either operand order).
/// Lowers directly to `cmp d, span; ja else_bb; bt mask, d; jc then_bb; jmp else_bb`.
fn matchBitmaskBranch(func: *const Func, cond_id: InstId) ?BitmaskBranchMatch {
    const cond = func.instConst(cond_id);
    if (cond.op != .bit_and or cond.ty != .i1) return null;
    return matchBitmaskBranchOrdered(func, cond.data.bin.a, cond.data.bin.b) orelse
        matchBitmaskBranchOrdered(func, cond.data.bin.b, cond.data.bin.a);
}

fn matchBitmaskBranchOrdered(func: *const Func, range_id: InstId, bit_id: InstId) ?BitmaskBranchMatch {
    // 1. Match `in_range = icmp .ule (d, span)` or `icmp .ult (d, span + 1)` with `span <= 63`.
    const ri = func.instConst(range_id);
    if (ri.op != .icmp) return null;
    var rcond = ri.data.icmp.cond;
    var diff_id = ri.data.icmp.a;
    var lim_id = ri.data.icmp.b;
    if (func.instConst(diff_id).op == .iconst and func.instConst(lim_id).op != .iconst) {
        std.mem.swap(InstId, &diff_id, &lim_id);
        rcond = rcond.swap();
    }
    const lim_i = func.instConst(lim_id);
    if (lim_i.op != .iconst) return null;
    const span_u: u64 = switch (rcond) {
        .ule => lim_i.data.imm64,
        .ult => if (lim_i.data.imm64 > 0) lim_i.data.imm64 - 1 else return null,
        else => return null,
    };
    if (span_u > 127) return null;

    const diff_ty = func.instConst(diff_id).ty;
    const bs: u8 = switch (diff_ty) {
        .i64 => 8,
        .i32 => 4,
        else => return null,
    };

    // 2. Match `bit_set = ((shr_u(mask, sh_amt) & 1) != 0)` (or `== 1`, or `trunc(.i1, shr_u)`).
    const bi = func.instConst(bit_id);
    const shifted_id: InstId = switch (bi.op) {
        .trunc => if (bi.ty == .i1) bi.data.un.a else return null,
        .icmp => blk: {
            var bc = bi.data.icmp.cond;
            var lhs = bi.data.icmp.a;
            var rhs = bi.data.icmp.b;
            if (func.instConst(lhs).op == .iconst and func.instConst(rhs).op != .iconst) {
                std.mem.swap(InstId, &lhs, &rhs);
                bc = bc.swap();
            }
            const rhs_i = func.instConst(rhs);
            if (rhs_i.op != .iconst) return null;
            const is_bit_nonzero = (bc == .ne and rhs_i.data.imm64 == 0) or (bc == .eq and rhs_i.data.imm64 == 1);
            if (!is_bit_nonzero) return null;
            const lhs_i = func.instConst(lhs);
            if (lhs_i.op != .bit_and) return null;
            const ba_a = func.instConst(lhs_i.data.bin.a);
            const ba_b = func.instConst(lhs_i.data.bin.b);
            if (ba_b.op == .iconst and ba_b.data.imm64 == 1) break :blk lhs_i.data.bin.a;
            if (ba_a.op == .iconst and ba_a.data.imm64 == 1) break :blk lhs_i.data.bin.b;
            return null;
        },
        else => return null,
    };

    const sh_i = func.instConst(shifted_id);
    if (sh_i.op != .shr_u or sh_i.ty != .i64) return null;
    const mask_id = sh_i.data.bin.a;
    if (func.instConst(mask_id).ty != .i64) return null;

    // 3. Verify `sh_amt` is `diff_id`, `diff_id & 63`, or `zext(.i64, diff_id) [& 63]`.
    // When `sh_amt` is explicitly masked with `& 63`, register-register `bt r64, r64`
    // (which takes bit index mod 64) matches IR semantics for spans up to 127 (enabling
    // 128-bit split bitmasks where `mask_id = select(x < 64, lo_mask, hi_mask)`).
    var amt_id = sh_i.data.bin.b;
    var had_mod64_mask = false;
    const amt_i = func.instConst(amt_id);
    if (amt_i.op == .bit_and) {
        const aa = func.instConst(amt_i.data.bin.a);
        const ab = func.instConst(amt_i.data.bin.b);
        if (ab.op == .iconst and ab.data.imm64 == 63) {
            amt_id = amt_i.data.bin.a;
            had_mod64_mask = true;
        } else if (aa.op == .iconst and aa.data.imm64 == 63) {
            amt_id = amt_i.data.bin.b;
            had_mod64_mask = true;
        }
    }
    if (span_u > 63 and !had_mod64_mask) return null;
    const amt_unwrapped = func.instConst(amt_id);
    if (amt_id != diff_id) {
        if (!(amt_unwrapped.op == .zext and amt_unwrapped.data.un.a == diff_id)) return null;
    }

    return .{
        .diff = diff_id,
        .mask = mask_id,
        .span = @intCast(span_u),
        .byte_size = bs,
    };
}

/// Compact cross-block SSA liveness (`live_out` per block) for commutative 2-address
/// `swap_tied` operand selection.
///
/// Why: Global `use_counts[a] > 1` misclassifies loop-carried accumulators used in sibling
/// branches (e.g. `hash` in `scanJsonFnv1a` used in `bb_quote`/`bb_bs` yet completely dead
/// after `hash ^ ch` in `bb_norm`), tying `dst` to `ch` and emitting 2 redundant `mov`s per
/// iteration. Tracking only cross-block SSA values keeps the bitset tiny (typically 1-2 `u64`
/// words per block) and resolves `live_out` cleanly in reverse-RPO fixed-point passes.
const CrossBlockLiveness = struct {
    /// Maps `InstId.index()` -> compact bit index in `[0, num_cross)`, or `NONE` if block-local.
    inst_to_bit: []u32 = &.{},
    /// Flat `num_blocks * words_per_block` bitset storing `live_out[bid]`.
    live_out: []u64 = &.{},
    words_per_block: usize = 0,
    /// False only if a pathological mega-CFG exceeded `MAX_WORDS` and fell back.
    valid: bool = false,

    const NONE: u32 = std.math.maxInt(u32);
    const MAX_WORDS: usize = 262_144;

    fn deinit(self: *CrossBlockLiveness, gpa: Allocator) void {
        if (self.inst_to_bit.len > 0) gpa.free(self.inst_to_bit);
        if (self.live_out.len > 0) gpa.free(self.live_out);
    }

    inline fn isLiveOut(self: *const CrossBlockLiveness, bid: BlockId, id: InstId) bool {
        if (!self.valid or self.words_per_block == 0) return false;
        const bit = self.inst_to_bit[id.index()];
        if (bit == NONE) return false;
        const w = bid.index() * self.words_per_block + (bit >> 6);
        return (self.live_out[w] & (@as(u64, 1) << @intCast(bit & 63))) != 0;
    }
};

const RmwStoreInfo = struct {
    ld: InstId = .none,
    alu: InstId = .none,
    rhs: InstId = .none,
};

/// Matched memory-immediate compare-branch (`cmp $imm, [mem]; jcc`) recorded per fused
/// `icmp` instruction so `DemandHelper`, `forEachEffectiveOperand`, VReg allocation, and
/// `lowerInst` share a single source of truth.
///
/// Invariants:
/// - When `ld != .none`, `ld` is a single-use, non-volatile, non-atomic `.load` in the same
///   block as the terminating `br_if`, with zero intervening barriers.
/// - When `ext != .none`, `ext` is a single-use `.zext`/`.sext` of `ld`, `byte_size` is `ld`'s
///   narrow width, `cond` is already converted to unsigned for `.zext`, and `imm32` is proven
///   in-range without truncation.
const BrIfMemImm = struct {
    ld: InstId = .none,
    ext: InstId = .none,
    bit_and: InstId = .none,
    is_bit_test: bool = false,
    cond: ICmpCond = .eq,
    byte_size: u8 = 0,
    imm32: i32 = 0,
};

/// Returns the signed 32-bit immediate if `val_id` can be stored directly via x86_64
/// `movb/movw/movl/movq $imm32, [mem]` (handles integer `.iconst` and `int_to_ptr(.iconst)`
/// such as `null`). Returns `null` for float/vector values or 64-bit immediates outside `i32`.
fn storeImm32(func: *const Func, val_id: InstId) ?i32 {
    const vi = func.instConst(val_id);
    if (vi.op == .iconst) {
        const bs = scalarByteSize(vi.ty) orelse return null;
        return fitsI32(vi.data.imm64, bs);
    }
    if (vi.op == .int_to_ptr) {
        const inner = func.instConst(vi.data.un.a);
        if (inner.op == .iconst) return fitsI32(inner.data.imm64, 8);
    }
    return null;
}

const DirectSymLoad = struct {
    sym_kind: ir.SymKind,
    sym_id: u32,
    disp: i32,
};

/// Matches a direct GP load from a static global symbol (`load(sym_addr)` or
/// `load(ptr_add(sym_addr, disp32))`) for single-instruction `mov sym(%rip), dst` (`load_rip`).
///
/// Soundness against `src/codegen/x86_64/Emit.zig`:
/// - For non-extern `.nav` and `.uav`: safe for all GP scalar widths `bs in {1,2,4,8}` and
///   signed displacements within `[-16 MiB, +16 MiB]`.
/// - For `is_extern` `.nav`:
///   - When `allow_extern_narrow` is `true` (non-PIC small-model ELF, where `Emit.zig` emits
///     direct `R_X86_64_32S` without GOT indirection), all widths `bs in {1,2,4,8}` and
///     displacements within `[-16 MiB, +16 MiB]` are valid.
///   - Otherwise (ELF PIC, Mach-O, COFF DLL-import), `Emit.zig` expands `mov dst, [nav]` to
///     `mov dst, [rip+nav@GOTPCREL]; mov dst, [dst]`, which requires `bs == 8` and `disp == 0`.
fn matchDirectSymLoad(func: *const Func, ptr_id: InstId, base_off: i32, bs: u8, allow_extern_narrow: bool) ?DirectSymLoad {
    if (bs != 1 and bs != 2 and bs != 4 and bs != 8) return null;
    const max_disp: i32 = 1 << 24;
    var cur = func.instConst(ptr_id);
    var total_disp: i32 = base_off;
    if (cur.op == .ptr_add) {
        const off_i = func.instConst(cur.data.bin.b);
        if (off_i.op != .iconst) return null;
        const d = fitsI32(off_i.data.imm64, 8) orelse return null;
        total_disp = std.math.add(i32, total_disp, d) catch return null;
        cur = func.instConst(cur.data.bin.a);
    }
    if (cur.op != .sym_addr) return null;
    if (total_disp < -max_disp or total_disp > max_disp) return null;
    switch (cur.data.sym.kind) {
        .uav => return .{ .sym_kind = .uav, .sym_id = cur.data.sym.id, .disp = total_disp },
        .nav => {
            if (cur.data.sym.is_extern and !allow_extern_narrow) {
                if (bs != 8 or total_disp != 0) return null;
            }
            return .{ .sym_kind = .nav, .sym_id = cur.data.sym.id, .disp = total_disp };
        },
        else => return null,
    }
}

/// Matches a direct GP store to a non-extern static `.nav` global (`store(sym_addr, v)` or
/// `store(ptr_add(sym_addr, disp32), v)`). Rejects `.uav` (immutable) and `is_extern` symbols
/// (under PIC, `mov ..., sym@GOTPCREL(%rip)` would overwrite the GOT slot!).
fn matchDirectSymStore(func: *const Func, ptr_id: InstId, base_off: i32, bs: u8) ?DirectSymLoad {
    if (bs != 1 and bs != 2 and bs != 4 and bs != 8) return null;
    const max_disp: i32 = 1 << 24;
    var cur = func.instConst(ptr_id);
    var total_disp: i32 = base_off;
    if (cur.op == .ptr_add) {
        const off_i = func.instConst(cur.data.bin.b);
        if (off_i.op != .iconst) return null;
        const d = fitsI32(off_i.data.imm64, 8) orelse return null;
        total_disp = std.math.add(i32, total_disp, d) catch return null;
        cur = func.instConst(cur.data.bin.a);
    }
    if (cur.op != .sym_addr) return null;
    if (total_disp < -max_disp or total_disp > max_disp) return null;
    if (cur.data.sym.kind != .nav or cur.data.sym.is_extern) return null;
    return .{ .sym_kind = .nav, .sym_id = cur.data.sym.id, .disp = total_disp };
}

/// Matches a direct `cmp $imm, sym(%rip)` target (non-extern `.nav` or `.uav`).
/// Rejects `is_extern` because PIC `Emit.zig` only expands `.mov` through the GOT, not `.cmp`.
fn matchDirectSymCmpImm(func: *const Func, ptr_id: InstId, base_off: i32, bs: u8) ?DirectSymLoad {
    if (bs != 1 and bs != 2 and bs != 4 and bs != 8) return null;
    const max_disp: i32 = 1 << 24;
    var cur = func.instConst(ptr_id);
    var total_disp: i32 = base_off;
    if (cur.op == .ptr_add) {
        const off_i = func.instConst(cur.data.bin.b);
        if (off_i.op != .iconst) return null;
        const d = fitsI32(off_i.data.imm64, 8) orelse return null;
        total_disp = std.math.add(i32, total_disp, d) catch return null;
        cur = func.instConst(cur.data.bin.a);
    }
    if (cur.op != .sym_addr) return null;
    if (total_disp < -max_disp or total_disp > max_disp) return null;
    return switch (cur.data.sym.kind) {
        .uav => .{ .sym_kind = .uav, .sym_id = cur.data.sym.id, .disp = total_disp },
        .nav => if (!cur.data.sym.is_extern)
            .{ .sym_kind = .nav, .sym_id = cur.data.sym.id, .disp = total_disp }
        else
            null,
        else => null,
    };
}

/// Returns `true` iff `ld` will lower via `load_rip` as an unextended `movb`/`movw`
/// (PIC/Mach-O/COFF narrow symbol load where `Emit.zig` only permits `.mov`, not `.movzx`),
/// meaning subsequent `zext(ld)` MUST NOT elide its zero-extension!
fn isUnextLoadRip(func: *const Func, ld: *const ir.Inst, opts: IselOptions) bool {
    if (ld.op != .load) return false;
    const bs = scalarByteSize(ld.ty) orelse return false;
    if (bs >= 4 or opts.allow_abs_sym_sib) return false;
    return matchDirectSymLoad(func, ld.data.load.ptr, ld.data.load.off, bs, opts.allow_abs_sym_sib) != null;
}

/// Matches `icmp(.eq/.ne, bit_and(load [mem] | zext(load [mem]), iconst mask), 0)`
/// (in either operand order, single-use `bit_and`, `load`, and optional `zext`) for fused
/// `testb/testw/testl/testq $imm, [mem]; jz/jnz` (`br_if_test_mem_imm` / `br_if_test_sib_imm`).
fn matchBrIfTestMemImmCandidate(
    func: *const Func,
    ci: *const ir.Inst,
    bid: BlockId,
    use_counts: []const u32,
) ?BrIfMemImm {
    if (ci.op != .icmp) return null;
    if (ci.data.icmp.cond != .eq and ci.data.icmp.cond != .ne) return null;
    const a_id = ci.data.icmp.a;
    const b_id = ci.data.icmp.b;
    const and_id = blk_z: {
        const bi = func.instConst(b_id);
        if (bi.op == .iconst and bi.data.imm64 == 0) break :blk_z a_id;
        const ai = func.instConst(a_id);
        if (ai.op == .iconst and ai.data.imm64 == 0) break :blk_z b_id;
        return null;
    };
    const and_inst = func.instConst(and_id);
    if (and_inst.op != .bit_and or and_inst.block != bid or use_counts[and_id.index()] != 1) return null;
    if (and_inst.ty == .i1 or scalarRegClass(and_inst.ty) != .gp) return null;

    const src_id, const mask_raw = blk_m: {
        const mb = func.instConst(and_inst.data.bin.b);
        if (mb.op == .iconst) break :blk_m .{ and_inst.data.bin.a, mb.data.imm64 };
        const ma = func.instConst(and_inst.data.bin.a);
        if (ma.op == .iconst) break :blk_m .{ and_inst.data.bin.b, ma.data.imm64 };
        return null;
    };
    const src_inst = func.instConst(src_id);
    if (src_inst.block != bid or use_counts[src_id.index()] != 1) return null;

    const ld_id: InstId, const ext_id: InstId = if (src_inst.op == .load)
        .{ src_id, .none }
    else if (src_inst.op == .zext) blk_ext: {
        const inner_id = src_inst.data.un.a;
        const inner = func.instConst(inner_id);
        if (inner.op != .load or inner.block != bid or use_counts[inner_id.index()] != 1) return null;
        break :blk_ext .{ inner_id, src_id };
    } else return null;

    const ld = func.instConst(ld_id);
    if (ld.ty == .i1 or scalarRegClass(ld.ty) != .gp) return null;
    if (ld.data.load.flags.is_volatile or ld.data.load.flags.is_atomic) return null;
    const ld_bs = scalarByteSize(ld.ty) orelse return null;
    const ld_bits: u7 = @as(u7, @intCast(ld_bs)) * 8;
    const ld_mask: u64 = if (ld_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(ld_bits)) - 1;
    // Since optional `ext` is strictly `.zext`, high bits above `ld_bits` are guaranteed 0.
    const eff_mask = mask_raw & ld_mask;
    if (eff_mask == 0) return null;

    if (ld_bs <= 4) {
        return .{
            .ld = ld_id,
            .ext = ext_id,
            .bit_and = and_id,
            .is_bit_test = true,
            .cond = ci.data.icmp.cond,
            .byte_size = ld_bs,
            .imm32 = @bitCast(@as(u32, @truncate(eff_mask))),
        };
    }
    // 64-bit load on little-endian x86_64: if upper 32 mask bits are 0, test low 32 bits (`testl`).
    if ((eff_mask >> 32) == 0) {
        return .{
            .ld = ld_id,
            .ext = ext_id,
            .bit_and = and_id,
            .is_bit_test = true,
            .cond = ci.data.icmp.cond,
            .byte_size = 4,
            .imm32 = @bitCast(@as(u32, @truncate(eff_mask))),
        };
    }
    const imm32 = fitsI32(eff_mask, 8) orelse return null;
    return .{
        .ld = ld_id,
        .ext = ext_id,
        .bit_and = and_id,
        .is_bit_test = true,
        .cond = ci.data.icmp.cond,
        .byte_size = 8,
        .imm32 = imm32,
    };
}

/// Returns `true` iff `blk_insts` contains zero memory-writing, synchronizing, volatile,
/// atomic, TLS-call, or potentially trapping instructions strictly between `cand_id` and `end_idx`.
fn isBarrierFreeBetween(func: *const Func, blk_insts: []const InstId, cand_id: InstId, end_idx: usize) bool {
    var cand_pos: ?usize = null;
    for (blk_insts[0..end_idx], 0..) |bi_id, bi_idx| {
        if (bi_id == cand_id) {
            cand_pos = bi_idx;
            break;
        }
    }
    const pos = cand_pos orelse return false;
    for (blk_insts[pos + 1 .. end_idx]) |mid_id| {
        const mid = func.instConst(mid_id);
        switch (mid.op) {
            .store, .memcpy, .memmove, .memset, .call, .call_indirect, .call_ret2, .tls_addr, .div_u, .div_s, .rem_u, .rem_s, .float_to_int_s, .float_to_int_u, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context, .trap, .unreach => return false,
            .load => if (mid.data.load.flags.is_volatile or mid.data.load.flags.is_atomic) return false,
            .vload_ext => if (mid.data.vload_ext.flags.is_volatile or mid.data.vload_ext.flags.is_atomic) return false,
            else => {},
        }
    }
    return true;
}

/// Extracts raw `iconst` immediate (unwrapping `int_to_ptr(iconst)`), if any.
fn rawConstU64(func: *const Func, id: InstId) ?u64 {
    var inst = func.instConst(id);
    if (inst.op == .int_to_ptr) inst = func.instConst(inst.data.un.a);
    if (inst.op != .iconst) return null;
    return inst.data.imm64;
}

/// Matches `icmp(load [mem] | zext/sext(load [mem]), iconst)` (in either operand order)
/// for fused x86 `cmp $imm, [mem]; jcc` lowering (`br_if_icmp_mem_imm` / `br_if_icmp_sib_imm`).
///
/// Soundness:
/// - For `zext(narrow_load)` compared against `imm`: narrows ONLY when `imm` masked to
///   the wide type fits in `[0, 2^(8*ld_bs) - 1]` (never truncating e.g. `zext(u8) == 300`),
///   and converts signed predicates (`.slt`/`.sle`/`.sgt`/`.sge`) to unsigned equivalents
///   because both `zext(narrow_load)` and `imm` are non-negative in the wide type.
/// - For `sext(narrow_load)` compared against `imm`: narrows ONLY for `.eq`/`.ne`/signed
///   predicates when sign-extended `imm` fits in `[-2^(8*ld_bs-1), 2^(8*ld_bs-1)-1]`.
fn matchBrIfMemImmCandidate(
    func: *const Func,
    ci: *const ir.Inst,
    bid: BlockId,
    use_counts: []const u32,
) ?BrIfMemImm {
    if (ci.op != .icmp) return null;
    const a_id = ci.data.icmp.a;
    const b_id = ci.data.icmp.b;
    const val_id, const imm_raw, const eff_cond = blk_side: {
        if (rawConstU64(func, b_id)) |imm| break :blk_side .{ a_id, imm, ci.data.icmp.cond };
        if (rawConstU64(func, a_id)) |imm| break :blk_side .{ b_id, imm, swapICmpCond(ci.data.icmp.cond) };
        return null;
    };
    const val_inst = func.instConst(val_id);
    if (val_inst.block != bid or use_counts[val_id.index()] != 1) return null;
    const wide_bs = scalarByteSize(val_inst.ty) orelse return null;

    if (val_inst.op == .load) {
        if (val_inst.ty == .i1 or scalarRegClass(val_inst.ty) != .gp) return null;
        if (val_inst.data.load.flags.is_volatile or val_inst.data.load.flags.is_atomic) return null;
        const imm32 = fitsI32(imm_raw, wide_bs) orelse return null;
        return .{ .ld = val_id, .ext = .none, .cond = eff_cond, .byte_size = wide_bs, .imm32 = imm32 };
    }

    if (val_inst.op == .zext or val_inst.op == .sext) {
        const src_id = val_inst.data.un.a;
        const src = func.instConst(src_id);
        if (src.op != .load or src.block != bid or use_counts[src_id.index()] != 1) return null;
        if (src.ty != .i8 and src.ty != .i16 and src.ty != .i32) return null;
        if (src.data.load.flags.is_volatile or src.data.load.flags.is_atomic) return null;
        const ld_bs = scalarByteSize(src.ty) orelse return null;
        if (ld_bs >= wide_bs) return null;
        const wide_bits: u7 = @as(u7, @intCast(wide_bs)) * 8;
        const ld_bits: u7 = @as(u7, @intCast(ld_bs)) * 8;

        if (val_inst.op == .zext) {
            const wide_mask: u64 = if (wide_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(wide_bits)) - 1;
            const wide_u = imm_raw & wide_mask;
            const narrow_max: u64 = (@as(u64, 1) << @intCast(ld_bits)) - 1;
            if (wide_u > narrow_max) return null;
            const imm32 = fitsI32(wide_u, ld_bs) orelse return null;
            const narrow_cond: ICmpCond = switch (eff_cond) {
                .slt => .ult,
                .sle => .ule,
                .sgt => .ugt,
                .sge => .uge,
                else => eff_cond,
            };
            return .{ .ld = src_id, .ext = val_id, .cond = narrow_cond, .byte_size = ld_bs, .imm32 = imm32 };
        } else {
            switch (eff_cond) {
                .eq, .ne, .slt, .sle, .sgt, .sge => {},
                else => return null,
            }
            const sh_w: u6 = @intCast(64 - wide_bits);
            const wide_s: i64 = @as(i64, @bitCast(imm_raw << sh_w)) >> sh_w;
            const narrow_min: i64 = -(@as(i64, 1) << @intCast(ld_bits - 1));
            const narrow_max: i64 = (@as(i64, 1) << @intCast(ld_bits - 1)) - 1;
            if (wide_s < narrow_min or wide_s > narrow_max) return null;
            return .{ .ld = src_id, .ext = val_id, .cond = eff_cond, .byte_size = ld_bs, .imm32 = @intCast(wide_s) };
        }
    }
    return null;
}

/// Returns `true` iff `id` is a finite non-zero `fconst` of scalar float type `ty`.
/// Used by `matchFpMinMaxSelect` to prove that `x == c` implies bit-identical `x` and `c`
/// (rejecting `±0.0`, `NaN`, and `±inf` where equal-valued inputs can differ in sign/payload).
fn isFiniteNonZeroFconst(func: *const Func, id: InstId, ty: ScalarType) bool {
    const inst = func.instConst(id);
    if (inst.op != .fconst or inst.ty != ty) return false;
    return switch (ty) {
        .f32 => blk: {
            const v: f32 = @bitCast(@as(u32, @truncate(inst.data.imm64)));
            break :blk std.math.isFinite(v) and v != 0.0;
        },
        .f64 => blk: {
            const v: f64 = @bitCast(inst.data.imm64);
            break :blk std.math.isFinite(v) and v != 0.0;
        },
        else => false,
    };
}

/// Matched IEEE-754 bit-exact scalar float min/max lowering (`X86Op.fp_min` / `X86Op.fp_max`).
///
/// Operand order is non-commutative and strictly significant: x86 `(v)minss/sd` and
/// `(v)maxss/sd` return `src1` iff `src1 < src2` (resp. `src1 > src2`), and ALWAYS return
/// `src2` on `NaN`, equal values, or `±0.0`. Under SSE2, `dst` must tie to `src1`.
const FpMinMaxMatch = struct {
    op: X86Op,
    src1: InstId,
    src2: InstId,
};

/// Matches IEEE-754 bit-exact scalar float min/max `select(fcmp(pred, a, b), t, f)` ->
/// x86 `(v)minss`/`(v)maxss`/`(v)minsd`/`(v)maxsd(src1, src2)`.
///
/// Hardware contract (identical for SSE2 and AVX):
/// - `max(src1, src2)` returns `src1` iff `src1 > src2`, else `src2` (so NaN or `±0.0` returns `src2`).
/// - `min(src1, src2)` returns `src1` iff `src1 < src2`, else `src2` (so NaN or `±0.0` returns `src2`).
/// Therefore `.ogt`/`.olt` are 100% bit-exact for ALL inputs, and `.oge`/`.ole` are 100%
/// bit-exact whenever at least one operand is a finite non-zero `fconst` (`a == b` => identical bits).
fn matchFpMinMaxSelect(func: *const Func, inst: *const ir.Inst) ?FpMinMaxMatch {
    if (inst.op != .select) return null;
    if (inst.ty != .f32 and inst.ty != .f64) return null;
    const ci = func.instConst(inst.data.select.cond);
    if (ci.op != .fcmp) return null;
    const a = ci.data.fcmp.a;
    const b = ci.data.fcmp.b;
    if (func.instConst(a).ty != inst.ty or func.instConst(b).ty != inst.ty) return null;
    const t = inst.data.select.t;
    const f = inst.data.select.f;
    const direct = (t == a and f == b);
    const swapped = (t == b and f == a);
    if (!direct and !swapped) return null;

    switch (ci.data.fcmp.cond) {
        .ogt => return if (direct)
            .{ .op = .fp_max, .src1 = a, .src2 = b }
        else
            .{ .op = .fp_min, .src1 = b, .src2 = a },
        .olt => return if (direct)
            .{ .op = .fp_min, .src1 = a, .src2 = b }
        else
            .{ .op = .fp_max, .src1 = b, .src2 = a },
        .oge => {
            if (!isFiniteNonZeroFconst(func, a, inst.ty) and !isFiniteNonZeroFconst(func, b, inst.ty)) return null;
            return if (direct)
                .{ .op = .fp_max, .src1 = a, .src2 = b }
            else
                .{ .op = .fp_min, .src1 = b, .src2 = a };
        },
        .ole => {
            if (!isFiniteNonZeroFconst(func, a, inst.ty) and !isFiniteNonZeroFconst(func, b, inst.ty)) return null;
            return if (direct)
                .{ .op = .fp_min, .src1 = a, .src2 = b }
            else
                .{ .op = .fp_max, .src1 = b, .src2 = a };
        },
        else => return null,
    }
}

/// Matched non-destructive bit-test branch (`X86Op.br_if_test_imm`) for `(src & mask) ==/!= 0`.
///
/// Invariants:
/// - When `is_sign_bit == true`, `mask` equals `1 << (byte_size * 8 - 1)` and `emit_mir` emits
///   `test r, r; jns/js` (ignoring `imm32`).
/// - When `is_sign_bit == false`, `byte_size` is the exact x86 `test` width (`1, 2, 4` with
///   unsigned immediate in `imm32`, or `8` with sign-extended `i32` immediate in `imm32`).
const BitTestBranchMatch = struct {
    src: InstId,
    cond: ICmpCond,
    byte_size: u8,
    imm32: i32,
    is_sign_bit: bool,
};

/// Matches `icmp(.eq/.ne, bit_and(src, iconst mask), 0)` (in either operand order, single-use
/// `bit_and` not claimed by `gp_alu_fused_mem`) for non-destructive x86 `test` branching:
/// - Sign-bit mask (`0x80`, `0x8000`, `0x8000_0000`, `1<<63`) -> `test r, r; jns/js` (2B!).
/// - General mask -> `testb/testw/testl/testq r, imm; jz/jnz` (eliminates `and` + copy!).
fn matchBitTestBranch(
    func: *const Func,
    ci: *const ir.Inst,
    use_counts: []const u32,
    gp_alu_fused_mem: []const InstId,
) ?BitTestBranchMatch {
    if (ci.op != .icmp) return null;
    if (ci.data.icmp.cond != .eq and ci.data.icmp.cond != .ne) return null;
    const a_id = ci.data.icmp.a;
    const b_id = ci.data.icmp.b;
    const and_id = blk_zero: {
        const bi = func.instConst(b_id);
        if (bi.op == .iconst and bi.data.imm64 == 0) break :blk_zero a_id;
        const ai = func.instConst(a_id);
        if (ai.op == .iconst and ai.data.imm64 == 0) break :blk_zero b_id;
        return null;
    };
    if (use_counts[and_id.index()] != 1) return null;
    if (gp_alu_fused_mem[and_id.index()] != .none) return null;
    const and_inst = func.instConst(and_id);
    if (and_inst.op != .bit_and or and_inst.ty == .i1 or scalarRegClass(and_inst.ty) != .gp) return null;
    const bs = scalarByteSize(and_inst.ty) orelse return null;

    const src_id_in, const mask_raw = blk_m: {
        const mb = func.instConst(and_inst.data.bin.b);
        if (mb.op == .iconst) break :blk_m .{ and_inst.data.bin.a, mb.data.imm64 };
        const ma = func.instConst(and_inst.data.bin.a);
        if (ma.op == .iconst) break :blk_m .{ and_inst.data.bin.b, ma.data.imm64 };
        return null;
    };

    const bits: u7 = @as(u7, @intCast(bs)) * 8;
    const width_mask: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    var mask = mask_raw & width_mask;
    var src_id = src_id_in;
    // Peel single-use logical right-shift `shr_u(orig, s)` inside `and(shr_u(orig, s), mask)`
    // into a direct `test(orig, mask << s)` when no set bits shift out of width (e.g.
    // PostgreSQL `PageAddItemExtended`: 9 insns -> 2 insns).
    const src_inst = func.instConst(src_id);
    if (src_inst.op == .shr_u and src_inst.ty == and_inst.ty and use_counts[src_id.index()] == 1) {
        const sh_i = func.instConst(src_inst.data.bin.b);
        if (sh_i.op == .iconst and sh_i.data.imm64 > 0 and sh_i.data.imm64 < bits) {
            const sh: u6 = @intCast(sh_i.data.imm64);
            const shifted = (mask << sh) & width_mask;
            if ((shifted >> sh) == mask) {
                const fits_shifted = (bs <= 4) or ((shifted >> 32) == 0) or (fitsI32(shifted, 8) != null) or (shifted == (@as(u64, 1) << @intCast(bits - 1)));
                if (fits_shifted) {
                    src_id = src_inst.data.bin.a;
                    mask = shifted;
                }
            }
        }
    }
    const sign_bit: u64 = @as(u64, 1) << @intCast(bits - 1);
    if (mask == sign_bit) {
        return .{
            .src = src_id,
            .cond = ci.data.icmp.cond,
            .byte_size = bs,
            .imm32 = 0,
            .is_sign_bit = true,
        };
    }
    if (bs <= 4) {
        return .{
            .src = src_id,
            .cond = ci.data.icmp.cond,
            .byte_size = bs,
            .imm32 = @bitCast(@as(u32, @truncate(mask))),
            .is_sign_bit = false,
        };
    }
    // 64-bit `test`: masks with zero upper 32 bits lower to 32-bit `testl r32, u32`
    // (exact unsigned 32-bit immediate); sign-extended 32-bit masks use `testq r64, imm32s`.
    if ((mask >> 32) == 0) {
        return .{
            .src = src_id,
            .cond = ci.data.icmp.cond,
            .byte_size = 4,
            .imm32 = @bitCast(@as(u32, @truncate(mask))),
            .is_sign_bit = false,
        };
    }
    if (fitsI32(mask, 8)) |s32| {
        return .{
            .src = src_id,
            .cond = ci.data.icmp.cond,
            .byte_size = 8,
            .imm32 = s32,
            .is_sign_bit = false,
        };
    }
    return null;
}

/// Matches `icmp(.eq/.ne, bit_and(src, iconst (1 << k)), 0)` for `32 <= k <= 62` on 64-bit
/// integers (optionally peeling a single-use `shr_u`). Replaces `movabs; test; jcc` (13B + 1 reg)
/// with `bt $k, r64; jc/jnc` (5B + 0 extra regs). Bit 63 stays on `br_if_test_imm` (`test r, r; js/jns`).
fn matchBtImmBranch(
    func: *const Func,
    ci: *const ir.Inst,
    use_counts: []const u32,
    gp_alu_fused_mem: []const InstId,
) ?BitTestBranchMatch {
    if (ci.op != .icmp) return null;
    if (ci.data.icmp.cond != .eq and ci.data.icmp.cond != .ne) return null;
    const and_id = blk_zero: {
        const bi = func.instConst(ci.data.icmp.b);
        if (bi.op == .iconst and bi.data.imm64 == 0) break :blk_zero ci.data.icmp.a;
        const ai = func.instConst(ci.data.icmp.a);
        if (ai.op == .iconst and ai.data.imm64 == 0) break :blk_zero ci.data.icmp.b;
        return null;
    };
    if (use_counts[and_id.index()] != 1) return null;
    if (gp_alu_fused_mem[and_id.index()] != .none) return null;
    const and_inst = func.instConst(and_id);
    if (and_inst.op != .bit_and or and_inst.ty != .i64) return null;
    const src_id_in, var mask = blk_m: {
        const mb = func.instConst(and_inst.data.bin.b);
        if (mb.op == .iconst) break :blk_m .{ and_inst.data.bin.a, mb.data.imm64 };
        const ma = func.instConst(and_inst.data.bin.a);
        if (ma.op == .iconst) break :blk_m .{ and_inst.data.bin.b, ma.data.imm64 };
        return null;
    };
    var src_id = src_id_in;
    const src_inst = func.instConst(src_id);
    if (src_inst.op == .shr_u and src_inst.ty == .i64 and use_counts[src_id.index()] == 1) {
        const sh_i = func.instConst(src_inst.data.bin.b);
        if (sh_i.op == .iconst and sh_i.data.imm64 > 0 and sh_i.data.imm64 < 64) {
            const sh: u6 = @intCast(sh_i.data.imm64);
            const shifted = mask << sh;
            if ((shifted >> sh) == mask) {
                src_id = src_inst.data.bin.a;
                mask = shifted;
            }
        }
    }
    if (@popCount(mask) != 1) return null;
    const bit: u6 = @intCast(@ctz(mask));
    if (bit < 32 or bit >= 63) return null;
    return .{
        .src = src_id,
        .cond = ci.data.icmp.cond,
        .byte_size = 8,
        .imm32 = @intCast(bit),
        .is_sign_bit = false,
    };
}

const BitTestRegBranchMatch = struct {
    src: InstId,
    bit_idx: InstId,
    cond: ICmpCond,
    byte_size: u8,
};

/// Matches variable single-bit test branches on 32/64-bit integers:
///   - `icmp(.eq/.ne, and(x, shl(1, k)), 0)` (either operand order)
///   - `icmp(.eq/.ne, and(shr_u(x, k), 1), 0)` (either operand order)
/// Lowers directly to `bt r_x, r_k; jc/jnc`. Both x86 `bt` and SSA shifts mask `k` mod width,
/// so `stripRedundantShiftCount` cleanly removes redundant `& (width-1)` / `zext` / `trunc`.
fn matchBitTestRegBranch(
    func: *const Func,
    ci: *const ir.Inst,
    fusion: FusionInfo,
) ?BitTestRegBranchMatch {
    if (ci.op != .icmp) return null;
    if (ci.data.icmp.cond != .eq and ci.data.icmp.cond != .ne) return null;
    const and_id = blk_zero: {
        const bi = func.instConst(ci.data.icmp.b);
        if (bi.op == .iconst and bi.data.imm64 == 0) break :blk_zero ci.data.icmp.a;
        const ai = func.instConst(ci.data.icmp.a);
        if (ai.op == .iconst and ai.data.imm64 == 0) break :blk_zero ci.data.icmp.b;
        return null;
    };
    if (fusion.use_counts[and_id.index()] != 1) return null;
    if (fusion.gp_alu_fused_mem[and_id.index()] != .none) return null;
    const and_inst = func.instConst(and_id);
    if (and_inst.op != .bit_and or (and_inst.ty != .i32 and and_inst.ty != .i64)) return null;
    const bs: u8 = if (and_inst.ty == .i32) 4 else 8;
    const pairs = [2][2]InstId{
        .{ and_inst.data.bin.a, and_inst.data.bin.b },
        .{ and_inst.data.bin.b, and_inst.data.bin.a },
    };
    for (pairs) |pair| {
        const lhs_id = pair[0];
        const rhs_id = pair[1];
        const rhs_i = func.instConst(rhs_id);
        if (rhs_i.op == .iconst and rhs_i.data.imm64 == 1) {
            // Form B: `and(shr_u(x, k), 1)`
            if (fusion.use_counts[lhs_id.index()] != 1) continue;
            const sh = func.instConst(lhs_id);
            if (sh.op != .shr_u or sh.ty != and_inst.ty) continue;
            if (func.instConst(sh.data.bin.b).op == .iconst) continue;
            return .{
                .src = sh.data.bin.a,
                .bit_idx = stripRedundantShiftCount(func, sh, fusion),
                .cond = ci.data.icmp.cond,
                .byte_size = bs,
            };
        }
        // Form A: `and(x, shl(1, k))`
        if (fusion.use_counts[rhs_id.index()] != 1) continue;
        if (rhs_i.op != .shl or rhs_i.ty != and_inst.ty) continue;
        const one_i = func.instConst(rhs_i.data.bin.a);
        if (one_i.op != .iconst or one_i.data.imm64 != 1) continue;
        if (func.instConst(rhs_i.data.bin.b).op == .iconst) continue;
        return .{
            .src = lhs_id,
            .bit_idx = stripRedundantShiftCount(func, rhs_i, fusion),
            .cond = ci.data.icmp.cond,
            .byte_size = bs,
        };
    }
    return null;
}

const BzhiMatch = struct {
    src: InstId,
    n: InstId,
};

/// Proves with bounded recursion that bits `[7:5]` (32-bit) or `[7:6]` (64-bit) of `id` are
/// guaranteed zero, so x86 `bzhi`'s unsaturated `n[7:0]` index matches hardware-masked `.shl`.
fn isKnownBelowWidth(func: *const Func, id: InstId, width_bits: u8, depth: u8) bool {
    if (depth == 0) return false;
    const log2_w: u6 = if (width_bits == 32) 5 else 6;
    const max_mask: u64 = (@as(u64, 1) << log2_w) - 1;
    const inst = func.instConst(id);
    return switch (inst.op) {
        .bit_and => blk: {
            const b = func.instConst(inst.data.bin.b);
            if (b.op == .iconst and (b.data.imm64 & 0xff) <= max_mask) break :blk true;
            const a = func.instConst(inst.data.bin.a);
            if (a.op == .iconst and (a.data.imm64 & 0xff) <= max_mask) break :blk true;
            break :blk isKnownBelowWidth(func, inst.data.bin.a, width_bits, depth - 1) or
                isKnownBelowWidth(func, inst.data.bin.b, width_bits, depth - 1);
        },
        .zext => blk: {
            const src = func.instConst(inst.data.un.a);
            if (src.ty == .i1) break :blk true;
            break :blk isKnownBelowWidth(func, inst.data.un.a, width_bits, depth - 1);
        },
        .trunc => blk: {
            if (inst.ty == .i1) break :blk true;
            break :blk isKnownBelowWidth(func, inst.data.un.a, width_bits, depth - 1);
        },
        .shr_u => blk: {
            const src_ty = func.instConst(inst.data.bin.a).ty;
            const bs = scalarByteSize(src_ty) orelse break :blk false;
            const bits: u8 = bs * 8;
            const sh = func.instConst(inst.data.bin.b);
            if (sh.op == .iconst and sh.data.imm64 < bits) {
                break :blk (bits - @as(u8, @intCast(sh.data.imm64))) <= log2_w;
            }
            break :blk false;
        },
        else => false,
    };
}

/// Matches BMI2 3-address `bzhi dst, src, n` for `src & ((1 << n) - 1)` on 32/64-bit
/// integers when `has_bmi2` is enabled, `n` is non-constant, and `isKnownBelowWidth`
/// proves bits `[7:log2(width)]` of `n` are zero.
///
/// Soundness: Unlike x86 shifts, `bzhi` reads `n[7:0]` unsaturated (`>= width` keeps all
/// bits). We pass `shl_inst.data.bin.b` directly WITHOUT `stripRedundantShiftCount` AND
/// require a static `< width` proof so `raw_n >= width` can never miscompile.
fn matchBzhi(
    func: *const Func,
    inst: *const ir.Inst,
    opts: IselOptions,
    use_counts: []const u32,
) ?BzhiMatch {
    if (!opts.has_bmi2) return null;
    if (inst.op != .bit_and) return null;
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    const width_bits: u8 = if (inst.ty == .i32) 32 else 64;
    const all_ones: u64 = if (inst.ty == .i32) 0xffff_ffff else std.math.maxInt(u64);
    const pairs = [2][2]InstId{
        .{ inst.data.bin.a, inst.data.bin.b },
        .{ inst.data.bin.b, inst.data.bin.a },
    };
    for (pairs) |pair| {
        const src_id = pair[0];
        const mask_id = pair[1];
        if (use_counts[mask_id.index()] != 1) continue;
        const mi = func.instConst(mask_id);
        if (mi.ty != inst.ty) continue;
        const shl_id: InstId = blk_shl: {
            if (mi.op == .sub) {
                const rhs = func.instConst(mi.data.bin.b);
                if (rhs.op == .iconst and rhs.data.imm64 == 1) break :blk_shl mi.data.bin.a;
            } else if (mi.op == .add) {
                const rhs = func.instConst(mi.data.bin.b);
                if (rhs.op == .iconst and (rhs.data.imm64 & all_ones) == all_ones) break :blk_shl mi.data.bin.a;
                const lhs = func.instConst(mi.data.bin.a);
                if (lhs.op == .iconst and (lhs.data.imm64 & all_ones) == all_ones) break :blk_shl mi.data.bin.b;
            }
            continue;
        };
        if (use_counts[shl_id.index()] != 1) continue;
        const si = func.instConst(shl_id);
        if (si.op != .shl or si.ty != inst.ty) continue;
        const one_i = func.instConst(si.data.bin.a);
        if (one_i.op != .iconst or one_i.data.imm64 != 1) continue;
        const n_id = si.data.bin.b;
        if (func.instConst(n_id).op == .iconst) continue;
        if (!isKnownBelowWidth(func, n_id, width_bits, 3)) continue;
        return .{ .src = src_id, .n = n_id };
    }
    return null;
}

/// Matched BMI1 3-address bit-field extract `(src >>u start) & ((1 << len) - 1)` inside a loop.
/// `ctrl` packs x86 `bextr`'s control word `((len & 0xff) << 8) | (start & 0xff)` with
/// `start > 0`, `len >= 1`, and `start + len < bit_width`.
const BextrMatch = struct {
    src: InstId,
    ctrl: u16,
};

/// Matches BMI1 3-address bit-field extract `(src >>u start) & ((1 << len) - 1)` inside loops
/// when `opts.has_bmi` is enabled (`start > 0`, `len >= 1`, `start + len < bits`, single-use `shr_u`).
///
/// Why gated on loops (`cfg.block_loop[inst.block] != .none`): `bextr` needs a register control
/// word `(len << 8) | start`. Inside loops, `mach_licm` hoists the deduplicated `is_hoistable`
/// `mov_imm` into the preheader so each extract costs 1 uop / 1 cycle instead of `rorx + movzx`;
/// outside loops, `rorx + movzx` already avoids materializing an extra control register.
fn matchBextr(
    func: *const Func,
    cfg: *const cfg_mod.Cfg,
    inst: *const ir.Inst,
    opts: IselOptions,
    use_counts: []const u32,
) ?BextrMatch {
    if (!opts.has_bmi) return null;
    if (inst.op != .bit_and) return null;
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    if (inst.block == .none or cfg.block_loop[inst.block.index()] == .none) return null;

    const sh_id, const mask_raw = blk_m: {
        const bi = func.instConst(inst.data.bin.b);
        if (bi.op == .iconst) break :blk_m .{ inst.data.bin.a, bi.data.imm64 };
        const ai = func.instConst(inst.data.bin.a);
        if (ai.op == .iconst) break :blk_m .{ inst.data.bin.b, ai.data.imm64 };
        return null;
    };
    if (use_counts[sh_id.index()] != 1) return null;
    const sh = func.instConst(sh_id);
    if (sh.op != .shr_u or sh.ty != inst.ty) return null;
    const amt_i = func.instConst(sh.data.bin.b);
    if (amt_i.op != .iconst) return null;

    const bits: u64 = if (inst.ty == .i64) 64 else 32;
    const width_mask: u64 = if (inst.ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
    const start = amt_i.data.imm64;
    const mask = mask_raw & width_mask;
    if (start == 0 or start >= bits) return null;
    if (mask == 0 or mask == width_mask) return null;
    if (((mask + 1) & mask) != 0) return null;
    const len: u64 = @ctz(mask + 1);
    if (start + len >= bits) return null;
    return .{
        .src = sh.data.bin.a,
        .ctrl = @intCast((len << 8) | start),
    };
}

/// Read-only view of all isel fusion decisions, shared by `forEachEffectiveOperand`,
/// `computeCrossBlockLiveness`, and `isUsedLaterInBlock` so liveness mirrors `DemandHelper` 1:1.
const FusionInfo = struct {
    cfg: *const cfg_mod.Cfg,
    fused_cmp: []const bool,
    fused_zext_load: []const bool,
    fused_cmp_load: []const bool,
    fused_cmp_ext: []const bool,
    br_if_mem_imm: []const BrIfMemImm,
    fused_vbin_load: []const bool,
    fused_gp_alu_load: []const bool,
    fused_rmw_load: []const bool,
    fused_rmw_alu: []const bool,
    fused_bswap_load: []const bool,
    fused_bswap_store: []const bool,
    movbe_store_bswap: []const InstId,
    rmw_store_alu: []const RmwStoreInfo,
    vbin_fused_mem: []const InstId,
    gp_alu_fused_mem: []const InstId,
    call_mem_ld: []const InstId,
    use_counts: []const u32,
    opts: IselOptions,
    func_has_calls: bool = false,

    inline fn isSkipped(self: FusionInfo, id: InstId) bool {
        const i = id.index();
        return self.fused_cmp[i] or self.fused_zext_load[i] or self.fused_cmp_load[i] or
            self.fused_cmp_ext[i] or self.fused_vbin_load[i] or self.fused_gp_alu_load[i] or
            self.fused_rmw_load[i] or self.fused_rmw_alu[i] or
            self.fused_bswap_load[i] or self.fused_bswap_store[i];
    }
};

/// Strips hardware-redundant masking (`bit_and`) and width-conversion (`zext`/`trunc`)
/// chains from a 32-bit or 64-bit variable shift count (`shl`/`shr_u`/`shr_s`).
///
/// Why: x86_64 32-bit shifts (`shl/shr/sar/shlx/shrx/sarx`) mask the shift count by `0x1f`
/// in hardware, and 64-bit shifts mask by `0x3f`. Zig's shift-count types (`u5`/`u6`) routinely
/// leave `and $0x3f` or `movzbl` instructions before every shift even though the CPU already
/// masks the low 5/6 bits of the count register.
///
/// How: Shared by `DemandHelper`, `forEachEffectiveOperand`, and `Ctx.lowerInst` so stripped
/// masks with no other users become dead and are never emitted. Strictly restricted to `.i32`
/// (`req_mask = 0x1f`) and `.i64` (`req_mask = 0x3f`) variable shifts (NEVER `.i8`/`.i16`, where
/// x86_64 masks by `0x1f` instead of `7`/`15`); never strips a mask clearing any required count
/// bit, never strips `trunc` to `.i1`, never strips `sext`, never peels into a load/op skipped
/// by an earlier fusion pass, and never peels down to an `.iconst`.
fn stripRedundantShiftCount(func: *const Func, shift_inst: *const ir.Inst, fusion: FusionInfo) InstId {
    const orig_b = shift_inst.data.bin.b;
    switch (shift_inst.op) {
        .shl, .shr_u, .shr_s => {},
        else => return orig_b,
    }
    const req_mask: u64 = switch (shift_inst.ty) {
        .i32 => 0x1f,
        .i64 => 0x3f,
        else => return orig_b,
    };
    var cur = orig_b;
    var steps: usize = 0;
    while (steps < 8) : (steps += 1) {
        const ci = func.instConst(cur);
        if (ci.op == .iconst) return orig_b;
        switch (ci.op) {
            .bit_and => {
                if (fusion.gp_alu_fused_mem[cur.index()] != .none) break;
                const a_id = ci.data.bin.a;
                const b_id = ci.data.bin.b;
                const a_i = func.instConst(a_id);
                const b_i = func.instConst(b_id);
                const next_id: InstId = if (b_i.op == .iconst and (b_i.data.imm64 & req_mask) == req_mask and a_i.op != .iconst)
                    a_id
                else if (a_i.op == .iconst and (a_i.data.imm64 & req_mask) == req_mask and b_i.op != .iconst)
                    b_id
                else
                    break;
                if (fusion.isSkipped(next_id)) break;
                cur = next_id;
            },
            .zext => {
                const next_id = ci.data.un.a;
                if (fusion.isSkipped(next_id)) break;
                const next_i = func.instConst(next_id);
                if (next_i.op == .iconst or !next_i.ty.isInt() or scalarRegClass(next_i.ty) != .gp) break;
                cur = next_id;
                // Stop once we reach `.i1` so we never peel an inner `trunc -> i1`.
                if (next_i.ty == .i1) break;
            },
            .trunc => {
                const dst_bits = ci.ty.bitSize(func.target);
                if (dst_bits < 8) break;
                const next_id = ci.data.un.a;
                if (fusion.isSkipped(next_id)) break;
                const next_i = func.instConst(next_id);
                if (next_i.op == .iconst or !next_i.ty.isInt() or scalarRegClass(next_i.ty) != .gp) break;
                cur = next_id;
            },
            else => break,
        }
    }
    return cur;
}

fn visitReadMemAddr(
    func: *const Func,
    ptr_id: InstId,
    base_off: i32,
    use_counts: []const u32,
    allow_sym_sib: bool,
    ctx: anytype,
    comptime visitFn: fn (@TypeOf(ctx), InstId) void,
) void {
    if (allow_sym_sib) {
        if (matchStaticSymSib(func, ptr_id, base_off, use_counts)) |ss| {
            visitFn(ctx, ss.index);
            return;
        }
    }
    visitMemAddr(func, ptr_id, base_off, use_counts, ctx, visitFn);
}

fn visitMemAddr(
    func: *const Func,
    ptr_id: InstId,
    base_off: i32,
    use_counts: []const u32,
    ctx: anytype,
    comptime visitFn: fn (@TypeOf(ctx), InstId) void,
) void {
    switch (matchMemAddr(func, ptr_id, base_off, use_counts)) {
        .stack => {},
        .stack_sib => |s| visitFn(ctx, s.index),
        .sib => |s| {
            visitFn(ctx, s.base);
            visitFn(ctx, s.index);
        },
        .reg_disp => |rd| visitFn(ctx, rd.base),
        .reg => |r| visitFn(ctx, r),
    }
}

/// Visits the exact machine-level SSA operands read when `iid` is lowered, mirroring
/// `DemandHelper` across every folded tree (`matchMemAddr` SIB/`reg_disp`, `fused_cmp` with
/// `constI32Func`/`fused_cmp_load`/`matchAsciiVreduceCmp`, `matchBitmaskBranch`,
/// `fused_zext_load`, `gp_alu_fused_mem`, `vbin_fused_mem`, `matchBmi1Bls`, `matchAndn`,
/// `matchSmallZeroMemset`, and immediate-folded ALU/shift/mul ops).
fn forEachEffectiveOperand(
    func: *const Func,
    iid: InstId,
    fusion: FusionInfo,
    ctx: anytype,
    comptime visitFn: fn (@TypeOf(ctx), InstId) void,
) void {
    const inst = func.instConst(iid);
    switch (inst.op) {
        .block_param, .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .tls_addr, .arg_addr, .call_arg_addr, .ret_addr, .a64_isb, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_cp_async_ctl, .trap, .unreach => {},
        .load => {
            const bs = scalarByteSize(inst.ty) orelse 8;
            if (!inst.ty.isFloat() and !inst.ty.isVector() and
                matchDirectSymLoad(func, inst.data.load.ptr, inst.data.load.off, bs, fusion.opts.allow_abs_sym_sib) != null)
            {
                // Direct RIP-relative global load reads no GP base register.
            } else {
                const allow_uav = fusion.opts.allow_abs_sym_sib and !inst.ty.isFloat() and !inst.ty.isVector();
                visitReadMemAddr(func, inst.data.load.ptr, inst.data.load.off, fusion.use_counts, allow_uav, ctx, visitFn);
            }
        },
        .vload_ext => visitMemAddr(func, inst.data.vload_ext.ptr, inst.data.vload_ext.off, fusion.use_counts, ctx, visitFn),
        .store => {
            const rmw = fusion.rmw_store_alu[iid.index()];
            const movbe_bs = fusion.movbe_store_bswap[iid.index()];
            const store_val_ty = func.instConst(inst.data.store.val).ty;
            const store_bs = scalarByteSize(store_val_ty) orelse 8;
            const is_direct_rip_store = rmw.alu == .none and movbe_bs == .none and
                !store_val_ty.isFloat() and !store_val_ty.isVector() and
                matchDirectSymStore(func, inst.data.store.ptr, inst.data.store.off, store_bs) != null;
            if (!is_direct_rip_store) {
                visitMemAddr(func, inst.data.store.ptr, inst.data.store.off, fusion.use_counts, ctx, visitFn);
            }
            if (rmw.alu != .none) {
                const alu_ty = func.instConst(rmw.alu).ty;
                const bs = scalarByteSize(alu_ty) orelse 8;
                if (constI32Func(func, rmw.rhs, bs) == null) {
                    visitFn(ctx, rmw.rhs);
                }
            } else if (movbe_bs != .none) {
                visitFn(ctx, func.instConst(movbe_bs).data.un.a);
            } else if (storeImm32(func, inst.data.store.val) == null) {
                visitFn(ctx, inst.data.store.val);
            }
        },
        .memcpy => {
            if (matchSmallConstMemcpy(func, inst, fusion.use_counts)) |m| {
                if (m.len > 0) {
                    visitMemAddr(func, inst.data.mem_op.dst, 0, fusion.use_counts, ctx, visitFn);
                    visitMemAddr(func, inst.data.mem_op.src_or_byte, 0, fusion.use_counts, ctx, visitFn);
                }
            } else {
                visitFn(ctx, inst.data.mem_op.dst);
                visitFn(ctx, inst.data.mem_op.src_or_byte);
                visitFn(ctx, inst.data.mem_op.len);
            }
        },
        .memmove => {
            if (matchSmallConstMemmove(func, inst, fusion.use_counts)) |m| {
                if (m.len > 0) {
                    visitMemAddr(func, inst.data.mem_op.dst, 0, fusion.use_counts, ctx, visitFn);
                    visitMemAddr(func, inst.data.mem_op.src_or_byte, 0, fusion.use_counts, ctx, visitFn);
                }
            } else {
                visitFn(ctx, inst.data.mem_op.dst);
                visitFn(ctx, inst.data.mem_op.src_or_byte);
                visitFn(ctx, inst.data.mem_op.len);
            }
        },
        .memset => {
            if (matchSmallZeroMemset(func, inst, fusion.use_counts)) |m| {
                if (m.len > 0) visitMemAddr(func, inst.data.mem_op.dst, 0, fusion.use_counts, ctx, visitFn);
            } else if (!canEmitCallMemset(func, inst, fusion.opts, fusion.func_has_calls) and matchWideConstZeroMemset(func, inst) != null) {
                visitFn(ctx, inst.data.mem_op.dst);
            } else if (!canEmitCallMemset(func, inst, fusion.opts, fusion.func_has_calls) and matchVarZeroMemset(func, inst)) {
                visitFn(ctx, inst.data.mem_op.dst);
                visitFn(ctx, inst.data.mem_op.len);
            } else {
                visitFn(ctx, inst.data.mem_op.dst);
                visitFn(ctx, inst.data.mem_op.src_or_byte);
                visitFn(ctx, inst.data.mem_op.len);
            }
        },
        .bswap => {
            const src_id = inst.data.un.a;
            if (fusion.fused_bswap_load[src_id.index()]) {
                const ld = func.instConst(src_id);
                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
            } else {
                visitFn(ctx, src_id);
            }
        },
        .zext, .sext => {
            const src_id = inst.data.un.a;
            if (fusion.fused_zext_load[src_id.index()]) {
                const ld = func.instConst(src_id);
                const bs = scalarByteSize(ld.ty) orelse 8;
                const allow_sym = fusion.opts.allow_abs_sym_sib or inst.op == .zext;
                if (!allow_sym or matchDirectSymLoad(func, ld.data.load.ptr, ld.data.load.off, bs, fusion.opts.allow_abs_sym_sib) == null) {
                    visitReadMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, fusion.opts.allow_abs_sym_sib, ctx, visitFn);
                }
            } else {
                visitFn(ctx, src_id);
            }
        },
        .call_indirect => {
            const raw_args = func.extraInsts(inst.data.call.args);
            if (raw_args.len > 0 and fusion.call_mem_ld[iid.index()] == raw_args[0]) {
                const ld = func.instConst(raw_args[0]);
                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
                for (raw_args[1..]) |a| visitFn(ctx, a);
            } else {
                for (raw_args) |a| visitFn(ctx, a);
            }
        },
        .add, .ptr_add, .sub, .bit_and, .bit_or, .bit_xor => {
            const fused_ld = fusion.gp_alu_fused_mem[iid.index()];
            if (fused_ld != .none) {
                const other = if (inst.data.bin.a == fused_ld) inst.data.bin.b else inst.data.bin.a;
                visitFn(ctx, other);
                const ld = func.instConst(fused_ld);
                visitReadMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, fusion.opts.allow_abs_sym_sib, ctx, visitFn);
            } else if (matchBmi1Bls(func, inst, fusion.opts)) |bls| {
                visitFn(ctx, bls.src);
            } else if (matchBzhi(func, inst, fusion.opts, fusion.use_counts)) |bz| {
                visitFn(ctx, bz.src);
                visitFn(ctx, bz.n);
            } else if (matchAndn(func, inst, fusion.opts)) |an| {
                visitFn(ctx, an.not_src);
                visitFn(ctx, an.other);
            } else if (matchBextr(func, fusion.cfg, inst, fusion.opts, fusion.use_counts)) |bx| {
                visitFn(ctx, bx.src);
            } else if (matchLeaSib(func, inst, fusion.use_counts, fusion.gp_alu_fused_mem)) |ls| {
                visitFn(ctx, ls.base);
                visitFn(ctx, ls.index);
            } else {
                visitFn(ctx, inst.data.bin.a);
                const bs = scalarByteSize(inst.ty) orelse 8;
                if (constI32Func(func, inst.data.bin.b, bs) == null) {
                    visitFn(ctx, inst.data.bin.b);
                }
            }
        },
        .mul => {
            visitFn(ctx, inst.data.bin.a);
            const bs = scalarByteSize(inst.ty) orelse 8;
            const can_fold_mul = (inst.ty == .i32 or inst.ty == .i64) and constI32Func(func, inst.data.bin.b, bs) != null;
            if (!can_fold_mul) visitFn(ctx, inst.data.bin.b);
        },
        .shl, .shr_u, .shr_s, .rotl, .rotr => {
            visitFn(ctx, inst.data.bin.a);
            if (func.instConst(inst.data.bin.b).op != .iconst) {
                visitFn(ctx, stripRedundantShiftCount(func, inst, fusion));
            }
        },
        .int_to_ptr => {
            if (func.instConst(inst.data.un.a).op != .iconst) {
                visitFn(ctx, inst.data.un.a);
            }
        },
        .icmp => {
            if (matchAsciiVreduceCmp(func, inst, fusion.opts)) |am| {
                visitFn(ctx, am.vec_id);
            } else {
                const bs = scalarByteSize(func.instConst(inst.data.icmp.a).ty) orelse 8;
                if (constI32Func(func, inst.data.icmp.b, bs) != null) {
                    visitFn(ctx, inst.data.icmp.a);
                } else if (constI32Func(func, inst.data.icmp.a, bs) != null) {
                    visitFn(ctx, inst.data.icmp.b);
                } else {
                    visitFn(ctx, inst.data.icmp.a);
                    visitFn(ctx, inst.data.icmp.b);
                }
            }
        },
        .select => {
            const cond_id = inst.data.select.cond;
            if (matchFpMinMaxSelect(func, inst) != null) {
                // Handled directly by `(v)minss/sd`/`(v)maxss/sd` reading only `t` and `f`.
            } else if (scalarRegClass(inst.ty) == .gp and fusion.fused_cmp[cond_id.index()]) {
                const ci = func.instConst(cond_id);
                if (matchAsciiVreduceCmp(func, ci, fusion.opts)) |am| {
                    visitFn(ctx, am.vec_id);
                } else {
                    const bs = scalarByteSize(func.instConst(ci.data.icmp.a).ty) orelse 8;
                    if (constI32Func(func, ci.data.icmp.b, bs) != null) {
                        visitFn(ctx, ci.data.icmp.a);
                    } else if (constI32Func(func, ci.data.icmp.a, bs) != null) {
                        visitFn(ctx, ci.data.icmp.b);
                    } else {
                        visitFn(ctx, ci.data.icmp.a);
                        visitFn(ctx, ci.data.icmp.b);
                    }
                }
            } else {
                visitFn(ctx, cond_id);
            }
            visitFn(ctx, inst.data.select.t);
            visitFn(ctx, inst.data.select.f);
        },
        .br_if => {
            const cond_id = inst.data.br_if.cond;
            if (matchBitmaskBranch(func, cond_id)) |bt| {
                visitFn(ctx, bt.diff);
                visitFn(ctx, bt.mask);
            } else if (fusion.fused_cmp[cond_id.index()]) {
                const bmi = fusion.br_if_mem_imm[cond_id.index()];
                if (bmi.ld != .none) {
                    const ld = func.instConst(bmi.ld);
                    if (bmi.is_bit_test or matchDirectSymCmpImm(func, ld.data.load.ptr, ld.data.load.off, bmi.byte_size) == null) {
                        visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
                    }
                } else {
                    const ci = func.instConst(cond_id);
                    if (ci.op == .icmp) {
                        if (matchBitTestRegBranch(func, ci, fusion)) |btr| {
                            visitFn(ctx, btr.src);
                            visitFn(ctx, btr.bit_idx);
                        } else if (matchBitTestBranch(func, ci, fusion.use_counts, fusion.gp_alu_fused_mem)) |btb| {
                            visitFn(ctx, btb.src);
                        } else if (matchBtImmBranch(func, ci, fusion.use_counts, fusion.gp_alu_fused_mem)) |btb| {
                            visitFn(ctx, btb.src);
                        } else if (matchAsciiVreduceCmp(func, ci, fusion.opts)) |am| {
                            visitFn(ctx, am.vec_id);
                        } else {
                            const bs = scalarByteSize(func.instConst(ci.data.icmp.a).ty) orelse 8;
                            if (constI32Func(func, ci.data.icmp.b, bs) != null) {
                                visitFn(ctx, ci.data.icmp.a);
                            } else if (constI32Func(func, ci.data.icmp.a, bs) != null) {
                                visitFn(ctx, ci.data.icmp.b);
                            } else if (fusion.fused_cmp_load[ci.data.icmp.b.index()]) {
                                visitFn(ctx, ci.data.icmp.a);
                                const ld = func.instConst(ci.data.icmp.b);
                                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
                            } else if (fusion.fused_cmp_load[ci.data.icmp.a.index()]) {
                                visitFn(ctx, ci.data.icmp.b);
                                const ld = func.instConst(ci.data.icmp.a);
                                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
                            } else {
                                visitFn(ctx, ci.data.icmp.a);
                                visitFn(ctx, ci.data.icmp.b);
                            }
                        }
                    } else {
                        visitFn(ctx, ci.data.fcmp.a);
                        visitFn(ctx, ci.data.fcmp.b);
                    }
                }
            } else {
                visitFn(ctx, cond_id);
            }
            const br = func.getBrIf(inst.data.br_if.payload);
            for (func.extraInsts(br.then_args)) |a| visitFn(ctx, a);
            for (func.extraInsts(br.else_args)) |a| visitFn(ctx, a);
        },
        .vbin => {
            const fused_ld = fusion.vbin_fused_mem[iid.index()];
            if (fused_ld != .none) {
                const other = if (inst.data.vbin.a == fused_ld) inst.data.vbin.b else inst.data.vbin.a;
                visitFn(ctx, other);
                const ld = func.instConst(fused_ld);
                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
            } else {
                visitFn(ctx, inst.data.vbin.a);
                visitFn(ctx, inst.data.vbin.b);
            }
        },
        else => {
            const Wrapper = struct {
                inner: @TypeOf(ctx),
                fn call(w: *@This(), ref: InstId) error{}!void {
                    visitFn(w.inner, ref);
                }
            };
            var w: Wrapper = .{ .inner = ctx };
            func.forEachOperand(inst, &w, error{}, Wrapper.call) catch unreachable;
        },
    }
}

fn computeCrossBlockLiveness(
    gpa: Allocator,
    func: *const Func,
    cfg: *const cfg_mod.Cfg,
    needed: []const bool,
    fusion: FusionInfo,
) Allocator.Error!CrossBlockLiveness {
    const num_insts = func.insts.items.len;
    const num_blocks = func.blocks.items.len;

    const inst_to_bit = try gpa.alloc(u32, num_insts);
    errdefer gpa.free(inst_to_bit);
    @memset(inst_to_bit, CrossBlockLiveness.NONE);

    // 1. Identify only cross-block SSA values (used in a block != defining block).
    var num_cross: u32 = 0;
    const Indexer = struct {
        func: *const Func,
        cur_bid: BlockId,
        inst_to_bit: []u32,
        num_cross: *u32,
        fn visit(s: *@This(), ref: InstId) void {
            if (ref == .none) return;
            if (s.func.instConst(ref).block == s.cur_bid) return;
            if (s.inst_to_bit[ref.index()] == CrossBlockLiveness.NONE) {
                s.inst_to_bit[ref.index()] = s.num_cross.*;
                s.num_cross.* += 1;
            }
        }
    };
    for (cfg.rpo) |bid| {
        var idx: Indexer = .{
            .func = func,
            .cur_bid = bid,
            .inst_to_bit = inst_to_bit,
            .num_cross = &num_cross,
        };
        for (func.blockConst(bid).insts.items) |iid| {
            if (!needed[iid.index()] or fusion.isSkipped(iid)) continue;
            forEachEffectiveOperand(func, iid, fusion, &idx, Indexer.visit);
        }
    }

    if (num_cross == 0) {
        gpa.free(inst_to_bit);
        return .{ .valid = true };
    }

    const words: usize = (@as(usize, num_cross) + 63) >> 6;
    const total_words = std.math.mul(usize, num_blocks, words) catch {
        gpa.free(inst_to_bit);
        return .{ .valid = false };
    };
    if (total_words > CrossBlockLiveness.MAX_WORDS) {
        gpa.free(inst_to_bit);
        return .{ .valid = false };
    }

    const live_out = try gpa.alloc(u64, total_words);
    errdefer gpa.free(live_out);
    @memset(live_out, 0);

    const live_in = try gpa.alloc(u64, total_words);
    defer gpa.free(live_in);
    @memset(live_in, 0);

    const use_set = try gpa.alloc(u64, total_words);
    defer gpa.free(use_set);
    @memset(use_set, 0);

    const def_set = try gpa.alloc(u64, total_words);
    defer gpa.free(def_set);
    @memset(def_set, 0);

    // 2. Populate per-block `use_set` (cross-block uses) and `def_set` (block params + insts).
    const UseSetter = struct {
        func: *const Func,
        cur_bid: BlockId,
        inst_to_bit: []const u32,
        row: []u64,
        fn visit(s: *@This(), ref: InstId) void {
            if (ref == .none) return;
            if (s.func.instConst(ref).block == s.cur_bid) return;
            const bit = s.inst_to_bit[ref.index()];
            if (bit != CrossBlockLiveness.NONE) {
                s.row[bit >> 6] |= (@as(u64, 1) << @intCast(bit & 63));
            }
        }
    };
    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        const base = bid.index() * words;
        const urow = use_set[base .. base + words];
        const drow = def_set[base .. base + words];
        for (blk.params.items) |pid| {
            const bit = inst_to_bit[pid.index()];
            if (bit != CrossBlockLiveness.NONE) {
                drow[bit >> 6] |= (@as(u64, 1) << @intCast(bit & 63));
            }
        }
        var us: UseSetter = .{
            .func = func,
            .cur_bid = bid,
            .inst_to_bit = inst_to_bit,
            .row = urow,
        };
        for (blk.insts.items) |iid| {
            const bit = inst_to_bit[iid.index()];
            if (bit != CrossBlockLiveness.NONE) {
                drow[bit >> 6] |= (@as(u64, 1) << @intCast(bit & 63));
            }
            if (!needed[iid.index()] or fusion.isSkipped(iid)) continue;
            forEachEffectiveOperand(func, iid, fusion, &us, UseSetter.visit);
        }
        // `use_set` only records values defined outside `bid`, so `use_set` and `def_set` are disjoint.
        @memcpy(live_in[base .. base + words], urow);
    }

    // 3. Reverse-RPO backward fixed-point dataflow:
    //      live_out[b] = union_{s in succs(b)} live_in[s]
    //      live_in[b]  = use_set[b] | (live_out[b] & ~def_set[b])
    const SuccUnion = struct {
        live_in: []const u64,
        out_row: []u64,
        words: usize,
        fn add(s: *@This(), target: BlockId, _: ir.ExtraRange) error{}!void {
            const tbase = target.index() * s.words;
            const trow = s.live_in[tbase .. tbase + s.words];
            for (0..s.words) |w| {
                s.out_row[w] |= trow[w];
            }
        }
    };
    var changed = true;
    while (changed) {
        changed = false;
        var ri: usize = cfg.rpo.len;
        while (ri > 0) {
            ri -= 1;
            const bid = cfg.rpo[ri];
            const tid = func.blockConst(bid).terminator() orelse continue;
            const base = bid.index() * words;
            const out_row = live_out[base .. base + words];
            var su: SuccUnion = .{ .live_in = live_in, .out_row = out_row, .words = words };
            func.forEachSuccEdge(func.instConst(tid), &su, error{}, SuccUnion.add) catch unreachable;
            const urow = use_set[base .. base + words];
            const drow = def_set[base .. base + words];
            const in_row = live_in[base .. base + words];
            for (0..words) |w| {
                const new_in = urow[w] | (out_row[w] & ~drow[w]);
                if (new_in != in_row[w]) {
                    in_row[w] = new_in;
                    changed = true;
                }
            }
        }
    }

    return .{
        .inst_to_bit = inst_to_bit,
        .live_out = live_out,
        .words_per_block = words,
        .valid = true,
    };
}

/// Returns true iff `target` is read by any emitted instruction in `blk` strictly after `after_idx`,
/// looking through every folded operand tree (`forEachEffectiveOperand`) and terminator edge args.
fn isUsedLaterInBlock(
    func: *const Func,
    blk: *const ir.Block,
    after_idx: usize,
    target: InstId,
    fusion: FusionInfo,
) bool {
    const Finder = struct {
        target: InstId,
        found: bool = false,
        fn visit(s: *@This(), ref: InstId) void {
            if (ref == s.target) s.found = true;
        }
    };
    var finder: Finder = .{ .target = target };
    for (blk.insts.items[after_idx + 1 ..]) |later_id| {
        if (fusion.isSkipped(later_id)) continue;
        forEachEffectiveOperand(func, later_id, fusion, &finder, Finder.visit);
        if (finder.found) return true;
    }
    return false;
}

const MemAddrMatch = union(enum) {
    stack: struct { slot: ir.SlotId, disp: i32 },
    /// Frame-pointer SIB `[rbp + idx*scale + (slot_disp + disp)]` with ZERO base register.
    /// `disp` is bounded to `[-2^24, +2^24]` so `slot_disp + disp` cannot overflow `i32`.
    stack_sib: struct { slot: ir.SlotId, index: InstId, scale: u8, disp: i32 },
    sib: struct { base: InstId, index: InstId, scale: u8, disp: i32 },
    reg_disp: struct { base: InstId, disp: i32 },
    reg: InstId,
};

fn constI32Func(func: *const Func, id: InstId, byte_size: u8) ?i32 {
    var inst = func.instConst(id);
    if (inst.op == .int_to_ptr) inst = func.instConst(inst.data.un.a);
    if (inst.op != .iconst) return null;
    return fitsI32(inst.data.imm64, byte_size);
}

fn swapICmpCond(c: ICmpCond) ICmpCond {
    return switch (c) {
        .eq => .eq,
        .ne => .ne,
        .ult => .ugt,
        .ule => .uge,
        .ugt => .ult,
        .uge => .ule,
        .slt => .sgt,
        .sle => .sge,
        .sgt => .slt,
        .sge => .sle,
    };
}

/// Matches `x - 1` or `x + (-1)` (wrapping at `ty` width, 32 or 64 bits) and returns `x`.
/// Used by `matchBmi1Bls` for BMI1 `blsr` (`x & (x - 1)`) and `blsmsk` (`x ^ (x - 1)`).
fn matchSubOne(func: *const Func, id: InstId, ty: ScalarType) ?InstId {
    const inst = func.instConst(id);
    if (inst.ty != ty) return null;
    const mask: u64 = if (ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
    if (inst.op == .sub) {
        const b = func.instConst(inst.data.bin.b);
        if (b.op == .iconst and (b.data.imm64 & mask) == 1) return inst.data.bin.a;
    } else if (inst.op == .add) {
        const b = func.instConst(inst.data.bin.b);
        if (b.op == .iconst and (b.data.imm64 & mask) == mask) return inst.data.bin.a;
        const a = func.instConst(inst.data.bin.a);
        if (a.op == .iconst and (a.data.imm64 & mask) == mask) return inst.data.bin.b;
    }
    return null;
}

/// Matches `-x` (`neg(x)` or `sub(0, x)`) at `ty` width and returns `x`.
/// Used by `matchBmi1Bls` for BMI1 `blsi` (`x & -x`).
fn matchNeg(func: *const Func, id: InstId, ty: ScalarType) ?InstId {
    const inst = func.instConst(id);
    if (inst.ty != ty) return null;
    if (inst.op == .neg) return inst.data.un.a;
    if (inst.op == .sub) {
        const mask: u64 = if (ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
        const a = func.instConst(inst.data.bin.a);
        if (a.op == .iconst and (a.data.imm64 & mask) == 0) return inst.data.bin.b;
    }
    return null;
}

/// Matches BMI1 lowest-set-bit idioms on 32/64-bit `bit_and` / `bit_xor` when BMI1 is enabled:
///   - `blsr`:   `x & (x - 1)` or `(x - 1) & x` (reset lowest set bit)
///   - `blsi`:   `x & (-x)`    or `(-x) & x`    (extract lowest set isolated bit)
///   - `blsmsk`: `x ^ (x - 1)` or `(x - 1) ^ x` (mask up to lowest set bit)
///
/// Why safe across blocks: `src` is already a direct operand of `inst`, so it is guaranteed
/// to dominate `inst`, and `DemandHelper` automatically dead-eliminates single-use `sub`/`neg`.
fn matchBmi1Bls(func: *const Func, inst: *const ir.Inst, opts: IselOptions) ?struct { op: X86Op, src: InstId } {
    if (!opts.has_bmi) return null;
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    const a = inst.data.bin.a;
    const b = inst.data.bin.b;
    switch (inst.op) {
        .bit_and => {
            if (matchSubOne(func, b, inst.ty)) |x| {
                if (x == a) return .{ .op = .blsr, .src = a };
            }
            if (matchSubOne(func, a, inst.ty)) |x| {
                if (x == b) return .{ .op = .blsr, .src = b };
            }
            if (matchNeg(func, b, inst.ty)) |x| {
                if (x == a) return .{ .op = .blsi, .src = a };
            }
            if (matchNeg(func, a, inst.ty)) |x| {
                if (x == b) return .{ .op = .blsi, .src = b };
            }
        },
        .bit_xor => {
            if (matchSubOne(func, b, inst.ty)) |x| {
                if (x == a) return .{ .op = .blsmsk, .src = a };
            }
            if (matchSubOne(func, a, inst.ty)) |x| {
                if (x == b) return .{ .op = .blsmsk, .src = b };
            }
        },
        else => {},
    }
    return null;
}

/// Matches BMI1 `andn` (`(~not_src) & other`) on 32/64-bit `bit_and` when BMI1 is enabled.
///
/// Why safe across blocks: if `bit_not(x)` dominates `bit_and`, then `x` also dominates
/// `bit_and`, so replacing `bit_and(bit_not(x), y)` with 3-address `andn(x, y)` preserves
/// SSA dominance and lets DemandHelper dead-eliminate single-use `bit_not` instructions.
fn matchAndn(func: *const Func, inst: *const ir.Inst, opts: IselOptions) ?struct { not_src: InstId, other: InstId } {
    if (!opts.has_bmi or inst.op != .bit_and) return null;
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    const a_inst = func.instConst(inst.data.bin.a);
    if (a_inst.op == .bit_not and a_inst.ty == inst.ty) {
        return .{ .not_src = a_inst.data.un.a, .other = inst.data.bin.b };
    }
    const b_inst = func.instConst(inst.data.bin.b);
    if (b_inst.op == .bit_not and b_inst.ty == inst.ty) {
        return .{ .not_src = b_inst.data.un.a, .other = inst.data.bin.a };
    }
    return null;
}

/// Extracts `(index, signed_delta)` from 64-bit `add(idx, c)`, `add(c, idx)`, or `sub(idx, c)`.
fn matchIndexDelta(func: *const Func, id: InstId) ?struct { index: InstId, delta: i64 } {
    const inst = func.instConst(id);
    if (inst.ty != .i64) return null;
    if (inst.op == .add) {
        if (constI32Func(func, inst.data.bin.b, 8)) |c| {
            return .{ .index = inst.data.bin.a, .delta = c };
        }
        if (constI32Func(func, inst.data.bin.a, 8)) |c| {
            return .{ .index = inst.data.bin.b, .delta = c };
        }
    } else if (inst.op == .sub) {
        if (constI32Func(func, inst.data.bin.b, 8)) |c| {
            return .{ .index = inst.data.bin.a, .delta = -@as(i64, c) };
        }
    }
    return null;
}

/// Returns true when peeling `delta_id = add/sub(base_idx, c)` into an SIB displacement
/// would extend `base_idx`'s live range past its only use while `delta_id` is already live
/// elsewhere (e.g. rotated pre-increment search loops `i_next = i + 1; load a[i_next]; br_if(..., i_next)`).
/// Leaving `delta_id` unpeeled lets `add/sub` update `base_idx` in-place (`addq $1, %rbx`)
/// and lets the load index `delta_id` at `disp=0` (`movq (%rdx,%rbx,8)`), avoiding `leaq`
/// plus a backedge register copy and unconditional `jmp`.
inline fn shouldSkipIndexDeltaPeel(delta_id: InstId, base_idx: InstId, use_counts: []const u32) bool {
    return use_counts[delta_id.index()] > 1 and use_counts[base_idx.index()] == 1;
}

const ScaledShiftMatch = struct { index: InstId, scale: u8, disp: i32 };

/// Matches scaled offset `shl(idx_or_add_sub, k)` (`k in 1..3`) folding any constant index
/// offset `±c` into `disp64 = base_off64 + delta * (1 << k)` if it fits in signed `i32`.
/// Never peels `sh_a` when `gp_alu_fused_mem` claimed `sh_a` (belt-and-suspenders against
/// crashing on a dead fused load vreg).
fn matchScaledShiftOpt(
    func: *const Func,
    off_id: InstId,
    base_off64: i64,
    use_counts: []const u32,
    gp_alu_fused_mem: ?[]const InstId,
) ?ScaledShiftMatch {
    const off_inst = func.instConst(off_id);
    if (off_inst.op != .shl or off_inst.ty != .i64) return null;
    const sh_k = func.instConst(off_inst.data.bin.b);
    if (sh_k.op != .iconst or sh_k.data.imm64 < 1 or sh_k.data.imm64 > 3) return null;
    const shift: u3 = @intCast(sh_k.data.imm64);
    const scale: u8 = @as(u8, 1) << shift;
    const sh_a = off_inst.data.bin.a;
    const sh_a_fused = if (gp_alu_fused_mem) |fm| fm[sh_a.index()] != .none else false;
    if (!sh_a_fused) {
        if (matchIndexDelta(func, sh_a)) |id_delta| {
            if (!shouldSkipIndexDeltaPeel(sh_a, id_delta.index, use_counts)) {
                const scaled_c: i64 = id_delta.delta * @as(i64, scale);
                const sum64: i64 = base_off64 + scaled_c;
                if (sum64 >= std.math.minInt(i32) and sum64 <= std.math.maxInt(i32)) {
                    return .{ .index = id_delta.index, .scale = scale, .disp = @intCast(sum64) };
                }
            }
        }
    }
    if (base_off64 >= std.math.minInt(i32) and base_off64 <= std.math.maxInt(i32)) {
        return .{ .index = sh_a, .scale = scale, .disp = @intCast(base_off64) };
    }
    return null;
}

fn matchScaledShift(func: *const Func, off_id: InstId, base_off64: i64, use_counts: []const u32) ?ScaledShiftMatch {
    return matchScaledShiftOpt(func, off_id, base_off64, use_counts, null);
}

/// Matches 64-bit / pointer scaled-index address arithmetic `ptr_add(base, shl(idx ± c, k))`
/// (or commutative `add`) with `k in 1..3`, folding both the shift and add into a single
/// x86_64 `lea dst, [base + idx*scale + disp]` (`X86Op.lea_sib`).
fn matchLeaSib(
    func: *const Func,
    inst: *const ir.Inst,
    use_counts: []const u32,
    gp_alu_fused_mem: []const InstId,
) ?struct { base: InstId, index: InstId, scale: u8, disp: i32 } {
    if (inst.ty != .ptr and inst.ty != .i64) return null;
    if (inst.op != .ptr_add and inst.op != .add) return null;
    if (matchScaledShiftOpt(func, inst.data.bin.b, 0, use_counts, gp_alu_fused_mem)) |sc| {
        return .{ .base = inst.data.bin.a, .index = sc.index, .scale = sc.scale, .disp = sc.disp };
    }
    if (inst.op == .add) {
        if (matchScaledShiftOpt(func, inst.data.bin.a, 0, use_counts, gp_alu_fused_mem)) |sc| {
            return .{ .base = inst.data.bin.b, .index = sc.index, .scale = sc.scale, .disp = sc.disp };
        }
    }
    return null;
}

/// Unwraps `stack_addr(slot, off0)` or `ptr_add(stack_addr(slot, off0), iconst d)` into
/// `(slot, total_disp)` when `slot_off + d + extra_disp64` lies in `[-2^24, +2^24]`.
///
/// Why: `frame_layout` bounds every local slot displacement to `[-256 KiB, -1]`, so
/// capping the folded offset at `±16 MiB` guarantees `slot_disps[slot] + disp` fits
/// safely inside signed `i32` with >2 GiB headroom (no `r10` fallback needed in `emit_mir`).
/// Larger displacements return `null`, cleanly falling back to `lea` + reg-base `.sib`.
fn matchStackBase(func: *const Func, base_id: InstId, extra_disp64: i64) ?struct { slot: ir.SlotId, disp: i32 } {
    const max_stack_sib_disp: i64 = 1 << 24;
    const base_inst = func.instConst(base_id);
    if (base_inst.op == .stack_addr) {
        if (base_inst.data.slot_off.off > std.math.maxInt(i32)) return null;
        const sum64: i64 = @as(i64, @intCast(base_inst.data.slot_off.off)) + extra_disp64;
        if (sum64 >= -max_stack_sib_disp and sum64 <= max_stack_sib_disp) {
            return .{ .slot = base_inst.data.slot_off.slot, .disp = @intCast(sum64) };
        }
        return null;
    }
    if (base_inst.op == .ptr_add) {
        const off_i = func.instConst(base_inst.data.bin.b);
        if (off_i.op == .iconst) {
            if (fitsI32(off_i.data.imm64, 8)) |d| {
                const inner = func.instConst(base_inst.data.bin.a);
                if (inner.op == .stack_addr and inner.data.slot_off.off <= std.math.maxInt(i32)) {
                    const sum64: i64 = @as(i64, @intCast(inner.data.slot_off.off)) + @as(i64, d) + extra_disp64;
                    if (sum64 >= -max_stack_sib_disp and sum64 <= max_stack_sib_disp) {
                        return .{ .slot = inner.data.slot_off.slot, .disp = @intCast(sum64) };
                    }
                }
            }
        }
    }
    return null;
}

fn matchSibOrStackSib(
    func: *const Func,
    base: InstId,
    index: InstId,
    scale: u8,
    disp: i32,
) MemAddrMatch {
    if (matchStackBase(func, base, disp)) |sb| {
        return .{ .stack_sib = .{
            .slot = sb.slot,
            .index = index,
            .scale = scale,
            .disp = sb.disp,
        } };
    }
    return .{ .sib = .{
        .base = base,
        .index = index,
        .scale = scale,
        .disp = disp,
    } };
}

fn matchMemAddr(func: *const Func, ptr_id: InstId, base_off: i32, use_counts: []const u32) MemAddrMatch {
    return matchMemAddrDepth(func, ptr_id, base_off, use_counts, 0);
}

fn matchMemAddrDepth(func: *const Func, ptr_id: InstId, base_off: i32, use_counts: []const u32, depth: u8) MemAddrMatch {
    const ptr_inst = func.instConst(ptr_id);
    if (ptr_inst.op == .stack_addr) {
        if (ptr_inst.data.slot_off.off <= std.math.maxInt(i32)) {
            if (std.math.add(i32, @intCast(ptr_inst.data.slot_off.off), base_off)) |total_disp| {
                if (total_disp >= 0 and total_disp <= (1 << 24)) {
                    return .{ .stack = .{ .slot = ptr_inst.data.slot_off.slot, .disp = total_disp } };
                }
            } else |_| {}
        }
        return .{ .reg = ptr_id };
    }
    if (ptr_inst.op == .ptr_add) {
        var pa_base = ptr_inst.data.bin.a;
        const pa_off = ptr_inst.data.bin.b;
        const off_inst = func.instConst(pa_off);
        var eff_base_off: i32 = base_off;

        // Pattern 1: `ptr_add(base, iconst d)` -> `[base + base_off + d]` (or stack slot / nested SIB!)
        if (off_inst.op == .iconst) {
            if (fitsI32(off_inst.data.imm64, 8)) |d| {
                if (std.math.add(i32, base_off, d)) |total_disp| {
                    const base_inst = func.instConst(pa_base);
                    if (base_inst.op == .stack_addr and base_inst.data.slot_off.off <= std.math.maxInt(i32)) {
                        if (std.math.add(i32, @intCast(base_inst.data.slot_off.off), total_disp)) |slot_disp| {
                            if (slot_disp >= 0 and slot_disp <= (1 << 24)) {
                                return .{ .stack = .{ .slot = base_inst.data.slot_off.slot, .disp = slot_disp } };
                            }
                        } else |_| {}
                    }
                    // Fold `ptr_add(ptr_add(stack_addr_or_base, idx * scale), iconst d)` into
                    // a single `.stack_sib` / `.sib` / `.stack` / `.reg_disp` with combined displacement.
                    if (depth == 0 and base_inst.op == .ptr_add) {
                        const sub = matchMemAddrDepth(func, pa_base, total_disp, use_counts, 1);
                        switch (sub) {
                            .stack, .stack_sib, .sib, .reg_disp => return sub,
                            .reg => {},
                        }
                    }
                    return .{ .reg_disp = .{ .base = pa_base, .disp = total_disp } };
                } else |_| {}
            }
            return .{ .reg = ptr_id };
        }

        // Unwrap inner struct-field constant offset: `ptr_add(ptr_add(base, iconst d), idx*scale)`
        // (e.g. `&owner->arr[i]` -> `mov %rsi, 0x28(%rdi,%rax,1)` with zero `lea`).
        // Keep `sym_addr` displacements exceeding `±16 MiB` unwrapped to match `matchStaticSymSib`.
        if (depth == 0) {
            const base_inst = func.instConst(pa_base);
            if (base_inst.op == .ptr_add) {
                const inner_off = func.instConst(base_inst.data.bin.b);
                if (inner_off.op == .iconst) {
                    if (fitsI32(inner_off.data.imm64, 8)) |d| {
                        if (std.math.add(i32, base_off, d)) |combined| {
                            const inner_base = func.instConst(base_inst.data.bin.a);
                            const sym_ok = inner_base.op != .sym_addr or (combined >= -(1 << 24) and combined <= (1 << 24));
                            if (sym_ok) {
                                pa_base = base_inst.data.bin.a;
                                eff_base_off = combined;
                            }
                        } else |_| {}
                    }
                }
            }
        }

        // Pattern 2: `ptr_add(base, shl(idx_or_add_sub, k))` with `k in 1..3`
        // -> `[base + idx*(1<<k) + base_off ± c*(1<<k)]` (or `[rbp + idx*(1<<k) + disp]`)
        if (matchScaledShift(func, pa_off, eff_base_off, use_counts)) |sc| {
            return matchSibOrStackSib(func, pa_base, sc.index, sc.scale, sc.disp);
        }

        // Pattern 3: `ptr_add(base, add/sub(X, c))` -> folds nested `shl(add/sub(idx, d), k)`
        // or flat `[base + X*1 + base_off ± c]` (or `[rbp + X*1 + disp]`).
        if (matchIndexDelta(func, pa_off)) |outer| {
            const outer_disp64: i64 = @as(i64, eff_base_off) + outer.delta;
            if (matchScaledShift(func, outer.index, outer_disp64, use_counts)) |sc| {
                return matchSibOrStackSib(func, pa_base, sc.index, sc.scale, sc.disp);
            }
            if (!shouldSkipIndexDeltaPeel(pa_off, outer.index, use_counts) and
                outer_disp64 >= std.math.minInt(i32) and outer_disp64 <= std.math.maxInt(i32))
            {
                return matchSibOrStackSib(func, pa_base, outer.index, 1, @intCast(outer_disp64));
            }
        }

        // Pattern 4: `ptr_add(base, idx)` -> `[base + idx*1 + base_off]` (or `[rbp + idx*1 + disp]`)
        if (off_inst.ty == .i64) {
            return matchSibOrStackSib(func, pa_base, pa_off, 1, eff_base_off);
        }
    }
    return .{ .reg = ptr_id };
}

/// Matches a direct static `.uav` or non-extern `.nav` SIB read address
/// `[sym + idx*scale + disp]` (supporting both `ptr_add(ptr_add(sym, idx*scale), const_off)`
/// and `ptr_add(ptr_add(sym, const_off), idx*scale)` with `disp` bounded to `[-16 MiB, +16 MiB]`).
///
/// Only called for read-only instructions with NO trailing immediate operand (`load`,
/// `zext(load)`, `gp_alu_mem`) on non-PIC small-model ELF targets (`allow_abs_sym_sib`),
/// so `Emit.zig`'s `R_X86_64_32S` relocation at `end_offset - 4` with `r_addend = disp` is exact.
fn matchStaticSymSib(
    func: *const Func,
    ptr_id: InstId,
    base_off: i32,
    use_counts: []const u32,
) ?struct { sym_kind: ir.SymKind, sym_id: u32, index: InstId, scale: u8, disp: i32 } {
    const max_sym_sib_disp: i32 = 1 << 24;
    switch (matchMemAddr(func, ptr_id, base_off, use_counts)) {
        .sib => |s| {
            var sym_inst = func.instConst(s.base);
            var total_disp: i32 = s.disp;
            // Also unwrap inner constant offset: `ptr_add(ptr_add(sym_addr, const_off), idx*scale)`.
            if (sym_inst.op == .ptr_add) {
                const off_i = func.instConst(sym_inst.data.bin.b);
                if (off_i.op == .iconst) {
                    if (fitsI32(off_i.data.imm64, 8)) |d| {
                        total_disp = std.math.add(i32, total_disp, d) catch return null;
                        sym_inst = func.instConst(sym_inst.data.bin.a);
                    }
                }
            }
            if (total_disp < -max_sym_sib_disp or total_disp > max_sym_sib_disp) return null;
            if (sym_inst.op == .sym_addr and
                (sym_inst.data.sym.kind == .uav or
                    (sym_inst.data.sym.kind == .nav and !sym_inst.data.sym.is_extern)))
            {
                return .{
                    .sym_kind = sym_inst.data.sym.kind,
                    .sym_id = sym_inst.data.sym.id,
                    .index = s.index,
                    .scale = s.scale,
                    .disp = total_disp,
                };
            }
            return null;
        },
        else => return null,
    }
}

/// Per-block deduplication cache entry mapping a BMI1 `bextr` `(ctrl, bs)` pair to the
/// hoisted/rematerializable GP VReg holding its `mov_imm` control word in the current block,
/// avoiding duplicate preheader constants when multiple extracts share the same slice (e.g. CRC32C).
const BextrCtrlEntry = struct {
    ctrl: u16 = 0,
    bs: u8 = 0,
    vreg: VReg = .none,
};

const Ctx = struct {
    gpa: Allocator,
    func: *const Func,
    cfg: *const cfg_mod.Cfg,
    out: *IselResult,
    inst_vreg: []const VReg,
    fused_cmp: []const bool,
    fused_zext_load: []const bool,
    fused_cmp_load: []const bool,
    fused_bswap_load: []const bool,
    movbe_store_bswap: []const InstId,
    br_if_mem_imm: []const BrIfMemImm,
    vbin_fused_mem: []const InstId,
    gp_alu_fused_mem: []const InstId,
    rmw_store_match: []const RmwStoreInfo,
    call_mem_ld: []const InstId,
    use_counts: []const u32,
    fused_mul_partner: []const InstId,
    fusion: FusionInfo,
    liveness: *const CrossBlockLiveness,
    opts: IselOptions,
    func_allows_tail_call: bool = false,
    func_has_calls: bool = false,
    bextr_cache_mb: MBlockId = .none,
    bextr_cache: [8]BextrCtrlEntry = @splat(.{}),
    bextr_cache_len: usize = 0,

    /// Returns a block-deduplicated GP VReg holding BMI1 `bextr` control word `(len << 8) | start`,
    /// marked `is_remat + is_hoistable` so `mach_licm` hoists it once into the loop preheader
    /// and `regalloc` can rematerialize it cheaply under extreme register pressure.
    fn getOrEmitBextrCtrl(self: *Ctx, mb: MBlockId, ctrl: u16, bs: u8) Allocator.Error!VReg {
        if (self.bextr_cache_mb != mb) {
            self.bextr_cache_mb = mb;
            self.bextr_cache_len = 0;
        }
        for (self.bextr_cache[0..self.bextr_cache_len]) |e| {
            if (e.ctrl == ctrl and e.bs == bs) return e.vreg;
        }
        const vf = &self.out.vfunc;
        const v_ctrl = try vf.addVReg(self.gpa, .gp, bs);
        const payload = try self.addImm64(@as(u64, ctrl));
        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
            .{ .vreg = v_ctrl, .kind = .def },
        }, .{
            .flags = .{ .is_remat = true, .is_hoistable = true },
            .payload = payload,
        });
        if (self.bextr_cache_len < self.bextr_cache.len) {
            self.bextr_cache[self.bextr_cache_len] = .{ .ctrl = ctrl, .bs = bs, .vreg = v_ctrl };
            self.bextr_cache_len += 1;
        }
        return v_ctrl;
    }

    /// Decides whether a commutative 2-address op (`dst = op(a, b)`) should swap operands so
    /// `dst` ties to `b` instead of `a`. Swaps ONLY when `a` is still live after this
    /// instruction (later in `blk` or in `live_out[cur_bid]`) and `b` is dead.
    fn shouldSwapTied(
        self: *const Ctx,
        cur_bid: BlockId,
        blk: *const ir.Block,
        inst_idx: usize,
        a: InstId,
        b: InstId,
    ) bool {
        const a_later = isUsedLaterInBlock(self.func, blk, inst_idx, a, self.fusion);
        const b_later = isUsedLaterInBlock(self.func, blk, inst_idx, b, self.fusion);
        if (self.liveness.valid) {
            const a_live = a_later or self.liveness.isLiveOut(cur_bid, a);
            const b_live = b_later or self.liveness.isLiveOut(cur_bid, b);
            return a_live and !b_live;
        }
        return (a_later and !b_later) or
            (!a_later and !b_later and
                self.use_counts[a.index()] > 1 and self.use_counts[b.index()] == 1);
    }

    fn vregOf(self: *const Ctx, id: InstId) VReg {
        const v = self.inst_vreg[id.index()];
        assert(v != .none);
        return v;
    }

    fn constI32(self: *const Ctx, id: InstId, byte_size: u8) ?i32 {
        return constI32Func(self.func, id, byte_size);
    }

    fn addImm64(self: *Ctx, val: u64) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.imms64.items.len);
        try self.out.imms64.append(self.gpa, val);
        return idx;
    }

    fn addMemOp(self: *Ctx, m: MemOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.mem_ops.items.len);
        try self.out.mem_ops.append(self.gpa, m);
        return idx;
    }

    fn addStoreImmOp(self: *Ctx, s: StoreImmOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.store_imm_ops.items.len);
        try self.out.store_imm_ops.append(self.gpa, s);
        return idx;
    }

    /// Attempts to lower a `.call`/`.call_indirect` immediately followed by either `.ret`
    /// OR a bare `.jmp(ret_bb, args)` into a single-instruction `ret` block (`ret_bb.insts.len == 1`)
    /// into a sibling tail call (`X86Op.tail_call_nav` / `X86Op.tail_call_indirect`), returning
    /// `true` iff both instructions were consumed.
    ///
    /// Why: Eliminates call/return overhead and stack-frame setup on hot C-ABI dispatchers
    /// (`palloc`, `AllocSetAlloc`, `MemoryContextAlloc`, `MemoryContextReset` sharing an early-return
    /// `ret` block). Fails closed (returning `false` so normal `call; ret/jmp` lowering runs)
    /// whenever calling conventions mismatch, return types differ, Win64 shadow-space/SEH applies,
    /// `ret_bb` performs any work before returning, or an `.auto` indirect call exhausts all
    /// caller-saved GP registers.
    fn tryLowerTailCall(self: *Ctx, mb: MBlockId, call_id: InstId, term_id: InstId) IselError!bool {
        if (!self.func_allows_tail_call) return false;
        const call_inst = self.func.instConst(call_id);
        const term_inst = self.func.instConst(term_id);
        if (call_inst.op != .call and call_inst.op != .call_indirect) return false;

        const is_indirect = call_inst.op == .call_indirect;
        if (!is_indirect and call_inst.data.call.sym_kind != .nav) return false;
        if (call_inst.data.call.flags.is_a64_sret) return false;

        // Require exact matching return arity and scalar type (void or single value returned directly),
        // either via immediate `.ret` or via `.jmp(ret_bb, args)` into a bare return-only block.
        switch (term_inst.op) {
            .ret => {
                const ret_vals = self.func.extraInsts(term_inst.data.ret.vals);
                if (call_inst.ty == .void) {
                    if (ret_vals.len != 0 or self.func.ret_types.items.len != 0) return false;
                } else {
                    if (ret_vals.len != 1 or ret_vals[0] != call_id) return false;
                    if (self.func.ret_types.items.len != 1 or self.func.ret_types.items[0] != call_inst.ty) return false;
                    if (self.use_counts[call_id.index()] != 1) return false;
                }
            },
            .jmp => {
                const target_bb = term_inst.data.jmp.target;
                if (target_bb == BlockId.fromIndex(0)) return false;
                const ret_blk = self.func.blockConst(target_bb);
                if (ret_blk.insts.items.len != 1) return false;
                const ret_inst = self.func.instConst(ret_blk.insts.items[0]);
                if (ret_inst.op != .ret) return false;
                const jmp_args = self.func.extraInsts(term_inst.data.jmp.args);
                const ret_vals = self.func.extraInsts(ret_inst.data.ret.vals);
                if (call_inst.ty == .void) {
                    if (ret_vals.len != 0 or self.func.ret_types.items.len != 0) return false;
                    if (jmp_args.len != 0 or ret_blk.params.items.len != 0) return false;
                } else {
                    if (self.func.ret_types.items.len != 1 or self.func.ret_types.items[0] != call_inst.ty) return false;
                    if (self.use_counts[call_id.index()] != 1) return false;
                    if (ret_vals.len != 1 or jmp_args.len != 1 or ret_blk.params.items.len != 1) return false;
                    if (ret_vals[0] != ret_blk.params.items[0] or jmp_args[0] != call_id) return false;
                }
            },
            else => return false,
        }

        // Strict calling-convention match (never across CCs, never Win64 due to shadow space/SEH).
        const is_sysv_call = call_inst.data.call.cc == @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const is_auto_call = call_inst.data.call.cc == @backingInt(std.builtin.CallingConvention.Tag.auto);
        const cc_matches = switch (self.func.abi_cc) {
            .sysv => is_sysv_call,
            .auto => is_auto_call,
            .win64, .aapcs64 => false,
        };
        if (!cc_matches) return false;

        const sysv_varargs = call_inst.data.call.sysv_varargs_fp_count;
        if (sysv_varargs != .none) {
            if (!is_sysv_call or sysv_varargs.count().? > 8) return false;
        }

        const raw_args = self.func.extraInsts(call_inst.data.call.args);
        if (is_indirect and raw_args.len == 0) return false;
        const call_args = if (is_indirect) raw_args[1..] else raw_args;
        const call_int_regs: []const mach.PhysReg = if (is_sysv_call)
            &xtarget.sysv_int_param_regs
        else if (self.opts.use_sysv_auto_regs)
            &xtarget.auto_int_param_regs_kernel
        else
            &xtarget.auto_int_param_regs;

        // Pre-validate argument register counts before appending operands.
        var gp_i: usize = 0;
        var fp_i: usize = 0;
        for (call_args) |arg_id| {
            const arg_rc = scalarRegClass(self.func.instConst(arg_id).ty) orelse return false;
            switch (arg_rc) {
                .gp => {
                    if (gp_i >= call_int_regs.len) return false;
                    gp_i += 1;
                },
                .fp => {
                    if (fp_i >= xtarget.auto_sse_param_regs.len) return false;
                    fp_i += 1;
                },
            }
        }
        if (sysv_varargs.count()) |fp_n| {
            if (fp_n < fp_i) return false;
        }

        // Indirect tail call fused with a single-use 64-bit `.load` -> `jmp *mem` (`tail_call_indirect_mem`).
        const fused_call_ld = if (is_indirect and self.call_mem_ld[call_id.index()] == raw_args[0])
            self.func.instConst(raw_args[0])
        else
            null;
        if (fused_call_ld) |ld| {
            const addr = matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts);
            var mem_op: MemOp = .{ .byte_size = 8 };
            var addr_vregs: [2]VReg = undefined;
            var addr_len: usize = 0;
            switch (addr) {
                .reg => |r| {
                    mem_op.disp = ld.data.load.off;
                    addr_vregs[0] = self.vregOf(r);
                    addr_len = 1;
                },
                .reg_disp => |rd| {
                    mem_op.disp = rd.disp;
                    addr_vregs[0] = self.vregOf(rd.base);
                    addr_len = 1;
                },
                .sib => |s| {
                    mem_op.disp = s.disp;
                    mem_op.scale = s.scale;
                    mem_op.is_fp = true; // marks SIB addressing for `tail_call_indirect_mem`
                    addr_vregs[0] = self.vregOf(s.base);
                    addr_vregs[1] = self.vregOf(s.index);
                    addr_len = 2;
                },
                .stack, .stack_sib => unreachable,
            }
            var free_cs: [2]mach.PhysReg = undefined;
            if (is_sysv_call) {
                if (sysv_varargs == .none) {
                    free_cs = .{ xtarget.gp.rax, xtarget.gp.r11 };
                } else {
                    assert(addr_len == 1);
                    free_cs = .{ xtarget.gp.r11, .none };
                }
            } else {
                free_cs = .{ call_int_regs[call_int_regs.len - 1], if (addr_len == 2) call_int_regs[call_int_regs.len - 2] else .none };
            }
            var mem_ops_list: std.ArrayListUnmanaged(Operand) = .empty;
            defer mem_ops_list.deinit(self.gpa);
            for (addr_vregs[0..addr_len], 0..) |vr, ai| {
                try mem_ops_list.append(self.gpa, .{
                    .vreg = vr,
                    .kind = .use,
                    .constraint = .{ .fixed = free_cs[ai] },
                });
            }
            gp_i = 0;
            fp_i = 0;
            for (call_args) |arg_id| {
                const arg_rc = scalarRegClass(self.func.instConst(arg_id).ty).?;
                const preg = switch (arg_rc) {
                    .gp => blk: {
                        const r = call_int_regs[gp_i];
                        gp_i += 1;
                        break :blk r;
                    },
                    .fp => blk: {
                        const r = xtarget.auto_sse_param_regs[fp_i];
                        fp_i += 1;
                        break :blk r;
                    },
                };
                try mem_ops_list.append(self.gpa, .{
                    .vreg = self.vregOf(arg_id),
                    .kind = .use,
                    .constraint = .{ .fixed = preg },
                });
            }
            const mem_idx = try self.addMemOp(mem_op);
            _ = try self.out.vfunc.appendInst(self.gpa, mb, @backingInt(X86Op.tail_call_indirect_mem), mem_ops_list.items, .{
                .flags = .{ .is_terminator = true, .is_ret = true },
                .payload = encodeCallIndirectMemPayload(mem_idx, sysv_varargs),
            });
            return true;
        }

        // Indirect tail call MUST pin its target pointer to a caller-saved GP register that
        // neither overlaps any argument register nor gets overwritten by epilogue `pop`s or `%al`.
        const indirect_reg: mach.PhysReg = if (is_indirect) blk_reg: {
            if (is_sysv_call) {
                break :blk_reg if (sysv_varargs == .none) xtarget.gp.rax else xtarget.gp.r11;
            }
            // `.auto`: last unused caller-saved int param register (fails closed if all 8 used).
            if (gp_i >= call_int_regs.len) return false;
            break :blk_reg call_int_regs[call_int_regs.len - 1];
        } else .none;

        var ops: std.ArrayListUnmanaged(Operand) = .empty;
        defer ops.deinit(self.gpa);
        if (is_indirect) {
            try ops.append(self.gpa, .{
                .vreg = self.vregOf(raw_args[0]),
                .kind = .use,
                .constraint = .{ .fixed = indirect_reg },
            });
        }
        gp_i = 0;
        fp_i = 0;
        for (call_args) |arg_id| {
            const arg_rc = scalarRegClass(self.func.instConst(arg_id).ty).?;
            const preg = switch (arg_rc) {
                .gp => blk: {
                    const r = call_int_regs[gp_i];
                    gp_i += 1;
                    break :blk r;
                },
                .fp => blk: {
                    const r = xtarget.auto_sse_param_regs[fp_i];
                    fp_i += 1;
                    break :blk r;
                },
            };
            try ops.append(self.gpa, .{
                .vreg = self.vregOf(arg_id),
                .kind = .use,
                .constraint = .{ .fixed = preg },
            });
        }

        const vf = &self.out.vfunc;
        if (is_indirect) {
            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.tail_call_indirect), ops.items, .{
                .flags = .{ .is_terminator = true, .is_ret = true },
                .payload = encodeCallIndirectVarArgs(sysv_varargs),
            });
        } else {
            const nav_idx: u32 = @intCast(self.out.call_navs.items.len);
            try self.out.call_navs.append(self.gpa, .{
                .nav_id = call_inst.data.call.sym_id,
                .sysv_varargs_fp_count = sysv_varargs,
            });
            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.tail_call_nav), ops.items, .{
                .flags = .{ .is_terminator = true, .is_ret = true },
                .payload = nav_idx,
            });
        }
        return true;
    }

    fn addVecMemOp(self: *Ctx, m: VecMemOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.vbin_mem_ops.items.len);
        try self.out.vbin_mem_ops.append(self.gpa, m);
        return idx;
    }

    fn addVecLoadExtOp(self: *Ctx, m: VecLoadExtOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.vload_ext_ops.items.len);
        try self.out.vload_ext_ops.append(self.gpa, m);
        return idx;
    }

    fn addGpAluMemOp(self: *Ctx, m: GpAluMemOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.gp_alu_mem_ops.items.len);
        try self.out.gp_alu_mem_ops.append(self.gpa, m);
        return idx;
    }

    fn addGpRmwMemOp(self: *Ctx, m: GpRmwMemOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.gp_rmw_mem_ops.items.len);
        try self.out.gp_rmw_mem_ops.append(self.gpa, m);
        return idx;
    }

    fn addCmpOp(self: *Ctx, c: CmpOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.cmp_ops.items.len);
        try self.out.cmp_ops.append(self.gpa, c);
        return idx;
    }

    fn addCastOp(self: *Ctx, c: CastOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.cast_ops.items.len);
        try self.out.cast_ops.append(self.gpa, c);
        return idx;
    }

    fn addEdgeFromRange(self: *Ctx, mb: MBlockId, target: BlockId, args_range: ir.ExtraRange) Allocator.Error!void {
        const ir_args = self.func.extraInsts(args_range);
        var vargs: std.ArrayListUnmanaged(VReg) = .empty;
        defer vargs.deinit(self.gpa);
        try vargs.ensureTotalCapacity(self.gpa, ir_args.len);
        for (ir_args) |a| vargs.appendAssumeCapacity(self.vregOf(a));
        try self.out.vfunc.addEdge(self.gpa, mb, MBlockId.fromIndex(target.index()), vargs.items);
    }

    /// Emits a synthesized 3-argument C ABI memory helper call (`call_memcpy`, `call_memmove`,
    /// or `call_memset`) with exact SysV/Win64 arg registers, clobber masks, and Win64 32-byte
    /// shadow space.
    fn emitCAbiMemCall(
        self: *Ctx,
        mb: MBlockId,
        xop: X86Op,
        dst_v: VReg,
        arg1_v: VReg,
        len_v: VReg,
        skip_zext_arg1: bool,
    ) Allocator.Error!void {
        const is_win64_target = self.opts.c_abi_is_win64 or self.func.abi_cc == .win64;
        const arg_regs: [3]mach.PhysReg = if (is_win64_target)
            .{ xtarget.gp.rcx, xtarget.gp.rdx, xtarget.gp.r8 }
        else
            .{ xtarget.gp.rdi, xtarget.gp.rsi, xtarget.gp.rdx };
        const clobbers_gp = if (is_win64_target)
            xtarget.win64_call_clobbers_gp
        else
            xtarget.sysv_call_clobbers_gp;
        self.out.has_calls = true;
        if (self.out.outgoing_calls == .none) {
            self.out.outgoing_calls = .c_abi_only;
        }
        if (is_win64_target) {
            self.out.min_call_stack_bytes = @max(self.out.min_call_stack_bytes, 32);
        }
        const payload: u32 = if (xop == .call_memset)
            @as(u32, @intFromBool(is_win64_target)) | (@as(u32, @intFromBool(skip_zext_arg1)) << 1)
        else
            0;
        _ = try self.out.vfunc.appendInst(self.gpa, mb, @backingInt(xop), &.{
            .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = arg_regs[0] } },
            .{ .vreg = arg1_v, .kind = .use, .constraint = .{ .fixed = arg_regs[1] } },
            .{ .vreg = len_v, .kind = .use, .constraint = .{ .fixed = arg_regs[2] } },
        }, .{
            .flags = .{ .is_call = true },
            .payload = payload,
            .clobbers_gp = clobbers_gp,
            .clobbers_fp = xtarget.auto_call_clobbers_fp,
        });
    }

    fn lowerLoadInto(self: *Ctx, mb: MBlockId, dst: VReg, inst: *const ir.Inst) IselError!void {
        return self.lowerLoadIntoSigned(mb, dst, inst, false);
    }

    fn lowerLoadIntoSigned(self: *Ctx, mb: MBlockId, dst: VReg, inst: *const ir.Inst, is_signed: bool) IselError!void {
        // x86_64 TSO: aligned 1/2/4/8-byte scalar GP loads are naturally atomic!
        if (inst.data.load.flags.is_atomic and (inst.ty.isFloat() or inst.ty.isVector() or inst.ty == .i1)) {
            return error.Unsupported;
        }
        const vf = &self.out.vfunc;
        const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
        const is_fp = inst.ty.isFloat() or inst.ty.isVector();
        if (!is_fp and (!is_signed or self.opts.allow_abs_sym_sib)) {
            if (matchDirectSymLoad(self.func, inst.data.load.ptr, inst.data.load.off, bs, self.opts.allow_abs_sym_sib)) |ds| {
                const payload = try self.addMemOp(.{
                    .disp = ds.disp,
                    .byte_size = bs,
                    // On `load_rip` (strictly GP), `is_fp` signals non-PIC ELF `movzx` for <32b loads.
                    .is_fp = bs < 4 and self.opts.allow_abs_sym_sib and !is_signed,
                    .is_signed = is_signed,
                    .uav_id = if (ds.sym_kind == .uav) ds.sym_id else NONE_UAV,
                    .nav_id = if (ds.sym_kind == .nav) ds.sym_id else NONE_UAV,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_rip), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .payload = payload });
                return;
            }
        }
        if (self.opts.allow_abs_sym_sib and !is_fp) {
            if (matchStaticSymSib(self.func, inst.data.load.ptr, inst.data.load.off, self.use_counts)) |ss| {
                const idx_v = self.vregOf(ss.index);
                const payload = try self.addMemOp(.{
                    .disp = ss.disp,
                    .byte_size = bs,
                    .scale = ss.scale,
                    .is_fp = false,
                    .is_signed = is_signed,
                    .uav_id = if (ss.sym_kind == .uav) ss.sym_id else NONE_UAV,
                    .nav_id = if (ss.sym_kind == .nav) ss.sym_id else NONE_UAV,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_sib), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = idx_v, .kind = .use },
                }, .{ .payload = payload });
                return;
            }
        }
        switch (matchMemAddr(self.func, inst.data.load.ptr, inst.data.load.off, self.use_counts)) {
            .stack => |st| {
                const payload = try self.addMemOp(.{
                    .slot = st.slot,
                    .disp = st.disp,
                    .byte_size = bs,
                    .is_fp = is_fp,
                    .is_signed = is_signed,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_slot), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .payload = payload });
            },
            .stack_sib => |s| {
                const idx_v = self.vregOf(s.index);
                const payload = try self.addMemOp(.{
                    .slot = s.slot,
                    .disp = s.disp,
                    .byte_size = bs,
                    .scale = s.scale,
                    .is_fp = is_fp,
                    .is_signed = is_signed,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_sib), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = idx_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .sib => |s| {
                const base_v = self.vregOf(s.base);
                const idx_v = self.vregOf(s.index);
                const payload = try self.addMemOp(.{
                    .disp = s.disp,
                    .byte_size = bs,
                    .scale = s.scale,
                    .is_fp = is_fp,
                    .is_signed = is_signed,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_sib), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = base_v, .kind = .use },
                    .{ .vreg = idx_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .reg_disp => |rd| {
                const ptr_v = self.vregOf(rd.base);
                const payload = try self.addMemOp(.{
                    .disp = rd.disp,
                    .byte_size = bs,
                    .is_fp = is_fp,
                    .is_signed = is_signed,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = ptr_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .reg => |r| {
                const ptr_v = self.vregOf(r);
                const payload = try self.addMemOp(.{
                    .disp = inst.data.load.off,
                    .byte_size = bs,
                    .is_fp = is_fp,
                    .is_signed = is_signed,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = ptr_v, .kind = .use },
                }, .{ .payload = payload });
            },
        }
    }

    /// Emits a single chunk load (`load_slot`, `load_sib`, or `load`) at `addr + off`
    /// into a freshly allocated temporary VReg for inline constant-size `.memcpy` lowering.
    fn emitMemChunkLoad(
        self: *Ctx,
        mb: MBlockId,
        addr: MemAddrMatch,
        off: i32,
        byte_size: u8,
        is_fp: bool,
    ) IselError!VReg {
        const vf = &self.out.vfunc;
        const dst_v = try vf.addVReg(self.gpa, if (is_fp) .fp else .gp, byte_size);
        switch (addr) {
            .stack => |st| {
                const payload = try self.addMemOp(.{
                    .slot = st.slot,
                    .disp = st.disp + off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_slot), &.{
                    .{ .vreg = dst_v, .kind = .def },
                }, .{ .payload = payload });
            },
            .stack_sib => |s| {
                const payload = try self.addMemOp(.{
                    .slot = s.slot,
                    .disp = s.disp + off,
                    .byte_size = byte_size,
                    .scale = s.scale,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_sib), &.{
                    .{ .vreg = dst_v, .kind = .def },
                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                }, .{ .payload = payload });
            },
            .sib => |s| {
                const payload = try self.addMemOp(.{
                    .disp = s.disp + off,
                    .byte_size = byte_size,
                    .scale = s.scale,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_sib), &.{
                    .{ .vreg = dst_v, .kind = .def },
                    .{ .vreg = self.vregOf(s.base), .kind = .use },
                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                }, .{ .payload = payload });
            },
            .reg_disp => |rd| {
                const payload = try self.addMemOp(.{
                    .disp = rd.disp + off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load), &.{
                    .{ .vreg = dst_v, .kind = .def },
                    .{ .vreg = self.vregOf(rd.base), .kind = .use },
                }, .{ .payload = payload });
            },
            .reg => |r| {
                const payload = try self.addMemOp(.{
                    .disp = off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load), &.{
                    .{ .vreg = dst_v, .kind = .def },
                    .{ .vreg = self.vregOf(r), .kind = .use },
                }, .{ .payload = payload });
            },
        }
        return dst_v;
    }

    /// Emits a single zero-chunk store (`store_slot`, `store_sib`, or `store`) at `addr + off`
    /// for inline small-zero `memset` lowering.
    fn emitZeroChunkStore(
        self: *Ctx,
        mb: MBlockId,
        addr: MemAddrMatch,
        off: i32,
        byte_size: u8,
        is_fp: bool,
        zero_v: VReg,
    ) IselError!void {
        const vf = &self.out.vfunc;
        switch (addr) {
            .stack => |st| {
                const payload = try self.addMemOp(.{
                    .slot = st.slot,
                    .disp = st.disp + off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_slot), &.{
                    .{ .vreg = zero_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .stack_sib => |s| {
                const payload = try self.addMemOp(.{
                    .slot = s.slot,
                    .disp = s.disp + off,
                    .byte_size = byte_size,
                    .scale = s.scale,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_sib), &.{
                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                    .{ .vreg = zero_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .sib => |s| {
                const payload = try self.addMemOp(.{
                    .disp = s.disp + off,
                    .byte_size = byte_size,
                    .scale = s.scale,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_sib), &.{
                    .{ .vreg = self.vregOf(s.base), .kind = .use },
                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                    .{ .vreg = zero_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .reg_disp => |rd| {
                const payload = try self.addMemOp(.{
                    .disp = rd.disp + off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store), &.{
                    .{ .vreg = self.vregOf(rd.base), .kind = .use },
                    .{ .vreg = zero_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .reg => |r| {
                const payload = try self.addMemOp(.{
                    .disp = off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store), &.{
                    .{ .vreg = self.vregOf(r), .kind = .use },
                    .{ .vreg = zero_v, .kind = .use },
                }, .{ .payload = payload });
            },
        }
    }

    fn lowerInst(self: *Ctx, cur_bid: ir.BlockId, mb: MBlockId, blk: *const ir.Block, inst_idx: usize, iid: InstId, ret2_id: ?InstId) IselError!void {
        const inst = self.func.instConst(iid);
        const vf = &self.out.vfunc;

        switch (inst.op) {
            .block_param => unreachable,
            .iconst => {
                const dst = self.vregOf(iid);
                const payload = try self.addImm64(inst.data.imm64);
                const imm_s: i64 = @bitCast(inst.data.imm64);
                const is_movabs = inst.data.imm64 > std.math.maxInt(u32) and (imm_s < std.math.minInt(i32) or imm_s >= 0);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{
                    .flags = .{ .is_remat = true, .is_hoistable = is_movabs },
                    .payload = payload,
                });
            },
            .fconst => {
                const dst = self.vregOf(iid);
                const payload = try self.addImm64(inst.data.imm64);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fconst_bits), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{
                    .flags = .{
                        .is_hoistable = inst.data.imm64 != 0,
                        .is_remat = inst.data.imm64 == 0,
                    },
                    .payload = payload,
                });
            },
            .vzero => {
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                const dst = self.vregOf(iid);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vzero), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_remat = true } });
            },
            .vsplat => {
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                const dst = self.vregOf(iid);
                const src_v = self.vregOf(inst.data.vsplat.a);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vsplat), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src_v, .kind = .use },
                }, .{
                    .flags = .{ .is_hoistable = true },
                    .payload = @backingInt(inst.data.vsplat.elem),
                });
            },
            .vbin => {
                const vb = inst.data.vbin;
                if (!isVbinSupported(vb.op, vb.elem, inst.ty, self.opts)) return error.Unsupported;
                const dst = self.vregOf(iid);
                const fused_ld = self.vbin_fused_mem[iid.index()];
                if (fused_ld != .none) {
                    const reg_op_id = if (vb.a == fused_ld) vb.b else vb.a;
                    const reg_v = self.vregOf(reg_op_id);
                    const ld = self.func.instConst(fused_ld);
                    switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                        .stack_sib => |s| {
                            const payload = try self.addVecMemOp(.{
                                .vop = vb.op,
                                .elem = vb.elem,
                                .mem = .{
                                    .slot = s.slot,
                                    .disp = s.disp,
                                    .byte_size = 32,
                                    .scale = s.scale,
                                    .is_fp = true,
                                },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vbin_sib), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = reg_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .sib => |s| {
                            const payload = try self.addVecMemOp(.{
                                .vop = vb.op,
                                .elem = vb.elem,
                                .mem = .{
                                    .disp = s.disp,
                                    .byte_size = 32,
                                    .scale = s.scale,
                                    .is_fp = true,
                                },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vbin_sib), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = reg_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addVecMemOp(.{
                                .vop = vb.op,
                                .elem = vb.elem,
                                .mem = .{
                                    .disp = rd.disp,
                                    .byte_size = 32,
                                    .is_fp = true,
                                },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vbin_mem), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = reg_v, .kind = .use },
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg => |r| {
                            const payload = try self.addVecMemOp(.{
                                .vop = vb.op,
                                .elem = vb.elem,
                                .mem = .{
                                    .disp = ld.data.load.off,
                                    .byte_size = 32,
                                    .is_fp = true,
                                },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vbin_mem), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = reg_v, .kind = .use },
                                .{ .vreg = self.vregOf(r), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .stack => unreachable,
                    }
                    return;
                }
                const a_v = self.vregOf(vb.a);
                const b_v = self.vregOf(vb.b);
                const payload: u32 = (@as(u32, @backingInt(vb.op)) << 8) | @backingInt(vb.elem);
                // VEX 128-bit and AVX2 256-bit `vp*`/`v*ps`/`v*pd` instructions are 3-address (no tied-operand copy needed!);
                // legacy SSE2 128-bit instructions are 2-address (def tied to a_v).
                const def_constraint: mach.RegConstraint = if (inst.ty == .v256 or self.opts.has_avx) .any else .{ .tied = 1 };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vbin), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_constraint },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .vreduce => {
                const vr = inst.data.vred;
                const src_ty = self.func.instConst(vr.a).ty;
                if (src_ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (vr.elem == .f32 or vr.elem == .f64) return error.Unsupported;
                switch (vr.op) {
                    .smin, .smax, .umin, .umax => {
                        if (vr.elem == .i64) return error.Unsupported;
                        if (src_ty == .v256) {
                            const as_bin: ir.VecBinOp = switch (vr.op) {
                                .smin => .smin,
                                .smax => .smax,
                                .umin => .umin,
                                .umax => .umax,
                                else => unreachable,
                            };
                            if (!isVbinSupported(as_bin, vr.elem, .v256, self.opts)) return error.Unsupported;
                        }
                    },
                    else => {},
                }
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(vr.a);
                const payload: u32 = (@as(u32, @backingInt(vr.op)) << 8) | @backingInt(vr.elem);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vreduce), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .vextract => {
                const vx = inst.data.vextract;
                const src_ty = self.func.instConst(vx.a).ty;
                if (src_ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                const dst = self.vregOf(iid);
                const src_v = self.vregOf(vx.a);
                const payload: u32 = (@as(u32, vx.lane) << 8) | @backingInt(vx.elem);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vextract), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .vinsert => {
                const vi = inst.data.vinsert;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (vi.elem != .f64 and !self.opts.has_sse4_1 and !self.opts.has_avx) return error.Unsupported;
                const dst = self.vregOf(iid);
                const vec_v = self.vregOf(vi.vec);
                const val_v = self.vregOf(vi.val);
                const payload: u32 = (@as(u32, vi.lane) << 8) | @backingInt(vi.elem);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vinsert), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = vec_v, .kind = .use },
                    .{ .vreg = val_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .vload_ext => {
                const vl = inst.data.vload_ext;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (inst.ty == .v128 and !self.opts.has_sse4_1 and !self.opts.has_avx) return error.Unsupported;
                const dst = self.vregOf(iid);
                const vec_bytes: u8 = if (inst.ty == .v256) 32 else 16;
                const mem_bytes: u8 = @intCast((@as(u32, vec_bytes) / vl.dst_elem.byteSize()) * vl.src_elem.byteSize());
                switch (matchMemAddr(self.func, vl.ptr, vl.off, self.use_counts)) {
                    .stack_sib => |s| {
                        const payload = try self.addVecLoadExtOp(.{
                            .src_elem = vl.src_elem,
                            .dst_elem = vl.dst_elem,
                            .signed = vl.signed,
                            .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = mem_bytes, .scale = s.scale, .is_fp = true },
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vload_ext_sib), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = self.vregOf(s.index), .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .sib => |s| {
                        const payload = try self.addVecLoadExtOp(.{
                            .src_elem = vl.src_elem,
                            .dst_elem = vl.dst_elem,
                            .signed = vl.signed,
                            .mem = .{ .disp = s.disp, .byte_size = mem_bytes, .scale = s.scale, .is_fp = true },
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vload_ext_sib), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = self.vregOf(s.base), .kind = .use },
                            .{ .vreg = self.vregOf(s.index), .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .stack => |st| {
                        const payload = try self.addVecLoadExtOp(.{
                            .src_elem = vl.src_elem,
                            .dst_elem = vl.dst_elem,
                            .signed = vl.signed,
                            .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = mem_bytes, .is_fp = true },
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vload_ext_mem), &.{
                            .{ .vreg = dst, .kind = .def },
                        }, .{ .payload = payload });
                    },
                    .reg_disp => |rd| {
                        const payload = try self.addVecLoadExtOp(.{
                            .src_elem = vl.src_elem,
                            .dst_elem = vl.dst_elem,
                            .signed = vl.signed,
                            .mem = .{ .disp = rd.disp, .byte_size = mem_bytes, .is_fp = true },
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vload_ext_mem), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = self.vregOf(rd.base), .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .reg => |r| {
                        const payload = try self.addVecLoadExtOp(.{
                            .src_elem = vl.src_elem,
                            .dst_elem = vl.dst_elem,
                            .signed = vl.signed,
                            .mem = .{ .disp = vl.off, .byte_size = mem_bytes, .is_fp = true },
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vload_ext_mem), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = self.vregOf(r), .kind = .use },
                        }, .{ .payload = payload });
                    },
                }
            },
            .vfma => {
                if (!self.opts.has_fma) return error.Unsupported;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.vfma.a);
                const b_v = self.vregOf(inst.data.vfma.b);
                const c_v = self.vregOf(inst.data.vfma.c);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vfma), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                    .{ .vreg = c_v, .kind = .use },
                }, .{ .payload = @backingInt(inst.data.vfma.elem) });
            },
            .vcmp => {
                const vc = inst.data.vcmp;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                const use_vex = inst.ty == .v256 or self.opts.has_avx;
                if (!vc.is_float) {
                    const ic: ICmpCond = @fromBackingInt(vc.cond);
                    if (ic != .eq and ic != .sgt and ic != .slt) return error.Unsupported;
                    if (vc.elem == .i64 and !self.opts.has_avx2) return error.Unsupported;
                } else {
                    const fc: FCmpCond = @fromBackingInt(vc.cond);
                    if (!use_vex) {
                        switch (fc) {
                            .oeq, .olt, .ole, .ogt, .oge, .uno, .une, .uge, .ugt, .ord => {},
                            else => return error.Unsupported,
                        }
                    }
                }
                const dst = self.vregOf(iid);
                var a_v = self.vregOf(vc.a);
                var b_v = self.vregOf(vc.b);
                var eff_cond = vc.cond;
                if (!vc.is_float and @as(ICmpCond, @fromBackingInt(vc.cond)) == .slt) {
                    std.mem.swap(VReg, &a_v, &b_v);
                    eff_cond = @backingInt(ICmpCond.sgt);
                } else if (vc.is_float and !use_vex) {
                    const fc: FCmpCond = @fromBackingInt(vc.cond);
                    if (fc == .ogt) {
                        std.mem.swap(VReg, &a_v, &b_v);
                        eff_cond = @backingInt(FCmpCond.olt);
                    } else if (fc == .oge) {
                        std.mem.swap(VReg, &a_v, &b_v);
                        eff_cond = @backingInt(FCmpCond.ole);
                    }
                }
                const payload: u32 = (@as(u32, eff_cond) << 9) | (@as(u32, @intFromBool(vc.is_float)) << 8) | @backingInt(vc.elem);
                const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vcmp), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_c },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .vselect => {
                const vs = inst.data.vselect;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                const use_vex = inst.ty == .v256 or self.opts.has_avx;
                const dst = self.vregOf(iid);
                const mask_v = self.vregOf(vs.mask);
                const t_v = self.vregOf(vs.t);
                const f_v = self.vregOf(vs.f);
                const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 2 };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vselect), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_c },
                    .{ .vreg = mask_v, .kind = .use },
                    .{ .vreg = t_v, .kind = .use },
                    .{ .vreg = f_v, .kind = .use },
                }, .{ .payload = @backingInt(vs.elem) });
            },
            .vmovemask => {
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                if (src_ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                const dst = self.vregOf(iid);
                const src_v = self.vregOf(inst.data.un.a);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vmovemask), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src_v, .kind = .use },
                }, .{});
            },
            .vshufb => {
                if (inst.ty == .v256) {
                    if (!self.opts.has_avx2) return error.Unsupported;
                } else {
                    if (!self.opts.has_ssse3 and !self.opts.has_avx) return error.Unsupported;
                }
                const use_vex = inst.ty == .v256 or self.opts.has_avx;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.bin.a);
                const b_v = self.vregOf(inst.data.bin.b);
                const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vshufb), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_c },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{});
            },
            .vshift_imm => {
                // `.v256` requires AVX2; SSE2/AVX2 lack `psraq`/`vpsraq` for signed `.i64` shifts.
                // VEX (`has_avx` or `.v256`) uses non-destructive 3-op `.any`; SSE2 uses 2-op `.tied = 1`.
                const vs = inst.data.vshift_imm;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (vs.op == .shr_s and vs.elem == .i64) return error.Unsupported;
                const use_vex = inst.ty == .v256 or self.opts.has_avx;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(vs.a);
                const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                const payload: u32 = (@as(u32, @backingInt(vs.op)) << 16) | (@as(u32, @backingInt(vs.elem)) << 8) | vs.amt;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vshift_imm), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_c },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .undef => {
                const dst = self.vregOf(iid);
                if (inst.ty.isVector()) {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vzero), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_remat = true } });
                } else {
                    const payload = try self.addImm64(0);
                    const op: X86Op = if (inst.ty.isFloat()) .fconst_bits else .mov_imm;
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_remat = true }, .payload = payload });
                }
            },
            .stack_addr => {
                if (inst.data.slot_off.off > std.math.maxInt(i32)) return error.Unsupported;
                if (self.func.slots.items[inst.data.slot_off.slot.index()].alignment > 16) return error.Unsupported;
                const dst = self.vregOf(iid);
                const payload = try self.addMemOp(.{
                    .slot = inst.data.slot_off.slot,
                    .disp = @intCast(inst.data.slot_off.off),
                    .byte_size = 8,
                    .is_fp = false,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.stack_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{
                    .flags = .{ .is_remat = true },
                    .payload = payload,
                });
            },
            .sym_addr => {
                const dst = self.vregOf(iid);
                switch (inst.data.sym.kind) {
                    .nav => {
                        const idx: u32 = @intCast(self.out.sym_navs.items.len);
                        try self.out.sym_navs.append(self.gpa, inst.data.sym.id);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.sym_addr), &.{
                            .{ .vreg = dst, .kind = .def },
                        }, .{
                            .flags = .{ .is_remat = true, .is_hoistable = true },
                            .payload = idx,
                        });
                    },
                    .uav => {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.sym_uav), &.{
                            .{ .vreg = dst, .kind = .def },
                        }, .{
                            .flags = .{ .is_remat = true, .is_hoistable = true },
                            .payload = inst.data.sym.id,
                        });
                    },
                    else => return error.Unsupported,
                }
            },
            .arg_addr => {
                if (inst.data.param_index > std.math.maxInt(i32) - 16) return error.Unsupported;
                self.out.has_arg_addr = true;
                const dst = self.vregOf(iid);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.arg_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{
                    .flags = .{ .is_remat = true },
                    .payload = inst.data.param_index,
                });
            },
            .call_arg_addr => {
                if (inst.data.param_index > std.math.maxInt(i32)) return error.Unsupported;
                const dst = self.vregOf(iid);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.call_arg_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .payload = inst.data.param_index });
            },
            .load => {
                const dst = self.vregOf(iid);
                try self.lowerLoadInto(mb, dst, inst);
            },
            .store => {
                const val_ty = self.func.instConst(inst.data.store.val).ty;
                if (inst.data.store.flags.is_atomic and (val_ty.isFloat() or val_ty.isVector() or val_ty == .i1)) {
                    return error.Unsupported;
                }
                const rmw = self.rmw_store_match[iid.index()];
                if (rmw.alu != .none) {
                    const alu_inst = self.func.instConst(rmw.alu);
                    const bs = scalarByteSize(alu_inst.ty) orelse return error.Unsupported;
                    const kind: GpAluMemKind = switch (alu_inst.op) {
                        .add => .add,
                        .sub => .sub,
                        .bit_and => .bit_and,
                        .bit_or => .bit_or,
                        .bit_xor => .bit_xor,
                        else => unreachable,
                    };
                    const imm_opt = self.constI32(rmw.rhs, bs);
                    const is_imm = imm_opt != null;
                    const imm32: i32 = imm_opt orelse 0;
                    switch (matchMemAddr(self.func, inst.data.store.ptr, inst.data.store.off, self.use_counts)) {
                        .stack => |st| {
                            const payload = try self.addGpRmwMemOp(.{
                                .kind = kind,
                                .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = bs },
                                .is_imm = is_imm,
                                .imm32 = imm32,
                            });
                            if (is_imm) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{}, .{ .payload = payload });
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{
                                    .{ .vreg = self.vregOf(rmw.rhs), .kind = .use },
                                }, .{ .payload = payload });
                            }
                        },
                        .stack_sib => |s| {
                            const payload = try self.addGpRmwMemOp(.{
                                .kind = kind,
                                .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = bs, .scale = s.scale },
                                .is_imm = is_imm,
                                .imm32 = imm32,
                            });
                            if (is_imm) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_sib), &.{
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                }, .{ .payload = payload });
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_sib), &.{
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                    .{ .vreg = self.vregOf(rmw.rhs), .kind = .use },
                                }, .{ .payload = payload });
                            }
                        },
                        .sib => |s| {
                            const payload = try self.addGpRmwMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = s.disp, .byte_size = bs, .scale = s.scale },
                                .is_imm = is_imm,
                                .imm32 = imm32,
                            });
                            if (is_imm) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_sib), &.{
                                    .{ .vreg = self.vregOf(s.base), .kind = .use },
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                }, .{ .payload = payload });
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_sib), &.{
                                    .{ .vreg = self.vregOf(s.base), .kind = .use },
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                    .{ .vreg = self.vregOf(rmw.rhs), .kind = .use },
                                }, .{ .payload = payload });
                            }
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addGpRmwMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = rd.disp, .byte_size = bs },
                                .is_imm = is_imm,
                                .imm32 = imm32,
                            });
                            if (is_imm) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{
                                    .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                }, .{ .payload = payload });
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{
                                    .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                    .{ .vreg = self.vregOf(rmw.rhs), .kind = .use },
                                }, .{ .payload = payload });
                            }
                        },
                        .reg => |r| {
                            const payload = try self.addGpRmwMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = inst.data.store.off, .byte_size = bs },
                                .is_imm = is_imm,
                                .imm32 = imm32,
                            });
                            if (is_imm) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{
                                    .{ .vreg = self.vregOf(r), .kind = .use },
                                }, .{ .payload = payload });
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{
                                    .{ .vreg = self.vregOf(r), .kind = .use },
                                    .{ .vreg = self.vregOf(rmw.rhs), .kind = .use },
                                }, .{ .payload = payload });
                            }
                        },
                    }
                    return;
                }
                const bs = scalarByteSize(val_ty) orelse return error.Unsupported;
                const is_fp = val_ty.isFloat() or val_ty.isVector();
                const movbe_bs = self.movbe_store_bswap[iid.index()];
                if (movbe_bs != .none) {
                    const val_v = self.vregOf(self.func.instConst(movbe_bs).data.un.a);
                    switch (matchMemAddr(self.func, inst.data.store.ptr, inst.data.store.off, self.use_counts)) {
                        .stack => |st| {
                            const payload = try self.addMemOp(.{ .slot = st.slot, .disp = st.disp, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_store), &.{
                                .{ .vreg = val_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .stack_sib => |s| {
                            const payload = try self.addMemOp(.{ .slot = s.slot, .disp = s.disp, .byte_size = bs, .scale = s.scale });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_store), &.{
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                                .{ .vreg = val_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .sib => |s| {
                            const payload = try self.addMemOp(.{ .disp = s.disp, .byte_size = bs, .scale = s.scale });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_store), &.{
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                                .{ .vreg = val_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addMemOp(.{ .disp = rd.disp, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_store), &.{
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                .{ .vreg = val_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg => |r| {
                            const payload = try self.addMemOp(.{ .disp = inst.data.store.off, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_store), &.{
                                .{ .vreg = self.vregOf(r), .kind = .use },
                                .{ .vreg = val_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                    }
                    return;
                }
                if (!is_fp) {
                    if (storeImm32(self.func, inst.data.store.val)) |imm32| {
                        if (matchDirectSymStore(self.func, inst.data.store.ptr, inst.data.store.off, bs)) |ds| {
                            const payload = try self.addStoreImmOp(.{
                                .mem = .{
                                    .disp = ds.disp,
                                    .byte_size = bs,
                                    .nav_id = ds.sym_id,
                                },
                                .imm32 = imm32,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_imm_rip), &.{}, .{ .payload = payload });
                            return;
                        }
                        switch (matchMemAddr(self.func, inst.data.store.ptr, inst.data.store.off, self.use_counts)) {
                            .stack => |st| {
                                const payload = try self.addStoreImmOp(.{
                                    .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = bs },
                                    .imm32 = imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_slot_imm), &.{}, .{ .payload = payload });
                            },
                            .stack_sib => |s| {
                                const payload = try self.addStoreImmOp(.{
                                    .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = bs, .scale = s.scale },
                                    .imm32 = imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_sib_imm), &.{
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                }, .{ .payload = payload });
                            },
                            .sib => |s| {
                                const payload = try self.addStoreImmOp(.{
                                    .mem = .{ .disp = s.disp, .byte_size = bs, .scale = s.scale },
                                    .imm32 = imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_sib_imm), &.{
                                    .{ .vreg = self.vregOf(s.base), .kind = .use },
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                }, .{ .payload = payload });
                            },
                            .reg_disp => |rd| {
                                const payload = try self.addStoreImmOp(.{
                                    .mem = .{ .disp = rd.disp, .byte_size = bs },
                                    .imm32 = imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_imm), &.{
                                    .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                }, .{ .payload = payload });
                            },
                            .reg => |r| {
                                const payload = try self.addStoreImmOp(.{
                                    .mem = .{ .disp = inst.data.store.off, .byte_size = bs },
                                    .imm32 = imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_imm), &.{
                                    .{ .vreg = self.vregOf(r), .kind = .use },
                                }, .{ .payload = payload });
                            },
                        }
                        return;
                    }
                }
                const val_v = self.vregOf(inst.data.store.val);
                if (!is_fp) {
                    if (matchDirectSymStore(self.func, inst.data.store.ptr, inst.data.store.off, bs)) |ds| {
                        const payload = try self.addMemOp(.{
                            .disp = ds.disp,
                            .byte_size = bs,
                            .nav_id = ds.sym_id,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_rip), &.{
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload });
                        return;
                    }
                }
                switch (matchMemAddr(self.func, inst.data.store.ptr, inst.data.store.off, self.use_counts)) {
                    .stack => |st| {
                        const payload = try self.addMemOp(.{
                            .slot = st.slot,
                            .disp = st.disp,
                            .byte_size = bs,
                            .is_fp = is_fp,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_slot), &.{
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .stack_sib => |s| {
                        const idx_v = self.vregOf(s.index);
                        const payload = try self.addMemOp(.{
                            .slot = s.slot,
                            .disp = s.disp,
                            .byte_size = bs,
                            .scale = s.scale,
                            .is_fp = is_fp,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_sib), &.{
                            .{ .vreg = idx_v, .kind = .use },
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .sib => |s| {
                        const base_v = self.vregOf(s.base);
                        const idx_v = self.vregOf(s.index);
                        const payload = try self.addMemOp(.{
                            .disp = s.disp,
                            .byte_size = bs,
                            .scale = s.scale,
                            .is_fp = is_fp,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_sib), &.{
                            .{ .vreg = base_v, .kind = .use },
                            .{ .vreg = idx_v, .kind = .use },
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .reg_disp => |rd| {
                        const ptr_v = self.vregOf(rd.base);
                        const payload = try self.addMemOp(.{
                            .disp = rd.disp,
                            .byte_size = bs,
                            .is_fp = is_fp,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store), &.{
                            .{ .vreg = ptr_v, .kind = .use },
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .reg => |r| {
                        const ptr_v = self.vregOf(r);
                        const payload = try self.addMemOp(.{
                            .disp = inst.data.store.off,
                            .byte_size = bs,
                            .is_fp = is_fp,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store), &.{
                            .{ .vreg = ptr_v, .kind = .use },
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload });
                    },
                }
            },
            .memcpy => {
                if (matchSmallConstMemcpy(self.func, inst, self.use_counts)) |m| {
                    if (m.len == 0) return;
                    // Emit non-overlapping descending chunks (`32B` AVX2 / `16B` SSE2 /
                    // `8/4/2/1B` GP) so small constant-size copies avoid `rep movsb`'s
                    // microcode startup penalty and remain strictly overlap-safe.
                    var off: u32 = 0;
                    while (off < m.len) {
                        const rem = m.len - off;
                        const chunk: u8 = if (rem >= 32 and self.opts.has_sse2 and self.opts.has_avx2)
                            32
                        else if (rem >= 16 and self.opts.has_sse2)
                            16
                        else if (rem >= 8)
                            8
                        else if (rem >= 4)
                            4
                        else if (rem >= 2)
                            2
                        else
                            1;
                        const is_fp = chunk >= 16;
                        const tmp_v = try self.emitMemChunkLoad(mb, m.src_addr, @intCast(off), chunk, is_fp);
                        try self.emitZeroChunkStore(mb, m.dst_addr, @intCast(off), chunk, is_fp, tmp_v);
                        off += chunk;
                    }
                    return;
                }
                const dst_v = self.vregOf(inst.data.mem_op.dst);
                const src_v = self.vregOf(inst.data.mem_op.src_or_byte);
                const len_v = self.vregOf(inst.data.mem_op.len);
                // Hosted SSE2+ non-volatile `.memcpy` uses a 5-byte C ABI `call memcpy` (zero
                // I-cache bloat, shared glibc/compiler_rt AVX2 ERMS). Freestanding/`-sse2`,
                // error-traced, volatile/atomic, and `compiler_rt`'s own `memcpy` keep compact `rep movsb`.
                if (canEmitCallMemcpy(self.func, inst, self.opts, self.func_has_calls)) {
                    try self.emitCAbiMemCall(mb, .call_memcpy, dst_v, src_v, len_v, false);
                } else {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rep_movsb), &.{
                        .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdi } },
                        .{ .vreg = src_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rsi } },
                        .{ .vreg = len_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                    }, .{
                        .clobbers_gp = xtarget.gp.rdi.mask() | xtarget.gp.rsi.mask() | xtarget.gp.rcx.mask(),
                    });
                }
            },
            .memmove => {
                if (inst.data.mem_op.flags.is_atomic) return error.Unsupported;
                if (matchSmallConstMemmove(self.func, inst, self.use_counts)) |m| {
                    const len = m.len;
                    if (len == 0) return;
                    // Overlap-safe inline lowering for `1 <= len <= 32`: plan up to 4 chunks
                    // (using overlapping head+tail pairs where legal for minimal register pressure),
                    // emit EVERY source load first, then emit EVERY destination store.
                    const ChunkSpec = struct { off: i32, size: u8, is_fp: bool };
                    var chunks: [4]ChunkSpec = undefined;
                    var n_chunks: usize = 0;
                    if (len == 32 and self.opts.has_sse2 and self.opts.has_avx2) {
                        chunks[0] = .{ .off = 0, .size = 32, .is_fp = true };
                        n_chunks = 1;
                    } else if (len == 16 and self.opts.has_sse2) {
                        chunks[0] = .{ .off = 0, .size = 16, .is_fp = true };
                        n_chunks = 1;
                    } else if (len > 16 and self.opts.has_sse2) {
                        chunks[0] = .{ .off = 0, .size = 16, .is_fp = true };
                        chunks[1] = .{ .off = @intCast(len - 16), .size = 16, .is_fp = true };
                        n_chunks = 2;
                    } else if (len == 8 or len == 4 or len == 2 or len == 1) {
                        chunks[0] = .{ .off = 0, .size = @intCast(len), .is_fp = false };
                        n_chunks = 1;
                    } else if (len == 3) {
                        chunks[0] = .{ .off = 0, .size = 2, .is_fp = false };
                        chunks[1] = .{ .off = 1, .size = 2, .is_fp = false };
                        n_chunks = 2;
                    } else if (len >= 5 and len <= 7) {
                        chunks[0] = .{ .off = 0, .size = 4, .is_fp = false };
                        chunks[1] = .{ .off = @intCast(len - 4), .size = 4, .is_fp = false };
                        n_chunks = 2;
                    } else if (len >= 9 and len <= 15) {
                        chunks[0] = .{ .off = 0, .size = 8, .is_fp = false };
                        chunks[1] = .{ .off = @intCast(len - 8), .size = 8, .is_fp = false };
                        n_chunks = 2;
                    } else {
                        // `!has_sse2` with `16 <= len <= 32`: 8B chunks + overlapping tail 8B chunk.
                        var off: u32 = 0;
                        while (off + 8 <= len) : (off += 8) {
                            chunks[n_chunks] = .{ .off = @intCast(off), .size = 8, .is_fp = false };
                            n_chunks += 1;
                        }
                        if (len % 8 != 0) {
                            chunks[n_chunks] = .{ .off = @intCast(len - 8), .size = 8, .is_fp = false };
                            n_chunks += 1;
                        }
                    }

                    var temps: [4]VReg = undefined;
                    for (chunks[0..n_chunks], 0..) |ch, ci| {
                        temps[ci] = try self.emitMemChunkLoad(mb, m.src_addr, ch.off, ch.size, ch.is_fp);
                    }
                    for (chunks[0..n_chunks], 0..) |ch, ci| {
                        try self.emitZeroChunkStore(mb, m.dst_addr, ch.off, ch.size, ch.is_fp, temps[ci]);
                    }
                    return;
                }
                // Under `any_error_tracing`, `%r9` holds the live `*StackTrace` pointer and is
                // neither allocatable nor saved in the prologue/epilogue; external C `memmove`
                // clobbers `%r9`, so fail closed rather than corrupting error-return traces.
                if (self.opts.any_error_tracing) return error.Unsupported;
                const dst_v = self.vregOf(inst.data.mem_op.dst);
                const src_v = self.vregOf(inst.data.mem_op.src_or_byte);
                const len_v = self.vregOf(inst.data.mem_op.len);
                try self.emitCAbiMemCall(mb, .call_memmove, dst_v, src_v, len_v, false);
            },
            .memset => {
                if (matchSmallZeroMemset(self.func, inst, self.use_counts)) |m| {
                    const len = m.len;
                    if (len == 0) return;
                    // Emit inline unaligned zero stores (using 32B YMM on AVX2, 16B XMM on SSE2+,
                    // or 8/4/2/1B GP stores for tiny buffers) to avoid `rep stosb`'s microcode startup
                    // penalty on small stack-array zero-inits (e.g. `var w: [64]u32 = @splat(0)`).
                    const addr = m.addr;
                    const chunk: u32 = if (len >= 32 and self.opts.has_sse2 and self.opts.has_avx2)
                        32
                    else if (len >= 16 and self.opts.has_sse2)
                        16
                    else if (len >= 8)
                        8
                    else if (len >= 4)
                        4
                    else if (len >= 2)
                        2
                    else
                        1;
                    const is_fp = chunk >= 16;
                    const zero_v = if (is_fp) blk_z: {
                        const zv = try vf.addVReg(self.gpa, .fp, @intCast(chunk));
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vzero), &.{
                            .{ .vreg = zv, .kind = .def },
                        }, .{ .flags = .{ .is_remat = true } });
                        break :blk_z zv;
                    } else blk_z: {
                        const zv = try vf.addVReg(self.gpa, .gp, 8);
                        const payload = try self.addImm64(0);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
                            .{ .vreg = zv, .kind = .def },
                        }, .{ .flags = .{ .is_remat = true }, .payload = payload });
                        break :blk_z zv;
                    };

                    var off: u32 = 0;
                    while (off + chunk <= len) : (off += chunk) {
                        try self.emitZeroChunkStore(mb, addr, @intCast(off), @intCast(chunk), is_fp, zero_v);
                    }
                    if (len % chunk != 0) {
                        try self.emitZeroChunkStore(mb, addr, @intCast(len - chunk), @intCast(chunk), is_fp, zero_v);
                    }
                    return;
                }
                if (canEmitCallMemset(self.func, inst, self.opts, self.func_has_calls)) {
                    const dst_v = self.vregOf(inst.data.mem_op.dst);
                    const byte_id = inst.data.mem_op.src_or_byte;
                    const byte_v = self.vregOf(byte_id);
                    const len_v = self.vregOf(inst.data.mem_op.len);
                    const bi = self.func.instConst(byte_id);
                    const skip_zext = bi.op == .iconst and (bi.data.imm64 & 0xff) == 0;
                    try self.emitCAbiMemCall(mb, .call_memset, dst_v, byte_v, len_v, skip_zext);
                    return;
                }
                if (matchWideConstZeroMemset(self.func, inst)) |len| {
                    const dst_v = self.vregOf(inst.data.mem_op.dst);
                    const payload = try self.addImm64(len);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rep_stosq_const), &.{
                        .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdi } },
                    }, .{
                        .payload = payload,
                        .clobbers_gp = xtarget.gp.rdi.mask() | xtarget.gp.rax.mask() | xtarget.gp.rcx.mask(),
                    });
                    return;
                }
                if (matchVarZeroMemset(self.func, inst)) {
                    const dst_v = self.vregOf(inst.data.mem_op.dst);
                    const len_v = self.vregOf(inst.data.mem_op.len);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rep_stosq_zero), &.{
                        .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdi } },
                        .{ .vreg = len_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                    }, .{
                        .clobbers_gp = xtarget.gp.rdi.mask() | xtarget.gp.rax.mask() | xtarget.gp.rcx.mask() | xtarget.gp.r10.mask(),
                    });
                    return;
                }
                const dst_v = self.vregOf(inst.data.mem_op.dst);
                const byte_v = self.vregOf(inst.data.mem_op.src_or_byte);
                const len_v = self.vregOf(inst.data.mem_op.len);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rep_stosb), &.{
                    .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdi } },
                    .{ .vreg = byte_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
                    .{ .vreg = len_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                }, .{
                    .clobbers_gp = xtarget.gp.rdi.mask() | xtarget.gp.rax.mask() | xtarget.gp.rcx.mask(),
                });
            },
            .mul_hi_u, .mul_hi_s => {
                if (inst.ty != .i64) return error.Unsupported;
                if (inst.op == .mul_hi_u and self.fused_mul_partner[iid.index()] != .none) {
                    const lo_id = self.fused_mul_partner[iid.index()];
                    try self.emitFusedMulWideU(mb, lo_id, iid, inst.data.bin.a, inst.data.bin.b);
                    return;
                }
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.bin.a);
                const b_v = self.vregOf(inst.data.bin.b);
                const op: X86Op = if (inst.op == .mul_hi_u) .mul_hi_u else .mul_hi_s;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rdx } },
                    .{ .vreg = a_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
                    .{ .vreg = b_v, .kind = .use },
                }, .{
                    .clobbers_gp = xtarget.gp.rax.mask() | xtarget.gp.rdx.mask(),
                });
            },
            .add, .ptr_add, .sub, .bit_and, .bit_or, .bit_xor => {
                const dst = self.vregOf(iid);
                const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;

                // 1. Fused GP memory-operand ALU (`add/sub/and/or/xor reg, [mem]`).
                const fused_ld = self.gp_alu_fused_mem[iid.index()];
                if (fused_ld != .none) {
                    const other_id = if (inst.data.bin.a == fused_ld) inst.data.bin.b else inst.data.bin.a;
                    const other_v = self.vregOf(other_id);
                    const ld = self.func.instConst(fused_ld);
                    const kind: GpAluMemKind = switch (inst.op) {
                        .add => .add,
                        .sub => .sub,
                        .bit_and => .bit_and,
                        .bit_or => .bit_or,
                        .bit_xor => .bit_xor,
                        else => unreachable,
                    };
                    if (self.opts.allow_abs_sym_sib) {
                        if (matchStaticSymSib(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) |ss| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{
                                    .disp = ss.disp,
                                    .byte_size = bs,
                                    .scale = ss.scale,
                                    .uav_id = if (ss.sym_kind == .uav) ss.sym_id else NONE_UAV,
                                    .nav_id = if (ss.sym_kind == .nav) ss.sym_id else NONE_UAV,
                                },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_sib), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                                .{ .vreg = self.vregOf(ss.index), .kind = .use },
                            }, .{ .payload = payload });
                            return;
                        }
                    }
                    switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                        .stack_sib => |s| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = bs, .scale = s.scale },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_sib), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .sib => |s| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = s.disp, .byte_size = bs, .scale = s.scale },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_sib), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .stack => |st| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = bs },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_mem), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = rd.disp, .byte_size = bs },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_mem), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg => |r| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = ld.data.load.off, .byte_size = bs },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_mem), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                                .{ .vreg = self.vregOf(r), .kind = .use },
                            }, .{ .payload = payload });
                        },
                    }
                    return;
                }

                // 2. BMI1 2-address non-destructive `blsr`/`blsi`/`blsmsk` for lowest-set-bit idioms.
                if (matchBmi1Bls(self.func, inst, self.opts)) |bls| {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(bls.op), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(bls.src), .kind = .use },
                    }, .{});
                    return;
                }

                // 2b. BMI2 3-address `bzhi dst, src, n` for `src & ((1 << n) - 1)`.
                if (matchBzhi(self.func, inst, self.opts, self.use_counts)) |bz| {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bzhi), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(bz.src), .kind = .use },
                        .{ .vreg = self.vregOf(bz.n), .kind = .use },
                    }, .{});
                    return;
                }

                // 3. BMI1 3-address `andn dst, not_src, other` for `(~x) & y`.
                if (matchAndn(self.func, inst, self.opts)) |an| {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.andn), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(an.not_src), .kind = .use },
                        .{ .vreg = self.vregOf(an.other), .kind = .use },
                    }, .{});
                    return;
                }

                // 4. BMI1 3-address `bextr dst, src, ctrl` for `(src >>u start) & ((1 << len) - 1)` in loops.
                if (matchBextr(self.func, self.cfg, inst, self.opts, self.use_counts)) |bx| {
                    const ctrl_v = try self.getOrEmitBextrCtrl(mb, bx.ctrl, bs);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bextr), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(bx.src), .kind = .use },
                        .{ .vreg = ctrl_v, .kind = .use },
                    }, .{});
                    return;
                }

                // 5. Scaled-index `lea dst, [base + idx*scale + disp]` BEFORE reading `bin.a`
                //    so commutative `add(shl(idx, k), base)` never calls `vregOf` on a dead `shl`.
                if (matchLeaSib(self.func, inst, self.use_counts, self.gp_alu_fused_mem)) |ls| {
                    const payload = try self.addMemOp(.{ .scale = ls.scale, .disp = ls.disp, .byte_size = bs });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_sib), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(ls.base), .kind = .use },
                        .{ .vreg = self.vregOf(ls.index), .kind = .use },
                    }, .{ .payload = payload });
                    return;
                }

                const a_v = self.vregOf(inst.data.bin.a);
                // For 1-bit unsigned `u1` (`.i1`), wrapping add/sub mod 2 is exact XOR!
                const eff_op = if (inst.ty == .i1 and (inst.op == .add or inst.op == .sub))
                    ir.Opcode.bit_xor
                else
                    inst.op;
                const use_lea = (eff_op == .add or eff_op == .ptr_add) and (bs == 4 or bs == 8);
                if (eff_op == .bit_and and (bs == 4 or bs == 8)) {
                    // Non-destructive byte/word mask: `(x & 0xff)` -> `movzbl r8, r32` and
                    // `(x & 0xffff)` -> `movzwl r16, r32` (3-4B, zero-extends to 64b, NOT tied
                    // so regalloc avoids pre-op copies when `x` stays live!).
                    const b_inst = self.func.instConst(inst.data.bin.b);
                    if (b_inst.op == .iconst) {
                        const width_mask: u64 = if (bs == 8) std.math.maxInt(u64) else std.math.maxInt(u32);
                        const mask_val = b_inst.data.imm64 & width_mask;
                        if (mask_val == 0xff or mask_val == 0xffff) {
                            const payload = try self.addCastOp(.{
                                .src_bytes = if (mask_val == 0xff) 1 else 2,
                                .dst_bytes = bs,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.zext), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = a_v, .kind = .use },
                            }, .{ .payload = payload });
                            return;
                        }
                    }
                }
                if (self.constI32(inst.data.bin.b, bs)) |imm| {
                    const use_lea_sub = eff_op == .sub and (bs == 4 or bs == 8) and imm != std.math.minInt(i32);
                    if (use_lea or use_lea_sub) {
                        const eff_imm: i32 = if (use_lea_sub) -imm else imm;
                        const payload = try self.addImm64(@bitCast(@as(i64, eff_imm)));
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_add_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .payload = payload });
                    } else {
                        const payload = try self.addImm64(@bitCast(@as(i64, imm)));
                        const op: X86Op = switch (eff_op) {
                            .add, .ptr_add => .add_imm,
                            .sub => .sub_imm,
                            .bit_and => .bit_and_imm,
                            .bit_or => .bit_or_imm,
                            .bit_xor => .bit_xor_imm,
                            else => unreachable,
                        };
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .payload = payload });
                    }
                } else {
                    const b_v = self.vregOf(inst.data.bin.b);
                    if (use_lea) {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_add), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                            .{ .vreg = b_v, .kind = .use },
                        }, .{});
                    } else {
                        const op: X86Op = switch (eff_op) {
                            .add, .ptr_add => .add,
                            .sub => .sub,
                            .bit_and => .bit_and,
                            .bit_or => .bit_or,
                            .bit_xor => .bit_xor,
                            else => unreachable,
                        };
                        // For commutative 2-address ops, tie `dst` to the operand that is dead after
                        // this instruction (neither used later in `blk` nor live-out of `cur_bid`),
                        // avoiding a pre-op register copy without mis-swapping dead loop accumulators.
                        const is_comm = eff_op != .sub;
                        const swap_tied = is_comm and self.shouldSwapTied(cur_bid, blk, inst_idx, inst.data.bin.a, inst.data.bin.b);
                        const lhs_v = if (swap_tied) b_v else a_v;
                        const rhs_v = if (swap_tied) a_v else b_v;
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = lhs_v, .kind = .use },
                            .{ .vreg = rhs_v, .kind = .use },
                        }, .{});
                    }
                }
            },
            .mul => {
                if (self.fused_mul_partner[iid.index()] != .none) {
                    const hi_id = self.fused_mul_partner[iid.index()];
                    try self.emitFusedMulWideU(mb, iid, hi_id, inst.data.bin.a, inst.data.bin.b);
                    return;
                }
                const dst = self.vregOf(iid);
                const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.bin.a);
                if (inst.ty == .i32 or inst.ty == .i64) {
                    if (self.constI32(inst.data.bin.b, bs)) |imm| {
                        if (imm == 3 or imm == 5 or imm == 9) {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_scale), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = a_v, .kind = .use },
                            }, .{ .payload = @intCast(imm - 1) });
                            return;
                        }
                        // `{3, 5, 9} * 2^k` (`k in 1..3`: 6, 10, 12, 18, 20, 24, 36, 40, 72)
                        // lowers to 2x 1-cycle ops (`lea_scale` + `shl_imm`) instead of 3-cycle `imul`.
                        if (imm > 0) {
                            const imm_u: u32 = @intCast(imm);
                            const sh: u5 = @intCast(@ctz(imm_u));
                            if (sh >= 1 and sh <= 3) {
                                const m = imm_u >> sh;
                                if (m == 3 or m == 5 or m == 9) {
                                    const tmp = try vf.addVReg(self.gpa, .gp, bs);
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_scale), &.{
                                        .{ .vreg = tmp, .kind = .def },
                                        .{ .vreg = a_v, .kind = .use },
                                    }, .{ .payload = @intCast(m - 1) });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shl_imm), &.{
                                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                        .{ .vreg = tmp, .kind = .use },
                                    }, .{ .payload = sh });
                                    return;
                                }
                            }
                        }
                        const payload = try self.addImm64(@bitCast(@as(i64, imm)));
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.imul_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .payload = payload });
                        return;
                    }
                }
                const b_v = self.vregOf(inst.data.bin.b);
                const swap_tied = self.shouldSwapTied(cur_bid, blk, inst_idx, inst.data.bin.a, inst.data.bin.b);
                const lhs_v = if (swap_tied) b_v else a_v;
                const rhs_v = if (swap_tied) a_v else b_v;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.imul), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = lhs_v, .kind = .use },
                    .{ .vreg = rhs_v, .kind = .use },
                }, .{});
            },
            .div_u, .div_s, .rem_u, .rem_s => {
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.bin.a);
                const b_v = self.vregOf(inst.data.bin.b);
                // Divisor must NOT be in rax or rdx (emit_mir copies divisor to r10 scratch
                // before `xor edx, edx` / `cdq` / `cqo` so even if b_v is rdx it is safe!).
                const is_rem = inst.op == .rem_u or inst.op == .rem_s;
                const op: X86Op = switch (inst.op) {
                    .div_u => .div_u,
                    .div_s => .div_s,
                    .rem_u => .rem_u,
                    .rem_s => .rem_s,
                    else => unreachable,
                };
                const def_reg = if (is_rem) xtarget.gp.rdx else xtarget.gp.rax;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .fixed = def_reg } },
                    .{ .vreg = a_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
                    .{ .vreg = b_v, .kind = .use },
                }, .{
                    .clobbers_gp = xtarget.gp.rax.mask() | xtarget.gp.rdx.mask(),
                });
            },
            .shl, .shr_u, .shr_s, .rotl, .rotr => {
                if (inst.ty == .i1) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.bin.a);
                const b_inst = self.func.instConst(inst.data.bin.b);
                if (b_inst.op == .iconst) {
                    if (self.opts.has_bmi2 and (inst.op == .rotl or inst.op == .rotr) and (inst.ty == .i32 or inst.ty == .i64)) {
                        const bits: u64 = if (inst.ty == .i64) 64 else 32;
                        const amt = b_inst.data.imm64 & (bits - 1);
                        const ror_amt: u8 = @truncate(if (inst.op == .rotr) amt else (bits - amt) & (bits - 1));
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rorx_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .payload = ror_amt });
                        return;
                    }
                    // BMI2 non-destructive `rorx` for masked logical right shift `(x >>u sh) & mask`:
                    // when the single user in `blk` masks off all `sh` rotated-in top bits (`mask >> (bits - sh) == 0`,
                    // e.g. `(lo >> 8) & 0xff` in CRC-32C or `(triple >> 12) & 0x3f` in Base64), `rorx dst, x, sh`
                    // produces identical low bits in 3-address form with ZERO pre-shift register copy!
                    if (self.opts.has_bmi2 and inst.op == .shr_u and (inst.ty == .i32 or inst.ty == .i64) and self.use_counts[iid.index()] == 1) {
                        const bits: u64 = if (inst.ty == .i64) 64 else 32;
                        const sh = b_inst.data.imm64;
                        if (sh > 0 and sh < bits) {
                            const width_mask: u64 = if (inst.ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
                            const keep_shift: u6 = @intCast(bits - sh);
                            var mask_discards_top = false;
                            for (blk.insts.items[inst_idx + 1 ..]) |later_id| {
                                const later = self.func.instConst(later_id);
                                if (later.op == .bit_and and later.ty == inst.ty and
                                    (later.data.bin.a == iid or later.data.bin.b == iid))
                                {
                                    const other_id = if (later.data.bin.a == iid) later.data.bin.b else later.data.bin.a;
                                    const oi = self.func.instConst(other_id);
                                    if (oi.op == .iconst and ((oi.data.imm64 & width_mask) >> keep_shift) == 0) {
                                        mask_discards_top = true;
                                    }
                                    break;
                                }
                            }
                            if (mask_discards_top) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rorx_imm), &.{
                                    .{ .vreg = dst, .kind = .def },
                                    .{ .vreg = a_v, .kind = .use },
                                }, .{ .payload = @truncate(sh) });
                                return;
                            }
                        }
                    }
                    const op: X86Op = switch (inst.op) {
                        .shl => .shl_imm,
                        .shr_u => .shr_imm,
                        .shr_s => .sar_imm,
                        .rotl => .rol_imm,
                        .rotr => .ror_imm,
                        else => unreachable,
                    };
                    const shift_amt: u8 = @truncate(b_inst.data.imm64 & 63);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{ .payload = shift_amt });
                } else {
                    const eff_b = stripRedundantShiftCount(self.func, inst, self.fusion);
                    const b_v = self.vregOf(eff_b);
                    if (self.opts.has_bmi2 and (inst.op == .shl or inst.op == .shr_u or inst.op == .shr_s) and (inst.ty == .i32 or inst.ty == .i64)) {
                        // BMI2 3-address non-destructive flag-free variable shift:
                        // shift count can live in ANY GP register (no `rcx` pinning!).
                        const op: X86Op = switch (inst.op) {
                            .shl => .shlx,
                            .shr_u => .shrx,
                            .shr_s => .sarx,
                            else => unreachable,
                        };
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                            .{ .vreg = b_v, .kind = .use },
                        }, .{});
                        return;
                    }
                    const op: X86Op = switch (inst.op) {
                        .shl => .shl_cl,
                        .shr_u => .shr_cl,
                        .shr_s => .sar_cl,
                        .rotl => .rol_cl,
                        .rotr => .ror_cl,
                        else => unreachable,
                    };
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = a_v, .kind = .use },
                        .{ .vreg = b_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                    }, .{});
                }
            },
            .neg => {
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                if (inst.ty == .i1) {
                    // For u1 (`.i1`), -% x == x (mod 2); mask to ensure clean 0/1.
                    const payload = try self.addCastOp(.{ .src_bytes = 1, .dst_bytes = 1 });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.trunc_i1), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{ .payload = payload });
                } else {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.neg), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{});
                }
            },
            .bit_not => {
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                const op: X86Op = if (inst.ty == .i1) .bool_not else .bit_not;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = a_v, .kind = .use },
                }, .{});
            },
            .bswap => {
                if (inst.ty != .i16 and inst.ty != .i32 and inst.ty != .i64) return error.Unsupported;
                const dst = self.vregOf(iid);
                const src_id = inst.data.un.a;
                if (self.fused_bswap_load[src_id.index()]) {
                    const ld = self.func.instConst(src_id);
                    const bs = scalarByteSize(ld.ty) orelse return error.Unsupported;
                    switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                        .stack => |st| {
                            const payload = try self.addMemOp(.{ .slot = st.slot, .disp = st.disp, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_load), &.{
                                .{ .vreg = dst, .kind = .def },
                            }, .{ .payload = payload });
                        },
                        .stack_sib => |s| {
                            const payload = try self.addMemOp(.{ .slot = s.slot, .disp = s.disp, .byte_size = bs, .scale = s.scale });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_load), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .sib => |s| {
                            const payload = try self.addMemOp(.{ .disp = s.disp, .byte_size = bs, .scale = s.scale });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_load), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addMemOp(.{ .disp = rd.disp, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_load), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg => |r| {
                            const payload = try self.addMemOp(.{ .disp = ld.data.load.off, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_load), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(r), .kind = .use },
                            }, .{ .payload = payload });
                        },
                    }
                    return;
                }
                const a_v = self.vregOf(src_id);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bswap), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = a_v, .kind = .use },
                }, .{});
            },
            .clz => {
                if (inst.ty != .i32 and inst.ty != .i64) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                const op: X86Op = if (self.opts.has_lzcnt) .clz else .clz_bsr;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{});
            },
            .ctz => {
                if (inst.ty != .i32 and inst.ty != .i64) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                const op: X86Op = if (self.opts.has_bmi) .ctz else .ctz_bsf;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{});
            },
            .popcnt => {
                if (!self.opts.has_popcnt) return error.Unsupported;
                if (inst.ty != .i32 and inst.ty != .i64) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.popcnt), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{});
            },
            .zext, .sext, .trunc => {
                const dst = self.vregOf(iid);
                const src_inst = self.func.instConst(inst.data.un.a);
                if ((inst.op == .zext or inst.op == .sext) and self.fused_zext_load[inst.data.un.a.index()]) {
                    // Load of i8/i16/i32 zero- or sign-extends directly into 32/64-bit GP dst!
                    try self.lowerLoadIntoSigned(mb, dst, src_inst, inst.op == .sext);
                    return;
                }
                const src_ty = src_inst.ty;
                const src_bs = scalarByteSize(src_ty) orelse return error.Unsupported;
                const dst_bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.un.a);
                // On x86_64, GP loads of i8/i16/i32 (`movzbl`/`movzwl`/`movl`) and their
                // spill reloads (`load_spill`) always zero-extend all 64 bits of the GP register,
                // and `move_reg` copies all 64 bits. Thus widening a non-fused i8/i16/i32 load
                // needs no `movzx`; emit a coalescable 64-bit identity move (`.trunc` 8->8,
                // `is_move = true`) so regalloc eliminates the instruction entirely when coalesced.
                if (inst.op == .zext and src_inst.op == .load and
                    (src_ty == .i8 or src_ty == .i16 or src_ty == .i32) and
                    !isUnextLoadRip(self.func, src_inst, self.opts))
                {
                    const payload = try self.addCastOp(.{ .src_bytes = 8, .dst_bytes = 8 });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.trunc), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{ .flags = .{ .is_move = true }, .payload = payload });
                    return;
                }
                if (inst.op == .sext and src_ty == .i1) return error.Unsupported;
                const elidable_zext32 = inst.op == .zext and src_bs == 4 and dst_bs == 8 and
                    isGuaranteedZeroExt32(self.func, inst.data.un.a, self.opts);
                const elidable_zext_narrow = inst.op == .zext and (src_ty == .i8 or src_ty == .i16) and
                    isGuaranteedZeroExt64(self.func, self.cfg, inst.data.un.a, self.opts);
                const elidable_trunc32 = inst.op == .trunc and src_bs == 8 and dst_bs == 4 and
                    isUpper32Zero64(self.func, inst.data.un.a, self.opts, 4);
                const payload = try self.addCastOp(.{
                    .src_bytes = src_bs,
                    .dst_bytes = dst_bs,
                    .signed = inst.op == .sext,
                    .src_zero_ext_32 = elidable_zext32 or elidable_trunc32,
                    .src_zero_ext_narrow = elidable_zext_narrow,
                });
                const op: X86Op = switch (inst.op) {
                    .zext => .zext,
                    .sext => .sext,
                    .trunc => if (inst.ty == .i1) .trunc_i1 else .trunc,
                    else => unreachable,
                };
                // Narrow GP truncations to 1B/2B (not `.i1`), and 4B truncations whose source is
                // already proven upper-32-zero, emit ZERO instructions when `dst == src`; mark
                // `is_move = true` so regalloc coalesces them away!
                const coalescable_trunc = inst.op == .trunc and inst.ty != .i1 and
                    (dst_bs == 1 or dst_bs == 2 or elidable_trunc32);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .flags = .{ .is_move = elidable_zext32 or elidable_zext_narrow or coalescable_trunc }, .payload = payload });
            },
            .ptr_to_int, .int_to_ptr => {
                const dst = self.vregOf(iid);
                if (inst.op == .int_to_ptr) {
                    const src = self.func.instConst(inst.data.un.a);
                    if (src.op == .iconst) {
                        const payload = try self.addImm64(src.data.imm64);
                        const imm_s: i64 = @bitCast(src.data.imm64);
                        const is_movabs = src.data.imm64 > std.math.maxInt(u32) and (imm_s < std.math.minInt(i32) or imm_s >= 0);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                        }, .{
                            .flags = .{ .is_remat = true, .is_hoistable = is_movabs },
                            .payload = payload,
                        });
                        return;
                    }
                }
                const a_v = self.vregOf(inst.data.un.a);
                // 64-bit identity move (coalesced by regalloc!).
                const payload = try self.addCastOp(.{ .src_bytes = 8, .dst_bytes = 8 });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.trunc), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .flags = .{ .is_move = true }, .payload = payload });
            },
            .bitcast => {
                const dst = self.vregOf(iid);
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_rc = scalarRegClass(src_ty) orelse return error.Unsupported;
                const dst_rc = scalarRegClass(inst.ty) orelse return error.Unsupported;
                const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.un.a);
                const payload = try self.addCastOp(.{ .src_bytes = bs, .dst_bytes = bs });
                const op: X86Op = if (src_rc == .gp and dst_rc == .fp)
                    .bitcast_gp_to_fp
                else if (src_rc == .fp and dst_rc == .gp)
                    .bitcast_fp_to_gp
                else if (src_rc == .gp and dst_rc == .gp)
                    .trunc
                else
                    return error.Unsupported;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .int_to_float_s, .int_to_float_u => {
                const dst = self.vregOf(iid);
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_bs = scalarByteSize(src_ty) orelse return error.Unsupported;
                const dst_bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.un.a);
                const payload = try self.addCastOp(.{
                    .src_bytes = src_bs,
                    .dst_bytes = dst_bs,
                    .signed = inst.op == .int_to_float_s,
                });
                const op: X86Op = if (inst.op == .int_to_float_s) .int_to_float_s else .int_to_float_u;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .float_to_int_s, .float_to_int_u => {
                const dst = self.vregOf(iid);
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_bs = scalarByteSize(src_ty) orelse return error.Unsupported;
                const dst_bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                if (inst.op == .float_to_int_u and dst_bs == 8) return error.Unsupported; // u64 saturating/offset deferred to M7
                const a_v = self.vregOf(inst.data.un.a);
                const payload = try self.addCastOp(.{
                    .src_bytes = src_bs,
                    .dst_bytes = dst_bs,
                    .signed = inst.op == .float_to_int_s,
                });
                const op: X86Op = if (inst.op == .float_to_int_s) .float_to_int_s else .float_to_int_u;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .float_cast => {
                const dst = self.vregOf(iid);
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_bs = scalarByteSize(src_ty) orelse return error.Unsupported;
                const dst_bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.un.a);
                const payload = try self.addCastOp(.{ .src_bytes = src_bs, .dst_bytes = dst_bs });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.float_cast), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .fadd, .fsub, .fmul, .fdiv => {
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.bin.a);
                const b_v = self.vregOf(inst.data.bin.b);
                const op: X86Op = switch (inst.op) {
                    .fadd => .fadd,
                    .fsub => .fsub,
                    .fmul => .fmul,
                    .fdiv => .fdiv,
                    else => unreachable,
                };
                const def_constraint: mach.RegConstraint = if (self.opts.has_avx) .any else .{ .tied = 1 };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_constraint },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{});
            },
            .fma => {
                if (!self.opts.has_fma or (inst.ty != .f32 and inst.ty != .f64)) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.fma.a);
                const b_v = self.vregOf(inst.data.fma.b);
                const c_v = self.vregOf(inst.data.fma.c);
                // `vfmadd132ss/sd dst(=a), c, b` computes `a * b + c` with single IEEE-754 rounding.
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fma), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                    .{ .vreg = c_v, .kind = .use },
                }, .{});
            },
            .fexp, .f16_to_f32, .gpu_pack_f16x2, .gpu_mma, .gpu_mma_extract, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_ldmatrix_extract => return error.Unsupported,
            .fneg, .fabs, .fsqrt => {
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                if (inst.op == .fsqrt) {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fsqrt), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{});
                } else {
                    const op: X86Op = if (inst.op == .fneg) .fneg else .fabs;
                    const def_constraint: mach.RegConstraint = if (self.opts.has_avx) .any else .{ .tied = 1 };
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = def_constraint },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{});
                }
            },
            .icmp => {
                const dst = self.vregOf(iid);
                if (matchAsciiVreduceCmp(self.func, inst, self.opts)) |am| {
                    const mask_vr = try vf.addVReg(self.gpa, .gp, 4);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vmovemask), &.{
                        .{ .vreg = mask_vr, .kind = .def },
                        .{ .vreg = self.vregOf(am.vec_id), .kind = .use },
                    }, .{});
                    const payload = try self.addCmpOp(.{
                        .is_fp = false,
                        .icond = am.cond,
                        .byte_size = 4,
                        .imm32 = 0,
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.icmp_imm), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = mask_vr, .kind = .use },
                    }, .{ .payload = payload });
                } else {
                    const lhs_ty = self.func.instConst(inst.data.icmp.a).ty;
                    const bs = scalarByteSize(lhs_ty) orelse return error.Unsupported;
                    if (self.constI32(inst.data.icmp.b, bs)) |imm| {
                        const a_v = self.vregOf(inst.data.icmp.a);
                        const payload = try self.addCmpOp(.{
                            .is_fp = false,
                            .icond = inst.data.icmp.cond,
                            .byte_size = bs,
                            .imm32 = imm,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.icmp_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .payload = payload });
                    } else if (self.constI32(inst.data.icmp.a, bs)) |imm| {
                        const b_v = self.vregOf(inst.data.icmp.b);
                        const payload = try self.addCmpOp(.{
                            .is_fp = false,
                            .icond = swapICmpCond(inst.data.icmp.cond),
                            .byte_size = bs,
                            .imm32 = imm,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.icmp_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = b_v, .kind = .use },
                        }, .{ .payload = payload });
                    } else {
                        const a_v = self.vregOf(inst.data.icmp.a);
                        const b_v = self.vregOf(inst.data.icmp.b);
                        const payload = try self.addCmpOp(.{
                            .is_fp = false,
                            .icond = inst.data.icmp.cond,
                            .byte_size = bs,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.icmp), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                            .{ .vreg = b_v, .kind = .use },
                        }, .{ .payload = payload });
                    }
                }
            },
            .fcmp => {
                const dst = self.vregOf(iid);
                const lhs_ty = self.func.instConst(inst.data.fcmp.a).ty;
                const bs = scalarByteSize(lhs_ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.fcmp.a);
                const b_v = self.vregOf(inst.data.fcmp.b);
                const payload = try self.addCmpOp(.{
                    .is_fp = true,
                    .fcond = inst.data.fcmp.cond,
                    .byte_size = bs,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fcmp), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .select => {
                const dst = self.vregOf(iid);
                const cond_id = inst.data.select.cond;
                const t_v = self.vregOf(inst.data.select.t);
                const f_v = self.vregOf(inst.data.select.f);
                const rc = scalarRegClass(inst.ty) orelse return error.Unsupported;
                if (rc == .gp) {
                    if (self.fused_cmp[cond_id.index()]) {
                        const ci = self.func.instConst(cond_id);
                        assert(ci.op == .icmp);
                        if (matchAsciiVreduceCmp(self.func, ci, self.opts)) |am| {
                            const mask_vr = try vf.addVReg(self.gpa, .gp, 4);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vmovemask), &.{
                                .{ .vreg = mask_vr, .kind = .def },
                                .{ .vreg = self.vregOf(am.vec_id), .kind = .use },
                            }, .{});
                            const payload = try self.addCmpOp(.{
                                .is_fp = false,
                                .icond = am.cond,
                                .byte_size = 4,
                                .imm32 = 0,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_imm_select_gp), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                                .{ .vreg = t_v, .kind = .use },
                                .{ .vreg = f_v, .kind = .use },
                                .{ .vreg = mask_vr, .kind = .use },
                            }, .{ .payload = payload });
                        } else {
                            const lhs_ty = self.func.instConst(ci.data.icmp.a).ty;
                            const bs = scalarByteSize(lhs_ty) orelse return error.Unsupported;
                            if (self.constI32(ci.data.icmp.b, bs)) |imm| {
                                const a_v = self.vregOf(ci.data.icmp.a);
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = ci.data.icmp.cond,
                                    .byte_size = bs,
                                    .imm32 = imm,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_imm_select_gp), &.{
                                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                                    .{ .vreg = t_v, .kind = .use },
                                    .{ .vreg = f_v, .kind = .use },
                                    .{ .vreg = a_v, .kind = .use },
                                }, .{ .payload = payload });
                            } else if (self.constI32(ci.data.icmp.a, bs)) |imm| {
                                const b_v = self.vregOf(ci.data.icmp.b);
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = swapICmpCond(ci.data.icmp.cond),
                                    .byte_size = bs,
                                    .imm32 = imm,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_imm_select_gp), &.{
                                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                                    .{ .vreg = t_v, .kind = .use },
                                    .{ .vreg = f_v, .kind = .use },
                                    .{ .vreg = b_v, .kind = .use },
                                }, .{ .payload = payload });
                            } else {
                                const a_v = self.vregOf(ci.data.icmp.a);
                                const b_v = self.vregOf(ci.data.icmp.b);
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = ci.data.icmp.cond,
                                    .byte_size = bs,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_select_gp), &.{
                                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                                    .{ .vreg = t_v, .kind = .use },
                                    .{ .vreg = f_v, .kind = .use },
                                    .{ .vreg = a_v, .kind = .use },
                                    .{ .vreg = b_v, .kind = .use },
                                }, .{ .payload = payload });
                            }
                        }
                    } else {
                        const c_v = self.vregOf(cond_id);
                        // def0 tied to f_v (op[3]); cmovne dst, t_v!
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.select_gp), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 3 } },
                            .{ .vreg = c_v, .kind = .use },
                            .{ .vreg = t_v, .kind = .use },
                            .{ .vreg = f_v, .kind = .use },
                        }, .{});
                    }
                } else {
                    if (matchFpMinMaxSelect(self.func, inst)) |mm| {
                        const s1_v = self.vregOf(mm.src1);
                        const s2_v = self.vregOf(mm.src2);
                        // SSE2 `minss/maxss/minsd/maxsd dst, src2` computes `dst = (dst </> src2) ? dst : src2`
                        // (so `dst` MUST tie to `src1`); AVX `vminss/vmaxss/...` is 3-addr non-destructive.
                        const def_constraint: mach.RegConstraint = if (self.opts.has_avx) .any else .{ .tied = 1 };
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(mm.op), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = def_constraint },
                            .{ .vreg = s1_v, .kind = .use },
                            .{ .vreg = s2_v, .kind = .use },
                        }, .{});
                    } else {
                        const c_v = self.vregOf(cond_id);
                        // def0 tied to t_v (op[2]); test c; jnz done; movsd dst, f_v
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.select_fp), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                            .{ .vreg = c_v, .kind = .use },
                            .{ .vreg = t_v, .kind = .use },
                            .{ .vreg = f_v, .kind = .use },
                        }, .{});
                    }
                }
            },
            .call, .call_indirect => {
                const is_indirect = inst.op == .call_indirect;
                if (!is_indirect and inst.data.call.sym_kind != .nav) return error.Unsupported;
                const raw_args = self.func.extraInsts(inst.data.call.args);
                if (is_indirect and raw_args.len == 0) return error.Unsupported;

                var ops: std.ArrayListUnmanaged(Operand) = .empty;
                defer ops.deinit(self.gpa);

                if (inst.ty != .void) {
                    const ret_rc = scalarRegClass(inst.ty) orelse return error.Unsupported;
                    const ret_reg = if (ret_rc == .gp) xtarget.auto_int_return_regs[0] else xtarget.auto_sse_return_reg;
                    try ops.append(self.gpa, .{
                        .vreg = self.vregOf(iid),
                        .kind = .def,
                        .constraint = .{ .fixed = ret_reg },
                    });
                }
                if (ret2_id) |r2| {
                    const r2_ty = self.func.instConst(r2).ty;
                    if (scalarRegClass(r2_ty) != .gp) return error.Unsupported;
                    try ops.append(self.gpa, .{
                        .vreg = self.vregOf(r2),
                        .kind = .def,
                        .constraint = .{ .fixed = xtarget.auto_int_return_regs[1] },
                    });
                }

                var fused_call_mem_idx: ?u32 = null;
                if (is_indirect and self.call_mem_ld[iid.index()] == raw_args[0]) {
                    const ld = self.func.instConst(raw_args[0]);
                    const addr = matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts);
                    var mem_op: MemOp = .{ .byte_size = 8 };
                    switch (addr) {
                        .reg => |r| {
                            mem_op.disp = ld.data.load.off;
                            try ops.append(self.gpa, .{ .vreg = self.vregOf(r), .kind = .use });
                        },
                        .reg_disp => |rd| {
                            mem_op.disp = rd.disp;
                            try ops.append(self.gpa, .{ .vreg = self.vregOf(rd.base), .kind = .use });
                        },
                        .sib => |s| {
                            mem_op.disp = s.disp;
                            mem_op.scale = s.scale;
                            mem_op.is_fp = true; // marks SIB addressing for `call_indirect_mem`
                            try ops.append(self.gpa, .{ .vreg = self.vregOf(s.base), .kind = .use });
                            try ops.append(self.gpa, .{ .vreg = self.vregOf(s.index), .kind = .use });
                        },
                        .stack, .stack_sib => unreachable,
                    }
                    fused_call_mem_idx = try self.addMemOp(mem_op);
                } else if (is_indirect) {
                    try ops.append(self.gpa, .{
                        .vreg = self.vregOf(raw_args[0]),
                        .kind = .use,
                    });
                }
                const is_sysv_call = inst.data.call.cc == @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
                const is_win64_call = inst.data.call.cc == @backingInt(std.builtin.CallingConvention.Tag.x86_64_win);
                const sysv_varargs = inst.data.call.sysv_varargs_fp_count;
                if (sysv_varargs != .none) {
                    if (!is_sysv_call or sysv_varargs.count().? > 8) return error.Unsupported;
                }
                const call_args = if (is_indirect) raw_args[1..] else raw_args;
                const call_int_regs: []const mach.PhysReg = if (is_sysv_call)
                    &xtarget.sysv_int_param_regs
                else if (is_win64_call)
                    &xtarget.win64_int_param_regs
                else if (self.opts.use_sysv_auto_regs)
                    (if (self.opts.any_error_tracing) xtarget.auto_int_param_regs_kernel[0..7] else &xtarget.auto_int_param_regs_kernel)
                else if (self.opts.any_error_tracing)
                    xtarget.auto_int_param_regs[0..7]
                else
                    &xtarget.auto_int_param_regs;
                var gp_i: usize = 0;
                var fp_i: usize = 0;
                var win64_pos: usize = 0;
                for (call_args) |arg_id| {
                    const arg_ty = self.func.instConst(arg_id).ty;
                    const arg_rc = scalarRegClass(arg_ty) orelse return error.Unsupported;
                    const preg = if (is_win64_call) blk: {
                        if (win64_pos >= 4) return error.Unsupported;
                        const r = switch (arg_rc) {
                            .gp => xtarget.win64_int_param_regs[win64_pos],
                            .fp => xtarget.win64_fp_param_regs[win64_pos],
                        };
                        win64_pos += 1;
                        break :blk r;
                    } else switch (arg_rc) {
                        .gp => blk: {
                            if (gp_i >= call_int_regs.len) return error.Unsupported;
                            const r = call_int_regs[gp_i];
                            gp_i += 1;
                            break :blk r;
                        },
                        .fp => blk: {
                            if (fp_i >= xtarget.auto_sse_param_regs.len) return error.Unsupported;
                            const r = xtarget.auto_sse_param_regs[fp_i];
                            fp_i += 1;
                            break :blk r;
                        },
                    };
                    try ops.append(self.gpa, .{
                        .vreg = self.vregOf(arg_id),
                        .kind = .use,
                        .constraint = .{ .fixed = preg },
                    });
                }
                // Under SysV AMD64 ABI §3.5.7, `%al` must be an upper bound (`fp_i <= fp_n <= 8`)
                // on the SSE vector registers passed; under-counting would drop variadic FP args.
                if (sysv_varargs.count()) |fp_n| {
                    if (fp_n < fp_i) return error.Unsupported;
                }

                const clobbers_gp = if (is_sysv_call)
                    xtarget.sysv_call_clobbers_gp
                else if (is_win64_call)
                    xtarget.win64_call_clobbers_gp
                else if (self.opts.use_sysv_auto_regs)
                    (if (self.opts.any_error_tracing) xtarget.auto_call_clobbers_gp_kernel_err_trace else xtarget.auto_call_clobbers_gp_kernel)
                else if (self.opts.any_error_tracing)
                    xtarget.auto_call_clobbers_gp_err_trace
                else
                    xtarget.auto_call_clobbers_gp;
                // Conservatively treat all outgoing calls (including `.x86_64_win`) as clobbering
                // `xmm0..xmm15`: upstream `CodeGen.zig` fallback Win64 callees do not preserve
                // `xmm6..xmm15`, and AVX2 upper 128-bit YMM lanes are volatile on Win64.
                // (ZestSSA `.win64` callees still strictly save/restore `xmm6..xmm15` for external callers.)
                const clobbers_fp = xtarget.auto_call_clobbers_fp;
                self.out.has_calls = true;
                if (is_sysv_call or is_win64_call) {
                    if (self.out.outgoing_calls == .none) {
                        self.out.outgoing_calls = .c_abi_only;
                    }
                } else {
                    self.out.outgoing_calls = .includes_auto;
                }
                if (is_indirect) {
                    if (fused_call_mem_idx) |mem_idx| {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.call_indirect_mem), ops.items, .{
                            .flags = .{ .is_call = true },
                            .payload = encodeCallIndirectMemPayload(mem_idx, sysv_varargs),
                            .clobbers_gp = clobbers_gp,
                            .clobbers_fp = clobbers_fp,
                        });
                    } else {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.call_indirect), ops.items, .{
                            .flags = .{ .is_call = true },
                            .payload = encodeCallIndirectVarArgs(sysv_varargs),
                            .clobbers_gp = clobbers_gp,
                            .clobbers_fp = clobbers_fp,
                        });
                    }
                } else {
                    const nav_idx: u32 = @intCast(self.out.call_navs.items.len);
                    try self.out.call_navs.append(self.gpa, .{
                        .nav_id = inst.data.call.sym_id,
                        .sysv_varargs_fp_count = sysv_varargs,
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.call_nav), ops.items, .{
                        .flags = .{ .is_call = true },
                        .payload = nav_idx,
                        .clobbers_gp = clobbers_gp,
                        .clobbers_fp = clobbers_fp,
                    });
                }
            },
            .call_ret2 => unreachable,
            .jmp => {
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.jmp), &.{}, .{
                    .flags = .{ .is_terminator = true },
                });
                try self.addEdgeFromRange(mb, inst.data.jmp.target, inst.data.jmp.args);
            },
            .br_if => {
                const cond_id = inst.data.br_if.cond;
                if (matchBitmaskBranch(self.func, cond_id)) |bt| {
                    const diff_v = self.vregOf(bt.diff);
                    const mask_v = self.vregOf(bt.mask);
                    const payload = try self.addCmpOp(.{
                        .is_fp = false,
                        .icond = .ule,
                        .byte_size = bt.byte_size,
                        .imm32 = bt.span,
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_bt), &.{
                        .{ .vreg = diff_v, .kind = .use },
                        .{ .vreg = mask_v, .kind = .use },
                    }, .{
                        .flags = .{ .is_terminator = true },
                        .payload = payload,
                    });
                } else if (self.fused_cmp[cond_id.index()]) {
                    const bmi = self.br_if_mem_imm[cond_id.index()];
                    if (bmi.ld != .none) {
                        const ld = self.func.instConst(bmi.ld);
                        const direct_sym_cmp = if (!bmi.is_bit_test)
                            matchDirectSymCmpImm(self.func, ld.data.load.ptr, ld.data.load.off, bmi.byte_size)
                        else
                            null;
                        if (direct_sym_cmp) |ds| {
                            const payload = try self.addCmpOp(.{
                                .is_fp = false,
                                .icond = bmi.cond,
                                .byte_size = bmi.byte_size,
                                .disp = ds.disp,
                                .imm32 = bmi.imm32,
                                .uav_id = if (ds.sym_kind == .uav) ds.sym_id else NONE_UAV,
                                .nav_id = if (ds.sym_kind == .nav) ds.sym_id else NONE_UAV,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_cmp_rip_imm), &.{}, .{
                                .flags = .{ .is_terminator = true },
                                .payload = payload,
                            });
                        } else {
                            const mem_op: X86Op = if (bmi.is_bit_test) .br_if_test_mem_imm else .br_if_icmp_mem_imm;
                            const sib_op: X86Op = if (bmi.is_bit_test) .br_if_test_sib_imm else .br_if_icmp_sib_imm;
                            // Explicitly use `matchMemAddr` (NEVER static `.uav`/`.nav` SIB) because
                            // `cmp`/`test $imm, [mem]` has trailing immediate byte(s) after disp32.
                            switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                                .stack => |st| {
                                    const payload = try self.addCmpOp(.{
                                        .slot = st.slot,
                                        .is_fp = false,
                                        .icond = bmi.cond,
                                        .byte_size = bmi.byte_size,
                                        .disp = st.disp,
                                        .imm32 = bmi.imm32,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(mem_op), &.{}, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                },
                                .stack_sib => |s| {
                                    const payload = try self.addCmpOp(.{
                                        .slot = s.slot,
                                        .is_fp = false,
                                        .icond = bmi.cond,
                                        .byte_size = bmi.byte_size,
                                        .scale = s.scale,
                                        .disp = s.disp,
                                        .imm32 = bmi.imm32,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(sib_op), &.{
                                        .{ .vreg = self.vregOf(s.index), .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                },
                                .sib => |s| {
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = bmi.cond,
                                        .byte_size = bmi.byte_size,
                                        .scale = s.scale,
                                        .disp = s.disp,
                                        .imm32 = bmi.imm32,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(sib_op), &.{
                                        .{ .vreg = self.vregOf(s.base), .kind = .use },
                                        .{ .vreg = self.vregOf(s.index), .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                },
                                .reg_disp => |rd| {
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = bmi.cond,
                                        .byte_size = bmi.byte_size,
                                        .disp = rd.disp,
                                        .imm32 = bmi.imm32,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(mem_op), &.{
                                        .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                },
                                .reg => |r| {
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = bmi.cond,
                                        .byte_size = bmi.byte_size,
                                        .disp = ld.data.load.off,
                                        .imm32 = bmi.imm32,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(mem_op), &.{
                                        .{ .vreg = self.vregOf(r), .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                },
                            }
                        }
                    } else {
                        const ci = self.func.instConst(cond_id);
                        if (ci.op == .icmp) {
                            if (matchBitTestRegBranch(self.func, ci, self.fusion)) |btr| {
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = btr.cond,
                                    .byte_size = btr.byte_size,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_bt_reg), &.{
                                    .{ .vreg = self.vregOf(btr.src), .kind = .use },
                                    .{ .vreg = self.vregOf(btr.bit_idx), .kind = .use },
                                }, .{
                                    .flags = .{ .is_terminator = true },
                                    .payload = payload,
                                });
                            } else if (matchBitTestBranch(self.func, ci, self.use_counts, self.gp_alu_fused_mem)) |btb| {
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .is_sign_bit = btb.is_sign_bit,
                                    .icond = btb.cond,
                                    .byte_size = btb.byte_size,
                                    .imm32 = btb.imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_test_imm), &.{
                                    .{ .vreg = self.vregOf(btb.src), .kind = .use },
                                }, .{
                                    .flags = .{ .is_terminator = true },
                                    .payload = payload,
                                });
                            } else if (matchBtImmBranch(self.func, ci, self.use_counts, self.gp_alu_fused_mem)) |btb| {
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = btb.cond,
                                    .byte_size = 8,
                                    .imm32 = btb.imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_bt_imm), &.{
                                    .{ .vreg = self.vregOf(btb.src), .kind = .use },
                                }, .{
                                    .flags = .{ .is_terminator = true },
                                    .payload = payload,
                                });
                            } else if (matchAsciiVreduceCmp(self.func, ci, self.opts)) |am| {
                                const mask_vr = try vf.addVReg(self.gpa, .gp, 4);
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vmovemask), &.{
                                    .{ .vreg = mask_vr, .kind = .def },
                                    .{ .vreg = self.vregOf(am.vec_id), .kind = .use },
                                }, .{});
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = am.cond,
                                    .byte_size = 4,
                                    .imm32 = 0,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_imm), &.{
                                    .{ .vreg = mask_vr, .kind = .use },
                                }, .{
                                    .flags = .{ .is_terminator = true },
                                    .payload = payload,
                                });
                            } else {
                                const lhs_ty = self.func.instConst(ci.data.icmp.a).ty;
                                const bs = scalarByteSize(lhs_ty) orelse return error.Unsupported;
                                if (self.constI32(ci.data.icmp.b, bs)) |imm| {
                                    const a_v = self.vregOf(ci.data.icmp.a);
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = ci.data.icmp.cond,
                                        .byte_size = bs,
                                        .imm32 = imm,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_imm), &.{
                                        .{ .vreg = a_v, .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                } else if (self.constI32(ci.data.icmp.a, bs)) |imm| {
                                    const b_v = self.vregOf(ci.data.icmp.b);
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = swapICmpCond(ci.data.icmp.cond),
                                        .byte_size = bs,
                                        .imm32 = imm,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_imm), &.{
                                        .{ .vreg = b_v, .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                } else if (self.fused_cmp_load[ci.data.icmp.b.index()] or self.fused_cmp_load[ci.data.icmp.a.index()]) {
                                    const load_on_rhs = self.fused_cmp_load[ci.data.icmp.b.index()];
                                    const ld_id = if (load_on_rhs) ci.data.icmp.b else ci.data.icmp.a;
                                    const reg_id = if (load_on_rhs) ci.data.icmp.a else ci.data.icmp.b;
                                    const cmp_cond = if (load_on_rhs) ci.data.icmp.cond else swapICmpCond(ci.data.icmp.cond);
                                    const ld = self.func.instConst(ld_id);
                                    const reg_v = self.vregOf(reg_id);
                                    switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                                        .stack_sib => |s| {
                                            const payload = try self.addCmpOp(.{
                                                .slot = s.slot,
                                                .is_fp = false,
                                                .icond = cmp_cond,
                                                .byte_size = bs,
                                                .scale = s.scale,
                                                .imm32 = s.disp,
                                            });
                                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_sib), &.{
                                                .{ .vreg = reg_v, .kind = .use },
                                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                                            }, .{
                                                .flags = .{ .is_terminator = true },
                                                .payload = payload,
                                            });
                                        },
                                        .sib => |s| {
                                            const payload = try self.addCmpOp(.{
                                                .is_fp = false,
                                                .icond = cmp_cond,
                                                .byte_size = bs,
                                                .scale = s.scale,
                                                .imm32 = s.disp,
                                            });
                                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_sib), &.{
                                                .{ .vreg = reg_v, .kind = .use },
                                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                                            }, .{
                                                .flags = .{ .is_terminator = true },
                                                .payload = payload,
                                            });
                                        },
                                        .reg_disp => |rd| {
                                            const payload = try self.addCmpOp(.{
                                                .is_fp = false,
                                                .icond = cmp_cond,
                                                .byte_size = bs,
                                                .imm32 = rd.disp,
                                            });
                                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_mem), &.{
                                                .{ .vreg = reg_v, .kind = .use },
                                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                            }, .{
                                                .flags = .{ .is_terminator = true },
                                                .payload = payload,
                                            });
                                        },
                                        .reg => |r| {
                                            const payload = try self.addCmpOp(.{
                                                .is_fp = false,
                                                .icond = cmp_cond,
                                                .byte_size = bs,
                                                .imm32 = ld.data.load.off,
                                            });
                                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_mem), &.{
                                                .{ .vreg = reg_v, .kind = .use },
                                                .{ .vreg = self.vregOf(r), .kind = .use },
                                            }, .{
                                                .flags = .{ .is_terminator = true },
                                                .payload = payload,
                                            });
                                        },
                                        .stack => unreachable,
                                    }
                                } else {
                                    const a_v = self.vregOf(ci.data.icmp.a);
                                    const b_v = self.vregOf(ci.data.icmp.b);
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = ci.data.icmp.cond,
                                        .byte_size = bs,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp), &.{
                                        .{ .vreg = a_v, .kind = .use },
                                        .{ .vreg = b_v, .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                }
                            }
                        } else {
                            assert(ci.op == .fcmp);
                            const lhs_ty = self.func.instConst(ci.data.fcmp.a).ty;
                            const bs = scalarByteSize(lhs_ty) orelse return error.Unsupported;
                            const a_v = self.vregOf(ci.data.fcmp.a);
                            const b_v = self.vregOf(ci.data.fcmp.b);
                            const payload = try self.addCmpOp(.{
                                .is_fp = true,
                                .fcond = ci.data.fcmp.cond,
                                .byte_size = bs,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_fcmp), &.{
                                .{ .vreg = a_v, .kind = .use },
                                .{ .vreg = b_v, .kind = .use },
                            }, .{
                                .flags = .{ .is_terminator = true },
                                .payload = payload,
                            });
                        }
                    }
                } else {
                    const cond_v = self.vregOf(cond_id);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if), &.{
                        .{ .vreg = cond_v, .kind = .use },
                    }, .{ .flags = .{ .is_terminator = true } });
                }
                const br = self.func.getBrIf(inst.data.br_if.payload);
                try self.addEdgeFromRange(mb, br.then_bb, br.then_args);
                try self.addEdgeFromRange(mb, br.else_bb, br.else_args);
            },
            .br_table => {
                const view = self.func.getBrTable(inst.data.br_table.payload);
                if (view.case_count > 1024) return error.Unsupported;
                const val_ty = self.func.instConst(inst.data.br_table.val).ty;
                const bs = scalarByteSize(val_ty) orelse return error.Unsupported;
                const val_v = self.vregOf(inst.data.br_table.val);

                // succ[0] = default_bb; deduplicate identical (target, args) across cases so
                // multi-value prongs (e.g. `' ' | '\t' | '\n' | '\r'`) share one successor edge,
                // avoiding duplicate critical-edge trampolines and enabling 64-bit `bt` bitmask lowering!
                try self.addEdgeFromRange(mb, view.default_bb, view.default_args);
                const cases_start: u32 = @intCast(self.out.br_table_cases.items.len);
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(self.func, @intCast(ci));
                    const tgt_mb = MBlockId.fromIndex(c.target.index());
                    const c_args = self.func.extraInsts(c.args);
                    const succs = vf.blockConst(mb).succs.items;
                    var found_si: ?u32 = null;
                    for (succs[1..], 1..) |edge, si| {
                        if (edge.target != tgt_mb or edge.args.len != c_args.len) continue;
                        const edge_vregs = vf.edge_args.items[edge.args.start .. edge.args.start + edge.args.len];
                        var eq = true;
                        for (c_args, edge_vregs) |aid, ev| {
                            if (self.vregOf(aid) != ev) {
                                eq = false;
                                break;
                            }
                        }
                        if (eq) {
                            found_si = @intCast(si);
                            break;
                        }
                    }
                    const si: u32 = if (found_si) |existing| existing else blk_new: {
                        const idx: u32 = @intCast(succs.len);
                        try self.addEdgeFromRange(mb, c.target, c.args);
                        break :blk_new idx;
                    };
                    try self.out.br_table_cases.append(self.gpa, .{
                        .lo = c.lo,
                        .hi = c.hi,
                        .succ_idx = si,
                    });
                }
                const tbl_idx: u32 = @intCast(self.out.br_tables.items.len);
                try self.out.br_tables.append(self.gpa, .{
                    .byte_size = bs,
                    .val_is_zext = isGuaranteedZeroExt64(self.func, self.cfg, inst.data.br_table.val, self.opts),
                    .cases_start = cases_start,
                    .cases_len = view.case_count,
                });
                const cases_slice = self.out.br_table_cases.items[cases_start .. cases_start + view.case_count];
                const succs_slice = vf.blockConst(mb).succs.items;
                if (shouldUseJumpTable(cases_slice, succs_slice, succs_slice[0].target, bs) != null) {
                    // Emit hoistable `lea table(%rip), v_base` so `mach_licm` lifts the
                    // jump-table base address out of dispatch loops into the preheader.
                    const v_base = try vf.addVReg(self.gpa, .gp, 8);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_table_base), &.{
                        .{ .vreg = v_base, .kind = .def },
                    }, .{
                        .flags = .{ .is_hoistable = true },
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_table), &.{
                        .{ .vreg = val_v, .kind = .use },
                        .{ .vreg = v_base, .kind = .use },
                    }, .{
                        .flags = .{ .is_terminator = true },
                        .payload = tbl_idx,
                    });
                } else {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_table), &.{
                        .{ .vreg = val_v, .kind = .use },
                    }, .{
                        .flags = .{ .is_terminator = true },
                        .payload = tbl_idx,
                    });
                }
            },
            .ret => {
                const vals = self.func.extraInsts(inst.data.ret.vals);
                var ops: [2]Operand = undefined;
                if (vals.len == 0) {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.ret), &.{}, .{
                        .flags = .{ .is_terminator = true, .is_ret = true },
                    });
                } else if (vals.len == 1) {
                    const rty = self.func.instConst(vals[0]).ty;
                    const rc = scalarRegClass(rty) orelse return error.Unsupported;
                    const preg = if (rc == .gp) xtarget.auto_int_return_regs[0] else xtarget.auto_sse_return_reg;
                    ops[0] = .{ .vreg = self.vregOf(vals[0]), .kind = .use, .constraint = .{ .fixed = preg } };
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.ret), ops[0..1], .{
                        .flags = .{ .is_terminator = true, .is_ret = true },
                    });
                } else {
                    assert(vals.len == 2);
                    ops[0] = .{ .vreg = self.vregOf(vals[0]), .kind = .use, .constraint = .{ .fixed = xtarget.auto_int_return_regs[0] } };
                    ops[1] = .{ .vreg = self.vregOf(vals[1]), .kind = .use, .constraint = .{ .fixed = xtarget.auto_int_return_regs[1] } };
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.ret), ops[0..2], .{
                        .flags = .{ .is_terminator = true, .is_ret = true },
                    });
                }
            },
            .trap => {
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.trap), &.{}, .{
                    .flags = .{ .is_terminator = true },
                });
            },
            .unreach => {
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.unreach), &.{}, .{
                    .flags = .{ .is_terminator = true },
                });
            },
            else => return error.Unsupported,
        }
    }

    fn emitFusedMulWideU(self: *Ctx, mb: MBlockId, lo_id: InstId, hi_id: InstId, a_id: InstId, b_id: InstId) Allocator.Error!void {
        const vf = &self.out.vfunc;
        const lo_v = self.vregOf(lo_id);
        const hi_v = self.vregOf(hi_id);
        const a_v = self.vregOf(a_id);
        const b_v = self.vregOf(b_id);
        if (self.opts.has_bmi2) {
            // BMI2 `mulx hi, lo, src` (implicit multiplier in `rdx`): 1 inst, zero clobbers!
            // `regalloc` guarantees the two `.def` operands receive distinct GP registers.
            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mulx_u), &.{
                .{ .vreg = hi_v, .kind = .def },
                .{ .vreg = lo_v, .kind = .def },
                .{ .vreg = a_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdx } },
                .{ .vreg = b_v, .kind = .use },
            }, .{});
        } else {
            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mul_wide_u), &.{
                .{ .vreg = lo_v, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rax } },
                .{ .vreg = hi_v, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rdx } },
                .{ .vreg = a_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
                .{ .vreg = b_v, .kind = .use },
            }, .{
                .clobbers_gp = xtarget.gp.rax.mask() | xtarget.gp.rdx.mask(),
            });
        }
    }
};

test "M6 Neon regression: x86_64 isel rejects i1 shifts and rotates" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const verify_mod = @import("../../verify.zig");

    for ([_]ir.Opcode{ .shl, .shr_u, .shr_s, .rotl, .rotr }) |op| {
        var f = Func.init("m6_neon_i1_shift", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i1);
        const c1 = try f.addIconst(gpa, bb0, .i1, 1);
        const r = try f.appendInst(gpa, bb0, op, .i1, .{ .bin = .{ .a = x, .b = c1 } });
        _ = try f.addRet(gpa, bb0, &.{r});

        try verify_mod.verify(gpa, &f);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{}));
    }
}

test "HashMap push: x86_64 isel fuses mul+mul_hi_u (BMI2 mulx & baseline mul), rorx, and int_to_ptr(0)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const verify_mod = @import("../../verify.zig");

    // 1. Wide multiply fusion (both hi-after-lo and reversed operands) + rorx_imm
    {
        var f = Func.init("wide_mul_rorx", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const c32 = try f.addIconst(gpa, bb0, .i64, 32);
        const rot = try f.appendInst(gpa, bb0, .rotl, .i64, .{ .bin = .{ .a = a, .b = c32 } });
        const lo = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = rot, .b = b } });
        const hi = try f.appendInst(gpa, bb0, .mul_hi_u, .i64, .{ .bin = .{ .a = b, .b = rot } });
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = lo, .b = hi } });
        _ = try f.addRet(gpa, bb0, &.{x});

        try verify_mod.verify(gpa, &f);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        // BMI2 mode: 1 mulx_u + 1 rorx_imm, 0 imul, 0 mul_hi_u!
        var bmi2 = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer bmi2.deinit(gpa);
        var n_mulx: usize = 0;
        var n_rorx: usize = 0;
        var n_imul: usize = 0;
        var n_mulhi: usize = 0;
        for (bmi2.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .mulx_u) n_mulx += 1;
            if (xop == .rorx_imm) n_rorx += 1;
            if (xop == .imul) n_imul += 1;
            if (xop == .mul_hi_u) n_mulhi += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_mulx);
        try testing.expectEqual(@as(usize, 1), n_rorx);
        try testing.expectEqual(@as(usize, 0), n_imul);
        try testing.expectEqual(@as(usize, 0), n_mulhi);

        // Baseline mode: 1 mul_wide_u + 1 rol_imm, 0 imul, 0 mul_hi_u!
        var base = try select(gpa, &f, &cfg, .{ .has_bmi2 = false });
        defer base.deinit(gpa);
        var n_mw: usize = 0;
        var n_bi: usize = 0;
        for (base.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .mul_wide_u) n_mw += 1;
            if (xop == .imul or xop == .mul_hi_u) n_bi += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_mw);
        try testing.expectEqual(@as(usize, 0), n_bi);
    }

    // 2. int_to_ptr(iconst 0) folded into br_if_icmp_imm (0 mov_imm emitted!)
    {
        var f = Func.init("null_ptr_cmp", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = z } });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = null_p, .b = p } });
        _ = try f.addBrIf(gpa, bb0, cmp, bb1, &.{}, bb2, &.{});

        const c1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{c1});
        const c2 = try f.addIconst(gpa, bb2, .i64, 2);
        _ = try f.addRet(gpa, bb2, &.{c2});

        try verify_mod.verify(gpa, &f);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var has_br_imm = false;
        for (res.vfunc.blockConst(MBlockId.fromIndex(0)).insts.items) |vid| {
            const xop: X86Op = @fromBackingInt(@intCast(res.vfunc.insts.items[vid.index()].arch_op));
            try testing.expect(xop != .mov_imm);
            if (xop == .br_if_icmp_imm) has_br_imm = true;
        }
        try testing.expect(has_br_imm);
    }
}

test "zest-2m3.5: 3-addr VEX FP, FMA gating, and fused cmp_select_gp / cmp_imm_select_gp" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. 3-address VEX FP when `has_avx = true` vs 2-address tied when `has_avx = false`.
    {
        var f = Func.init("isel_vex_fp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const sum = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = a, .b = b } });
        const neg = try f.appendInst(gpa, bb0, .fneg, .f64, .{ .un = .{ .a = sum } });
        _ = try f.addRet(gpa, bb0, &.{neg});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var avx_res = try select(gpa, &f, &cfg, .{ .has_avx = true });
        defer avx_res.deinit(gpa);
        var saw_fadd_any = false;
        var saw_fneg_any = false;
        for (avx_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            const ops = avx_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            if (xop == .fadd) {
                try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                saw_fadd_any = true;
            } else if (xop == .fneg) {
                try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                saw_fneg_any = true;
            }
        }
        try testing.expect(saw_fadd_any and saw_fneg_any);

        var sse_res = try select(gpa, &f, &cfg, .{ .has_avx = false });
        defer sse_res.deinit(gpa);
        var saw_fadd_tied = false;
        for (sse_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            const ops = sse_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            if (xop == .fadd) {
                try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint);
                saw_fadd_tied = true;
            }
        }
        try testing.expect(saw_fadd_tied);
    }

    // 2. FMA: selects `X86Op.fma` when `has_fma = true`, returns `error.Unsupported` when `has_fma = false`.
    {
        var f = Func.init("isel_fma", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addBlockParam(gpa, bb0, .f64);
        const res = try f.appendInst(gpa, bb0, .fma, .f64, .{ .fma = .{ .a = a, .b = b, .c = c } });
        _ = try f.addRet(gpa, bb0, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_avx = true, .has_fma = false }));

        var fma_res = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_fma = true });
        defer fma_res.deinit(gpa);
        var saw_fma = false;
        for (fma_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .fma) saw_fma = true;
        }
        try testing.expect(saw_fma);
    }

    // 3. Fused `cmp_select_gp` (reg-reg) and `cmp_imm_select_gp` (reg-imm) for single-use `icmp` -> GP `select`.
    {
        var f = Func.init("isel_cmp_select", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const t = try f.addBlockParam(gpa, bb0, .i64);
        const fv = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        const s1 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = c1, .t = t, .f = fv } });
        const k7 = try f.addIconst(gpa, bb0, .i64, 7);
        const c2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s1, .b = k7 } });
        const s2 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = c2, .t = s1, .f = k7 } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res = try select(gpa, &f, &cfg, .{ .has_avx = true });
        defer res.deinit(gpa);
        var saw_cmp_sel = false;
        var saw_cmp_imm_sel = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .icmp);
            try testing.expect(xop != .icmp_imm);
            try testing.expect(xop != .select_gp);
            if (xop == .cmp_select_gp) saw_cmp_sel = true;
            if (xop == .cmp_imm_select_gp) saw_cmp_imm_sel = true;
        }
        try testing.expect(saw_cmp_sel and saw_cmp_imm_sel);
    }
}

test "zest-ok9: x86_64 isel folds sub-offset SIB, nested add+shl SIB, BMI1 andn, GP alu+load fusion, and commutative swap" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. SIB addressing folds `ptr_add(base, shl(sub(iv, 15), 2))` -> `disp = -60`, zero `lea`!
    //    AND `ptr_add(base, add(shl(add(iv, 1), 2), 3))` -> `scale = 4, disp = 7`, zero `shl`!
    {
        var f = Func.init("sib_sub_nested", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const iv = try f.addBlockParam(gpa, bb0, .i64);
        const c15 = try f.addIconst(gpa, bb0, .i64, 15);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);

        const iv_m15 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = iv, .b = c15 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = iv_m15, .b = c2 } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh1 } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        const iv_p1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = iv_p1, .b = c2 } });
        const off2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = sh2, .b = c3 } });
        const p2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off2 } });
        const v2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p2, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });

        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var n_shl: usize = 0;
        var n_lea_imm: usize = 0;
        var saw_disp_m60 = false;
        var saw_disp_p7 = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .shl_imm or xop == .shl_cl) n_shl += 1;
            if (xop == .lea_add_imm) n_lea_imm += 1;
            if (xop == .load_sib) {
                const m = res.mem_ops.items[vi.payload];
                if (m.scale == 4 and m.disp == -60) saw_disp_m60 = true;
                if (m.scale == 4 and m.disp == 7) saw_disp_p7 = true;
            }
            if (xop == .gp_alu_sib) {
                const m = res.gp_alu_mem_ops.items[vi.payload].mem;
                if (m.scale == 4 and m.disp == -60) saw_disp_m60 = true;
                if (m.scale == 4 and m.disp == 7) saw_disp_p7 = true;
            }
        }
        try testing.expectEqual(@as(usize, 0), n_shl);
        try testing.expectEqual(@as(usize, 0), n_lea_imm);
        try testing.expect(saw_disp_m60);
        try testing.expect(saw_disp_p7);
    }

    // 2. BMI1 `andn` fuses `(~a) & b` and eliminates dead `bit_not` when `has_bmi = true`.
    {
        var f = Func.init("bmi1_andn", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const na = try f.appendInst(gpa, bb0, .bit_not, .i32, .{ .un = .{ .a = a } });
        const r = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = na, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var bmi = try select(gpa, &f, &cfg, .{ .has_bmi = true });
        defer bmi.deinit(gpa);
        var n_andn: usize = 0;
        var n_not: usize = 0;
        for (bmi.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .andn) n_andn += 1;
            if (xop == .bit_not) n_not += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_andn);
        try testing.expectEqual(@as(usize, 0), n_not);

        var base = try select(gpa, &f, &cfg, .{ .has_bmi = false });
        defer base.deinit(gpa);
        var base_andn: usize = 0;
        for (base.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .andn) base_andn += 1;
        }
        try testing.expectEqual(@as(usize, 0), base_andn);
    }

    // 3. GP memory-operand ALU fusion (`xor(crc, load_sib)` -> `gp_alu_sib`, blocked by intervening store).
    {
        var f = Func.init("gp_alu_sib_fuse", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const crc = try f.addBlockParam(gpa, bb0, .i32);
        const tbl = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = tbl, .b = sh } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = crc, .b = ld } });
        _ = try f.addRet(gpa, bb0, &.{x});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var n_alu_sib: usize = 0;
        var n_load_sib: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .gp_alu_sib) n_alu_sib += 1;
            if (xop == .load_sib) n_load_sib += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_alu_sib);
        try testing.expectEqual(@as(usize, 0), n_load_sib);
    }
    {
        // Negative test: intervening store MUST prevent load-ALU fusion!
        var f = Func.init("gp_alu_sib_blocked_by_store", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const crc = try f.addBlockParam(gpa, bb0, .i32);
        const tbl = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = tbl, .b = sh } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = tbl, .val = crc, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = crc, .b = ld } });
        _ = try f.addRet(gpa, bb0, &.{x});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var n_alu_sib: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .gp_alu_sib or xop == .gp_alu_mem) n_alu_sib += 1;
        }
        try testing.expectEqual(@as(usize, 0), n_alu_sib);
    }

    // 4. Commutative 2-addr operand swap: ties `dst` to single-use `b` instead of multi-use `a`.
    {
        var f = Func.init("comm_swap_tied", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = a, .b = b } });
        const r = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = x, .b = a } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        const entry_vi = res.vfunc.insts.items[0];
        const entry_ops = res.vfunc.operands.items[entry_vi.operands.start .. entry_vi.operands.start + entry_vi.operands.len];
        const b_vreg = entry_ops[1].vreg;
        var saw_swapped = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (ops[1].vreg == b_vreg) saw_swapped = true;
            }
        }
        try testing.expect(saw_swapped);
    }
}

test "zest-ok9: x86_64 isel selects vextract, vinsert, vload_ext, vfma, vcmp, vselect, and int minmax vbin/vreduce" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = Func.init("vec_ops_avx2", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);
    const bb0 = try f.addBlock(gpa);
    const p_u8 = try f.addBlockParam(gpa, bb0, .ptr);
    const iv = try f.addBlockParam(gpa, bb0, .i64);
    const s_f64 = try f.addBlockParam(gpa, bb0, .f64);

    // 1. Widening SIB load `u8 -> i32` + `smin` + `vreduce.smin`
    const pa = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p_u8, .b = iv } });
    const vl = try f.appendInst(gpa, bb0, .vload_ext, .v256, .{
        .vload_ext = .{ .src_elem = .i8, .dst_elem = .i32, .signed = false, .flags = ir.MemFlags.fromAlign(1), .ptr = pa, .off = 0 },
    });
    const vz = try f.appendInst(gpa, bb0, .vzero, .v256, .{ .none = {} });
    const vmin = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .smin, .elem = .i32, .a = vl, .b = vz } });
    const vc = try f.appendInst(gpa, bb0, .vcmp, .v256, .{ .vcmp = .{ .elem = .i32, .is_float = false, .cond = @backingInt(ICmpCond.sgt), .a = vl, .b = vz } });
    const vsel = try f.appendInst(gpa, bb0, .vselect, .v256, .{ .vselect = .{ .elem = .i32, .mask = vc, .t = vl, .f = vmin } });
    const vred = try f.appendInst(gpa, bb0, .vreduce, .i32, .{ .vred = .{ .op = .smin, .elem = .i32, .a = vsel } });

    // 2. `vinsert` + `vfma` + `vextract` on `f64`
    const vfz = try f.appendInst(gpa, bb0, .vzero, .v256, .{ .none = {} });
    const vins = try f.appendInst(gpa, bb0, .vinsert, .v256, .{ .vinsert = .{ .elem = .f64, .lane = 2, .vec = vfz, .val = s_f64 } });
    const vfm = try f.appendInst(gpa, bb0, .vfma, .v256, .{ .vfma = .{ .elem = .f64, .a = vins, .b = vins, .c = vins } });
    const vext = try f.appendInst(gpa, bb0, .vextract, .f64, .{ .vextract = .{ .elem = .f64, .lane = 2, .a = vfm } });
    const fi = try f.appendInst(gpa, bb0, .float_to_int_s, .i32, .{ .un = .{ .a = vext } });
    const out = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = vred, .b = fi } });
    _ = try f.addRet(gpa, bb0, &.{out});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true, .has_avx = true, .has_avx2 = true, .has_fma = true });
    defer res.deinit(gpa);

    var saw_vload_ext = false;
    var saw_vcmp = false;
    var saw_vselect = false;
    var saw_vinsert = false;
    var saw_vfma = false;
    var saw_vextract = false;
    for (res.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .vload_ext_sib) saw_vload_ext = true;
        if (xop == .vcmp) saw_vcmp = true;
        if (xop == .vselect) saw_vselect = true;
        if (xop == .vinsert) saw_vinsert = true;
        if (xop == .vfma) saw_vfma = true;
        if (xop == .vextract) saw_vextract = true;
    }
    try testing.expect(saw_vload_ext and saw_vcmp and saw_vselect and saw_vinsert and saw_vfma and saw_vextract);
}

test "zest-ok9 Neon #3/#4: volatile vload_ext blocks GP ALU fusion and v256 vcmp/vselect uses consistent use_vex" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Volatile `.vload_ext` between `.load` and `.bit_xor` MUST prevent `gp_alu_fused_mem`.
    {
        var f = Func.init("volatile_vload_ext_barrier", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const crc = try f.addBlockParam(gpa, bb0, .i32);
        const tbl = try f.addBlockParam(gpa, bb0, .ptr);
        const mmio = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{
            .load = .{ .ptr = tbl, .off = 0, .flags = ir.MemFlags.fromAlign(4) },
        });
        var vol_flags = ir.MemFlags.fromAlign(1);
        vol_flags.is_volatile = true;
        _ = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{
            .vload_ext = .{ .src_elem = .i8, .dst_elem = .i32, .signed = false, .flags = vol_flags, .ptr = mmio, .off = 0 },
        });
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = crc, .b = ld } });
        _ = try f.addRet(gpa, bb0, &.{x});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true });
        defer res.deinit(gpa);
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .gp_alu_mem and xop != .gp_alu_sib);
        }
    }

    // 2. `.v256` `.vcmp` (`.one` float predicate) & `.vselect` with `has_avx2 = true, has_avx = false`
    //    must use VEX 3-address `.any` def constraint consistently (matching `emit_mir.zig`).
    {
        var f = Func.init("v256_use_vex_consistent", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const va = try f.appendInst(gpa, bb0, .vsplat, .v256, .{ .vsplat = .{ .elem = .f64, .a = a } });
        const vb = try f.appendInst(gpa, bb0, .vsplat, .v256, .{ .vsplat = .{ .elem = .f64, .a = b } });
        const cm = try f.appendInst(gpa, bb0, .vcmp, .v256, .{
            .vcmp = .{ .elem = .f64, .is_float = true, .cond = @backingInt(FCmpCond.one), .a = va, .b = vb },
        });
        const sel = try f.appendInst(gpa, bb0, .vselect, .v256, .{
            .vselect = .{ .elem = .f64, .mask = cm, .t = va, .f = vb },
        });
        const ext = try f.appendInst(gpa, bb0, .vextract, .f64, .{ .vextract = .{ .elem = .f64, .lane = 0, .a = sel } });
        _ = try f.addRet(gpa, bb0, &.{ext});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx2 = true, .has_avx = false });
        defer res.deinit(gpa);
        var saw_vcmp = false;
        var saw_vselect = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            if (xop == .vcmp) {
                saw_vcmp = true;
                try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
            }
            if (xop == .vselect) {
                saw_vselect = true;
                try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
            }
        }
        try testing.expect(saw_vcmp and saw_vselect);
    }
}

test "zest-ahp: x86_64 isel selects BMI2 shlx/shrx/sarx/rorx, BMI1 blsr/blsi/blsmsk, ABM clz/ctz fallbacks, and AVX2 vmovemask/vshufb" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. BMI2 variable shifts (`shlx`/`shrx`/`sarx`) on 32/64-bit vs baseline `sh*_cl`, plus `i16` fallback.
    {
        var f = Func.init("bmi2_var_shifts", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x64 = try f.addBlockParam(gpa, bb0, .i64);
        const cnt64 = try f.addBlockParam(gpa, bb0, .i64);
        const x32 = try f.addBlockParam(gpa, bb0, .i32);
        const cnt32 = try f.addBlockParam(gpa, bb0, .i32);
        const x16 = try f.addBlockParam(gpa, bb0, .i16);
        const cnt16 = try f.addBlockParam(gpa, bb0, .i16);

        const l64 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = x64, .b = cnt64 } });
        const ru64 = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = l64, .b = cnt64 } });
        const rs64 = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = ru64, .b = cnt64 } });

        const l32 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = x32, .b = cnt32 } });
        const ru32 = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = l32, .b = cnt32 } });
        const rs32 = try f.appendInst(gpa, bb0, .shr_s, .i32, .{ .bin = .{ .a = ru32, .b = cnt32 } });

        const l16 = try f.appendInst(gpa, bb0, .shl, .i16, .{ .bin = .{ .a = x16, .b = cnt16 } });
        const z32 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = rs32 } });
        const z16 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = l16 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = rs64, .b = z32 } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s1, .b = z16 } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        // BMI2 enabled: 2x shlx, 2x shrx, 2x sarx (all non-tied, non-rcx), and 1x shl_cl for i16!
        var bmi2 = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer bmi2.deinit(gpa);
        var n_shlx: usize = 0;
        var n_shrx: usize = 0;
        var n_sarx: usize = 0;
        var n_cl: usize = 0;
        for (bmi2.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            const ops = bmi2.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            switch (xop) {
                .shlx, .shrx, .sarx => {
                    if (xop == .shlx) n_shlx += 1;
                    if (xop == .shrx) n_shrx += 1;
                    if (xop == .sarx) n_sarx += 1;
                    try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                    try testing.expectEqual(mach.RegConstraint.any, ops[2].constraint);
                },
                .shl_cl, .shr_cl, .sar_cl => n_cl += 1,
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 2), n_shlx);
        try testing.expectEqual(@as(usize, 2), n_shrx);
        try testing.expectEqual(@as(usize, 2), n_sarx);
        try testing.expectEqual(@as(usize, 1), n_cl);

        // Baseline: 0 shlx/shrx/sarx, 7x *_cl.
        var base = try select(gpa, &f, &cfg, .{ .has_bmi2 = false });
        defer base.deinit(gpa);
        var base_bmi2: usize = 0;
        var base_cl: usize = 0;
        for (base.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (xop) {
                .shlx, .shrx, .sarx => base_bmi2 += 1,
                .shl_cl, .shr_cl, .sar_cl => base_cl += 1,
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 0), base_bmi2);
        try testing.expectEqual(@as(usize, 7), base_cl);
    }

    // 2. BMI1 `blsr`, `blsi`, `blsmsk` on 32/64-bit (both `sub(x,1)`/`add(x,-1)` and `neg(x)`/`sub(0,x)`),
    //    verifying dead-elimination of single-use inner ops and clean baseline fallback.
    {
        var f = Func.init("bmi1_bls_idioms", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x64 = try f.addBlockParam(gpa, bb0, .i64);
        const x32 = try f.addBlockParam(gpa, bb0, .i32);

        const c1_64 = try f.addIconst(gpa, bb0, .i64, 1);
        const cm1_32 = try f.addIconst(gpa, bb0, .i32, 0xffff_ffff);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);

        const xm1_64 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = x64, .b = c1_64 } });
        const blsr_64 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x64, .b = xm1_64 } });
        const neg_64 = try f.appendInst(gpa, bb0, .neg, .i64, .{ .un = .{ .a = x64 } });
        const blsi_64 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = neg_64, .b = x64 } });
        const blsmsk_64 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = xm1_64, .b = x64 } });

        const xm1_32 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = x32, .b = cm1_32 } });
        const blsr_32 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = xm1_32, .b = x32 } });
        const neg_32 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = c0_32, .b = x32 } });
        const blsi_32 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x32, .b = neg_32 } });
        const blsmsk_32 = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = x32, .b = xm1_32 } });

        const t32_1 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = blsr_32, .b = blsi_32 } });
        const t32_2 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = t32_1, .b = blsmsk_32 } });
        const t32_z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = t32_2 } });
        const t64_1 = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = blsr_64, .b = blsi_64 } });
        const t64_2 = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = t64_1, .b = blsmsk_64 } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t64_2, .b = t32_z } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var bmi = try select(gpa, &f, &cfg, .{ .has_bmi = true });
        defer bmi.deinit(gpa);
        var n_blsr: usize = 0;
        var n_blsi: usize = 0;
        var n_blsmsk: usize = 0;
        var n_neg: usize = 0;
        var n_sub: usize = 0;
        for (bmi.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (xop) {
                .blsr => n_blsr += 1,
                .blsi => n_blsi += 1,
                .blsmsk => n_blsmsk += 1,
                .neg => n_neg += 1,
                .sub, .sub_imm => n_sub += 1,
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 2), n_blsr);
        try testing.expectEqual(@as(usize, 2), n_blsi);
        try testing.expectEqual(@as(usize, 2), n_blsmsk);
        // Every `sub`/`neg` was only consumed by blsr/blsi/blsmsk -> dead-eliminated!
        try testing.expectEqual(@as(usize, 0), n_neg);
        try testing.expectEqual(@as(usize, 0), n_sub);

        var base = try select(gpa, &f, &cfg, .{ .has_bmi = false });
        defer base.deinit(gpa);
        for (base.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .blsr and xop != .blsi and xop != .blsmsk);
        }
    }

    // 3. ABM/BMI1 `clz` & `ctz` native vs baseline `clz_bsr` / `ctz_bsf` fallback.
    {
        var f = Func.init("clz_ctz_fallback", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const a = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = x } });
        const b = try f.appendInst(gpa, bb0, .ctz, .i64, .{ .un = .{ .a = x } });
        const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var modern = try select(gpa, &f, &cfg, .{ .has_lzcnt = true, .has_bmi = true });
        defer modern.deinit(gpa);
        var saw_clz = false;
        var saw_ctz = false;
        for (modern.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .clz) saw_clz = true;
            if (xop == .ctz) saw_ctz = true;
        }
        try testing.expect(saw_clz and saw_ctz);

        var base = try select(gpa, &f, &cfg, .{ .has_lzcnt = false, .has_bmi = false });
        defer base.deinit(gpa);
        var saw_bsr = false;
        var saw_bsf = false;
        for (base.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .clz_bsr) saw_bsr = true;
            if (xop == .ctz_bsf) saw_bsf = true;
        }
        try testing.expect(saw_bsr and saw_bsf);
    }

    // 4. AVX2 / SSSE3 / SSE2 `vmovemask` and `vshufb` feature gating.
    {
        var f = Func.init("avx2_movemask_shufb", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v1 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        const sh = try f.appendInst(gpa, bb0, .vshufb, .v256, .{ .bin = .{ .a = v1, .b = v2 } });
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = sh } });
        _ = try f.addRet(gpa, bb0, &.{mm});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_avx2 = false }));
        var avx2 = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer avx2.deinit(gpa);
        var saw_shufb = false;
        var saw_mm = false;
        for (avx2.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vshufb) saw_shufb = true;
            if (xop == .vmovemask) saw_mm = true;
        }
        try testing.expect(saw_shufb and saw_mm);
    }
    {
        var f = Func.init("ssse3_v128_shufb", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v1 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(1) } });
        const sh = try f.appendInst(gpa, bb0, .vshufb, .v128, .{ .bin = .{ .a = v1, .b = v2 } });
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = sh } });
        _ = try f.addRet(gpa, bb0, &.{mm});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_ssse3 = false, .has_avx = false }));
        var ssse3 = try select(gpa, &f, &cfg, .{ .has_ssse3 = true, .has_avx = false });
        defer ssse3.deinit(gpa);
        for (ssse3.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vshufb) {
                const ops = ssse3.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint);
            }
        }
    }
}

test "isel: multi-use icmp_imm fuses into all br_if uses without materializing i1" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // Simulates GVN CSE'ing `len < 6` across two `startsWith` checks in different blocks:
    // both `br_if`s should emit `br_if_icmp_imm` and ZERO `icmp_imm` / `br_if` instructions!
    var f = Func.init("multi_use_icmp_imm", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const bb2 = try f.addBlock(gpa);
    const bb3 = try f.addBlock(gpa);

    const len = try f.addBlockParam(gpa, bb0, .i64);
    const c6 = try f.addIconst(gpa, bb0, .i64, 6);
    const lt6 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = len, .b = c6 } });
    _ = try f.addBrIf(gpa, bb0, lt6, bb1, &.{}, bb2, &.{});

    const r1 = try f.addIconst(gpa, bb1, .i64, 1);
    _ = try f.addRet(gpa, bb1, &.{r1});

    _ = try f.addBrIf(gpa, bb2, lt6, bb3, &.{}, bb1, &.{});

    const r3 = try f.addIconst(gpa, bb3, .i64, 3);
    _ = try f.addRet(gpa, bb3, &.{r3});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var res = try select(gpa, &f, &cfg, .{});
    defer res.deinit(gpa);

    var br_if_icmp_imm_count: usize = 0;
    var icmp_imm_count: usize = 0;
    var plain_br_if_count: usize = 0;
    for (res.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .br_if_icmp_imm) br_if_icmp_imm_count += 1;
        if (xop == .icmp_imm) icmp_imm_count += 1;
        if (xop == .br_if) plain_br_if_count += 1;
    }
    try testing.expectEqual(@as(usize, 2), br_if_icmp_imm_count);
    try testing.expectEqual(@as(usize, 0), icmp_imm_count);
    try testing.expectEqual(@as(usize, 0), plain_br_if_count);
}

test "isel: cross-block mul + mul_hi_u fuses into mulx_u and zext(load) elides redundant movzx" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Cross-block `mul(a, b)` in bb0 + `mul_hi_u(b, a)` in dominated bb1 -> 1 `mulx_u`, 0 `imul`/`mul_hi_u`.
    {
        var f = Func.init("cross_block_mulx", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const lo = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, flag, bb1, &.{}, bb2, &.{});

        const hi = try f.appendInst(gpa, bb1, .mul_hi_u, .i64, .{ .bin = .{ .a = b, .b = a } });
        const xored = try f.appendInst(gpa, bb1, .bit_xor, .i64, .{ .bin = .{ .a = lo, .b = hi } });
        _ = try f.addRet(gpa, bb1, &.{xored});

        _ = try f.addRet(gpa, bb2, &.{lo});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer res.deinit(gpa);

        var mulx_count: usize = 0;
        var imul_count: usize = 0;
        var mul_hi_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .mulx_u) mulx_count += 1;
            if (xop == .imul) imul_count += 1;
            if (xop == .mul_hi_u) mul_hi_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), mulx_count);
        try testing.expectEqual(@as(usize, 0), imul_count);
        try testing.expectEqual(@as(usize, 0), mul_hi_count);
    }

    // 2. Multi-use `load .i8` (already zero-extended by `movzbl`) followed by `zext .i64`:
    //    `fused_zext_load` cannot fire because `ld` has 2 uses, yet `zext` MUST be lowered
    //    as a coalescable 64-bit identity move (`.trunc` with `is_move = true`), NOT `.zext`.
    {
        var f = Func.init("zext_load_elide", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const is_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_zero, bb1, &.{}, bb2, &.{});

        const r0 = try f.addIconst(gpa, bb1, .i64, 0);
        _ = try f.addRet(gpa, bb1, &.{r0});

        const zx = try f.appendInst(gpa, bb2, .zext, .i64, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb2, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var zext_count: usize = 0;
        var move_trunc_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .zext) zext_count += 1;
            if (xop == .trunc and vi.flags.is_move) move_trunc_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), zext_count);
        try testing.expectEqual(@as(usize, 1), move_trunc_count);
    }
}

test "wave P3: small constant-zero memset lowering, commutative tying, br_if_bt, and jump-table density" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Small constant-zero memset (256B stack slot -> vzero + store_slot, ZERO rep_stosb;
    //    0B -> no-op; 13B -> overlapping 8B stores; 512B -> rep_stosb; non-zero byte -> rep_stosb).
    {
        var f = Func.init("memset_small_zero_256", .{});
        defer f.deinit(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 256, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const dst = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 256);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = z, .len = len, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer res.deinit(gpa);

        var rep_stosb_count: usize = 0;
        var store_slot_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rep_stosb) rep_stosb_count += 1;
            if (xop == .store_slot) store_slot_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), rep_stosb_count);
        try testing.expectEqual(@as(usize, 8), store_slot_count);
    }
    {
        var f = Func.init("memset_zero_len0", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = z, .len = len, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .rep_stosb and xop != .store and xop != .store_slot);
        }
    }
    {
        var f = Func.init("memset_nonzero_keeps_rep", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const b1 = try f.addIconst(gpa, bb0, .i8, 1);
        const len = try f.addIconst(gpa, bb0, .i64, 64);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = b1, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var rep_stosb_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rep_stosb) rep_stosb_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), rep_stosb_count);
    }

    // 2. Commutative 2-addr operand tying: `b` has 2 uses (earlier icmp + this bit_xor),
    //    `a` is used again AFTER bit_xor. Must tie `dst` to dead `b`, not live `a`!
    {
        var f = Func.init("comm_tie_last_use", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        // Earlier use of `b` so `use_counts[b] == 2`
        const earlier = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = b, .b = c1 } });
        // Commutative op: `a` is used again after, `b` is dead here!
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = a, .b = b } });
        // Later use of `a` (and `earlier` + `x`)
        const y = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = a } });
        const z = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = y, .b = earlier } });
        _ = try f.addRet(gpa, bb0, &.{z});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        const a_v = mach.VReg.fromIndex(0);
        const b_v = mach.VReg.fromIndex(1);
        var found_xor = false;
        for (res.vfunc.insts.items, 0..) |vi, idx| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                const ops = res.vfunc.instOperands(mach.VInstId.fromIndex(@intCast(idx)));
                try testing.expectEqual(b_v, ops[1].vreg);
                try testing.expectEqual(a_v, ops[2].vreg);
                found_xor = true;
            }
        }
        try testing.expect(found_xor);
    }

    // 3. Bitmask membership `br_if_bt` branch fusion:
    //    `br_if(and(icmp_ule(d, 55), icmp_ne(and(shr_u(mask, and(d, 63)), 1), 0)), bb_t, bb_f)`
    {
        var f = Func.init("br_if_bt_fusion", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const d = try f.addBlockParam(gpa, bb0, .i64);
        const c_span = try f.addIconst(gpa, bb0, .i64, 55);
        const c_63 = try f.addIconst(gpa, bb0, .i64, 63);
        const c_mask = try f.addIconst(gpa, bb0, .i64, 0x008000010003ff0d);
        const c_1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c_0 = try f.addIconst(gpa, bb0, .i64, 0);

        const in_range = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = d, .b = c_span } });
        const d_safe = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = d, .b = c_63 } });
        const shifted = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = c_mask, .b = d_safe } });
        const bit_val = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = c_1 } });
        const bit_set = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = bit_val, .b = c_0 } });
        const cond = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = in_range, .b = bit_set } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var bt_count: usize = 0;
        var shr_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .br_if_bt) bt_count += 1;
            if (xop == .shr_cl or xop == .shr_imm) shr_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), bt_count);
        try testing.expectEqual(@as(usize, 0), shr_count);
    }

    // 4. `shouldUseJumpTable`: 7 distinct targets over 117-entry ASCII span (9..125)
    //    must qualify under the relaxed `distinct_targets * 20 >= table_len` threshold.
    {
        const succs = [_]mach.MEdge{
            .{ .target = mach.MBlockId.fromIndex(10) }, // default
            .{ .target = mach.MBlockId.fromIndex(1) },
            .{ .target = mach.MBlockId.fromIndex(2) },
            .{ .target = mach.MBlockId.fromIndex(3) },
            .{ .target = mach.MBlockId.fromIndex(4) },
            .{ .target = mach.MBlockId.fromIndex(5) },
            .{ .target = mach.MBlockId.fromIndex(6) },
            .{ .target = mach.MBlockId.fromIndex(7) },
        };
        const cases = [_]BrTableCase{
            .{ .lo = 9, .hi = 10, .succ_idx = 1 },
            .{ .lo = 34, .hi = 34, .succ_idx = 2 },
            .{ .lo = 44, .hi = 44, .succ_idx = 3 },
            .{ .lo = 48, .hi = 57, .succ_idx = 4 },
            .{ .lo = 91, .hi = 91, .succ_idx = 5 },
            .{ .lo = 102, .hi = 102, .succ_idx = 6 },
            .{ .lo = 125, .hi = 125, .succ_idx = 7 },
        };
        const meta = shouldUseJumpTable(&cases, &succs, mach.MBlockId.fromIndex(10), 1);
        try testing.expect(meta != null);
        try testing.expectEqual(@as(usize, 117), meta.?.table_len);
    }
}

test "wave P3 Neon R1: small zero memset falls back cleanly on disp i32 overflow and volatile/atomic flags" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // Finding 2: `memset(ptr_add(base, 0x7fff_fff8), 0, 16)` overflows `i32` disp;
    // `DemandHelper` and `lowerInst` must agree on fallback to `rep_stosb` without panicking.
    {
        var f = Func.init("memset_disp_overflow", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const big_off = try f.addIconst(gpa, bb0, .i64, 0x7fff_fff8);
        const dst = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = big_off } });
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 16);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var rep_stosb_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rep_stosb) rep_stosb_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), rep_stosb_count);
    }

    // Finding 3: volatile `.memset(p, 0, 13)` must NOT emit overlapping tail stores or
    // widened vector stores; it must fall back cleanly to `rep_stosb`.
    {
        var f = Func.init("memset_volatile_fallback", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 13);
        var vflags = ir.MemFlags.fromAlign(1);
        vflags.is_volatile = true;
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z,
            .len = len,
            .flags = vflags,
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var rep_stosb_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rep_stosb) rep_stosb_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), rep_stosb_count);
    }
}

test "isel: fuses icmp(vreduce.umax.i8 < 128) into vmovemask == 0 without horizontal vreduce" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Positive: `br_if (icmp ult (vreduce .umax .i8 v), 128)` lowers to `vmovemask` with ZERO `vreduce`.
    const vec_tys = [_]ir.ScalarType{ .v128, .v256 };
    for (vec_tys) |vty| {
        var f = Func.init("x86_ascii_pmovmskb", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, vty, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const max_b = try f.appendInst(gpa, bb0, .vreduce, .i8, .{ .vred = .{ .op = .umax, .elem = .i8, .a = v } });
        const c128 = try f.addIconst(gpa, bb0, .i8, 128);
        const all_ascii = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = max_b, .b = c128 } });
        _ = try f.addBrIf(gpa, bb0, all_ascii, bb_t, &.{}, bb_f, &.{});

        const c1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{
            .has_avx = vty == .v256,
            .has_avx2 = vty == .v256,
            .has_sse4_1 = true,
        });
        defer res.deinit(gpa);

        var saw_vmovemask = false;
        var saw_vreduce = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vmovemask) saw_vmovemask = true;
            if (xop == .vreduce) saw_vreduce = true;
        }
        try testing.expect(saw_vmovemask);
        try testing.expect(!saw_vreduce);
    }

    // 2. Negative: `vreduce .umax .i8 v < 127` MUST NOT fold to `vmovemask`.
    {
        var f = Func.init("x86_non_ascii_threshold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const max_b = try f.appendInst(gpa, bb0, .vreduce, .i8, .{ .vred = .{ .op = .umax, .elem = .i8, .a = v } });
        const c127 = try f.addIconst(gpa, bb0, .i8, 127);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = max_b, .b = c127 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true });
        defer res.deinit(gpa);

        var saw_vmovemask = false;
        var saw_vreduce = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vmovemask) saw_vmovemask = true;
            if (xop == .vreduce) saw_vreduce = true;
        }
        try testing.expect(!saw_vmovemask);
        try testing.expect(saw_vreduce);
    }

    // 3. Variants: `ule 127`, commuted `128 ugt max_b`, negated `uge 128` (`vmovemask != 0`),
    //    and standalone `icmp` (returned directly as `i1`).
    const variants = [_]struct {
        cond: ir.ICmpCond,
        imm: u64,
        commuted: bool,
        want_cond: ICmpCond,
        standalone: bool,
    }{
        .{ .cond = .ule, .imm = 127, .commuted = false, .want_cond = .eq, .standalone = false },
        .{ .cond = .ugt, .imm = 128, .commuted = true, .want_cond = .eq, .standalone = false },
        .{ .cond = .uge, .imm = 128, .commuted = false, .want_cond = .ne, .standalone = false },
        .{ .cond = .ult, .imm = 127, .commuted = true, .want_cond = .ne, .standalone = false },
        .{ .cond = .ult, .imm = 128, .commuted = false, .want_cond = .eq, .standalone = true },
    };
    for (variants) |vc| {
        var f = Func.init("x86_ascii_variant", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, if (vc.standalone) .i1 else .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const max_b = try f.appendInst(gpa, bb0, .vreduce, .i8, .{ .vred = .{ .op = .umax, .elem = .i8, .a = v } });
        const c_imm = try f.addIconst(gpa, bb0, .i8, vc.imm);
        const lhs = if (vc.commuted) c_imm else max_b;
        const rhs = if (vc.commuted) max_b else c_imm;
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = vc.cond, .a = lhs, .b = rhs } });
        if (vc.standalone) {
            _ = try f.addRet(gpa, bb0, &.{cmp});
        } else {
            const bb_t = try f.addBlock(gpa);
            const bb_f = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb0, cmp, bb_t, &.{}, bb_f, &.{});
            _ = try f.addRet(gpa, bb_t, &.{try f.addIconst(gpa, bb_t, .i64, 1)});
            _ = try f.addRet(gpa, bb_f, &.{try f.addIconst(gpa, bb_f, .i64, 0)});
        }

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true, .has_sse4_1 = true });
        defer res.deinit(gpa);

        var saw_vmovemask = false;
        var saw_vreduce = false;
        var got_cond: ?ICmpCond = null;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vmovemask) saw_vmovemask = true;
            if (xop == .vreduce) saw_vreduce = true;
            if (xop == .br_if_icmp_imm or xop == .icmp_imm) {
                got_cond = res.cmp_ops.items[vi.payload].icond;
            }
        }
        try testing.expect(saw_vmovemask);
        try testing.expect(!saw_vreduce);
        try testing.expectEqual(@as(?ICmpCond, vc.want_cond), got_cond);
    }

    // 4. Multi-use `vreduce`: when a second non-ASCII user consumes `max_b`, `vreduce` MUST stay.
    {
        var f = Func.init("x86_ascii_multiuse", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const max_b = try f.appendInst(gpa, bb0, .vreduce, .i8, .{ .vred = .{ .op = .umax, .elem = .i8, .a = v } });
        const c128 = try f.addIconst(gpa, bb0, .i8, 128);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = max_b, .b = c128 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{try f.addIconst(gpa, bb_t, .i8, 0)});
        _ = try f.addRet(gpa, bb_f, &.{max_b});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true });
        defer res.deinit(gpa);

        var saw_vmovemask = false;
        var saw_vreduce = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vmovemask) saw_vmovemask = true;
            if (xop == .vreduce) saw_vreduce = true;
        }
        try testing.expect(saw_vmovemask);
        try testing.expect(saw_vreduce);
    }

    // 5. Additional negatives: `i16` element width and `smax` MUST NOT fold to `vmovemask`.
    const neg_cases = [_]struct { op: ir.VecRedOp, elem: ir.VecElem }{
        .{ .op = .umax, .elem = .i16 },
        .{ .op = .smax, .elem = .i8 },
    };
    for (neg_cases) |nc| {
        var f = Func.init("x86_ascii_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const red = try f.appendInst(gpa, bb0, .vreduce, nc.elem.scalarType(), .{ .vred = .{ .op = nc.op, .elem = nc.elem, .a = v } });
        const c128 = try f.addIconst(gpa, bb0, nc.elem.scalarType(), 128);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = red, .b = c128 } });
        _ = try f.addRet(gpa, bb0, &.{cond});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true });
        defer res.deinit(gpa);

        var saw_vmovemask = false;
        var saw_vreduce = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vmovemask) saw_vmovemask = true;
            if (xop == .vreduce) saw_vreduce = true;
        }
        try testing.expect(!saw_vmovemask);
        try testing.expect(saw_vreduce);
    }
}

test "perf-hillclimb Rank 2: swap_tied uses CFG liveness so multi-branch hash^ch ties to dead hash" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const regalloc = @import("../../regalloc.zig");

    // 1. Positive (models `scanJsonFnv1a` inner string loop):
    //    `hash` is used in sibling arms `bb_quote` and `bb_bs`, so global `use_counts[hash] > 1`,
    //    but in `bb_norm`, `hash` is DEAD after `t = hash ^ ch` (redefined on backedge to `bb_hdr`).
    //    `bit_xor` MUST tie `dst` to `hash` (NOT swap to `ch`), avoiding extra register copies!
    {
        var f = Func.init("fnv1a_swap_tied_dead_hash", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_quote = try f.addBlock(gpa);
        const bb_chk_bs = try f.addBlock(gpa);
        const bb_bs = try f.addBlock(gpa);
        const bb_norm = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const init_h = try f.addBlockParam(gpa, bb0, .i64);
        const prime = try f.addIconst(gpa, bb0, .i64, 0x100000001b3);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c_quote = try f.addIconst(gpa, bb0, .i8, '"');
        const c_bs = try f.addIconst(gpa, bb0, .i8, '\\');
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, init_h });

        const pos = try f.addBlockParam(gpa, bb_hdr, .i64);
        const hash = try f.addBlockParam(gpa, bb_hdr, .i64);
        const p = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = pos } });
        const ch = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const pos1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = pos, .b = c1 } });
        const is_q = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = c_quote } });
        _ = try f.addBrIf(gpa, bb_hdr, is_q, bb_quote, &.{}, bb_chk_bs, &.{});

        // Sibling arm 1: uses `hash`
        _ = try f.addJmp(gpa, bb_quote, bb_exit, &.{hash});

        const is_bs = try f.appendInst(gpa, bb_chk_bs, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = c_bs } });
        _ = try f.addBrIf(gpa, bb_chk_bs, is_bs, bb_bs, &.{}, bb_norm, &.{});

        // Sibling arm 2: uses `hash`
        const bs_h = try f.appendInst(gpa, bb_bs, .add, .i64, .{ .bin = .{ .a = hash, .b = c1 } });
        _ = try f.addJmp(gpa, bb_bs, bb_exit, &.{bs_h});

        // Hot arm: `hash` is DEAD after `xor`!
        const ch64 = try f.appendInst(gpa, bb_norm, .zext, .i64, .{ .un = .{ .a = ch } });
        const x = try f.appendInst(gpa, bb_norm, .bit_xor, .i64, .{ .bin = .{ .a = hash, .b = ch64 } });
        const h2 = try f.appendInst(gpa, bb_norm, .mul, .i64, .{ .bin = .{ .a = x, .b = prime } });
        const more = try f.appendInst(gpa, bb_norm, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = pos1, .b = len } });
        _ = try f.addBrIf(gpa, bb_norm, more, bb_hdr, &.{ pos1, h2 }, bb_exit, &.{h2});

        const ret_h = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{ret_h});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        const hdr_params = res.vfunc.blockConst(MBlockId.fromIndex(bb_hdr.index())).params.items;
        const hash_vreg = hdr_params[1];
        const norm_blk = res.vfunc.blockConst(MBlockId.fromIndex(bb_norm.index()));
        var saw_xor = false;
        var xor_tied_to_hash = false;
        for (norm_blk.insts.items) |vid| {
            const vi = res.vfunc.insts.items[vid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                saw_xor = true;
                const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (ops[1].vreg == hash_vreg) xor_tied_to_hash = true;
            }
        }
        try testing.expect(saw_xor);
        try testing.expect(xor_tied_to_hash);

        // Verify regalloc coalesces `hash -> x -> h2` in `bb_norm` with ZERO pre/post edits on `xor`/`imul`!
        _ = try mach.splitCriticalEdges(gpa, &res.vfunc);
        var alloc = try regalloc.allocate(gpa, &res.vfunc);
        defer alloc.deinit(gpa);
        for (res.vfunc.blockConst(MBlockId.fromIndex(bb_norm.index())).insts.items) |vid| {
            const vi = res.vfunc.insts.items[vid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor or xop == .imul) {
                try testing.expectEqual(@as(usize, 0), alloc.beforeInstEdits(vid).len);
                try testing.expectEqual(@as(usize, 0), alloc.afterInstEdits(vid).len);
            }
        }
    }

    // 2. Negative (live-out safety): `hash` IS live-out of `bb_norm` (used directly in `bb_exit`)
    //    while `ch64` is dead after `xor`. `swap_tied` MUST swap to tie `dst` to `ch64`!
    {
        var f = Func.init("swap_tied_live_out_hash", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_norm = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const hash = try f.addBlockParam(gpa, bb0, .i64);
        const ch = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addJmp(gpa, bb0, bb_norm, &.{});

        const ch64 = try f.appendInst(gpa, bb_norm, .zext, .i64, .{ .un = .{ .a = ch } });
        const x = try f.appendInst(gpa, bb_norm, .bit_xor, .i64, .{ .bin = .{ .a = hash, .b = ch64 } });
        _ = try f.addJmp(gpa, bb_norm, bb_exit, &.{x});

        const xp = try f.addBlockParam(gpa, bb_exit, .i64);
        // Direct use of `hash` in successor `bb_exit` makes `hash` live-out of `bb_norm`!
        const out = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = xp, .b = hash } });
        _ = try f.addRet(gpa, bb_exit, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        const entry_vi = res.vfunc.insts.items[0];
        const entry_ops = res.vfunc.operands.items[entry_vi.operands.start .. entry_vi.operands.start + entry_vi.operands.len];
        const hash_vreg = entry_ops[0].vreg;

        const norm_blk = res.vfunc.blockConst(MBlockId.fromIndex(bb_norm.index()));
        var saw_xor = false;
        var xor_tied_to_hash = false;
        for (norm_blk.insts.items) |vid| {
            const vi = res.vfunc.insts.items[vid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                saw_xor = true;
                const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (ops[1].vreg == hash_vreg) xor_tied_to_hash = true;
            }
        }
        try testing.expect(saw_xor);
        try testing.expect(!xor_tied_to_hash);
    }

    // 3. Review Round 1 Finding 1a: cross-block SIB `matchMemAddr` (`off = shl(idx, 3); ptr = ptr_add(base, off); load(ptr)`).
    //    `off` and `ptr` are folded (`!needed`), so `CrossBlockLiveness` MUST expand `matchMemAddr`
    //    and mark `idx` live-out of `bb0`, making `bit_xor(idx, tmp)` swap to dead `tmp`!
    {
        var f = Func.init("swap_tied_cross_block_sib", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const tmp = try f.addBlockParam(gpa, bb0, .i64);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = idx, .b = tmp } });
        _ = try f.addJmp(gpa, bb0, bb1, &.{});

        const off = try f.appendInst(gpa, bb1, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb1, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb1, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = x, .b = ld } });
        _ = try f.addRet(gpa, bb1, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        const entry_vi = res.vfunc.insts.items[0];
        const entry_ops = res.vfunc.operands.items[entry_vi.operands.start .. entry_vi.operands.start + entry_vi.operands.len];
        const tmp_vreg = entry_ops[2].vreg;

        const b0_blk = res.vfunc.blockConst(MBlockId.fromIndex(bb0.index()));
        var xor_tied_to_tmp = false;
        for (b0_blk.insts.items) |vid| {
            const vi = res.vfunc.insts.items[vid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (ops[1].vreg == tmp_vreg) xor_tied_to_tmp = true;
            }
        }
        try testing.expect(xor_tied_to_tmp);
    }

    // 4. Review Round 1 Finding 1b: same-block `gp_alu_fused_mem` (`ld = load(p)` fused into later `add(z, ld)`).
    //    At `bit_xor(p_int, y)` between `ld` and `add`, `p_int` is still needed later by `gp_alu_mem`,
    //    so `isUsedLaterInBlock` MUST look through `gp_alu_fused_mem` and tie `bit_xor` to dead `y`!
    {
        var f = Func.init("swap_tied_same_block_gp_alu_mem", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addBlockParam(gpa, bb0, .i64);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        // `idx` is still needed at `r = add(z, ld)` because `ld` fuses into `gp_alu_mem`!
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = idx, .b = y } });
        const r = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = z, .b = ld } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = r } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        const entry_vi = res.vfunc.insts.items[0];
        const entry_ops = res.vfunc.operands.items[entry_vi.operands.start .. entry_vi.operands.start + entry_vi.operands.len];
        const y_vreg = entry_ops[2].vreg;

        const b0_blk = res.vfunc.blockConst(MBlockId.fromIndex(bb0.index()));
        var xor_tied_to_y = false;
        for (b0_blk.insts.items) |vid| {
            const vi = res.vfunc.insts.items[vid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (ops[1].vreg == y_vreg) xor_tied_to_y = true;
            }
        }
        try testing.expect(xor_tied_to_y);
    }
}

test "perf-hillclimb Rank 3: multi-use icmp(reg, reg) fuses into br_if_icmp with zero setcc/test" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Positive: `cond = icmp.ult(a, b)` consumed by two `br_if`s in different blocks
    //    MUST fuse into two `br_if_icmp` ops with ZERO materialized `X86Op.icmp` or `X86Op.br_if`.
    {
        var f = Func.init("multi_use_icmp_reg_reg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const flag = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});

        const fnz = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb1, fnz, bb2, &.{}, bb3, &.{a});

        // Second `br_if` using the exact same `cond` (`icmp.ult(a, b)`)!
        _ = try f.addBrIf(gpa, bb2, cond, bb3, &.{b}, bb3, &.{c1});

        const res_v = try f.addBlockParam(gpa, bb3, .i64);
        _ = try f.addRet(gpa, bb3, &.{res_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var num_br_if_icmp: usize = 0;
        var num_icmp: usize = 0;
        var num_unfused_br_if: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (xop) {
                .br_if_icmp => num_br_if_icmp += 1,
                .icmp => num_icmp += 1,
                .br_if => num_unfused_br_if += 1,
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 2), num_br_if_icmp);
        try testing.expectEqual(@as(usize, 0), num_icmp);
        try testing.expectEqual(@as(usize, 0), num_unfused_br_if);
    }

    // 2. Negative: `cond = icmp.ult(a, b)` used by `br_if` AND returned MUST stay materialized.
    {
        var f = Func.init("multi_use_icmp_ret_no_fuse", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
        _ = try f.addRet(gpa, bb1, &.{cond});
        _ = try f.addRet(gpa, bb2, &.{cond});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var num_icmp: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .icmp) num_icmp += 1;
        }
        try testing.expectEqual(@as(usize, 1), num_icmp);
    }

    // 3. Review Round 1 Finding 2 (register-pressure guard): when BOTH operands of a multi-use
    //    `icmp(reg, reg)` have `use_counts == 1` (dead immediately after `icmp`), rematerializing
    //    would keep 2 GP registers live across blocks instead of 1 `i1` flag (+1 GP pressure), so
    //    it stays materialized.
    {
        var f = Func.init("multi_use_icmp_both_dead_no_fuse", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const flag = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});

        const fnz = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb1, fnz, bb2, &.{}, bb3, &.{c0});

        _ = try f.addBrIf(gpa, bb2, cond, bb3, &.{c1}, bb3, &.{c2});

        const res_v = try f.addBlockParam(gpa, bb3, .i64);
        _ = try f.addRet(gpa, bb3, &.{res_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var num_icmp: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .icmp) num_icmp += 1;
        }
        try testing.expectEqual(@as(usize, 1), num_icmp);
    }
}

test "phase2 rank6: isel avoids peeling live IV add(i, 1) into SIB disp when old i dies at add" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Pre-increment search loop (`while (a[i] < pivot) i += 1;` rotated):
    //    `i_next = add(i, 1)` is live past the load (`br_if` backedge + exit), while old `i`
    //    has `use_counts == 1` (dies at `add`). ISel MUST NOT peel `add(i, 1)` into `disp=8(base, i, 8)`,
    //    so `add(i, 1)` can run in-place (`addq $1, %reg`) and `load` uses `disp=0(base, i_next, 8)`.
    {
        var f = Func.init("qsort_preinc_no_peel", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const pivot = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_loop, .i64);
        const iv_n = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const off = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = iv_n, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const val = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lt = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = val, .b = pivot } });
        _ = try f.addBrIf(gpa, bb_loop, lt, bb_loop, &.{iv_n}, bb_exit, &.{iv_n});

        const res_i = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res_i});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_load_sib_disp0 = false;
        var saw_load_sib_disp8 = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .load_sib) {
                const disp = res.mem_ops.items[vi.payload].disp;
                if (disp == 0) saw_load_sib_disp0 = true;
                if (disp == 8) saw_load_sib_disp8 = true;
            } else if (xop == .gp_alu_sib) {
                const disp = res.gp_alu_mem_ops.items[vi.payload].mem.disp;
                if (disp == 0) saw_load_sib_disp0 = true;
                if (disp == 8) saw_load_sib_disp8 = true;
            } else if (xop == .br_if_icmp_sib) {
                const disp = res.cmp_ops.items[vi.payload].imm32;
                if (disp == 0) saw_load_sib_disp0 = true;
                if (disp == 8) saw_load_sib_disp8 = true;
            }
        }
        try testing.expect(saw_load_sib_disp0);
        try testing.expect(!saw_load_sib_disp8);
    }

    // 2. Unrolled loop (`a[i] + a[i + 1]`): `i` has `use_counts > 1` and `i + 1` has `use_counts == 1`.
    //    ISel MUST STILL peel `add(i, 1)` into `disp=8(base, i, 8)` (zero extra `add`!).
    {
        var f = Func.init("unrolled_still_peels", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const iv = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);

        const sh0 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
        const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh0 } });
        const v0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });

        const iv1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = iv1, .b = c3 } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh1 } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });

        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v0, .b = v1 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_disp8 = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .load_sib) {
                if (res.mem_ops.items[vi.payload].disp == 8) saw_disp8 = true;
            } else if (xop == .gp_alu_sib) {
                if (res.gp_alu_mem_ops.items[vi.payload].mem.disp == 8) saw_disp8 = true;
            }
        }
        try testing.expect(saw_disp8);
    }
}

test "Phase 3B Rank 4: isel marks 32-bit zero-extending zext elidable and guards trunc/param/bitcast" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Positive: `and(i32, 0x3f)` and `shr_u(i32, 8)` -> `zext(i32 -> i64)` MUST be marked
    //    `src_zero_ext_32 = true` and `is_move = true`.
    {
        var f = Func.init("rank4_zext32_positive", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c3f = try f.addIconst(gpa, bb0, .i32, 0x3f);
        const c8 = try f.addIconst(gpa, bb0, .i32, 8);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x, .b = c3f } });
        const shifted = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = x, .b = c8 } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = masked } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = shifted } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = z1, .b = z2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var elidable_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .zext) {
                const c = res.cast_ops.items[vi.payload];
                try testing.expect(c.src_zero_ext_32);
                try testing.expect(vi.flags.is_move);
                elidable_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 2), elidable_count);
    }

    // 2. Negative: `trunc(i64 -> i32)`, `param(i32)`, and `bitcast(f32 -> i32)` -> `zext(i32 -> i64)`
    //    MUST NOT set `src_zero_ext_32`!
    {
        var f = Func.init("rank4_zext32_negative", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const p64 = try f.addBlockParam(gpa, bb0, .i64);
        const p32 = try f.addBlockParam(gpa, bb0, .i32);
        const pf32 = try f.addBlockParam(gpa, bb0, .f32);
        const tr = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = p64 } });
        const bc = try f.appendInst(gpa, bb0, .bitcast, .i32, .{ .un = .{ .a = pf32 } });
        const z_tr = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        const z_p32 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = p32 } });
        const z_bc = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = bc } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = z_tr, .b = z_p32 } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s1, .b = z_bc } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var non_elidable_count: usize = 0;
        var elidable_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .zext) {
                const c = res.cast_ops.items[vi.payload];
                if (c.src_zero_ext_32) {
                    // Only `zext(trunc(p64, i32), i64)` is elidable (Wave H2-1: `trunc` to i32
                    // already emits `movl r32, r32` which zero-extends bits [63:32]).
                    try testing.expect(vi.flags.is_move);
                    elidable_count += 1;
                } else {
                    try testing.expect(!vi.flags.is_move);
                    non_elidable_count += 1;
                }
            }
        }
        try testing.expectEqual(@as(usize, 1), elidable_count);
        try testing.expectEqual(@as(usize, 2), non_elidable_count);
    }

    // 3. Round 1 adversarial finding (BMI2 + constant count `(imm & 31) == 0`):
    //    `isel` checks `b_inst.op == .iconst` BEFORE `has_bmi2`, emitting legacy `shl/shr/sar r32, imm8`
    //    (which is an architectural no-op when `imm & 31 == 0` and can leave bits `[63:32]` dirty!).
    //    Therefore `shl(p32, 0)`, `shr_u(p32, 0)`, `shr_s(p32, 32)` -> `zext(i32 -> i64)` MUST NOT
    //    be marked `src_zero_ext_32` even when `has_bmi2 == true`, whereas variable-count
    //    `shl(p32, cnt)` under `has_bmi2 == true` lowers to BMI2 `shlx` and MUST stay elidable!
    {
        var f = Func.init("rank4_zext32_bmi2_shift0_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const p32 = try f.addBlockParam(gpa, bb0, .i32);
        const cnt = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);

        const s_shl0 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = p32, .b = c0 } });
        const s_shru0 = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = p32, .b = c0 } });
        const s_shrs32 = try f.appendInst(gpa, bb0, .shr_s, .i32, .{ .bin = .{ .a = p32, .b = c32 } });
        const s_var = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = p32, .b = cnt } });

        const z1 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = s_shl0 } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = s_shru0 } });
        const z3 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = s_shrs32 } });
        const z4 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = s_var } });

        const a1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = z1, .b = z2 } });
        const a2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a1, .b = z3 } });
        const a3 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a2, .b = z4 } });
        _ = try f.addRet(gpa, bb0, &.{a3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer res.deinit(gpa);

        var elidable: usize = 0;
        var non_elidable: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .zext) {
                const c = res.cast_ops.items[vi.payload];
                if (c.src_zero_ext_32) {
                    try testing.expect(vi.flags.is_move);
                    elidable += 1;
                } else {
                    try testing.expect(!vi.flags.is_move);
                    non_elidable += 1;
                }
            }
        }
        try testing.expectEqual(@as(usize, 3), non_elidable);
        try testing.expectEqual(@as(usize, 1), elidable);
    }
}

test "Phase 3C Rank 8: isel movzbl/movzwl byte-mask, memory RMW fusion, and direct static UAV SIB (pos & neg)" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Rank 8A: `(x & 0xff)` -> `.zext(1->4)`, `(x & 0xffff)` -> `.zext(2->8)`,
    //    while `(x & 0x7f)` keeps `.bit_and_imm`, and `icmp eq (x & 0xff), 0` fuses into `icmp` test!
    {
        var f = Func.init("rank8a_movzbl_mask", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const x32 = try f.addBlockParam(gpa, bb0, .i32);
        const x64 = try f.addBlockParam(gpa, bb0, .i64);
        const cff32 = try f.addIconst(gpa, bb0, .i32, 0xff);
        const cffff64 = try f.addIconst(gpa, bb0, .i64, 0xffff);
        const c7f32 = try f.addIconst(gpa, bb0, .i32, 0x7f);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);

        const m8 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x32, .b = cff32 } });
        const m16 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x64, .b = cffff64 } });
        const m7 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x32, .b = c7f32 } });
        const m8_cmp = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x32, .b = cff32 } });
        const is_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m8_cmp, .b = c0 } });
        const m8_64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = m8 } });
        const m7_64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = m7 } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = m8_64, .b = m16 } });
        _ = try f.addBrIf(gpa, bb0, is_zero, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{sum});
        _ = try f.addRet(gpa, bb_f, &.{m7_64});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_zext_1 = false;
        var saw_zext_2 = false;
        var bit_and_imm_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .zext) {
                const c = res.cast_ops.items[vi.payload];
                if (c.src_bytes == 1) saw_zext_1 = true;
                if (c.src_bytes == 2) saw_zext_2 = true;
            } else if (xop == .bit_and_imm) {
                bit_and_imm_count += 1;
            }
        }
        try testing.expect(saw_zext_1);
        try testing.expect(saw_zext_2);
        // Only `m7 = x & 0x7f` stays `.bit_and_imm` (`m8_cmp` is fused into `br_if_icmp` or `.zext`).
        try testing.expectEqual(@as(usize, 1), bit_and_imm_count);
    }

    // 2. Rank 8B: Memory RMW `counts[idx] += 1` (positive) AND intervening store / multi-use (negative).
    {
        var f = Func.init("rank8b_rmw_positive", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const delta = try f.addBlockParam(gpa, bb0, .i32);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh } });

        // counts[idx] += 1 (imm RMW)
        const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const a1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v1, .b = c1 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = a1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // counts[idx] ^= delta (reg RMW)
        const v2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        const a2 = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = v2, .b = delta } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = a2, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var rmw_imm_count: usize = 0;
        var rmw_reg_count: usize = 0;
        var load_or_store_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .gp_rmw_sib) {
                if (res.gp_rmw_mem_ops.items[vi.payload].is_imm) rmw_imm_count += 1 else rmw_reg_count += 1;
            } else if (xop == .load or xop == .load_sib or xop == .store or xop == .store_sib) {
                load_or_store_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), rmw_imm_count);
        try testing.expectEqual(@as(usize, 1), rmw_reg_count);
        try testing.expectEqual(@as(usize, 0), load_or_store_count);
    }

    // Negative RMW: intervening potentially-aliasing store between `load` and `store` MUST NOT fuse!
    {
        var f = Func.init("rank8b_rmw_alias_negative", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);

        const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = q, .val = c1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const a1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v1, .b = c1 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = a1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .gp_rmw_mem and xop != .gp_rmw_sib);
        }
    }

    // 3. Rank 8C: Direct static UAV SIB (`allow_abs_sym_sib = true` vs `false`).
    inline for (.{ true, false }) |allow_sib| {
        var f = Func.init("rank8c_uav_sib", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const uav0 = try f.addUav(gpa, 10, 20);
        const uav1 = try f.addUav(gpa, 11, 21);

        const bb0 = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const sym0 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
        const sym1 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav1 } });
        const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sym0, .b = sh } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sym1, .b = sh } });
        const v0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = v0, .b = v1 } });
        _ = try f.addRet(gpa, bb0, &.{x});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = allow_sib });
        defer res.deinit(gpa);

        var sym_uav_count: usize = 0;
        var uav_sib_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .sym_uav) sym_uav_count += 1;
            if (xop == .load_sib and res.mem_ops.items[vi.payload].uav_id != NONE_UAV) uav_sib_count += 1;
            if (xop == .gp_alu_sib and res.gp_alu_mem_ops.items[vi.payload].mem.uav_id != NONE_UAV) uav_sib_count += 1;
        }
        if (allow_sib) {
            try testing.expectEqual(@as(usize, 0), sym_uav_count);
            try testing.expectEqual(@as(usize, 2), uav_sib_count);
        } else {
            try testing.expectEqual(@as(usize, 2), sym_uav_count);
            try testing.expectEqual(@as(usize, 0), uav_sib_count);
        }
    }

    // 4. Rank 8D: BMI2 non-destructive `rorx` for masked `shr_u` (`(x >> 8) & 0xff` -> `rorx_imm` + `zext(1)`),
    //    while a mask keeping rotated-in top bits (`(x >> 8) & 0x01ff_ffff`) MUST stay `shr_imm`!
    {
        var f = Func.init("rank8d_bmi2_rorx_masked_shr", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c8 = try f.addIconst(gpa, bb0, .i32, 8);
        const cff = try f.addIconst(gpa, bb0, .i32, 0xff);
        const cwide = try f.addIconst(gpa, bb0, .i32, 0x01ff_ffff);

        const sh_ok = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = x, .b = c8 } });
        const m_ok = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = sh_ok, .b = cff } });
        const sh_bad = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = x, .b = c8 } });
        const m_bad = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = sh_bad, .b = cwide } });
        const out = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = m_ok, .b = m_bad } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer res.deinit(gpa);

        var rorx_count: usize = 0;
        var shr_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rorx_imm) rorx_count += 1;
            if (xop == .shr_imm) shr_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), rorx_count);
        try testing.expectEqual(@as(usize, 1), shr_count);
    }
}

test "Phase 4B Ranks 1 & 3: stack-base SIB addressing (pos & neg) and allow_scratch_gp_temp flags" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Positive: stack-base SIB for load (scales 1, 2, 4, 8), zext(load), store, gp_alu_sib,
    //    gp_rmw_sib, nested `ptr_add(ptr_add(stack_addr, shl), const_off)`, and `shl(sub(idx, 15), 2)`.
    {
        var f = Func.init("phase4b_rank1_stack_sib", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 256, .alignment = 16 });

        const bb0 = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const acc0 = try f.addBlockParam(gpa, bb0, .i32);

        const sa = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const c15 = try f.addIconst(gpa, bb0, .i64, 15);
        const c12 = try f.addIconst(gpa, bb0, .i64, 12);
        const c1_32 = try f.addIconst(gpa, bb0, .i32, 1);

        // Scale 1: `ptr_add(stack_addr, idx)` -> load i8 + zext i64
        const p_s1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = idx } });
        const ld_s1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p_s1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const z_s1 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ld_s1 } });

        // Scale 2: `ptr_add(stack_addr, shl(idx, 1))` -> load i16 + zext i64
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
        const p_s2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh1 } });
        const ld_s2 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p_s2, .off = 4, .flags = ir.MemFlags.fromAlign(2) } });
        const z_s2 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ld_s2 } });

        // Scale 4 with negative index delta (SHA-256 `w[i - 15]`): `ptr_add(stack_addr, shl(sub(idx, 15), 2))` -> gp_alu_sib
        const sub15 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = idx, .b = c15 } });
        const sh2_m15 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = sub15, .b = c2 } });
        const p_m15 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh2_m15 } });
        const ld_m15 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p_m15, .off = 64, .flags = ir.MemFlags.fromAlign(4) } });
        const acc1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = acc0, .b = ld_m15 } });

        // Nested `ptr_add(ptr_add(stack_addr, shl(idx, 2)), iconst 12)` -> store_sib
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const p_s4 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh2 } });
        const p_s4_c12 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p_s4, .b = c12 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_s4_c12, .val = acc1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // Scale 4 RMW: `slot[idx] += 1` -> gp_rmw_sib with `slot != .none`
        const ld_rmw = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p_s4, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const add_rmw = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld_rmw, .b = c1_32 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_s4, .val = add_rmw, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // Scale 8: `ptr_add(stack_addr, shl(idx, 3))` -> load i64
        const sh3 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
        const p_s8 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh3 } });
        const ld_s8 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_s8, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });

        const z_acc1 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = acc1 } });
        const t0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = z_s1, .b = z_s2 } });
        const t1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t0, .b = ld_s8 } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t1, .b = z_acc1 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var stack_addr_count: usize = 0;
        var stack_load_sib: usize = 0;
        var stack_store_sib: usize = 0;
        var stack_alu_sib: usize = 0;
        var stack_rmw_sib: usize = 0;
        var saw_alu_disp4 = false;
        var saw_alu_scale8 = false;
        var saw_zext32_elidable = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (xop) {
                .stack_addr => stack_addr_count += 1,
                .load_sib => {
                    const m = res.mem_ops.items[vi.payload];
                    if (m.slot != .none) {
                        stack_load_sib += 1;
                        try testing.expectEqual(@as(u32, 2), vi.operands.len); // [def, idx]
                        try testing.expect(vi.flags.allow_scratch_gp_temp);
                    }
                },
                .store_sib => {
                    const m = res.mem_ops.items[vi.payload];
                    if (m.slot != .none) {
                        stack_store_sib += 1;
                        try testing.expectEqual(@as(u32, 2), vi.operands.len); // [idx, val]
                        try testing.expectEqual(@as(i32, 12), m.disp);
                        try testing.expect(vi.flags.allow_scratch_gp_temp);
                    }
                },
                .gp_alu_sib => {
                    const am = res.gp_alu_mem_ops.items[vi.payload];
                    if (am.mem.slot != .none) {
                        stack_alu_sib += 1;
                        try testing.expectEqual(@as(u32, 3), vi.operands.len); // [def, other, idx]
                        if (am.mem.scale == 4 and am.mem.disp == 4) saw_alu_disp4 = true; // 64 - 15*4 = 4
                        if (am.mem.scale == 8 and am.mem.disp == 0) saw_alu_scale8 = true;
                        try testing.expect(vi.flags.allow_scratch_gp_temp);
                    }
                },
                .gp_rmw_sib => {
                    const rmw = res.gp_rmw_mem_ops.items[vi.payload];
                    if (rmw.mem.slot != .none) {
                        stack_rmw_sib += 1;
                        try testing.expectEqual(@as(u32, 1), vi.operands.len); // [idx] (is_imm == true)
                        try testing.expect(vi.flags.allow_scratch_gp_temp);
                    }
                },
                .zext => {
                    const c = res.cast_ops.items[vi.payload];
                    if (c.src_bytes == 4 and c.src_zero_ext_32) saw_zext32_elidable = true;
                },
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 0), stack_addr_count);
        try testing.expectEqual(@as(usize, 2), stack_load_sib); // scale 1, 2
        try testing.expectEqual(@as(usize, 1), stack_store_sib);
        try testing.expectEqual(@as(usize, 2), stack_alu_sib); // scale 4 (disp=4) + scale 8 (disp=0)
        try testing.expect(saw_alu_disp4);
        try testing.expect(saw_alu_scale8);
        try testing.expectEqual(@as(usize, 1), stack_rmw_sib);
        try testing.expect(saw_zext32_elidable);
    }

    // 2. Negative guard: huge displacement (> 16 MiB) MUST NOT fold into stack-base SIB
    //    (must keep `stack_addr` + normal reg-base `.sib` so `slot_disp + disp` can never overflow i32),
    //    and scratch-clobbering ops (`div_u`) MUST keep `allow_scratch_gp_temp == false`!
    {
        var f = Func.init("phase4b_rank1_disp_overflow_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const slot = try f.addSlot(gpa, .{ .size = 64, .alignment = 4 });

        const bb0 = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const d = try f.addBlockParam(gpa, bb0, .i32);
        const sa = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh2 } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0x4000_0000, .flags = ir.MemFlags.fromAlign(4) } });
        const q = try f.appendInst(gpa, bb0, .div_u, .i32, .{ .bin = .{ .a = ld, .b = d } });
        _ = try f.addRet(gpa, bb0, &.{q});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_stack_addr = false;
        var saw_div = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .stack_addr) saw_stack_addr = true;
            if (xop == .load_sib) {
                try testing.expectEqual(ir.SlotId.none, res.mem_ops.items[vi.payload].slot);
            }
            if (xop == .div_u) {
                saw_div = true;
                try testing.expect(!vi.flags.allow_scratch_gp_temp);
            }
        }
        try testing.expect(saw_stack_addr);
        try testing.expect(saw_div);
    }
}

test "Phase 4C Ranks 4A, 5, 6, 7: static sym SIB disp, mem-imm br_if, FP min/max, trunc move, testb, bextr" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Rank 4A: static `.uav` & non-extern `.nav` SIB with non-zero disp (both nesting orders),
    //    plus negative guards (`allow_abs_sym_sib = false`, `is_extern = true`, disp > 16 MiB).
    {
        var f = Func.init("phase4c_rank4a_sym_sib_disp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const uav0 = try f.addUav(gpa, 10, 20);

        const bb0 = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const c16 = try f.addIconst(gpa, bb0, .i64, 16);
        const c_big = try f.addIconst(gpa, bb0, .i64, 0x0200_0000); // 32 MiB > 16 MiB limit

        const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        // (a) `ptr_add(ptr_add(nav, idx), 4)` (BLAKE3 `blake3_msg_schedule[r][4]`)
        const nav_sym = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 77 } });
        const nav_row = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = nav_sym, .b = idx } });
        const nav_p4 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = nav_row, .b = c4 } });
        const ld_nav = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = nav_p4, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const z_nav = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = ld_nav } });

        // (b) `ptr_add(ptr_add(uav, 16), idx * 4)` (const offset on inner ptr_add!)
        const uav_sym = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
        const uav_off16 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = uav_sym, .b = c16 } });
        const uav_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = uav_off16, .b = sh2 } });
        const ld_uav = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = uav_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // (c) Negative: `is_extern = true` `.nav` MUST NOT fold.
        const ext_sym = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 88, .is_extern = true } });
        const ext_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = ext_sym, .b = sh2 } });
        const ld_ext = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ext_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // (d) Negative: out-of-range disp (32 MiB) MUST NOT fold.
        const big_off = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = uav_sym, .b = c_big } });
        const big_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = big_off, .b = sh2 } });
        const ld_big = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = big_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        const s1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = z_nav, .b = ld_uav } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s1, .b = ld_ext } });
        const s3 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s2, .b = ld_big } });
        _ = try f.addRet(gpa, bb0, &.{s3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = true });
        defer res.deinit(gpa);

        var saw_nav_disp4 = false;
        var saw_uav_disp16 = false;
        var sym_addr_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .sym_addr) sym_addr_count += 1;
            if (xop == .load_sib) {
                const m = res.mem_ops.items[vi.payload];
                if (m.nav_id == 77 and m.disp == 4) saw_nav_disp4 = true;
                if (m.uav_id == uav0 and m.disp == 16) saw_uav_disp16 = true;
                try testing.expect(m.nav_id != 88);
                try testing.expect(m.disp != 0x0200_0000);
            } else if (xop == .gp_alu_sib) {
                const m = res.gp_alu_mem_ops.items[vi.payload].mem;
                if (m.uav_id == uav0 and m.disp == 16) saw_uav_disp16 = true;
                try testing.expect(m.nav_id != 88);
                try testing.expect(m.disp != 0x0200_0000);
            }
        }
        try testing.expect(saw_nav_disp4);
        try testing.expect(saw_uav_disp16);
        try testing.expectEqual(@as(usize, 1), sym_addr_count); // only `ext_sym`!
    }

    // 2. Rank 5: fused `br_if_icmp_mem_imm` / `br_if_icmp_sib_imm` (positive: 1B SIB, swapped
    //    `zext(u8) <s 200` -> 1B `.ult`, `sext(i8) <s -5`; negative: `zext(u8) == 300`, intervening
    //    store, and static `.uav` SIB must keep `sym_uav` base reg!).
    {
        // 2a. Positive `scanLines` pattern: `data[i] == '\n'` -> `br_if_icmp_sib_imm`, zero `load_sib`.
        var f = Func.init("phase4c_rank5_scanlines", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = idx } });
        const ch = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const nl = try f.addIconst(gpa, bb0, .i8, '\n');
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = nl } });
        _ = try f.addBrIf(gpa, bb0, eq, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = true });
        defer res.deinit(gpa);

        var saw_sib_imm = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .load and xop != .load_sib);
            if (xop == .br_if_icmp_sib_imm) {
                saw_sib_imm = true;
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(@as(u8, 1), c.byte_size);
                try testing.expectEqual(@as(i32, '\n'), c.imm32);
                try testing.expectEqual(ICmpCond.eq, c.icond);
            }
        }
        try testing.expect(saw_sib_imm);
    }

    {
        // 2b. Positive `zext(i8 -> i32) <s 200` -> narrows to 1B `.ult` (unsigned!), AND
        //     negative `zext(i8 -> i32) == 300` MUST NOT fuse/truncate!
        const cases = [_]struct { imm: u64, cond: ICmpCond, expect_fuse: bool, expect_cond: ICmpCond }{
            .{ .imm = 200, .cond = .slt, .expect_fuse = true, .expect_cond = .ult },
            .{ .imm = 300, .cond = .eq, .expect_fuse = false, .expect_cond = .eq },
            .{ .imm = 0xffff_ffff, .cond = .eq, .expect_fuse = false, .expect_cond = .eq },
        };
        for (cases) |tc| {
            var f = Func.init("phase4c_rank5_zext_guard", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const bb1 = try f.addBlock(gpa);
            const bb2 = try f.addBlock(gpa);
            const p = try f.addBlockParam(gpa, bb0, .ptr);
            const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const zx = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = ld } });
            const ci = try f.addIconst(gpa, bb0, .i32, tc.imm);
            const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.cond, .a = zx, .b = ci } });
            _ = try f.addBrIf(gpa, bb0, cmp, bb1, &.{}, bb2, &.{});
            const r1 = try f.addIconst(gpa, bb1, .i64, 1);
            _ = try f.addRet(gpa, bb1, &.{r1});
            const r0 = try f.addIconst(gpa, bb2, .i64, 0);
            _ = try f.addRet(gpa, bb2, &.{r0});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{});
            defer res.deinit(gpa);

            var fused = false;
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .br_if_icmp_mem_imm) {
                    fused = true;
                    const c = res.cmp_ops.items[vi.payload];
                    try testing.expectEqual(@as(u8, 1), c.byte_size);
                    try testing.expectEqual(tc.expect_cond, c.icond);
                }
            }
            try testing.expectEqual(tc.expect_fuse, fused);
        }
    }

    {
        // 2c. Negative: intervening `store` MUST prevent `br_if_icmp_mem_imm`, and `.uav` SIB
        //     must materialize `sym_uav` (never relocate on trailing-imm `cmp`).
        var f = Func.init("phase4c_rank5_neg_store", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c0, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const nl = try f.addIconst(gpa, bb0, .i8, '\n');
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld, .b = nl } });
        _ = try f.addBrIf(gpa, bb0, eq, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .br_if_icmp_mem_imm and xop != .br_if_icmp_sib_imm);
        }

        // 2d. Negative: static `.uav` SIB load in `br_if_icmp_sib_imm` MUST materialize `sym_uav`
        //     (never fold `.uav` relocation into trailing-immediate `cmp $imm, [mem]`).
        var fu = Func.init("phase4c_rank5_neg_uav_reloc", .{ .ptr_bits = 64, .endian = .little });
        defer fu.deinit(gpa);
        try fu.addRetType(gpa, .i64);
        const uav0 = try fu.addUav(gpa, 1, 2);
        const ub0 = try fu.addBlock(gpa);
        const ub1 = try fu.addBlock(gpa);
        const ub2 = try fu.addBlock(gpa);
        const uidx = try fu.addBlockParam(gpa, ub0, .i64);
        const usym = try fu.appendInst(gpa, ub0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
        const up = try fu.appendInst(gpa, ub0, .ptr_add, .ptr, .{ .bin = .{ .a = usym, .b = uidx } });
        const uld = try fu.appendInst(gpa, ub0, .load, .i8, .{ .load = .{ .ptr = up, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const unl = try fu.addIconst(gpa, ub0, .i8, '\n');
        const ueq = try fu.appendInst(gpa, ub0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = uld, .b = unl } });
        _ = try fu.addBrIf(gpa, ub0, ueq, ub1, &.{}, ub2, &.{});
        const ur1 = try fu.addIconst(gpa, ub1, .i64, 1);
        _ = try fu.addRet(gpa, ub1, &.{ur1});
        const ur0 = try fu.addIconst(gpa, ub2, .i64, 0);
        _ = try fu.addRet(gpa, ub2, &.{ur0});

        var ucfg = try cfg_mod.Cfg.compute(gpa, &fu);
        defer ucfg.deinit(gpa);
        var ures = try select(gpa, &fu, &ucfg, .{ .allow_abs_sym_sib = true });
        defer ures.deinit(gpa);
        var saw_sym_uav = false;
        var saw_sib_imm = false;
        for (ures.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .sym_uav) saw_sym_uav = true;
            if (xop == .br_if_icmp_sib_imm) {
                saw_sib_imm = true;
                try testing.expectEqual(@as(u32, 2), vi.operands.len); // [base(sym_uav), index]!
            }
        }
        try testing.expect(saw_sym_uav);
        try testing.expect(saw_sib_imm);
    }

    // 3. Rank 6: IEEE-754 bit-exact FP min/max (`f32`/`f64`, AVX & SSE2, positive & negative guards).
    {
        for ([_]bool{ false, true }) |has_avx| {
            var f = Func.init("phase4c_rank6_fp_minmax", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            try f.addRetType(gpa, .f32);
            const bb0 = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb0, .f32);
            const b = try f.addBlockParam(gpa, bb0, .f32);
            const cm88 = try f.appendInst(gpa, bb0, .fconst, .f32, .{ .imm64 = @as(u32, @bitCast(@as(f32, -88.0))) });

            // `a > b ? a : b` -> `fp_max(src1=a, src2=b)`
            const c1 = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = a, .b = b } });
            const m1 = try f.appendInst(gpa, bb0, .select, .f32, .{ .select = .{ .cond = c1, .t = a, .f = b } });
            // `m1 <= -88.0 ? -88.0 : m1` -> `fp_max(src1=-88.0, src2=m1)`
            const c2 = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ole, .a = m1, .b = cm88 } });
            const m2 = try f.appendInst(gpa, bb0, .select, .f32, .{ .select = .{ .cond = c2, .t = cm88, .f = m1 } });
            // `m2 < b ? m2 : b` -> `fp_min(src1=m2, src2=b)`
            const c3 = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = m2, .b = b } });
            const m3 = try f.appendInst(gpa, bb0, .select, .f32, .{ .select = .{ .cond = c3, .t = m2, .f = b } });
            _ = try f.addRet(gpa, bb0, &.{m3});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{ .has_avx = has_avx });
            defer res.deinit(gpa);

            var max_cnt: usize = 0;
            var min_cnt: usize = 0;
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                try testing.expect(xop != .fcmp and xop != .select_fp);
                if (xop == .fp_max or xop == .fp_min) {
                    const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                    if (has_avx) {
                        try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                    } else {
                        try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint);
                    }
                    if (xop == .fp_max) max_cnt += 1 else min_cnt += 1;
                }
            }
            try testing.expectEqual(@as(usize, 2), max_cnt);
            try testing.expectEqual(@as(usize, 1), min_cnt);
        }

        // Negative: `.oge` with `+0.0` (or non-const) MUST NOT fuse into `fp_max` (breaks `-0.0` vs `+0.0`!).
        var fn_neg = Func.init("phase4c_rank6_neg_zero", .{ .ptr_bits = 64, .endian = .little });
        defer fn_neg.deinit(gpa);
        try fn_neg.addRetType(gpa, .f32);
        const bb0 = try fn_neg.addBlock(gpa);
        const x = try fn_neg.addBlockParam(gpa, bb0, .f32);
        const c0 = try fn_neg.appendInst(gpa, bb0, .fconst, .f32, .{ .imm64 = 0 });
        const cmp = try fn_neg.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .oge, .a = x, .b = c0 } });
        const sel = try fn_neg.appendInst(gpa, bb0, .select, .f32, .{ .select = .{ .cond = cmp, .t = x, .f = c0 } });
        _ = try fn_neg.addRet(gpa, bb0, &.{sel});

        var cfg = try cfg_mod.Cfg.compute(gpa, &fn_neg);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &fn_neg, &cfg, .{ .has_avx = true });
        defer res.deinit(gpa);
        var saw_sel_fp = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .fp_max and xop != .fp_min);
            if (xop == .select_fp) saw_sel_fp = true;
        }
        try testing.expect(saw_sel_fp);
    }

    // 4. Rank 7: coalescable `trunc` (`is_move`), `br_if_test_imm` (1B sign-bit & general mask),
    //    and BMI1 `bextr` (inside loop deduplicated ctrl vs negative outside loop).
    {
        // 4a. Coalescable `trunc` (`i16 -> i8` has `is_move = true`; `i64 -> i32` has `is_move = false`).
        var f = Func.init("phase4c_rank7_trunc_move", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x16 = try f.addBlockParam(gpa, bb0, .i16);
        const x64 = try f.addBlockParam(gpa, bb0, .i64);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const t8 = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = x16 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = t8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const t32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = x64 } });
        _ = try f.addRet(gpa, bb0, &.{t32});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_t8_move = false;
        var saw_t32_nonmove = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .trunc) {
                const c = res.cast_ops.items[vi.payload];
                if (c.dst_bytes == 1 and vi.flags.is_move) saw_t8_move = true;
                if (c.dst_bytes == 4 and !vi.flags.is_move) saw_t32_nonmove = true;
            }
        }
        try testing.expect(saw_t8_move);
        try testing.expect(saw_t32_nonmove);
    }

    {
        // 4b. `br_if_test_imm`: `(b & 0x80) == 0` -> `br_if_test_imm` (`is_sign_bit = true`, 0 `bit_and_imm`).
        var f = Func.init("phase4c_rank7_testb_sign", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const b = try f.addBlockParam(gpa, bb0, .i8);
        const c80 = try f.addIconst(gpa, bb0, .i8, 0x80);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = b, .b = c80 } });
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = masked, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, eq, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_test = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .bit_and_imm);
            if (xop == .br_if_test_imm) {
                saw_test = true;
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(@as(u8, 1), c.byte_size);
                try testing.expect(c.is_sign_bit);
                try testing.expectEqual(ICmpCond.eq, c.icond);
            }
        }
        try testing.expect(saw_test);
    }

    {
        // 4c. BMI1 `bextr`: inside loop `(a >> 8) & 0xff` and `(b >> 8) & 0xff` emit 2 `bextr`
        //     sharing 1 hoisted/remat control `mov_imm(0x0808)`; outside loop emits 0 `bextr`.
        var f = Func.init("phase4c_rank7_bextr_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i32);
        const b0 = try f.addBlockParam(gpa, bb0, .i32);
        const n0 = try f.addBlockParam(gpa, bb0, .i32);
        const c8 = try f.addIconst(gpa, bb0, .i32, 8);
        const cff = try f.addIconst(gpa, bb0, .i32, 0xff);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        // Outside-loop extract: should NOT emit `bextr`.
        const out_sh = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = a0, .b = c8 } });
        const out_m = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = out_sh, .b = cff } });
        _ = try f.addJmp(gpa, bb0, bb1, &.{ out_m, b0, n0 });

        const pa = try f.addBlockParam(gpa, bb1, .i32);
        const pb = try f.addBlockParam(gpa, bb1, .i32);
        const pn = try f.addBlockParam(gpa, bb1, .i32);
        const sh_a = try f.appendInst(gpa, bb1, .shr_u, .i32, .{ .bin = .{ .a = pa, .b = c8 } });
        const ma = try f.appendInst(gpa, bb1, .bit_and, .i32, .{ .bin = .{ .a = sh_a, .b = cff } });
        const sh_b = try f.appendInst(gpa, bb1, .shr_u, .i32, .{ .bin = .{ .a = pb, .b = c8 } });
        const mb = try f.appendInst(gpa, bb1, .bit_and, .i32, .{ .bin = .{ .a = sh_b, .b = cff } });
        const next_a = try f.appendInst(gpa, bb1, .add, .i32, .{ .bin = .{ .a = ma, .b = mb } });
        const next_n = try f.appendInst(gpa, bb1, .sub, .i32, .{ .bin = .{ .a = pn, .b = c1 } });
        const keep = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = next_n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb1, keep, bb1, &.{ next_a, pb, next_n }, bb2, &.{next_a});

        const ret_v = try f.addBlockParam(gpa, bb2, .i32);
        _ = try f.addRet(gpa, bb2, &.{ret_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi = true, .has_bmi2 = true });
        defer res.deinit(gpa);

        var bextr_count: usize = 0;
        var ctrl_imm_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bextr) bextr_count += 1;
            if (xop == .mov_imm and res.imms64.items[vi.payload] == 0x0808) {
                ctrl_imm_count += 1;
                try testing.expect(vi.flags.is_hoistable and vi.flags.is_remat);
            }
        }
        try testing.expectEqual(@as(usize, 2), bextr_count);
        try testing.expectEqual(@as(usize, 1), ctrl_imm_count); // deduplicated across both `bextr`s in bb1!
    }
}

test "Phase 4C R1 Defect 3: sext narrow mem-imm br_if guards and 64-bit br_if_test_imm sign-extension boundaries" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. `sext(load i8 -> i32)` mem-imm compare-branch:
    //    - `<s -5` -> fuses to 1B `br_if_icmp_mem_imm` (`.slt`, `imm32 = -5`)
    //    - `<u 200` (unsigned predicate on `sext`) -> MUST NOT fuse!
    //    - `== -129` and `== 128` (out-of-range for signed i8) -> MUST NOT fuse!
    const sext_cases = [_]struct {
        imm: u64,
        cond: ICmpCond,
        expect_fuse: bool,
        expect_imm32: i32,
    }{
        .{ .imm = @as(u32, @bitCast(@as(i32, -5))), .cond = .slt, .expect_fuse = true, .expect_imm32 = -5 },
        .{ .imm = 200, .cond = .ult, .expect_fuse = false, .expect_imm32 = 0 },
        .{ .imm = @as(u32, @bitCast(@as(i32, -129))), .cond = .eq, .expect_fuse = false, .expect_imm32 = 0 },
        .{ .imm = 128, .cond = .eq, .expect_fuse = false, .expect_imm32 = 0 },
    };
    for (sext_cases) |tc| {
        var f = Func.init("phase4c_r1_sext_mem_imm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const sx = try f.appendInst(gpa, bb0, .sext, .i32, .{ .un = .{ .a = ld } });
        const ci = try f.addIconst(gpa, bb0, .i32, tc.imm);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.cond, .a = sx, .b = ci } });
        _ = try f.addBrIf(gpa, bb0, cmp, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var fused = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .br_if_icmp_mem_imm) {
                fused = true;
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(@as(u8, 1), c.byte_size);
                try testing.expectEqual(tc.cond, c.icond);
                try testing.expectEqual(tc.expect_imm32, c.imm32);
            }
        }
        try testing.expectEqual(tc.expect_fuse, fused);
    }

    // 2. 64-bit `br_if_test_imm` sign-extension boundaries:
    //    - `0x0000_0000_8000_0000` -> narrows to `byte_size = 4` (`testl`), NOT 8B `testq` (which would sign-extend!)
    //    - `0xffff_ffff_8000_0000` -> `byte_size = 8`, `imm32 = -0x8000_0000` (`testq` imm32s)
    //    - `0x0000_0001_0000_0000` -> MUST NOT fuse to `br_if_test_imm` (cannot fit u32 or i32s!)
    //    - `0x8000_0000_0000_0000` -> `byte_size = 8`, `is_sign_bit = true` (`testq r, r; jns`)
    const test64_cases = [_]struct {
        mask: u64,
        expect_fuse: bool,
        expect_bs: u8,
        expect_sign_bit: bool,
        expect_imm32: i32,
    }{
        .{ .mask = 0x0000_0000_8000_0000, .expect_fuse = true, .expect_bs = 4, .expect_sign_bit = false, .expect_imm32 = @bitCast(@as(u32, 0x8000_0000)) },
        .{ .mask = 0xffff_ffff_8000_0000, .expect_fuse = true, .expect_bs = 8, .expect_sign_bit = false, .expect_imm32 = std.math.minInt(i32) },
        .{ .mask = 0x0000_0001_0000_0000, .expect_fuse = false, .expect_bs = 0, .expect_sign_bit = false, .expect_imm32 = 0 },
        .{ .mask = 0x8000_0000_0000_0000, .expect_fuse = true, .expect_bs = 8, .expect_sign_bit = true, .expect_imm32 = 0 },
    };
    for (test64_cases) |tc| {
        var f = Func.init("phase4c_r1_test64_bounds", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cm = try f.addIconst(gpa, bb0, .i64, tc.mask);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const m = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = cm } });
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, eq, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_test = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .br_if_test_imm) {
                saw_test = true;
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(tc.expect_bs, c.byte_size);
                try testing.expectEqual(tc.expect_sign_bit, c.is_sign_bit);
                try testing.expectEqual(tc.expect_imm32, c.imm32);
            }
        }
        try testing.expectEqual(tc.expect_fuse, saw_test);
    }
}

test "Phase 5 Rank 5.3A: vectorized inline constant-size memcpy (AVX2/SSE2) and volatile/large/dynamic negatives" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    for ([_]bool{ true, false }) |has_avx2| {
        for ([_]u64{ 16, 19, 32, 37, 48, 64 }) |len| {
            var f = Func.init("p5_rank53_const_memcpy", t64);
            defer f.deinit(gpa);
            const bb0 = try f.addBlock(gpa);
            const dst = try f.addBlockParam(gpa, bb0, .ptr);
            const src = try f.addBlockParam(gpa, bb0, .ptr);
            const len_c = try f.addIconst(gpa, bb0, .i64, len);
            _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{
                .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len_c, .flags = ir.MemFlags.fromAlign(1) },
            });
            _ = try f.addRet(gpa, bb0, &.{});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var sel = try select(gpa, &f, &cfg, .{ .has_avx2 = has_avx2 });
            defer sel.deinit(gpa);

            var saw_rep = false;
            var load_bytes: u64 = 0;
            var store_bytes: u64 = 0;
            var load_32_count: u32 = 0;
            var load_16_count: u32 = 0;
            for (sel.vfunc.insts.items) |vinst| {
                const xop: X86Op = @fromBackingInt(@intCast(vinst.arch_op));
                if (xop == .rep_movsb) saw_rep = true;
                if (xop == .load or xop == .load_slot or xop == .load_sib) {
                    const m = sel.mem_ops.items[vinst.payload];
                    load_bytes += m.byte_size;
                    if (m.byte_size == 32) load_32_count += 1;
                    if (m.byte_size == 16) load_16_count += 1;
                }
                if (xop == .store or xop == .store_slot or xop == .store_sib) {
                    const m = sel.mem_ops.items[vinst.payload];
                    store_bytes += m.byte_size;
                }
            }
            try testing.expect(!saw_rep);
            try testing.expectEqual(len, load_bytes);
            try testing.expectEqual(len, store_bytes);
            if (len == 64) {
                if (has_avx2) {
                    try testing.expectEqual(@as(u32, 2), load_32_count);
                } else {
                    try testing.expectEqual(@as(u32, 4), load_16_count);
                }
            }
        }
    }

    // Negative guards: volatile / large (>256B) / dynamic-len `.memcpy` MUST stay `rep_movsb`.
    const NegKind = enum { volatile_mc, large_mc, dynamic_mc };
    inline for ([_]NegKind{ .volatile_mc, .large_mc, .dynamic_mc }) |nk| {
        var f = Func.init("p5_rank53_neg_mc", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const dyn_len = try f.addBlockParam(gpa, bb0, .i64);
        const len_id = switch (nk) {
            .volatile_mc => try f.addIconst(gpa, bb0, .i64, 32),
            .large_mc => try f.addIconst(gpa, bb0, .i64, 300),
            .dynamic_mc => dyn_len,
        };
        _ = try f.addCall(gpa, bb0, .void, .nav, 99, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{
            .mem_op = .{
                .dst = dst,
                .src_or_byte = src,
                .len = len_id,
                .flags = .{ .align_log2 = 0, .is_volatile = (nk == .volatile_mc) },
            },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var sel = try select(gpa, &f, &cfg, .{ .has_avx2 = true });
        defer sel.deinit(gpa);
        var saw_rep = false;
        var saw_call = false;
        for (sel.vfunc.insts.items) |vinst| {
            const xop: X86Op = @fromBackingInt(@intCast(vinst.arch_op));
            if (xop == .rep_movsb) saw_rep = true;
            if (xop == .call_memcpy) saw_call = true;
        }
        if (nk == .volatile_mc) {
            try testing.expect(saw_rep and !saw_call);
        } else {
            try testing.expect(saw_call and !saw_rep);
            try testing.expect(sel.has_calls);
            try testing.expectEqual(.c_abi_only, sel.outgoing_calls);
        }
    }
}

test "isel: has_sse2=false compiles 16B memcpy and 64B memset strictly with GP ops" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 16-byte struct copy
    {
        var f = Func.init("gp_only_memcpy16", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addIconst(gpa, bb0, .i64, 16);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = true });
        defer res.deinit(gpa);

        for (res.vfunc.vregs.items) |vr| {
            try testing.expect(vr.class != .fp);
        }
        for (res.mem_ops.items) |mo| {
            try testing.expect(!mo.is_fp);
            try testing.expect(mo.byte_size <= 8);
        }
    }

    // 64-byte zero memset
    {
        var f = Func.init("gp_only_memset64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const byte = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 64);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = byte, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = true });
        defer res.deinit(gpa);

        for (res.vfunc.vregs.items) |vr| {
            try testing.expect(vr.class != .fp);
        }
        for (res.mem_ops.items) |mo| {
            try testing.expect(!mo.is_fp);
            try testing.expect(mo.byte_size <= 8);
        }
    }

    // Reachable float IR rejects cleanly when !has_sse2
    {
        var f = Func.init("gp_only_reject_f64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const s = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_sse2 = false }));
    }
}

test "Wave D2: x86_64 .memmove lowering (len=0, small const load-all-then-store-all, dynamic/large call_memmove)" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. `len == 0`: complete no-op (zero loads, zero stores, zero call_memmove).
    {
        var f = Func.init("memmove_zero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx2 = true });
        defer res.deinit(gpa);
        try testing.expect(!res.has_calls);
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .load and op != .store and op != .load_slot and op != .store_slot);
        }
    }

    // 2. Small constant lengths (`1, 7, 12, 16, 24, 32`): ALL loads MUST precede ALL stores
    //    so overlapping forward (`dst > src`) and backward (`dst < src`) copies are 100% safe!
    for ([_]u64{ 1, 7, 12, 16, 24, 32 }) |n| {
        var f = Func.init("memmove_small", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addIconst(gpa, bb0, .i64, n);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx2 = true });
        defer res.deinit(gpa);
        try testing.expect(!res.has_calls);

        var load_count: usize = 0;
        var store_count: usize = 0;
        var saw_store = false;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (op) {
                .load, .load_slot, .load_sib => {
                    // Overlap safety invariant: NEVER load after any store has started!
                    try testing.expect(!saw_store);
                    load_count += 1;
                },
                .store, .store_slot, .store_sib => {
                    saw_store = true;
                    store_count += 1;
                },
                else => {},
            }
        }
        try testing.expect(load_count >= 1);
        try testing.expectEqual(load_count, store_count);
    }

    // 3. Dynamic length and large constant length (`64`) lower to C ABI `call_memmove`
    //    with `has_calls = true`, `outgoing_calls = .c_abi_only`, and SysV `rdi/rsi/rdx`
    //    (or Win64 `rcx/rdx/r8` + `min_call_stack_bytes >= 32` when `needs_stack_probe`).
    for ([_]bool{ false, true }) |is_dyn| {
        var f = Func.init("memmove_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = if (is_dyn)
            try f.addBlockParam(gpa, bb0, .i64)
        else
            try f.addIconst(gpa, bb0, .i64, 64);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        try testing.expect(res.has_calls);
        try testing.expectEqual(frame_layout.OutgoingCalls.c_abi_only, res.outgoing_calls);
        var saw_call = false;
        for (res.vfunc.insts.items, 0..) |vi, ii| {
            if (vi.flags.is_call) {
                saw_call = true;
                const ops = res.vfunc.instOperands(mach.VInstId.fromIndex(@intCast(ii)));
                try testing.expectEqual(@as(usize, 3), ops.len);
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.rdi }, ops[0].constraint);
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.rsi }, ops[1].constraint);
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.rdx }, ops[2].constraint);
            }
        }
        try testing.expect(saw_call);
    }

    // 4. Win64/UEFI dynamic `.memmove` (`c_abi_is_win64 = true` even when `needs_stack_probe = false`,
    //    or `func.abi_cc == .win64`): uses `rcx/rdx/r8` + `min_call_stack_bytes >= 32`.
    //    Volatile small `.memmove` (`len == 8`, `is_volatile = true`) MUST NOT inline -> emits `call_memmove`.
    //    Atomic `.memmove` and `any_error_tracing` non-inlined `.memmove` MUST fail closed (`error.Unsupported`).
    //    `-sse2` small `.memmove` (`len == 24`) uses strictly GP loads before GP stores (zero FP vregs).
    for ([_]struct { win64_opt: bool, fn_cc: ir.AbiCc }{
        .{ .win64_opt = true, .fn_cc = .auto }, // x86_64-uefi (`needs_stack_probe = false`)
        .{ .win64_opt = false, .fn_cc = .win64 }, // `.win64` function without `needs_stack_probe`
    }) |tc| {
        var f = Func.init("memmove_win64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = tc.fn_cc;
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addIconst(gpa, bb0, .i64, 8);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{ .is_volatile = true } },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .c_abi_is_win64 = tc.win64_opt });
        defer res.deinit(gpa);
        try testing.expect(res.has_calls);
        try testing.expect(res.min_call_stack_bytes >= 32);
        var saw_win64_call = false;
        for (res.vfunc.insts.items, 0..) |vi, ii| {
            if (vi.flags.is_call) {
                saw_win64_call = true;
                const ops = res.vfunc.instOperands(mach.VInstId.fromIndex(@intCast(ii)));
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.rcx }, ops[0].constraint);
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.rdx }, ops[1].constraint);
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.r8 }, ops[2].constraint);
            }
        }
        try testing.expect(saw_win64_call);
    }
    // Fail-closed guards: atomic `.memmove` and `any_error_tracing` non-inlined `.memmove`.
    {
        var f_atomic = Func.init("memmove_atomic_reject", .{ .ptr_bits = 64, .endian = .little });
        defer f_atomic.deinit(gpa);
        const bb0 = try f_atomic.addBlock(gpa);
        const dst = try f_atomic.addBlockParam(gpa, bb0, .ptr);
        const src = try f_atomic.addBlockParam(gpa, bb0, .ptr);
        const len = try f_atomic.addIconst(gpa, bb0, .i64, 8);
        _ = try f_atomic.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{ .is_atomic = true } },
        });
        _ = try f_atomic.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f_atomic);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f_atomic, &cfg, .{}));
    }
    {
        var f_et = Func.init("memmove_err_trace_reject", .{ .ptr_bits = 64, .endian = .little });
        defer f_et.deinit(gpa);
        const bb0 = try f_et.addBlock(gpa);
        const dst = try f_et.addBlockParam(gpa, bb0, .ptr);
        const src = try f_et.addBlockParam(gpa, bb0, .ptr);
        const len = try f_et.addBlockParam(gpa, bb0, .i64);
        _ = try f_et.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f_et.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f_et);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f_et, &cfg, .{ .any_error_tracing = true }));
    }
    {
        var f = Func.init("memmove_gp_only_24", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addIconst(gpa, bb0, .i64, 24);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = true });
        defer res.deinit(gpa);
        try testing.expect(!res.has_calls);
        for (res.vfunc.vregs.items) |vr| try testing.expect(vr.class != .fp);
        var saw_store = false;
        var loads: usize = 0;
        var stores: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .load) {
                try testing.expect(!saw_store);
                loads += 1;
            } else if (op == .store) {
                saw_store = true;
                stores += 1;
            }
        }
        try testing.expectEqual(@as(usize, 3), loads);
        try testing.expectEqual(@as(usize, 3), stores);
    }
}

test "Wave D5.3: zext(trunc(clz/ctz/popcnt)) marks zero-extended narrow source" {
    const testing = std.testing;
    const gpa = testing.allocator;

    for ([_]ir.Opcode{ .clz, .ctz, .popcnt }) |bit_op| {
        var f = Func.init("bitcnt_zext", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const cnt = try f.appendInst(gpa, bb0, bit_op, .i32, .{ .un = .{ .a = x } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = cnt } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_lzcnt = true, .has_bmi = true, .has_popcnt = true });
        defer res.deinit(gpa);

        var saw_elidable_zext = false;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .zext) {
                const c = res.cast_ops.items[vi.payload];
                try testing.expect(vi.flags.is_move);
                try testing.expect(c.src_zero_ext_narrow);
                saw_elidable_zext = true;
            }
        }
        try testing.expect(saw_elidable_zext);
    }

    // Negative guard: `zext(trunc(add(i32)))` MUST NOT mark `src_zero_ext_narrow` (upper bits can be non-zero)!
    {
        var f = Func.init("add_trunc_zext_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = a, .b = b } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = sum } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_zext = false;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .zext) {
                const c = res.cast_ops.items[vi.payload];
                try testing.expect(!c.src_zero_ext_narrow);
                try testing.expect(!vi.flags.is_move);
                saw_zext = true;
            }
        }
        try testing.expect(saw_zext);
    }
}

test "Wave F3: sibling tail-call elimination through bare jmp shared_ret_bb" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Void SysV call followed by `jmp shared_ret_bb` (`MemoryContextReset` shape) -> `tail_call_nav`!
    {
        var f = Func.init("tail_call_jmp_void", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb_entry = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const ctx_ptr = try f.addBlockParam(gpa, bb_entry, .ptr);
        const flag = try f.addBlockParam(gpa, bb_entry, .i1);
        _ = try f.addBrIf(gpa, bb_entry, flag, bb_call, &.{}, bb_ret, &.{});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        _ = try f.addCall(gpa, bb_call, .void, .nav, 42, sysv_cc, &.{ctx_ptr});
        _ = try f.addJmp(gpa, bb_call, bb_ret, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var tail_calls: usize = 0;
        var norm_calls: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .tail_call_nav) tail_calls += 1;
            if (op == .call_nav) norm_calls += 1;
        }
        try testing.expectEqual(@as(usize, 1), tail_calls);
        try testing.expectEqual(@as(usize, 0), norm_calls);
        try testing.expect(!res.has_calls);
    }

    // 2. Non-void SysV call returning `r` followed by `jmp shared_ret_bb(r)` where `shared_ret_bb(p0): ret p0` -> `tail_call_nav`!
    {
        var f = Func.init("tail_call_jmp_val", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb_entry = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const arg = try f.addBlockParam(gpa, bb_entry, .i64);
        const flag = try f.addBlockParam(gpa, bb_entry, .i1);
        const zero = try f.addIconst(gpa, bb_entry, .i64, 0);
        _ = try f.addBrIf(gpa, bb_entry, flag, bb_call, &.{}, bb_ret, &.{zero});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const r = try f.addCall(gpa, bb_call, .i64, .nav, 43, sysv_cc, &.{arg});
        _ = try f.addJmp(gpa, bb_call, bb_ret, &.{r});
        const p0 = try f.addBlockParam(gpa, bb_ret, .i64);
        _ = try f.addRet(gpa, bb_ret, &.{p0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var tail_calls: usize = 0;
        var norm_calls: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .tail_call_nav) tail_calls += 1;
            if (op == .call_nav) norm_calls += 1;
        }
        try testing.expectEqual(@as(usize, 1), tail_calls);
        try testing.expectEqual(@as(usize, 0), norm_calls);
        try testing.expect(!res.has_calls);
    }

    // 3. Negative: `jmp merge_bb(r)` where `merge_bb` computes `add(p0, 1); ret` MUST NOT tail-call!
    {
        var f = Func.init("tail_call_jmp_neg_nonempty", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb_entry = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const arg = try f.addBlockParam(gpa, bb_entry, .i64);
        const flag = try f.addBlockParam(gpa, bb_entry, .i1);
        const one = try f.addIconst(gpa, bb_entry, .i64, 1);
        _ = try f.addBrIf(gpa, bb_entry, flag, bb_call, &.{}, bb_merge, &.{arg});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const r = try f.addCall(gpa, bb_call, .i64, .nav, 44, sysv_cc, &.{arg});
        _ = try f.addJmp(gpa, bb_call, bb_merge, &.{r});
        const p0 = try f.addBlockParam(gpa, bb_merge, .i64);
        const inc = try f.appendInst(gpa, bb_merge, .add, .i64, .{ .bin = .{ .a = p0, .b = one } });
        _ = try f.addRet(gpa, bb_merge, &.{inc});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var tail_calls: usize = 0;
        var norm_calls: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .tail_call_nav) tail_calls += 1;
            if (op == .call_nav) norm_calls += 1;
        }
        try testing.expectEqual(@as(usize, 0), tail_calls);
        try testing.expectEqual(@as(usize, 1), norm_calls);
        try testing.expect(res.has_calls);
    }

    // 4. Negative: `jmp shared_ret_bb(arg)` where `args[0] != call_id` MUST NOT tail-call!
    {
        var f = Func.init("tail_call_jmp_neg_wrong_val", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb_entry = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const arg = try f.addBlockParam(gpa, bb_entry, .i64);
        const flag = try f.addBlockParam(gpa, bb_entry, .i1);
        _ = try f.addBrIf(gpa, bb_entry, flag, bb_call, &.{}, bb_ret, &.{arg});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        _ = try f.addCall(gpa, bb_call, .i64, .nav, 45, sysv_cc, &.{arg});
        _ = try f.addJmp(gpa, bb_call, bb_ret, &.{arg});
        const p0 = try f.addBlockParam(gpa, bb_ret, .i64);
        _ = try f.addRet(gpa, bb_ret, &.{p0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var tail_calls: usize = 0;
        var norm_calls: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .tail_call_nav) tail_calls += 1;
            if (op == .call_nav) norm_calls += 1;
        }
        try testing.expectEqual(@as(usize, 0), tail_calls);
        try testing.expectEqual(@as(usize, 1), norm_calls);
    }

    // 5. Indirect void SysV call followed by `jmp shared_ret_bb` -> `tail_call_indirect`!
    {
        var f = Func.init("tail_call_indirect_jmp_void", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb_entry = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const fn_ptr = try f.addBlockParam(gpa, bb_entry, .ptr);
        const ctx_ptr = try f.addBlockParam(gpa, bb_entry, .ptr);
        const flag = try f.addBlockParam(gpa, bb_entry, .i1);
        _ = try f.addBrIf(gpa, bb_entry, flag, bb_call, &.{}, bb_ret, &.{});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const args_range = try f.addInstList(gpa, &.{ fn_ptr, ctx_ptr });
        _ = try f.appendInst(gpa, bb_call, .call_indirect, .void, .{ .call = .{
            .sym_kind = .nav,
            .sym_id = 0,
            .args = args_range,
            .cc = sysv_cc,
        } });
        _ = try f.addJmp(gpa, bb_call, bb_ret, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var tail_indirect: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .tail_call_indirect) tail_indirect += 1;
            try testing.expect(op != .call_indirect);
        }
        try testing.expectEqual(@as(usize, 1), tail_indirect);
    }
}

test "Wave F4.2: br_if(load.i1) -> cmpb $0, [mem] and br_if(trunc(load, i1)) -> testb $1, [mem]" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Positive (`MemoryContextReset` `if (!context->isReset)`): `br_if(load.i1 [ptr + 4])` -> `br_if_icmp_mem_imm(.ne, 0)`.
    {
        var f = Func.init("br_if_load_i1", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.appendInst(gpa, bb0, .load, .i1, .{ .load = .{ .ptr = p, .off = 4, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        const c1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_fused = false;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .load and op != .br_if);
            if (op == .br_if_icmp_mem_imm) {
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(ir.ICmpCond.ne, c.icond);
                try testing.expectEqual(@as(u8, 1), c.byte_size);
                try testing.expectEqual(@as(i32, 4), c.disp);
                try testing.expectEqual(@as(i32, 0), c.imm32);
                saw_fused = true;
            }
        }
        try testing.expect(saw_fused);
    }

    // 2. Positive: `br_if(trunc(load.i8 [ptr + 4], .i1))` -> `br_if_test_mem_imm(.ne, 1)` (`testb $1, [ptr+4]`).
    {
        var f = Func.init("br_if_trunc_load_i8", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 4, .flags = .{} } });
        const cond = try f.appendInst(gpa, bb0, .trunc, .i1, .{ .un = .{ .a = ld } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        const c1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_fused = false;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .load and op != .trunc and op != .br_if);
            if (op == .br_if_test_mem_imm) {
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(ir.ICmpCond.ne, c.icond);
                try testing.expectEqual(@as(u8, 1), c.byte_size);
                try testing.expectEqual(@as(i32, 4), c.disp);
                try testing.expectEqual(@as(i32, 1), c.imm32);
                saw_fused = true;
            }
        }
        try testing.expect(saw_fused);
    }

    // 3. Negative: intervening `store` between `load.i1` and `br_if` MUST NOT fuse!
    {
        var f = Func.init("br_if_load_i1_barrier_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.appendInst(gpa, bb0, .load, .i1, .{ .load = .{ .ptr = p, .off = 4, .flags = .{} } });
        const z8 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = q, .val = z8, .off = 0, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        const c1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .br_if_icmp_mem_imm and op != .br_if_test_mem_imm);
        }
    }

    // 4. Negative: volatile `load.i1` MUST NOT fuse!
    {
        var f = Func.init("br_if_load_i1_volatile_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.appendInst(gpa, bb0, .load, .i1, .{ .load = .{
            .ptr = p,
            .off = 4,
            .flags = .{ .is_volatile = true },
        } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        const c1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .br_if_icmp_mem_imm and op != .br_if_test_mem_imm);
        }
    }

    // 5. Negative: multi-use `load.i1` (also returned) MUST NOT fuse!
    {
        var f = Func.init("br_if_load_i1_multiuse_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.appendInst(gpa, bb0, .load, .i1, .{ .load = .{ .ptr = p, .off = 4, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{cond});
        const c0 = try f.addIconst(gpa, bb_f, .i1, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .br_if_icmp_mem_imm and op != .br_if_test_mem_imm);
        }
    }
}

test "Wave H1: lea_sib folds ptr_add/add with shl(idx, 1..3) and drops dead shl" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = Func.init("h1_lea_sib", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .ptr);
    const bb0 = try f.addBlock(gpa);
    const base = try f.addBlockParam(gpa, bb0, .ptr);
    const idx = try f.addBlockParam(gpa, bb0, .i64);
    const c3 = try f.addIconst(gpa, bb0, .i64, 3);
    const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
    const pa = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh } });
    _ = try f.addRet(gpa, bb0, &.{pa});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var res = try select(gpa, &f, &cfg, .{});
    defer res.deinit(gpa);

    var n_lea_sib: usize = 0;
    var n_shl: usize = 0;
    for (res.vfunc.insts.items) |vi| {
        const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (op == .lea_sib) n_lea_sib += 1;
        if (op == .shl_imm or op == .shl_cl or op == .shlx) n_shl += 1;
    }
    try testing.expectEqual(@as(usize, 1), n_lea_sib);
    try testing.expectEqual(@as(usize, 0), n_shl);
}

test "Wave H1 Neon R1: commutative add(shl, base) and peeling add(1, single_use_load)" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Neon R1 #1 (CRITICAL): commutative `add.i64(shl(idx, 3), base)` with single-use `shl`
    //    on `bin.a` must NOT panic calling `vregOf` on the dead `shl`.
    {
        var f = Func.init("h1_neon_r1_comm_lea_sib", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .i64);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = sh, .b = base } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var n_lea_sib: usize = 0;
        var n_shl: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .lea_sib) n_lea_sib += 1;
            if (op == .shl_imm or op == .shl_cl or op == .shlx) n_shl += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_lea_sib);
        try testing.expectEqual(@as(usize, 0), n_shl);
    }

    // 2. Neon R1 #3 (HIGH): `add.i64(1, single_use_load)` inside `shl(..., 3)` + `ptr_add`
    //    must NOT crash via `fused_gp_alu_load`.
    {
        var f = Func.init("h1_neon_r1_peel_fused_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const d = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = c1, .b = ld } });
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = d, .b = c3 } });
        const pa = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh } });
        _ = try f.addRet(gpa, bb0, &.{pa});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var n_lea_sib: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .lea_sib) n_lea_sib += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_lea_sib);
    }
}

test "Wave H2-1: zext/trunc upper-32 zero elision and mul {3,5,9}*2^k strength reduction" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. `and(x, 0xf)` -> `trunc(i32)` -> `zext(i64)`: BOTH `trunc` and `zext` MUST have
    //    `src_zero_ext_32 = true` and `is_move = true` so zero `mov eax, eax` are emitted!
    {
        var f = Func.init("h2_zext_trunc_and", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const mask = try f.addIconst(gpa, bb0, .i64, 0xf);
        const a = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = mask } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = a } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_trunc = false;
        var saw_zext = false;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .trunc) {
                saw_trunc = true;
                try testing.expect(res.cast_ops.items[vi.payload].src_zero_ext_32);
                try testing.expect(vi.flags.is_move);
            } else if (op == .zext) {
                saw_zext = true;
                try testing.expect(res.cast_ops.items[vi.payload].src_zero_ext_32);
                try testing.expect(vi.flags.is_move);
            }
        }
        try testing.expect(saw_trunc and saw_zext);
    }

    // 2. NEGATIVE soundness: `param.i64` -> `trunc(i32)` MUST NOT set `src_zero_ext_32 = true`
    //    (upper 32 bits are unknown!), while the subsequent `zext(i32 -> i64)` IS guaranteed zero-ext!
    {
        var f = Func.init("h2_trunc_param_unsound_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const tr = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = x } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .trunc) {
                try testing.expect(!res.cast_ops.items[vi.payload].src_zero_ext_32);
            } else if (op == .zext) {
                try testing.expect(res.cast_ops.items[vi.payload].src_zero_ext_32);
            }
        }
    }

    // 3. `mul(x, 0x48)` (72 = 9 * 8) lowers to `lea_scale(x, 8)` + `shl_imm(..., 3)`, zero `imul_imm`!
    {
        var f = Func.init("h2_mul_72_strength", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c72 = try f.addIconst(gpa, bb0, .i64, 0x48);
        const m = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = x, .b = c72 } });
        _ = try f.addRet(gpa, bb0, &.{m});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var n_lea_scale: usize = 0;
        var n_shl: usize = 0;
        var n_imul: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .lea_scale) n_lea_scale += 1;
            if (op == .shl_imm) n_shl += 1;
            if (op == .imul_imm or op == .imul) n_imul += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_lea_scale);
        try testing.expectEqual(@as(usize, 1), n_shl);
        try testing.expectEqual(@as(usize, 0), n_imul);
    }

    // 4. `br_if(icmp(load, imm))`: single-use load folds into `br_if_icmp_mem_imm`,
    //    multi-use load MUST NOT fold (no double-load / reload tearing!).
    {
        var f1 = Func.init("h2_br_if_single_use_load", .{ .ptr_bits = 64, .endian = .little });
        defer f1.deinit(gpa);
        try f1.addRetType(gpa, .i32);
        const bb0 = try f1.addBlock(gpa);
        const bb1 = try f1.addBlock(gpa);
        const bb2 = try f1.addBlock(gpa);
        const p = try f1.addBlockParam(gpa, bb0, .ptr);
        const ld = try f1.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const c5 = try f1.addIconst(gpa, bb0, .i32, 5);
        const c0 = try f1.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f1.addIconst(gpa, bb0, .i32, 1);
        const cmp = try f1.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld, .b = c5 } });
        _ = try f1.addBrIf(gpa, bb0, cmp, bb1, &.{}, bb2, &.{});
        _ = try f1.addRet(gpa, bb1, &.{c1});
        _ = try f1.addRet(gpa, bb2, &.{c0});

        var cfg1 = try cfg_mod.Cfg.compute(gpa, &f1);
        defer cfg1.deinit(gpa);
        var res1 = try select(gpa, &f1, &cfg1, .{});
        defer res1.deinit(gpa);
        var saw_mem_cmp = false;
        for (res1.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .br_if_icmp_mem_imm) saw_mem_cmp = true;
        }
        try testing.expect(saw_mem_cmp);

        var f2 = Func.init("h2_br_if_multi_use_load", .{ .ptr_bits = 64, .endian = .little });
        defer f2.deinit(gpa);
        try f2.addRetType(gpa, .i32);
        const b0 = try f2.addBlock(gpa);
        const b1 = try f2.addBlock(gpa);
        const b2 = try f2.addBlock(gpa);
        const p2 = try f2.addBlockParam(gpa, b0, .ptr);
        const ld2 = try f2.appendInst(gpa, b0, .load, .i32, .{ .load = .{ .ptr = p2, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const k5 = try f2.addIconst(gpa, b0, .i32, 5);
        const cmp2 = try f2.appendInst(gpa, b0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld2, .b = k5 } });
        _ = try f2.addBrIf(gpa, b0, cmp2, b1, &.{}, b2, &.{});
        _ = try f2.addRet(gpa, b1, &.{ld2});
        _ = try f2.addRet(gpa, b2, &.{k5});

        var cfg2 = try cfg_mod.Cfg.compute(gpa, &f2);
        defer cfg2.deinit(gpa);
        var res2 = try select(gpa, &f2, &cfg2, .{});
        defer res2.deinit(gpa);
        for (res2.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .br_if_icmp_mem_imm and op != .br_if_test_mem_imm);
        }
    }
}

test "Wave H2-4: wide zero memset uses rep_stosq (GP-only even without SSE2)" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Constant-length 1746-byte zero memset (`PageRepairFragmentation` size) lowers to
    //    `rep_stosq_const`, NOT `rep_stosb`, with ZERO XMM/YMM instructions even when `!has_sse2`!
    {
        var f = Func.init("h2_memset_1746_zero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 1746);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = false });
        defer res.deinit(gpa);

        var n_stosq: usize = 0;
        var n_stosb: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .rep_stosq_const) n_stosq += 1;
            if (op == .rep_stosb) n_stosb += 1;
            try testing.expect(op != .vzero);
        }
        try testing.expectEqual(@as(usize, 1), n_stosq);
        try testing.expectEqual(@as(usize, 0), n_stosb);
    }

    // 2. Variable-length zero memset (`palloc0`) lowers to `rep_stosq_zero` (GP-only)!
    {
        var f = Func.init("h2_memset_var_zero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = false });
        defer res.deinit(gpa);

        var n_stosq_var: usize = 0;
        var n_stosb: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .rep_stosq_zero) n_stosq_var += 1;
            if (op == .rep_stosb) n_stosb += 1;
            try testing.expect(op != .vzero);
        }
        try testing.expectEqual(@as(usize, 1), n_stosq_var);
        try testing.expectEqual(@as(usize, 0), n_stosb);
    }

    // 3. NEGATIVE soundness: non-zero byte `memset(dst, 0xaa, 1746)` stays `rep_stosb` under
    //    `-sse2`, and lowers to `call_memset` under hosted `has_sse2 = true`.
    {
        var f = Func.init("h2_memset_nonzero_byte", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const b = try f.addIconst(gpa, bb0, .i8, 0xaa);
        const len = try f.addIconst(gpa, bb0, .i64, 1746);
        _ = try f.addCall(gpa, bb0, .void, .nav, 99, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = b,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res_nosse = try select(gpa, &f, &cfg, .{ .has_sse2 = false });
        defer res_nosse.deinit(gpa);
        var n_stosb: usize = 0;
        for (res_nosse.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .rep_stosb) n_stosb += 1;
            try testing.expect(op != .rep_stosq_const and op != .rep_stosq_zero and op != .call_memset);
        }
        try testing.expectEqual(@as(usize, 1), n_stosb);

        var res_sse = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res_sse.deinit(gpa);
        var n_call_memset: usize = 0;
        for (res_sse.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .call_memset) n_call_memset += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_call_memset);
    }
}

test "Wave H3c: call_memcpy/call_memset guards, movbe load/store, bt imm/reg, and bzhi" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `call_memcpy` & `call_memset` positive (SysV + Win64) and negative guards
    //    (`has_sse2=false`, `any_error_tracing`, `is_volatile`, and self-recursion names).
    for ([_]bool{ false, true }) |is_win64| {
        var f = Func.init("h3c_call_mem_helpers", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const byte = try f.addBlockParam(gpa, bb0, .i8);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        // Existing call marks `func_has_calls = true`, enabling `call_memcpy`/`call_memset`
        // while dynamic zero `memset` MUST stay on compact 18B `rep_stosq_zero`!
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = byte,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .c_abi_is_win64 = is_win64 });
        defer res.deinit(gpa);
        try testing.expect(res.has_calls);
        try testing.expectEqual(.c_abi_only, res.outgoing_calls);
        if (is_win64) {
            try testing.expect(res.min_call_stack_bytes >= 32);
        }
        var n_cpy: usize = 0;
        var n_set: usize = 0;
        var n_stosq_z: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .call_memcpy) {
                n_cpy += 1;
                try testing.expect(vi.flags.is_call);
            } else if (xop == .call_memset) {
                n_set += 1;
                try testing.expect(vi.flags.is_call);
                try testing.expectEqual(@as(u32, @intFromBool(is_win64)), vi.payload);
            } else if (xop == .rep_stosq_zero) {
                n_stosq_z += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), n_cpy);
        try testing.expectEqual(@as(usize, 1), n_set);
        try testing.expectEqual(@as(usize, 1), n_stosq_z);
    }

    // Leaf function with dynamic memcpy/memset MUST stay leaf (zero `call_memcpy`/`call_memset`).
    {
        var f = Func.init("h3c_leaf_stays_leaf", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const byte = try f.addBlockParam(gpa, bb0, .i8);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = byte, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        try testing.expect(!res.has_calls);
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .call_memcpy and xop != .call_memset);
        }
    }

    const neg_names = [_][]const u8{
        "compiler_rt.memcpy",
        "memcpySmall",
        "memcpyFast",
        "compiler_rt.memset",
        "compiler_rt.fastMemset__anon_99",
        "compiler_rt.smallMemset",
        "compiler_rt.shortMemset",
        "compiler_rt.memsetSmallPowerOf2__anon_7",
    };
    for (neg_names) |name| {
        const is_cpy = std.mem.indexOf(u8, name, "memcpy") != null;
        var f = Func.init(name, t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src_or_b = try f.addBlockParam(gpa, bb0, if (is_cpy) .ptr else .i8);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        _ = try f.appendInst(gpa, bb0, if (is_cpy) .memcpy else .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src_or_b,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (is_cpy) {
                try testing.expect(xop != .call_memcpy);
            } else {
                try testing.expect(xop != .call_memset);
            }
        }
    }

    // `any_error_tracing = true` suppresses `call_memcpy` and `call_memset`.
    {
        var f = Func.init("h3c_err_trace_mem", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = z, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .any_error_tracing = true });
        defer res.deinit(gpa);
        var n_movsb: usize = 0;
        var n_stosq_z: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .call_memcpy and xop != .call_memset);
            if (xop == .rep_movsb) n_movsb += 1;
            if (xop == .rep_stosq_zero) n_stosq_z += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_movsb);
        try testing.expectEqual(@as(usize, 1), n_stosq_z);
    }

    // 2. `movbe_load` & `movbe_store` for i16/i32/i64 (and fallback when `has_movbe = false`,
    //    plus `store(dst, bswap(load(src)))` MUST NOT double-fuse / drop the load).
    for ([_]ir.ScalarType{ .i16, .i32, .i64 }) |ty| {
        var f = Func.init("h3c_movbe_ld_st", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, ty);
        const bb0 = try f.addBlock(gpa);
        const src_p = try f.addBlockParam(gpa, bb0, .ptr);
        const dst_p = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, ty);
        const ld = try f.appendInst(gpa, bb0, .load, ty, .{ .load = .{ .ptr = src_p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const bs_ld = try f.appendInst(gpa, bb0, .bswap, ty, .{ .un = .{ .a = ld } });
        const bs_val = try f.appendInst(gpa, bb0, .bswap, ty, .{ .un = .{ .a = val } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst_p, .off = 0, .val = bs_val, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{bs_ld});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res_be = try select(gpa, &f, &cfg, .{ .has_movbe = true });
        defer res_be.deinit(gpa);
        var n_be_ld: usize = 0;
        var n_be_st: usize = 0;
        for (res_be.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .movbe_load) n_be_ld += 1;
            if (xop == .movbe_store) n_be_st += 1;
            if (ty != .i16) {
                try testing.expect(xop != .bswap and xop != .load and xop != .store);
            }
        }
        try testing.expectEqual(@as(usize, if (ty == .i16) 0 else 1), n_be_ld);
        try testing.expectEqual(@as(usize, 1), n_be_st);

        var res_no_be = try select(gpa, &f, &cfg, .{ .has_movbe = false });
        defer res_no_be.deinit(gpa);
        var n_bswap: usize = 0;
        for (res_no_be.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .movbe_load and xop != .movbe_store);
            if (xop == .bswap) n_bswap += 1;
        }
        try testing.expectEqual(@as(usize, 2), n_bswap);
    }

    // `store(dst, bswap(load(src)))` emits `movbe_load` + plain `store` (no dropped load!).
    {
        var f = Func.init("h3c_movbe_ld_into_st", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const src_p = try f.addBlockParam(gpa, bb0, .ptr);
        const dst_p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = src_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const bs = try f.appendInst(gpa, bb0, .bswap, .i32, .{ .un = .{ .a = ld } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst_p, .off = 0, .val = bs, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_movbe = true });
        defer res.deinit(gpa);
        var n_be_ld: usize = 0;
        var n_st: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .movbe_load) n_be_ld += 1;
            if (xop == .store) n_st += 1;
            try testing.expect(xop != .movbe_store);
        }
        try testing.expectEqual(@as(usize, 1), n_be_ld);
        try testing.expectEqual(@as(usize, 1), n_st);
    }

    // Intervening store & volatile flag block `movbe_load` fusion.
    {
        var f = Func.init("h3c_movbe_barrier", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.addBlockParam(gpa, bb0, .i32);
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .off = 0, .val = v, .flags = ir.MemFlags.fromAlign(4) } });
        const bs = try f.appendInst(gpa, bb0, .bswap, .i32, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{bs});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_movbe = true });
        defer res.deinit(gpa);
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .movbe_load);
        }
    }

    // 3. `br_if_bt_imm` (bits 32, 35, 62 -> `br_if_bt_imm`; bit 63 stays `br_if_test_imm` sign-bit).
    for ([_]u6{ 32, 35, 62, 63 }) |bit| {
        var f = Func.init("h3c_bt_imm", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const mask = try f.addIconst(gpa, bb0, .i64, @as(u64, 1) << bit);
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        const m = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = mask } });
        const ne = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m, .b = zero } });
        _ = try f.addBrIf(gpa, bb0, ne, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var saw_bt_imm = false;
        var saw_test_sign = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .br_if_bt_imm) {
                saw_bt_imm = true;
                try testing.expectEqual(@as(i32, bit), res.cmp_ops.items[vi.payload].imm32);
            } else if (xop == .br_if_test_imm and res.cmp_ops.items[vi.payload].is_sign_bit) {
                saw_test_sign = true;
            }
        }
        if (bit < 63) {
            try testing.expect(saw_bt_imm);
        } else {
            try testing.expect(saw_test_sign);
        }
    }

    // 4. `br_if_bt_reg` (both `and(x, shl(1, k))` and `and(shr_u(x, k), 1)` on i32/i64).
    for ([_]ir.ScalarType{ .i32, .i64 }) |ty| {
        for ([_]bool{ false, true }) |use_shr| {
            var f = Func.init("h3c_bt_reg", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const bb1 = try f.addBlock(gpa);
            const bb2 = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb0, ty);
            const k = try f.addBlockParam(gpa, bb0, ty);
            const one = try f.addIconst(gpa, bb0, ty, 1);
            const zero = try f.addIconst(gpa, bb0, ty, 0);
            const m = if (use_shr) blk: {
                const sh = try f.appendInst(gpa, bb0, .shr_u, ty, .{ .bin = .{ .a = x, .b = k } });
                break :blk try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = sh, .b = one } });
            } else blk: {
                const sh = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = one, .b = k } });
                break :blk try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = x, .b = sh } });
            };
            const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = if (use_shr) .eq else .ne, .a = m, .b = zero } });
            _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
            const r1 = try f.addIconst(gpa, bb1, .i64, 1);
            _ = try f.addRet(gpa, bb1, &.{r1});
            const r0 = try f.addIconst(gpa, bb2, .i64, 0);
            _ = try f.addRet(gpa, bb2, &.{r0});
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{});
            defer res.deinit(gpa);
            var saw_bt_reg = false;
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .br_if_bt_reg) {
                    saw_bt_reg = true;
                    try testing.expectEqual(@as(u8, if (ty == .i32) 4 else 8), res.cmp_ops.items[vi.payload].byte_size);
                }
                try testing.expect(xop != .shl_cl and xop != .shr_cl and xop != .bit_and);
            }
            try testing.expect(saw_bt_reg);
        }
    }

    // 5. BMI2 `bzhi` on i32/i64: requires static `< width` proof (`isKnownBelowWidth`).
    //    Unconstrained `n` and `n & width` MUST NOT emit `bzhi`, while `n & (width - 1)`,
    //    `zext(b_i1)`, and `shr_u(_, bits - log2(width))` MUST emit `bzhi`!
    for ([_]ir.ScalarType{ .i32, .i64 }) |ty| {
        const width_mask: u64 = if (ty == .i32) 31 else 63;
        const bad_mask: u64 = if (ty == .i32) 32 else 64;
        for ([_]bool{ false, true }) |use_add_neg1| {
            // Positive: masked `n & (width - 1)`.
            var f = Func.init("h3c_bzhi_proven", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, ty);
            const bb0 = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb0, ty);
            const raw_n = try f.addBlockParam(gpa, bb0, ty);
            const cm = try f.addIconst(gpa, bb0, ty, width_mask);
            const n = try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = raw_n, .b = cm } });
            const one = try f.addIconst(gpa, bb0, ty, 1);
            const sh = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = one, .b = n } });
            const mask = if (use_add_neg1) blk: {
                const neg1 = try f.addIconst(gpa, bb0, ty, if (ty == .i32) 0xffff_ffff else std.math.maxInt(u64));
                break :blk try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = sh, .b = neg1 } });
            } else try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = sh, .b = one } });
            const out_v = try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = mask, .b = x } });
            _ = try f.addRet(gpa, bb0, &.{out_v});
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);

            var res_bmi2 = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
            defer res_bmi2.deinit(gpa);
            var n_bzhi: usize = 0;
            for (res_bmi2.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .bzhi) n_bzhi += 1;
                try testing.expect(xop != .shl_cl and xop != .shlx and xop != .bit_and);
            }
            try testing.expectEqual(@as(usize, 1), n_bzhi);

            var res_base = try select(gpa, &f, &cfg, .{ .has_bmi2 = false });
            defer res_base.deinit(gpa);
            for (res_base.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                try testing.expect(xop != .bzhi);
            }
        }

        // Negative soundness: unconstrained `n` and `n & width` MUST NOT emit `bzhi`!
        for ([_]bool{ false, true }) |with_bad_mask| {
            var f = Func.init("h3c_bzhi_unproven", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, ty);
            const bb0 = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb0, ty);
            const raw_n = try f.addBlockParam(gpa, bb0, ty);
            const n = if (with_bad_mask) blk: {
                const cm = try f.addIconst(gpa, bb0, ty, bad_mask);
                break :blk try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = raw_n, .b = cm } });
            } else raw_n;
            const one = try f.addIconst(gpa, bb0, ty, 1);
            const sh = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = one, .b = n } });
            const mask = try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = sh, .b = one } });
            const out_v = try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = x, .b = mask } });
            _ = try f.addRet(gpa, bb0, &.{out_v});
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
            defer res.deinit(gpa);
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                try testing.expect(xop != .bzhi);
            }
        }

        // Positive: `zext(b_i1)` and `shr_u(raw, bits - log2(width))` emit `bzhi`.
        for ([_]bool{ false, true }) |use_shr| {
            var f = Func.init("h3c_bzhi_zext_shr", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, ty);
            const bb0 = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb0, ty);
            const n = if (use_shr) blk: {
                const raw = try f.addBlockParam(gpa, bb0, ty);
                const sh_c = try f.addIconst(gpa, bb0, ty, if (ty == .i32) 27 else 58);
                break :blk try f.appendInst(gpa, bb0, .shr_u, ty, .{ .bin = .{ .a = raw, .b = sh_c } });
            } else blk: {
                const b1 = try f.addBlockParam(gpa, bb0, .i1);
                break :blk try f.appendInst(gpa, bb0, .zext, ty, .{ .un = .{ .a = b1 } });
            };
            const one = try f.addIconst(gpa, bb0, ty, 1);
            const sh = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = one, .b = n } });
            const mask = try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = sh, .b = one } });
            const out_v = try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = x, .b = mask } });
            _ = try f.addRet(gpa, bb0, &.{out_v});
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
            defer res.deinit(gpa);
            var saw_bzhi = false;
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .bzhi) saw_bzhi = true;
            }
            try testing.expect(saw_bzhi);
        }
    }

    // Soundness: `bzhi` MUST keep `and(raw_n, 63)` so `raw_n = 64` produces `0`, not `x`!
    {
        var f = Func.init("h3c_bzhi_keep_mask", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const raw_n = try f.addBlockParam(gpa, bb0, .i64);
        const c63 = try f.addIconst(gpa, bb0, .i64, 63);
        const n_masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = raw_n, .b = c63 } });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = one, .b = n_masked } });
        const mask = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = sh, .b = one } });
        const out_v = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = mask } });
        _ = try f.addRet(gpa, bb0, &.{out_v});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer res.deinit(gpa);
        var saw_and63 = false;
        var saw_bzhi = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_and_imm and res.imms64.items[vi.payload] == 63) saw_and63 = true;
            if (xop == .bzhi) saw_bzhi = true;
        }
        try testing.expect(saw_and63);
        try testing.expect(saw_bzhi);
    }
}

test "Wave H3d: has_fsrm keeps dynamic memcpy as rep_movsb even in call-bearing functions" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    var f = Func.init("h3d_fsrm_memcpy", t64);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const dst = try f.addBlockParam(gpa, bb0, .ptr);
    const src = try f.addBlockParam(gpa, bb0, .ptr);
    const len = try f.addBlockParam(gpa, bb0, .i64);
    _ = try f.addCall(gpa, bb0, .void, .nav, 77, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
    _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
        .dst = dst,
        .src_or_byte = src,
        .len = len,
        .flags = ir.MemFlags.fromAlign(1),
    } });
    _ = try f.addRet(gpa, bb0, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    var res_fsrm = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_fsrm = true });
    defer res_fsrm.deinit(gpa);
    var n_rep: usize = 0;
    for (res_fsrm.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        try testing.expect(xop != .call_memcpy);
        if (xop == .rep_movsb) n_rep += 1;
    }
    try testing.expectEqual(@as(usize, 1), n_rep);

    var res_nofsrm = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_fsrm = false });
    defer res_nofsrm.deinit(gpa);
    var n_call: usize = 0;
    for (res_nofsrm.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        try testing.expect(xop != .rep_movsb);
        if (xop == .call_memcpy) n_call += 1;
    }
    try testing.expectEqual(@as(usize, 1), n_call);
}
