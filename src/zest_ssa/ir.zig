//! Target-independent flat SSA-CFG Intermediate Representation with block parameters.
//!
//! Design notes:
//! - Every SSA value (both block parameters and instruction results) lives in a
//!   single dense `InstId` namespace so analyses (GVN, liveness, regalloc) index
//!   flat arrays in O(1) with zero pointer chasing.
//! - Aggregates are lowered to typed `StackSlot`s; SSA values are strictly scalar
//!   machine types (`i1`..`i128`, `f32`/`f64`, `ptr`, `v128`/`v256`).
//! - Zero dependency on Zig's `Zcu`, `InternPool`, or any target architecture.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

pub const InstId = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    pub inline fn index(self: InstId) u32 {
        assert(self != .none);
        return @backingInt(self);
    }

    pub inline fn fromIndex(i: u32) InstId {
        assert(i != std.math.maxInt(u32));
        return @fromBackingInt(i);
    }
};

pub const BlockId = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    pub inline fn index(self: BlockId) u32 {
        assert(self != .none);
        return @backingInt(self);
    }

    pub inline fn fromIndex(i: u32) BlockId {
        assert(i != std.math.maxInt(u32));
        return @fromBackingInt(i);
    }
};

pub const SlotId = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    pub inline fn index(self: SlotId) u32 {
        assert(self != .none);
        return @backingInt(self);
    }

    pub inline fn fromIndex(i: u32) SlotId {
        assert(i != std.math.maxInt(u32));
        return @fromBackingInt(i);
    }
};

pub const ExtraRange = struct {
    start: u32 = 0,
    len: u32 = 0,

    pub const empty: ExtraRange = .{ .start = 0, .len = 0 };
};

pub const TargetConfig = struct {
    ptr_bits: u8 = 64,
    endian: std.builtin.Endian = .little,

    pub fn ptrBytes(self: TargetConfig) u32 {
        assert(self.ptr_bits == 32 or self.ptr_bits == 64);
        return @as(u32, self.ptr_bits) / 8;
    }

    pub fn ptrIntType(self: TargetConfig) ScalarType {
        assert(self.ptr_bits == 32 or self.ptr_bits == 64);
        return if (self.ptr_bits == 64) .i64 else .i32;
    }
};

pub const ScalarType = enum(u8) {
    void,
    i1,
    i8,
    i16,
    i32,
    i64,
    i128,
    f32,
    f64,
    ptr,
    v128,
    v256,

    pub fn isInt(self: ScalarType) bool {
        return switch (self) {
            .i1, .i8, .i16, .i32, .i64, .i128 => true,
            else => false,
        };
    }

    pub fn isFloat(self: ScalarType) bool {
        return self == .f32 or self == .f64;
    }

    pub fn isVector(self: ScalarType) bool {
        return self == .v128 or self == .v256;
    }

    pub fn bitSize(self: ScalarType, target: TargetConfig) u16 {
        return switch (self) {
            .void => 0,
            .i1 => 1,
            .i8 => 8,
            .i16 => 16,
            .i32, .f32 => 32,
            .i64, .f64 => 64,
            .i128, .v128 => 128,
            .v256 => 256,
            .ptr => target.ptr_bits,
        };
    }

    pub fn byteSize(self: ScalarType, target: TargetConfig) u32 {
        return switch (self) {
            .void => 0,
            .i1, .i8 => 1,
            .i16 => 2,
            .i32, .f32 => 4,
            .i64, .f64 => 8,
            .i128, .v128 => 16,
            .v256 => 32,
            .ptr => target.ptrBytes(),
        };
    }
};

pub const ICmpCond = enum(u8) {
    eq,
    ne,
    slt,
    sle,
    sgt,
    sge,
    ult,
    ule,
    ugt,
    uge,

    pub fn invert(self: ICmpCond) ICmpCond {
        return switch (self) {
            .eq => .ne,
            .ne => .eq,
            .slt => .sge,
            .sle => .sgt,
            .sgt => .sle,
            .sge => .slt,
            .ult => .uge,
            .ule => .ugt,
            .ugt => .ule,
            .uge => .ult,
        };
    }

    pub fn swap(self: ICmpCond) ICmpCond {
        return switch (self) {
            .eq => .eq,
            .ne => .ne,
            .slt => .sgt,
            .sle => .sge,
            .sgt => .slt,
            .sge => .sle,
            .ult => .ugt,
            .ule => .uge,
            .ugt => .ult,
            .uge => .ule,
        };
    }
};

pub const FCmpCond = enum(u8) {
    oeq,
    one,
    olt,
    ole,
    ogt,
    oge,
    ord,
    ueq,
    une,
    ult,
    ule,
    ugt,
    uge,
    uno,

    pub fn invert(self: FCmpCond) FCmpCond {
        return switch (self) {
            .oeq => .une,
            .one => .ueq,
            .olt => .uge,
            .ole => .ugt,
            .ogt => .ule,
            .oge => .ult,
            .ord => .uno,
            .ueq => .one,
            .une => .oeq,
            .ult => .oge,
            .ule => .ogt,
            .ugt => .ole,
            .uge => .olt,
            .uno => .ord,
        };
    }

    pub fn swap(self: FCmpCond) FCmpCond {
        return switch (self) {
            .oeq => .oeq,
            .one => .one,
            .olt => .ogt,
            .ole => .oge,
            .ogt => .olt,
            .oge => .ole,
            .ord => .ord,
            .ueq => .ueq,
            .une => .une,
            .ult => .ugt,
            .ule => .uge,
            .ugt => .ult,
            .uge => .ule,
            .uno => .uno,
        };
    }
};

/// Address space tag for GPU and segmented memory instructions.
///
/// Stored directly inside `MemFlags` so `load`, `store`, and `gpu_atomic`
/// preserve address-space provenance without growing `ir.Inst` past 32 bytes.
pub const AddrSpace = enum(u3) {
    generic = 0,
    global = 1,
    shared = 2,
    push_constant = 3,
    private = 4,
};

/// Built-in compute shader invocation and grid coordinates lowered to SPIR-V `BuiltIn`s.
pub const GpuBuiltin = enum(u8) {
    global_id_x,
    global_id_y,
    global_id_z,
    group_id_x,
    group_id_y,
    group_id_z,
    local_id_x,
    local_id_y,
    local_id_z,
    workgroup_size_x,
    workgroup_size_y,
    workgroup_size_z,
    num_workgroups_x,
    num_workgroups_y,
    num_workgroups_z,
    subgroup_lane_id,
    subgroup_size,
    subgroup_id,
    num_subgroups,
};

/// Execution and memory synchronization scope for `gpu_barrier`.
pub const GpuBarrierKind = enum(u8) {
    workgroup,
    subgroup,
};

/// Subgroup-wide collective operation for `gpu_subgroup`.
///
/// Reductions operate across all active invocations in the subgroup (`GroupOperation.Reduce`).
pub const GpuSubgroupOp = enum(u8) {
    fadd,
    iadd,
    fmax,
    fmin,
    smax,
    umax,
    broadcast_first,
    /// 4-lane quad butterfly FP32 sum (`shfl.sync.bfly.b32` deltas `{2, 1}`, PTX only).
    quad_add,
    /// 4-lane quad butterfly FP32 max (`shfl.sync.bfly.b32` deltas `{2, 1}`, PTX only).
    quad_max,
};

/// Read-modify-write atomic operation for `gpu_atomic`.
///
/// Integer `.min`/`.max` lower to unsigned `OpAtomicUMin`/`OpAtomicUMax`.
pub const GpuAtomicOp = enum(u8) {
    add,
    min,
    max,
    xchg,
};

/// Hardware warp/subgroup matrix-multiply-accumulate shape and precision for `gpu_mma`.
pub const GpuMmaKind = enum(u8) {
    /// NVIDIA `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`6 i32 + 4 f32 -> 4 f32`).
    m16n8k16_f16_f32,
};

/// Hardware global->shared async DMA copy mode for `gpu_cp_async` (`sm_80+`).
pub const GpuCpAsyncMode = enum(u8) {
    /// NVIDIA `cp.async.cg.shared.global.L2::128B [sh], [gl], 16;` (16-byte bypass L1, 128B L2 prefetch).
    cg_16_l2_128b,
};

/// Hardware async copy group synchronization operation for `gpu_cp_async_ctl` (`sm_80+`).
pub const GpuCpAsyncCtl = enum(u8) {
    /// `cp.async.commit_group;` — seals prior uncommitted `cp.async` ops into one group.
    commit_group,
    /// `cp.async.wait_group N;` — waits until at most `N` committed groups remain in flight.
    wait_group,
};

/// Hardware warp-collective shared->register matrix load layout for `gpu_ldmatrix` (`sm_75+`).
pub const GpuLdMatrixKind = enum(u8) {
    /// `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (4 x `.b32` output registers per lane).
    m8n8_x4,
    /// `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` (4 x `.b32` transposed output registers).
    m8n8_x4_trans,
    /// `ldmatrix.sync.aligned.m8n8.x2.shared.b16` (2 x `.b32` output registers per lane).
    m8n8_x2,
    /// `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16` (2 x `.b32` transposed output registers).
    m8n8_x2_trans,

    /// Number of `.b32` output registers produced per warp lane (`4` for x4, `2` for x2).
    pub inline fn numRegs(self: GpuLdMatrixKind) u8 {
        return switch (self) {
            .m8n8_x4, .m8n8_x4_trans => 4,
            .m8n8_x2, .m8n8_x2_trans => 2,
        };
    }
};

/// Read-modify-write atomic operation for CPU `atomic_rmw` (returning previous value).
///
/// Signed vs unsigned `min`/`max` are split explicitly so machine ISel and emitters
/// never need Zig type metadata.
pub const AtomicRmwOp = enum(u8) {
    xchg,
    add,
    sub,
    bit_and,
    bit_nand,
    bit_or,
    bit_xor,
    max_s,
    min_s,
    max_u,
    min_u,
};

pub const MemFlags = packed struct(u16) {
    is_volatile: bool = false,
    is_atomic: bool = false,
    /// Alignment is `1 << align_log2` bytes (0..15 -> 1..32768 bytes).
    align_log2: u4 = 0,
    /// Address space for memory accesses (`.generic` for CPU, `.global`/`.shared` for GPU).
    addr_space: AddrSpace = .generic,
    _pad: u7 = 0,

    pub fn alignment(self: MemFlags) u32 {
        return @as(u32, 1) << self.align_log2;
    }

    pub fn fromAlign(align_bytes: u32) MemFlags {
        assert(align_bytes > 0);
        assert(std.math.isPowerOfTwo(align_bytes));
        const shift: u5 = @intCast(@ctz(align_bytes));
        assert(shift <= 15);
        return .{ .align_log2 = @intCast(shift) };
    }
};

pub const SymKind = enum(u8) {
    nav,
    uav,
    extern_sym,
    lazy_sym,
};

/// Compact per-call metadata flags packed into 1 byte so `InstData.call` remains 20 bytes
/// and `ir.Inst` stays within its 32-byte budget (even with Debug union safety tags).
pub const CallFlags = packed struct(u8) {
    is_std_eql_bytes: bool = false,
    is_a64_sret: bool = false,
    _pad: u6 = 0,
};

/// System V AMD64 C variadic call SSE register-argument count (`%al` ABI contract).
///
/// Why: Under the x86_64 SysV ABI (§3.5.7), callers of C variadic functions must pass the
/// exact number of SSE vector registers (`xmm0..xmm7`, i.e. `0..8`) used for arguments in
/// `%al` (excluding stack-spilled floats). A dedicated `enum(u8)` with sentinel `.none = 0xff`
/// avoids boolean soup, keeps `ir.Inst` within 32 bytes, and lets `verify.zig` reject counts > 8.
pub const SysVVarArgsFpCount = enum(u8) {
    none = 0xff,
    _,

    pub inline fn fromCount(n: u8) SysVVarArgsFpCount {
        assert(n <= 8);
        return @fromBackingInt(n);
    }

    pub inline fn count(self: SysVVarArgsFpCount) ?u8 {
        if (self == .none) return null;
        return @backingInt(self);
    }
};

pub const VecElem = enum(u8) {
    i8,
    i16,
    i32,
    i64,
    f32,
    f64,

    pub fn scalarType(self: VecElem) ScalarType {
        return switch (self) {
            .i8 => .i8,
            .i16 => .i16,
            .i32 => .i32,
            .i64 => .i64,
            .f32 => .f32,
            .f64 => .f64,
        };
    }

    pub fn byteSize(self: VecElem) u32 {
        return switch (self) {
            .i8 => 1,
            .i16 => 2,
            .i32, .f32 => 4,
            .i64, .f64 => 8,
        };
    }

    /// Returns the element bit width (8, 16, 32, or 64) used to validate immediate shift bounds.
    pub fn bitWidth(self: VecElem) u8 {
        return switch (self) {
            .i8 => 8,
            .i16 => 16,
            .i32, .f32 => 32,
            .i64, .f64 => 64,
        };
    }
};

/// Lane-wise SIMD immediate shift operation for `.vshift_imm`.
/// Invariant: `amt < elem.bitWidth()` (enforced by `verify.zig`; `amt == 0` is identity).
pub const VecShiftOp = enum(u8) {
    shl,
    shr_u,
    shr_s,
};

pub const VecBinOp = enum(u8) {
    add,
    sub,
    mul,
    bit_and,
    bit_or,
    bit_xor,
    smin,
    smax,
    umin,
    umax,
};

pub const VecRedOp = enum(u8) {
    add,
    bit_and,
    bit_or,
    bit_xor,
    smin,
    smax,
    umin,
    umax,
};

/// Integer division/remainder rounding mode shared between AIR lowering and IR tests.
pub const DivModKind = enum { trunc, floor, ceil, rem, mod };

pub const Opcode = enum(u8) {
    // Pseudo / SSA block parameter (only valid in `Block.params`)
    block_param,

    // Constants & addresses
    iconst,
    fconst,
    undef,
    stack_addr,
    sym_addr,
    /// Darwin Mach-O Thread-Local Variable (TLV) address resolution (`ptr`, `data.sym.kind == .nav`).
    /// Lowers to the `adrp`/`ldr`/`ldr x16`/`blr x16` descriptor thunk sequence, which calls
    /// `_tlv_get_addr` on first access and therefore clobbers caller-saved regs and `lr`.
    tls_addr,
    arg_addr,
    call_arg_addr,
    /// Return address of the current function (`ptr`, saved `lr` or live `lr`).
    ret_addr,
    /// Compiler value/memory barrier (`void`, `data.un.a` = live scalar/ptr input).
    /// Lowers from `mem.doNotOptimizeAway`'s empty volatile `asm ("")`.
    asm_barrier,
    /// AArch64 instruction synchronization barrier (`void`, `ISB SY` = `0xd5033fdf`).
    /// Lowers from `std.atomic.spinLoopHint()` (`asm volatile ("isb")`).
    a64_isb,
    /// AArch64 pointer-authentication strip (`i64`/`ptr`, `data.un.a` = `src`).
    /// Lowers from `std.debug.stripInstructionPtrAuthCode`'s `hint #7` (`xpaclri`) sequence.
    a64_xpaclri,
    /// AArch64 CPU context snapshot (`void`, `data.un.a` = `ptr` to `cpu_context.Aarch64`).
    /// Lowers from `std.debug.cpu_context.Aarch64.current()`.
    a64_capture_context,
    /// AArch64 SHA-256 schedule update 0 (`v128`, `data.bin = { a: w0_3, b: w4_7 }`).
    a64_sha256su0,
    /// AArch64 SHA-256 schedule update 1 (`v128`, `data.fma = { a: w0_3, b: w8_11, c: w12_15 }`).
    a64_sha256su1,
    /// AArch64 SHA-256 hash update part 1 (`v128`, `data.fma = { a: x, b: y, c: w }`).
    a64_sha256h,
    /// AArch64 SHA-256 hash update part 2 (`v128`, `data.fma = { a: y, b: x, c: w }`).
    a64_sha256h2,
    /// AArch64 AES single-round encryption (`v128`, `data.bin = { a: vd_in, b: vn }`).
    /// Read-modify-writes `Vd` (`aese Vd.16b, Vn.16b` = `0x4e284800 | (rn << 5) | rd`).
    a64_aese,
    /// AArch64 AES single-round decryption (`v128`, `data.bin = { a: vd_in, b: vn }`).
    /// Read-modify-writes `Vd` (`aesd Vd.16b, Vn.16b` = `0x4e285800 | (rn << 5) | rd`).
    a64_aesd,
    /// AArch64 AES MixColumns (`v128`, `data.un = { a: vn }`).
    /// Pure unary transform (`aesmc Vd.16b, Vn.16b` = `0x4e286800 | (rn << 5) | rd`).
    a64_aesmc,
    /// AArch64 AES Inverse MixColumns (`v128`, `data.un = { a: vn }`).
    /// Pure unary transform (`aesimc Vd.16b, Vn.16b` = `0x4e287800 | (rn << 5) | rd`).
    a64_aesimc,
    /// AArch64 64x64->128 polynomial multiply low (`v128`, `data.bin = { a: vn, b: vm }`).
    /// `pmull Vd.1q, Vn.1d, Vm.1d` = `0x0ee0e000 | (rm << 16) | (rn << 5) | rd`.
    a64_pmull,
    /// AArch64 64x64->128 polynomial multiply high (`v128`, `data.bin = { a: vn, b: vm }`).
    /// `pmull2 Vd.1q, Vn.2d, Vm.2d` = `0x4ee0e000 | (rm << 16) | (rn << 5) | rd`.
    a64_pmull2,
    /// AArch64 single-register 16-byte table lookup (`v128`, `data.bin = { a: vn, b: vm }`).
    /// `tbl Vd.16b, {Vn.16b}, Vm.16b` = `0x4e000000 | (rm << 16) | (rn << 5) | rd`.
    a64_tbl,
    /// AArch64 16-byte extract with fixed immediate `#12` (`v128`, `data.bin = { a: vn, b: vm }`).
    /// `ext Vd.16b, Vn.16b, Vm.16b, #12` = `0x6e006000 | (rm << 16) | (rn << 5) | rd`.
    a64_ext12,

    // Memory
    load,
    store,
    memcpy,
    memmove,
    memset,

    // Integer arithmetic & bitwise
    add,
    sub,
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
    shr_u,
    shr_s,
    rotl,
    rotr,
    clz,
    ctz,
    popcnt,
    bswap,
    bit_reverse,
    neg,
    bit_not,

    // Pointer arithmetic
    ptr_add,

    // Floating point
    fadd,
    fsub,
    fmul,
    fdiv,
    fma, // (a * b) + c with single IEEE-754 rounding (@mulAdd)
    fneg,
    fabs,
    fsqrt,
    ffloor,
    fceil,
    ftrunc,
    fround,
    fround_even,
    fexp,
    fmin,
    fmax,

    // SIMD vectors (v128 / v256)
    vzero,
    vsplat,
    vbin,
    vreduce,
    vextract, // extract scalar lane `lane` from v128/v256
    vinsert, // insert scalar `val` at lane `lane` of v128/v256
    vload_ext, // contiguous widening load (i8/i16/i32 -> i32/i64 lanes)
    vfma, // packed FMA `(a * b) + c` (f32/f64, single rounding)
    vcmp, // lane-wise compare -> all-1s / all-0s mask vector
    vselect, // lane-wise blend `mask ? t : f` (each mask lane MUST be all-1s or all-0s, e.g. from `vcmp`, so bitwise SSE2 fallback `(t & mask) | (~mask & f)` is sound)
    vmovemask, // extract MSB of each byte lane of v128/v256 into low 16/32 bits of i32 (`[v]pmovmskb`)
    vshufb, // in-lane 16-byte lookup/zero shuffle of v128/v256 (`[v]pshufb`)
    vshift_imm, // uniform immediate lane-wise shift of v128/v256 (`[v]psll/psrl/psra`)

    // Comparisons & select
    icmp,
    fcmp,
    select,

    // Casts
    zext,
    sext,
    trunc,
    bitcast,
    int_to_float_s,
    int_to_float_u,
    float_to_int_s,
    float_to_int_u,
    float_cast,
    f16_to_f32, // converts IEEE-754 binary16 in low 16 bits of i16/i32 to f32
    gpu_pack_f16x2, // packs (lo: f32, hi: f32) -> packed IEEE-754 f16x2 i32 (`cvt.rn.f16x2.f32`, PTX sm_80+)
    ptr_to_int,
    int_to_ptr,

    // GPU compute primitives (lowered to SPIR-V 1.6; rejected by CPU ISel)
    gpu_builtin, // reads compute invocation/grid/subgroup coordinate (`i32`)
    gpu_push_const, // loads typed scalar or `.ptr` at `byte_off` from push-constant root block
    gpu_shared_ptr, // returns `.ptr` to workgroup-shared array slot `slot` + byte offset `off`
    gpu_barrier, // workgroup or subgroup execution+memory barrier
    gpu_subgroup, // subgroup reduction / broadcast_first collective
    gpu_mma, // warp-collective matrix multiply-accumulate returning opaque `.i64` token
    gpu_mma_extract, // pure extract of scalar `.f32` lane `0..3` from a `.gpu_mma` result
    gpu_cp_async, // async global->shared DMA copy (`sm_80+`, side-effecting `.void`)
    gpu_cp_async_ctl, // async copy group commit/wait barrier (`sm_80+`, side-effecting `.void`)
    gpu_ldmatrix, // warp-collective shared->register matrix load returning opaque `.i64` token (`sm_75+`)
    gpu_ldmatrix_extract, // pure extract of scalar `.i32` lane `0..1`/`0..3` from a `.gpu_ldmatrix` token
    gpu_atomic, // global or workgroup-shared atomic RMW returning previous value
    atomic_rmw, // CPU atomic RMW returning previous value (lowered via LL/SC on AArch64)
    atomic_cmpxchg, // CPU atomic compare-and-exchange returning observed value (strong LL/SC on AArch64)

    // Calls
    call,
    call_indirect,
    call_ret2,

    // Terminators (must be last instruction of a block)
    jmp,
    br_if,
    br_table,
    ret,
    trap,
    unreach,

    pub fn isTerminator(self: Opcode) bool {
        return switch (self) {
            .jmp, .br_if, .br_table, .ret, .trap, .unreach => true,
            else => false,
        };
    }

    pub fn hasSideEffects(self: Opcode) bool {
        return switch (self) {
            .load,
            .vload_ext,
            .store,
            .memcpy,
            .memmove,
            .memset,
            .div_u,
            .div_s,
            .rem_u,
            .rem_s,
            .call,
            .call_indirect,
            .call_ret2,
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
            else => false,
        };
    }

    pub fn isPure(self: Opcode) bool {
        return !self.hasSideEffects() and self != .block_param;
    }
};

pub const StackSlot = struct {
    size: u32,
    alignment: u16,
    is_arg_area: bool = false,
    escaped: bool = false,
};

/// Workgroup-shared memory array declared at kernel scope for GPU targets.
///
/// Kept separate from `StackSlot` so CPU frame layout never reserves thread-stack
/// space for workgroup SRAM and SPIR-V emits typed `Workgroup` array variables directly.
pub const GpuSharedSlot = struct {
    elem_ty: ScalarType,
    len: u32,
    alignment: u16 = 4,
};

pub const BrIfPayload = struct {
    then_bb: BlockId,
    then_args: ExtraRange,
    else_bb: BlockId,
    else_args: ExtraRange,
};

pub const SwitchCase = struct {
    lo: u64,
    hi: u64,
    target: BlockId,
    args: ExtraRange,
};

pub const InstData = union {
    none: void,
    imm64: u64,
    param_index: u32,
    slot_off: struct { slot: SlotId, off: u32 },
    sym: struct { kind: SymKind, id: u32, is_extern: bool = false },
    un: struct { a: InstId },
    bin: struct { a: InstId, b: InstId },
    icmp: struct { cond: ICmpCond, a: InstId, b: InstId },
    fcmp: struct { cond: FCmpCond, a: InstId, b: InstId },
    vsplat: struct { elem: VecElem, a: InstId },
    vbin: struct { op: VecBinOp, elem: VecElem, a: InstId, b: InstId },
    vred: struct { op: VecRedOp, elem: VecElem, a: InstId },
    vextract: struct { elem: VecElem, lane: u8, a: InstId },
    vinsert: struct { elem: VecElem, lane: u8, vec: InstId, val: InstId },
    vshift_imm: struct { op: VecShiftOp, elem: VecElem, amt: u8, a: InstId },
    vload_ext: struct { src_elem: VecElem, dst_elem: VecElem, signed: bool, flags: MemFlags, ptr: InstId, off: i32 },
    vfma: struct { elem: VecElem, a: InstId, b: InstId, c: InstId },
    vcmp: struct { elem: VecElem, is_float: bool, cond: u8, a: InstId, b: InstId },
    vselect: struct { elem: VecElem, mask: InstId, t: InstId, f: InstId },
    select: struct { cond: InstId, t: InstId, f: InstId },
    fma: struct { a: InstId, b: InstId, c: InstId },
    load: struct { ptr: InstId, off: i32, flags: MemFlags },
    store: struct { ptr: InstId, val: InstId, off: i32, flags: MemFlags },
    mem_op: struct { dst: InstId, src_or_byte: InstId, len: InstId, flags: MemFlags },
    call: struct { sym_kind: SymKind, sym_id: u32, args: ExtraRange, cc: u8, nocapture_mask: u32 = 0, flags: CallFlags = .{}, sysv_varargs_fp_count: SysVVarArgsFpCount = .none },
    gpu_builtin: GpuBuiltin,
    gpu_push_const: u32,
    gpu_barrier: GpuBarrierKind,
    gpu_subgroup: struct { op: GpuSubgroupOp, a: InstId },
    gpu_mma: struct { kind: GpuMmaKind, args: ExtraRange },
    gpu_mma_extract: struct { mma: InstId, lane: u8 },
    gpu_cp_async: struct { dst_shared: InstId, src_global: InstId, mode: GpuCpAsyncMode },
    gpu_cp_async_ctl: struct { op: GpuCpAsyncCtl, count: u8 },
    gpu_ldmatrix: struct { ptr: InstId, kind: GpuLdMatrixKind },
    gpu_ldmatrix_extract: struct { tok: InstId, lane: u8 },
    gpu_atomic: struct { op: GpuAtomicOp, flags: MemFlags, ptr: InstId, val: InstId },
    atomic_rmw: struct { op: AtomicRmwOp, flags: MemFlags, ptr: InstId, val: InstId },
    atomic_cmpxchg: struct { is_weak: bool, flags: MemFlags, ptr: InstId, expected: InstId, new_val: InstId },
    jmp: struct { target: BlockId, args: ExtraRange },
    br_if: struct { cond: InstId, payload: u32 },
    br_table: struct { val: InstId, payload: u32 },
    ret: struct { vals: ExtraRange },
};

pub const Inst = struct {
    op: Opcode,
    ty: ScalarType,
    block: BlockId,
    data: InstData,
};

comptime {
    assert(@sizeOf(Inst) <= 32);
}

pub const Block = struct {
    params: std.ArrayListUnmanaged(InstId) = .empty,
    insts: std.ArrayListUnmanaged(InstId) = .empty,

    pub fn deinit(self: *Block, gpa: Allocator) void {
        self.params.deinit(gpa);
        self.insts.deinit(gpa);
    }

    pub fn terminator(self: *const Block) ?InstId {
        if (self.insts.items.len == 0) return null;
        return self.insts.items[self.insts.items.len - 1];
    }
};

pub const UavEntry = struct {
    val: u32,
    orig_ty: u32,
};

/// Interned lazy symbol referenced by a `.sym_addr` with `.kind == .lazy_sym`.
/// `kind` matches `@backingInt(link.File.LazySymbol.Kind)` (0 = code, 1 = const_data).
pub const LazySymEntry = struct {
    kind: u8,
    ty: u32,
};

/// Proven dereferenceable byte extent and alignment for an entry `.ptr` block parameter
/// originating from a non-optional, non-allowzero single-item `*T` / `*const T` (or `sret`)
/// in a `zest_verified` function. Enables fault-safe LICM hoisting from 0-trip loop bodies.
pub const ParamDerefInfo = packed struct(u32) {
    bytes: u28 = 0,
    align_log2: u4 = 0,
};

/// Calling convention ABI targeted by a ZestSSA function.
///
/// Why: Distinguishes Zig's internal `.auto` (`zigcc`) calling convention from
/// platform C ABIs (`callconv(.c)` -> `.sysv` on ELF/Mach-O x86_64, `.win64` on
/// Windows x86_64) so ISel, frame layout, MIR emission, and `func_cache` stay
/// strictly ABI-exact.
pub const AbiCc = enum(u2) {
    /// Zig internal calling convention (`.auto` / `zigcc`).
    auto = 0,
    /// System V AMD64 C calling convention (`.x86_64_sysv`).
    sysv = 1,
    /// Microsoft x64 / Windows C calling convention (`.x86_64_win`).
    win64 = 2,
    /// ARM64 Procedure Call Standard (`.aarch64_aapcs` / `.aarch64_aapcs_darwin`).
    aapcs64 = 3,
};

pub const Func = struct {
    name: []const u8,
    target: TargetConfig,
    /// Calling convention ABI for this function (`.auto`, `.sysv`, or `.win64`).
    abi_cc: AbiCc = .auto,
    /// True iff this function passed Core Zest (`-fzest` / `.zest`) verification with no
    /// analysis errors, enabling borrow/noalias/immutability optimizations in ZestSSA.
    /// Always `false` for plain Zig functions.
    zest_verified: bool = false,
    /// True iff entry block parameter `0` is an AArch64 AAPCS64 indirect-result (`sret`)
    /// pointer passed in `x8` (without consuming `x0..x7`).
    a64_sret: bool = false,
    /// Bit `i` (entry block param `i < 64`, `ty == .ptr`) is set iff the parameter derives
    /// from a `*const T` or `[]const T` whose pointee `T` is deeply interior-immutable
    /// (non-volatile, non-`anyopaque`, and recursively free of `std.atomic.Value` and
    /// `std.zest.Mutex`).
    param_const_ro_mask: u64 = 0,
    /// Bit `i` (entry block param `i < 64`, `ty == .ptr`) is set iff the parameter derives
    /// from an exclusive mutable `*T` / `[]T` (non-volatile, non-`anyopaque`, free of
    /// `std.atomic.Value` and `std.zest.Mutex`) or hidden `sret` pointer of a `zest_verified`
    /// function.
    param_mut_noalias_mask: u64 = 0,
    /// Guaranteed dereferenceable byte size & alignment for register-passed single-item
    /// pointer entry parameters (`0..15`) of a `zest_verified` function (all zero for plain Zig,
    /// slices, and optional pointers).
    param_deref: [16]ParamDerefInfo = @splat(.{}),
    /// For register-passed non-optional 1-byte slice entry parameters (`[]u8` / `[]const u8`)
    /// at entry block param index `ptr_pidx < 16`, stores the entry param index of its paired
    /// `.len` parameter (`0xff` = none). Valid for both plain Zig and Core Zest functions;
    /// proves `[ptr, ptr + len)` is dereferenceable so speculative SIMD fast-arms never read OOB.
    param_slice_len: [16]u8 = @splat(0xff),
    ret_types: std.ArrayListUnmanaged(ScalarType) = .empty,
    slots: std.ArrayListUnmanaged(StackSlot) = .empty,
    gpu_shared_slots: std.ArrayListUnmanaged(GpuSharedSlot) = .empty,
    uavs: std.ArrayListUnmanaged(UavEntry) = .empty,
    lazy_syms: std.ArrayListUnmanaged(LazySymEntry) = .empty,
    /// Deduplicated null-terminated external symbol names referenced by `.extern_sym` calls.
    /// Entries must outlive any emitted `Mir` (typically static string literals such as `"__addtf3"`).
    extern_syms: std.ArrayListUnmanaged([:0]const u8) = .empty,
    call_stack_bytes: u32 = 0,
    call_stack_align: u16 = 16,
    blocks: std.ArrayListUnmanaged(Block) = .empty,
    insts: std.ArrayListUnmanaged(Inst) = .empty,
    /// Flat u32 pool holding jump/call/ret `InstId` slices, `BrIfPayload`, and `br_table` tables.
    extra: std.ArrayListUnmanaged(u32) = .empty,

    pub fn init(name: []const u8, target: TargetConfig) Func {
        assert(target.ptr_bits == 32 or target.ptr_bits == 64);
        return .{
            .name = name,
            .target = target,
        };
    }

    pub fn deinit(self: *Func, gpa: Allocator) void {
        self.ret_types.deinit(gpa);
        self.slots.deinit(gpa);
        self.gpu_shared_slots.deinit(gpa);
        self.uavs.deinit(gpa);
        self.lazy_syms.deinit(gpa);
        self.extern_syms.deinit(gpa);
        for (self.blocks.items) |*blk| blk.deinit(gpa);
        self.blocks.deinit(gpa);
        self.insts.deinit(gpa);
        self.extra.deinit(gpa);
    }

    pub fn instPtr(self: *Func, id: InstId) *Inst {
        return &self.insts.items[id.index()];
    }

    pub fn instConst(self: *const Func, id: InstId) *const Inst {
        return &self.insts.items[id.index()];
    }

    pub fn blockPtr(self: *Func, id: BlockId) *Block {
        return &self.blocks.items[id.index()];
    }

    pub fn blockConst(self: *const Func, id: BlockId) *const Block {
        return &self.blocks.items[id.index()];
    }

    pub fn addRetType(self: *Func, gpa: Allocator, ty: ScalarType) Allocator.Error!void {
        assert(ty != .void);
        try self.ret_types.append(gpa, ty);
    }

    pub fn addSlot(self: *Func, gpa: Allocator, slot: StackSlot) Allocator.Error!SlotId {
        assert(slot.alignment > 0);
        assert(std.math.isPowerOfTwo(slot.alignment));
        const id = SlotId.fromIndex(@intCast(self.slots.items.len));
        try self.slots.append(gpa, slot);
        return id;
    }

    /// Declares a typed workgroup-shared memory array slot and returns its dense `SlotId`.
    pub fn addGpuSharedSlot(self: *Func, gpa: Allocator, slot: GpuSharedSlot) Allocator.Error!SlotId {
        assert(slot.len > 0);
        assert(slot.elem_ty != .void);
        assert(slot.alignment > 0 and std.math.isPowerOfTwo(slot.alignment));
        const id = SlotId.fromIndex(@intCast(self.gpu_shared_slots.items.len));
        try self.gpu_shared_slots.append(gpa, slot);
        return id;
    }

    pub fn addUav(self: *Func, gpa: Allocator, val: u32, orig_ty: u32) Allocator.Error!u32 {
        for (self.uavs.items, 0..) |u, idx| {
            if (u.val == val and u.orig_ty == orig_ty) return @intCast(idx);
        }
        const id: u32 = @intCast(self.uavs.items.len);
        try self.uavs.append(gpa, .{ .val = val, .orig_ty = orig_ty });
        return id;
    }

    pub fn addLazySym(self: *Func, gpa: Allocator, kind: u8, ty: u32) Allocator.Error!u32 {
        for (self.lazy_syms.items, 0..) |ls, idx| {
            if (ls.kind == kind and ls.ty == ty) return @intCast(idx);
        }
        const id: u32 = @intCast(self.lazy_syms.items.len);
        try self.lazy_syms.append(gpa, .{ .kind = kind, .ty = ty });
        return id;
    }

    /// Interns a static/caller-owned null-terminated external symbol name (e.g. a `compiler_rt`
    /// builtin like `"__addtf3"`) and returns its dense index for `.extern_sym` references.
    pub fn addExternSym(self: *Func, gpa: Allocator, name: [:0]const u8) Allocator.Error!u32 {
        for (self.extern_syms.items, 0..) |existing, idx| {
            if (std.mem.eql(u8, existing, name)) return @intCast(idx);
        }
        const id: u32 = @intCast(self.extern_syms.items.len);
        try self.extern_syms.append(gpa, name);
        return id;
    }

    pub fn addBlock(self: *Func, gpa: Allocator) Allocator.Error!BlockId {
        const id = BlockId.fromIndex(@intCast(self.blocks.items.len));
        try self.blocks.append(gpa, .{});
        return id;
    }

    pub fn addBlockParam(self: *Func, gpa: Allocator, bb: BlockId, ty: ScalarType) Allocator.Error!InstId {
        assert(ty != .void);
        const param_idx: u32 = @intCast(self.blocks.items[bb.index()].params.items.len);
        const id = InstId.fromIndex(@intCast(self.insts.items.len));
        try self.insts.append(gpa, .{
            .op = .block_param,
            .ty = ty,
            .block = bb,
            .data = .{ .param_index = param_idx },
        });
        try self.blocks.items[bb.index()].params.append(gpa, id);
        return id;
    }

    pub fn appendInst(
        self: *Func,
        gpa: Allocator,
        bb: BlockId,
        op: Opcode,
        ty: ScalarType,
        data: InstData,
    ) Allocator.Error!InstId {
        assert(op != .block_param);
        const id = InstId.fromIndex(@intCast(self.insts.items.len));
        try self.insts.append(gpa, .{
            .op = op,
            .ty = ty,
            .block = bb,
            .data = data,
        });
        try self.blocks.items[bb.index()].insts.append(gpa, id);
        return id;
    }

    pub fn addInstList(self: *Func, gpa: Allocator, ids: []const InstId) Allocator.Error!ExtraRange {
        if (ids.len == 0) return .empty;
        const start: u32 = @intCast(self.extra.items.len);
        try self.extra.ensureUnusedCapacity(gpa, ids.len);
        for (ids) |id| {
            self.extra.appendAssumeCapacity(@backingInt(id));
        }
        return .{ .start = start, .len = @intCast(ids.len) };
    }

    pub fn extraInsts(self: *const Func, range: ExtraRange) []const InstId {
        if (range.len == 0) return &.{};
        return @ptrCast(self.extra.items[range.start..][0..range.len]);
    }

    pub fn extraInstsMut(self: *Func, range: ExtraRange) []InstId {
        if (range.len == 0) return &.{};
        return @ptrCast(self.extra.items[range.start..][0..range.len]);
    }

    pub fn addBrIf(
        self: *Func,
        gpa: Allocator,
        bb: BlockId,
        cond: InstId,
        then_bb: BlockId,
        then_args: []const InstId,
        else_bb: BlockId,
        else_args: []const InstId,
    ) Allocator.Error!InstId {
        const then_range = try self.addInstList(gpa, then_args);
        const else_range = try self.addInstList(gpa, else_args);
        const payload: u32 = @intCast(self.extra.items.len);
        try self.extra.appendSlice(gpa, &.{
            @backingInt(then_bb),
            then_range.start,
            then_range.len,
            @backingInt(else_bb),
            else_range.start,
            else_range.len,
        });
        return self.appendInst(gpa, bb, .br_if, .void, .{ .br_if = .{
            .cond = cond,
            .payload = payload,
        } });
    }

    pub fn getBrIf(self: *const Func, payload: u32) BrIfPayload {
        const s = self.extra.items[payload..][0..6];
        return .{
            .then_bb = @fromBackingInt(s[0]),
            .then_args = .{ .start = s[1], .len = s[2] },
            .else_bb = @fromBackingInt(s[3]),
            .else_args = .{ .start = s[4], .len = s[5] },
        };
    }

    pub const SwitchCaseInput = struct {
        lo: u64,
        hi: u64,
        target: BlockId,
        args: []const InstId = &.{},
    };

    pub const BrTableView = struct {
        default_bb: BlockId,
        default_args: ExtraRange,
        case_count: u32,
        cases_base: u32,

        pub fn caseAt(self: BrTableView, func: *const Func, idx: u32) SwitchCase {
            assert(idx < self.case_count);
            const off = self.cases_base + idx * 7;
            const s = func.extra.items[off..][0..7];
            return .{
                .lo = @as(u64, s[0]) | (@as(u64, s[1]) << 32),
                .hi = @as(u64, s[2]) | (@as(u64, s[3]) << 32),
                .target = @fromBackingInt(s[4]),
                .args = .{ .start = s[5], .len = s[6] },
            };
        }
    };

    pub fn addBrTable(
        self: *Func,
        gpa: Allocator,
        bb: BlockId,
        val: InstId,
        default_bb: BlockId,
        default_args: []const InstId,
        cases: []const SwitchCaseInput,
    ) Allocator.Error!InstId {
        const def_range = try self.addInstList(gpa, default_args);
        const case_ranges = try gpa.alloc(ExtraRange, cases.len);
        defer gpa.free(case_ranges);
        for (cases, 0..) |c, i| {
            case_ranges[i] = try self.addInstList(gpa, c.args);
        }
        const payload: u32 = @intCast(self.extra.items.len);
        try self.extra.ensureUnusedCapacity(gpa, 4 + cases.len * 7);
        self.extra.appendSliceAssumeCapacity(&.{
            @backingInt(default_bb),
            def_range.start,
            def_range.len,
            @intCast(cases.len),
        });
        for (cases, case_ranges) |c, cr| {
            self.extra.appendSliceAssumeCapacity(&.{
                @truncate(c.lo),
                @truncate(c.lo >> 32),
                @truncate(c.hi),
                @truncate(c.hi >> 32),
                @backingInt(c.target),
                cr.start,
                cr.len,
            });
        }
        return self.appendInst(gpa, bb, .br_table, .void, .{ .br_table = .{
            .val = val,
            .payload = payload,
        } });
    }

    pub fn getBrTable(self: *const Func, payload: u32) BrTableView {
        const s = self.extra.items[payload..][0..4];
        return .{
            .default_bb = @fromBackingInt(s[0]),
            .default_args = .{ .start = s[1], .len = s[2] },
            .case_count = s[3],
            .cases_base = payload + 4,
        };
    }

    pub fn addJmp(self: *Func, gpa: Allocator, bb: BlockId, target: BlockId, args: []const InstId) Allocator.Error!InstId {
        const range = try self.addInstList(gpa, args);
        return self.appendInst(gpa, bb, .jmp, .void, .{ .jmp = .{ .target = target, .args = range } });
    }

    pub fn addRet(self: *Func, gpa: Allocator, bb: BlockId, vals: []const InstId) Allocator.Error!InstId {
        const range = try self.addInstList(gpa, vals);
        return self.appendInst(gpa, bb, .ret, .void, .{ .ret = .{ .vals = range } });
    }

    pub fn addCall(
        self: *Func,
        gpa: Allocator,
        bb: BlockId,
        ty: ScalarType,
        sym_kind: SymKind,
        sym_id: u32,
        cc: u8,
        args: []const InstId,
    ) Allocator.Error!InstId {
        const range = try self.addInstList(gpa, args);
        return self.appendInst(gpa, bb, .call, ty, .{ .call = .{
            .sym_kind = sym_kind,
            .sym_id = sym_id,
            .args = range,
            .cc = cc,
        } });
    }

    pub fn addIconst(self: *Func, gpa: Allocator, bb: BlockId, ty: ScalarType, val: u64) Allocator.Error!InstId {
        assert(ty.isInt());
        return self.appendInst(gpa, bb, .iconst, ty, .{ .imm64 = val });
    }

    pub fn addFconst(self: *Func, gpa: Allocator, bb: BlockId, ty: ScalarType, bits: u64) Allocator.Error!InstId {
        assert(ty.isFloat());
        return self.appendInst(gpa, bb, .fconst, ty, .{ .imm64 = bits });
    }

    /// Low/high `i64` SSA halves representing a 96- or 128-bit integer value.
    pub const PairVal = struct { lo: InstId, hi: InstId };

    /// Emits scalar `div_floor`, `div_ceil`, `mod`, `div_trunc`, or `rem` for integer type `sty`.
    ///
    /// Why: Core SSA IR only provides truncating `div_{u,s}` and `rem_{u,s}`. Expanding floored,
    /// ceiled, and Euclidean-like `mod` here keeps backends minimal while preserving exact trap
    /// semantics on `b == 0` and signed `MIN_INT / -1` (via `div_s` / `rem_s`).
    ///
    /// Overflow safety: When adjusting `q` by `±1`, `r != 0` guarantees `|b| >= 2`, so `q` is
    /// strictly inside `(MIN_INT, MAX_INT)` and never overflows. For signed `mod`, `r` and `b`
    /// have opposite signs with `0 < |r| < |b|`, so `r + b` lies strictly between `0` and `b`.
    pub fn emitScalarDivMod(
        self: *Func,
        gpa: Allocator,
        bb: BlockId,
        sty: ScalarType,
        signed: bool,
        kind: DivModKind,
        a: InstId,
        b: InstId,
    ) Allocator.Error!InstId {
        assert(sty.isInt());
        if (!signed) {
            return switch (kind) {
                .trunc, .floor => self.appendInst(gpa, bb, .div_u, sty, .{ .bin = .{ .a = a, .b = b } }),
                .rem, .mod => self.appendInst(gpa, bb, .rem_u, sty, .{ .bin = .{ .a = a, .b = b } }),
                .ceil => blk: {
                    const q = try self.appendInst(gpa, bb, .div_u, sty, .{ .bin = .{ .a = a, .b = b } });
                    const r = try self.appendInst(gpa, bb, .rem_u, sty, .{ .bin = .{ .a = a, .b = b } });
                    const zero = try self.addIconst(gpa, bb, sty, 0);
                    const one = try self.addIconst(gpa, bb, sty, 1);
                    const r_nz = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = r, .b = zero } });
                    const q_plus_1 = try self.appendInst(gpa, bb, .add, sty, .{ .bin = .{ .a = q, .b = one } });
                    break :blk try self.appendInst(gpa, bb, .select, sty, .{ .select = .{ .cond = r_nz, .t = q_plus_1, .f = q } });
                },
            };
        }
        return switch (kind) {
            .trunc => self.appendInst(gpa, bb, .div_s, sty, .{ .bin = .{ .a = a, .b = b } }),
            .rem => self.appendInst(gpa, bb, .rem_s, sty, .{ .bin = .{ .a = a, .b = b } }),
            .floor => blk: {
                const q = try self.appendInst(gpa, bb, .div_s, sty, .{ .bin = .{ .a = a, .b = b } });
                const r = try self.appendInst(gpa, bb, .rem_s, sty, .{ .bin = .{ .a = a, .b = b } });
                const zero = try self.addIconst(gpa, bb, sty, 0);
                const one = try self.addIconst(gpa, bb, sty, 1);
                const r_nz = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = r, .b = zero } });
                const x = try self.appendInst(gpa, bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
                const diff_sign = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = x, .b = zero } });
                const adj = try self.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = r_nz, .b = diff_sign } });
                const q_minus_1 = try self.appendInst(gpa, bb, .sub, sty, .{ .bin = .{ .a = q, .b = one } });
                break :blk try self.appendInst(gpa, bb, .select, sty, .{ .select = .{ .cond = adj, .t = q_minus_1, .f = q } });
            },
            .ceil => blk: {
                const q = try self.appendInst(gpa, bb, .div_s, sty, .{ .bin = .{ .a = a, .b = b } });
                const r = try self.appendInst(gpa, bb, .rem_s, sty, .{ .bin = .{ .a = a, .b = b } });
                const zero = try self.addIconst(gpa, bb, sty, 0);
                const one = try self.addIconst(gpa, bb, sty, 1);
                const r_nz = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = r, .b = zero } });
                const x = try self.appendInst(gpa, bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
                const same_sign = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .sge, .a = x, .b = zero } });
                const adj = try self.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = r_nz, .b = same_sign } });
                const q_plus_1 = try self.appendInst(gpa, bb, .add, sty, .{ .bin = .{ .a = q, .b = one } });
                break :blk try self.appendInst(gpa, bb, .select, sty, .{ .select = .{ .cond = adj, .t = q_plus_1, .f = q } });
            },
            .mod => blk: {
                const r = try self.appendInst(gpa, bb, .rem_s, sty, .{ .bin = .{ .a = a, .b = b } });
                const zero = try self.addIconst(gpa, bb, sty, 0);
                const r_nz = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = r, .b = zero } });
                const x = try self.appendInst(gpa, bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
                const diff_sign = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = x, .b = zero } });
                const adj = try self.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = r_nz, .b = diff_sign } });
                const r_plus_b = try self.appendInst(gpa, bb, .add, sty, .{ .bin = .{ .a = r, .b = b } });
                break :blk try self.appendInst(gpa, bb, .select, sty, .{ .select = .{ .cond = adj, .t = r_plus_b, .f = r } });
            },
        };
    }

    /// Emits branchless 96/128-bit integer division or remainder by a positive `u32` constant `d`.
    ///
    /// Why: `Io.Threaded.timestampToPosix` and `Io.Threaded.sleepNanosleep` divide `i96`
    /// nanoseconds by `std.time.ns_per_s` (`1_000_000_000`) using `@divFloor` and `@mod`.
    /// Because `d <= maxInt(u32)`, every intermediate remainder `r < d < 2^32`, so
    /// `(r << 32) | half` never overflows `u64`. That yields an exact, loop-free, target-
    /// independent lowering using three 64-bit `div_u`/`rem_u` pairs with zero libcalls.
    ///
    /// Signed negative inputs are negated in two's complement into unsigned magnitude (which
    /// handles `MIN_I96`/`MIN_I128` without overflow). For `floor` with `a < 0` and `rem != 0`,
    /// `-(q + 1)` is emitted as `~q`. For 96-bit results, `hi` is canonicalized back to 32 bits.
    pub fn emitPairDivModConstU32(
        self: *Func,
        gpa: Allocator,
        bb: BlockId,
        a_lo: InstId,
        a_hi: InstId,
        bits: u16,
        signed: bool,
        kind: DivModKind,
        d: u32,
    ) Allocator.Error!PairVal {
        assert(bits == 96 or bits == 128);
        assert(d >= 1);

        const zero = try self.addIconst(gpa, bb, .i64, 0);
        if (d == 1) {
            return switch (kind) {
                .trunc, .floor, .ceil => .{ .lo = a_lo, .hi = a_hi },
                .rem, .mod => .{ .lo = zero, .hi = zero },
            };
        }

        const is_neg: ?InstId, const abs_lo: InstId, const abs_hi: InstId = if (!signed)
            .{ null, a_lo, a_hi }
        else blk: {
            const neg = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a_hi, .b = zero } });
            const neg_lo = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = zero, .b = a_lo } });
            const borrow = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_lo, .b = zero } });
            const borrow_64 = try self.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = borrow } });
            const neg_hi0 = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = zero, .b = a_hi } });
            const neg_hi = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = neg_hi0, .b = borrow_64 } });
            const alo = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg, .t = neg_lo, .f = a_lo } });
            const ahi = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg, .t = neg_hi, .f = a_hi } });
            break :blk .{ neg, alo, ahi };
        };

        const dc = try self.addIconst(gpa, bb, .i64, d);
        const c32 = try self.addIconst(gpa, bb, .i64, 32);
        const mask32 = try self.addIconst(gpa, bb, .i64, 0xFFFF_FFFF);

        const q_hi = try self.appendInst(gpa, bb, .div_u, .i64, .{ .bin = .{ .a = abs_hi, .b = dc } });
        const r_hi = try self.appendInst(gpa, bb, .rem_u, .i64, .{ .bin = .{ .a = abs_hi, .b = dc } });

        const lo_hi32 = try self.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = abs_lo, .b = c32 } });
        const r_hi_sh = try self.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = r_hi, .b = c32 } });
        const mid = try self.appendInst(gpa, bb, .bit_or, .i64, .{ .bin = .{ .a = r_hi_sh, .b = lo_hi32 } });
        const q_mid = try self.appendInst(gpa, bb, .div_u, .i64, .{ .bin = .{ .a = mid, .b = dc } });
        const r_mid = try self.appendInst(gpa, bb, .rem_u, .i64, .{ .bin = .{ .a = mid, .b = dc } });

        const lo_lo32 = try self.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = abs_lo, .b = mask32 } });
        const r_mid_sh = try self.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = r_mid, .b = c32 } });
        const low = try self.appendInst(gpa, bb, .bit_or, .i64, .{ .bin = .{ .a = r_mid_sh, .b = lo_lo32 } });
        const q_low = try self.appendInst(gpa, bb, .div_u, .i64, .{ .bin = .{ .a = low, .b = dc } });
        const rem_u = try self.appendInst(gpa, bb, .rem_u, .i64, .{ .bin = .{ .a = low, .b = dc } });

        const q_mid_sh = try self.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = q_mid, .b = c32 } });
        const q_lo = try self.appendInst(gpa, bb, .bit_or, .i64, .{ .bin = .{ .a = q_mid_sh, .b = q_low } });

        if (!signed) {
            return switch (kind) {
                .trunc, .floor => .{ .lo = q_lo, .hi = q_hi },
                .rem, .mod => .{ .lo = rem_u, .hi = zero },
                .ceil => blk: {
                    const r_nz = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = rem_u, .b = zero } });
                    const inc = try self.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = r_nz } });
                    const q2_lo = try self.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = q_lo, .b = inc } });
                    const carry = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = q2_lo, .b = q_lo } });
                    const carry_64 = try self.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = carry } });
                    const q2_hi = try self.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = q_hi, .b = carry_64 } });
                    const out_hi = if (bits == 96) try self.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = q2_hi, .b = mask32 } }) else q2_hi;
                    break :blk .{ .lo = q2_lo, .hi = out_hi };
                },
            };
        }

        const neg = is_neg.?;
        const r_nz = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = rem_u, .b = zero } });
        switch (kind) {
            .mod => {
                // With `d > 0`, `mod(a, d)` is always in `[0, d - 1]`, so `hi` is unconditionally 0.
                const do_adj = try self.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = neg, .b = r_nz } });
                const adj_r = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = dc, .b = rem_u } });
                const out_lo = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = do_adj, .t = adj_r, .f = rem_u } });
                return .{ .lo = out_lo, .hi = zero };
            },
            .rem => {
                const all_ones = try self.addIconst(gpa, bb, .i64, std.math.maxInt(u64));
                const neg_r = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = zero, .b = rem_u } });
                const out_lo = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg, .t = neg_r, .f = rem_u } });
                const neg_nz = try self.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = neg, .b = r_nz } });
                const out_hi = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg_nz, .t = all_ones, .f = zero } });
                return .{ .lo = out_lo, .hi = out_hi };
            },
            .trunc, .floor, .ceil => {
                const q_neg_lo = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = zero, .b = q_lo } });
                const q_borrow = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = q_lo, .b = zero } });
                const q_borrow_64 = try self.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = q_borrow } });
                const q_neg_hi0 = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = zero, .b = q_hi } });
                const q_neg_hi = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = q_neg_hi0, .b = q_borrow_64 } });

                const raw_lo: InstId, const raw_hi: InstId = switch (kind) {
                    .trunc => .{
                        try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg, .t = q_neg_lo, .f = q_lo } }),
                        try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg, .t = q_neg_hi, .f = q_hi } }),
                    },
                    .floor => blk: {
                        // In two's complement, `-(q + 1) == ~q`.
                        const all_ones = try self.addIconst(gpa, bb, .i64, std.math.maxInt(u64));
                        const not_q_lo = try self.appendInst(gpa, bb, .bit_xor, .i64, .{ .bin = .{ .a = q_lo, .b = all_ones } });
                        const not_q_hi = try self.appendInst(gpa, bb, .bit_xor, .i64, .{ .bin = .{ .a = q_hi, .b = all_ones } });
                        const n_lo = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = r_nz, .t = not_q_lo, .f = q_neg_lo } });
                        const n_hi = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = r_nz, .t = not_q_hi, .f = q_neg_hi } });
                        break :blk .{
                            try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg, .t = n_lo, .f = q_lo } }),
                            try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg, .t = n_hi, .f = q_hi } }),
                        };
                    },
                    .ceil => blk: {
                        const inc = try self.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = r_nz } });
                        const p_lo = try self.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = q_lo, .b = inc } });
                        const carry = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_lo, .b = q_lo } });
                        const carry_64 = try self.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = carry } });
                        const p_hi = try self.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = q_hi, .b = carry_64 } });
                        break :blk .{
                            try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg, .t = q_neg_lo, .f = p_lo } }),
                            try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg, .t = q_neg_hi, .f = p_hi } }),
                        };
                    },
                    else => unreachable,
                };
                const out_hi = if (bits == 96) blk: {
                    const sh = try self.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = raw_hi, .b = c32 } });
                    break :blk try self.appendInst(gpa, bb, .shr_s, .i64, .{ .bin = .{ .a = sh, .b = c32 } });
                } else raw_hi;
                return .{ .lo = raw_lo, .hi = out_hi };
            },
        }
    }

    /// Result of `emitPairSafeMul`: the wrapped 96-bit or 128-bit product `(lo, hi)`
    /// together with an `i1` overflow flag `ovf` that is true iff the true mathematical
    /// product does not fit in the signed/unsigned `bits`-wide integer type.
    pub const PairSafeMulResult = struct {
        lo: InstId,
        hi: InstId,
        ovf: InstId,
    };

    /// Emits branchless 96/128-bit overflow-checked multiplication into `(lo, hi, ovf)`.
    ///
    /// Why: `Io.Threaded.{nanosecondsFromPosix,timestampFromPosix,nowPosix,now}` and
    /// `Random.ChaCha.{init,refill,fill}` perform safety-checked `i96`/`u96`/`i128`/`u128`
    /// multiplication under `-OReleaseSafe`. Lowering directly to 64-bit `mul` and `mul_hi_u`
    /// avoids libcalls and lets `lowerSafeMul` emit a single `.trap` branch.
    ///
    /// How:
    /// - For unsigned inputs, computes the exact 128-bit product `(lo, hi)` plus `ovf128`
    ///   (true iff `a.hi != 0 && b.hi != 0`, either cross-term `mul_hi_u` is non-zero, or
    ///   accumulating `mid_hi + p1 + p2` carries). For `u96`, also checks `hi >u 0xFFFF_FFFF`
    ///   and masks `hi` to 32 bits so the result stays canonical.
    /// - For signed inputs, takes 128-bit two's-complement unsigned magnitudes (which handles
    ///   `MIN_I96`/`MIN_I128` without overflow), runs the exact unsigned product + `ovf128`,
    ///   and checks `mag <= 2^(bits-1) - 1` (or `mag == 2^(bits-1)` when `neg`). Negating the
    ///   magnitude when `neg` yields the exact canonicalized sign-extended `(lo, hi)` whenever
    ///   `ovf` is false (including `0 * MIN_INT -> 0` and `1 * MIN_INT -> MIN_INT`).
    pub fn emitPairSafeMul(
        self: *Func,
        gpa: Allocator,
        bb: BlockId,
        a_lo: InstId,
        a_hi: InstId,
        b_lo: InstId,
        b_hi: InstId,
        bits: u16,
        signed: bool,
    ) Allocator.Error!PairSafeMulResult {
        assert(bits == 96 or bits == 128);

        const zero = try self.addIconst(gpa, bb, .i64, 0);

        const a_neg: ?InstId, const b_neg: ?InstId, const ua_lo: InstId, const ua_hi: InstId, const ub_lo: InstId, const ub_hi: InstId = if (!signed)
            .{ null, null, a_lo, a_hi, b_lo, b_hi }
        else blk: {
            const an = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a_hi, .b = zero } });
            const an_lo = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = zero, .b = a_lo } });
            const a_borrow = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_lo, .b = zero } });
            const a_borrow64 = try self.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = a_borrow } });
            const an_hi0 = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = zero, .b = a_hi } });
            const an_hi = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = an_hi0, .b = a_borrow64 } });
            const alo = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = an, .t = an_lo, .f = a_lo } });
            const ahi = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = an, .t = an_hi, .f = a_hi } });

            const bn = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = b_hi, .b = zero } });
            const bn_lo = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = zero, .b = b_lo } });
            const b_borrow = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b_lo, .b = zero } });
            const b_borrow64 = try self.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = b_borrow } });
            const bn_hi0 = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = zero, .b = b_hi } });
            const bn_hi = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = bn_hi0, .b = b_borrow64 } });
            const blo = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = bn, .t = bn_lo, .f = b_lo } });
            const bhi = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = bn, .t = bn_hi, .f = b_hi } });

            break :blk .{ an, bn, alo, ahi, blo, bhi };
        };

        // Exact unsigned 128-bit product and overflow detection.
        const lo = try self.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = ua_lo, .b = ub_lo } });
        const mid_hi = try self.appendInst(gpa, bb, .mul_hi_u, .i64, .{ .bin = .{ .a = ua_lo, .b = ub_lo } });
        const p1 = try self.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = ua_lo, .b = ub_hi } });
        const p1_hi = try self.appendInst(gpa, bb, .mul_hi_u, .i64, .{ .bin = .{ .a = ua_lo, .b = ub_hi } });
        const p2 = try self.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = ua_hi, .b = ub_lo } });
        const p2_hi = try self.appendInst(gpa, bb, .mul_hi_u, .i64, .{ .bin = .{ .a = ua_hi, .b = ub_lo } });

        const hi1 = try self.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = mid_hi, .b = p1 } });
        const c1 = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = hi1, .b = mid_hi } });
        const hi = try self.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = hi1, .b = p2 } });
        const c2 = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = hi, .b = hi1 } });

        const a_hi_nz = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = ua_hi, .b = zero } });
        const b_hi_nz = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = ub_hi, .b = zero } });
        const both_hi_nz = try self.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = a_hi_nz, .b = b_hi_nz } });
        const p1_hi_nz = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p1_hi, .b = zero } });
        const p2_hi_nz = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p2_hi, .b = zero } });

        const ovf_a = try self.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = both_hi_nz, .b = p1_hi_nz } });
        const ovf_b = try self.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = p2_hi_nz, .b = c1 } });
        const ovf_c = try self.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = ovf_a, .b = ovf_b } });
        const ovf128 = try self.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = ovf_c, .b = c2 } });

        if (!signed) {
            if (bits == 128) {
                return .{ .lo = lo, .hi = hi, .ovf = ovf128 };
            }
            const mask32 = try self.addIconst(gpa, bb, .i64, 0xFFFF_FFFF);
            const hi_oob = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = hi, .b = mask32 } });
            const ovf96 = try self.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = ovf128, .b = hi_oob } });
            const res_hi = try self.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = mask32 } });
            return .{ .lo = lo, .hi = res_hi, .ovf = ovf96 };
        }

        const neg = try self.appendInst(gpa, bb, .bit_xor, .i1, .{ .bin = .{ .a = a_neg.?, .b = b_neg.? } });
        const sign_bit_hi_val: u64 = if (bits == 96) (@as(u64, 1) << 31) else (@as(u64, 1) << 63);
        const sign_bit_hi = try self.addIconst(gpa, bb, .i64, sign_bit_hi_val);

        const mag_hi_lt = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = hi, .b = sign_bit_hi } });
        const mag_hi_eq = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = hi, .b = sign_bit_hi } });
        const mag_lo_z = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = lo, .b = zero } });
        const is_min_mag = try self.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = mag_hi_eq, .b = mag_lo_z } });
        const is_min_signed = try self.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = neg, .b = is_min_mag } });
        const fits_mag = try self.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = mag_hi_lt, .b = is_min_signed } });
        const c_false = try self.addIconst(gpa, bb, .i1, 0);
        const mag_signed_ovf = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = fits_mag, .b = c_false } });
        const ovf = try self.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = ovf128, .b = mag_signed_ovf } });

        // Re-apply sign via two's complement negation; when `ovf` is false, `i96` results are
        // already properly sign-extended in bits `[32, 63]` of `res_hi`.
        const n_lo = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = zero, .b = lo } });
        const n_borrow = try self.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = lo, .b = zero } });
        const n_borrow64 = try self.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = n_borrow } });
        const n_hi0 = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = zero, .b = hi } });
        const n_hi = try self.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = n_hi0, .b = n_borrow64 } });

        const res_lo = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg, .t = n_lo, .f = lo } });
        const res_hi = try self.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = neg, .t = n_hi, .f = hi } });
        return .{ .lo = res_lo, .hi = res_hi, .ovf = ovf };
    }

    /// Calls `cb(ctx, operand_id)` for every SSA `InstId` operand read by `inst`.
    pub fn forEachOperand(
        self: *const Func,
        inst: *const Inst,
        ctx: anytype,
        comptime E: type,
        comptime cb: fn (@TypeOf(ctx), InstId) E!void,
    ) E!void {
        switch (inst.op) {
            .block_param,
            .iconst,
            .fconst,
            .vzero,
            .undef,
            .stack_addr,
            .sym_addr,
            .tls_addr,
            .arg_addr,
            .call_arg_addr,
            .ret_addr,
            .a64_isb,
            .gpu_builtin,
            .gpu_push_const,
            .gpu_shared_ptr,
            .gpu_barrier,
            .gpu_cp_async_ctl,
            .trap,
            .unreach,
            => {},
            .gpu_subgroup => try cb(ctx, inst.data.gpu_subgroup.a),
            .gpu_mma => {
                for (self.extraInsts(inst.data.gpu_mma.args)) |arg| {
                    try cb(ctx, arg);
                }
            },
            .gpu_mma_extract => try cb(ctx, inst.data.gpu_mma_extract.mma),
            .gpu_cp_async => {
                try cb(ctx, inst.data.gpu_cp_async.dst_shared);
                try cb(ctx, inst.data.gpu_cp_async.src_global);
            },
            .gpu_ldmatrix => try cb(ctx, inst.data.gpu_ldmatrix.ptr),
            .gpu_ldmatrix_extract => try cb(ctx, inst.data.gpu_ldmatrix_extract.tok),
            .gpu_atomic => {
                try cb(ctx, inst.data.gpu_atomic.ptr);
                try cb(ctx, inst.data.gpu_atomic.val);
            },
            .atomic_rmw => {
                try cb(ctx, inst.data.atomic_rmw.ptr);
                try cb(ctx, inst.data.atomic_rmw.val);
            },
            .atomic_cmpxchg => {
                try cb(ctx, inst.data.atomic_cmpxchg.ptr);
                try cb(ctx, inst.data.atomic_cmpxchg.expected);
                try cb(ctx, inst.data.atomic_cmpxchg.new_val);
            },
            .neg,
            .bit_not,
            .asm_barrier,
            .a64_xpaclri,
            .a64_capture_context,
            .a64_aesmc,
            .a64_aesimc,
            .clz,
            .ctz,
            .popcnt,
            .bswap,
            .bit_reverse,
            .vmovemask,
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
            => try cb(ctx, inst.data.un.a),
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
                try cb(ctx, inst.data.bin.a);
                try cb(ctx, inst.data.bin.b);
            },
            .icmp => {
                try cb(ctx, inst.data.icmp.a);
                try cb(ctx, inst.data.icmp.b);
            },
            .fcmp => {
                try cb(ctx, inst.data.fcmp.a);
                try cb(ctx, inst.data.fcmp.b);
            },
            .vsplat => try cb(ctx, inst.data.vsplat.a),
            .vbin => {
                try cb(ctx, inst.data.vbin.a);
                try cb(ctx, inst.data.vbin.b);
            },
            .vreduce => try cb(ctx, inst.data.vred.a),
            .vextract => try cb(ctx, inst.data.vextract.a),
            .vinsert => {
                try cb(ctx, inst.data.vinsert.vec);
                try cb(ctx, inst.data.vinsert.val);
            },
            .vload_ext => try cb(ctx, inst.data.vload_ext.ptr),
            .vfma => {
                try cb(ctx, inst.data.vfma.a);
                try cb(ctx, inst.data.vfma.b);
                try cb(ctx, inst.data.vfma.c);
            },
            .vcmp => {
                try cb(ctx, inst.data.vcmp.a);
                try cb(ctx, inst.data.vcmp.b);
            },
            .vselect => {
                try cb(ctx, inst.data.vselect.mask);
                try cb(ctx, inst.data.vselect.t);
                try cb(ctx, inst.data.vselect.f);
            },
            .vshufb => {
                try cb(ctx, inst.data.bin.a);
                try cb(ctx, inst.data.bin.b);
            },
            .vshift_imm => try cb(ctx, inst.data.vshift_imm.a),
            .select => {
                try cb(ctx, inst.data.select.cond);
                try cb(ctx, inst.data.select.t);
                try cb(ctx, inst.data.select.f);
            },
            .fma, .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
                try cb(ctx, inst.data.fma.a);
                try cb(ctx, inst.data.fma.b);
                try cb(ctx, inst.data.fma.c);
            },
            .load => try cb(ctx, inst.data.load.ptr),
            .store => {
                try cb(ctx, inst.data.store.ptr);
                try cb(ctx, inst.data.store.val);
            },
            .memcpy, .memmove, .memset => {
                try cb(ctx, inst.data.mem_op.dst);
                try cb(ctx, inst.data.mem_op.src_or_byte);
                try cb(ctx, inst.data.mem_op.len);
            },
            .call, .call_indirect => {
                for (self.extraInsts(inst.data.call.args)) |arg| try cb(ctx, arg);
            },
            .jmp => {
                for (self.extraInsts(inst.data.jmp.args)) |arg| try cb(ctx, arg);
            },
            .br_if => {
                try cb(ctx, inst.data.br_if.cond);
                const br = self.getBrIf(inst.data.br_if.payload);
                for (self.extraInsts(br.then_args)) |arg| try cb(ctx, arg);
                for (self.extraInsts(br.else_args)) |arg| try cb(ctx, arg);
            },
            .br_table => {
                try cb(ctx, inst.data.br_table.val);
                const view = self.getBrTable(inst.data.br_table.payload);
                for (self.extraInsts(view.default_args)) |arg| try cb(ctx, arg);
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(self, @intCast(ci));
                    for (self.extraInsts(c.args)) |arg| try cb(ctx, arg);
                }
            },
            .ret => {
                for (self.extraInsts(inst.data.ret.vals)) |v| try cb(ctx, v);
            },
        }
    }

    /// Calls `cb(ctx, target_bb, edge_args)` for every CFG successor edge of a block's terminator.
    pub fn forEachSuccEdge(
        self: *const Func,
        term: *const Inst,
        ctx: anytype,
        comptime E: type,
        comptime cb: fn (@TypeOf(ctx), BlockId, ExtraRange) E!void,
    ) E!void {
        switch (term.op) {
            .jmp => try cb(ctx, term.data.jmp.target, term.data.jmp.args),
            .br_if => {
                const br = self.getBrIf(term.data.br_if.payload);
                try cb(ctx, br.then_bb, br.then_args);
                try cb(ctx, br.else_bb, br.else_args);
            },
            .br_table => {
                const view = self.getBrTable(term.data.br_table.payload);
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(self, @intCast(ci));
                    try cb(ctx, c.target, c.args);
                }
                try cb(ctx, view.default_bb, view.default_args);
            },
            .ret, .trap, .unreach => {},
            else => unreachable,
        }
    }
};

/// Lowers a known small constant-length (`0 <= len <= 16`) byte-slice equality comparison
/// `mem.eqlBytes(p1[0..len], p2[0..len])` directly into branchless overlapping unaligned
/// scalar loads + `xor`/`or` + `icmp(.eq)`.
///
/// Why: Calling out-of-line `std.mem.eqlBytes` for small string-literal comparisons
/// (`startsWith`, `endsWith`, `HashMap`, `std.mem.eql`) costs ~28-30 ns/call, forces a stack
/// frame + callee-saved spills in callers, and blocks alias/LICM optimizations. Lowering
/// `0..16B` directly in SSA eliminates the call completely and, when either side is a known
/// rodata literal (`lhs_const_bytes` / `rhs_const_bytes`), folds its bytes directly into
/// integer immediates (zero rodata loads and zero register pressure for the literal pointer).
///
/// How:
/// - `len == 0`: returns `iconst(.i1, 1)` with zero memory accesses.
/// - `len in {1, 2, 4, 8}`: single unaligned `i8`/`i16`/`i32`/`i64` load per runtime side + `icmp(.eq)`.
/// - `len == 3`: two overlapping `i16` loads at offsets `0` and `1` + `xor`/`or` + `icmp(.eq, 0)`.
/// - `len in 5..7`: two overlapping `i32` loads at offsets `0` and `len - 4` + `xor`/`or` + `icmp(.eq, 0)`.
/// - `len in 9..16`: two overlapping `i64` loads at offsets `0` and `len - 8` + `xor`/`or` + `icmp(.eq, 0)`.
pub fn emitConstEqlBytes(
    func: *Func,
    gpa: Allocator,
    bb: BlockId,
    p1: InstId,
    p2: InstId,
    len: u64,
    lhs_const_bytes: ?[]const u8,
    rhs_const_bytes: ?[]const u8,
) Allocator.Error!InstId {
    assert(len <= 16);
    if (len == 0) {
        return func.addIconst(gpa, bb, .i1, 1);
    }
    if (lhs_const_bytes) |lb| {
        if (rhs_const_bytes) |rb| {
            const eq = std.mem.eql(u8, lb[0..@intCast(len)], rb[0..@intCast(len)]);
            return func.addIconst(gpa, bb, .i1, @intFromBool(eq));
        }
    }

    const endian = func.target.endian;
    const unaligned = MemFlags.fromAlign(1);

    const loadChunk = struct {
        fn call(
            f: *Func,
            alloc: Allocator,
            blk: BlockId,
            ptr: InstId,
            off: u32,
            ty: ScalarType,
            bytes_opt: ?[]const u8,
            end: std.builtin.Endian,
            flags: MemFlags,
        ) Allocator.Error!InstId {
            if (bytes_opt) |bytes| {
                const imm: u64 = switch (ty) {
                    .i8 => bytes[off],
                    .i16 => std.mem.readInt(u16, bytes[off..][0..2], end),
                    .i32 => std.mem.readInt(u32, bytes[off..][0..4], end),
                    .i64 => std.mem.readInt(u64, bytes[off..][0..8], end),
                    else => unreachable,
                };
                return f.addIconst(alloc, blk, ty, imm);
            }
            return f.appendInst(alloc, blk, .load, ty, .{
                .load = .{ .ptr = ptr, .off = @intCast(off), .flags = flags },
            });
        }
    }.call;

    // Single-chunk exact widths: 1, 2, 4, 8 -> direct `icmp(.eq, a, b)`.
    if (len == 1 or len == 2 or len == 4 or len == 8) {
        const ty: ScalarType = switch (len) {
            1 => .i8,
            2 => .i16,
            4 => .i32,
            8 => .i64,
            else => unreachable,
        };
        const a = try loadChunk(func, gpa, bb, p1, 0, ty, lhs_const_bytes, endian, unaligned);
        const b = try loadChunk(func, gpa, bb, p2, 0, ty, rhs_const_bytes, endian, unaligned);
        return func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a, .b = b } });
    }

    // Two overlapping chunks covering [0..width) and [len-width..len).
    const chunk_ty: ScalarType = if (len == 3) .i16 else if (len <= 7) .i32 else .i64;
    const width: u32 = if (len == 3) 2 else if (len <= 7) 4 else 8;
    const hi_off: u32 = @as(u32, @intCast(len)) - width;

    const a0 = try loadChunk(func, gpa, bb, p1, 0, chunk_ty, lhs_const_bytes, endian, unaligned);
    const b0 = try loadChunk(func, gpa, bb, p2, 0, chunk_ty, rhs_const_bytes, endian, unaligned);
    const d0 = try func.appendInst(gpa, bb, .bit_xor, chunk_ty, .{ .bin = .{ .a = a0, .b = b0 } });

    const a1 = try loadChunk(func, gpa, bb, p1, hi_off, chunk_ty, lhs_const_bytes, endian, unaligned);
    const b1 = try loadChunk(func, gpa, bb, p2, hi_off, chunk_ty, rhs_const_bytes, endian, unaligned);
    const d1 = try func.appendInst(gpa, bb, .bit_xor, chunk_ty, .{ .bin = .{ .a = a1, .b = b1 } });

    const diff = try func.appendInst(gpa, bb, .bit_or, chunk_ty, .{ .bin = .{ .a = d0, .b = d1 } });
    const zero = try func.addIconst(gpa, bb, chunk_ty, 0);
    return func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = diff, .b = zero } });
}

/// One non-overlapping scalar leaf field extracted by flattening a small aggregate for typed copy.
///
/// Why: Copying structs field-by-field at exact scalar widths (rather than chunked 8/16/32B
/// `emitCopyBytes` loads/stores) eliminates x86_64 store-to-load forwarding (STLF) stalls across
/// mixed field widths (e.g. `Token { tag: i8, loc: { start: usize, end: usize } }`) and allows
/// SROA + `mem2reg` to promote temporary aggregate stack slots completely into SSA registers.
pub const CopyLeaf = struct {
    off: u32,
    size: u8, // strictly in {1, 2, 4, 8}
    sty: ScalarType,
};

/// Returns true iff any two leaves in `leaves` overlap in byte range `[off, off + size)`.
/// Uses a bounded pairwise check (input length is `<= 16`) with zero heap allocation.
pub fn leavesHaveOverlap(leaves: []const CopyLeaf) bool {
    for (leaves, 0..) |a, i| {
        const a_end: u64 = @as(u64, a.off) + a.size;
        for (leaves[i + 1 ..]) |b| {
            const b_end: u64 = @as(u64, b.off) + b.size;
            if (@as(u64, a.off) < b_end and @as(u64, b.off) < a_end) return true;
        }
    }
    return false;
}

/// Returns true iff `leaves` do not cover every byte in `[0, total_size)`.
/// Used to keep `.extern` struct copies bit-exact (e.g. when passed to C `memcmp`/hashing)
/// by rejecting field-only scalarization whenever padding bytes exist.
pub fn leavesHavePadding(leaves: []const CopyLeaf, total_size: u64) bool {
    if (leavesHaveOverlap(leaves)) return true;
    var covered: u64 = 0;
    for (leaves) |l| {
        const end: u64 = @as(u64, l.off) + l.size;
        if (end > total_size) return true;
        covered += l.size;
    }
    return covered != total_size;
}

/// Returns true iff `dst_ptr` and `src_ptr` are provably disjoint memory regions.
///
/// Sound cases:
/// - Two distinct local stack slots (`stack_addr` with `slot_a != slot_b`), or
/// - One local `stack_addr` slot and the function's hidden `sret_ptr` parameter (a callee's
///   private stack frame can never alias a caller-allocated return buffer).
/// Conservative (`false`) for all other pointer pairs so callers fall back to load-all-then-
/// store-all ordering.
pub fn isProvablyNoAlias(func: *const Func, dst_ptr: InstId, src_ptr: InstId, sret_ptr: InstId) bool {
    if (dst_ptr == src_ptr) return false;
    const di = func.instConst(dst_ptr);
    const si = func.instConst(src_ptr);
    if (di.op == .stack_addr and si.op == .stack_addr) {
        return di.data.slot_off.slot != si.data.slot_off.slot;
    }
    if (sret_ptr != .none) {
        if (dst_ptr == sret_ptr and si.op == .stack_addr) return true;
        if (src_ptr == sret_ptr and di.op == .stack_addr) return true;
    }
    return false;
}

/// Emits typed scalar loads/stores for `leaves` (up to 16 leaves, non-overlapping).
///
/// Alias safety & register pressure:
/// - Non-volatile self-copy (`dst_ptr == src_ptr`) emits 0 instructions.
/// - When `isProvablyNoAlias` holds (e.g. distinct local slots or `sret` vs local slot),
///   interleaves `load`/`store` per leaf (peak live register pressure = 1).
/// - Otherwise (pointers may overlap), loads ALL leaves into SSA temporaries before issuing
///   ANY store, matching `memmove` semantics even when `src` and `dst` overlap partially.
pub fn emitCopyLeaves(
    func: *Func,
    gpa: Allocator,
    bb: BlockId,
    dst_ptr: InstId,
    src_ptr: InstId,
    leaves: []const CopyLeaf,
    dst_flags: MemFlags,
    src_flags: MemFlags,
    sret_ptr: InstId,
) Allocator.Error!void {
    assert(leaves.len <= 16);
    if (leaves.len == 0) return;
    const is_vol = dst_flags.is_volatile or src_flags.is_volatile;
    if (!is_vol and dst_ptr == src_ptr) return;

    const no_alias = isProvablyNoAlias(func, dst_ptr, src_ptr, sret_ptr);
    if (no_alias) {
        for (leaves) |l| {
            const off_i32: i32 = @intCast(l.off);
            const v = try func.appendInst(gpa, bb, .load, l.sty, .{
                .load = .{ .ptr = src_ptr, .off = off_i32, .flags = subMemFlags(src_flags, l.off) },
            });
            _ = try func.appendInst(gpa, bb, .store, .void, .{
                .store = .{ .ptr = dst_ptr, .val = v, .off = off_i32, .flags = subMemFlags(dst_flags, l.off) },
            });
        }
        return;
    }

    var loaded: [16]InstId = undefined;
    for (leaves, 0..) |l, i| {
        loaded[i] = try func.appendInst(gpa, bb, .load, l.sty, .{
            .load = .{ .ptr = src_ptr, .off = @intCast(l.off), .flags = subMemFlags(src_flags, l.off) },
        });
    }
    for (leaves, 0..) |l, i| {
        _ = try func.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = dst_ptr, .val = loaded[i], .off = @intCast(l.off), .flags = subMemFlags(dst_flags, l.off) },
        });
    }
}

fn subMemFlags(base: MemFlags, off: u64) MemFlags {
    const al = base.alignment();
    if (al <= 1 or off == 0) return base;
    const new_al = std.math.gcd(al, off);
    return .{
        .is_volatile = base.is_volatile,
        .is_atomic = base.is_atomic,
        .align_log2 = @intCast(@ctz(new_al)),
        .addr_space = base.addr_space,
    };
}
