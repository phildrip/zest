//! Pure-Zig, zero-LLVM, zero-Mesa, zero-ROCm `ZestSSA -> AMDGCN (gfx90c)` backend.
//!
//! Why: Compiles target-independent `ZestSSA` compute kernels directly into native
//! GCN5/Vega (`gfx90c`) 32-bit/64-bit machine words wrapped in a minimal, bounds-clean
//! ELF64 `.hsaco` container loadable straight by `std.zest.gpu.kfd.KfdDevice.loadHsaco`,
//! eliminating LLVM, Mesa/RADV, and ROCm from the GPU compile path.
//!
//! How:
//! 1. Validates options, supported opcodes/types, CFG reducibility, and static 3-point
//!    uniformity (`gpu_uniformity.analyzeWithPostDom` + `check`).
//! 2. Builds a structured emission plan (`If` diamonds, early-return branches, and
//!    single-exit natural loops via `cfg.Cfg` and reverse post-dominators `ipdom`),
//!    guaranteeing every block emits once in dominating order with explicit `exec`
//!    save/restore semantics.
//! 3. Runs CFG-exact backward liveness (`live_in`/`live_out` bitsets) mapped onto the
//!    planned emission order, followed by Poletto-Sarkar linear-scan register allocation
//!    over SGPRs (`s5..s101`, even-aligned pairs for 64-bit/masks) and VGPRs
//!    (`v1..v255`, even-aligned pairs for 64-bit values).
//! 4. Emits native `gfx90c` instructions using `pub const enc` (SOPP, SOP1, SOP2, SOPC,
//!    SMEM, VOP1, VOP2, VOP2-DPP, VOP3A/B, VOPC-e64, FLAT_GLOBAL) with per-register
//!    `s_waitcnt` hazard tracking, constant-bus enforcement, `s_nop` scheduling for
//!    GCN5 non-interlocked VALU->DPP and VALU->`v_readlane_b32` hazards, zero-LDS
//!    Wave64 DPP `gpu_subgroup(.fadd)`, and cycle-safe parallel copies for block params.
//! 5. Wraps the 64-byte `amdhsa` kernel descriptor (`vaddr = 0x100`) and `.text`
//!    (`vaddr = 0x200`, `kernel_code_entry_byte_offset = 256`) into an ELF64 `ET_DYN`
//!    `EM_AMDGPU` `.hsaco` image (`PHDR`s aligned modulo `0x1000`, `.symtab`, `.strtab`,
//!    `.shstrtab`).
//!
//! ABI (matching `saxpy.s` verified live on `gfx90c`):
//! - `s[0:1]`: `dispatch_ptr` (`enable_sgpr_dispatch_ptr = 1`)
//! - `s[2:3]`: `kernarg_segment_ptr` (`enable_sgpr_kernarg_segment_ptr = 1`)
//! - `s4`:     `workgroup_id_x` (`enable_sgpr_workgroup_id_x = 1`)
//! - `v0`:     `workitem_id_x` (`system_vgpr_workitem_id = 0`)
//! - `user_sgpr_count = 4`, `reserve_vcc = 1`, `ieee_mode = 1`, `dx10_clamp = 1`,
//!   `float_denorm_mode_32 = 3`, `float_denorm_mode_16_64 = 3`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const gpu_uniformity = @import("../../gpu_uniformity.zig");
const gpu_cfg_norm = @import("../../gpu_cfg_norm.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;
const LoopId = cfg_mod.LoopId;
const Uniformity = gpu_uniformity.Uniformity;

/// Errors returned when lowering a ZestSSA function to AMDGCN (`gfx90c`) `.hsaco`.
pub const EmitError = error{
    Unsupported,
    InvalidPushConstantOffset,
    OutOfRegisters,
} || gpu_uniformity.UniformityError;

/// Target ABI and compilation options for AMDGCN `gfx90c` `.hsaco` emission.
pub const EmitOptions = struct {
    /// Workgroup dimensions (`x, y, z`) dispatched with this kernel.
    workgroup_size: [3]u32,
    /// Size in bytes of the `kernarg` root block backing `gpu_push_const`.
    push_const_size: u32,
    /// Bare UTF-8 kernel entry symbol name (`.kd` descriptor is exported as `<entry_name>.kd`).
    entry_name: []const u8 = "main",
    /// Enables static 3-point uniformity verification before code emission.
    check_uniformity: bool = true,
    /// Optional diagnostic output receiving a static reason string on failure.
    why_out: ?*?[]const u8 = null,
    /// Injects zero-sync Wave64 hardware tracing (`s_memrealtime` + `HW_REG_HW_ID`)
    /// writing a 32-byte `WaveRecord` per wave via a 24-byte trailing kernarg trailer
    /// located at `alignForward(push_const_size, 8)`.
    trace_waves: bool = false,
};

/// Size of the trailing kernarg descriptor appended when `EmitOptions.trace_waves = true`.
///
/// Layout relative to `trace_off = alignForward(push_const_size, 8)`:
/// `[+0] trace_ptr: u64`, `[+8] base_slot: u32`, `[+12] dispatch_id: u32`,
/// `[+16] grid_x: u32`, `[+20] waves_per_wg: u32`.
pub const trace_trailer_bytes: u32 = 24;

/// Compiled ELF64 `.hsaco` container paired with static register/LDS telemetry.
pub const EmitResult = struct {
    /// Owned ELF64 `.hsaco` binary ready for `KfdDevice.loadHsaco`.
    hsaco: []u8,
    /// Total hardware VGPRs allocated (including `v0` and scratch VGPRs).
    vgpr_count: u32,
    /// Total general SGPRs allocated (including `s0..s4`, scratch, and `saved_exec` pairs).
    sgpr_count: u32,
    /// Fixed LDS (group segment) bytes declared in the kernel descriptor.
    group_segment_size: u32,
    /// Length of emitted `.text` machine code in bytes.
    code_bytes: u32,

    /// Releases the owned ELF64 `.hsaco` byte buffer.
    pub fn deinit(self: *EmitResult, gpa: Allocator) void {
        gpa.free(self.hsaco);
        self.* = undefined;
    }
};

// --- Hardware register budget & ABI constants for `gfx90c` (GCN5 / Vega) ---

const sgpr_user_dispatch_lo: u7 = 0; // s[0:1]
const sgpr_user_kernarg_lo: u7 = 2; // s[2:3]
const sgpr_sys_wg_id_x: u7 = 4; // s4
const sgpr_sys_wg_id_y: u7 = 5; // s5 (allocated only when `enable_sgpr_workgroup_id_y = 1`)
const sgpr_alloc_start_1d: u8 = 5;
const sgpr_alloc_start_2d: u8 = 6;
const sgpr_limit: u8 = 102; // s102..105 flat_scratch/xnack, s106..107 vcc, s126..127 exec

const vgpr_sys_tid_x: u8 = 0; // v0
const vgpr_alloc_start: u16 = 1;
const vgpr_limit: u16 = 256;

const saddr_off: u7 = 0x7f;
const max_lds_bytes: u32 = 65536; // 64 KiB hardware LDS limit per workgroup on gfx90c

// `amdhsa` kernel descriptor fixed layout flags matching `gfx90c` (`saxpy.hsaco`).
const kd_entry_byte_offset: i64 = 256;
const kd_vaddr: u64 = 0x100;
const text_vaddr: u64 = 0x200;
const rsrc1_float_flags: u32 = 0x00af0000; // ieee_mode=1, dx10_clamp=1, denorm_32=3, denorm_16_64=3
const rsrc2_abi_flags: u32 = (4 << 1) | (1 << 7); // user_sgpr_count=4, enable_sgpr_workgroup_id_x=1
const rsrc2_enable_wg_id_y: u32 = 1 << 8; // enable_sgpr_workgroup_id_y=1 (places workgroup_id_y in s5)
const kd_props_flags: u32 = (1 << 1) | (1 << 3); // dispatch_ptr | kernarg_segment_ptr
const elf_e_flags_gfx90c: u32 = 0x132; // EF_AMDGPU_MACH_AMDGCN_GFX90C | xnack any

// --- Public pure-Zig `gfx90c` instruction encoder ---

/// Pure-Zig GCN5/Vega (`gfx90c`) machine-word encoding primitives.
///
/// Exposed publicly so unit tests can verify every emitted instruction word
/// byte-for-byte against `/usr/bin/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx90c`.
pub const enc = struct {
    pub const src_vcc_lo: u9 = 106;
    pub const src_m0: u9 = 124;
    pub const src_exec_lo: u9 = 126;
    pub const src_zero: u9 = 128;
    pub const src_neg1: u9 = 193;
    pub const src_literal: u9 = 255;

    /// Returns the 9-bit operand code for general SGPR `s`.
    pub inline fn sgpr(s: u7) u9 {
        return s;
    }

    /// Returns the 9-bit operand code for VGPR `v`.
    pub inline fn vgpr(v: u8) u9 {
        return 256 + @as(u9, v);
    }

    /// Returns the GCN5 inline constant code for exact 32-bit bit pattern `bits`, or `null`.
    pub fn inlineConst(bits: u32) ?u8 {
        if (bits <= 64) return @intCast(128 + bits);
        if (bits >= 0xffff_fff0) return @intCast(193 + (0xffff_ffff - bits));
        return switch (bits) {
            0x3f00_0000 => 240, // 0.5
            0xbf00_0000 => 241, // -0.5
            0x3f80_0000 => 242, // 1.0
            0xbf80_0000 => 243, // -1.0
            0x4000_0000 => 244, // 2.0
            0xc000_0000 => 245, // -2.0
            0x4080_0000 => 246, // 4.0
            0xc080_0000 => 247, // -4.0
            else => null,
        };
    }

    /// SOPP opcodes (`bits 22..16`).
    pub const Sopp = struct {
        pub const nop: u7 = 0;
        pub const endpgm: u7 = 1;
        pub const branch: u7 = 2;
        pub const cbranch_scc0: u7 = 4;
        pub const cbranch_scc1: u7 = 5;
        pub const cbranch_vccz: u7 = 6;
        pub const cbranch_vccnz: u7 = 7;
        pub const cbranch_execz: u7 = 8;
        pub const cbranch_execnz: u7 = 9;
        pub const barrier: u7 = 10;
        pub const waitcnt: u7 = 12;
    };

    /// SOP1 opcodes (`bits 15..8`).
    pub const Sop1 = struct {
        pub const mov_b32: u8 = 0;
        pub const mov_b64: u8 = 1;
        pub const not_b32: u8 = 4;
        pub const not_b64: u8 = 5;
        pub const and_saveexec_b64: u8 = 0x20;
        pub const or_saveexec_b64: u8 = 0x21;
    };

    /// SOP2 opcodes (`bits 29..23`, verified against `llvm-mc -mcpu=gfx90c`).
    pub const Sop2 = struct {
        pub const add_u32: u7 = 0;
        pub const sub_u32: u7 = 1;
        pub const addc_u32: u7 = 4;
        pub const subb_u32: u7 = 5;
        pub const cselect_b32: u7 = 10;
        pub const cselect_b64: u7 = 11;
        pub const and_b32: u7 = 12;
        pub const and_b64: u7 = 13;
        pub const or_b32: u7 = 14;
        pub const or_b64: u7 = 15;
        pub const xor_b32: u7 = 16;
        pub const xor_b64: u7 = 17;
        pub const andn2_b64: u7 = 19;
        pub const lshl_b32: u7 = 28;
        pub const lshl_b64: u7 = 29;
        pub const lshr_b32: u7 = 30;
        pub const lshr_b64: u7 = 31;
        pub const ashr_i32: u7 = 32;
        pub const ashr_i64: u7 = 33;
        pub const mul_i32: u7 = 36;
    };

    /// SOPC opcodes (`bits 22..16`).
    pub const Sopc = struct {
        pub const eq_i32: u7 = 0;
        pub const lg_i32: u7 = 1;
        pub const gt_i32: u7 = 2;
        pub const ge_i32: u7 = 3;
        pub const lt_i32: u7 = 4;
        pub const le_i32: u7 = 5;
        pub const eq_u32: u7 = 6;
        pub const lg_u32: u7 = 7;
        pub const gt_u32: u7 = 8;
        pub const ge_u32: u7 = 9;
        pub const lt_u32: u7 = 10;
        pub const le_u32: u7 = 11;
        pub const eq_u64: u7 = 18;
    };

    /// SOPK opcodes (`bits 27..23`, verified against `llvm-mc -mcpu=gfx90c`).
    pub const Sopk = struct {
        pub const getreg_b32: u5 = 0x01;
    };

    /// `HW_REG_HW_ID` selector for `s_getreg_b32`: `id=4, offset=0, size=32 (encoded as 31)`.
    pub const hwreg_hw_id: i16 = @bitCast(@as(u16, (31 << 11) | 4));

    /// SMEM opcodes (`bits 25..18`).
    pub const Smem = struct {
        pub const load_dword: u8 = 0x00;
        pub const load_dwordx2: u8 = 0x01;
        pub const load_dwordx4: u8 = 0x02;
        pub const store_dwordx4: u8 = 0x12;
        pub const dcache_wb: u8 = 0x21;
        pub const memrealtime: u8 = 0x25;
    };

    /// VOP1 opcodes (`bits 16..9`).
    pub const Vop1 = struct {
        pub const mov_b32: u8 = 0x01;
        pub const cvt_f32_i32: u8 = 0x05;
        pub const cvt_f32_u32: u8 = 0x06;
        pub const cvt_u32_f32: u8 = 0x07;
        pub const cvt_i32_f32: u8 = 0x08;
        pub const cvt_f32_f16: u8 = 0x0b;
        pub const exp_f32: u8 = 0x20;
        pub const rcp_f32: u8 = 0x22;
        pub const rcp_iflag_f32: u8 = 0x23;
        pub const sqrt_f32: u8 = 0x27;
        pub const not_b32: u8 = 0x2b;
    };

    /// VOP2 opcodes (`bits 30..25`).
    pub const Vop2 = struct {
        pub const cndmask_b32: u6 = 0x00;
        pub const add_f32: u6 = 0x01;
        pub const sub_f32: u6 = 0x02;
        pub const subrev_f32: u6 = 0x03;
        pub const mul_f32: u6 = 0x05;
        pub const min_f32: u6 = 0x0a;
        pub const max_f32: u6 = 0x0b;
        pub const lshrrev_b32: u6 = 0x10;
        pub const ashrrev_i32: u6 = 0x11;
        pub const lshlrev_b32: u6 = 0x12;
        pub const and_b32: u6 = 0x13;
        pub const or_b32: u6 = 0x14;
        pub const xor_b32: u6 = 0x15;
        pub const mac_f32: u6 = 0x16;
        pub const add_co_u32: u6 = 0x19;
        pub const addc_co_u32: u6 = 0x1c;
        pub const add_u32: u6 = 0x34;
        pub const sub_u32: u6 = 0x35;
        pub const subrev_u32: u6 = 0x36;
    };

    /// VOP3A/B opcodes (`bits 25..16` of word 0).
    pub const Vop3 = struct {
        pub const cndmask_b32: u10 = 0x100;
        pub const add_f32: u10 = 0x101;
        pub const sub_f32: u10 = 0x102;
        pub const mul_f32: u10 = 0x105;
        pub const min_f32: u10 = 0x10a;
        pub const max_f32: u10 = 0x10b;
        pub const lshrrev_b32: u10 = 0x110;
        pub const ashrrev_i32: u10 = 0x111;
        pub const lshlrev_b32: u10 = 0x112;
        pub const and_b32: u10 = 0x113;
        pub const or_b32: u10 = 0x114;
        pub const xor_b32: u10 = 0x115;
        pub const add_co_u32: u10 = 0x119;
        pub const sub_co_u32: u10 = 0x11a;
        pub const addc_co_u32: u10 = 0x11c;
        pub const subb_co_u32: u10 = 0x11d;
        pub const add_u32: u10 = 0x134;
        pub const sub_u32: u10 = 0x135;
        pub const mad_f32: u10 = 0x1c1;
        pub const bfe_u32: u10 = 0x1c8;
        pub const bfe_i32: u10 = 0x1c9;
        pub const fma_f32: u10 = 0x1cb;
        pub const div_fixup_f32: u10 = 0x1de;
        pub const div_scale_f32: u10 = 0x1e0;
        pub const div_fmas_f32: u10 = 0x1e2;
        pub const mul_lo_u32: u10 = 0x285;
        pub const mul_hi_u32: u10 = 0x286;
        pub const mul_hi_i32: u10 = 0x287;
        pub const readlane_b32: u10 = 0x289;
        pub const lshlrev_b64: u10 = 0x28f;
        pub const lshrrev_b64: u10 = 0x290;
        pub const ashrrev_i64: u10 = 0x291;
    };

    /// FLAT_GLOBAL opcodes (`bits 25..18` of word 0, `seg = 0b10`).
    pub const Global = struct {
        pub const load_ubyte: u8 = 0x10;
        pub const load_sbyte: u8 = 0x11;
        pub const load_ushort: u8 = 0x12;
        pub const load_sshort: u8 = 0x13;
        pub const load_dword: u8 = 0x14;
        pub const load_dwordx2: u8 = 0x15;
        pub const store_byte: u8 = 0x18;
        pub const store_short: u8 = 0x1a;
        pub const store_dword: u8 = 0x1c;
        pub const store_dwordx2: u8 = 0x1d;
        pub const store_dwordx4: u8 = 0x1f;
        pub const atomic_add: u8 = 0x42;
    };

    /// VOP3P packed-math opcodes (`bits 22..16` of word 0, verified against `llvm-mc -mcpu=gfx90c`).
    pub const Vop3p = struct {
        pub const pk_fma_f16: u7 = 0x0e;
        pub const pk_add_f16: u7 = 0x0f;
    };

    /// DS (LDS) opcodes (`bits 24..17` of word 0, `gds = 0`, verified against `llvm-mc -mcpu=gfx90c`).
    pub const Ds = struct {
        pub const write_b32: u8 = 0x0d;
        pub const write_b8: u8 = 0x1e;
        pub const write_b16: u8 = 0x1f;
        pub const read_b32: u8 = 0x36;
        pub const read_u8: u8 = 0x3a;
        pub const read_u16: u8 = 0x3c;
        pub const write_b64: u8 = 0x4d;
        pub const read_b64: u8 = 0x76;
    };

    /// DPP 9-bit control constants used for zero-LDS Wave64 reductions.
    pub const Dpp = struct {
        pub const row_shr_1: u9 = 0x111;
        pub const row_shr_2: u9 = 0x112;
        pub const row_shr_4: u9 = 0x114;
        pub const row_shr_8: u9 = 0x118;
        pub const row_bcast_15: u9 = 0x142;
        pub const row_bcast_31: u9 = 0x143;
    };

    /// Encodes a 32-bit SOPP instruction word.
    pub inline fn sopp(op: u7, simm16: i16) u32 {
        const imm: u16 = @bitCast(simm16);
        return (0b101111111 << 23) | (@as(u32, op) << 16) | imm;
    }

    /// Encodes `s_waitcnt` immediate bits for `gfx90c` (`vmcnt` is split across `[3:0]` and `[15:14]`).
    pub inline fn waitcntImm(vmcnt: u6, expcnt: u3, lgkmcnt: u4) i16 {
        const raw: u16 = (@as(u16, vmcnt >> 4) << 14) |
            (@as(u16, lgkmcnt) << 8) |
            (@as(u16, expcnt) << 4) |
            @as(u16, vmcnt & 0xf);
        return @bitCast(raw);
    }

    /// Encodes a 32-bit SOP1 instruction word.
    pub inline fn sop1(op: u8, sdst: u7, ssrc0: u8) u32 {
        return (0b101111101 << 23) | (@as(u32, sdst) << 16) | (@as(u32, op) << 8) | ssrc0;
    }

    /// Encodes a 32-bit SOP2 instruction word.
    pub inline fn sop2(op: u7, sdst: u7, ssrc0: u8, ssrc1: u8) u32 {
        return (0b10 << 30) | (@as(u32, op) << 23) | (@as(u32, sdst) << 16) | (@as(u32, ssrc1) << 8) | ssrc0;
    }

    /// Encodes a 32-bit SOPC instruction word.
    pub inline fn sopc(op: u7, ssrc0: u8, ssrc1: u8) u32 {
        return (0b101111110 << 23) | (@as(u32, op) << 16) | (@as(u32, ssrc1) << 8) | ssrc0;
    }

    /// Encodes a 32-bit SOPK instruction word (e.g. `s_getreg_b32`).
    pub inline fn sopk(op: u5, sdst: u7, simm16: i16) u32 {
        const imm: u16 = @bitCast(simm16);
        return (0b101110 << 26) | (@as(u32, op) << 23) | (@as(u32, sdst) << 16) | imm;
    }

    /// Encodes a 64-bit SMEM immediate-offset load (`sbase` must be an even SGPR index).
    pub inline fn smemLoad(op: u8, sdata: u7, sbase_even: u7, offset: u20) [2]u32 {
        assert((sbase_even & 1) == 0);
        const w0: u32 = (0b110000 << 26) |
            (@as(u32, op) << 18) |
            (1 << 17) | // imm = 1
            (@as(u32, sdata) << 6) |
            @as(u32, sbase_even >> 1);
        return .{ w0, offset };
    }

    /// Encodes a 64-bit SMEM immediate-offset store (`sbase` must be an even SGPR index).
    pub inline fn smemStore(op: u8, sdata: u7, sbase_even: u7, offset: u20, glc: bool) [2]u32 {
        assert((sbase_even & 1) == 0);
        const w0: u32 = (0b110000 << 26) |
            (@as(u32, op) << 18) |
            (1 << 17) | // imm = 1
            (@as(u32, @intFromBool(glc)) << 16) |
            (@as(u32, sdata) << 6) |
            @as(u32, sbase_even >> 1);
        return .{ w0, offset };
    }

    /// Encodes a 64-bit `s_memrealtime s[sdst_even:sdst_even+1]` scalar clock read.
    pub inline fn smemMemRealTime(sdst_even: u7) [2]u32 {
        assert((sdst_even & 1) == 0);
        const w0: u32 = (0b110000 << 26) |
            (@as(u32, Smem.memrealtime) << 18) |
            (@as(u32, sdst_even) << 6);
        return .{ w0, 0 };
    }

    /// Encodes a 64-bit zero-operand SMEM maintenance instruction (e.g. `s_dcache_wb`).
    pub inline fn smemNoArg(op: u8) [2]u32 {
        const w0: u32 = (0b110000 << 26) | (@as(u32, op) << 18);
        return .{ w0, 0 };
    }

    /// Encodes a 32-bit `v_readfirstlane_b32 sdst, vsrc`.
    pub inline fn vop1ReadFirstLane(sdst: u7, vsrc: u8) u32 {
        return (0b0111111 << 25) | (@as(u32, sdst) << 17) | (@as(u32, 0x02) << 9) | vgpr(vsrc);
    }

    /// Encodes a 32-bit VOP1 instruction word (`src0` may be SGPR, inline, literal=255, or VGPR=256+v).
    pub inline fn vop1(op: u8, vdst: u8, src0: u9) u32 {
        return (0b0111111 << 25) | (@as(u32, vdst) << 17) | (@as(u32, op) << 9) | src0;
    }

    /// Encodes a 32-bit VOP2 instruction word (`vsrc1` is a VGPR index `0..255`).
    pub inline fn vop2(op: u6, vdst: u8, src0: u9, vsrc1: u8) u32 {
        return (@as(u32, op) << 25) | (@as(u32, vdst) << 17) | (@as(u32, vsrc1) << 9) | src0;
    }

    /// Encodes a 64-bit VOP2-DPP instruction (`src0 = 0xfa`, `dpp_ctrl` is 9-bit).
    pub inline fn vop2Dpp(
        op: u6,
        vdst: u8,
        src0_vgpr: u8,
        vsrc1: u8,
        dpp_ctrl: u9,
        row_mask: u4,
        bank_mask: u4,
        bound_ctrl: bool,
    ) [2]u32 {
        const w0 = vop2(op, vdst, 0xfa, vsrc1);
        const w1: u32 = (@as(u32, row_mask) << 28) |
            (@as(u32, bank_mask) << 24) |
            (@as(u32, @intFromBool(bound_ctrl)) << 19) |
            (@as(u32, dpp_ctrl) << 8) |
            @as(u32, src0_vgpr);
        return .{ w0, w1 };
    }

    /// Encodes a 64-bit VOP3A instruction (no literals allowed in `src0/1/2`).
    pub inline fn vop3a(op: u10, vdst: u8, src0: u9, src1: u9, src2: u9) [2]u32 {
        return vop3aNeg(op, vdst, src0, src1, src2, 0);
    }

    /// Encodes a 64-bit VOP3A instruction with per-source float negate modifiers (`neg_mask` bits `[2:0]` -> `w1[31:29]`).
    pub inline fn vop3aNeg(op: u10, vdst: u8, src0: u9, src1: u9, src2: u9, neg_mask: u3) [2]u32 {
        assert(src0 != src_literal and src1 != src_literal and src2 != src_literal);
        const w0: u32 = (0b110100 << 26) | (@as(u32, op) << 16) | @as(u32, vdst);
        const w1: u32 = (@as(u32, neg_mask) << 29) | (@as(u32, src2) << 18) | (@as(u32, src1) << 9) | @as(u32, src0);
        return .{ w0, w1 };
    }

    /// Encodes a 64-bit VOP3B instruction producing both `vdst` and carry/borrow `sdst`.
    pub inline fn vop3b(op: u10, vdst: u8, sdst: u7, src0: u9, src1: u9, src2: u9) [2]u32 {
        assert(src0 != src_literal and src1 != src_literal and src2 != src_literal);
        const w0: u32 = (0b110100 << 26) | (@as(u32, op) << 16) | (@as(u32, sdst) << 8) | @as(u32, vdst);
        const w1: u32 = (@as(u32, src2) << 18) | (@as(u32, src1) << 9) | @as(u32, src0);
        return .{ w0, w1 };
    }

    /// Encodes a 64-bit VOPC (`e64`) compare writing predicate mask into `sdst_even..sdst_even+1`.
    pub inline fn vopcE64(op: u8, sdst_even: u7, src0: u9, src1: u9) [2]u32 {
        assert((sdst_even & 1) == 0);
        assert(src0 != src_literal and src1 != src_literal);
        const w0: u32 = (0b110100 << 26) | (@as(u32, op) << 16) | @as(u32, sdst_even);
        const w1: u32 = (@as(u32, src1) << 9) | @as(u32, src0);
        return .{ w0, w1 };
    }

    /// Encodes a 64-bit `FLAT_GLOBAL` load instruction (`seg = 0b10`, signed 13-bit offset).
    pub inline fn globalLoad(op: u8, vdst: u8, vaddr: u8, saddr: u7, offset: i13) [2]u32 {
        const off_u13: u13 = @bitCast(offset);
        const w0: u32 = (0b110111 << 26) | (@as(u32, op) << 18) | (0b10 << 14) | @as(u32, off_u13);
        const w1: u32 = (@as(u32, vdst) << 24) | (@as(u32, saddr) << 16) | @as(u32, vaddr);
        return .{ w0, w1 };
    }

    /// Encodes a 64-bit `FLAT_GLOBAL` store instruction (`seg = 0b10`, signed 13-bit offset).
    pub inline fn globalStore(op: u8, vaddr: u8, data: u8, saddr: u7, offset: i13) [2]u32 {
        return globalStoreGlc(op, vaddr, data, saddr, offset, false);
    }

    /// Encodes a 64-bit `FLAT_GLOBAL` store instruction with optional `glc` bit (L2 bypass/write-through).
    pub inline fn globalStoreGlc(op: u8, vaddr: u8, data: u8, saddr: u7, offset: i13, glc: bool) [2]u32 {
        const off_u13: u13 = @bitCast(offset);
        const w0: u32 = (0b110111 << 26) | (@as(u32, op) << 18) | (@as(u32, @intFromBool(glc)) << 16) | (0b10 << 14) | @as(u32, off_u13);
        const w1: u32 = (@as(u32, saddr) << 16) | (@as(u32, data) << 8) | @as(u32, vaddr);
        return .{ w0, w1 };
    }

    /// Encodes a 64-bit `FLAT_GLOBAL` atomic RMW instruction (`seg = 0b10`, signed 13-bit offset).
    ///
    /// On GFX9 (`gfx90c`), `glc=true` returns the pre-op value in `vdst` and bypasses L1 to
    /// coherent L2; `slc=true` forces system-level coherence for CPU `lock xadd` <-> GPU
    /// `global_atomic_add` visibility across `/dev/kfd` coherent userptr mappings.
    pub inline fn globalAtomic(
        op: u8,
        vdst: u8,
        vaddr: u8,
        vdata: u8,
        saddr: u7,
        offset: i13,
        glc: bool,
        slc: bool,
    ) [2]u32 {
        const off_u13: u13 = @bitCast(offset);
        const w0: u32 = (0b110111 << 26) |
            (@as(u32, op) << 18) |
            (@as(u32, @intFromBool(slc)) << 17) |
            (@as(u32, @intFromBool(glc)) << 16) |
            (0b10 << 14) |
            @as(u32, off_u13);
        const w1: u32 = (@as(u32, vdst) << 24) |
            (@as(u32, saddr) << 16) |
            (@as(u32, vdata) << 8) |
            @as(u32, vaddr);
        return .{ w0, w1 };
    }

    /// Encodes a 64-bit GFX9 VOP3P packed-math instruction (`prefix = 0b110100111`, no literals).
    ///
    /// `op_sel[2:0]` selects low/high 16-bit half for the low output lane; `op_sel_hi[2:0]`
    /// selects low/high 16-bit half for the high output lane (split across `w0[14]` and `w1[28:27]`).
    pub inline fn vop3p(
        op: u7,
        vdst: u8,
        src0: u9,
        src1: u9,
        src2: u9,
        op_sel: u3,
        op_sel_hi: u3,
    ) [2]u32 {
        assert(src0 != src_literal and src1 != src_literal and src2 != src_literal);
        const w0: u32 = (0b110100111 << 23) |
            (@as(u32, op) << 16) |
            (@as(u32, (op_sel_hi >> 2) & 1) << 14) |
            (@as(u32, op_sel) << 11) |
            @as(u32, vdst);
        const w1: u32 = (@as(u32, (op_sel_hi >> 1) & 1) << 28) |
            (@as(u32, op_sel_hi & 1) << 27) |
            (@as(u32, src2) << 18) |
            (@as(u32, src1) << 9) |
            @as(u32, src0);
        return .{ w0, w1 };
    }

    /// Encodes GFX9 `v_pk_fma_f16 vdst, src0, src1, src2` with default `(lo*lo+lo, hi*hi+hi)` lane select.
    pub inline fn vop3pPkFmaF16(vdst: u8, src0: u9, src1: u9, src2: u9) [2]u32 {
        return vop3p(Vop3p.pk_fma_f16, vdst, src0, src1, src2, 0b000, 0b111);
    }

    /// Encodes a 64-bit GCN5 DS (LDS) read instruction (`gds = 0`, unsigned 16-bit byte offset).
    ///
    /// Why: On `gfx90c` (GCN5), DS instructions address the flat 64 KiB workgroup LDS byte
    /// aperture without requiring `m0` bounds initialization and track completion via `lgkmcnt`.
    pub inline fn dsRead(op: u8, vdst: u8, addr: u8, offset: u16) [2]u32 {
        const w0: u32 = (0b110110 << 26) | (@as(u32, op) << 17) | @as(u32, offset);
        const w1: u32 = (@as(u32, vdst) << 24) | @as(u32, addr);
        return .{ w0, w1 };
    }

    /// Encodes a 64-bit GCN5 DS (LDS) write instruction (`gds = 0`, unsigned 16-bit byte offset).
    pub inline fn dsWrite(op: u8, addr: u8, data0: u8, offset: u16) [2]u32 {
        const w0: u32 = (0b110110 << 26) | (@as(u32, op) << 17) | @as(u32, offset);
        const w1: u32 = (@as(u32, data0) << 8) | @as(u32, addr);
        return .{ w0, w1 };
    }

    /// Maps `ICmpCond` on 32-bit integers to the `gfx90c` VOPC opcode.
    pub fn vopcICmp32(cond: ICmpCond) u8 {
        return switch (cond) {
            .slt => 0xc1,
            .eq => 0xc2,
            .sle => 0xc3,
            .sgt => 0xc4,
            .ne => 0xc5,
            .sge => 0xc6,
            .ult => 0xc9,
            .ule => 0xcb,
            .ugt => 0xcc,
            .uge => 0xce,
        };
    }

    /// Maps `ICmpCond` on 64-bit integers to the `gfx90c` VOPC opcode.
    pub fn vopcICmp64(cond: ICmpCond) u8 {
        return switch (cond) {
            .slt => 0xe1,
            .eq => 0xe2,
            .sle => 0xe3,
            .sgt => 0xe4,
            .ne => 0xe5,
            .sge => 0xe6,
            .ult => 0xe9,
            .ule => 0xeb,
            .ugt => 0xec,
            .uge => 0xee,
        };
    }

    /// Maps `ICmpCond` on uniform 32-bit integers to the `gfx90c` SOPC opcode.
    pub fn sopcICmp32(cond: ICmpCond) u7 {
        return switch (cond) {
            .eq => Sopc.eq_u32,
            .ne => Sopc.lg_u32,
            .slt => Sopc.lt_i32,
            .sle => Sopc.le_i32,
            .sgt => Sopc.gt_i32,
            .sge => Sopc.ge_i32,
            .ult => Sopc.lt_u32,
            .ule => Sopc.le_u32,
            .ugt => Sopc.gt_u32,
            .uge => Sopc.ge_u32,
        };
    }

    /// Maps all 14 `FCmpCond` variants on `f32` to exact `gfx90c` VOPC opcodes.
    pub fn vopcFCmp32(cond: FCmpCond) u8 {
        return switch (cond) {
            .olt => 0x41,
            .oeq => 0x42,
            .ole => 0x43,
            .ogt => 0x44,
            .one => 0x45,
            .oge => 0x46,
            .ord => 0x47,
            .uno => 0x48,
            .ult => 0x49,
            .ueq => 0x4a,
            .ule => 0x4b,
            .ugt => 0x4c,
            .une => 0x4d,
            .uge => 0x4e,
        };
    }
};

// --- Public entry points ---

/// Compiles `func` into a standalone ELF64 `.hsaco` byte slice for `gfx90c`.
pub fn emitHsaco(gpa: Allocator, func: *const Func, opts: EmitOptions) EmitError![]u8 {
    const res = try emitHsacoWithStats(gpa, func, opts);
    return res.hsaco;
}

/// Precomputed flat LDS (group segment) layout for `func.gpu_shared_slots`.
///
/// Why: AMDGCN `gfx90c` exposes LDS as a single flat 64 KiB byte-addressed scratchpad per
/// workgroup (`ds_read_*`/`ds_write_*`). Laying out all declared `GpuSharedSlot`s sequentially
/// at compile time avoids dynamic offsets and populates `amdhsa.group_segment_fixed_size`.
const SharedLayout = struct {
    slot_offsets: []u32,
    total_bytes: u32,
    wg_bcast_off: u32 = 0,

    fn deinit(self: *SharedLayout, gpa: Allocator) void {
        gpa.free(self.slot_offsets);
        self.* = undefined;
    }
};

/// Lays out `func.gpu_shared_slots` sequentially in LDS (at least 4-byte aligned, respecting
/// each slot's element width and explicit alignment) and rejects totals exceeding 65536 bytes.
fn layoutSharedSlots(gpa: Allocator, func: *const Func, opts: EmitOptions) EmitError!SharedLayout {
    const n = func.gpu_shared_slots.items.len;
    const offsets = try gpa.alloc(u32, n);
    errdefer gpa.free(offsets);

    var cursor: u64 = 0;
    for (func.gpu_shared_slots.items, 0..) |slot, i| {
        const elem_bytes: u64 = switch (slot.elem_ty) {
            .i8, .i16, .i32, .i64, .f32, .ptr => slot.elem_ty.byteSize(func.target),
            else => return failWhy(opts, error.Unsupported, "unsupported shared memory element type"),
        };
        const raw_align: u64 = if (slot.alignment == 0) 4 else slot.alignment;
        if (!std.math.isPowerOfTwo(raw_align)) {
            return failWhy(opts, error.Unsupported, "shared memory alignment must be power of two");
        }
        const eff_align: u64 = @max(@as(u64, 4), @max(raw_align, elem_bytes));
        const base = std.mem.alignForward(u64, cursor, eff_align);
        const bytes = std.math.mul(u64, slot.len, elem_bytes) catch {
            return failWhy(opts, error.Unsupported, "shared memory size overflow");
        };
        const end = std.math.add(u64, base, bytes) catch {
            return failWhy(opts, error.Unsupported, "shared memory size overflow");
        };
        if (end > max_lds_bytes) {
            return failWhy(opts, error.Unsupported, "LDS exceeds 65536 bytes");
        }
        offsets[i] = @intCast(base);
        cursor = end;
    }
    var need_wg_bcast = false;
    for (func.insts.items) |inst| {
        if (inst.op == .gpu_atomic and inst.data.gpu_atomic.flags.is_wg_uniform) {
            need_wg_bcast = true;
            break;
        }
    }
    var total = std.mem.alignForward(u64, cursor, 4);
    var wg_bcast_off: u32 = 0;
    if (need_wg_bcast) {
        wg_bcast_off = @intCast(total);
        total += 4;
    }
    if (total > max_lds_bytes) {
        return failWhy(opts, error.Unsupported, "LDS exceeds 65536 bytes");
    }
    return .{
        .slot_offsets = offsets,
        .total_bytes = @intCast(total),
        .wg_bcast_off = wg_bcast_off,
    };
}

/// Computes static `.shared` vs `.global` pointer provenance for every SSA value in `func`.
///
/// Why: AMDGCN separates 64-bit flat global memory (`global_load`/`global_store`) from the
/// 64 KiB workgroup LDS scratchpad (`ds_read`/`ds_write`). Rejecting mixed global+shared
/// provenance guarantees every memory instruction targets a unique hardware address space.
fn analyzePtrProvenance(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    shared_layout: *const SharedLayout,
    opts: EmitOptions,
) EmitError![]bool {
    const n_i = func.insts.items.len;
    const is_shared = try gpa.alloc(bool, n_i);
    errdefer gpa.free(is_shared);
    @memset(is_shared, false);

    const is_global = try gpa.alloc(bool, n_i);
    defer gpa.free(is_global);
    @memset(is_global, false);

    // Seed direct pointer producers.
    for (cfg.rpo) |bb| {
        for (func.blockConst(bb).insts.items) |iid| {
            const inst = func.instConst(iid);
            switch (inst.op) {
                .gpu_shared_ptr => {
                    const so = inst.data.slot_off;
                    if (so.slot.index() >= shared_layout.slot_offsets.len) {
                        return failWhy(opts, error.Unsupported, "gpu_shared_ptr slot out of range");
                    }
                    const end = std.math.add(u64, shared_layout.slot_offsets[so.slot.index()], so.off) catch {
                        return failWhy(opts, error.Unsupported, "gpu_shared_ptr offset overflow");
                    };
                    if (end > max_lds_bytes) {
                        return failWhy(opts, error.Unsupported, "gpu_shared_ptr offset exceeds LDS");
                    }
                    is_shared[iid.index()] = true;
                },
                .gpu_push_const => {
                    if (inst.ty == .ptr) is_global[iid.index()] = true;
                },
                .int_to_ptr => is_global[iid.index()] = true,
                .bitcast => {
                    if (inst.ty == .ptr) is_global[iid.index()] = true;
                },
                .load => {
                    if (inst.ty == .ptr) is_global[iid.index()] = true;
                },
                else => {},
            }
        }
    }

    // Propagate through `ptr_add`, `select`, and block parameters to a fixed point.
    var changed = true;
    var guard: usize = 0;
    while (changed and guard < n_i + 8) : (guard += 1) {
        changed = false;
        for (cfg.rpo) |bb| {
            for (func.blockConst(bb).insts.items) |iid| {
                const inst = func.instConst(iid);
                switch (inst.op) {
                    .ptr_add => {
                        const base = inst.data.bin.a.index();
                        if (is_shared[base] and !is_shared[iid.index()]) {
                            is_shared[iid.index()] = true;
                            changed = true;
                        }
                        if (is_global[base] and !is_global[iid.index()]) {
                            is_global[iid.index()] = true;
                            changed = true;
                        }
                    },
                    .select => if (inst.ty == .ptr) {
                        const t = inst.data.select.t.index();
                        const f = inst.data.select.f.index();
                        if ((is_shared[t] or is_shared[f]) and !is_shared[iid.index()]) {
                            is_shared[iid.index()] = true;
                            changed = true;
                        }
                        if ((is_global[t] or is_global[f]) and !is_global[iid.index()]) {
                            is_global[iid.index()] = true;
                            changed = true;
                        }
                    },
                    else => {},
                }
            }
            const term_id = func.blockConst(bb).terminator() orelse continue;
            const term = func.instConst(term_id);
            const PCtx = struct { func: *const Func, is_sh: []bool, is_gl: []bool, changed: *bool };
            var pcx: PCtx = .{ .func = func, .is_sh = is_shared, .is_gl = is_global, .changed = &changed };
            try func.forEachSuccEdge(term, &pcx, error{}, struct {
                fn cb(x: *PCtx, tgt: BlockId, args_r: ExtraRange) error{}!void {
                    const args = x.func.extraInsts(args_r);
                    const params = x.func.blockConst(tgt).params.items;
                    for (params, args) |pid, aid| {
                        if (x.func.instConst(pid).ty != .ptr) continue;
                        if (x.is_sh[aid.index()] and !x.is_sh[pid.index()]) {
                            x.is_sh[pid.index()] = true;
                            x.changed.* = true;
                        }
                        if (x.is_gl[aid.index()] and !x.is_gl[pid.index()]) {
                            x.is_gl[pid.index()] = true;
                            x.changed.* = true;
                        }
                    }
                }
            }.cb);
        }
    }

    for (0..n_i) |idx| {
        if (is_shared[idx] and is_global[idx]) {
            return failWhy(opts, error.Unsupported, "mixed global and shared pointer provenance");
        }
    }
    return is_shared;
}

/// Compiles `func_in` into an ELF64 `.hsaco` image and returns register/code statistics.
pub fn emitHsacoWithStats(gpa: Allocator, func_in: *const Func, opts: EmitOptions) EmitError!EmitResult {
    if (opts.why_out) |p| p.* = null;
    if (opts.entry_name.len == 0) return failWhy(opts, error.Unsupported, "empty entry name");
    if (std.mem.indexOfScalar(u8, opts.entry_name, 0) != null) {
        return failWhy(opts, error.Unsupported, "entry name contains embedded NUL");
    }
    if (opts.workgroup_size[0] == 0 or opts.workgroup_size[1] == 0 or opts.workgroup_size[2] == 0) {
        return failWhy(opts, error.Unsupported, "zero workgroup dimension");
    }
    const wg_total: u64 = @as(u64, opts.workgroup_size[0]) *
        @as(u64, opts.workgroup_size[1]) *
        @as(u64, opts.workgroup_size[2]);
    if (wg_total > 1024) return failWhy(opts, error.Unsupported, "workgroup size exceeds 1024");
    // The Wave64 trace epilogue indexes `wave_in_wg` from 1D `local_id_x >> 6`; 2D/3D
    // workgroups would alias `wave_in_wg = 0` across Y/Z waves and race on trace slots.
    if (opts.trace_waves and (opts.workgroup_size[1] != 1 or opts.workgroup_size[2] != 1)) {
        return failWhy(opts, error.Unsupported, "trace_waves requires 1D workgroup_size (y == 1 and z == 1)");
    }
    if (func_in.blocks.items.len == 0) return failWhy(opts, error.Unsupported, "empty function");
    if (func_in.ret_types.items.len != 0) {
        return failWhy(opts, error.Unsupported, "kernel must have void return type");
    }
    if (func_in.target.ptr_bits != 64 or func_in.target.endian != .little) {
        return failWhy(opts, error.Unsupported, "target must be 64-bit little-endian");
    }
    if (func_in.blocks.items[0].params.items.len > 0) {
        return failWhy(opts, error.Unsupported, "kernel entry block must not have parameters");
    }

    // Apply shared structured GPU CFG legalization (`gpu_cfg_norm`) before analysis so
    // checked-mode kernels with `trap` exits, multi-exit loops, same-target muxes, and
    // shared loop/selection merges lower cleanly without mutating `func_in`.
    var norm = gpu_cfg_norm.normalize(gpa, func_in, .{
        .allow_shared_ptr_select = true,
        .split_param_merges = false,
        .allow_ptr_undef = true,
    }) catch |err| switch (err) {
        error.Unsupported => return failWhy(opts, error.Unsupported, "irreducible or unsupported CFG"),
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer norm.deinit(gpa);
    const func = norm.activeFunc(func_in);
    const cfg = &norm.cfg;
    const ipdom = norm.ipdom;

    var shared_layout = try layoutSharedSlots(gpa, func, opts);
    defer shared_layout.deinit(gpa);

    const ptr_is_shared = try analyzePtrProvenance(gpa, func, cfg, &shared_layout, opts);
    defer gpa.free(ptr_is_shared);

    var uni = try gpu_uniformity.analyzeWithPostDom(gpa, func, cfg, ipdom);
    defer uni.deinit(gpa);
    if (opts.check_uniformity) {
        try uni.check(func, cfg);
    }

    try validateSupportedIr(func, cfg, ptr_is_shared, opts);

    var compiler = try Compiler.init(gpa, func, cfg, ipdom, &uni, &shared_layout, ptr_is_shared, opts);
    defer compiler.deinit();

    return compiler.compile();
}

fn failWhy(opts: EmitOptions, err: EmitError, reason: []const u8) EmitError {
    if (opts.why_out) |p| p.* = reason;
    return err;
}

/// Returns true for scalar types natively lowered by this `gfx90c` backend.
fn isSupportedType(ty: ScalarType) bool {
    return switch (ty) {
        .void, .i1, .i8, .i16, .i32, .i64, .f32, .ptr => true,
        .i128, .f64, .v128, .v256 => false,
    };
}

/// Pre-validates opcodes, types, builtins, address spaces, and push-constant offsets
/// so codegen fails cleanly before allocating registers or emitting machine words.
fn validateSupportedIr(func: *const Func, cfg: *const Cfg, ptr_is_shared: []const bool, opts: EmitOptions) EmitError!void {
    const is_1d_wg = opts.workgroup_size[1] == 1 and opts.workgroup_size[2] == 1;
    for (cfg.rpo) |bb| {
        const blk = func.blockConst(bb);
        for (blk.params.items) |pid| {
            const p = func.instConst(pid);
            if (!isSupportedType(p.ty) or p.ty == .void) {
                return failWhy(opts, error.Unsupported, "unsupported block parameter type");
            }
        }
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            if (!isSupportedType(inst.ty)) {
                return failWhy(opts, error.Unsupported, "unsupported scalar type");
            }
            switch (inst.op) {
                .iconst, .fconst, .undef, .gpu_shared_ptr => {},
                .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s, .neg, .bit_not => {
                    if (!inst.ty.isInt() or inst.ty == .i1) {
                        // Allow bitwise ops on `i1` (`mask64`).
                        if (inst.ty == .i1 and (inst.op == .bit_and or inst.op == .bit_or or inst.op == .bit_xor or inst.op == .bit_not)) {
                            continue;
                        }
                        return failWhy(opts, error.Unsupported, "unsupported integer ALU type");
                    }
                },
                .div_u, .rem_u => {
                    if (inst.ty != .i32 and inst.ty != .i16 and inst.ty != .i8) {
                        return failWhy(opts, error.Unsupported, "only i8/i16/i32 div_u/rem_u supported");
                    }
                },
                .ptr_add => {},
                .fadd, .fsub, .fmul, .fdiv, .fneg, .fabs, .fma, .fsqrt, .fexp, .fmin, .fmax => {
                    if (inst.ty != .f32) return failWhy(opts, error.Unsupported, "only f32 float ALU supported");
                },
                .icmp => {
                    const a_ty = func.instConst(inst.data.icmp.a).ty;
                    if (!isSupportedType(a_ty) or a_ty == .f32 or a_ty == .void) {
                        return failWhy(opts, error.Unsupported, "unsupported icmp operand type");
                    }
                    if (a_ty == .i1 and inst.data.icmp.cond != .eq and inst.data.icmp.cond != .ne) {
                        return failWhy(opts, error.Unsupported, "ordered icmp on i1 unsupported");
                    }
                },
                .fcmp => {
                    const a_ty = func.instConst(inst.data.fcmp.a).ty;
                    if (a_ty != .f32) return failWhy(opts, error.Unsupported, "only f32 fcmp supported");
                },
                .select => {
                    if (inst.ty == .void) return failWhy(opts, error.Unsupported, "void select");
                },
                .zext, .sext => {
                    const a_ty = func.instConst(inst.data.un.a).ty;
                    if (!isSupportedType(a_ty) or !a_ty.isInt() or !inst.ty.isInt() or
                        inst.ty.bitSize(func.target) <= a_ty.bitSize(func.target))
                    {
                        return failWhy(opts, error.Unsupported, "invalid zext/sext operand types");
                    }
                },
                .trunc => {
                    const a_ty = func.instConst(inst.data.un.a).ty;
                    if (!isSupportedType(a_ty) or !a_ty.isInt() or !inst.ty.isInt() or
                        inst.ty.bitSize(func.target) >= a_ty.bitSize(func.target))
                    {
                        return failWhy(opts, error.Unsupported, "invalid trunc operand types");
                    }
                },
                .bitcast => {
                    const a_ty = func.instConst(inst.data.un.a).ty;
                    if (!isSupportedType(a_ty) or a_ty == .void or a_ty == .i1 or inst.ty == .i1 or
                        a_ty.bitSize(func.target) != inst.ty.bitSize(func.target) or
                        ptr_is_shared[inst.data.un.a.index()])
                    {
                        return failWhy(opts, error.Unsupported, "invalid bitcast operand types");
                    }
                },
                .ptr_to_int => {
                    const a_ty = func.instConst(inst.data.un.a).ty;
                    if (a_ty != .ptr or inst.ty != .i64 or ptr_is_shared[inst.data.un.a.index()]) {
                        return failWhy(opts, error.Unsupported, "ptr_to_int requires global ptr -> i64");
                    }
                },
                .int_to_ptr => {
                    const a_ty = func.instConst(inst.data.un.a).ty;
                    if (a_ty != .i64 or inst.ty != .ptr) {
                        return failWhy(opts, error.Unsupported, "int_to_ptr requires i64 -> ptr");
                    }
                },
                .int_to_float_s, .int_to_float_u => {
                    const a_ty = func.instConst(inst.data.un.a).ty;
                    if (inst.ty != .f32 or (a_ty != .i32 and a_ty != .i16 and a_ty != .i8)) {
                        return failWhy(opts, error.Unsupported, "only i8/i16/i32 -> f32 supported");
                    }
                },
                .f16_to_f32 => {
                    const a_ty = func.instConst(inst.data.un.a).ty;
                    if (inst.ty != .f32 or (a_ty != .i16 and a_ty != .i32)) {
                        return failWhy(opts, error.Unsupported, "f16_to_f32 requires i16/i32 -> f32");
                    }
                },
                .gpu_pk_fma_f16 => {
                    if (inst.ty != .i32 or
                        func.instConst(inst.data.fma.a).ty != .i32 or
                        func.instConst(inst.data.fma.b).ty != .i32 or
                        func.instConst(inst.data.fma.c).ty != .i32)
                    {
                        return failWhy(opts, error.Unsupported, "gpu_pk_fma_f16 requires i32 operands and result");
                    }
                },
                .float_to_int_s, .float_to_int_u => {
                    const a_ty = func.instConst(inst.data.un.a).ty;
                    if (a_ty != .f32 or inst.ty != .i32) {
                        return failWhy(opts, error.Unsupported, "only f32 -> i32 supported");
                    }
                },
                .load => {
                    const fl = inst.data.load.flags;
                    const p_shared = ptr_is_shared[inst.data.load.ptr.index()];
                    switch (fl.addr_space) {
                        .global => if (p_shared) return failWhy(opts, error.Unsupported, "shared ptr used in global load"),
                        .shared => if (!p_shared) return failWhy(opts, error.Unsupported, "non-shared ptr used in shared load"),
                        .generic => {},
                        else => return failWhy(opts, error.Unsupported, "unsupported load address space"),
                    }
                    if (fl.is_atomic or fl.is_volatile) {
                        return failWhy(opts, error.Unsupported, "atomic/volatile load unsupported");
                    }
                    if (inst.ty == .i1) return failWhy(opts, error.Unsupported, "i1 memory load unsupported");
                },
                .store => {
                    const fl = inst.data.store.flags;
                    const p_shared = ptr_is_shared[inst.data.store.ptr.index()];
                    switch (fl.addr_space) {
                        .global => if (p_shared) return failWhy(opts, error.Unsupported, "shared ptr used in global store"),
                        .shared => if (!p_shared) return failWhy(opts, error.Unsupported, "non-shared ptr used in shared store"),
                        .generic => {},
                        else => return failWhy(opts, error.Unsupported, "unsupported store address space"),
                    }
                    if (fl.is_atomic or fl.is_volatile) {
                        return failWhy(opts, error.Unsupported, "atomic/volatile store unsupported");
                    }
                    if (ptr_is_shared[inst.data.store.val.index()]) {
                        return failWhy(opts, error.Unsupported, "storing shared pointer value unsupported");
                    }
                    const v_ty = func.instConst(inst.data.store.val).ty;
                    if (v_ty == .i1) return failWhy(opts, error.Unsupported, "i1 memory store unsupported");
                },
                .gpu_builtin => switch (inst.data.gpu_builtin) {
                    .group_id_x, .group_id_y, .local_id_x, .workgroup_size_x, .subgroup_size => {},
                    .global_id_x, .subgroup_lane_id, .subgroup_id, .num_subgroups => {
                        if (!is_1d_wg) return failWhy(opts, error.Unsupported, "2D/3D workgroup unsupported for builtin");
                    },
                    else => return failWhy(opts, error.Unsupported, "unsupported gpu_builtin"),
                },
                .gpu_push_const => {
                    const off = inst.data.gpu_push_const;
                    const sz: u32 = switch (inst.ty) {
                        .i32, .f32 => 4,
                        .i64, .ptr => 8,
                        else => return failWhy(opts, error.Unsupported, "unsupported gpu_push_const type"),
                    };
                    const end = std.math.add(u32, off, sz) catch return error.InvalidPushConstantOffset;
                    const max_smem_off: u32 = std.math.maxInt(u20);
                    const last_load_off: u32 = if (sz == 8 and (off & 7) != 0) off + 4 else off;
                    if ((off & 3) != 0 or end > opts.push_const_size or last_load_off > max_smem_off) {
                        return error.InvalidPushConstantOffset;
                    }
                },
                .gpu_barrier => {},
                .gpu_subgroup => {
                    if (inst.ty != .f32 or (inst.data.gpu_subgroup.op != .fadd and inst.data.gpu_subgroup.op != .fmax and inst.data.gpu_subgroup.op != .fmin)) {
                        return failWhy(opts, error.Unsupported, "only gpu_subgroup(.fadd/.fmax/.fmin) f32 supported");
                    }
                },
                .gpu_atomic => {
                    const at = inst.data.gpu_atomic;
                    if (at.op != .add or inst.ty != .i32 or at.flags.addr_space != .global or ptr_is_shared[at.ptr.index()]) {
                        return failWhy(opts, error.Unsupported, "gfx90c gpu_atomic supports only global i32 .add");
                    }
                    if (at.flags.is_wg_uniform and !is_1d_wg) {
                        return failWhy(opts, error.Unsupported, "workgroupAtomicAdd requires 1D workgroup_size");
                    }
                },
                .ret => {
                    if (inst.data.ret.vals.len != 0) {
                        return failWhy(opts, error.Unsupported, "kernel ret must have no values");
                    }
                },
                .jmp, .br_if, .trap, .unreach => {},
                else => return failWhy(opts, error.Unsupported, "unsupported ZestSSA opcode for gfx90c"),
            }
        }
    }
}

// --- Register allocation & structured emission types ---

const RegKind = enum(u8) {
    none,
    sgpr32,
    sgpr64, // even-aligned SGPR pair
    vgpr32,
    vgpr64, // even-aligned VGPR pair
    mask64, // even-aligned SGPR pair holding per-lane i1 mask
    /// 32-bit compile-time constant representable as a GCN5 inline constant (`128..247`).
    /// Occupies zero SGPRs and zero VGPRs; `ValLoc.reg` stores the 8-bit inline operand code.
    imm_inline32,
};

const ValLoc = struct {
    kind: RegKind = .none,
    reg: u8 = 0,
};

/// Returns a register-free `.imm_inline32` location when `inst` is a 32-bit-or-narrower
/// constant whose exact bit pattern fits GCN5's hardware inline-constant encoding (`-16..64`,
/// `+/-0.5, +/-1.0, +/-2.0, +/-4.0`). Eliminates persistent register allocation and `v_mov`
/// copies for loop shift counts, bitmasks, and scalar constants.
fn inlineConstLoc(inst: *const Inst) ?ValLoc {
    if (inst.op != .iconst and inst.op != .fconst) return null;
    switch (inst.ty) {
        .i8, .i16, .i32, .f32 => {},
        else => return null,
    }
    const bits: u32 = @truncate(inst.data.imm64);
    const ic = enc.inlineConst(bits) orelse return null;
    return .{ .kind = .imm_inline32, .reg = ic };
}

inline fn isScalar32OrInline(loc: ValLoc) bool {
    return loc.kind == .sgpr32 or loc.kind == .imm_inline32;
}

const LoopPlan = struct {
    header: BlockId,
    exit_bb: BlockId,
    divergent: bool,
    saved_exec_slot: u16 = 0,
    /// True if loop exits from a `br_if` in `header`; false if latch-exit.
    exit_in_header: bool = false,
};

const Interval = struct {
    iid: u32,
    start: u32,
    end: u32,
    width: u8, // 1 or 2 (2 always even-aligned)
    is_vgpr: bool,
    kind: RegKind,
};

/// Single-pass lowering state compiling one `ZestSSA` function into `gfx90c` ELF64 `.hsaco`.
const Compiler = struct {
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    ipdom: []const u32,
    uni: *const gpu_uniformity.UniformityResult,
    shared_slot_offsets: []const u32,
    group_segment_size: u32,
    wg_bcast_lds_off: u32,
    ptr_is_shared: []const bool,
    opts: EmitOptions,

    num_insts: u32,
    num_blocks: u32,

    // Per-loop metadata indexed by `LoopId`.
    loop_plans: []LoopPlan,
    // Backend wave-uniformity flags (strictly after `gpu_uniformity.check()` has passed):
    // true iff a block/value can differ across active lanes within a Wave64 wavefront.
    blk_wave_div: []bool,
    val_wave_div: []bool,
    // Marks blocks whose emitted params must reside in VGPRs.
    div_loop_block: []bool,
    // Whether each SSA value is allocated in VGPRs (false => SGPR / mask64 / imm_inline32).
    val_is_vgpr: []bool,
    // Allocated physical locations per SSA value.
    locs: []ValLoc,

    // Pre-regalloc intra-block instruction fusion metadata (never mutates `func`):
    // - `fused_into[i] != maxInt(u32)`: instruction `i` is absorbed by its unique consumer,
    //   allocating zero registers and emitting zero standalone machine words.
    // - `fusions[i]`: fused lowering recipe for consumer `i` (`v_bfe_u32`, `v_mac_f32`/`v_mad_f32`,
    //   `global_load`/`store` `saddr`+`offset:imm13`, or LDS `ds_read`/`write` `offset:u16`).
    fused_into: []u32,
    fusions: []FusionInfo,
    // Maps unfused `.trunc(x64) -> i32` / `.extract_hi32(x64) -> i32` to its 64-bit source
    // `InstId` (`maxInt(u32)` when not a zero-instruction sub-register alias).
    subreg_src: []u32,
    subreg_hi: []bool,
    // 1-entry block-local cache of the address currently sitting in `sc_v2[0:1]` across
    // strictly consecutive `.global_addr` vector loads/stores (e.g. `x[x_base + 0..7]`).
    addr_cache: AddrCache = .{},

    // Per-block scheduled instruction order (hoisted independent VMEM loads, alias-safe).
    sched_insts: []InstId,
    sched_block_start: []u32,
    sched_block_len: []u32,

    // Structured emission order computed by simulating structured traversal before regalloc.
    emit_order: std.ArrayListUnmanaged(BlockId) = .empty,
    block_start_pos: []u32,
    block_end_pos: []u32,
    inst_pos: []u32,
    term_pos: []u32,

    // Scratch & `saved_exec` register base indices placed directly above linear-scan high-water mark.
    sc_s0: u7 = 0, // even SGPR pair 0
    sc_s1: u7 = 0, // even SGPR pair 1
    exec_slots_base: u7 = 0, // contiguous even SGPR pairs for nested ifs & loops
    max_exec_slots: u16 = 0,
    used_exec_slots: u16 = 0,
    sc_v0: u8 = 0, // even VGPR pair 0
    sc_v1: u8 = 0, // even VGPR pair 1
    sc_v2: u8 = 0, // even VGPR pair 2
    sc_v3: u8 = 0, // even VGPR pair 3 (only reserved for IEEE fdiv, exact u32 div/rem, or trace_waves)
    needs_sc_v3: bool = false,
    total_sgprs: u32 = 0,
    total_vgprs: u32 = 0,

    // Emitted machine code buffer (little-endian 32-bit dwords).
    code: std.ArrayListUnmanaged(u32) = .empty,
    block_code_off: []u32,
    emitted_blocks: []bool,

    // Pending `s_waitcnt` hazard state:
    // - LGKM (SMEM/LDS): conservative per-register + store-to-load flags (`lgkmcnt(0)`).
    // - VMEM (`global_load`/`global_store`): exact monotonic FIFO sequence numbers enabling
    //   deferred `s_waitcnt vmcnt(N)` (`0..62`) while falling back to `vmcnt(0)` whenever a
    //   `global_store` is ordered after a pending load.
    sgpr_lgkm_pending: [102]bool = @splat(false),
    vgpr_lgkm_pending: [256]bool = @splat(false),
    store_lgkm_pending: bool = false,
    any_lgkm_pending: bool = false,
    vmem_seq: u64 = 0,
    vmem_min_completed_seq: u64 = 0,
    vmem_store_seq: u64 = 0,
    vgpr_vmem_seq: [256]u64 = @splat(0),

    // Dedicated dominating SGPR holding `workgroup_size_x` (reserved iff any builtin needs it),
    // and flag enabling `enable_sgpr_workgroup_id_y` (`s5`) in the `.kd` descriptor.
    uses_wg_size_x: bool = false,
    uses_wg_id_y: bool = false,
    wg_size_x_sgpr: ?u7 = null,
    // Persistent SGPRs reserved strictly above scratch/exec/wg_size_x when `opts.trace_waves == true`.
    trace_tstart_sgpr: ?u7 = null,
    trace_hwid_sgpr: ?u7 = null,

    // Per-block active loop stack during emission.
    active_loops: std.ArrayListUnmanaged(LoopCtx) = .empty,
    // True while emitting a block inside a divergent loop (`div_loop_block[bb]`),
    // forcing `mask64` (`i1`) writes to preserve bits of already-exited inactive lanes.
    preserve_inactive_mask64: bool = false,

    const FusionKind = enum(u8) {
        none = 0,
        bfe_u32 = 1,
        mad_f32 = 2,
        global_addr = 3,
        shared_addr = 4,
        extract_hi32 = 5,
        pack_u64 = 6,
    };

    const FusionInfo = struct {
        kind: FusionKind = .none,
        op0: InstId = .none,
        op1: InstId = .none,
        op2: InstId = .none,
        imm_a: u8 = 0,
        imm_b: u8 = 0,
        byte_off: i32 = 0,
    };

    const AddrCacheKind = enum(u8) { none, addr64, saddr_shift32 };
    const AddrCache = struct {
        kind: AddrCacheKind = .none,
        s_base_reg: u8 = 0,
        idx_reg: u8 = 0,
        shift_k: u8 = 0,
    };

    const LoopCtx = struct {
        loop_id: LoopId,
        header: BlockId,
        exit_bb: BlockId,
        header_off: u32,
        saved_exec: ?u7,
        exit_patches: std.ArrayListUnmanaged(usize) = .empty,
    };

    fn init(
        gpa: Allocator,
        func: *const Func,
        cfg: *const Cfg,
        ipdom: []const u32,
        uni: *const gpu_uniformity.UniformityResult,
        shared_layout: *const SharedLayout,
        ptr_is_shared: []const bool,
        opts: EmitOptions,
    ) EmitError!Compiler {
        const num_insts: u32 = @intCast(func.insts.items.len);
        const num_blocks: u32 = @intCast(func.blocks.items.len);
        const num_loops = cfg.loops.len;

        const loop_plans = try gpa.alloc(LoopPlan, num_loops);
        errdefer gpa.free(loop_plans);
        const blk_wave_div = try gpa.alloc(bool, num_blocks);
        errdefer gpa.free(blk_wave_div);
        @memset(blk_wave_div, false);
        const val_wave_div = try gpa.alloc(bool, num_insts);
        errdefer gpa.free(val_wave_div);
        @memset(val_wave_div, false);
        const div_loop_block = try gpa.alloc(bool, num_blocks);
        errdefer gpa.free(div_loop_block);
        @memset(div_loop_block, false);

        const val_is_vgpr = try gpa.alloc(bool, num_insts);
        errdefer gpa.free(val_is_vgpr);
        @memset(val_is_vgpr, false);

        const locs = try gpa.alloc(ValLoc, num_insts);
        errdefer gpa.free(locs);
        @memset(locs, .{});

        const fused_into = try gpa.alloc(u32, num_insts);
        errdefer gpa.free(fused_into);
        @memset(fused_into, std.math.maxInt(u32));

        const fusions = try gpa.alloc(FusionInfo, num_insts);
        errdefer gpa.free(fusions);
        @memset(fusions, .{});

        const subreg_src = try gpa.alloc(u32, num_insts);
        errdefer gpa.free(subreg_src);
        @memset(subreg_src, std.math.maxInt(u32));

        const subreg_hi = try gpa.alloc(bool, num_insts);
        errdefer gpa.free(subreg_hi);
        @memset(subreg_hi, false);

        var total_blk_insts: usize = 0;
        for (func.blocks.items) |*blk| total_blk_insts += blk.insts.items.len;
        const sched_insts = try gpa.alloc(InstId, total_blk_insts);
        errdefer gpa.free(sched_insts);
        const sched_block_start = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(sched_block_start);
        const sched_block_len = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(sched_block_len);
        {
            var off: usize = 0;
            for (func.blocks.items, 0..) |*blk, bi| {
                sched_block_start[bi] = @intCast(off);
                sched_block_len[bi] = @intCast(blk.insts.items.len);
                @memcpy(sched_insts[off .. off + blk.insts.items.len], blk.insts.items);
                off += blk.insts.items.len;
            }
        }

        const block_start_pos = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(block_start_pos);
        const block_end_pos = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(block_end_pos);
        @memset(block_start_pos, 0);
        @memset(block_end_pos, 0);

        const inst_pos = try gpa.alloc(u32, num_insts);
        errdefer gpa.free(inst_pos);
        @memset(inst_pos, 0);

        const term_pos = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(term_pos);
        @memset(term_pos, 0);

        const block_code_off = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(block_code_off);
        @memset(block_code_off, 0);

        const emitted_blocks = try gpa.alloc(bool, num_blocks);
        errdefer gpa.free(emitted_blocks);
        @memset(emitted_blocks, false);

        return .{
            .gpa = gpa,
            .func = func,
            .cfg = cfg,
            .ipdom = ipdom,
            .uni = uni,
            .shared_slot_offsets = shared_layout.slot_offsets,
            .group_segment_size = shared_layout.total_bytes,
            .wg_bcast_lds_off = shared_layout.wg_bcast_off,
            .ptr_is_shared = ptr_is_shared,
            .opts = opts,
            .num_insts = num_insts,
            .num_blocks = num_blocks,
            .loop_plans = loop_plans,
            .blk_wave_div = blk_wave_div,
            .val_wave_div = val_wave_div,
            .div_loop_block = div_loop_block,
            .val_is_vgpr = val_is_vgpr,
            .locs = locs,
            .fused_into = fused_into,
            .fusions = fusions,
            .subreg_src = subreg_src,
            .subreg_hi = subreg_hi,
            .sched_insts = sched_insts,
            .sched_block_start = sched_block_start,
            .sched_block_len = sched_block_len,
            .block_start_pos = block_start_pos,
            .block_end_pos = block_end_pos,
            .inst_pos = inst_pos,
            .term_pos = term_pos,
            .block_code_off = block_code_off,
            .emitted_blocks = emitted_blocks,
        };
    }

    fn deinit(self: *Compiler) void {
        self.gpa.free(self.loop_plans);
        self.gpa.free(self.blk_wave_div);
        self.gpa.free(self.val_wave_div);
        self.gpa.free(self.div_loop_block);
        self.gpa.free(self.val_is_vgpr);
        self.gpa.free(self.locs);
        self.gpa.free(self.fused_into);
        self.gpa.free(self.fusions);
        self.gpa.free(self.subreg_src);
        self.gpa.free(self.subreg_hi);
        self.gpa.free(self.sched_insts);
        self.gpa.free(self.sched_block_start);
        self.gpa.free(self.sched_block_len);
        self.emit_order.deinit(self.gpa);
        self.gpa.free(self.block_start_pos);
        self.gpa.free(self.block_end_pos);
        self.gpa.free(self.inst_pos);
        self.gpa.free(self.term_pos);
        self.code.deinit(self.gpa);
        self.gpa.free(self.block_code_off);
        self.gpa.free(self.emitted_blocks);
        for (self.active_loops.items) |*lc| lc.exit_patches.deinit(self.gpa);
        self.active_loops.deinit(self.gpa);
    }

    inline fn blockInsts(self: *const Compiler, bb: BlockId) []const InstId {
        const bi = bb.index();
        const s = self.sched_block_start[bi];
        return self.sched_insts[s .. s + self.sched_block_len[bi]];
    }

    fn compile(self: *Compiler) EmitError!EmitResult {
        try self.analyzeLoopsAndUniformity();
        try self.scheduleBlockLoads();
        try self.computeStructuredOrder();
        try self.allocateRegistersWithDemotion();

        // Optional zero-sync Wave64 trace prologue: issue `s_memrealtime` asynchronously
        // (hidden behind the kernel's initial memory loads) and snapshot `HW_REG_HW_ID`.
        if (self.opts.trace_waves) {
            const trace_off_u64 = std.mem.alignForward(u64, self.opts.push_const_size, 8);
            if (trace_off_u64 + trace_trailer_bytes > (1 << 20)) {
                return failWhy(self.opts, error.InvalidPushConstantOffset, "trace trailer offset exceeds u20 SMEM range");
            }
            const t0 = self.trace_tstart_sgpr.?;
            const hwid = self.trace_hwid_sgpr.?;
            const rt = enc.smemMemRealTime(t0);
            try self.code.appendSlice(self.gpa, &rt);
            try self.code.append(self.gpa, enc.sopk(enc.Sopk.getreg_b32, hwid, enc.hwreg_hw_id));
        }

        // Preload `workgroup_size_x` once at kernel entry so it strictly dominates every use.
        if (self.wg_size_x_sgpr) |wg_s| {
            const w = enc.smemLoad(enc.Smem.load_dword, wg_s, sgpr_user_dispatch_lo, 4);
            try self.code.appendSlice(self.gpa, &w);
            self.markSgprLgkm(wg_s, 1);
            try self.waitSgpr(wg_s, 1);
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b32, wg_s, wg_s, enc.src_literal));
            try self.code.append(self.gpa, 0x0000_ffff);
        }

        // Emit structured control flow starting at bb0.
        try self.emitRegion(BlockId.fromIndex(0), null, null);
        try self.flushAllWaits();
        if (self.opts.trace_waves) {
            try self.emitTraceEpilogue();
        }
        try self.code.append(self.gpa, enc.sopp(enc.Sopp.endpgm, 0));

        const code_bytes_len = std.math.cast(u32, self.code.items.len * 4) orelse {
            return failWhy(self.opts, error.Unsupported, "code buffer exceeds u32");
        };
        const kernarg_size: u32 = if (self.opts.trace_waves)
            std.mem.alignForward(u32, self.opts.push_const_size, 8) + trace_trailer_bytes
        else
            self.opts.push_const_size;
        const hsaco = try buildHsacoElfWithAbi(
            self.gpa,
            self.opts.entry_name,
            self.code.items,
            kernarg_size,
            self.group_segment_size,
            self.total_vgprs,
            self.total_sgprs,
            self.uses_wg_id_y,
        );
        return .{
            .hsaco = hsaco,
            .vgpr_count = self.total_vgprs,
            .sgpr_count = self.total_sgprs,
            .group_segment_size = self.group_segment_size,
            .code_bytes = code_bytes_len,
        };
    }

    /// Emits the shared zero-sync Wave64 trace epilogue executed once per wave before `s_endpgm`.
    ///
    /// Uses only the 3 persistent trace SGPRs (`t0:t1`, `hwid`), the 4 dead scratch SGPRs
    /// (`sc_s0[0:1]`, `sc_s1[0:1]`), and the 7 dead scratch VGPRs (`sc_v0+0..6`).
    /// Writes via lane-0 `global_store_dwordx4 glc` through unified L2 so host reads of
    /// cached UMA `USERPTR` see every 32-byte `WaveRecord` immediately after the existing
    /// AQL completion signal release fence, with zero atomics and zero extra barriers.
    fn emitTraceEpilogue(self: *Compiler) EmitError!void {
        const trace_off: u20 = @intCast(std.mem.alignForward(u32, self.opts.push_const_size, 8));
        const t0: u7 = self.trace_tstart_sgpr.?;
        const t1: u7 = t0 + 1;
        const hwid: u7 = self.trace_hwid_sgpr.?;
        const a0: u7 = self.sc_s0;
        const a1: u7 = self.sc_s0 + 1;
        const b0: u7 = self.sc_s1;
        const b1: u7 = self.sc_s1 + 1;

        const v_off: u8 = self.sc_v0;
        const v_d0: u8 = self.sc_v0 + 1;
        const v_save_disp: u8 = self.sc_v0 + 5;
        const v_save_hwid: u8 = self.sc_v0 + 6;

        // Guarantee lane 0 is active even if user code terminated with `exec == 0`.
        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, enc.src_exec_lo, enc.inlineConst(1).?));

        // Capture end timestamp and load `trace_ptr` concurrently via SMEM.
        const rt_end = enc.smemMemRealTime(a0);
        try self.code.appendSlice(self.gpa, &rt_end);
        const ld_ptr = enc.smemLoad(enc.Smem.load_dwordx2, b0, sgpr_user_kernarg_lo, trace_off);
        try self.code.appendSlice(self.gpa, &ld_ptr);
        try self.code.append(self.gpa, enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0x3f, 7, 0)));

        // If `trace_ptr == 0`, tracing is dynamically disabled for this dispatch: skip cleanly.
        try self.code.append(self.gpa, enc.sopc(enc.Sopc.eq_u64, b0, enc.src_zero));
        const skip_br = try self.emitBranchPlaceholder(enc.Sopp.cbranch_scc1);

        // Stash `v_off = 0` and timestamps `{t_start_lo, t_start_hi, t_end_lo, t_end_hi}` in VGPRs,
        // freeing `s[t0:t1]` and `s[a0:a1]` to load the rest of the kernarg trailer.
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, v_off, enc.src_zero));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, v_d0 + 0, enc.sgpr(t0)));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, v_d0 + 1, enc.sgpr(t1)));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, v_d0 + 2, enc.sgpr(a0)));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, v_d0 + 3, enc.sgpr(a1)));

        // Load `[base_slot, dispatch_id]` into `s[t0:t1]` and `[grid_x, waves_per_wg]` into `s[a0:a1]`.
        const ld_slot_disp = enc.smemLoad(enc.Smem.load_dwordx2, t0, sgpr_user_kernarg_lo, trace_off + 8);
        try self.code.appendSlice(self.gpa, &ld_slot_disp);
        const ld_grid_wpw = enc.smemLoad(enc.Smem.load_dwordx2, a0, sgpr_user_kernarg_lo, trace_off + 16);
        try self.code.appendSlice(self.gpa, &ld_grid_wpw);
        try self.code.append(self.gpa, enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0x3f, 7, 0)));

        // Save `dispatch_id` and `hw_id` before reusing `t1` and `hwid` for slot math.
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, v_save_disp, enc.sgpr(t1)));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, v_save_hwid, enc.sgpr(hwid)));

        // `wg_id` -> `t1` (`wg_x + wg_y * grid_x` when 2D grid is enabled).
        if (self.uses_wg_id_y) {
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.mul_i32, t1, sgpr_sys_wg_id_y, a0));
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.add_u32, t1, t1, sgpr_sys_wg_id_x));
        } else {
            try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, t1, sgpr_sys_wg_id_x));
        }

        // `wave_in_wg` -> `a0` (constant `0` for <=64-thread workgroups; `local_id_x >> 6` otherwise).
        if (self.opts.workgroup_size[0] > 64) {
            try self.code.append(self.gpa, enc.vop1ReadFirstLane(a0, vgpr_sys_tid_x));
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.lshr_b32, a0, a0, enc.inlineConst(6).?));
        } else {
            try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, a0, enc.src_zero));
        }

        // `slot = base_slot + wg_id * waves_per_wg + wave_in_wg` -> `t0`.
        try self.code.append(self.gpa, enc.sop2(enc.Sop2.mul_i32, hwid, t1, a1));
        try self.code.append(self.gpa, enc.sop2(enc.Sop2.add_u32, hwid, hwid, a0));
        try self.code.append(self.gpa, enc.sop2(enc.Sop2.add_u32, t0, t0, hwid));

        // 64-bit byte address: `s[b0:b1] += slot * 32` (overflow-safe up to 128 GiB).
        try self.code.append(self.gpa, enc.sop2(enc.Sop2.lshr_b32, a1, t0, enc.inlineConst(27).?));
        try self.code.append(self.gpa, enc.sop2(enc.Sop2.lshl_b32, t0, t0, enc.inlineConst(5).?));
        try self.code.append(self.gpa, enc.sop2(enc.Sop2.add_u32, b0, b0, t0));
        try self.code.append(self.gpa, enc.sop2(enc.Sop2.addc_u32, b1, b1, a1));

        // Store bytes [16..31]: `{t_start_lo, t_start_hi, t_end_lo, t_end_hi}`.
        const st_hi = enc.globalStoreGlc(enc.Global.store_dwordx4, v_off, v_d0, b0, 16, true);
        try self.code.appendSlice(self.gpa, &st_hi);
        // GFX9 (`gfx90c`) wide-VMEM-store -> VALU WAR hazard: `global_store_dwordx4`
        // reads `v[v_d0:v_d0+3]` across multiple cycles, so insert one wait state
        // (`s_nop 0`) before VALU overwrites `v_d0+0`.
        try self.code.append(self.gpa, enc.sopp(enc.Sopp.nop, 0));

        // Populate bytes [0..15]: `{dispatch_id, wg_id, hw_id, wave_in_wg}` and store.
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, v_d0 + 0, enc.vgpr(v_save_disp)));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, v_d0 + 1, enc.sgpr(t1)));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, v_d0 + 2, enc.vgpr(v_save_hwid)));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, v_d0 + 3, enc.sgpr(a0)));
        const st_lo = enc.globalStoreGlc(enc.Global.store_dwordx4, v_off, v_d0, b0, 0, true);
        try self.code.appendSlice(self.gpa, &st_lo);

        try self.patchBranch(skip_br, self.code.items.len);
    }

    /// Computes backend wave-uniformity (`blk_wave_div`, `val_wave_div`) after static
    /// `gpu_uniformity.check()` has already validated barriers/collectives.
    ///
    /// Why: Unlike `gpu_uniformity` (which conservatively classifies every global load as
    /// `.divergent` for workgroup-barrier soundness), a non-atomic, non-volatile global load
    /// from a wave-uniform address inside wave-uniform control flow returns the exact same
    /// value for all active lanes in a Wave64 wavefront and can be broadcast into an SGPR via
    /// `v_readfirstlane_b32`, keeping downstream row bases and guards in SGPRs.
    fn analyzeWaveUniformity(self: *Compiler) Allocator.Error!void {
        // Seed intrinsically lane-varying sources.
        for (self.cfg.rpo) |bb| {
            for (self.func.blockConst(bb).insts.items) |iid| {
                const inst = self.func.instConst(iid);
                const seed_div = switch (inst.op) {
                    .gpu_builtin => switch (inst.data.gpu_builtin) {
                        .group_id_x, .group_id_y, .workgroup_size_x, .subgroup_size, .num_subgroups => false,
                        else => true,
                    },
                    .gpu_subgroup => true,
                    .gpu_atomic => !inst.data.gpu_atomic.flags.is_wg_uniform,
                    .load => self.ptr_is_shared[inst.data.load.ptr.index()] or
                        inst.data.load.flags.is_atomic or
                        inst.data.load.flags.is_volatile,
                    else => false,
                };
                if (seed_div) self.val_wave_div[iid.index()] = true;
            }
        }

        // Fixed-point propagation across operands, block params, hammock ipdom control
        // dependence, and divergent loop exits.
        var changed = true;
        var guard: usize = 0;
        const max_iters = @as(usize, self.num_insts) + @as(usize, self.num_blocks) + 16;
        while (changed and guard < max_iters) : (guard += 1) {
            changed = false;
            for (self.cfg.rpo) |bb| {
                const bi = bb.index();
                const b_div = self.blk_wave_div[bi];
                const blk = self.func.blockConst(bb);

                for (blk.insts.items) |iid| {
                    const inst = self.func.instConst(iid);
                    if (inst.op.isTerminator() or inst.ty == .void) continue;
                    if (self.val_wave_div[iid.index()]) continue;
                    if (inst.op == .iconst or inst.op == .fconst or inst.op == .undef) continue;

                    var is_div = false;
                    if (inst.op == .load) {
                        if (b_div or self.val_wave_div[inst.data.load.ptr.index()]) is_div = true;
                    } else {
                        const OCtx = struct { div: []const bool, hit: *bool };
                        var ocx: OCtx = .{ .div = self.val_wave_div, .hit = &is_div };
                        try self.func.forEachOperand(inst, &ocx, error{}, struct {
                            fn cb(x: *OCtx, op_id: InstId) error{}!void {
                                if (op_id == .none) return;
                                if (x.div[op_id.index()]) x.hit.* = true;
                            }
                        }.cb);
                    }
                    if (is_div) {
                        self.val_wave_div[iid.index()] = true;
                        changed = true;
                    }
                }

                const term_id = blk.terminator() orelse continue;
                const term = self.func.instConst(term_id);

                // Propagate edge args into target block parameters.
                const ECtx = struct { func: *const Func, div: []bool, b_div: bool, changed: *bool };
                var ecx: ECtx = .{ .func = self.func, .div = self.val_wave_div, .b_div = b_div, .changed = &changed };
                try self.func.forEachSuccEdge(term, &ecx, error{}, struct {
                    fn cb(x: *ECtx, tgt: BlockId, args_r: ExtraRange) error{}!void {
                        const args = x.func.extraInsts(args_r);
                        const params = x.func.blockConst(tgt).params.items;
                        for (params, args) |pid, aid| {
                            if (!x.div[pid.index()] and (x.b_div or x.div[aid.index()])) {
                                x.div[pid.index()] = true;
                                x.changed.* = true;
                            }
                        }
                    }
                }.cb);

                if (term.op == .br_if) {
                    const br = self.func.getBrIf(term.data.br_if.payload);
                    const cond_div = b_div or self.val_wave_div[term.data.br_if.cond.index()];
                    if (cond_div) {
                        const stop = self.ipdom[bi];
                        const succs = [_]BlockId{ br.then_bb, br.else_bb };
                        for (succs) |s| {
                            var cur: u32 = s.index();
                            var steps: u32 = 0;
                            while (cur != stop and cur < self.num_blocks and steps < self.num_blocks) : (steps += 1) {
                                if (!self.blk_wave_div[cur]) {
                                    self.blk_wave_div[cur] = true;
                                    changed = true;
                                }
                                cur = self.ipdom[cur];
                            }
                        }
                        if (stop < self.num_blocks) {
                            for (self.func.blockConst(BlockId.fromIndex(stop)).params.items) |pid| {
                                if (!self.val_wave_div[pid.index()]) {
                                    self.val_wave_div[pid.index()] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }

            // If any loop exit condition is wave-divergent, every block inside that loop
            // executes under narrowing `exec` and its exit block params are wave-divergent.
            for (self.cfg.loops, 0..) |lp, li| {
                const loop_blocks = self.cfg.loop_blocks_buf[lp.blocks_start .. lp.blocks_start + lp.blocks_len];
                var exit_div = false;
                var exit_bb: BlockId = .none;
                for (loop_blocks) |lb| {
                    const tid = self.func.blockConst(lb).terminator() orelse continue;
                    const term = self.func.instConst(tid);
                    const LCtx = struct { c: *Compiler, li: usize, lb: BlockId, term: *const Inst, exit_div: *bool, exit_bb: *BlockId };
                    var lcx: LCtx = .{ .c = self, .li = li, .lb = lb, .term = term, .exit_div = &exit_div, .exit_bb = &exit_bb };
                    try self.func.forEachSuccEdge(term, &lcx, error{}, struct {
                        fn cb(x: *LCtx, tgt: BlockId, _: ExtraRange) error{}!void {
                            if (x.c.isInLoop(tgt, x.li)) return;
                            x.exit_bb.* = tgt;
                            if (x.c.blk_wave_div[x.lb.index()]) {
                                x.exit_div.* = true;
                            } else if (x.term.op == .br_if and x.c.val_wave_div[x.term.data.br_if.cond.index()]) {
                                x.exit_div.* = true;
                            }
                        }
                    }.cb);
                }
                if (exit_div) {
                    for (loop_blocks) |lb| {
                        if (!self.blk_wave_div[lb.index()]) {
                            self.blk_wave_div[lb.index()] = true;
                            changed = true;
                        }
                    }
                    if (exit_bb != .none) {
                        for (self.func.blockConst(exit_bb).params.items) |pid| {
                            if (!self.val_wave_div[pid.index()]) {
                                self.val_wave_div[pid.index()] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Discovers single-exit metadata for every natural loop and computes `val_is_vgpr`
    /// flags so divergent values/phis reside in VGPRs while wave-uniform values (including
    /// uniform-address global loads and pure uniform math inside divergent blocks) stay in SGPRs.
    fn analyzeLoopsAndUniformity(self: *Compiler) EmitError!void {
        try self.analyzeWaveUniformity();

        // Compute loop exit blocks and whether each loop has a divergent exit condition.
        for (self.cfg.loops, 0..) |lp, li| {
            const loop_blocks = self.cfg.loop_blocks_buf[lp.blocks_start .. lp.blocks_start + lp.blocks_len];
            var exit_bb: BlockId = .none;
            var exit_divergent = false;
            var exit_in_header = false;

            for (loop_blocks) |bb| {
                const term_id = self.func.blockConst(bb).terminator() orelse continue;
                const term = self.func.instConst(term_id);
                const CheckCtx = struct {
                    c: *Compiler,
                    loop_id: usize,
                    src_bb: BlockId,
                    term: *const Inst,
                    exit_bb: *BlockId,
                    exit_divergent: *bool,
                    exit_in_header: *bool,
                };
                var ctx: CheckCtx = .{
                    .c = self,
                    .loop_id = li,
                    .src_bb = bb,
                    .term = term,
                    .exit_bb = &exit_bb,
                    .exit_divergent = &exit_divergent,
                    .exit_in_header = &exit_in_header,
                };
                try self.func.forEachSuccEdge(term, &ctx, EmitError, struct {
                    fn cb(cx: *CheckCtx, tgt: BlockId, _: ExtraRange) EmitError!void {
                        if (cx.c.isInLoop(tgt, cx.loop_id)) return;
                        if (cx.exit_bb.* == .none) {
                            cx.exit_bb.* = tgt;
                        } else if (cx.exit_bb.* != tgt) {
                            return failWhy(cx.c.opts, error.Unsupported, "multi-exit loop unsupported");
                        }
                        if (cx.src_bb == cx.c.cfg.loops[cx.loop_id].header) {
                            cx.exit_in_header.* = true;
                        }
                        if (cx.c.blk_wave_div[cx.src_bb.index()]) {
                            cx.exit_divergent.* = true;
                        } else if (cx.term.op == .br_if) {
                            if (cx.c.val_wave_div[cx.term.data.br_if.cond.index()]) {
                                cx.exit_divergent.* = true;
                            }
                        }
                    }
                }.cb);
            }
            if (exit_bb == .none) {
                return failWhy(self.opts, error.Unsupported, "infinite loop unsupported");
            }
            // Reject headers where both `br_if` arms remain inside the loop (matches `emitLoop`).
            if (self.func.blockConst(lp.header).terminator()) |hdr_tid| {
                const hdr_term = self.func.instConst(hdr_tid);
                if (hdr_term.op == .br_if) {
                    const hbr = self.func.getBrIf(hdr_term.data.br_if.payload);
                    const then_in = self.isInLoop(hbr.then_bb, li);
                    const else_in = self.isInLoop(hbr.else_bb, li);
                    if (then_in == else_in) {
                        return failWhy(self.opts, error.Unsupported, "complex loop header branch unsupported");
                    }
                }
            }
            self.loop_plans[li] = .{
                .header = lp.header,
                .exit_bb = exit_bb,
                .divergent = exit_divergent,
                .exit_in_header = exit_in_header,
            };
            if (exit_divergent) {
                for (loop_blocks) |bb| {
                    self.div_loop_block[bb.index()] = true;
                }
            }
        }

        // Fixed-point propagation of `val_is_vgpr`:
        // - Block params in divergent blocks/loops or with divergent values must be VGPRs.
        // - Inline constants (`.imm_inline32`) never allocate SGPRs or VGPRs.
        // - Global loads at wave-uniform addresses in wave-uniform blocks promote to SGPRs
        //   via `v_readfirstlane_b32`, while pure scalar-capable ops with uniform operands
        //   remain SGPRs even inside divergent control flow.
        for (self.cfg.rpo) |bb| {
            const bi = bb.index();
            const blk_div = self.blk_wave_div[bi] or self.div_loop_block[bi];
            const blk = self.func.blockConst(bb);
            for (blk.params.items) |pid| {
                const p = self.func.instConst(pid);
                if (p.ty == .i1) continue; // always `mask64` SGPR pair
                if (blk_div or self.val_wave_div[pid.index()]) {
                    self.val_is_vgpr[pid.index()] = true;
                }
            }
            for (blk.insts.items) |iid| {
                const inst = self.func.instConst(iid);
                if (inst.op == .gpu_builtin) {
                    switch (inst.data.gpu_builtin) {
                        .workgroup_size_x, .global_id_x, .num_subgroups => self.uses_wg_size_x = true,
                        .group_id_y => self.uses_wg_id_y = true,
                        else => {},
                    }
                }
                if (inst.op == .fdiv or inst.op == .div_u or inst.op == .rem_u) {
                    self.needs_sc_v3 = true;
                }
                if (inst.ty == .void or inst.ty == .i1) continue;
                if (inlineConstLoc(inst) != null) continue;
                if (inst.op == .load) {
                    const is_uniform_global_load = !self.ptr_is_shared[inst.data.load.ptr.index()] and
                        !blk_div and
                        !self.val_wave_div[iid.index()];
                    if (!is_uniform_global_load) self.val_is_vgpr[iid.index()] = true;
                    continue;
                }
                const force_vgpr = self.val_wave_div[iid.index()] or
                    switch (inst.op) {
                        .gpu_subgroup, .gpu_pk_fma_f16, .int_to_float_s, .int_to_float_u, .f16_to_f32, .float_to_int_s, .float_to_int_u, .fsqrt, .fexp, .fadd, .fsub, .fmul, .fdiv, .fneg, .fabs, .fma, .fmin, .fmax, .div_u, .rem_u => true,
                        .gpu_atomic => !inst.data.gpu_atomic.flags.is_wg_uniform,
                        .mul => inst.ty == .i64,
                        .gpu_builtin => switch (inst.data.gpu_builtin) {
                            .global_id_x, .local_id_x, .subgroup_lane_id, .subgroup_id => true,
                            else => false,
                        },
                        else => false,
                    };
                if (force_vgpr) self.val_is_vgpr[iid.index()] = true;
            }
        }
        try self.propagateVgprClasses();
    }

    /// Fixed-point propagation of `val_is_vgpr`: any non-uniform-load instruction or block
    /// parameter reading a VGPR operand must itself reside in a VGPR (except `.i1` masks).
    fn propagateVgprClasses(self: *Compiler) Allocator.Error!void {
        var changed = true;
        var guard: usize = 0;
        while (changed and guard < @as(usize, self.num_insts) + 4) : (guard += 1) {
            changed = false;
            for (self.cfg.rpo) |bb| {
                const bi = bb.index();
                const blk_div = self.blk_wave_div[bi] or self.div_loop_block[bi];
                const term_id = self.func.blockConst(bb).terminator() orelse continue;
                const term = self.func.instConst(term_id);
                // First propagate through non-terminator instructions.
                for (self.func.blockConst(bb).insts.items) |iid| {
                    const inst = self.func.instConst(iid);
                    if (inst.op.isTerminator() or inst.ty == .void or inst.ty == .i1) continue;
                    if (self.val_is_vgpr[iid.index()]) continue;
                    if (inlineConstLoc(inst) != null) continue;
                    // Wave-uniform global loads broadcast via `v_readfirstlane_b32`, so a
                    // wave-uniform `vgpr64` address (e.g. from `i64` mul) still produces an SGPR.
                    if (inst.op == .load and !self.ptr_is_shared[inst.data.load.ptr.index()] and !blk_div and !self.val_wave_div[iid.index()]) {
                        continue;
                    }
                    var any_v = false;
                    const Ctx = struct { c: *Compiler, any_v: *bool };
                    var cx: Ctx = .{ .c = self, .any_v = &any_v };
                    try self.func.forEachOperand(inst, &cx, error{}, struct {
                        fn cb(x: *Ctx, op_id: InstId) error{}!void {
                            if (op_id == .none) return;
                            if (x.c.val_is_vgpr[op_id.index()]) x.any_v.* = true;
                        }
                    }.cb);
                    if (any_v) {
                        self.val_is_vgpr[iid.index()] = true;
                        changed = true;
                    }
                }
                const ECtx = struct { c: *Compiler, changed: *bool };
                var ecx: ECtx = .{ .c = self, .changed = &changed };
                try self.func.forEachSuccEdge(term, &ecx, error{}, struct {
                    fn cb(x: *ECtx, tgt: BlockId, args_r: ExtraRange) error{}!void {
                        const args = x.c.func.extraInsts(args_r);
                        const params = x.c.func.blockConst(tgt).params.items;
                        for (params, args) |pid, aid| {
                            if (x.c.func.instConst(pid).ty == .i1) continue;
                            if (!x.c.val_is_vgpr[pid.index()] and x.c.val_is_vgpr[aid.index()]) {
                                x.c.val_is_vgpr[pid.index()] = true;
                                x.changed.* = true;
                            }
                        }
                    }
                }.cb);
            }
        }
    }

    /// Returns true for pure, non-trapping integer/pointer address-computation opcodes
    /// safe to hoist together with an independent vector `global_load` inside a pure segment.
    fn isHoistableAddrOp(op: ir.Opcode) bool {
        return switch (op) {
            .iconst,
            .fconst,
            .add,
            .sub,
            .mul,
            .bit_and,
            .bit_or,
            .bit_xor,
            .shl,
            .shr_u,
            .shr_s,
            .neg,
            .bit_not,
            .ptr_add,
            .zext,
            .sext,
            .trunc,
            .bitcast,
            .ptr_to_int,
            .int_to_ptr,
            .select,
            => true,
            else => false,
        };
    }

    /// Alias-safe, bounded-window intra-block VMEM load-hoisting scheduler.
    ///
    /// Why: Unrolled kernels (e.g. `x[0..7]` sum + 8-row Q4_0 GEMV) naturally interleave
    /// each `global_load` with its immediate consumer (`load x0; sum += x0; load x1; ...`),
    /// serializing DRAM fetches into 1-to-1 `s_waitcnt vmcnt(0)` stalls. Partitioning each
    /// basic block at memory/control barriers (`store`, `gpu_barrier`, `gpu_subgroup`,
    /// `gpu_atomic`, `.shared` loads, uniform SGPR loads) and hoisting up to `max_hoist_window`
    /// independent vector `global_load`s (along with their pure address chains) ahead of
    /// consumers unlocks hardware memory-level parallelism and deferred `s_waitcnt vmcnt(N)`
    /// without blowing up VGPR pressure.
    fn scheduleBlockLoads(self: *Compiler) Allocator.Error!void {
        const max_hoist_window: u32 = 8;
        const max_addr_chain_ops: usize = 24;

        const inst_to_seg = try self.gpa.alloc(u32, self.num_insts);
        defer self.gpa.free(inst_to_seg);
        @memset(inst_to_seg, std.math.maxInt(u32));

        var out_buf: std.ArrayListUnmanaged(InstId) = .empty;
        defer out_buf.deinit(self.gpa);
        var is_vload: std.ArrayListUnmanaged(bool) = .empty;
        defer is_vload.deinit(self.gpa);
        var emitted: std.ArrayListUnmanaged(bool) = .empty;
        defer emitted.deinit(self.gpa);
        var load_consumed: std.ArrayListUnmanaged(bool) = .empty;
        defer load_consumed.deinit(self.gpa);
        var dep_stack: std.ArrayListUnmanaged(u32) = .empty;
        defer dep_stack.deinit(self.gpa);
        var dep_list: std.ArrayListUnmanaged(u32) = .empty;
        defer dep_list.deinit(self.gpa);

        for (self.cfg.rpo) |bb| {
            const bi = bb.index();
            const b_start = self.sched_block_start[bi];
            const b_len = self.sched_block_len[bi];
            if (b_len <= 2) continue;
            const orig = self.sched_insts[b_start .. b_start + b_len];

            // Exclude trailing terminator from scheduling.
            var non_term_len: usize = orig.len;
            if (non_term_len > 0 and self.func.instConst(orig[non_term_len - 1]).op.isTerminator()) {
                non_term_len -= 1;
            }
            if (non_term_len <= 2) continue;

            out_buf.clearRetainingCapacity();
            try out_buf.ensureTotalCapacity(self.gpa, orig.len);

            var seg_start: usize = 0;
            while (seg_start < non_term_len) {
                // Find end of pure segment (stop at any store, barrier, subgroup, atomic, shared/uniform load, or trap).
                var seg_end: usize = seg_start;
                var vload_count: usize = 0;
                while (seg_end < non_term_len) : (seg_end += 1) {
                    const iid = orig[seg_end];
                    const inst = self.func.instConst(iid);
                    const is_barrier = switch (inst.op) {
                        .store, .gpu_barrier, .gpu_subgroup, .gpu_atomic, .trap, .unreach => true,
                        .load => self.ptr_is_shared[inst.data.load.ptr.index()] or
                            !self.val_is_vgpr[iid.index()] or
                            inst.data.load.flags.is_atomic or
                            inst.data.load.flags.is_volatile,
                        else => false,
                    };
                    if (is_barrier) break;
                    if (inst.op == .load) vload_count += 1;
                }

                const seg = orig[seg_start..seg_end];
                if (vload_count >= 2) {
                    const m = seg.len;
                    is_vload.clearRetainingCapacity();
                    emitted.clearRetainingCapacity();
                    load_consumed.clearRetainingCapacity();
                    try is_vload.resize(self.gpa, m);
                    try emitted.resize(self.gpa, m);
                    try load_consumed.resize(self.gpa, m);
                    @memset(emitted.items, false);
                    @memset(load_consumed.items, false);

                    for (seg, 0..) |iid, idx| {
                        inst_to_seg[iid.index()] = @intCast(idx);
                        is_vload.items[idx] = self.func.instConst(iid).op == .load;
                    }

                    var in_flight: u32 = 0;

                    for (0..m) |cursor| {
                        if (emitted.items[cursor]) continue;

                        // Check if `seg[cursor]` is a load or consumes an emitted unconsumed load.
                        var triggers_hoist = is_vload.items[cursor];
                        if (!triggers_hoist) {
                            const c_inst = self.func.instConst(seg[cursor]);
                            const CheckUse = struct {
                                map: []const u32,
                                is_vl: []const bool,
                                em: []const bool,
                                cons: []const bool,
                                hit: *bool,
                            };
                            var cu: CheckUse = .{
                                .map = inst_to_seg,
                                .is_vl = is_vload.items,
                                .em = emitted.items,
                                .cons = load_consumed.items,
                                .hit = &triggers_hoist,
                            };
                            try self.func.forEachOperand(c_inst, &cu, error{}, struct {
                                fn cb(x: *CheckUse, op_id: InstId) error{}!void {
                                    if (op_id == .none) return;
                                    const si = x.map[op_id.index()];
                                    if (si != std.math.maxInt(u32) and x.is_vl[si] and x.em[si] and !x.cons[si]) {
                                        x.hit.* = true;
                                    }
                                }
                            }.cb);
                        }

                        if (triggers_hoist) {
                            // Before stalling on a consumer, hoist ready independent loads up to `max_hoist_window`.
                            var cand: usize = cursor;
                            while (in_flight < max_hoist_window and cand < m) : (cand += 1) {
                                if (emitted.items[cand] or !is_vload.items[cand]) continue;

                                // Collect transitive unemitted dependencies of `cand` within `seg`.
                                dep_stack.clearRetainingCapacity();
                                dep_list.clearRetainingCapacity();
                                var hoistable = true;

                                const ld_inst = self.func.instConst(seg[cand]);
                                const ptr_si = inst_to_seg[ld_inst.data.load.ptr.index()];
                                if (ptr_si != std.math.maxInt(u32) and !emitted.items[ptr_si]) {
                                    try dep_stack.append(self.gpa, ptr_si);
                                }
                                while (dep_stack.pop()) |di| {
                                    if (emitted.items[di]) continue;
                                    // Avoid duplicate visits in DAG address expressions.
                                    var dup = false;
                                    for (dep_list.items) |prev| {
                                        if (prev == di) {
                                            dup = true;
                                            break;
                                        }
                                    }
                                    if (dup) continue;
                                    const d_inst = self.func.instConst(seg[di]);
                                    if (!isHoistableAddrOp(d_inst.op) or dep_list.items.len >= max_addr_chain_ops) {
                                        hoistable = false;
                                        break;
                                    }
                                    try dep_list.append(self.gpa, di);
                                    const PushDep = struct {
                                        gpa: Allocator,
                                        map: []const u32,
                                        em: []const bool,
                                        st: *std.ArrayListUnmanaged(u32),
                                    };
                                    var pd: PushDep = .{ .gpa = self.gpa, .map = inst_to_seg, .em = emitted.items, .st = &dep_stack };
                                    try self.func.forEachOperand(d_inst, &pd, Allocator.Error, struct {
                                        fn cb(x: *PushDep, op_id: InstId) Allocator.Error!void {
                                            if (op_id == .none) return;
                                            const si = x.map[op_id.index()];
                                            if (si != std.math.maxInt(u32) and !x.em[si]) {
                                                try x.st.append(x.gpa, si);
                                            }
                                        }
                                    }.cb);
                                }
                                if (!hoistable) continue;

                                // Emit address dependencies in original SSA topological order, then emit the load.
                                std.mem.sort(u32, dep_list.items, {}, std.sort.asc(u32));
                                for (dep_list.items) |di| {
                                    if (!emitted.items[di]) {
                                        emitted.items[di] = true;
                                        out_buf.appendAssumeCapacity(seg[di]);
                                    }
                                }
                                emitted.items[cand] = true;
                                out_buf.appendAssumeCapacity(seg[cand]);
                                in_flight += 1;
                            }
                        }

                        if (emitted.items[cursor]) continue;

                        // Emit `seg[cursor]` and mark any consumed unconsumed loads.
                        emitted.items[cursor] = true;
                        out_buf.appendAssumeCapacity(seg[cursor]);
                        const cur_inst = self.func.instConst(seg[cursor]);
                        const MarkCons = struct {
                            map: []const u32,
                            is_vl: []const bool,
                            cons: []bool,
                            in_fl: *u32,
                        };
                        var mc: MarkCons = .{
                            .map = inst_to_seg,
                            .is_vl = is_vload.items,
                            .cons = load_consumed.items,
                            .in_fl = &in_flight,
                        };
                        try self.func.forEachOperand(cur_inst, &mc, error{}, struct {
                            fn cb(x: *MarkCons, op_id: InstId) error{}!void {
                                if (op_id == .none) return;
                                const si = x.map[op_id.index()];
                                if (si != std.math.maxInt(u32) and x.is_vl[si] and !x.cons[si]) {
                                    x.cons[si] = true;
                                    if (x.in_fl.* > 0) x.in_fl.* -= 1;
                                }
                            }
                        }.cb);
                        if (is_vload.items[cursor]) in_flight += 1;
                    }

                    // Clean up `inst_to_seg` entries touched by this segment.
                    for (seg) |iid| inst_to_seg[iid.index()] = std.math.maxInt(u32);
                } else {
                    out_buf.appendSliceAssumeCapacity(seg);
                }

                if (seg_end < non_term_len) {
                    out_buf.appendAssumeCapacity(orig[seg_end]);
                    seg_start = seg_end + 1;
                } else {
                    break;
                }
            }

            if (non_term_len < orig.len) {
                out_buf.appendAssumeCapacity(orig[non_term_len]);
            }
            assert(out_buf.items.len == orig.len);
            @memcpy(orig, out_buf.items);
        }
    }

    fn isInLoop(self: *const Compiler, bb: BlockId, target_loop_idx: usize) bool {
        var cur = self.cfg.block_loop[bb.index()];
        while (cur != .none) {
            if (cur.index() == target_loop_idx) return true;
            cur = self.cfg.loops[cur.index()].parent;
        }
        return false;
    }

    fn headerLoopId(self: *const Compiler, bb: BlockId) ?LoopId {
        const lid = self.cfg.block_loop[bb.index()];
        if (lid == .none) return null;
        if (self.cfg.loops[lid.index()].header == bb) return lid;
        return null;
    }

    /// Simulates structured region traversal to obtain the exact flat emission order
    /// and the maximum number of simultaneously live `saved_exec` SGPR pairs needed.
    fn computeStructuredOrder(self: *Compiler) EmitError!void {
        const visited = try self.gpa.alloc(bool, self.num_blocks);
        defer self.gpa.free(visited);
        @memset(visited, false);

        try self.planRegion(BlockId.fromIndex(0), null, null, 0, 0, visited);

        // Assign monotonic linear positions to every block and instruction in emit order.
        var pos: u32 = 1; // Reserve 0 as "unassigned".
        for (self.emit_order.items) |bb| {
            const bi = bb.index();
            self.block_start_pos[bi] = pos;
            const blk = self.func.blockConst(bb);
            for (blk.params.items) |pid| {
                self.inst_pos[pid.index()] = pos;
                pos += 1;
            }
            for (self.blockInsts(bb)) |iid| {
                self.inst_pos[iid.index()] = pos;
                pos += 1;
            }
            self.term_pos[bi] = if (pos > self.block_start_pos[bi]) pos - 1 else pos;
            self.block_end_pos[bi] = pos;
        }
    }

    fn planRegion(
        self: *Compiler,
        entry: BlockId,
        stop_bb: ?BlockId,
        active_loop: ?LoopId,
        exec_depth: u16,
        div_if_depth: u16,
        visited: []bool,
    ) EmitError!void {
        var cur: BlockId = entry;
        while (true) {
            if (stop_bb) |s| {
                if (cur == s) return;
            }
            // Any revisit of a non-stop block indicates a shared non-hammock DAG node
            // (e.g. short-circuit `c1 || c2` or an early-return path sharing an exit block).
            if (visited[cur.index()]) {
                return failWhy(self.opts, error.Unsupported, "non-hammock shared block unsupported");
            }

            // Check if entering a new natural loop (not the one already enclosing this call).
            if (self.headerLoopId(cur)) |lid| {
                if (active_loop == null or active_loop.?.index() != lid.index()) {
                    const lp = self.loop_plans[lid.index()];
                    const next_depth = exec_depth + @intFromBool(lp.divergent);
                    if (next_depth > self.max_exec_slots) self.max_exec_slots = next_depth;
                    try self.planLoopBody(lid, next_depth, visited);
                    cur = lp.exit_bb;
                    if (active_loop) |outer_lid| {
                        const outer_lp = self.loop_plans[outer_lid.index()];
                        if (cur == outer_lp.header or cur == outer_lp.exit_bb) {
                            if (div_if_depth > 0) {
                                return failWhy(self.opts, error.Unsupported, "break/continue inside divergent if unsupported");
                            }
                            return;
                        }
                    }
                    continue;
                }
            }

            visited[cur.index()] = true;
            try self.emit_order.append(self.gpa, cur);

            const term_id = self.func.blockConst(cur).terminator() orelse return;
            const term = self.func.instConst(term_id);
            switch (term.op) {
                .ret, .trap, .unreach => return,
                .jmp => {
                    const tgt = term.data.jmp.target;
                    if (active_loop) |lid| {
                        const is_loop_ctrl = tgt == self.cfg.loops[lid.index()].header or tgt == self.loop_plans[lid.index()].exit_bb;
                        if (is_loop_ctrl) {
                            if (div_if_depth > 0) {
                                return failWhy(self.opts, error.Unsupported, "break/continue inside divergent if unsupported");
                            }
                            return;
                        }
                    }
                    cur = tgt;
                },
                .br_if => {
                    const br = self.func.getBrIf(term.data.br_if.payload);
                    if (active_loop) |lid| {
                        const lp = self.loop_plans[lid.index()];
                        const then_in = self.isInLoop(br.then_bb, lid.index());
                        const else_in = self.isInLoop(br.else_bb, lid.index());
                        if (then_in != else_in) {
                            if (div_if_depth > 0) {
                                return failWhy(self.opts, error.Unsupported, "break/continue inside divergent if unsupported");
                            }
                            const exit_args = self.func.extraInsts(if (then_in) br.else_args else br.then_args);
                            if (lp.divergent and exit_args.len > 0) {
                                if (exec_depth + 1 > self.max_exec_slots) self.max_exec_slots = exec_depth + 1;
                            }
                            const stay_bb = if (then_in) br.then_bb else br.else_bb;
                            if (stay_bb == lp.header) return;
                            cur = stay_bb;
                            continue;
                        }
                    }

                    const ipd_u32 = self.ipdom[cur.index()];
                    const merge_bb: ?BlockId = if (ipd_u32 < self.num_blocks) BlockId.fromIndex(ipd_u32) else null;
                    if (active_loop) |lid| {
                        if (merge_bb) |mb| {
                            if (!self.isInLoop(mb, lid.index())) {
                                return failWhy(self.opts, error.Unsupported, "loop-exiting hammock unsupported");
                            }
                        }
                    }
                    const cond_div = self.val_wave_div[term.data.br_if.cond.index()] or
                        self.blk_wave_div[cur.index()];
                    const inner_stop = merge_bb orelse stop_bb;
                    const then_has_ret = try self.regionMayReturn(br.then_bb, inner_stop);
                    const need_else = (br.else_bb != merge_bb and br.else_bb != br.then_bb) or
                        self.func.extraInsts(br.else_args).len > 0;
                    const extra_exec: u16 = if (cond_div) (if (then_has_ret and need_else) @as(u16, 2) else 1) else 0;
                    const next_depth = exec_depth + extra_exec;
                    if (next_depth > self.max_exec_slots) self.max_exec_slots = next_depth;
                    const next_div_if = div_if_depth + @intFromBool(cond_div);

                    if (br.then_bb != merge_bb) {
                        try self.planRegion(br.then_bb, inner_stop, active_loop, next_depth, next_div_if, visited);
                    }
                    if (br.else_bb != merge_bb and br.else_bb != br.then_bb) {
                        try self.planRegion(br.else_bb, inner_stop, active_loop, next_depth, next_div_if, visited);
                    }
                    if (merge_bb) |mb| {
                        cur = mb;
                        if (active_loop) |lid| {
                            const lp = self.loop_plans[lid.index()];
                            if (cur == lp.header or cur == lp.exit_bb) {
                                if (div_if_depth > 0) {
                                    return failWhy(self.opts, error.Unsupported, "break/continue inside divergent if unsupported");
                                }
                                return;
                            }
                        }
                        continue;
                    }
                    return;
                },
                else => return failWhy(self.opts, error.Unsupported, "unsupported terminator"),
            }
        }
    }

    fn planLoopBody(self: *Compiler, lid: LoopId, exec_depth: u16, visited: []bool) EmitError!void {
        const lp = self.loop_plans[lid.index()];
        const header = lp.header;
        if (visited[header.index()]) {
            return failWhy(self.opts, error.Unsupported, "non-hammock shared loop header unsupported");
        }
        visited[header.index()] = true;
        try self.emit_order.append(self.gpa, header);

        const term_id = self.func.blockConst(header).terminator() orelse return;
        const term = self.func.instConst(term_id);
        switch (term.op) {
            .jmp => {
                if (term.data.jmp.target != header and term.data.jmp.target != lp.exit_bb) {
                    try self.planRegion(term.data.jmp.target, header, lid, exec_depth, 0, visited);
                }
            },
            .br_if => {
                const br = self.func.getBrIf(term.data.br_if.payload);
                const then_in = self.isInLoop(br.then_bb, lid.index());
                const else_in = self.isInLoop(br.else_bb, lid.index());
                if (then_in != else_in) {
                    const exit_args = self.func.extraInsts(if (then_in) br.else_args else br.then_args);
                    if (lp.divergent and exit_args.len > 0) {
                        if (exec_depth + 1 > self.max_exec_slots) self.max_exec_slots = exec_depth + 1;
                    }
                    const stay_bb = if (then_in) br.then_bb else br.else_bb;
                    if (stay_bb != header) {
                        try self.planRegion(stay_bb, header, lid, exec_depth, 0, visited);
                    }
                } else {
                    return failWhy(self.opts, error.Unsupported, "complex loop header branch unsupported");
                }
            },
            else => return failWhy(self.opts, error.Unsupported, "unsupported loop header terminator"),
        }
    }

    /// Returns conservative count of known leading zero bits (`0..32`) for a 32-bit SSA value,
    /// optionally tightening the bound using dominating single-predecessor unsigned branch guards
    /// in `ctx_bb` (e.g. `kk < 16` in a loop body).
    fn knownLeadingZeros32(self: *const Compiler, iid: InstId, depth: u8, ctx_bb: ?BlockId) u8 {
        if (iid == .none or depth == 0) return 0;
        const inst = self.func.instConst(iid);
        if (inst.ty != .i32) return 0;
        const guard_lz: u8 = if (ctx_bb) |cbb| self.branchUpperBoundLz32(iid, cbb) else 0;
        const op_lz: u8 = switch (inst.op) {
            .iconst => @intCast(@clz(@as(u32, @truncate(inst.data.imm64)))),
            .shl => blk: {
                const b = self.func.instConst(inst.data.bin.b);
                if (b.op == .iconst and b.data.imm64 < 32) {
                    const sh: u8 = @intCast(b.data.imm64);
                    const la = self.knownLeadingZeros32(inst.data.bin.a, depth - 1, ctx_bb);
                    break :blk if (la > sh) la - sh else 0;
                }
                break :blk 0;
            },
            .shr_u => blk: {
                const b = self.func.instConst(inst.data.bin.b);
                if (b.op == .iconst and b.data.imm64 < 32) {
                    const sh: u8 = @intCast(b.data.imm64);
                    break :blk @min(@as(u8, 32), self.knownLeadingZeros32(inst.data.bin.a, depth - 1, ctx_bb) + sh);
                }
                break :blk 0;
            },
            .bit_and => @max(
                self.knownLeadingZeros32(inst.data.bin.a, depth - 1, ctx_bb),
                self.knownLeadingZeros32(inst.data.bin.b, depth - 1, ctx_bb),
            ),
            .zext => switch (self.func.instConst(inst.data.un.a).ty) {
                .i1 => 31,
                .i8 => 24,
                .i16 => 16,
                else => 0,
            },
            .add => blk: {
                const la = self.knownLeadingZeros32(inst.data.bin.a, depth - 1, ctx_bb);
                const lb = self.knownLeadingZeros32(inst.data.bin.b, depth - 1, ctx_bb);
                const m = @min(la, lb);
                break :blk if (m > 0) m - 1 else 0;
            },
            .mul => blk: {
                const la = self.knownLeadingZeros32(inst.data.bin.a, depth - 1, ctx_bb);
                const lb = self.knownLeadingZeros32(inst.data.bin.b, depth - 1, ctx_bb);
                if (la == 32 or lb == 32) break :blk 32;
                // a < 2^(32-la), b < 2^(32-lb) => a*b < 2^(64-la-lb).
                const sum: u16 = @as(u16, la) + @as(u16, lb);
                break :blk if (sum > 32) @intCast(sum - 32) else 0;
            },
            .div_u => blk: {
                const b = self.func.instConst(inst.data.bin.b);
                if (b.op == .iconst and b.data.imm64 >= 1 and b.data.imm64 <= std.math.maxInt(u32)) {
                    const d: u32 = @truncate(b.data.imm64);
                    const la = self.knownLeadingZeros32(inst.data.bin.a, depth - 1, ctx_bb);
                    if (la == 32) break :blk 32;
                    const max_a: u32 = @intCast((@as(u64, 1) << @intCast(32 - la)) - 1);
                    break :blk @intCast(@clz(max_a / d));
                }
                break :blk 0;
            },
            .rem_u => blk: {
                const b = self.func.instConst(inst.data.bin.b);
                if (b.op == .iconst and b.data.imm64 >= 1 and b.data.imm64 <= std.math.maxInt(u32)) {
                    const d: u32 = @truncate(b.data.imm64);
                    break :blk @intCast(@clz(d - 1));
                }
                break :blk 0;
            },
            .gpu_builtin => switch (inst.data.gpu_builtin) {
                // GCN5 hardware guarantees `local_id_x < 1024`, `lane < 64`, `subgroup_id < 16`.
                .subgroup_id => 28,
                .subgroup_lane_id => 26,
                .local_id_x => 22,
                else => 0,
            },
            else => 0,
        };
        return @max(op_lz, guard_lz);
    }

    /// Walks up to 4 strictly dominating single-predecessor CFG edges from `ctx_bb` (stopping
    /// at entry block `bb0` so implicit-entry backedges are never treated as dominating) to infer
    /// unsigned upper bounds on `iid` from `icmp` branch guards (`ult`/`ule`/`ugt`/`uge`, both
    /// true and false edges).
    fn branchUpperBoundLz32(self: *const Compiler, iid: InstId, ctx_bb: BlockId) u8 {
        var cur = ctx_bb;
        var hops: u8 = 0;
        var best: u8 = 0;
        while (hops < 4) : (hops += 1) {
            if (cur.index() == 0) break;
            const preds = self.cfg.preds(cur);
            if (preds.len != 1) break;
            const pred = preds[0];
            if (pred == cur or !self.cfg.dominates(pred, cur)) break;
            const term_id = self.func.blockConst(pred).terminator() orelse break;
            const term = self.func.instConst(term_id);
            if (term.op == .br_if) {
                const br = self.func.getBrIf(term.data.br_if.payload);
                if (br.then_bb != br.else_bb) {
                    const is_true = (br.then_bb == cur);
                    const is_false = (br.else_bb == cur);
                    if (is_true or is_false) {
                        const cond_inst = self.func.instConst(term.data.br_if.cond);
                        if (cond_inst.op == .icmp) {
                            const cmp = cond_inst.data.icmp;
                            const c = if (is_true) cmp.cond else cmp.cond.invert();
                            const a_i = self.func.instConst(cmp.a);
                            const b_i = self.func.instConst(cmp.b);
                            if (a_i.ty == .i32 and b_i.ty == .i32) {
                                if (cmp.a == iid and b_i.op == .iconst and b_i.data.imm64 <= std.math.maxInt(u32)) {
                                    const imm: u32 = @truncate(b_i.data.imm64);
                                    const lz: u8 = switch (c) {
                                        .ult => if (imm == 0) 32 else @intCast(@clz(imm - 1)),
                                        .ule => @intCast(@clz(imm)),
                                        else => 0,
                                    };
                                    best = @max(best, lz);
                                } else if (cmp.b == iid and a_i.op == .iconst and a_i.data.imm64 <= std.math.maxInt(u32)) {
                                    const imm: u32 = @truncate(a_i.data.imm64);
                                    const lz: u8 = switch (c) {
                                        .ugt => if (imm == 0) 32 else @intCast(@clz(imm - 1)),
                                        .uge => @intCast(@clz(imm)),
                                        else => 0,
                                    };
                                    best = @max(best, lz);
                                }
                            }
                        }
                    }
                }
            }
            cur = pred;
        }
        return best;
    }

    /// Returns conservative count of known trailing zero bits (`0..32`) for a 32-bit SSA value.
    fn knownTrailingZeros32(self: *const Compiler, iid: InstId, depth: u8) u8 {
        if (iid == .none or depth == 0) return 0;
        const inst = self.func.instConst(iid);
        return switch (inst.op) {
            .iconst => @intCast(@ctz(@as(u32, @truncate(inst.data.imm64)))),
            .shl => blk: {
                if (inst.ty != .i32) break :blk 0;
                const b = self.func.instConst(inst.data.bin.b);
                if (b.op == .iconst and b.data.imm64 < 32) {
                    const sh: u8 = @intCast(b.data.imm64);
                    break :blk @min(@as(u8, 32), self.knownTrailingZeros32(inst.data.bin.a, depth - 1) + sh);
                }
                break :blk 0;
            },
            .bit_and => @max(
                self.knownTrailingZeros32(inst.data.bin.a, depth - 1),
                self.knownTrailingZeros32(inst.data.bin.b, depth - 1),
            ),
            .bit_or, .add, .sub => @min(
                self.knownTrailingZeros32(inst.data.bin.a, depth - 1),
                self.knownTrailingZeros32(inst.data.bin.b, depth - 1),
            ),
            .mul => @min(
                @as(u8, 32),
                self.knownTrailingZeros32(inst.data.bin.a, depth - 1) +
                    self.knownTrailingZeros32(inst.data.bin.b, depth - 1),
            ),
            else => 0,
        };
    }

    /// Visits the true hardware operands of `iid`, transparently skipping fused-away producers
    /// and redirecting fused consumers (`bfe_u32`, `mad_f32`, `global_addr`, `shared_addr`)
    /// to their underlying leaf operands so liveness and linear-scan regalloc stay exact.
    fn forEachEffectiveOperand(
        self: *const Compiler,
        iid: InstId,
        ctx: anytype,
        comptime E: type,
        comptime cb: fn (@TypeOf(ctx), InstId) E!void,
    ) E!void {
        const idx = iid.index();
        if (self.fused_into[idx] != std.math.maxInt(u32)) return;
        const inst = self.func.instConst(iid);
        const f = self.fusions[idx];
        switch (f.kind) {
            .none => try self.func.forEachOperand(inst, ctx, E, cb),
            .bfe_u32 => try cb(ctx, f.op0),
            .mad_f32 => {
                try cb(ctx, f.op0);
                try cb(ctx, f.op1);
                try cb(ctx, f.op2);
            },
            .global_addr => {
                try cb(ctx, f.op0);
                try cb(ctx, f.op1);
                if (inst.op == .store) try cb(ctx, inst.data.store.val);
            },
            .shared_addr => {
                try cb(ctx, f.op0);
                if (inst.op == .store) try cb(ctx, inst.data.store.val);
            },
            .extract_hi32 => try cb(ctx, f.op0),
            .pack_u64 => {
                try cb(ctx, f.op0);
                try cb(ctx, f.op1);
            },
        }
    }

    /// Pre-regalloc intra-block instruction fusion pass (read-only over `self.func`).
    ///
    /// Why: Eliminates redundant VALU ops and 64-bit address VGPR pairs across every kernel:
    /// 1. `(x >> off) & ((1 << w) - 1)` -> single-cycle `v_bfe_u32` (halves Q4 nibble unpack).
    /// 2. `c +/- (a * b)` -> full-rate `v_mac_f32_e32` / `v_mad_f32` (halves dot-product VALU).
    /// 3. Global `ptr_add(sgpr64, (zext(idx32 + c) << k))` -> `saddr` + `offset:imm13` when
    ///    byte offset fits in `u32`, or fast 4-byte shift-split in `sc_v2[0:1]` with zero
    ///    allocated VGPR pairs (and 1-entry address caching across `x[x_base + 0..7]`).
    /// 4. Shared (LDS) `ptr_add(gpu_shared_ptr, (zext(idx32 + c) << k))` -> `ds_read/write`
    ///    with `offset:u16` directly (2 instructions instead of 8).
    fn analyzeFusions(self: *Compiler) Allocator.Error!void {
        const n_i: usize = self.num_insts;
        const none_u32 = std.math.maxInt(u32);
        if (n_i == 0) return;

        const use_cnt = try self.gpa.alloc(u32, n_i);
        defer self.gpa.free(use_cnt);
        @memset(use_cnt, 0);
        const def_bb = try self.gpa.alloc(u32, n_i);
        defer self.gpa.free(def_bb);
        @memset(def_bb, none_u32);

        for (self.emit_order.items) |bb| {
            const bi = bb.index();
            for (self.func.blockConst(bb).params.items) |pid| {
                def_bb[pid.index()] = bi;
            }
            for (self.blockInsts(bb)) |iid| {
                const inst = self.func.instConst(iid);
                def_bb[iid.index()] = bi;
                const UC = struct { cnt: []u32 };
                var uc: UC = .{ .cnt = use_cnt };
                try self.func.forEachOperand(inst, &uc, error{}, struct {
                    fn cb(x: *UC, op_id: InstId) error{}!void {
                        if (op_id != .none) x.cnt[op_id.index()] +|= 1;
                    }
                }.cb);
                if (inst.op.isTerminator()) {
                    const EC = struct { func: *const Func, cnt: []u32 };
                    var ec: EC = .{ .func = self.func, .cnt = use_cnt };
                    try self.func.forEachSuccEdge(inst, &ec, error{}, struct {
                        fn cb(x: *EC, _: BlockId, args_r: ExtraRange) error{}!void {
                            for (x.func.extraInsts(args_r)) |aid| {
                                x.cnt[aid.index()] +|= 1;
                            }
                        }
                    }.cb);
                }
            }
        }

        const singleUseInBlock = struct {
            fn ok(c: *const Compiler, cnt: []const u32, dbb: []const u32, id: InstId, bi: u32) bool {
                if (id == .none) return false;
                const idx = id.index();
                return dbb[idx] == bi and cnt[idx] == 1 and
                    c.fused_into[idx] == std.math.maxInt(u32) and
                    c.fusions[idx].kind == .none;
            }
        }.ok;

        for (self.emit_order.items) |bb| {
            const bi = bb.index();
            for (self.blockInsts(bb)) |iid| {
                const ii = iid.index();
                const inst = self.func.instConst(iid);
                if (inst.op.isTerminator()) break;

                // 1. `v_bfe_u32`: `(x >> off_const) & ((1 << width) - 1)` on VGPR `i32`.
                if (inst.op == .bit_and and inst.ty == .i32 and self.val_is_vgpr[ii]) {
                    const a_id = inst.data.bin.a;
                    const b_id = inst.data.bin.b;
                    const a_inst = self.func.instConst(a_id);
                    const b_inst = self.func.instConst(b_id);
                    const pair: ?struct { sh_id: InstId, mask: u32 } = if (b_inst.op == .iconst)
                        .{ .sh_id = a_id, .mask = @truncate(b_inst.data.imm64) }
                    else if (a_inst.op == .iconst)
                        .{ .sh_id = b_id, .mask = @truncate(a_inst.data.imm64) }
                    else
                        null;
                    if (pair) |p| {
                        // `mask` must be `(1 << width) - 1` for `1 <= width <= 31`.
                        const plus1 = p.mask +% 1;
                        if (p.mask != 0 and p.mask != 0xffff_ffff and (p.mask & plus1) == 0 and
                            singleUseInBlock(self, use_cnt, def_bb, p.sh_id, bi))
                        {
                            const sh_inst = self.func.instConst(p.sh_id);
                            if (sh_inst.op == .shr_u and sh_inst.ty == .i32) {
                                const off_inst = self.func.instConst(sh_inst.data.bin.b);
                                if (off_inst.op == .iconst and off_inst.data.imm64 <= 31) {
                                    const width: u8 = @intCast(@ctz(plus1));
                                    const bit_off: u8 = @intCast(off_inst.data.imm64);
                                    self.fused_into[p.sh_id.index()] = ii;
                                    self.fusions[ii] = .{
                                        .kind = .bfe_u32,
                                        .op0 = sh_inst.data.bin.a,
                                        .imm_a = bit_off,
                                        .imm_b = width,
                                    };
                                    continue;
                                }
                            }
                        }
                    }
                }

                // 2. Full-rate `v_mac_f32_e32` / `v_mad_f32`: `fadd`/`fsub` with single-use `fmul`.
                if ((inst.op == .fadd or inst.op == .fsub) and inst.ty == .f32 and self.val_is_vgpr[ii]) {
                    const a_id = inst.data.bin.a;
                    const b_id = inst.data.bin.b;
                    const a_mul = singleUseInBlock(self, use_cnt, def_bb, a_id, bi) and
                        self.func.instConst(a_id).op == .fmul and
                        self.func.instConst(a_id).ty == .f32;
                    const b_mul = singleUseInBlock(self, use_cnt, def_bb, b_id, bi) and
                        self.func.instConst(b_id).op == .fmul and
                        self.func.instConst(b_id).ty == .f32;
                    if (inst.op == .fadd) {
                        // Prefer fusing the non-accumulator `fmul` (if `b` is `fmul`, keep `a` as `c` so `dst == c` hits `v_mac_f32_e32`!).
                        const chosen_mul: ?struct { mul_id: InstId, c_id: InstId } = if (b_mul)
                            .{ .mul_id = b_id, .c_id = a_id }
                        else if (a_mul)
                            .{ .mul_id = a_id, .c_id = b_id }
                        else
                            null;
                        if (chosen_mul) |cm| {
                            const m_inst = self.func.instConst(cm.mul_id);
                            self.fused_into[cm.mul_id.index()] = ii;
                            self.fusions[ii] = .{
                                .kind = .mad_f32,
                                .op0 = m_inst.data.bin.a,
                                .op1 = m_inst.data.bin.b,
                                .op2 = cm.c_id,
                                .imm_a = 0, // neg_mask = 0
                            };
                            continue;
                        }
                    } else {
                        // `fsub(fmul(x, y), c)` -> `mad(x, y, -c)` (`neg_mask = 0b100`).
                        // `fsub(c, fmul(x, y))` -> `mad(-x, y, c)` (`neg_mask = 0b001`).
                        if (b_mul) {
                            const m_inst = self.func.instConst(b_id);
                            self.fused_into[b_id.index()] = ii;
                            self.fusions[ii] = .{
                                .kind = .mad_f32,
                                .op0 = m_inst.data.bin.a,
                                .op1 = m_inst.data.bin.b,
                                .op2 = a_id,
                                .imm_a = 0b001,
                            };
                            continue;
                        } else if (a_mul) {
                            const m_inst = self.func.instConst(a_id);
                            self.fused_into[a_id.index()] = ii;
                            self.fusions[ii] = .{
                                .kind = .mad_f32,
                                .op0 = m_inst.data.bin.a,
                                .op1 = m_inst.data.bin.b,
                                .op2 = b_id,
                                .imm_a = 0b100,
                            };
                            continue;
                        }
                    }
                }

                // 3 & 4. Global (`saddr`/`sc_v2` + `offset:imm13`) and Shared (`ds_read/write offset:u16`) address fusion.
                if (inst.op == .load or inst.op == .store) {
                    const ptr_id = if (inst.op == .load) inst.data.load.ptr else inst.data.store.ptr;
                    const mem_off: i32 = if (inst.op == .load) inst.data.load.off else inst.data.store.off;
                    // Only fuse vector global loads/stores (uniform loads already stay scalar `sgpr64`).
                    if (inst.op == .load and !self.ptr_is_shared[ptr_id.index()] and !self.val_is_vgpr[ii]) continue;
                    if (!singleUseInBlock(self, use_cnt, def_bb, ptr_id, bi)) continue;
                    const ptr_inst = self.func.instConst(ptr_id);
                    if (ptr_inst.op != .ptr_add) continue;

                    const base_id = ptr_inst.data.bin.a;
                    const off64_id = ptr_inst.data.bin.b;
                    const base_inst = self.func.instConst(base_id);
                    const is_shared = self.ptr_is_shared[ptr_id.index()];

                    if (is_shared) {
                        if (base_inst.op != .gpu_shared_ptr) continue;
                    } else {
                        if (self.val_is_vgpr[base_id.index()]) continue;
                        if (base_inst.ty != .ptr and base_inst.ty != .i64) continue;
                    }

                    // Match `off64_id` = `zext(idx32)` (k=0), `shl(zext(idx32), k)` (k in 1..3),
                    // or `mul(zext(idx32), 2|4|8)` (k in 1..3), all single-use in `bb`.
                    if (!singleUseInBlock(self, use_cnt, def_bb, off64_id, bi)) continue;
                    const off64_inst = self.func.instConst(off64_id);
                    var zext_id: InstId = .none;
                    var shift_k: u8 = 0;
                    var fuse_scale_id: InstId = .none;
                    if (off64_inst.op == .zext and off64_inst.ty == .i64) {
                        zext_id = off64_id;
                        shift_k = 0;
                    } else if (off64_inst.op == .shl and off64_inst.ty == .i64) {
                        const sh_c = self.func.instConst(off64_inst.data.bin.b);
                        if (sh_c.op != .iconst or sh_c.data.imm64 < 1 or sh_c.data.imm64 > 3) continue;
                        if (!singleUseInBlock(self, use_cnt, def_bb, off64_inst.data.bin.a, bi)) continue;
                        const z_inst = self.func.instConst(off64_inst.data.bin.a);
                        if (z_inst.op != .zext or z_inst.ty != .i64) continue;
                        fuse_scale_id = off64_id;
                        zext_id = off64_inst.data.bin.a;
                        shift_k = @intCast(sh_c.data.imm64);
                    } else if (off64_inst.op == .mul and off64_inst.ty == .i64) {
                        const mc = self.func.instConst(off64_inst.data.bin.b);
                        const ma = self.func.instConst(off64_inst.data.bin.a);
                        const mpair: ?struct { z: InstId, val: u64 } = if (mc.op == .iconst)
                            .{ .z = off64_inst.data.bin.a, .val = mc.data.imm64 }
                        else if (ma.op == .iconst)
                            .{ .z = off64_inst.data.bin.b, .val = ma.data.imm64 }
                        else
                            null;
                        const mp = mpair orelse continue;
                        const k_opt: ?u8 = switch (mp.val) {
                            2 => 1,
                            4 => 2,
                            8 => 3,
                            else => null,
                        };
                        const k = k_opt orelse continue;
                        if (!singleUseInBlock(self, use_cnt, def_bb, mp.z, bi)) continue;
                        const z_inst = self.func.instConst(mp.z);
                        if (z_inst.op != .zext or z_inst.ty != .i64) continue;
                        fuse_scale_id = off64_id;
                        zext_id = mp.z;
                        shift_k = k;
                    } else continue;

                    var idx32_id = self.func.instConst(zext_id).data.un.a;
                    if (self.func.instConst(idx32_id).ty != .i32) continue;
                    if (!self.val_is_vgpr[idx32_id.index()]) continue;

                    // Optionally peel zero-carry `add(base_idx, small_c)` into immediate byte offset!
                    var total_off: i64 = mem_off;
                    if (is_shared) {
                        const slot_base: u32 = self.shared_slot_offsets[base_inst.data.slot_off.slot.index()] + base_inst.data.slot_off.off;
                        total_off += @as(i64, slot_base);
                    }
                    var fuse_add_id: InstId = .none;
                    var fuse_add_const_id: InstId = .none;
                    if (singleUseInBlock(self, use_cnt, def_bb, idx32_id, bi)) {
                        const idx_inst = self.func.instConst(idx32_id);
                        if (idx_inst.op == .add and idx_inst.ty == .i32) {
                            const la = idx_inst.data.bin.a;
                            const lb = idx_inst.data.bin.b;
                            const la_i = self.func.instConst(la);
                            const lb_i = self.func.instConst(lb);
                            const ap: ?struct { base: InstId, c_id: InstId, c: u32 } = if (lb_i.op == .iconst)
                                .{ .base = la, .c_id = lb, .c = @truncate(lb_i.data.imm64) }
                            else if (la_i.op == .iconst)
                                .{ .base = lb, .c_id = la, .c = @truncate(la_i.data.imm64) }
                            else
                                null;
                            if (ap) |p| {
                                if (self.val_is_vgpr[p.base.index()] and self.func.instConst(p.base).ty == .i32) {
                                    const tz = self.knownTrailingZeros32(p.base, 4);
                                    const no_carry_tz = (p.c == 0) or (tz >= 1 and tz < 32 and p.c < (@as(u32, 1) << @intCast(tz))) or (tz >= 32);
                                    const no_carry_lz = if (!no_carry_tz) blk: {
                                        const lz = self.knownLeadingZeros32(p.base, 5, bb);
                                        if (lz >= 1) {
                                            const max_base: u64 = (@as(u64, 1) << @intCast(32 - lz)) - 1;
                                            break :blk (max_base + @as(u64, p.c)) <= std.math.maxInt(u32);
                                        }
                                        break :blk false;
                                    } else false;
                                    if (no_carry_tz or no_carry_lz) {
                                        const extra_bytes: i64 = @as(i64, p.c) << @intCast(shift_k);
                                        const cand_off = total_off + extra_bytes;
                                        const in_range = if (is_shared)
                                            (cand_off >= 0 and cand_off <= std.math.maxInt(u16))
                                        else
                                            (cand_off >= -4096 and cand_off <= 4095);
                                        if (in_range) {
                                            fuse_add_id = idx32_id;
                                            fuse_add_const_id = p.c_id;
                                            idx32_id = p.base;
                                            total_off = cand_off;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (is_shared) {
                        if (total_off < 0 or total_off > std.math.maxInt(u16)) continue;
                        self.fused_into[ptr_id.index()] = ii;
                        if (fuse_scale_id != .none) self.fused_into[fuse_scale_id.index()] = ii;
                        self.fused_into[zext_id.index()] = ii;
                        if (fuse_add_id != .none) self.fused_into[fuse_add_id.index()] = ii;
                        if (fuse_add_const_id != .none) {
                            const ci = fuse_add_const_id.index();
                            if (use_cnt[ci] > 0) use_cnt[ci] -= 1;
                            if (use_cnt[ci] == 0) self.fused_into[ci] = ii;
                        }
                        self.fusions[ii] = .{
                            .kind = .shared_addr,
                            .op0 = idx32_id,
                            .imm_a = shift_k,
                            .byte_off = @intCast(total_off),
                        };
                    } else {
                        if (total_off < -4096 or total_off > 4095) continue;
                        const fits_u32: u8 = if (shift_k == 0 or self.knownLeadingZeros32(idx32_id, 4, bb) >= shift_k) 1 else 0;
                        self.fused_into[ptr_id.index()] = ii;
                        if (fuse_scale_id != .none) self.fused_into[fuse_scale_id.index()] = ii;
                        self.fused_into[zext_id.index()] = ii;
                        if (fuse_add_id != .none) self.fused_into[fuse_add_id.index()] = ii;
                        if (fuse_add_const_id != .none) {
                            const ci = fuse_add_const_id.index();
                            if (use_cnt[ci] > 0) use_cnt[ci] -= 1;
                            if (use_cnt[ci] == 0) self.fused_into[ci] = ii;
                        }
                        self.fusions[ii] = .{
                            .kind = .global_addr,
                            .op0 = base_id,
                            .op1 = idx32_id,
                            .imm_a = shift_k,
                            .imm_b = fits_u32,
                            .byte_off = @intCast(total_off),
                        };
                    }
                    continue;
                }

                // 5. `.extract_hi32`: `trunc(shr_u(x64, 32))` -> single `v_mov_b32`/`s_mov_b32`
                // reading the high word `src.reg + 1` with zero 64-bit shift.
                if (inst.op == .trunc and (inst.ty == .i32 or inst.ty == .i16 or inst.ty == .i8)) {
                    const sh_id = inst.data.un.a;
                    if (singleUseInBlock(self, use_cnt, def_bb, sh_id, bi)) {
                        const sh_inst = self.func.instConst(sh_id);
                        if (sh_inst.op == .shr_u and sh_inst.ty == .i64) {
                            const amt_id = sh_inst.data.bin.b;
                            const amt_inst = self.func.instConst(amt_id);
                            const src_id = sh_inst.data.bin.a;
                            const src_ty = self.func.instConst(src_id).ty;
                            if (amt_inst.op == .iconst and amt_inst.data.imm64 == 32 and
                                (src_ty == .i64 or src_ty == .ptr))
                            {
                                self.fused_into[sh_id.index()] = ii;
                                const ai = amt_id.index();
                                if (use_cnt[ai] > 0) use_cnt[ai] -= 1;
                                if (use_cnt[ai] == 0) self.fused_into[ai] = ii;
                                self.fusions[ii] = .{
                                    .kind = .extract_hi32,
                                    .op0 = src_id,
                                };
                                continue;
                            }
                        }
                    }
                }

                // 6. `.pack_u64`: `bit_or(shl(zext(hi32), 32), zext(lo32))` (either operand order)
                // -> direct 2-word `mov_b32` pair into `(dst.lo, dst.hi)` with zero 64-bit shift/or.
                if (inst.op == .bit_or and inst.ty == .i64) {
                    const a_id = inst.data.bin.a;
                    const b_id = inst.data.bin.b;
                    if (singleUseInBlock(self, use_cnt, def_bb, a_id, bi) and
                        singleUseInBlock(self, use_cnt, def_bb, b_id, bi))
                    {
                        const orders = [_]struct { hi_sh: InstId, lo_z: InstId }{
                            .{ .hi_sh = a_id, .lo_z = b_id },
                            .{ .hi_sh = b_id, .lo_z = a_id },
                        };
                        var matched_pack = false;
                        for (orders) |ord| {
                            const sh_inst = self.func.instConst(ord.hi_sh);
                            const lo_inst = self.func.instConst(ord.lo_z);
                            if (sh_inst.op != .shl or sh_inst.ty != .i64) continue;
                            if (lo_inst.op != .zext or lo_inst.ty != .i64) continue;
                            const amt_id = sh_inst.data.bin.b;
                            const amt_inst = self.func.instConst(amt_id);
                            if (amt_inst.op != .iconst or amt_inst.data.imm64 != 32) continue;
                            const z_hi_id = sh_inst.data.bin.a;
                            if (!singleUseInBlock(self, use_cnt, def_bb, z_hi_id, bi)) continue;
                            const hi_z_inst = self.func.instConst(z_hi_id);
                            if (hi_z_inst.op != .zext or hi_z_inst.ty != .i64) continue;
                            const lo32_id = lo_inst.data.un.a;
                            const hi32_id = hi_z_inst.data.un.a;
                            if (self.func.instConst(lo32_id).ty != .i32) continue;
                            if (self.func.instConst(hi32_id).ty != .i32) continue;

                            self.fused_into[ord.hi_sh.index()] = ii;
                            self.fused_into[z_hi_id.index()] = ii;
                            self.fused_into[ord.lo_z.index()] = ii;
                            const ai = amt_id.index();
                            if (use_cnt[ai] > 0) use_cnt[ai] -= 1;
                            if (use_cnt[ai] == 0) self.fused_into[ai] = ii;
                            self.fusions[ii] = .{
                                .kind = .pack_u64,
                                .op0 = lo32_id,
                                .op1 = hi32_id,
                            };
                            matched_pack = true;
                            break;
                        }
                        if (matched_pack) continue;
                    }
                }
            }
        }
    }

    /// Runs fusion analysis and register allocation, iteratively demoting long-lived non-`i1`
    /// SGPR values into the ample 256-VGPR register file whenever checked-mode (`ReleaseSafe` /
    /// `Debug`) or high-pressure kernels exceed `gfx90c`'s 102-SGPR hardware budget.
    ///
    /// Why: When SGPRs fit within `maxAllowedSgprHi()` (every `ReleaseFast` kernel), this runs
    /// exactly one pass with zero demotions and zero codegen changes. When SGPRs overflow,
    /// demoting long-lived scalar constants/bounds/pointers into free VGPRs avoids memory spill
    /// traffic and keeps `private_segment_size == 0` for direct `/dev/kfd` dispatch.
    fn allocateRegistersWithDemotion(self: *Compiler) EmitError!void {
        const max_sgpr_hi = self.maxAllowedSgprHi();
        const max_demote_rounds: usize = 64;
        var round: usize = 0;
        while (round <= max_demote_rounds) : (round += 1) {
            if (round > 0) {
                @memset(self.locs, .{});
                @memset(self.fused_into, std.math.maxInt(u32));
                @memset(self.fusions, .{});
                @memset(self.subreg_src, std.math.maxInt(u32));
                @memset(self.subreg_hi, false);
            }
            try self.analyzeFusions();
            if (try self.tryAllocateRegisters(max_sgpr_hi)) return;
        }
        return failWhy(self.opts, error.OutOfRegisters, "SGPR demotion budget exhausted");
    }

    /// Computes the exact upper bound on `sgpr_hi` returned by `linearScan` so
    /// `finalizeRegisterBudget` always fits scratch pairs, `saved_exec` slots, optional
    /// `workgroup_size_x`, and optional `trace_waves` inside `sgpr_limit`.
    fn maxAllowedSgprHi(self: *const Compiler) u16 {
        var s_end_max: i32 = sgpr_limit;
        if (self.opts.trace_waves) {
            const t_base_max: i32 = (@as(i32, sgpr_limit) - 3) & ~@as(i32, 1);
            s_end_max = t_base_max;
        }
        if (self.uses_wg_size_x) s_end_max -= 1;
        s_end_max -= @as(i32, self.max_exec_slots) * 2;
        s_end_max -= 4; // sc_s0[0:1], sc_s1[0:1]
        if (s_end_max <= 0) return 0;
        return @intCast(@as(u32, @intCast(s_end_max)) & ~@as(u32, 1));
    }

    /// Computes CFG-exact `live_in`/`live_out` bitsets over `cfg.rpo`, maps them onto
    /// `emit_order` intervals, and runs Poletto-Sarkar linear-scan register allocation.
    /// Returns `false` after demoting a batch of overflowing non-`i1` SGPR values to VGPRs.
    fn tryAllocateRegisters(self: *Compiler, max_sgpr_hi: u16) EmitError!bool {
        const n_i: usize = self.num_insts;
        const n_b: usize = self.num_blocks;
        const words: usize = (n_i + 63) / 64;
        const sgpr_start: u16 = if (self.uses_wg_id_y) sgpr_alloc_start_2d else sgpr_alloc_start_1d;
        if (words == 0) {
            try self.finalizeRegisterBudget(sgpr_start, vgpr_alloc_start);
            return true;
        }

        const use_bits = try self.gpa.alloc(u64, n_b * words);
        defer self.gpa.free(use_bits);
        @memset(use_bits, 0);
        const def_bits = try self.gpa.alloc(u64, n_b * words);
        defer self.gpa.free(def_bits);
        @memset(def_bits, 0);
        const live_in = try self.gpa.alloc(u64, n_b * words);
        defer self.gpa.free(live_in);
        @memset(live_in, 0);
        const live_out = try self.gpa.alloc(u64, n_b * words);
        defer self.gpa.free(live_out);
        @memset(live_out, 0);
        const tmp_bits = try self.gpa.alloc(u64, words);
        defer self.gpa.free(tmp_bits);

        // Populate per-block `use` and `def` bitsets.
        for (self.cfg.rpo) |bb| {
            const bi: usize = bb.index();
            const blk = self.func.blockConst(bb);
            const u_row = use_bits[bi * words .. (bi + 1) * words];
            const d_row = def_bits[bi * words .. (bi + 1) * words];

            for (blk.params.items) |pid| {
                setBit(d_row, pid.index());
            }
            for (self.blockInsts(bb)) |iid| {
                if (self.fused_into[iid.index()] != std.math.maxInt(u32)) continue;
                const inst = self.func.instConst(iid);
                const UCtx = struct { u: []u64, d: []u64 };
                var ucx: UCtx = .{ .u = u_row, .d = d_row };
                try self.forEachEffectiveOperand(iid, &ucx, error{}, struct {
                    fn cb(x: *UCtx, op_id: InstId) error{}!void {
                        if (op_id == .none) return;
                        if (!testBit(x.d, op_id.index())) setBit(x.u, op_id.index());
                    }
                }.cb);
                // Terminator edge arguments are also read at the end of `bb`.
                if (inst.op.isTerminator()) {
                    const ACtx = struct { func: *const Func, u: []u64, d: []u64 };
                    var acx: ACtx = .{ .func = self.func, .u = u_row, .d = d_row };
                    try self.func.forEachSuccEdge(inst, &acx, error{}, struct {
                        fn cb(x: *ACtx, _: BlockId, args_r: ExtraRange) error{}!void {
                            for (x.func.extraInsts(args_r)) |aid| {
                                if (!testBit(x.d, aid.index())) setBit(x.u, aid.index());
                            }
                        }
                    }.cb);
                }
                if (inst.ty != .void) setBit(d_row, iid.index());
            }
        }

        // Backward fixed-point liveness iteration.
        var changed = true;
        var iter: usize = 0;
        const max_iters = self.cfg.rpo.len * 4 + 8;
        while (changed and iter < max_iters) : (iter += 1) {
            changed = false;
            var ri = self.cfg.rpo.len;
            while (ri > 0) {
                ri -= 1;
                const bb = self.cfg.rpo[ri];
                const bi: usize = bb.index();
                const in_row = live_in[bi * words .. (bi + 1) * words];
                const out_row = live_out[bi * words .. (bi + 1) * words];
                const u_row = use_bits[bi * words .. (bi + 1) * words];
                const d_row = def_bits[bi * words .. (bi + 1) * words];

                @memset(tmp_bits, 0);
                if (self.func.blockConst(bb).terminator()) |term_id| {
                    const term = self.func.instConst(term_id);
                    const SCtx = struct { live_in: []const u64, words: usize, dst: []u64 };
                    var scx: SCtx = .{ .live_in = live_in, .words = words, .dst = tmp_bits };
                    try self.func.forEachSuccEdge(term, &scx, error{}, struct {
                        fn cb(x: *SCtx, tgt: BlockId, _: ExtraRange) error{}!void {
                            // `def_bits[tgt]` already excludes `tgt`'s own block params from `live_in[tgt]`;
                            // never clear `tgt.params` from `x.dst`, which would erase a sibling successor's live-in!
                            const s_in = x.live_in[@as(usize, tgt.index()) * x.words .. (@as(usize, tgt.index()) + 1) * x.words];
                            for (0..x.words) |w| x.dst[w] |= s_in[w];
                        }
                    }.cb);
                }
                for (0..words) |w| {
                    if (out_row[w] != tmp_bits[w]) {
                        out_row[w] = tmp_bits[w];
                        changed = true;
                    }
                    const next_in = u_row[w] | (out_row[w] & ~d_row[w]);
                    if (in_row[w] != next_in) {
                        in_row[w] = next_in;
                        changed = true;
                    }
                }
            }
        }

        // Convert CFG liveness + uses into conservative intervals over `emit_order`.
        const start_pos = try self.gpa.alloc(u32, n_i);
        defer self.gpa.free(start_pos);
        @memset(start_pos, std.math.maxInt(u32));
        const end_pos = try self.gpa.alloc(u32, n_i);
        defer self.gpa.free(end_pos);
        @memset(end_pos, 0);

        for (self.emit_order.items) |bb| {
            const bi: usize = bb.index();
            const b_start = self.block_start_pos[bi];
            const b_end = self.block_end_pos[bi];
            const blk = self.func.blockConst(bb);

            for (blk.params.items) |pid| {
                const pi = pid.index();
                start_pos[pi] = @min(start_pos[pi], b_start);
                end_pos[pi] = @max(end_pos[pi], b_start + 1);
            }
            for (self.blockInsts(bb)) |iid| {
                if (self.fused_into[iid.index()] != std.math.maxInt(u32)) continue;
                const inst = self.func.instConst(iid);
                const ip = self.inst_pos[iid.index()];
                if (inst.ty != .void) {
                    start_pos[iid.index()] = @min(start_pos[iid.index()], ip);
                    end_pos[iid.index()] = @max(end_pos[iid.index()], ip + 1);
                }
                const ExtCtx = struct { end_p: []u32, use_p: u32 };
                var ecx: ExtCtx = .{ .end_p = end_pos, .use_p = ip + 1 };
                try self.forEachEffectiveOperand(iid, &ecx, error{}, struct {
                    fn cb(x: *ExtCtx, op_id: InstId) error{}!void {
                        if (op_id == .none) return;
                        x.end_p[op_id.index()] = @max(x.end_p[op_id.index()], x.use_p);
                    }
                }.cb);
                if (inst.op.isTerminator()) {
                    // `forEachOperand` already extended `end_pos` for terminator edge args;
                    // record earliest incoming-edge start for each target block parameter.
                    const TCtx = struct { func: *const Func, sp: []u32, ep: []u32, tp: u32 };
                    var tcx: TCtx = .{ .func = self.func, .sp = start_pos, .ep = end_pos, .tp = ip };
                    try self.func.forEachSuccEdge(inst, &tcx, error{}, struct {
                        fn cb(x: *TCtx, tgt: BlockId, args_r: ExtraRange) error{}!void {
                            const args = x.func.extraInsts(args_r);
                            const params = x.func.blockConst(tgt).params.items;
                            for (params, args) |pid, _| {
                                x.sp[pid.index()] = @min(x.sp[pid.index()], x.tp);
                                x.ep[pid.index()] = @max(x.ep[pid.index()], x.tp + 1);
                            }
                        }
                    }.cb);
                }
            }

            // Extend intervals for every value live-in or live-out across `bb`.
            const in_row = live_in[bi * words .. (bi + 1) * words];
            const out_row = live_out[bi * words .. (bi + 1) * words];
            for (0..words) |w| {
                var mask = in_row[w];
                while (mask != 0) {
                    const bit: u32 = @intCast(@ctz(mask));
                    mask &= mask - 1;
                    const id = @as(u32, @intCast(w)) * 64 + bit;
                    if (id < self.num_insts) {
                        start_pos[id] = @min(start_pos[id], b_start);
                        end_pos[id] = @max(end_pos[id], b_start + 1);
                    }
                }
                mask = out_row[w];
                while (mask != 0) {
                    const bit: u32 = @intCast(@ctz(mask));
                    mask &= mask - 1;
                    const id = @as(u32, @intCast(w)) * 64 + bit;
                    if (id < self.num_insts) {
                        end_pos[id] = @max(end_pos[id], b_end);
                    }
                }
            }
        }

        // Extend every loop-header block param to cover the entire loop span so backedge
        // updates never alias loop-body temporaries. For divergent loops, also extend every
        // `exit_bb` block param backwards to `lp.header` so lanes exiting on an earlier
        // iteration never have their exit-param register clobbered by header/body temporaries
        // on subsequent iterations.
        for (self.cfg.loops, 0..) |lp, li| {
            const loop_blocks = self.cfg.loop_blocks_buf[lp.blocks_start .. lp.blocks_start + lp.blocks_len];
            var max_loop_end: u32 = 0;
            for (loop_blocks) |lb| {
                max_loop_end = @max(max_loop_end, self.block_end_pos[lb.index()]);
            }
            for (self.func.blockConst(lp.header).params.items) |pid| {
                end_pos[pid.index()] = @max(end_pos[pid.index()], max_loop_end);
            }
            if (self.loop_plans[li].divergent) {
                const hdr_start = self.block_start_pos[lp.header.index()];
                for (self.func.blockConst(self.loop_plans[li].exit_bb).params.items) |pid| {
                    start_pos[pid.index()] = @min(start_pos[pid.index()], hdr_start);
                    end_pos[pid.index()] = @max(end_pos[pid.index()], max_loop_end);
                }
            }
        }

        // Pre-assign zero-register `.imm_inline32` locations to inline-constant instructions.
        for (self.emit_order.items) |bb| {
            for (self.blockInsts(bb)) |iid| {
                const inst = self.func.instConst(iid);
                if (inlineConstLoc(inst)) |ic_loc| {
                    self.locs[iid.index()] = ic_loc;
                }
            }
        }

        // Coalesce single-use in-place loop-accumulator updates (`hdr_p -> next_p`) and
        // loop-exit parameters (`exit_p -> hdr_p`) onto the same physical VGPR.
        // Why: Eliminates 2x-3x duplicate accumulator VGPRs (e.g. 24 -> 8 VGPRs for 8-row
        // GEMV/MoE loops) and elides both exit and backedge `v_mov` copies; hardware `exec`
        // predication automatically preserves exited lanes' VGPR values across remaining iters.
        const coalesce_target = try self.gpa.alloc(u32, n_i);
        defer self.gpa.free(coalesce_target);
        @memset(coalesce_target, std.math.maxInt(u32));
        try self.coalesceLoopAccums(live_in, words, start_pos, end_pos, coalesce_target);

        // Zero-cost sub-register aliasing for same-block, non-escaping `.trunc(x64) -> i32`
        // and `.extract_hi32(x64) -> i32`: reads the low or high word of the allocated 64-bit
        // pair directly with zero `v_mov_b32`/`s_mov_b32` copies and exact `s_waitcnt` tracking.
        const none_u32 = std.math.maxInt(u32);
        const def_bb = try self.gpa.alloc(u32, n_i);
        defer self.gpa.free(def_bb);
        @memset(def_bb, none_u32);
        for (self.emit_order.items) |bb| {
            const bi = bb.index();
            for (self.func.blockConst(bb).params.items) |pid| {
                def_bb[pid.index()] = bi;
            }
            for (self.blockInsts(bb)) |iid| {
                def_bb[iid.index()] = bi;
            }
        }
        for (self.emit_order.items) |bb| {
            const bi = bb.index();
            const out_row = live_out[bi * words .. (bi + 1) * words];
            for (self.blockInsts(bb)) |iid| {
                const ii = iid.index();
                if (self.fused_into[ii] != none_u32) continue;
                if (coalesce_target[ii] != none_u32) continue;
                const inst = self.func.instConst(iid);
                if (inst.ty != .i32) continue;
                const f = self.fusions[ii];
                const pair: ?struct { src_id: InstId, is_hi: bool } = if (f.kind == .extract_hi32)
                    .{ .src_id = f.op0, .is_hi = true }
                else if (inst.op == .trunc and f.kind == .none)
                    .{ .src_id = inst.data.un.a, .is_hi = false }
                else
                    null;
                const p = pair orelse continue;
                const si = p.src_id.index();
                const src_ty = self.func.instConst(p.src_id).ty;
                if (src_ty != .i64 and src_ty != .ptr) continue;
                if (self.val_is_vgpr[ii] != self.val_is_vgpr[si]) continue;
                if (self.fused_into[si] != none_u32 or coalesce_target[si] != none_u32 or self.subreg_src[si] != none_u32) continue;
                if (def_bb[si] != bi or testBit(out_row, ii)) continue;
                if (start_pos[si] == none_u32) continue;
                self.subreg_src[ii] = si;
                self.subreg_hi[ii] = p.is_hi;
                if (start_pos[ii] != none_u32) {
                    start_pos[si] = @min(start_pos[si], start_pos[ii]);
                    end_pos[si] = @max(end_pos[si], end_pos[ii]);
                }
            }
        }

        var sgpr_intervals: std.ArrayListUnmanaged(Interval) = .empty;
        defer sgpr_intervals.deinit(self.gpa);
        var vgpr_intervals: std.ArrayListUnmanaged(Interval) = .empty;
        defer vgpr_intervals.deinit(self.gpa);

        for (self.emit_order.items) |bb| {
            const blk = self.func.blockConst(bb);
            for (blk.params.items) |pid| {
                const pi = pid.index();
                if (start_pos[pi] == std.math.maxInt(u32)) continue;
                if (coalesce_target[pi] != std.math.maxInt(u32)) continue;
                try self.appendInterval(&sgpr_intervals, &vgpr_intervals, pi, start_pos[pi], end_pos[pi]);
            }
            for (self.blockInsts(bb)) |iid| {
                if (self.fused_into[iid.index()] != std.math.maxInt(u32)) continue;
                if (self.subreg_src[iid.index()] != none_u32) continue;
                const inst = self.func.instConst(iid);
                if (inst.ty == .void) continue;
                const ii = iid.index();
                if (self.locs[ii].kind == .imm_inline32) continue;
                if (start_pos[ii] == std.math.maxInt(u32)) continue;
                if (coalesce_target[ii] != std.math.maxInt(u32)) continue;
                try self.appendInterval(&sgpr_intervals, &vgpr_intervals, ii, start_pos[ii], end_pos[ii]);
            }
        }

        const sgpr_hi = self.tryLinearScan(sgpr_intervals.items, sgpr_start, max_sgpr_hi) orelse {
            var cands: std.ArrayListUnmanaged(Interval) = .empty;
            defer cands.deinit(self.gpa);
            for (sgpr_intervals.items) |iv| {
                if ((iv.kind == .sgpr32 or iv.kind == .sgpr64) and !self.val_is_vgpr[iv.iid]) {
                    try cands.append(self.gpa, iv);
                }
            }
            if (cands.items.len == 0) {
                return failWhy(self.opts, error.OutOfRegisters, "SGPR register pool exhausted");
            }
            std.mem.sort(Interval, cands.items, {}, struct {
                fn lt(_: void, a: Interval, b: Interval) bool {
                    const span_a = a.end - a.start;
                    const span_b = b.end - b.start;
                    if (span_a != span_b) return span_a > span_b;
                    if (a.width != b.width) return a.width > b.width;
                    return a.iid < b.iid;
                }
            }.lt);
            const batch: usize = @min(cands.items.len, 4);
            for (cands.items[0..batch]) |cand| {
                self.val_is_vgpr[cand.iid] = true;
            }
            try self.propagateVgprClasses();
            return false;
        };
        const vgpr_hi = try self.linearScan(vgpr_intervals.items, vgpr_alloc_start, vgpr_limit);
        // Copy physical locations onto coalesced values (chasing to root for nested loops).
        for (0..n_i) |idx| {
            if (coalesce_target[idx] != std.math.maxInt(u32)) {
                var root = coalesce_target[idx];
                while (coalesce_target[root] != std.math.maxInt(u32)) {
                    root = coalesce_target[root];
                }
                self.locs[idx] = self.locs[root];
            }
        }
        // Assign zero-cost half-register locations onto sub-register aliases.
        for (0..n_i) |idx| {
            const src = self.subreg_src[idx];
            if (src == none_u32) continue;
            const sl = self.locs[src];
            const half_off: u8 = if (self.subreg_hi[idx]) 1 else 0;
            self.locs[idx] = switch (sl.kind) {
                .vgpr64 => .{ .kind = .vgpr32, .reg = sl.reg + half_off },
                .sgpr64 => .{ .kind = .sgpr32, .reg = sl.reg + half_off },
                else => return failWhy(self.opts, error.Unsupported, "subreg alias requires 64-bit source"),
            };
        }
        try self.finalizeRegisterBudget(sgpr_hi, vgpr_hi);
        return true;
    }

    /// Returns true if `op` emits a single 32-bit VGPR ALU instruction where `dst == src`
    /// is hardware-safe in place (no multi-instruction read-after-write hazard).
    fn isInPlaceVgpr32Alu(op: ir.Opcode) bool {
        return switch (op) {
            .fadd, .fsub, .fmul, .fmin, .fmax, .fma, .gpu_pk_fma_f16, .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s => true,
            else => false,
        };
    }

    /// Coalesces VGPR32 loop-header accumulators with their in-place body update (`next_p`)
    /// and matching single-exit block parameter (`exit_p`) when provably non-interfering.
    fn coalesceLoopAccums(
        self: *const Compiler,
        live_in: []const u64,
        words: usize,
        start_pos: []u32,
        end_pos: []u32,
        coalesce_target: []u32,
    ) Allocator.Error!void {
        if (self.cfg.loops.len == 0) return;
        const n_i: usize = self.num_insts;
        const none_u32 = std.math.maxInt(u32);

        // Precompute non-terminator use counts, single-use consumer ID, and defining block per inst.
        const use_count = try self.gpa.alloc(u32, n_i);
        defer self.gpa.free(use_count);
        @memset(use_count, 0);
        const single_user = try self.gpa.alloc(u32, n_i);
        defer self.gpa.free(single_user);
        @memset(single_user, none_u32);
        const def_block = try self.gpa.alloc(u32, n_i);
        defer self.gpa.free(def_block);
        @memset(def_block, none_u32);
        const claimed_hdr = try self.gpa.alloc(bool, n_i);
        defer self.gpa.free(claimed_hdr);
        @memset(claimed_hdr, false);

        for (self.emit_order.items) |bb| {
            const bi = bb.index();
            for (self.func.blockConst(bb).params.items) |pid| {
                def_block[pid.index()] = bi;
            }
            for (self.blockInsts(bb)) |iid| {
                if (self.fused_into[iid.index()] != none_u32) continue;
                const inst = self.func.instConst(iid);
                def_block[iid.index()] = bi;
                if (inst.op.isTerminator()) continue;
                const UCtx = struct { cnt: []u32, usr: []u32, consumer: u32 };
                var ucx: UCtx = .{ .cnt = use_count, .usr = single_user, .consumer = iid.index() };
                try self.forEachEffectiveOperand(iid, &ucx, error{}, struct {
                    fn cb(x: *UCtx, op_id: InstId) error{}!void {
                        if (op_id == .none) return;
                        const idx = op_id.index();
                        x.cnt[idx] +|= 1;
                        if (x.cnt[idx] == 1) x.usr[idx] = x.consumer;
                    }
                }.cb);
            }
        }

        // Count terminator edge uses across the function to detect escapes outside the loop.
        const edge_use_count = try self.gpa.alloc(u32, n_i);
        defer self.gpa.free(edge_use_count);
        @memset(edge_use_count, 0);
        for (self.emit_order.items) |bb| {
            const term_id = self.func.blockConst(bb).terminator() orelse continue;
            const term = self.func.instConst(term_id);
            const ECtx = struct { func: *const Func, cnt: []u32 };
            var ecx: ECtx = .{ .func = self.func, .cnt = edge_use_count };
            try self.func.forEachSuccEdge(term, &ecx, error{}, struct {
                fn cb(x: *ECtx, _: BlockId, args_r: ExtraRange) error{}!void {
                    for (x.func.extraInsts(args_r)) |aid| {
                        x.cnt[aid.index()] +|= 1;
                    }
                }
            }.cb);
        }

        // Process loops strictly inner-to-outer (descending `lp.depth`) so child loops
        // coalesce their `inner_cand`/`inner_exit_p -> inner_hp` chains before outer loops
        // attempt to unify `outer_hp` with `inner_hp`.
        const loop_order = try self.gpa.alloc(usize, self.cfg.loops.len);
        defer self.gpa.free(loop_order);
        for (loop_order, 0..) |*slot, li| slot.* = li;
        const loops_ref = self.cfg.loops;
        std.mem.sort(usize, loop_order, loops_ref, struct {
            fn lt(ls: []const cfg_mod.NaturalLoop, a: usize, b: usize) bool {
                if (ls[a].depth != ls[b].depth) return ls[a].depth > ls[b].depth;
                return a < b;
            }
        }.lt);

        const resolveRoot = struct {
            fn get(ct: []const u32, start_id: u32) u32 {
                var cur = start_id;
                while (ct[cur] != std.math.maxInt(u32)) {
                    cur = ct[cur];
                }
                return cur;
            }
        }.get;

        for (loop_order) |li| {
            const lp = self.cfg.loops[li];
            const exit_bb = self.loop_plans[li].exit_bb;
            const hdr_params = self.func.blockConst(lp.header).params.items;
            const exit_params = self.func.blockConst(exit_bb).params.items;
            const exit_live_in = live_in[@as(usize, exit_bb.index()) * words .. (@as(usize, exit_bb.index()) + 1) * words];
            const loop_blocks = self.cfg.loop_blocks_buf[lp.blocks_start .. lp.blocks_start + lp.blocks_len];

            // Reject `exit_p -> hdr_p` coalescing whenever `exit_bb` also receives control
            // from any reachable predecessor outside loop `li` (e.g. a bypass edge writing
            // `exit_p` before `lp.header` even starts).
            var exit_has_ext_pred = false;
            for (self.cfg.preds(exit_bb)) |pred_bb| {
                if (self.cfg.isReachable(pred_bb) and !self.isInLoop(pred_bb, li)) {
                    exit_has_ext_pred = true;
                    break;
                }
            }

            for (hdr_params, 0..) |hdr_id, hp_idx| {
                const hp = hdr_id.index();
                const hp_ty = self.func.instConst(hdr_id).ty;
                if (!self.val_is_vgpr[hp] or hp_ty == .i64 or hp_ty == .ptr or hp_ty == .i1) continue;
                if (claimed_hdr[hp] or coalesce_target[hp] != none_u32) continue;
                const hp_exit_live = testBit(exit_live_in, hp);

                // Candidate A: single-use in-place ALU update chain `t0 = op(hdr_p, ...); ...; next_p = op(t_{n-1}, ...)`
                // inside a single block of loop `li` (handles both single-step and unrolled loops).
                var next_p_opt: ?u32 = null;
                var chain_buf: [16]u32 = undefined;
                var chain_len: usize = 0;
                var chain_first_pos: u32 = std.math.maxInt(u32);
                if (use_count[hp] == 1) {
                    var cur: u32 = hp;
                    var chain_ok = true;
                    var chain_bb: u32 = none_u32;
                    while (true) {
                        if (chain_len >= chain_buf.len) {
                            chain_ok = false;
                            break;
                        }
                        const nxt = single_user[cur];
                        const nxt_bb = if (nxt != none_u32) def_block[nxt] else none_u32;
                        if (nxt == none_u32 or nxt_bb == none_u32 or
                            self.fused_into[nxt] != none_u32 or
                            self.cfg.block_loop[nxt_bb] == .none or
                            self.cfg.block_loop[nxt_bb].index() != li or
                            !self.val_is_vgpr[nxt] or
                            self.func.instConst(InstId.fromIndex(nxt)).ty != hp_ty or
                            !isInPlaceVgpr32Alu(self.func.instConst(InstId.fromIndex(nxt)).op) or
                            coalesce_target[nxt] != none_u32 or
                            testBit(exit_live_in, nxt))
                        {
                            chain_ok = false;
                            break;
                        }
                        if (chain_len == 0) {
                            chain_bb = nxt_bb;
                            chain_first_pos = self.inst_pos[nxt];
                        } else if (nxt_bb != chain_bb or self.inst_pos[nxt] <= self.inst_pos[cur]) {
                            chain_ok = false;
                            break;
                        }
                        chain_buf[chain_len] = nxt;
                        chain_len += 1;
                        if (use_count[nxt] == 0) break;
                        if (use_count[nxt] != 1 or edge_use_count[nxt] != 0) {
                            chain_ok = false;
                            break;
                        }
                        cur = nxt;
                    }
                    if (chain_ok and chain_len > 0) {
                        const cand = chain_buf[chain_len - 1];
                        // Verify all backedges to `lp.header` pass `cand` or `hp` for `hp_idx`,
                        // and neither `hp` nor `cand` is passed to any other header param slot,
                        // and every edge use of `hp`/`cand` stays on `lp.header` backedges or `exit_bb`.
                        var back_ok = true;
                        var saw_back_cand = false;
                        var accounted_hp_edges: u32 = 0;
                        var accounted_cand_edges: u32 = 0;

                        const CheckBack = struct {
                            c: *const Compiler,
                            hdr: BlockId,
                            exit_b: BlockId,
                            src_term_pos: u32,
                            first_pos: u32,
                            cand_pos: u32,
                            hp_slot: usize,
                            hp: u32,
                            cand: u32,
                            hp_exit_live: bool,
                            ok: *bool,
                            saw_cand: *bool,
                            acc_hp: *u32,
                            acc_cand: *u32,
                        };
                        var cb_ctx: CheckBack = .{
                            .c = self,
                            .hdr = lp.header,
                            .exit_b = exit_bb,
                            .src_term_pos = 0,
                            .first_pos = chain_first_pos,
                            .cand_pos = self.inst_pos[cand],
                            .hp_slot = hp_idx,
                            .hp = hp,
                            .cand = cand,
                            .hp_exit_live = hp_exit_live,
                            .ok = &back_ok,
                            .saw_cand = &saw_back_cand,
                            .acc_hp = &accounted_hp_edges,
                            .acc_cand = &accounted_cand_edges,
                        };
                        for (loop_blocks) |lb| {
                            const tid = self.func.blockConst(lb).terminator() orelse continue;
                            const term = self.func.instConst(tid);
                            cb_ctx.src_term_pos = self.term_pos[lb.index()];
                            try self.func.forEachSuccEdge(term, &cb_ctx, error{}, struct {
                                fn cb(x: *CheckBack, tgt: BlockId, args_r: ExtraRange) error{}!void {
                                    const args = x.c.func.extraInsts(args_r);
                                    if (tgt == x.hdr) {
                                        for (args, 0..) |aid, slot| {
                                            if (slot == x.hp_slot) {
                                                if (aid.index() == x.cand) {
                                                    if (x.src_term_pos <= x.cand_pos) x.ok.* = false;
                                                    x.saw_cand.* = true;
                                                    x.acc_cand.* += 1;
                                                } else if (aid.index() == x.hp) {
                                                    // Any backedge reading old `hp` must execute strictly
                                                    // before `chain[0]` overwrites `hp` in place.
                                                    if (x.src_term_pos >= x.first_pos) x.ok.* = false;
                                                    x.acc_hp.* += 1;
                                                } else {
                                                    x.ok.* = false;
                                                }
                                            } else if (aid.index() == x.hp or aid.index() == x.cand) {
                                                x.ok.* = false;
                                            }
                                        }
                                    } else if (tgt == x.exit_b) {
                                        // If `hp` is live-in to `exit_bb` implicitly, any exit
                                        // edge reached after `chain[0]` overwrote `hp` would observe
                                        // the clobbered next-iteration value.
                                        if (x.hp_exit_live and x.src_term_pos >= x.first_pos) {
                                            x.ok.* = false;
                                        }
                                        for (args) |aid| {
                                            if (aid.index() == x.hp) x.acc_hp.* += 1;
                                            if (aid.index() == x.cand) x.acc_cand.* += 1;
                                        }
                                    } else {
                                        // Any internal loop edge carrying old `hp` or `cand` (e.g.
                                        // `arm_a -> inner_merge(hp)` after `cand` executes) would
                                        // observe the clobbered register if `cand` overwrote `hp`.
                                        for (args) |aid| {
                                            if (aid.index() == x.hp or aid.index() == x.cand) {
                                                x.ok.* = false;
                                            }
                                        }
                                    }
                                }
                            }.cb);
                        }
                        if (back_ok and saw_back_cand and
                            (hp_exit_live or accounted_hp_edges == edge_use_count[hp]) and
                            accounted_cand_edges == edge_use_count[cand])
                        {
                            next_p_opt = cand;
                        }
                    }
                }

                // Candidate B: nested-loop forwarding where `hp` has no direct ALU uses and
                // flows solely into a single claimed child-loop header param `child_hp`
                // (whose inner update / exit param are already coalesced onto `child_hp`),
                // returning back to `hp` on outer backedges (and optionally exiting `li`).
                var child_hp_opt: ?u32 = null;
                if (next_p_opt == null and use_count[hp] == 0 and !hp_exit_live) {
                    var child_li_opt: ?usize = null;
                    var cand_child_hp: u32 = none_u32;
                    var child_hp_slot: usize = 0;
                    var find_ok = true;

                    // Pass 1: discover a unique nested child loop header param receiving `hp`.
                    for (loop_blocks) |lb| {
                        const tid = self.func.blockConst(lb).terminator() orelse continue;
                        const term = self.func.instConst(tid);
                        const FindCtx = struct {
                            c: *const Compiler,
                            outer_li: usize,
                            outer_hdr: BlockId,
                            outer_exit: BlockId,
                            src_bb: BlockId,
                            hp: u32,
                            child_li_opt: *?usize,
                            child_hp: *u32,
                            child_slot: *usize,
                            ok: *bool,
                        };
                        var fc: FindCtx = .{
                            .c = self,
                            .outer_li = li,
                            .outer_hdr = lp.header,
                            .outer_exit = exit_bb,
                            .src_bb = lb,
                            .hp = hp,
                            .child_li_opt = &child_li_opt,
                            .child_hp = &cand_child_hp,
                            .child_slot = &child_hp_slot,
                            .ok = &find_ok,
                        };
                        try self.func.forEachSuccEdge(term, &fc, error{}, struct {
                            fn cb(x: *FindCtx, tgt: BlockId, args_r: ExtraRange) error{}!void {
                                if (tgt == x.outer_hdr or tgt == x.outer_exit) return;
                                const args = x.c.func.extraInsts(args_r);
                                var matches_here: u32 = 0;
                                var match_slot: usize = 0;
                                for (args, 0..) |aid, slot| {
                                    if (aid.index() == x.hp) {
                                        matches_here += 1;
                                        match_slot = slot;
                                    }
                                }
                                if (matches_here == 0) return;
                                if (matches_here > 1) {
                                    x.ok.* = false;
                                    return;
                                }
                                const t_lid = x.c.headerLoopId(tgt) orelse {
                                    x.ok.* = false;
                                    return;
                                };
                                const t_li = t_lid.index();
                                if (t_li == x.outer_li or !x.c.isInLoop(tgt, x.outer_li) or x.c.isInLoop(x.src_bb, t_li)) {
                                    x.ok.* = false;
                                    return;
                                }
                                const t_hp = x.c.func.blockConst(tgt).params.items[match_slot].index();
                                if (x.child_li_opt.*) |prev_li| {
                                    if (prev_li != t_li or x.child_hp.* != t_hp or x.child_slot.* != match_slot) {
                                        x.ok.* = false;
                                    }
                                } else {
                                    x.child_li_opt.* = t_li;
                                    x.child_hp.* = t_hp;
                                    x.child_slot.* = match_slot;
                                }
                            }
                        }.cb);
                        if (!find_ok) break;
                    }

                    if (find_ok and child_li_opt != null) {
                        const child_li = child_li_opt.?;
                        const child_lp = self.cfg.loops[child_li];
                        const child_hdr = child_lp.header;
                        const child_hp = cand_child_hp;
                        const child_ty = self.func.instConst(InstId.fromIndex(child_hp)).ty;
                        var nested_ok = self.val_is_vgpr[child_hp] and
                            child_ty == hp_ty and
                            claimed_hdr[child_hp] and
                            coalesce_target[child_hp] == none_u32;

                        // Every reachable entry predecessor of `child_hdr` from outside `child_li`
                        // must reside in `li` and supply `hp` at `child_hp_slot`.
                        if (nested_ok) {
                            for (self.cfg.preds(child_hdr)) |pred_bb| {
                                if (!self.cfg.isReachable(pred_bb) or self.isInLoop(pred_bb, child_li)) continue;
                                if (!self.isInLoop(pred_bb, li)) {
                                    nested_ok = false;
                                    break;
                                }
                                const ptid = self.func.blockConst(pred_bb).terminator() orelse {
                                    nested_ok = false;
                                    break;
                                };
                                const pterm = self.func.instConst(ptid);
                                const CheckEntry = struct {
                                    c: *const Compiler,
                                    hdr: BlockId,
                                    slot: usize,
                                    hp: u32,
                                    ok: *bool,
                                };
                                var ce_ctx: CheckEntry = .{
                                    .c = self,
                                    .hdr = child_hdr,
                                    .slot = child_hp_slot,
                                    .hp = hp,
                                    .ok = &nested_ok,
                                };
                                try self.func.forEachSuccEdge(pterm, &ce_ctx, error{}, struct {
                                    fn cb(x: *CheckEntry, tgt: BlockId, args_r: ExtraRange) error{}!void {
                                        if (tgt != x.hdr) return;
                                        const args = x.c.func.extraInsts(args_r);
                                        if (args[x.slot].index() != x.hp) x.ok.* = false;
                                    }
                                }.cb);
                                if (!nested_ok) break;
                            }
                        }

                        // Pass 2: validate all outer backedges, child entries, and exits.
                        var saw_back_child = false;
                        var accounted_hp_edges: u32 = 0;
                        if (nested_ok) {
                            const CheckNested = struct {
                                c: *const Compiler,
                                ct: []const u32,
                                outer_hdr: BlockId,
                                outer_exit: BlockId,
                                child_hdr: BlockId,
                                hp_slot: usize,
                                child_slot: usize,
                                hp: u32,
                                child_hp: u32,
                                ok: *bool,
                                saw_child: *bool,
                                acc_hp: *u32,
                            };
                            var cn: CheckNested = .{
                                .c = self,
                                .ct = coalesce_target,
                                .outer_hdr = lp.header,
                                .outer_exit = exit_bb,
                                .child_hdr = child_hdr,
                                .hp_slot = hp_idx,
                                .child_slot = child_hp_slot,
                                .hp = hp,
                                .child_hp = child_hp,
                                .ok = &nested_ok,
                                .saw_child = &saw_back_child,
                                .acc_hp = &accounted_hp_edges,
                            };
                            for (loop_blocks) |lb| {
                                const tid = self.func.blockConst(lb).terminator() orelse continue;
                                const term = self.func.instConst(tid);
                                try self.func.forEachSuccEdge(term, &cn, error{}, struct {
                                    fn cb(x: *CheckNested, tgt: BlockId, args_r: ExtraRange) error{}!void {
                                        const args = x.c.func.extraInsts(args_r);
                                        if (tgt == x.outer_hdr) {
                                            for (args, 0..) |aid, slot| {
                                                const ai = aid.index();
                                                const root = resolveRoot(x.ct, ai);
                                                if (slot == x.hp_slot) {
                                                    if (ai == x.hp) {
                                                        x.acc_hp.* += 1;
                                                    } else if (root == x.child_hp) {
                                                        x.saw_child.* = true;
                                                    } else {
                                                        x.ok.* = false;
                                                    }
                                                } else if (ai == x.hp or root == x.child_hp) {
                                                    x.ok.* = false;
                                                }
                                            }
                                        } else if (tgt == x.child_hdr) {
                                            for (args, 0..) |aid, slot| {
                                                if (aid.index() == x.hp) {
                                                    if (slot == x.child_slot) {
                                                        x.acc_hp.* += 1;
                                                    } else {
                                                        x.ok.* = false;
                                                    }
                                                }
                                            }
                                        } else if (tgt == x.outer_exit) {
                                            for (args) |aid| {
                                                if (aid.index() == x.hp) x.acc_hp.* += 1;
                                            }
                                        } else {
                                            for (args) |aid| {
                                                if (aid.index() == x.hp) x.ok.* = false;
                                            }
                                        }
                                    }
                                }.cb);
                                if (!nested_ok) break;
                            }
                        }

                        // Pass 3: prove `hp` and the `child_hp` equivalence class are strictly
                        // disjoint across every block in `li` (so inner in-place writes never
                        // clobber a still-live `hp`).
                        if (nested_ok and saw_back_child and accounted_hp_edges == edge_use_count[hp]) {
                            const hdr_live_in = live_in[@as(usize, lp.header.index()) * words .. (@as(usize, lp.header.index()) + 1) * words];
                            for (0..n_i) |idx| {
                                if (idx != child_hp and resolveRoot(coalesce_target, @intCast(idx)) != child_hp) continue;
                                if (testBit(hdr_live_in, @intCast(idx))) {
                                    nested_ok = false;
                                    break;
                                }
                            }
                            if (nested_ok) {
                                for (loop_blocks) |lb| {
                                    const lbi: usize = lb.index();
                                    const lb_in = live_in[lbi * words .. (lbi + 1) * words];
                                    if (self.isInLoop(lb, child_li)) {
                                        if (testBit(lb_in, hp)) {
                                            nested_ok = false;
                                            break;
                                        }
                                        // Check `hp` isn't live-out of any child block either.
                                        if (self.func.blockConst(lb).terminator()) |tid| {
                                            const term = self.func.instConst(tid);
                                            const OutChk = struct { li_tbl: []const u64, w: usize, hp: u32, ok: *bool };
                                            var oc: OutChk = .{ .li_tbl = live_in, .w = words, .hp = hp, .ok = &nested_ok };
                                            try self.func.forEachSuccEdge(term, &oc, error{}, struct {
                                                fn cb(x: *OutChk, tgt: BlockId, _: ExtraRange) error{}!void {
                                                    const s_in = x.li_tbl[@as(usize, tgt.index()) * x.w .. (@as(usize, tgt.index()) + 1) * x.w];
                                                    if (testBit(s_in, x.hp)) x.ok.* = false;
                                                }
                                            }.cb);
                                            if (!nested_ok) break;
                                        }
                                    } else {
                                        const hp_in = testBit(lb_in, hp);
                                        var hp_term_use = false;
                                        if (self.func.blockConst(lb).terminator()) |tid| {
                                            const term = self.func.instConst(tid);
                                            const TermChk = struct { func: *const Func, hp: u32, used: *bool };
                                            var tc: TermChk = .{ .func = self.func, .hp = hp, .used = &hp_term_use };
                                            try self.func.forEachSuccEdge(term, &tc, error{}, struct {
                                                fn cb(x: *TermChk, _: BlockId, args_r: ExtraRange) error{}!void {
                                                    for (x.func.extraInsts(args_r)) |aid| {
                                                        if (aid.index() == x.hp) x.used.* = true;
                                                    }
                                                }
                                            }.cb);
                                        }
                                        if (hp_in or hp_term_use) {
                                            for (0..n_i) |idx| {
                                                if (idx != child_hp and resolveRoot(coalesce_target, @intCast(idx)) != child_hp) continue;
                                                if (testBit(lb_in, @intCast(idx)) or (hp_term_use and def_block[idx] == lbi)) {
                                                    nested_ok = false;
                                                    break;
                                                }
                                            }
                                            if (!nested_ok) break;
                                        }
                                    }
                                }
                            }
                            if (nested_ok) child_hp_opt = child_hp;
                        }
                    }
                }

                // Check whether a unique `exit_p` in `exit_bb.params` matches `(hp, next_p_opt | child_hp_opt)`.
                var matched_exit_p: ?u32 = null;
                var exit_conflict = false;
                const next_pos: u32 = if (next_p_opt) |np| self.inst_pos[np] else std.math.maxInt(u32);
                const first_pos: u32 = if (next_p_opt != null) chain_first_pos else std.math.maxInt(u32);

                if (!hp_exit_live) {
                    for (exit_params, 0..) |ep_id, ep_idx| {
                    const ep = ep_id.index();
                    var ep_uses_pair = false;
                    var ep_all_valid = true;

                    const CheckExit = struct {
                        c: *const Compiler,
                        ct: []const u32,
                        exit_b: BlockId,
                        src_term_pos: u32,
                        ep_slot: usize,
                        hp: u32,
                        np_opt: ?u32,
                        chp_opt: ?u32,
                        first_pos: u32,
                        np_pos: u32,
                        uses_pair: *bool,
                        all_valid: *bool,
                    };
                    for (loop_blocks) |lb| {
                        const tid = self.func.blockConst(lb).terminator() orelse continue;
                        const term = self.func.instConst(tid);
                        var ce: CheckExit = .{
                            .c = self,
                            .ct = coalesce_target,
                            .exit_b = exit_bb,
                            .src_term_pos = self.term_pos[lb.index()],
                            .ep_slot = ep_idx,
                            .hp = hp,
                            .np_opt = next_p_opt,
                            .chp_opt = child_hp_opt,
                            .first_pos = first_pos,
                            .np_pos = next_pos,
                            .uses_pair = &ep_uses_pair,
                            .all_valid = &ep_all_valid,
                        };
                        try self.func.forEachSuccEdge(term, &ce, error{}, struct {
                            fn cb(x: *CheckExit, tgt: BlockId, args_r: ExtraRange) error{}!void {
                                if (tgt != x.exit_b) return;
                                const aid = x.c.func.extraInsts(args_r)[x.ep_slot].index();
                                if (aid == x.hp) {
                                    x.uses_pair.* = true;
                                    // If `chain[0]` overwrites `hp` in place, any exit passing old `hp`
                                    // must execute strictly before `chain[0]`.
                                    if (x.np_opt != null and x.src_term_pos >= x.first_pos) {
                                        x.all_valid.* = false;
                                    }
                                } else if (x.np_opt != null and aid == x.np_opt.?) {
                                    x.uses_pair.* = true;
                                    if (x.src_term_pos <= x.np_pos) {
                                        x.all_valid.* = false;
                                    }
                                } else if (x.chp_opt != null and resolveRoot(x.ct, aid) == x.chp_opt.?) {
                                    x.uses_pair.* = true;
                                } else {
                                    x.all_valid.* = false;
                                }
                            }
                        }.cb);
                    }

                    if (ep_uses_pair) {
                        if (!ep_all_valid) {
                            exit_conflict = true;
                        } else if (!exit_has_ext_pred and start_pos[ep] >= start_pos[hp]) {
                            const ep_ty = self.func.instConst(ep_id).ty;
                            const ep_ok = self.val_is_vgpr[ep] and
                                ep_ty == hp_ty and
                                coalesce_target[ep] == none_u32 and
                                self.headerLoopId(exit_bb) == null;
                            if (!ep_ok or matched_exit_p != null) {
                                exit_conflict = true;
                            } else {
                                matched_exit_p = ep;
                            }
                        }
                    }
                }
                }

                if (exit_conflict) continue;

                // Commit in-place `next_p` chain, nested `child_hp`, and/or `exit_p` coalescing onto `hp`.
                if (next_p_opt != null) {
                    for (chain_buf[0..chain_len]) |cn| {
                        coalesce_target[cn] = hp;
                    }
                    claimed_hdr[hp] = true;
                }
                if (child_hp_opt) |chp| {
                    for (0..n_i) |idx| {
                        if (idx == chp or resolveRoot(coalesce_target, @intCast(idx)) == chp) {
                            if (start_pos[idx] != none_u32) {
                                start_pos[hp] = @min(start_pos[hp], start_pos[idx]);
                                end_pos[hp] = @max(end_pos[hp], end_pos[idx]);
                            }
                        }
                    }
                    coalesce_target[chp] = hp;
                    claimed_hdr[hp] = true;
                }
                if (matched_exit_p) |ep| {
                    coalesce_target[ep] = hp;
                    start_pos[hp] = @min(start_pos[hp], start_pos[ep]);
                    end_pos[hp] = @max(end_pos[hp], end_pos[ep]);
                    claimed_hdr[hp] = true;
                }
            }
        }
    }

    fn appendInterval(
        self: *const Compiler,
        sgpr_list: *std.ArrayListUnmanaged(Interval),
        vgpr_list: *std.ArrayListUnmanaged(Interval),
        iid: u32,
        start: u32,
        end: u32,
    ) Allocator.Error!void {
        const ty = self.func.instConst(InstId.fromIndex(iid)).ty;
        const is_wide = (ty == .i64 or ty == .ptr);
        if (ty == .i1) {
            try sgpr_list.append(self.gpa, .{
                .iid = iid,
                .start = start,
                .end = end,
                .width = 2,
                .is_vgpr = false,
                .kind = .mask64,
            });
            return;
        }
        if (self.val_is_vgpr[iid]) {
            try vgpr_list.append(self.gpa, .{
                .iid = iid,
                .start = start,
                .end = end,
                .width = if (is_wide) 2 else 1,
                .is_vgpr = true,
                .kind = if (is_wide) .vgpr64 else .vgpr32,
            });
        } else {
            try sgpr_list.append(self.gpa, .{
                .iid = iid,
                .start = start,
                .end = end,
                .width = if (is_wide) 2 else 1,
                .is_vgpr = false,
                .kind = if (is_wide) .sgpr64 else .sgpr32,
            });
        }
    }

    /// Poletto-Sarkar linear scan assigning lowest free register (even-aligned for pairs).
    /// Returns `null` without erroring when any interval cannot fit below `limit`.
    fn tryLinearScan(self: *Compiler, intervals: []Interval, start_reg: u16, limit: u16) ?u16 {
        std.mem.sort(Interval, intervals, {}, struct {
            fn lt(_: void, a: Interval, b: Interval) bool {
                if (a.start != b.start) return a.start < b.start;
                return a.end < b.end;
            }
        }.lt);

        var active_end: [256]u32 = @splat(0);
        var high_water: u16 = start_reg;

        for (intervals) |iv| {
            // Expire finished intervals strictly before `iv.start`.
            const step: u16 = if (iv.width == 2) 2 else 1;
            const first: u16 = if (iv.width == 2) (start_reg + 1) & ~@as(u16, 1) else start_reg;
            var chosen: ?u16 = null;
            var r: u16 = first;
            while (r + iv.width <= limit) : (r += step) {
                var ok = active_end[r] <= iv.start;
                if (iv.width == 2 and active_end[r + 1] > iv.start) ok = false;
                if (ok) {
                    chosen = r;
                    break;
                }
            }
            const reg = chosen orelse return null;
            active_end[reg] = iv.end;
            if (iv.width == 2) active_end[reg + 1] = iv.end;
            if (reg + iv.width > high_water) high_water = reg + iv.width;
            self.locs[iv.iid] = .{ .kind = iv.kind, .reg = @intCast(reg) };
        }
        return high_water;
    }

    fn linearScan(self: *Compiler, intervals: []Interval, start_reg: u16, limit: u16) EmitError!u16 {
        return self.tryLinearScan(intervals, start_reg, limit) orelse
            failWhy(self.opts, error.OutOfRegisters, "register pool exhausted");
    }

    /// Places scratch pairs, nested `saved_exec` SGPR pairs, and optional `wg_size_x` SGPR
    /// directly above the linear-scan high-water marks.
    fn finalizeRegisterBudget(self: *Compiler, sgpr_hi: u16, vgpr_hi: u16) EmitError!void {
        const s_base: u16 = (sgpr_hi + 1) & ~@as(u16, 1);
        const exec_slots_regs: u16 = self.max_exec_slots * 2;
        var s_end: u16 = s_base + 4 + exec_slots_regs;
        if (self.uses_wg_size_x) {
            if (s_end >= sgpr_limit) {
                return failWhy(self.opts, error.OutOfRegisters, "SGPR budget exceeded by workgroup_size_x");
            }
            self.wg_size_x_sgpr = @intCast(s_end);
            s_end += 1;
        }
        if (self.opts.trace_waves) {
            // Reserve even-aligned `t_start[0:1]` + `hw_id` strictly above all user/scratch SGPRs.
            const t_base: u16 = (s_end + 1) & ~@as(u16, 1);
            if (t_base + 3 > sgpr_limit) {
                return failWhy(self.opts, error.OutOfRegisters, "SGPR budget exceeded by trace_waves");
            }
            self.trace_tstart_sgpr = @intCast(t_base);
            self.trace_hwid_sgpr = @intCast(t_base + 2);
            s_end = t_base + 3;
        }
        if (s_end > sgpr_limit) {
            return failWhy(self.opts, error.OutOfRegisters, "SGPR scratch/exec budget exceeded");
        }
        self.sc_s0 = @intCast(s_base);
        self.sc_s1 = @intCast(s_base + 2);
        self.exec_slots_base = @intCast(s_base + 4);
        self.total_sgprs = s_end;

        const v_base: u16 = (vgpr_hi + 1) & ~@as(u16, 1);
        const scratch_vgprs: u16 = if (self.needs_sc_v3 or self.opts.trace_waves) 8 else 6;
        const v_end: u16 = v_base + scratch_vgprs;
        if (v_end > vgpr_limit) {
            return failWhy(self.opts, error.OutOfRegisters, "VGPR scratch budget exceeded");
        }
        self.sc_v0 = @intCast(v_base);
        self.sc_v1 = @intCast(v_base + 2);
        self.sc_v2 = @intCast(v_base + 4);
        self.sc_v3 = if (scratch_vgprs >= 8) @intCast(v_base + 6) else @intCast(v_base + 4);
        self.total_vgprs = v_end;
    }

    fn allocExecSlot(self: *Compiler) EmitError!u7 {
        if (self.used_exec_slots >= self.max_exec_slots) {
            return failWhy(self.opts, error.OutOfRegisters, "exec save stack overflow");
        }
        const reg: u7 = self.exec_slots_base + @as(u7, @intCast(self.used_exec_slots * 2));
        self.used_exec_slots += 1;
        return reg;
    }

    fn freeExecSlot(self: *Compiler) void {
        assert(self.used_exec_slots > 0);
        self.used_exec_slots -= 1;
    }

    // --- Waitcnt & hazard tracking helpers ---

    fn flushLgkm(self: *Compiler) Allocator.Error!void {
        if (!self.any_lgkm_pending and !self.store_lgkm_pending) return;
        try self.code.append(self.gpa, enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0x3f, 7, 0)));
        @memset(&self.sgpr_lgkm_pending, false);
        @memset(&self.vgpr_lgkm_pending, false);
        self.store_lgkm_pending = false;
        self.any_lgkm_pending = false;
    }

    fn flushVm(self: *Compiler) Allocator.Error!void {
        if (self.vmem_seq <= self.vmem_min_completed_seq) return;
        try self.code.append(self.gpa, enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0, 7, 0xf)));
        self.vmem_min_completed_seq = self.vmem_seq;
    }

    fn flushAllWaits(self: *Compiler) Allocator.Error!void {
        const need_lgkm = self.any_lgkm_pending or self.store_lgkm_pending;
        const need_vm = self.vmem_seq > self.vmem_min_completed_seq;
        if (!need_lgkm and !need_vm) return;
        const vmcnt: u6 = if (need_vm) 0 else 0x3f;
        const lgkmcnt: u4 = if (need_lgkm) 0 else 0xf;
        try self.code.append(self.gpa, enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(vmcnt, 7, lgkmcnt)));
        if (need_lgkm) {
            @memset(&self.sgpr_lgkm_pending, false);
            @memset(&self.vgpr_lgkm_pending, false);
            self.store_lgkm_pending = false;
            self.any_lgkm_pending = false;
        }
        if (need_vm) {
            self.vmem_min_completed_seq = self.vmem_seq;
        }
    }

    /// Waits for VMEM FIFO sequence `req_seq` using exact 6-bit `s_waitcnt vmcnt(N)` (`0..62`).
    ///
    /// Why: Keeping newer in-flight `global_load`s running (`N = vmem_seq - req_seq`) overlaps
    /// DRAM latency with VALU compute. Falls back to `vmcnt(0)` whenever a `global_store` was
    /// issued strictly after `req_seq`, since GFX9 VMEM store acknowledgements can decrement
    /// `vmcnt` before older loads return data.
    fn waitVmemSeq(self: *Compiler, req_seq: u64) Allocator.Error!void {
        if (req_seq <= self.vmem_min_completed_seq) return;
        const keep_u64: u64 = if (self.vmem_store_seq > req_seq)
            0
        else
            @min(self.vmem_seq - req_seq, @as(u64, 62));
        const keep: u6 = @intCast(keep_u64);
        try self.code.append(self.gpa, enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(keep, 7, 0xf)));
        self.vmem_min_completed_seq = self.vmem_seq - keep_u64;
    }

    fn waitSgpr(self: *Compiler, s: u7, width: u8) Allocator.Error!void {
        if (!self.any_lgkm_pending) return;
        if (self.sgpr_lgkm_pending[s] or (width == 2 and self.sgpr_lgkm_pending[s + 1])) {
            try self.flushLgkm();
        }
    }

    fn waitVgpr(self: *Compiler, v: u8, width: u8) Allocator.Error!void {
        const req_seq = if (width == 2)
            @max(self.vgpr_vmem_seq[v], self.vgpr_vmem_seq[v + 1])
        else
            self.vgpr_vmem_seq[v];
        if (req_seq > self.vmem_min_completed_seq) {
            try self.waitVmemSeq(req_seq);
        }
        if (self.any_lgkm_pending) {
            if (self.vgpr_lgkm_pending[v] or (width == 2 and self.vgpr_lgkm_pending[v + 1])) {
                try self.flushLgkm();
            }
        }
    }

    fn waitLoc(self: *Compiler, loc: ValLoc) Allocator.Error!void {
        switch (loc.kind) {
            .sgpr32 => try self.waitSgpr(@intCast(loc.reg), 1),
            .sgpr64, .mask64 => try self.waitSgpr(@intCast(loc.reg), 2),
            .vgpr32 => try self.waitVgpr(loc.reg, 1),
            .vgpr64 => try self.waitVgpr(loc.reg, 2),
            .none, .imm_inline32 => {},
        }
    }

    fn markSgprLgkm(self: *Compiler, s: u7, width: u8) void {
        self.sgpr_lgkm_pending[s] = true;
        if (width == 2) self.sgpr_lgkm_pending[s + 1] = true;
        self.any_lgkm_pending = true;
    }

    fn markVgprLgkm(self: *Compiler, v: u8, width: u8) void {
        self.vgpr_lgkm_pending[v] = true;
        if (width == 2) self.vgpr_lgkm_pending[v + 1] = true;
        self.any_lgkm_pending = true;
    }

    fn markVgprVm(self: *Compiler, v: u8, width: u8) void {
        self.vmem_seq += 1;
        self.vgpr_vmem_seq[v] = self.vmem_seq;
        if (width == 2) self.vgpr_vmem_seq[v + 1] = self.vmem_seq;
    }

    fn markStoreVm(self: *Compiler) void {
        self.vmem_seq += 1;
        self.vmem_store_seq = self.vmem_seq;
    }

    // --- Structured emission ---

    fn emitBranchPlaceholder(self: *Compiler, op: u7) Allocator.Error!usize {
        const idx = self.code.items.len;
        try self.code.append(self.gpa, enc.sopp(op, 0));
        return idx;
    }

    fn patchBranch(self: *Compiler, branch_idx: usize, target_idx: usize) EmitError!void {
        const rel: i64 = @as(i64, @intCast(target_idx)) - @as(i64, @intCast(branch_idx + 1));
        if (rel < std.math.minInt(i16) or rel > std.math.maxInt(i16)) {
            return failWhy(self.opts, error.Unsupported, "branch offset exceeds simm16");
        }
        const op: u7 = @truncate((self.code.items[branch_idx] >> 16) & 0x7f);
        self.code.items[branch_idx] = enc.sopp(op, @intCast(rel));
    }

    /// If `target` is the enclosing loop's header or exit block, emits the required
    /// backedge or deferred exit branch (flushing pending waits first) and returns `true`.
    fn emitLoopBoundaryJump(self: *Compiler, loop_idx: usize, target: BlockId) EmitError!bool {
        const lp = self.loop_plans[loop_idx];
        if (target == lp.header) {
            try self.flushAllWaits();
            const lc = self.findLoopCtx(loop_idx).?;
            const back = try self.emitBranchPlaceholder(enc.Sopp.branch);
            try self.patchBranch(back, lc.header_off);
            return true;
        }
        if (target == lp.exit_bb) {
            try self.flushAllWaits();
            const lc = self.findLoopCtx(loop_idx).?;
            const br = try self.emitBranchPlaceholder(enc.Sopp.branch);
            try lc.exit_patches.append(self.gpa, br);
            return true;
        }
        return false;
    }

    fn emitRegion(self: *Compiler, entry: BlockId, stop_bb: ?BlockId, active_loop_idx: ?usize) EmitError!void {
        var cur: BlockId = entry;
        while (true) {
            if (stop_bb) |s| {
                if (cur == s) return;
            }
            if (self.emitted_blocks[cur.index()]) {
                return failWhy(self.opts, error.Unsupported, "non-hammock shared block unsupported");
            }

            if (self.headerLoopId(cur)) |lid| {
                if (active_loop_idx == null or active_loop_idx.? != lid.index()) {
                    try self.emitLoop(lid);
                    cur = self.loop_plans[lid.index()].exit_bb;
                    if (active_loop_idx) |outer_li| {
                        if (try self.emitLoopBoundaryJump(outer_li, cur)) return;
                    }
                    continue;
                }
            }

            self.emitted_blocks[cur.index()] = true;
            self.block_code_off[cur.index()] = @intCast(self.code.items.len);
            try self.emitBlockInsts(cur);

            const term_id = self.func.blockConst(cur).terminator() orelse return;
            const term = self.func.instConst(term_id);
            switch (term.op) {
                .ret, .trap, .unreach => {
                    try self.flushAllWaits();
                    return;
                },
                .jmp => {
                    const tgt = term.data.jmp.target;
                    const args = self.func.extraInsts(term.data.jmp.args);
                    try self.emitParallelCopies(tgt, args);
                    try self.flushAllWaits();
                    if (active_loop_idx) |li| {
                        if (try self.emitLoopBoundaryJump(li, tgt)) return;
                    }
                    cur = tgt;
                },
                .br_if => {
                    const br = self.func.getBrIf(term.data.br_if.payload);
                    const cond_loc = self.locs[term.data.br_if.cond.index()];
                    const then_args = self.func.extraInsts(br.then_args);
                    const else_args = self.func.extraInsts(br.else_args);

                    // Check if this `br_if` exits the currently active natural loop.
                    if (active_loop_idx) |li| {
                        const lp = self.loop_plans[li];
                        const then_in = self.isInLoop(br.then_bb, li);
                        const else_in = self.isInLoop(br.else_bb, li);
                        if (then_in != else_in) {
                            try self.emitLoopExitBranch(li, cond_loc, then_in, br.then_bb, then_args, br.else_bb, else_args);
                            const stay_bb = if (then_in) br.then_bb else br.else_bb;
                            if (stay_bb == lp.header) return;
                            cur = stay_bb;
                            continue;
                        }
                    }

                    const ipd_u32 = self.ipdom[cur.index()];
                    const merge_bb: ?BlockId = if (ipd_u32 < self.num_blocks) BlockId.fromIndex(ipd_u32) else null;
                    const cond_div = self.val_wave_div[term.data.br_if.cond.index()] or
                        self.blk_wave_div[cur.index()];
                    const inner_stop = merge_bb orelse stop_bb;

                    if (!cond_div) {
                        // Uniform branch: test active lanes against `cond_loc` (SCC=0 => false).
                        try self.waitLoc(cond_loc);
                        try self.flushAllWaits();
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b64, self.sc_s0, enc.src_exec_lo, cond_loc.reg));
                        const to_else = try self.emitBranchPlaceholder(enc.Sopp.cbranch_scc0);

                        if (then_args.len > 0) try self.emitParallelCopies(br.then_bb, then_args);
                        if (br.then_bb != merge_bb) {
                            try self.emitRegion(br.then_bb, inner_stop, active_loop_idx);
                        }
                        try self.flushAllWaits();
                        const need_else = (br.else_bb != merge_bb and br.else_bb != br.then_bb) or else_args.len > 0;
                        if (need_else) {
                            const to_merge = try self.emitBranchPlaceholder(enc.Sopp.branch);
                            try self.patchBranch(to_else, self.code.items.len);
                            if (else_args.len > 0) try self.emitParallelCopies(br.else_bb, else_args);
                            if (br.else_bb != merge_bb and br.else_bb != br.then_bb) {
                                try self.emitRegion(br.else_bb, inner_stop, active_loop_idx);
                            }
                            try self.flushAllWaits();
                            try self.patchBranch(to_merge, self.code.items.len);
                        } else {
                            try self.patchBranch(to_else, self.code.items.len);
                        }
                    } else {
                        // Divergent branch: save `exec`, mask to `then`, invert for `else`, restore.
                        try self.waitLoc(cond_loc);
                        try self.flushAllWaits();
                        const saved = try self.allocExecSlot();
                        defer self.freeExecSlot();
                        const then_has_ret = try self.regionMayReturn(br.then_bb, inner_stop);
                        const need_else = (br.else_bb != merge_bb and br.else_bb != br.then_bb) or else_args.len > 0;
                        const else_exec_opt: ?u7 = if (then_has_ret and need_else) try self.allocExecSlot() else null;
                        defer if (else_exec_opt != null) self.freeExecSlot();

                        if (else_exec_opt) |else_exec| {
                            // Preserve original `saved & ~cond` upfront because `then` may narrow `exec`.
                            try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, saved, enc.src_exec_lo));
                            try self.code.append(self.gpa, enc.sop2(enc.Sop2.andn2_b64, else_exec, saved, cond_loc.reg));
                            try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b64, enc.src_exec_lo, saved, cond_loc.reg));
                        } else {
                            try self.code.append(self.gpa, enc.sop1(enc.Sop1.and_saveexec_b64, saved, cond_loc.reg));
                        }
                        const to_else = try self.emitBranchPlaceholder(enc.Sopp.cbranch_execz);

                        if (then_args.len > 0) try self.emitParallelCopies(br.then_bb, then_args);
                        if (br.then_bb != merge_bb) {
                            try self.emitRegion(br.then_bb, inner_stop, active_loop_idx);
                        }
                        try self.flushAllWaits();
                        try self.patchBranch(to_else, self.code.items.len);

                        if (need_else) {
                            if (else_exec_opt) |else_exec| {
                                try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, enc.src_exec_lo, else_exec));
                            } else {
                                // Safe even when `then` skipped (`exec == 0` -> `saved & ~0 == saved`).
                                try self.code.append(self.gpa, enc.sop2(enc.Sop2.andn2_b64, enc.src_exec_lo, saved, enc.src_exec_lo));
                            }
                            const to_merge = try self.emitBranchPlaceholder(enc.Sopp.cbranch_execz);
                            if (else_args.len > 0) try self.emitParallelCopies(br.else_bb, else_args);
                            if (br.else_bb != merge_bb and br.else_bb != br.then_bb) {
                                try self.emitRegion(br.else_bb, inner_stop, active_loop_idx);
                            }
                            try self.flushAllWaits();
                            try self.patchBranch(to_merge, self.code.items.len);
                        }
                        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, enc.src_exec_lo, saved));
                    }

                    if (merge_bb) |mb| {
                        cur = mb;
                        if (active_loop_idx) |li| {
                            if (try self.emitLoopBoundaryJump(li, cur)) return;
                        }
                        continue;
                    }
                    return;
                },
                else => return failWhy(self.opts, error.Unsupported, "unsupported terminator"),
            }
        }
    }

    /// Returns true if any block reachable from `entry` before `stop_bb` ends in
    /// `ret`/`trap`/`unreach`, using an iterative worklist to avoid exponential blowup.
    fn regionMayReturn(self: *const Compiler, entry: BlockId, stop_bb: ?BlockId) Allocator.Error!bool {
        if (stop_bb) |s| {
            if (entry == s) return false;
        }
        const seen = try self.gpa.alloc(bool, self.num_blocks);
        defer self.gpa.free(seen);
        @memset(seen, false);
        var stack: std.ArrayListUnmanaged(BlockId) = .empty;
        defer stack.deinit(self.gpa);
        seen[entry.index()] = true;
        try stack.append(self.gpa, entry);

        while (stack.pop()) |cur| {
            const term_id = self.func.blockConst(cur).terminator() orelse continue;
            const term = self.func.instConst(term_id);
            switch (term.op) {
                .ret, .trap, .unreach => return true,
                .jmp => {
                    const t = term.data.jmp.target;
                    if (stop_bb == null or t != stop_bb.?) {
                        if (!seen[t.index()]) {
                            seen[t.index()] = true;
                            try stack.append(self.gpa, t);
                        }
                    }
                },
                .br_if => {
                    const br = self.func.getBrIf(term.data.br_if.payload);
                    const targets = [_]BlockId{ br.then_bb, br.else_bb };
                    for (targets) |t| {
                        if (stop_bb == null or t != stop_bb.?) {
                            if (!seen[t.index()]) {
                                seen[t.index()] = true;
                                try stack.append(self.gpa, t);
                            }
                        }
                    }
                },
                else => {},
            }
        }
        return false;
    }

    fn findLoopCtx(self: *Compiler, loop_idx: usize) ?*LoopCtx {
        var i = self.active_loops.items.len;
        while (i > 0) {
            i -= 1;
            if (self.active_loops.items[i].loop_id.index() == loop_idx) {
                return &self.active_loops.items[i];
            }
        }
        return null;
    }

    fn emitLoop(self: *Compiler, lid: LoopId) EmitError!void {
        const li = lid.index();
        const lp = self.loop_plans[li];
        try self.flushAllWaits();

        const saved_exec: ?u7 = if (lp.divergent) blk: {
            const reg = try self.allocExecSlot();
            try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, reg, enc.src_exec_lo));
            break :blk reg;
        } else null;
        defer if (saved_exec != null) self.freeExecSlot();

        const header_off: u32 = @intCast(self.code.items.len);
        try self.active_loops.append(self.gpa, .{
            .loop_id = lid,
            .header = lp.header,
            .exit_bb = lp.exit_bb,
            .header_off = header_off,
            .saved_exec = saved_exec,
        });
        defer {
            var popped = self.active_loops.pop().?;
            popped.exit_patches.deinit(self.gpa);
        }

        const header = lp.header;
        self.emitted_blocks[header.index()] = true;
        self.block_code_off[header.index()] = header_off;
        try self.emitBlockInsts(header);

        const term_id = self.func.blockConst(header).terminator() orelse return;
        const term = self.func.instConst(term_id);
        switch (term.op) {
            .jmp => {
                const tgt = term.data.jmp.target;
                const args = self.func.extraInsts(term.data.jmp.args);
                try self.emitParallelCopies(tgt, args);
                try self.flushAllWaits();
                if (tgt == header) {
                    const back = try self.emitBranchPlaceholder(enc.Sopp.branch);
                    try self.patchBranch(back, header_off);
                } else {
                    try self.emitRegion(tgt, header, li);
                }
            },
            .br_if => {
                const br = self.func.getBrIf(term.data.br_if.payload);
                const cond_loc = self.locs[term.data.br_if.cond.index()];
                const then_args = self.func.extraInsts(br.then_args);
                const else_args = self.func.extraInsts(br.else_args);
                const then_in = self.isInLoop(br.then_bb, li);
                const else_in = self.isInLoop(br.else_bb, li);
                if (then_in != else_in) {
                    try self.emitLoopExitBranch(li, cond_loc, then_in, br.then_bb, then_args, br.else_bb, else_args);
                    const stay_bb = if (then_in) br.then_bb else br.else_bb;
                    if (stay_bb != header) {
                        try self.emitRegion(stay_bb, header, li);
                    }
                } else {
                    return failWhy(self.opts, error.Unsupported, "complex loop header branch unsupported");
                }
            },
            else => return failWhy(self.opts, error.Unsupported, "unsupported loop header terminator"),
        }

        // Patch all loop exits to land here, then restore `exec` for divergent loops.
        const exit_off = self.code.items.len;
        const lc = &self.active_loops.items[self.active_loops.items.len - 1];
        for (lc.exit_patches.items) |patch_idx| {
            try self.patchBranch(patch_idx, exit_off);
        }
        if (saved_exec) |s_reg| {
            try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, enc.src_exec_lo, s_reg));
        }
    }

    fn emitLoopExitBranch(
        self: *Compiler,
        loop_idx: usize,
        cond_loc: ValLoc,
        then_stays: bool,
        then_bb: BlockId,
        then_args: []const InstId,
        else_bb: BlockId,
        else_args: []const InstId,
    ) EmitError!void {
        const lc = self.findLoopCtx(loop_idx).?;
        const header_off = lc.header_off;
        const stay_bb = if (then_stays) then_bb else else_bb;
        const stay_args = if (then_stays) then_args else else_args;
        const exit_bb = if (then_stays) else_bb else then_bb;
        const exit_args = if (then_stays) else_args else then_args;

        try self.waitLoc(cond_loc);
        try self.flushAllWaits();

        if (!self.loop_plans[loop_idx].divergent) {
            // Uniform loop exit: test active lanes vs `cond_loc` without touching `exec`.
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b64, self.sc_s0, enc.src_exec_lo, cond_loc.reg));
            const exit_op: u7 = if (then_stays) enc.Sopp.cbranch_scc0 else enc.Sopp.cbranch_scc1;
            if (exit_args.len == 0) {
                // Direct conditional branch to loop exit: eliminates `s_branch +1; s_branch exit` trampoline.
                const to_exit = try self.emitBranchPlaceholder(exit_op);
                try lc.exit_patches.append(self.gpa, to_exit);
                if (stay_args.len > 0) {
                    try self.emitParallelCopies(stay_bb, stay_args);
                    try self.flushAllWaits();
                }
                if (stay_bb == lc.header) {
                    const back = try self.emitBranchPlaceholder(enc.Sopp.branch);
                    try self.patchBranch(back, header_off);
                }
                return;
            }
            const to_exit_copy = try self.emitBranchPlaceholder(exit_op);
            if (stay_args.len > 0) try self.emitParallelCopies(stay_bb, stay_args);
            try self.flushAllWaits();
            var after_stay: ?usize = null;
            if (stay_bb == lc.header) {
                const back = try self.emitBranchPlaceholder(enc.Sopp.branch);
                try self.patchBranch(back, header_off);
            } else {
                after_stay = try self.emitBranchPlaceholder(enc.Sopp.branch);
            }
            try self.patchBranch(to_exit_copy, self.code.items.len);
            try self.emitParallelCopies(exit_bb, exit_args);
            try self.flushAllWaits();
            const jmp_exit = try self.emitBranchPlaceholder(enc.Sopp.branch);
            try lc.exit_patches.append(self.gpa, jmp_exit);
            if (after_stay) |p| try self.patchBranch(p, self.code.items.len);
            return;
        }

        // Divergent loop exit:
        // Compute `stay_mask = exec & (then_stays ? cond : ~cond)`.
        // When `exit_args` are present, keep `stay_mask` in a dedicated exec slot so
        // `emitParallelCopies` cycle breaking (which uses `self.sc_s0`) cannot clobber it.
        const stay_reg: u7 = if (exit_args.len > 0) try self.allocExecSlot() else self.sc_s0;
        defer if (exit_args.len > 0) self.freeExecSlot();

        if (then_stays) {
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b64, stay_reg, enc.src_exec_lo, cond_loc.reg));
        } else {
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.andn2_b64, stay_reg, enc.src_exec_lo, cond_loc.reg));
        }
        // Copy exit args strictly for lanes exiting on this iteration (`exit_lanes = exec & ~stay_mask`).
        if (exit_args.len > 0) {
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.andn2_b64, self.sc_s1, enc.src_exec_lo, stay_reg));
            try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, enc.src_exec_lo, self.sc_s1));
            const skip_exit_copy = try self.emitBranchPlaceholder(enc.Sopp.cbranch_execz);
            try self.emitParallelCopies(exit_bb, exit_args);
            try self.flushAllWaits();
            try self.patchBranch(skip_exit_copy, self.code.items.len);
        }
        // Keep only continuing lanes active; exit loop when none remain.
        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, enc.src_exec_lo, stay_reg));
        const to_exit = try self.emitBranchPlaceholder(enc.Sopp.cbranch_execz);
        try lc.exit_patches.append(self.gpa, to_exit);

        if (stay_args.len > 0) try self.emitParallelCopies(stay_bb, stay_args);
        try self.flushAllWaits();
        if (stay_bb == lc.header) {
            const back = try self.emitBranchPlaceholder(enc.Sopp.branch);
            try self.patchBranch(back, header_off);
        }
    }

    // --- Parallel copies for SSA block parameters ---

    fn emitParallelCopies(self: *Compiler, target: BlockId, args: []const InstId) EmitError!void {
        const params = self.func.blockConst(target).params.items;
        assert(params.len == args.len);
        if (params.len == 0) return;

        const Copy = struct { dst: ValLoc, src: ValLoc, ty: ScalarType, done: bool };
        var copies: std.ArrayListUnmanaged(Copy) = .empty;
        defer copies.deinit(self.gpa);

        for (params, args) |pid, aid| {
            const dst = self.locs[pid.index()];
            const src = self.locs[aid.index()];
            if (dst.kind == .none or src.kind == .none) continue;
            if (dst.kind == src.kind and dst.reg == src.reg) continue;
            try copies.append(self.gpa, .{
                .dst = dst,
                .src = src,
                .ty = self.func.instConst(pid).ty,
                .done = false,
            });
        }

        var remaining = copies.items.len;
        while (remaining > 0) {
            var progressed = false;
            for (copies.items) |*cp| {
                if (cp.done) continue;
                var clobbered = false;
                for (copies.items) |other| {
                    if (other.done) continue;
                    if (locsOverlap(cp.dst, other.src)) {
                        clobbered = true;
                        break;
                    }
                }
                if (!clobbered) {
                    try self.emitCopy(cp.dst, cp.src);
                    cp.done = true;
                    remaining -= 1;
                    progressed = true;
                }
            }
            if (!progressed) {
                // Break cycle via dedicated scratch pair.
                var idx: usize = 0;
                while (copies.items[idx].done) : (idx += 1) {}
                const first = &copies.items[idx];
                const tmp_loc: ValLoc = switch (first.dst.kind) {
                    .sgpr32 => .{ .kind = .sgpr32, .reg = self.sc_s0 },
                    .sgpr64 => .{ .kind = .sgpr64, .reg = self.sc_s0 },
                    .mask64 => .{ .kind = .mask64, .reg = self.sc_s0 },
                    .vgpr32 => .{ .kind = .vgpr32, .reg = self.sc_v0 },
                    .vgpr64 => .{ .kind = .vgpr64, .reg = self.sc_v0 },
                    .none, .imm_inline32 => unreachable,
                };
                try self.emitCopy(tmp_loc, first.dst);
                const old_dst = first.dst;
                for (copies.items) |*other| {
                    if (!other.done and locsOverlap(other.src, old_dst)) {
                        other.src = tmp_loc;
                    }
                }
                try self.emitCopy(first.dst, first.src);
                first.done = true;
                remaining -= 1;
            }
        }
    }

    fn locsOverlap(a: ValLoc, b: ValLoc) bool {
        if (a.kind == .none or b.kind == .none or a.kind == .imm_inline32 or b.kind == .imm_inline32) return false;
        const a_is_v = (a.kind == .vgpr32 or a.kind == .vgpr64);
        const b_is_v = (b.kind == .vgpr32 or b.kind == .vgpr64);
        if (a_is_v != b_is_v) return false;
        const a_w: u8 = if (a.kind == .sgpr64 or a.kind == .vgpr64 or a.kind == .mask64) 2 else 1;
        const b_w: u8 = if (b.kind == .sgpr64 or b.kind == .vgpr64 or b.kind == .mask64) 2 else 1;
        return a.reg < b.reg + b_w and b.reg < a.reg + a_w;
    }

    /// Merges a 64-bit lane mask in `raw_reg` into `dst_reg` while preserving inactive
    /// lanes (`dst ^= (dst ^ raw) & exec`). Uses `self.sc_s1` as scratch so `self.sc_s0`
    /// remains untouched for callers such as `emitParallelCopies` cycle breaking.
    fn emitMaskedMask64Write(self: *Compiler, dst_reg: u7, raw_reg: u7) Allocator.Error!void {
        try self.code.append(self.gpa, enc.sop2(enc.Sop2.xor_b64, self.sc_s1, dst_reg, raw_reg));
        try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b64, self.sc_s1, self.sc_s1, enc.src_exec_lo));
        try self.code.append(self.gpa, enc.sop2(enc.Sop2.xor_b64, dst_reg, dst_reg, self.sc_s1));
    }

    fn emitCopy(self: *Compiler, dst: ValLoc, src: ValLoc) EmitError!void {
        if (dst.kind == src.kind and dst.reg == src.reg) return;
        try self.waitLoc(src);
        try self.waitLoc(dst); // avoid WAW with unconsumed global load
        switch (dst.kind) {
            .mask64 => {
                if (src.kind != .mask64) {
                    return failWhy(self.opts, error.Unsupported, "invalid mask64 copy source");
                }
                try self.emitMaskedMask64Write(@intCast(dst.reg), @intCast(src.reg));
            },
            .sgpr32 => {
                const s: u8 = switch (src.kind) {
                    .sgpr32, .imm_inline32 => src.reg,
                    else => return failWhy(self.opts, error.Unsupported, "cannot copy VGPR to SGPR"),
                };
                try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg), s));
            },
            .sgpr64 => {
                const s: u8 = switch (src.kind) {
                    .sgpr64 => src.reg,
                    else => return failWhy(self.opts, error.Unsupported, "cannot copy VGPR64 to SGPR64"),
                };
                try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, @intCast(dst.reg), s));
            },
            .vgpr32 => {
                const s: u9 = switch (src.kind) {
                    .sgpr32 => enc.sgpr(@intCast(src.reg)),
                    .imm_inline32 => @as(u9, src.reg),
                    .vgpr32 => enc.vgpr(src.reg),
                    else => return failWhy(self.opts, error.Unsupported, "invalid vgpr32 copy source"),
                };
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, s));
            },
            .vgpr64 => {
                switch (src.kind) {
                    .sgpr64 => {
                        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.sgpr(@intCast(src.reg))));
                        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg + 1, enc.sgpr(@intCast(src.reg + 1))));
                    },
                    .vgpr64 => {
                        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.vgpr(src.reg)));
                        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg + 1, enc.vgpr(src.reg + 1)));
                    },
                    else => return failWhy(self.opts, error.Unsupported, "invalid vgpr64 copy source"),
                }
            },
            .none, .imm_inline32 => {},
        }
    }

    // --- Per-instruction `gfx90c` lowering ---

    fn emitBlockInsts(self: *Compiler, bb: BlockId) EmitError!void {
        const prev_preserve = self.preserve_inactive_mask64;
        self.preserve_inactive_mask64 = self.div_loop_block[bb.index()];
        defer self.preserve_inactive_mask64 = prev_preserve;
        self.addr_cache.kind = .none;

        for (self.blockInsts(bb)) |iid| {
            const inst = self.func.instConst(iid);
            if (inst.op.isTerminator()) break;
            if (self.fused_into[iid.index()] != std.math.maxInt(u32)) continue;
            if (self.subreg_src[iid.index()] != std.math.maxInt(u32)) continue;
            const dst = self.locs[iid.index()];
            // Zero-emit constants cannot clobber `sc_v2` or cached index VGPRs.
            if ((inst.op == .iconst or inst.op == .fconst) and (dst.kind == .none or dst.kind == .imm_inline32)) continue;
            const f_kind = self.fusions[iid.index()].kind;
            if (f_kind != .global_addr and f_kind != .shared_addr) {
                self.addr_cache.kind = .none;
            }
            try self.emitInst(iid, inst, dst);
        }
    }

    fn emitInst(self: *Compiler, iid: InstId, inst: *const Inst, dst: ValLoc) EmitError!void {
        // Guard against overwriting an unconsumed load destination (WAW).
        if (dst.kind != .none) try self.waitLoc(dst);

        const f = self.fusions[iid.index()];
        if (f.kind == .bfe_u32) {
            return self.emitBfeU32(f, dst);
        }
        if (f.kind == .mad_f32) {
            return self.emitMadF32(f, dst);
        }
        if (f.kind == .extract_hi32) {
            return self.emitExtractHi32(inst, f, dst);
        }
        if (f.kind == .pack_u64) {
            return self.emitPackU64(f, dst);
        }

        switch (inst.op) {
            .iconst, .fconst => try self.emitConst(inst, dst),
            .undef => {
                if (dst.kind == .vgpr32) {
                    try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.src_zero));
                } else if (dst.kind == .vgpr64) {
                    try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.src_zero));
                    try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg + 1, enc.src_zero));
                } else if (dst.kind == .sgpr32) {
                    try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg), enc.src_zero));
                } else if (dst.kind == .sgpr64) {
                    try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, @intCast(dst.reg), enc.src_zero));
                } else if (dst.kind == .mask64) {
                    const d: u7 = @intCast(dst.reg);
                    if (self.preserve_inactive_mask64) {
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.andn2_b64, d, d, enc.src_exec_lo));
                    } else {
                        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, d, enc.src_zero));
                    }
                }
            },
            .gpu_builtin => try self.emitBuiltin(inst.data.gpu_builtin, dst),
            .gpu_push_const => try self.emitPushConst(inst.ty, inst.data.gpu_push_const, dst),
            .gpu_shared_ptr => try self.emitSharedPtr(inst.data.slot_off.slot, inst.data.slot_off.off, dst),
            .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s => try self.emitIntBin(inst, dst),
            .div_u, .rem_u => try self.emitUdivRem(inst, dst),
            .neg, .bit_not => try self.emitIntUn(inst, dst),
            .ptr_add => try self.emitAdd64(dst, self.locs[inst.data.bin.a.index()], self.locs[inst.data.bin.b.index()]),
            .fadd, .fsub, .fmul, .fmin, .fmax => try self.emitFloatBin(inst, dst),
            .fdiv => try self.emitFdiv(inst, dst),
            .fneg => {
                const a = self.locs[inst.data.un.a.index()];
                try self.waitLoc(a);
                const av = try self.toVgpr32(a, self.sc_v0);
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.xor_b32, dst.reg, enc.src_literal, @intCast(av - 256)));
                try self.code.append(self.gpa, 0x8000_0000);
            },
            .fabs => {
                const a = self.locs[inst.data.un.a.index()];
                try self.waitLoc(a);
                const av = try self.toVgpr32(a, self.sc_v0);
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.and_b32, dst.reg, enc.src_literal, @intCast(av - 256)));
                try self.code.append(self.gpa, 0x7fff_ffff);
            },
            .fma => {
                const a = self.locs[inst.data.fma.a.index()];
                const b = self.locs[inst.data.fma.b.index()];
                const c = self.locs[inst.data.fma.c.index()];
                try self.waitLoc(a);
                try self.waitLoc(b);
                try self.waitLoc(c);
                const av = try self.toVgpr32(a, self.sc_v0);
                const bv = try self.toVgpr32(b, self.sc_v0 + 1);
                const cv = try self.toVgpr32(c, self.sc_v1);
                const w = enc.vop3a(enc.Vop3.fma_f32, dst.reg, av, bv, cv);
                try self.code.appendSlice(self.gpa, &w);
            },
            .gpu_pk_fma_f16 => {
                // Move all three operands into VGPRs so VOP3P never hits constant-bus limits
                // or GFX9 FP16 inline-constant reinterpretation on raw 32-bit bit patterns.
                const a = self.locs[inst.data.fma.a.index()];
                const b = self.locs[inst.data.fma.b.index()];
                const c = self.locs[inst.data.fma.c.index()];
                try self.waitLoc(a);
                try self.waitLoc(b);
                try self.waitLoc(c);
                const av = try self.toVgpr32(a, self.sc_v0);
                const bv = try self.toVgpr32(b, self.sc_v0 + 1);
                const cv = try self.toVgpr32(c, self.sc_v1);
                const w = enc.vop3pPkFmaF16(dst.reg, av, bv, cv);
                try self.code.appendSlice(self.gpa, &w);
            },
            .fsqrt => {
                const a = self.locs[inst.data.un.a.index()];
                try self.waitLoc(a);
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.sqrt_f32, dst.reg, try self.locToSrc9(a)));
            },
            .fexp => try self.emitFexp(inst, dst),
            .icmp => try self.emitICmp(inst, dst),
            .fcmp => try self.emitFCmp(inst, dst),
            .select => try self.emitSelect(inst, dst),
            .zext, .sext, .trunc, .bitcast, .ptr_to_int, .int_to_ptr, .int_to_float_s, .int_to_float_u, .f16_to_f32, .float_to_int_s, .float_to_int_u => try self.emitCast(inst, dst),
            .load => {
                if (self.ptr_is_shared[inst.data.load.ptr.index()]) {
                    try self.emitSharedLoad(iid, inst, dst);
                } else {
                    try self.emitGlobalLoad(iid, inst, dst);
                }
            },
            .store => {
                if (self.ptr_is_shared[inst.data.store.ptr.index()]) {
                    try self.emitSharedStore(iid, inst);
                } else {
                    try self.emitGlobalStore(iid, inst);
                }
            },
            .gpu_barrier => {
                try self.flushAllWaits();
                if (inst.data.gpu_barrier == .workgroup) {
                    try self.code.append(self.gpa, enc.sopp(enc.Sopp.barrier, 0));
                }
            },
            .gpu_subgroup => try self.emitSubgroupReduce(inst.data.gpu_subgroup.op, inst.data.gpu_subgroup.a, dst),
            .gpu_atomic => try self.emitGlobalAtomic(inst, dst),
            else => return failWhy(self.opts, error.Unsupported, "unhandled opcode during emission"),
        }
    }

    fn emitConst(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none or dst.kind == .imm_inline32) return;
        const val = inst.data.imm64;
        switch (dst.kind) {
            .mask64 => {
                const d: u7 = @intCast(dst.reg);
                if (self.preserve_inactive_mask64) {
                    if ((val & 1) != 0) {
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.or_b64, d, d, enc.src_exec_lo));
                    } else {
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.andn2_b64, d, d, enc.src_exec_lo));
                    }
                } else {
                    const src: u8 = if ((val & 1) != 0) enc.src_neg1 else enc.src_zero;
                    try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, d, src));
                }
            },
            .sgpr32 => try self.emitMovImm32S(@intCast(dst.reg), @truncate(val)),
            .sgpr64 => {
                try self.emitMovImm32S(@intCast(dst.reg), @truncate(val));
                try self.emitMovImm32S(@intCast(dst.reg + 1), @truncate(val >> 32));
            },
            .vgpr32 => try self.emitMovLitV(dst.reg, @truncate(val)),
            .vgpr64 => {
                try self.emitMovLitV(dst.reg, @truncate(val));
                try self.emitMovLitV(dst.reg + 1, @truncate(val >> 32));
            },
            .none, .imm_inline32 => {},
        }
    }

    fn emitMovImm32S(self: *Compiler, sdst: u7, bits: u32) Allocator.Error!void {
        if (enc.inlineConst(bits)) |ic| {
            try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, sdst, ic));
        } else {
            try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, sdst, enc.src_literal));
            try self.code.append(self.gpa, bits);
        }
    }

    fn emitMovLitV(self: *Compiler, vdst: u8, bits: u32) Allocator.Error!void {
        if (enc.inlineConst(bits)) |ic| {
            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, vdst, ic));
        } else {
            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, vdst, enc.src_literal));
            try self.code.append(self.gpa, bits);
        }
    }

    fn locToSrc9(self: *const Compiler, loc: ValLoc) EmitError!u9 {
        return switch (loc.kind) {
            .sgpr32 => enc.sgpr(@intCast(loc.reg)),
            .imm_inline32 => @as(u9, loc.reg),
            .vgpr32 => enc.vgpr(loc.reg),
            else => failWhy(self.opts, error.Unsupported, "expected 32-bit operand"),
        };
    }

    /// Ensures `loc` resides in a VGPR (copying into `scratch` if it lives in an SGPR or inline const).
    fn toVgpr32(self: *Compiler, loc: ValLoc, scratch: u8) EmitError!u9 {
        return switch (loc.kind) {
            .vgpr32 => enc.vgpr(loc.reg),
            .sgpr32 => {
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, scratch, enc.sgpr(@intCast(loc.reg))));
                return enc.vgpr(scratch);
            },
            .imm_inline32 => {
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, scratch, @as(u9, loc.reg)));
                return enc.vgpr(scratch);
            },
            else => failWhy(self.opts, error.Unsupported, "expected 32-bit operand for VGPR"),
        };
    }

    /// Ensures `loc` resides in a 64-bit VGPR pair (copying into `scratch_even` if SGPR64).
    fn toVgpr64(self: *Compiler, loc: ValLoc, scratch_even: u8) EmitError!u8 {
        return switch (loc.kind) {
            .vgpr64 => loc.reg,
            .sgpr64 => {
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, scratch_even, enc.sgpr(@intCast(loc.reg))));
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, scratch_even + 1, enc.sgpr(@intCast(loc.reg + 1))));
                return scratch_even;
            },
            else => failWhy(self.opts, error.Unsupported, "expected 64-bit operand for VGPR64"),
        };
    }

    fn emitBuiltin(self: *Compiler, bi: ir.GpuBuiltin, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        switch (bi) {
            .group_id_x => {
                if (dst.kind == .sgpr32) {
                    try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg), sgpr_sys_wg_id_x));
                } else {
                    try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.sgpr(sgpr_sys_wg_id_x)));
                }
            },
            .group_id_y => {
                assert(self.uses_wg_id_y);
                if (dst.kind == .sgpr32) {
                    try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg), sgpr_sys_wg_id_y));
                } else {
                    try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.sgpr(sgpr_sys_wg_id_y)));
                }
            },
            .local_id_x => {
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.vgpr(vgpr_sys_tid_x)));
            },
            .workgroup_size_x => {
                const wg = self.wg_size_x_sgpr.?;
                if (dst.kind == .sgpr32) {
                    try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg), wg));
                } else {
                    try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.sgpr(wg)));
                }
            },
            .global_id_x => {
                const wg = self.wg_size_x_sgpr.?;
                try self.code.append(self.gpa, enc.sop2(enc.Sop2.mul_i32, self.sc_s0, sgpr_sys_wg_id_x, wg));
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.add_u32, dst.reg, enc.sgpr(self.sc_s0), vgpr_sys_tid_x));
            },
            .subgroup_lane_id => {
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.and_b32, dst.reg, enc.inlineConst(63).?, vgpr_sys_tid_x));
            },
            .subgroup_id => {
                // On Wave64 with 1D workgroup, wave index within workgroup is `local_id_x >> 6`.
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.lshrrev_b32, dst.reg, enc.inlineConst(6).?, vgpr_sys_tid_x));
            },
            .num_subgroups => {
                // Dynamically computes `ceil(workgroup_size_x / 64)` from `dispatch_ptr.workgroup_size_x`.
                const wg = self.wg_size_x_sgpr.?;
                if (dst.kind == .sgpr32) {
                    const d: u7 = @intCast(dst.reg);
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.add_u32, d, wg, enc.inlineConst(63).?));
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.lshr_b32, d, d, enc.inlineConst(6).?));
                } else {
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.add_u32, self.sc_s0, wg, enc.inlineConst(63).?));
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.lshr_b32, self.sc_s0, self.sc_s0, enc.inlineConst(6).?));
                    try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.sgpr(self.sc_s0)));
                }
            },
            .subgroup_size => {
                const c64 = enc.inlineConst(64).?;
                if (dst.kind == .sgpr32) {
                    try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg), c64));
                } else {
                    try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, c64));
                }
            },
            else => return failWhy(self.opts, error.Unsupported, "unsupported gpu_builtin"),
        }
    }

    /// Materializes a `.shared` (LDS) pointer as its flat 32-bit byte offset zero-extended to 64 bits.
    fn emitSharedPtr(self: *Compiler, slot: ir.SlotId, off: u32, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const base_off: u32 = self.shared_slot_offsets[slot.index()] + off;
        switch (dst.kind) {
            .sgpr64 => {
                try self.emitMovImm32S(@intCast(dst.reg), base_off);
                try self.emitMovImm32S(@intCast(dst.reg + 1), 0);
            },
            .vgpr64 => {
                try self.emitMovLitV(dst.reg, base_off);
                try self.emitMovLitV(dst.reg + 1, 0);
            },
            else => return failWhy(self.opts, error.Unsupported, "invalid gpu_shared_ptr destination"),
        }
    }

    /// Emits `exp(x) = exp2(x * log2(e))` using `v_mul_f32` (`0x3fb8aa3b`) + `v_exp_f32`.
    fn emitFexp(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const a = self.locs[inst.data.un.a.index()];
        try self.waitLoc(a);
        const av = try self.toVgpr32(a, self.sc_v0);
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.mul_f32, self.sc_v0, enc.src_literal, @intCast(av - 256)));
        try self.code.append(self.gpa, 0x3fb8_aa3b); // log2(e) = 1.4426950408889634
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.exp_f32, dst.reg, enc.vgpr(self.sc_v0)));
    }

    /// Emits full IEEE-754 exact `f32` division (`a / b`, <= 0.5 ULP) using GCN5's hardware
    /// `v_div_scale_f32` / `v_rcp_f32` / `v_fma_f32` / `v_div_fmas_f32` / `v_div_fixup_f32` sequence.
    ///
    /// Why: Naive Newton-Raphson (`y * (2 - b * y)`) produces `NaN` when `b = +Inf` (e.g.
    /// quick-GeGLU `1 / (1 + exp(-1.702 * -100))`), whereas `v_div_fixup_f32` handles `+Inf`,
    /// `-Inf`, `0.0`, `NaN`, subnormals, and normal rounding bit-identically to IEEE-754.
    fn emitFdiv(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const a = self.locs[inst.data.bin.a.index()];
        const b = self.locs[inst.data.bin.b.index()];
        try self.waitLoc(a);
        try self.waitLoc(b);
        const va = try self.toVgpr32(a, self.sc_v0);
        const vb = try self.toVgpr32(b, self.sc_v0 + 1);
        const t0: u8 = self.sc_v1; // scaled b
        const t1: u8 = self.sc_v1 + 1; // reciprocal
        const t2: u8 = self.sc_v2; // rcp residual, then scaled a
        const t3: u8 = self.sc_v2 + 1; // quotient
        const t4: u8 = self.sc_v3; // quotient residual
        const c1_f: u9 = enc.inlineConst(@bitCast(@as(f32, 1.0))).?;
        const vcc: u7 = @intCast(enc.src_vcc_lo);

        const s1 = enc.vop3b(enc.Vop3.div_scale_f32, t0, vcc, vb, vb, va);
        try self.code.appendSlice(self.gpa, &s1);
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.rcp_f32, t1, enc.vgpr(t0)));
        const s3 = enc.vop3aNeg(enc.Vop3.fma_f32, t2, enc.vgpr(t0), enc.vgpr(t1), c1_f, 0b001);
        try self.code.appendSlice(self.gpa, &s3);
        const s4 = enc.vop3a(enc.Vop3.fma_f32, t1, enc.vgpr(t2), enc.vgpr(t1), enc.vgpr(t1));
        try self.code.appendSlice(self.gpa, &s4);
        const s5 = enc.vop3b(enc.Vop3.div_scale_f32, t2, vcc, va, vb, va);
        try self.code.appendSlice(self.gpa, &s5);
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.mul_f32, t3, enc.vgpr(t2), t1));
        const s7 = enc.vop3aNeg(enc.Vop3.fma_f32, t4, enc.vgpr(t0), enc.vgpr(t3), enc.vgpr(t2), 0b001);
        try self.code.appendSlice(self.gpa, &s7);
        const s8 = enc.vop3a(enc.Vop3.fma_f32, t3, enc.vgpr(t4), enc.vgpr(t1), enc.vgpr(t3));
        try self.code.appendSlice(self.gpa, &s8);
        const s9 = enc.vop3aNeg(enc.Vop3.fma_f32, t4, enc.vgpr(t0), enc.vgpr(t3), enc.vgpr(t2), 0b001);
        try self.code.appendSlice(self.gpa, &s9);
        const s10 = enc.vop3a(enc.Vop3.div_fmas_f32, t3, enc.vgpr(t4), enc.vgpr(t1), enc.vgpr(t3));
        try self.code.appendSlice(self.gpa, &s10);
        const s11 = enc.vop3a(enc.Vop3.div_fixup_f32, dst.reg, enc.vgpr(t3), vb, va);
        try self.code.appendSlice(self.gpa, &s11);
    }

    /// Emits branchless exact unsigned integer division (`.div_u`) or remainder (`.rem_u`) for
    /// `i8`/`i16`/`i32` using `v_rcp_iflag_f32` + 1 integer Newton step + 2 exact corrections.
    ///
    /// How: Scaling `rcp(f32(b))` by `0x4f7ffffc` (`2^32 - 1024`) guarantees `y * b < 2^32`
    /// strictly for every `b >= 1` despite `f32` conversion/reciprocal rounding, so the
    /// integer Newton step `y += mul_hi(-y * b, y)` never overshoots `floor(2^32 / b)`.
    /// Consequently `q = mul_hi(a, y)` satisfies `floor(a / b) - 2 <= q <= floor(a / b)`,
    /// making two branchless `if (r >= b)` adjustments exact across the entire `u32` domain.
    fn emitUdivRem(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const a = self.locs[inst.data.bin.a.index()];
        const b = self.locs[inst.data.bin.b.index()];
        try self.waitLoc(a);
        try self.waitLoc(b);
        const va = try self.normalizeSub32V(a, inst.ty, false, self.sc_v0);
        const vb = try self.normalizeSub32V(b, inst.ty, false, self.sc_v0 + 1);
        const vb_idx: u8 = @intCast(vb - 256);

        const y: u8 = self.sc_v1;
        const tmp: u8 = self.sc_v1 + 1;
        const q: u8 = self.sc_v2;
        const r: u8 = self.sc_v2 + 1;
        const adj: u8 = self.sc_v3;
        const cond_s: u7 = self.sc_s0;

        // 1. Initial reciprocal estimate `y = trunc((2^32 - 1024) * rcp_iflag(f32(b)))`.
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.cvt_f32_u32, y, vb));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.rcp_iflag_f32, y, enc.vgpr(y)));
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.mul_f32, y, enc.src_literal, y));
        try self.code.append(self.gpa, 0x4f7f_fffc); // 2^32 - 1024
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.cvt_u32_f32, y, enc.vgpr(y)));

        // 2. Integer Newton refinement: `y += mul_hi(-y * b, y)`.
        const w_yb = enc.vop3a(enc.Vop3.mul_lo_u32, tmp, enc.vgpr(y), vb, 0);
        try self.code.appendSlice(self.gpa, &w_yb);
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.sub_u32, tmp, enc.src_zero, tmp));
        const w_yc = enc.vop3a(enc.Vop3.mul_hi_u32, tmp, enc.vgpr(tmp), enc.vgpr(y), 0);
        try self.code.appendSlice(self.gpa, &w_yc);
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.add_u32, y, enc.vgpr(y), tmp));

        // 3. Initial quotient & exact non-negative remainder: `q = mul_hi(a, y); r = a - q * b`.
        const w_q = enc.vop3a(enc.Vop3.mul_hi_u32, q, va, enc.vgpr(y), 0);
        try self.code.appendSlice(self.gpa, &w_q);
        const w_qb = enc.vop3a(enc.Vop3.mul_lo_u32, tmp, enc.vgpr(q), vb, 0);
        try self.code.appendSlice(self.gpa, &w_qb);
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.sub_u32, r, va, tmp));

        // 4. First branchless adjustment (`if (r >= b) { q += 1; r -= b; }`).
        const c1 = enc.vopcE64(enc.vopcICmp32(.uge), cond_s, enc.vgpr(r), vb);
        try self.code.appendSlice(self.gpa, &c1);
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.add_u32, adj, enc.inlineConst(1).?, q));
        const q1 = enc.vop3a(enc.Vop3.cndmask_b32, q, enc.vgpr(q), enc.vgpr(adj), enc.sgpr(cond_s));
        try self.code.appendSlice(self.gpa, &q1);
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.sub_u32, adj, enc.vgpr(r), vb_idx));
        const r1 = enc.vop3a(enc.Vop3.cndmask_b32, r, enc.vgpr(r), enc.vgpr(adj), enc.sgpr(cond_s));
        try self.code.appendSlice(self.gpa, &r1);

        // 5. Second branchless adjustment producing final quotient or remainder directly in `dst`.
        const c2 = enc.vopcE64(enc.vopcICmp32(.uge), cond_s, enc.vgpr(r), vb);
        try self.code.appendSlice(self.gpa, &c2);
        if (inst.op == .div_u) {
            try self.code.append(self.gpa, enc.vop2(enc.Vop2.add_u32, adj, enc.inlineConst(1).?, q));
            const q2 = enc.vop3a(enc.Vop3.cndmask_b32, dst.reg, enc.vgpr(q), enc.vgpr(adj), enc.sgpr(cond_s));
            try self.code.appendSlice(self.gpa, &q2);
        } else {
            try self.code.append(self.gpa, enc.vop2(enc.Vop2.sub_u32, adj, enc.vgpr(r), vb_idx));
            const r2 = enc.vop3a(enc.Vop3.cndmask_b32, dst.reg, enc.vgpr(r), enc.vgpr(adj), enc.sgpr(cond_s));
            try self.code.appendSlice(self.gpa, &r2);
        }
    }

    fn emitPushConst(self: *Compiler, ty: ScalarType, off: u32, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const is_64 = (ty == .i64 or ty == .ptr);
        const sdst: u7 = switch (dst.kind) {
            .sgpr32, .sgpr64 => @intCast(dst.reg),
            .vgpr32, .vgpr64 => self.sc_s0,
            else => return failWhy(self.opts, error.Unsupported, "invalid push_const destination"),
        };
        if (is_64) {
            if ((off & 7) == 0) {
                const w = enc.smemLoad(enc.Smem.load_dwordx2, sdst, sgpr_user_kernarg_lo, @intCast(off));
                try self.code.appendSlice(self.gpa, &w);
                self.markSgprLgkm(sdst, 2);
            } else {
                const w0 = enc.smemLoad(enc.Smem.load_dword, sdst, sgpr_user_kernarg_lo, @intCast(off));
                const w1 = enc.smemLoad(enc.Smem.load_dword, sdst + 1, sgpr_user_kernarg_lo, @intCast(off + 4));
                try self.code.appendSlice(self.gpa, &w0);
                try self.code.appendSlice(self.gpa, &w1);
                self.markSgprLgkm(sdst, 2);
            }
            if (dst.kind == .vgpr64) {
                try self.waitSgpr(sdst, 2);
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.sgpr(sdst)));
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg + 1, enc.sgpr(sdst + 1)));
            }
        } else {
            const w = enc.smemLoad(enc.Smem.load_dword, sdst, sgpr_user_kernarg_lo, @intCast(off));
            try self.code.appendSlice(self.gpa, &w);
            self.markSgprLgkm(sdst, 1);
            if (dst.kind == .vgpr32) {
                try self.waitSgpr(sdst, 1);
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.sgpr(sdst)));
            }
        }
    }

    fn emitIntBin(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const a = self.locs[inst.data.bin.a.index()];
        const b = self.locs[inst.data.bin.b.index()];
        try self.waitLoc(a);
        try self.waitLoc(b);

        if (inst.ty == .i1) {
            const op: u7 = switch (inst.op) {
                .bit_and => enc.Sop2.and_b64,
                .bit_or => enc.Sop2.or_b64,
                .bit_xor => enc.Sop2.xor_b64,
                else => return failWhy(self.opts, error.Unsupported, "unsupported i1 binop"),
            };
            const d: u7 = @intCast(dst.reg);
            const raw: u7 = if (self.preserve_inactive_mask64) self.sc_s0 else d;
            try self.code.append(self.gpa, enc.sop2(op, raw, a.reg, b.reg));
            if (self.preserve_inactive_mask64) try self.emitMaskedMask64Write(d, raw);
            return;
        }
        if (inst.ty == .i64) {
            return self.emitIntBin64(inst.op, dst, a, b);
        }

        if (dst.kind == .sgpr32) {
            const d: u7 = @intCast(dst.reg);
            var sa: u8 = a.reg;
            const sb: u8 = b.reg;
            // Normalize dirty upper bits before sub-32-bit right shifts (`i8` / `i16`).
            if ((inst.ty == .i8 or inst.ty == .i16) and (inst.op == .shr_u or inst.op == .shr_s)) {
                if (inst.op == .shr_u) {
                    const mask: u32 = if (inst.ty == .i8) 0xff else 0xffff;
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b32, self.sc_s0, sa, enc.src_literal));
                    try self.code.append(self.gpa, mask);
                } else {
                    const sh: u32 = if (inst.ty == .i8) 24 else 16;
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.lshl_b32, self.sc_s0, sa, enc.inlineConst(sh).?));
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.ashr_i32, self.sc_s0, self.sc_s0, enc.inlineConst(sh).?));
                }
                sa = self.sc_s0;
            }
            const op: u7 = switch (inst.op) {
                .add => enc.Sop2.add_u32,
                .sub => enc.Sop2.sub_u32,
                .mul => enc.Sop2.mul_i32,
                .bit_and => enc.Sop2.and_b32,
                .bit_or => enc.Sop2.or_b32,
                .bit_xor => enc.Sop2.xor_b32,
                .shl => enc.Sop2.lshl_b32,
                .shr_u => enc.Sop2.lshr_b32,
                .shr_s => enc.Sop2.ashr_i32,
                else => unreachable,
            };
            try self.code.append(self.gpa, enc.sop2(op, d, sa, sb));
            return;
        }

        // Direct VOP2/VOP3A lowering avoiding unnecessary `v_mov` copies for inline constants
        // and SGPRs in `src0` (respecting GCN5's single constant-bus rule).
        switch (inst.op) {
            .add, .bit_and, .bit_or, .bit_xor => {
                const vop: u6 = switch (inst.op) {
                    .add => enc.Vop2.add_u32,
                    .bit_and => enc.Vop2.and_b32,
                    .bit_or => enc.Vop2.or_b32,
                    .bit_xor => enc.Vop2.xor_b32,
                    else => unreachable,
                };
                if (a.kind == .vgpr32 and b.kind != .vgpr32) {
                    try self.code.append(self.gpa, enc.vop2(vop, dst.reg, try self.locToSrc9(b), a.reg));
                } else if (b.kind == .vgpr32) {
                    try self.code.append(self.gpa, enc.vop2(vop, dst.reg, try self.locToSrc9(a), b.reg));
                } else {
                    const bv = try self.toVgpr32(b, self.sc_v0 + 1);
                    try self.code.append(self.gpa, enc.vop2(vop, dst.reg, try self.locToSrc9(a), @intCast(bv - 256)));
                }
            },
            .sub => {
                if (b.kind == .vgpr32) {
                    try self.code.append(self.gpa, enc.vop2(enc.Vop2.sub_u32, dst.reg, try self.locToSrc9(a), b.reg));
                } else if (a.kind == .vgpr32) {
                    try self.code.append(self.gpa, enc.vop2(enc.Vop2.subrev_u32, dst.reg, try self.locToSrc9(b), a.reg));
                } else {
                    const bv = try self.toVgpr32(b, self.sc_v0 + 1);
                    try self.code.append(self.gpa, enc.vop2(enc.Vop2.sub_u32, dst.reg, try self.locToSrc9(a), @intCast(bv - 256)));
                }
            },
            .mul => {
                const sa: u9 = try self.locToSrc9(a);
                const sb: u9 = if (a.kind == .sgpr32 and b.kind == .sgpr32)
                    try self.toVgpr32(b, self.sc_v0 + 1)
                else
                    try self.locToSrc9(b);
                const w = enc.vop3a(enc.Vop3.mul_lo_u32, dst.reg, sa, sb, 0);
                try self.code.appendSlice(self.gpa, &w);
            },
            // AMDGCN `v_*rev` takes `(shift_amt_src0, value_vsrc1)` — `shift_amt` can be an
            // inline constant or SGPR directly in `src0` with zero `v_mov` copies!
            .shl, .shr_u, .shr_s => {
                const av: u9 = if ((inst.ty == .i8 or inst.ty == .i16) and (inst.op == .shr_u or inst.op == .shr_s))
                    try self.normalizeSub32V(a, inst.ty, inst.op == .shr_s, self.sc_v0)
                else
                    try self.toVgpr32(a, self.sc_v0);
                const v_a: u8 = @intCast(av - 256);
                const sh_src: u9 = try self.locToSrc9(b);
                const vop: u6 = switch (inst.op) {
                    .shl => enc.Vop2.lshlrev_b32,
                    .shr_u => enc.Vop2.lshrrev_b32,
                    .shr_s => enc.Vop2.ashrrev_i32,
                    else => unreachable,
                };
                try self.code.append(self.gpa, enc.vop2(vop, dst.reg, sh_src, v_a));
            },
            else => unreachable,
        }
    }

    fn emitIntBin64(self: *Compiler, op: ir.Opcode, dst: ValLoc, a: ValLoc, b: ValLoc) EmitError!void {
        switch (op) {
            .add => try self.emitAdd64(dst, a, b),
            .sub => {
                if (dst.kind == .sgpr64) {
                    const d: u7 = @intCast(dst.reg);
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.sub_u32, d, a.reg, b.reg));
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.subb_u32, d + 1, a.reg + 1, b.reg + 1));
                } else {
                    const av = try self.toVgpr64(a, self.sc_v0);
                    const bv = try self.toVgpr64(b, self.sc_v1);
                    const w0 = enc.vop3b(enc.Vop3.sub_co_u32, dst.reg, self.sc_s0, enc.vgpr(av), enc.vgpr(bv), 0);
                    const w1 = enc.vop3b(enc.Vop3.subb_co_u32, dst.reg + 1, self.sc_s0, enc.vgpr(av + 1), enc.vgpr(bv + 1), enc.sgpr(self.sc_s0));
                    try self.code.appendSlice(self.gpa, &w0);
                    try self.code.appendSlice(self.gpa, &w1);
                }
            },
            .mul => {
                // Full 64-bit product computed into scratch pair to stay aliasing-safe.
                const av = try self.toVgpr64(a, self.sc_v0);
                const bv = try self.toVgpr64(b, self.sc_v1);
                const out_lo = self.sc_v2;
                const out_hi = self.sc_v2 + 1;
                const w_lo = enc.vop3a(enc.Vop3.mul_lo_u32, out_lo, enc.vgpr(av), enc.vgpr(bv), 0);
                const w_hi0 = enc.vop3a(enc.Vop3.mul_hi_u32, out_hi, enc.vgpr(av), enc.vgpr(bv), 0);
                try self.code.appendSlice(self.gpa, &w_lo);
                try self.code.appendSlice(self.gpa, &w_hi0);
                // `cross0_dst` may alias `av.lo` (not `av.hi`/`bv`) because `w_c1` only reads `av.hi` and `bv.lo`.
                const cross0_dst = if (dst.reg != av and dst.reg != bv) dst.reg else self.sc_v0;
                const w_c0 = enc.vop3a(enc.Vop3.mul_lo_u32, cross0_dst, enc.vgpr(av), enc.vgpr(bv + 1), 0);
                try self.code.appendSlice(self.gpa, &w_c0);
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.add_u32, out_hi, enc.vgpr(out_hi), cross0_dst));
                const w_c1 = enc.vop3a(enc.Vop3.mul_lo_u32, cross0_dst, enc.vgpr(av + 1), enc.vgpr(bv), 0);
                try self.code.appendSlice(self.gpa, &w_c1);
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.add_u32, out_hi, enc.vgpr(out_hi), cross0_dst));
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.vgpr(out_lo)));
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg + 1, enc.vgpr(out_hi)));
            },
            .bit_and, .bit_or, .bit_xor => {
                if (dst.kind == .sgpr64) {
                    const sop: u7 = switch (op) {
                        .bit_and => enc.Sop2.and_b32,
                        .bit_or => enc.Sop2.or_b32,
                        .bit_xor => enc.Sop2.xor_b32,
                        else => unreachable,
                    };
                    const d: u7 = @intCast(dst.reg);
                    try self.code.append(self.gpa, enc.sop2(sop, d, a.reg, b.reg));
                    try self.code.append(self.gpa, enc.sop2(sop, d + 1, a.reg + 1, b.reg + 1));
                } else {
                    const vop: u6 = switch (op) {
                        .bit_and => enc.Vop2.and_b32,
                        .bit_or => enc.Vop2.or_b32,
                        .bit_xor => enc.Vop2.xor_b32,
                        else => unreachable,
                    };
                    const av = try self.toVgpr64(a, self.sc_v0);
                    const bv = try self.toVgpr64(b, self.sc_v1);
                    try self.code.append(self.gpa, enc.vop2(vop, dst.reg, enc.vgpr(av), bv));
                    try self.code.append(self.gpa, enc.vop2(vop, dst.reg + 1, enc.vgpr(av + 1), bv + 1));
                }
            },
            .shl, .shr_u, .shr_s => {
                if (dst.kind == .sgpr64) {
                    const sop: u7 = switch (op) {
                        .shl => enc.Sop2.lshl_b64,
                        .shr_u => enc.Sop2.lshr_b64,
                        .shr_s => enc.Sop2.ashr_i64,
                        else => unreachable,
                    };
                    const sh_s: u8 = switch (b.kind) {
                        .sgpr32, .sgpr64, .imm_inline32 => b.reg,
                        else => return failWhy(self.opts, error.Unsupported, "expected scalar shift amount for sgpr64"),
                    };
                    try self.code.append(self.gpa, enc.sop2(sop, @intCast(dst.reg), a.reg, sh_s));
                    return;
                }
                const av = try self.toVgpr64(a, self.sc_v0);
                const sh_lo: ValLoc = switch (b.kind) {
                    .sgpr64 => .{ .kind = .sgpr32, .reg = b.reg },
                    .vgpr64 => .{ .kind = .vgpr32, .reg = b.reg },
                    else => b,
                };
                const sh = try self.locToSrc9(sh_lo);
                const vop: u10 = switch (op) {
                    .shl => enc.Vop3.lshlrev_b64,
                    .shr_u => enc.Vop3.lshrrev_b64,
                    .shr_s => enc.Vop3.ashrrev_i64,
                    else => unreachable,
                };
                const w = enc.vop3a(vop, dst.reg, sh, enc.vgpr(av), 0);
                try self.code.appendSlice(self.gpa, &w);
            },
            else => return failWhy(self.opts, error.Unsupported, "unsupported i64 binop"),
        }
    }

    /// Emits a single-cycle `v_bfe_u32` for fused `(x >> offset) & ((1 << width) - 1)`.
    fn emitBfeU32(self: *Compiler, f: FusionInfo, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const src = self.locs[f.op0.index()];
        try self.waitLoc(src);
        const w = enc.vop3a(
            enc.Vop3.bfe_u32,
            dst.reg,
            try self.locToSrc9(src),
            enc.inlineConst(f.imm_a).?,
            enc.inlineConst(f.imm_b).?,
        );
        try self.code.appendSlice(self.gpa, &w);
    }

    /// Emits a single `v_mov_b32` / `s_mov_b32` (or narrow `and_b32`) reading the high
    /// 32-bit half `src.reg + 1` of a 64-bit value, eliminating `v_lshrrev_b64` by 32.
    fn emitExtractHi32(self: *Compiler, inst: *const Inst, f: FusionInfo, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const src = self.locs[f.op0.index()];
        try self.waitLoc(src);
        const hi_src: ValLoc = switch (src.kind) {
            .sgpr64 => .{ .kind = .sgpr32, .reg = src.reg + 1 },
            .vgpr64 => .{ .kind = .vgpr32, .reg = src.reg + 1 },
            else => return failWhy(self.opts, error.Unsupported, "extract_hi32 requires 64-bit source"),
        };
        const mask: ?u32 = switch (inst.ty) {
            .i8 => 0xff,
            .i16 => 0xffff,
            else => null,
        };
        if (dst.kind == .sgpr32) {
            if (hi_src.kind != .sgpr32) {
                return failWhy(self.opts, error.Unsupported, "extract_hi32 SGPR dst requires scalar source");
            }
            if (mask) |m| {
                try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b32, @intCast(dst.reg), hi_src.reg, enc.src_literal));
                try self.code.append(self.gpa, m);
            } else {
                try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg), hi_src.reg));
            }
        } else {
            if (mask) |m| {
                // Materialize into VGPR first so `and_b32` satisfies GCN5's single constant-bus rule.
                const av = try self.toVgpr32(hi_src, self.sc_v0);
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.and_b32, dst.reg, enc.src_literal, @intCast(av - 256)));
                try self.code.append(self.gpa, m);
            } else {
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, try self.locToSrc9(hi_src)));
            }
        }
    }

    /// Packs two 32-bit values `(lo, hi)` directly into a 64-bit register pair `(dst.lo, dst.hi)`
    /// with full swap-aliasing safety when `hi` occupies `dst.lo`, eliminating `zext`/`shl`/`or`.
    fn emitPackU64(self: *Compiler, f: FusionInfo, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const lo = self.locs[f.op0.index()];
        const hi = self.locs[f.op1.index()];
        try self.waitLoc(lo);
        try self.waitLoc(hi);
        if (dst.kind == .sgpr64) {
            if (!isScalar32OrInline(lo) or !isScalar32OrInline(hi)) {
                return failWhy(self.opts, error.Unsupported, "pack_u64 SGPR dst requires scalar or inline sources");
            }
            const d_lo: u7 = @intCast(dst.reg);
            const d_hi: u7 = @intCast(dst.reg + 1);
            if (hi.kind == .sgpr32 and hi.reg == dst.reg) {
                try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, self.sc_s0, hi.reg));
                try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, d_lo, lo.reg));
                try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, d_hi, self.sc_s0));
                return;
            }
            if (!(lo.kind == .sgpr32 and lo.reg == dst.reg)) {
                try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, d_lo, lo.reg));
            }
            if (!(hi.kind == .sgpr32 and hi.reg == dst.reg + 1)) {
                try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, d_hi, hi.reg));
            }
            return;
        }
        const lo_src = try self.locToSrc9(lo);
        const hi_src = try self.locToSrc9(hi);
        if (hi.kind == .vgpr32 and hi.reg == dst.reg) {
            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, self.sc_v0, hi_src));
            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, lo_src));
            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg + 1, enc.vgpr(self.sc_v0)));
            return;
        }
        if (!(lo.kind == .vgpr32 and lo.reg == dst.reg)) {
            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, lo_src));
        }
        if (!(hi.kind == .vgpr32 and hi.reg == dst.reg + 1)) {
            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg + 1, hi_src));
        }
    }

    /// Emits full-rate `v_mac_f32_e32` (when `dst == c`, 4 bytes) or `v_mad_f32` (8 bytes)
    /// for fused `c +/- (a * b)`. Uses non-fused `mad`/`mac` rather than 1/4-rate `v_fma_f32`
    /// on consumer `gfx90c` so rounding matches separate `fmul + fadd` AND runs at 1 op/cycle.
    fn emitMadF32(self: *Compiler, f: FusionInfo, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const a = self.locs[f.op0.index()];
        const b = self.locs[f.op1.index()];
        const c = self.locs[f.op2.index()];
        try self.waitLoc(a);
        try self.waitLoc(b);
        try self.waitLoc(c);

        if (f.imm_a == 0 and c.kind == .vgpr32 and dst.reg == c.reg) {
            if (b.kind == .vgpr32) {
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.mac_f32, dst.reg, try self.locToSrc9(a), b.reg));
                return;
            }
            if (a.kind == .vgpr32) {
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.mac_f32, dst.reg, try self.locToSrc9(b), a.reg));
                return;
            }
        }

        // Enforce GCN5's single SGPR constant-bus limit (inline constants don't consume a bus).
        var sgpr_used = false;
        const sa: u9 = blk: {
            if (a.kind == .sgpr32) sgpr_used = true;
            break :blk try self.locToSrc9(a);
        };
        const sb: u9 = blk: {
            if (b.kind == .sgpr32) {
                if (sgpr_used) break :blk try self.toVgpr32(b, self.sc_v0);
                sgpr_used = true;
            }
            break :blk try self.locToSrc9(b);
        };
        const sc: u9 = blk: {
            if (c.kind == .sgpr32 and sgpr_used) {
                break :blk try self.toVgpr32(c, self.sc_v0 + 1);
            }
            break :blk try self.locToSrc9(c);
        };
        const w = enc.vop3aNeg(enc.Vop3.mad_f32, dst.reg, sa, sb, sc, @intCast(f.imm_a));
        try self.code.appendSlice(self.gpa, &w);
    }

    fn emitAdd64(self: *Compiler, dst: ValLoc, a: ValLoc, b: ValLoc) EmitError!void {
        try self.waitLoc(a);
        try self.waitLoc(b);
        if (dst.kind == .sgpr64) {
            const d: u7 = @intCast(dst.reg);
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.add_u32, d, a.reg, b.reg));
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.addc_u32, d + 1, a.reg + 1, b.reg + 1));
            return;
        }
        if ((a.kind == .sgpr64 and b.kind == .vgpr64) or (b.kind == .sgpr64 and a.kind == .vgpr64)) {
            const s = if (a.kind == .sgpr64) a else b;
            const v = if (a.kind == .vgpr64) a else b;
            try self.code.append(self.gpa, enc.vop2(enc.Vop2.add_co_u32, dst.reg, enc.sgpr(@intCast(s.reg)), v.reg));
            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, self.sc_v1, enc.sgpr(@intCast(s.reg + 1))));
            try self.code.append(self.gpa, enc.vop2(enc.Vop2.addc_co_u32, dst.reg + 1, enc.vgpr(self.sc_v1), v.reg + 1));
            return;
        }
        const av = try self.toVgpr64(a, self.sc_v0);
        const bv = try self.toVgpr64(b, self.sc_v1);
        const w0 = enc.vop3b(enc.Vop3.add_co_u32, dst.reg, self.sc_s0, enc.vgpr(av), enc.vgpr(bv), 0);
        const w1 = enc.vop3b(enc.Vop3.addc_co_u32, dst.reg + 1, self.sc_s0, enc.vgpr(av + 1), enc.vgpr(bv + 1), enc.sgpr(self.sc_s0));
        try self.code.appendSlice(self.gpa, &w0);
        try self.code.appendSlice(self.gpa, &w1);
    }

    fn emitIntUn(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const a = self.locs[inst.data.un.a.index()];
        try self.waitLoc(a);
        switch (inst.op) {
            .bit_not => {
                if (inst.ty == .i1) {
                    const d: u7 = @intCast(dst.reg);
                    const raw: u7 = if (self.preserve_inactive_mask64) self.sc_s0 else d;
                    try self.code.append(self.gpa, enc.sop1(enc.Sop1.not_b64, raw, a.reg));
                    if (self.preserve_inactive_mask64) try self.emitMaskedMask64Write(d, raw);
                } else if (inst.ty == .i64) {
                    if (dst.kind == .sgpr64) {
                        const d: u7 = @intCast(dst.reg);
                        try self.code.append(self.gpa, enc.sop1(enc.Sop1.not_b32, d, a.reg));
                        try self.code.append(self.gpa, enc.sop1(enc.Sop1.not_b32, d + 1, a.reg + 1));
                    } else {
                        const av = try self.toVgpr64(a, self.sc_v0);
                        try self.code.append(self.gpa, enc.vop1(enc.Vop1.not_b32, dst.reg, enc.vgpr(av)));
                        try self.code.append(self.gpa, enc.vop1(enc.Vop1.not_b32, dst.reg + 1, enc.vgpr(av + 1)));
                    }
                } else if (dst.kind == .sgpr32) {
                    try self.code.append(self.gpa, enc.sop1(enc.Sop1.not_b32, @intCast(dst.reg), a.reg));
                } else {
                    try self.code.append(self.gpa, enc.vop1(enc.Vop1.not_b32, dst.reg, try self.locToSrc9(a)));
                }
            },
            .neg => {
                if (inst.ty == .i64) {
                    if (dst.kind == .sgpr64) {
                        const d: u7 = @intCast(dst.reg);
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.sub_u32, d, enc.src_zero, a.reg));
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.subb_u32, d + 1, enc.src_zero, a.reg + 1));
                    } else {
                        const av = try self.toVgpr64(a, self.sc_v0);
                        const w0 = enc.vop3b(enc.Vop3.sub_co_u32, dst.reg, self.sc_s0, enc.src_zero, enc.vgpr(av), 0);
                        const w1 = enc.vop3b(enc.Vop3.subb_co_u32, dst.reg + 1, self.sc_s0, enc.src_zero, enc.vgpr(av + 1), enc.sgpr(self.sc_s0));
                        try self.code.appendSlice(self.gpa, &w0);
                        try self.code.appendSlice(self.gpa, &w1);
                    }
                } else if (dst.kind == .sgpr32) {
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.sub_u32, @intCast(dst.reg), enc.src_zero, a.reg));
                } else {
                    const av = try self.toVgpr32(a, self.sc_v0);
                    try self.code.append(self.gpa, enc.vop2(enc.Vop2.sub_u32, dst.reg, enc.src_zero, @intCast(av - 256)));
                }
            },
            else => unreachable,
        }
    }

    fn emitFloatBin(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const a = self.locs[inst.data.bin.a.index()];
        const b = self.locs[inst.data.bin.b.index()];
        try self.waitLoc(a);
        try self.waitLoc(b);
        if (inst.op == .fsub) {
            if (b.kind == .vgpr32) {
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.sub_f32, dst.reg, try self.locToSrc9(a), b.reg));
            } else if (a.kind == .vgpr32) {
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.subrev_f32, dst.reg, try self.locToSrc9(b), a.reg));
            } else {
                const bv = try self.toVgpr32(b, self.sc_v0 + 1);
                try self.code.append(self.gpa, enc.vop2(enc.Vop2.sub_f32, dst.reg, try self.locToSrc9(a), @intCast(bv - 256)));
            }
            return;
        }
        const op: u6 = switch (inst.op) {
            .fadd => enc.Vop2.add_f32,
            .fmul => enc.Vop2.mul_f32,
            .fmin => enc.Vop2.min_f32,
            .fmax => enc.Vop2.max_f32,
            else => unreachable,
        };
        if (a.kind == .vgpr32 and b.kind != .vgpr32) {
            try self.code.append(self.gpa, enc.vop2(op, dst.reg, try self.locToSrc9(b), a.reg));
        } else if (b.kind == .vgpr32) {
            try self.code.append(self.gpa, enc.vop2(op, dst.reg, try self.locToSrc9(a), b.reg));
        } else {
            const bv = try self.toVgpr32(b, self.sc_v0 + 1);
            try self.code.append(self.gpa, enc.vop2(op, dst.reg, try self.locToSrc9(a), @intCast(bv - 256)));
        }
    }

    /// Normalizes a sub-32-bit integer operand into `dst_v` (zero- or sign-extended).
    fn normalizeSub32V(self: *Compiler, loc: ValLoc, ty: ScalarType, signed: bool, scratch_v: u8) EmitError!u9 {
        const src_v = try self.toVgpr32(loc, scratch_v);
        if (ty == .i32) return src_v;
        const bits: u32 = switch (ty) {
            .i8 => 8,
            .i16 => 16,
            else => return src_v,
        };
        const op: u10 = if (signed) enc.Vop3.bfe_i32 else enc.Vop3.bfe_u32;
        const w = enc.vop3a(op, scratch_v, src_v, enc.src_zero, enc.inlineConst(bits).?);
        try self.code.appendSlice(self.gpa, &w);
        return enc.vgpr(scratch_v);
    }

    fn emitICmp(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const ic = inst.data.icmp;
        const a_ty = self.func.instConst(ic.a).ty;
        const a = self.locs[ic.a.index()];
        const b = self.locs[ic.b.index()];
        try self.waitLoc(a);
        try self.waitLoc(b);
        const d: u7 = @intCast(dst.reg);
        const raw: u7 = if (self.preserve_inactive_mask64) self.sc_s0 else d;

        if (a_ty == .i1) {
            switch (ic.cond) {
                .eq => {
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.xor_b64, self.sc_s0, a.reg, b.reg));
                    try self.code.append(self.gpa, enc.sop1(enc.Sop1.not_b64, raw, self.sc_s0));
                },
                .ne => try self.code.append(self.gpa, enc.sop2(enc.Sop2.xor_b64, raw, a.reg, b.reg)),
                else => return failWhy(self.opts, error.Unsupported, "ordered icmp on i1 unsupported"),
            }
            if (self.preserve_inactive_mask64) try self.emitMaskedMask64Write(d, raw);
            return;
        }
        if (a_ty == .i64 or a_ty == .ptr) {
            const av = try self.toVgpr64(a, self.sc_v0);
            const bv = try self.toVgpr64(b, self.sc_v1);
            const w = enc.vopcE64(enc.vopcICmp64(ic.cond), raw, enc.vgpr(av), enc.vgpr(bv));
            try self.code.appendSlice(self.gpa, &w);
            if (self.preserve_inactive_mask64) try self.emitMaskedMask64Write(d, raw);
            return;
        }
        // Fast scalar compare when both operands are uniform SGPR32/inline-const `i32`.
        if (a_ty == .i32 and isScalar32OrInline(a) and isScalar32OrInline(b)) {
            try self.code.append(self.gpa, enc.sopc(enc.sopcICmp32(ic.cond), a.reg, b.reg));
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.cselect_b64, raw, enc.src_neg1, enc.src_zero));
            if (self.preserve_inactive_mask64) try self.emitMaskedMask64Write(d, raw);
            return;
        }
        const signed = switch (ic.cond) {
            .slt, .sle, .sgt, .sge => true,
            else => false,
        };
        const av = try self.normalizeSub32V(a, a_ty, signed, self.sc_v0);
        const bv = try self.normalizeSub32V(b, a_ty, signed, self.sc_v0 + 1);
        const w = enc.vopcE64(enc.vopcICmp32(ic.cond), raw, av, bv);
        try self.code.appendSlice(self.gpa, &w);
        if (self.preserve_inactive_mask64) try self.emitMaskedMask64Write(d, raw);
    }

    fn emitFCmp(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const fc = inst.data.fcmp;
        const a = self.locs[fc.a.index()];
        const b = self.locs[fc.b.index()];
        try self.waitLoc(a);
        try self.waitLoc(b);
        const d: u7 = @intCast(dst.reg);
        const raw: u7 = if (self.preserve_inactive_mask64) self.sc_s0 else d;
        const av = try self.toVgpr32(a, self.sc_v0);
        const bv = try self.toVgpr32(b, self.sc_v0 + 1);
        const w = enc.vopcE64(enc.vopcFCmp32(fc.cond), raw, av, bv);
        try self.code.appendSlice(self.gpa, &w);
        if (self.preserve_inactive_mask64) try self.emitMaskedMask64Write(d, raw);
    }

    fn emitSelect(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const sl = inst.data.select;
        const c = self.locs[sl.cond.index()];
        const t = self.locs[sl.t.index()];
        const f = self.locs[sl.f.index()];
        try self.waitLoc(c);
        try self.waitLoc(t);
        try self.waitLoc(f);

        if (dst.kind == .mask64) {
            const d: u7 = @intCast(dst.reg);
            const raw: u7 = if (self.preserve_inactive_mask64) self.sc_s0 else d;
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b64, self.sc_s0, c.reg, t.reg));
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.andn2_b64, self.sc_s1, f.reg, c.reg));
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.or_b64, raw, self.sc_s0, self.sc_s1));
            if (self.preserve_inactive_mask64) try self.emitMaskedMask64Write(d, raw);
            return;
        }
        if (dst.kind == .sgpr32 or dst.kind == .sgpr64) {
            // `cond` is a uniform 64-bit mask: test active lanes (`SCC=1` iff true).
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b64, self.sc_s0, enc.src_exec_lo, c.reg));
            const d: u7 = @intCast(dst.reg);
            try self.code.append(self.gpa, enc.sop2(enc.Sop2.cselect_b32, d, t.reg, f.reg));
            if (dst.kind == .sgpr64) {
                try self.code.append(self.gpa, enc.sop2(enc.Sop2.cselect_b32, d + 1, t.reg + 1, f.reg + 1));
            }
            return;
        }
        // IMPORTANT: AMDGCN `v_cndmask_b32` operand order is `(false_val, true_val, cond_mask)`.
        // Materialize both data operands to VGPRs so `cond_mask` owns the sole constant bus.
        if (dst.kind == .vgpr32) {
            const fv = try self.toVgpr32(f, self.sc_v0);
            const tv = try self.toVgpr32(t, self.sc_v0 + 1);
            const w = enc.vop3a(enc.Vop3.cndmask_b32, dst.reg, fv, tv, enc.sgpr(@intCast(c.reg)));
            try self.code.appendSlice(self.gpa, &w);
        } else {
            const fv = try self.toVgpr64(f, self.sc_v0);
            const tv = try self.toVgpr64(t, self.sc_v1);
            const w0 = enc.vop3a(enc.Vop3.cndmask_b32, dst.reg, enc.vgpr(fv), enc.vgpr(tv), enc.sgpr(@intCast(c.reg)));
            const w1 = enc.vop3a(enc.Vop3.cndmask_b32, dst.reg + 1, enc.vgpr(fv + 1), enc.vgpr(tv + 1), enc.sgpr(@intCast(c.reg)));
            try self.code.appendSlice(self.gpa, &w0);
            try self.code.appendSlice(self.gpa, &w1);
        }
    }

    fn emitCast(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const a_inst = self.func.instConst(inst.data.un.a);
        const a_ty = a_inst.ty;
        const a = self.locs[inst.data.un.a.index()];
        try self.waitLoc(a);

        switch (inst.op) {
            .bitcast, .ptr_to_int, .int_to_ptr => try self.emitCopy(dst, a),
            .zext => {
                if (a_ty == .i1) {
                    if (dst.kind == .sgpr32 or dst.kind == .sgpr64) {
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b64, self.sc_s0, enc.src_exec_lo, a.reg));
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.cselect_b32, @intCast(dst.reg), enc.inlineConst(1).?, enc.src_zero));
                        if (dst.kind == .sgpr64) {
                            try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg + 1), enc.src_zero));
                        }
                    } else {
                        const w = enc.vop3a(enc.Vop3.cndmask_b32, dst.reg, enc.src_zero, enc.inlineConst(1).?, enc.sgpr(@intCast(a.reg)));
                        try self.code.appendSlice(self.gpa, &w);
                        if (dst.kind == .vgpr64) {
                            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg + 1, enc.src_zero));
                        }
                    }
                    return;
                }
                // Hardware `global_load_ubyte/ushort` and `ds_read_u8/u16` already zero-extend
                // upper bits to 0 on `gfx90c` (including wave-uniform global loads, which use
                // `global_load_ubyte/ushort` + `v_readfirstlane_b32` rather than SMEM `s_load_dword`),
                // so omit the redundant `and_b32 0xff/0xffff`. Guard here if SMEM sub-32 loads are ever added.
                const mask: ?u32 = if (a_inst.op == .load) null else switch (a_ty) {
                    .i8 => 0xff,
                    .i16 => 0xffff,
                    else => null,
                };
                if (dst.kind == .sgpr32) {
                    if (mask) |m| {
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b32, @intCast(dst.reg), a.reg, enc.src_literal));
                        try self.code.append(self.gpa, m);
                    } else {
                        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg), a.reg));
                    }
                } else if (dst.kind == .sgpr64) {
                    if (mask) |m| {
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b32, @intCast(dst.reg), a.reg, enc.src_literal));
                        try self.code.append(self.gpa, m);
                    } else {
                        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg), a.reg));
                    }
                    try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg + 1), enc.src_zero));
                } else {
                    const av = try self.toVgpr32(a, self.sc_v0);
                    if (mask) |m| {
                        try self.code.append(self.gpa, enc.vop2(enc.Vop2.and_b32, dst.reg, enc.src_literal, @intCast(av - 256)));
                        try self.code.append(self.gpa, m);
                    } else {
                        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, av));
                    }
                    if (dst.kind == .vgpr64) {
                        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg + 1, enc.src_zero));
                    }
                }
            },
            .sext => {
                if (a_ty == .i1) {
                    if (dst.kind == .vgpr32 or dst.kind == .vgpr64) {
                        const w = enc.vop3a(enc.Vop3.cndmask_b32, dst.reg, enc.src_zero, enc.src_neg1, enc.sgpr(@intCast(a.reg)));
                        try self.code.appendSlice(self.gpa, &w);
                        if (dst.kind == .vgpr64) {
                            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg + 1, enc.vgpr(dst.reg)));
                        }
                    } else {
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b64, self.sc_s0, enc.src_exec_lo, a.reg));
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.cselect_b32, @intCast(dst.reg), enc.src_neg1, enc.src_zero));
                        if (dst.kind == .sgpr64) {
                            try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg + 1), @intCast(dst.reg)));
                        }
                    }
                    return;
                }
                if (dst.kind == .sgpr32 or dst.kind == .sgpr64) {
                    if (a_ty == .i32 and dst.kind == .sgpr64) {
                        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg), a.reg));
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.ashr_i32, @intCast(dst.reg + 1), a.reg, enc.inlineConst(31).?));
                        return;
                    }
                    // Shift left then arithmetic shift right for sub-32 SGPR sext.
                    const sh: u32 = if (a_ty == .i8) 24 else 16;
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.lshl_b32, @intCast(dst.reg), a.reg, enc.inlineConst(sh).?));
                    try self.code.append(self.gpa, enc.sop2(enc.Sop2.ashr_i32, @intCast(dst.reg), @intCast(dst.reg), enc.inlineConst(sh).?));
                    if (dst.kind == .sgpr64) {
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.ashr_i32, @intCast(dst.reg + 1), @intCast(dst.reg), enc.inlineConst(31).?));
                    }
                    return;
                }
                const av = try self.toVgpr32(a, self.sc_v0);
                if (a_ty == .i8 or a_ty == .i16) {
                    const bits: u32 = if (a_ty == .i8) 8 else 16;
                    const w = enc.vop3a(enc.Vop3.bfe_i32, dst.reg, av, enc.src_zero, enc.inlineConst(bits).?);
                    try self.code.appendSlice(self.gpa, &w);
                } else {
                    try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, av));
                }
                if (dst.kind == .vgpr64) {
                    try self.code.append(self.gpa, enc.vop2(enc.Vop2.ashrrev_i32, dst.reg + 1, enc.inlineConst(31).?, dst.reg));
                }
            },
            .trunc => {
                const lo_src: ValLoc = switch (a.kind) {
                    .sgpr64 => .{ .kind = .sgpr32, .reg = a.reg },
                    .vgpr64 => .{ .kind = .vgpr32, .reg = a.reg },
                    else => a,
                };
                if (inst.ty == .i1) {
                    const d: u7 = @intCast(dst.reg);
                    const raw: u7 = if (self.preserve_inactive_mask64) self.sc_s0 else d;
                    if (isScalar32OrInline(lo_src)) {
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b32, self.sc_s0, lo_src.reg, enc.inlineConst(1).?));
                        try self.code.append(self.gpa, enc.sopc(enc.Sopc.lg_u32, self.sc_s0, enc.src_zero));
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.cselect_b64, raw, enc.src_neg1, enc.src_zero));
                        if (self.preserve_inactive_mask64) try self.emitMaskedMask64Write(d, raw);
                        return;
                    }
                    const av = try self.toVgpr32(lo_src, self.sc_v0);
                    try self.code.append(self.gpa, enc.vop2(enc.Vop2.and_b32, self.sc_v1, enc.inlineConst(1).?, @intCast(av - 256)));
                    const w = enc.vopcE64(enc.vopcICmp32(.ne), raw, enc.vgpr(self.sc_v1), enc.src_zero);
                    try self.code.appendSlice(self.gpa, &w);
                    if (self.preserve_inactive_mask64) try self.emitMaskedMask64Write(d, raw);
                    return;
                }
                const mask: ?u32 = switch (inst.ty) {
                    .i8 => 0xff,
                    .i16 => 0xffff,
                    else => null,
                };
                if (dst.kind == .sgpr32) {
                    if (mask) |m| {
                        try self.code.append(self.gpa, enc.sop2(enc.Sop2.and_b32, @intCast(dst.reg), lo_src.reg, enc.src_literal));
                        try self.code.append(self.gpa, m);
                    } else {
                        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b32, @intCast(dst.reg), lo_src.reg));
                    }
                } else {
                    const av = try self.toVgpr32(lo_src, self.sc_v0);
                    if (mask) |m| {
                        try self.code.append(self.gpa, enc.vop2(enc.Vop2.and_b32, dst.reg, enc.src_literal, @intCast(av - 256)));
                        try self.code.append(self.gpa, m);
                    } else {
                        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, av));
                    }
                }
            },
            .int_to_float_s => {
                const av = try self.normalizeSub32V(a, a_ty, true, self.sc_v0);
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.cvt_f32_i32, dst.reg, av));
            },
            .int_to_float_u => {
                const av = try self.normalizeSub32V(a, a_ty, false, self.sc_v0);
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.cvt_f32_u32, dst.reg, av));
            },
            .f16_to_f32 => {
                // GFX9 `v_cvt_f32_f16_e32` reads IEEE-754 binary16 from bits [15:0] of any
                // SGPR/VGPR/integer inline operand and ignores bits [31:16]. However, inline
                // constant codes `240..247` (`0xf0..0xf7`) are interpreted by GFX9 as FP16
                // values `±0.5/1.0/2.0/4.0` rather than the raw 32-bit FP32 bit patterns
                // (`0x3f00_0000`, `0x3f80_0000`, etc.) stored by `inlineConstLoc`. Materialize
                // those via a `B32` `v_mov_b32` so bits `[15:0]` stay exact (`0x0000`).
                const src9 = if (a.kind == .imm_inline32 and a.reg >= 240)
                    try self.toVgpr32(a, self.sc_v0)
                else
                    try self.locToSrc9(a);
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.cvt_f32_f16, dst.reg, src9));
            },
            .float_to_int_s => {
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.cvt_i32_f32, dst.reg, try self.locToSrc9(a)));
            },
            .float_to_int_u => {
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.cvt_u32_f32, dst.reg, try self.locToSrc9(a)));
            },
            else => unreachable,
        }
    }

    const GlobalAddr = struct { vaddr: u8, saddr: u7, imm13: i13 };

    /// Prepares a `FLAT_GLOBAL` address tuple `(vaddr, saddr, imm13)` using `saddr` directly
    /// for wave-uniform `sgpr64` pointers with in-range offsets, or 64-bit VGPR pairs otherwise.
    fn prepareGlobalAddr(self: *Compiler, ptr_loc: ValLoc, off: i32) EmitError!GlobalAddr {
        try self.waitLoc(ptr_loc);
        if (off >= -4096 and off <= 4095) {
            if (ptr_loc.kind == .sgpr64) {
                try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, self.sc_v2, enc.src_zero));
                return .{ .vaddr = self.sc_v2, .saddr = @intCast(ptr_loc.reg), .imm13 = @intCast(off) };
            }
            const vaddr = try self.toVgpr64(ptr_loc, self.sc_v2);
            return .{ .vaddr = vaddr, .saddr = saddr_off, .imm13 = @intCast(off) };
        }
        const base = try self.toVgpr64(ptr_loc, self.sc_v2);
        const off_u32: u32 = @bitCast(off);
        const hi_u32: u32 = if (off < 0) 0xffff_ffff else 0;
        try self.emitMovLitV(self.sc_v0, off_u32);
        try self.emitMovLitV(self.sc_v0 + 1, hi_u32);
        const w0 = enc.vop3b(enc.Vop3.add_co_u32, self.sc_v2, self.sc_s0, enc.vgpr(base), enc.vgpr(self.sc_v0), 0);
        const w1 = enc.vop3b(enc.Vop3.addc_co_u32, self.sc_v2 + 1, self.sc_s0, enc.vgpr(base + 1), enc.vgpr(self.sc_v0 + 1), enc.sgpr(self.sc_s0));
        try self.code.appendSlice(self.gpa, &w0);
        try self.code.appendSlice(self.gpa, &w1);
        return .{ .vaddr = self.sc_v2, .saddr = saddr_off, .imm13 = 0 };
    }

    /// Prepares a fused `.global_addr` (`s_base + (zext(idx32) << k) + imm13`) using either
    /// 32-bit `saddr` mode (when byte offset provably fits `u32`) or fast 4-byte 64-bit
    /// shift-split in `sc_v2[0:1]`, reusing `addr_cache` across consecutive offsets (`x[0..7]`).
    fn prepareFusedGlobalAddr(self: *Compiler, f: FusionInfo) EmitError!GlobalAddr {
        const s_base = self.locs[f.op0.index()];
        const idx_loc = self.locs[f.op1.index()];
        try self.waitLoc(s_base);
        try self.waitLoc(idx_loc);
        const k = f.imm_a;
        const imm13: i13 = @intCast(f.byte_off);

        if (f.imm_b != 0) {
            if (k == 0) {
                return .{ .vaddr = idx_loc.reg, .saddr = @intCast(s_base.reg), .imm13 = imm13 };
            }
            if (self.addr_cache.kind == .saddr_shift32 and
                self.addr_cache.idx_reg == idx_loc.reg and
                self.addr_cache.shift_k == k)
            {
                return .{ .vaddr = self.sc_v2, .saddr = @intCast(s_base.reg), .imm13 = imm13 };
            }
            try self.code.append(self.gpa, enc.vop2(enc.Vop2.lshlrev_b32, self.sc_v2, enc.inlineConst(k).?, idx_loc.reg));
            self.addr_cache = .{ .kind = .saddr_shift32, .s_base_reg = 0, .idx_reg = idx_loc.reg, .shift_k = k };
            return .{ .vaddr = self.sc_v2, .saddr = @intCast(s_base.reg), .imm13 = imm13 };
        }

        if (self.addr_cache.kind == .addr64 and
            self.addr_cache.s_base_reg == s_base.reg and
            self.addr_cache.idx_reg == idx_loc.reg and
            self.addr_cache.shift_k == k)
        {
            return .{ .vaddr = self.sc_v2, .saddr = saddr_off, .imm13 = imm13 };
        }
        assert(k >= 1 and k <= 3);
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.lshlrev_b32, self.sc_v2, enc.inlineConst(k).?, idx_loc.reg));
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.lshrrev_b32, self.sc_v2 + 1, enc.inlineConst(32 - k).?, idx_loc.reg));
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.add_co_u32, self.sc_v2, enc.sgpr(@intCast(s_base.reg)), self.sc_v2));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, self.sc_v1, enc.sgpr(@intCast(s_base.reg + 1))));
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.addc_co_u32, self.sc_v2 + 1, enc.vgpr(self.sc_v1), self.sc_v2 + 1));
        self.addr_cache = .{ .kind = .addr64, .s_base_reg = s_base.reg, .idx_reg = idx_loc.reg, .shift_k = k };
        return .{ .vaddr = self.sc_v2, .saddr = saddr_off, .imm13 = imm13 };
    }

    fn emitGlobalLoad(self: *Compiler, iid: InstId, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        // Order potential same-lane store-to-load aliasing strictly.
        if (self.vmem_store_seq > self.vmem_min_completed_seq) {
            try self.waitVmemSeq(self.vmem_store_seq);
        }
        const f = self.fusions[iid.index()];
        const ld = inst.data.load;
        const addr = if (f.kind == .global_addr)
            try self.prepareFusedGlobalAddr(f)
        else
            try self.prepareGlobalAddr(self.locs[ld.ptr.index()], ld.off);
        const op: u8 = switch (inst.ty) {
            .i8 => enc.Global.load_ubyte,
            .i16 => enc.Global.load_ushort,
            .i32, .f32 => enc.Global.load_dword,
            .i64, .ptr => enc.Global.load_dwordx2,
            else => return failWhy(self.opts, error.Unsupported, "unsupported load type"),
        };
        const width: u8 = if (inst.ty == .i64 or inst.ty == .ptr) 2 else 1;
        if (dst.kind == .sgpr32 or dst.kind == .sgpr64) {
            // Wave-uniform global load: load via VMEM into `sc_v0` (full L1/L2 coherence
            // with any prior global stores), wait for it, then broadcast via `v_readfirstlane_b32`.
            try self.waitVgpr(self.sc_v0, width);
            const w = enc.globalLoad(op, self.sc_v0, addr.vaddr, addr.saddr, addr.imm13);
            try self.code.appendSlice(self.gpa, &w);
            self.markVgprVm(self.sc_v0, width);
            try self.waitVgpr(self.sc_v0, width);
            try self.code.append(self.gpa, enc.vop1ReadFirstLane(@intCast(dst.reg), self.sc_v0));
            if (width == 2) {
                try self.code.append(self.gpa, enc.vop1ReadFirstLane(@intCast(dst.reg + 1), self.sc_v0 + 1));
            }
            self.addr_cache.kind = .none;
            return;
        }
        const w = enc.globalLoad(op, dst.reg, addr.vaddr, addr.saddr, addr.imm13);
        try self.code.appendSlice(self.gpa, &w);
        self.markVgprVm(dst.reg, width);
        // Invalidate `addr_cache` if the load destination overwrote its cached index VGPR.
        self.invalidateAddrCacheForDst(dst);
    }

    /// Invalidates `addr_cache` whenever a load writes the VGPR holding the cached index register.
    fn invalidateAddrCacheForDst(self: *Compiler, dst: ValLoc) void {
        if (self.addr_cache.kind == .none) return;
        if ((dst.kind == .vgpr32 and dst.reg == self.addr_cache.idx_reg) or
            (dst.kind == .vgpr64 and (dst.reg == self.addr_cache.idx_reg or dst.reg + 1 == self.addr_cache.idx_reg)))
        {
            self.addr_cache.kind = .none;
        }
    }

    fn emitGlobalStore(self: *Compiler, iid: InstId, inst: *const Inst) EmitError!void {
        const st = inst.data.store;
        const val_ty = self.func.instConst(st.val).ty;
        const val_loc = self.locs[st.val.index()];
        try self.waitLoc(val_loc);
        const f = self.fusions[iid.index()];
        const addr = if (f.kind == .global_addr)
            try self.prepareFusedGlobalAddr(f)
        else
            try self.prepareGlobalAddr(self.locs[st.ptr.index()], st.off);
        const data_v: u8 = switch (val_ty) {
            .i64, .ptr => try self.toVgpr64(val_loc, self.sc_v0),
            else => @intCast((try self.toVgpr32(val_loc, self.sc_v0)) - 256),
        };
        const op: u8 = switch (val_ty) {
            .i8 => enc.Global.store_byte,
            .i16 => enc.Global.store_short,
            .i32, .f32 => enc.Global.store_dword,
            .i64, .ptr => enc.Global.store_dwordx2,
            else => return failWhy(self.opts, error.Unsupported, "unsupported store type"),
        };
        const w = enc.globalStore(op, addr.vaddr, data_v, addr.saddr, addr.imm13);
        try self.code.appendSlice(self.gpa, &w);
        self.markStoreVm();
    }

    /// Emits a GFX9 coherent `global_atomic_add` (`glc=1, slc=1`) followed immediately by
    /// `s_waitcnt vmcnt(0)` so the returned old value is ready and system-wide CPU<->GPU
    /// ordering on `/dev/kfd` coherent userptr counters is visible before any consumer.
    ///
    /// When `at.flags.is_wg_uniform` is set, only thread 0 (`local_id_x == 0`) executes the
    /// global atomic and broadcasts the result through `self.wg_bcast_lds_off` wrapped in
    /// leading and trailing `s_barrier`s so every wave receives the identical value.
    fn emitGlobalAtomic(self: *Compiler, inst: *const Inst, dst: ValLoc) EmitError!void {
        const at = inst.data.gpu_atomic;
        if (at.flags.is_wg_uniform) {
            try self.flushAllWaits();
            // Leading barrier ensures no wave is still reading the prior broadcast value.
            try self.code.append(self.gpa, enc.sopp(enc.Sopp.barrier, 0));
            const val_loc = self.locs[at.val.index()];
            const vdata: u8 = @intCast((try self.toVgpr32(val_loc, self.sc_v0)) - 256);
            const addr = try self.prepareGlobalAddr(self.locs[at.ptr.index()], 0);
            const cmp_w = enc.vopcE64(enc.vopcICmp32(.eq), self.sc_s0, enc.vgpr(0), enc.src_zero);
            try self.code.appendSlice(self.gpa, &cmp_w);
            try self.code.append(self.gpa, enc.sop1(enc.Sop1.and_saveexec_b64, self.sc_s1, self.sc_s0));
            const skip_br = try self.emitBranchPlaceholder(enc.Sopp.cbranch_execz);
            const atomic_w = enc.globalAtomic(enc.Global.atomic_add, self.sc_v0, addr.vaddr, vdata, addr.saddr, addr.imm13, true, true);
            try self.code.appendSlice(self.gpa, &atomic_w);
            try self.code.append(self.gpa, enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0, 7, 0xf)));
            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, self.sc_v1, enc.src_zero));
            const dsw = enc.dsWrite(enc.Ds.write_b32, self.sc_v1, self.sc_v0, @intCast(self.wg_bcast_lds_off));
            try self.code.appendSlice(self.gpa, &dsw);
            try self.code.append(self.gpa, enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0x3f, 7, 0)));
            try self.patchBranch(skip_br, self.code.items.len);
            try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, enc.src_exec_lo, self.sc_s1));
            try self.code.append(self.gpa, enc.sopp(enc.Sopp.barrier, 0));
            try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, self.sc_v1, enc.src_zero));
            const dsr = enc.dsRead(enc.Ds.read_b32, self.sc_v0, self.sc_v1, @intCast(self.wg_bcast_lds_off));
            try self.code.appendSlice(self.gpa, &dsr);
            try self.code.append(self.gpa, enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0x3f, 7, 0)));
            switch (dst.kind) {
                .sgpr32 => try self.code.append(self.gpa, enc.vop1ReadFirstLane(@intCast(dst.reg), self.sc_v0)),
                .vgpr32 => try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.vgpr(self.sc_v0))),
                .none => {},
                else => return failWhy(self.opts, error.Unsupported, "unexpected dst reg kind for workgroupAtomicAdd"),
            }
            self.vmem_seq += 1;
            self.vmem_min_completed_seq = self.vmem_seq;
            self.vmem_store_seq = self.vmem_seq;
            self.addr_cache.kind = .none;
            return;
        }
        // Strictly order prior global stores/loads before crossing into coherent system atomic.
        if (self.vmem_seq > self.vmem_min_completed_seq) {
            try self.waitVmemSeq(self.vmem_seq);
        }
        const val_loc = self.locs[at.val.index()];
        try self.waitLoc(val_loc);
        // Materialize `vdata` into `sc_v0` before `prepareGlobalAddr` (which uses `sc_v2`).
        const vdata: u8 = @intCast((try self.toVgpr32(val_loc, self.sc_v0)) - 256);
        const addr = try self.prepareGlobalAddr(self.locs[at.ptr.index()], 0);
        // With `glc=1`, GFX9 always writes the old value to `vdst`, so use `sc_v0` if dead.
        const vdst: u8 = if (dst.kind == .none) self.sc_v0 else dst.reg;
        const w = enc.globalAtomic(enc.Global.atomic_add, vdst, addr.vaddr, vdata, addr.saddr, addr.imm13, true, true);
        try self.code.appendSlice(self.gpa, &w);
        try self.code.append(self.gpa, enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0, 7, 0xf)));
        self.vmem_seq += 1;
        self.vmem_min_completed_seq = self.vmem_seq;
        self.vmem_store_seq = self.vmem_seq;
        self.addr_cache.kind = .none;
    }

    const SharedAddr = struct { vaddr: u8, imm16: u16 };

    /// Prepares a 32-bit VGPR LDS byte address and unsigned 16-bit immediate offset for DS ops.
    fn prepareSharedAddr(self: *Compiler, ptr_loc: ValLoc, off: i32) EmitError!SharedAddr {
        try self.waitLoc(ptr_loc);
        const lo_loc: ValLoc = switch (ptr_loc.kind) {
            .sgpr64 => .{ .kind = .sgpr32, .reg = ptr_loc.reg },
            .vgpr64 => .{ .kind = .vgpr32, .reg = ptr_loc.reg },
            else => return failWhy(self.opts, error.Unsupported, "expected 64-bit shared pointer"),
        };
        if (off >= 0 and off <= std.math.maxInt(u16)) {
            const vaddr: u8 = @intCast((try self.toVgpr32(lo_loc, self.sc_v2)) - 256);
            return .{ .vaddr = vaddr, .imm16 = @intCast(off) };
        }
        const base_v: u8 = @intCast((try self.toVgpr32(lo_loc, self.sc_v2)) - 256);
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.add_u32, self.sc_v2, enc.src_literal, base_v));
        try self.code.append(self.gpa, @bitCast(off));
        return .{ .vaddr = self.sc_v2, .imm16 = 0 };
    }

    fn prepareFusedSharedAddr(self: *Compiler, f: FusionInfo) EmitError!SharedAddr {
        const idx_loc = self.locs[f.op0.index()];
        try self.waitLoc(idx_loc);
        const k = f.imm_a;
        const imm16: u16 = @intCast(f.byte_off);
        if (k == 0) {
            return .{ .vaddr = idx_loc.reg, .imm16 = imm16 };
        }
        // Reuse the cached `idx_loc.reg << k` sitting in `sc_v2` across consecutive LDS ops.
        if (self.addr_cache.kind == .saddr_shift32 and
            self.addr_cache.idx_reg == idx_loc.reg and
            self.addr_cache.shift_k == k)
        {
            return .{ .vaddr = self.sc_v2, .imm16 = imm16 };
        }
        try self.code.append(self.gpa, enc.vop2(enc.Vop2.lshlrev_b32, self.sc_v2, enc.inlineConst(k).?, idx_loc.reg));
        self.addr_cache = .{ .kind = .saddr_shift32, .s_base_reg = 0, .idx_reg = idx_loc.reg, .shift_k = k };
        return .{ .vaddr = self.sc_v2, .imm16 = imm16 };
    }

    fn emitSharedLoad(self: *Compiler, iid: InstId, inst: *const Inst, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        // Order same-lane LDS store-to-load accesses strictly via `lgkmcnt(0)`.
        if (self.store_lgkm_pending) try self.flushLgkm();
        const f = self.fusions[iid.index()];
        const ld = inst.data.load;
        const addr = if (f.kind == .shared_addr)
            try self.prepareFusedSharedAddr(f)
        else
            try self.prepareSharedAddr(self.locs[ld.ptr.index()], ld.off);
        const op: u8 = switch (inst.ty) {
            .i8 => enc.Ds.read_u8,
            .i16 => enc.Ds.read_u16,
            .i32, .f32 => enc.Ds.read_b32,
            .i64, .ptr => enc.Ds.read_b64,
            else => return failWhy(self.opts, error.Unsupported, "unsupported shared load type"),
        };
        const width: u8 = if (inst.ty == .i64 or inst.ty == .ptr) 2 else 1;
        const w = enc.dsRead(op, dst.reg, addr.vaddr, addr.imm16);
        try self.code.appendSlice(self.gpa, &w);
        self.markVgprLgkm(dst.reg, width);
        // Invalidate `addr_cache` if the LDS load destination overwrote its cached index VGPR.
        self.invalidateAddrCacheForDst(dst);
    }

    fn emitSharedStore(self: *Compiler, iid: InstId, inst: *const Inst) EmitError!void {
        const st = inst.data.store;
        const val_ty = self.func.instConst(st.val).ty;
        const val_loc = self.locs[st.val.index()];
        try self.waitLoc(val_loc);
        const f = self.fusions[iid.index()];
        const addr = if (f.kind == .shared_addr)
            try self.prepareFusedSharedAddr(f)
        else
            try self.prepareSharedAddr(self.locs[st.ptr.index()], st.off);
        const data_v: u8 = switch (val_ty) {
            .i64, .ptr => try self.toVgpr64(val_loc, self.sc_v0),
            else => @intCast((try self.toVgpr32(val_loc, self.sc_v0)) - 256),
        };
        const op: u8 = switch (val_ty) {
            .i8 => enc.Ds.write_b8,
            .i16 => enc.Ds.write_b16,
            .i32, .f32 => enc.Ds.write_b32,
            .i64, .ptr => enc.Ds.write_b64,
            else => return failWhy(self.opts, error.Unsupported, "unsupported shared store type"),
        };
        const w = enc.dsWrite(op, addr.vaddr, data_v, addr.imm16);
        try self.code.appendSlice(self.gpa, &w);
        self.store_lgkm_pending = true;
        self.any_lgkm_pending = true;
    }

    /// Emits zero-LDS, zero-barrier exact Wave64 `gpu_subgroup(.fadd/.fmax/.fmin)` using DPP
    /// row shift/broadcast + `v_readlane_b32` with GCN5 non-interlocked `s_nop` spacing.
    ///
    /// Why: Pre-clears `v_tmp` to the op's identity (`+0.0` for `.fadd`, `-Inf` for `.fmax`,
    /// `+Inf` for `.fmin`) across all 64 lanes under `exec = -1` so partial waves and inactive
    /// lanes never contribute stale VGPR garbage. Uses `bound_ctrl = false` (disable lane
    /// write on OOB) rather than `bound_ctrl = true` (return `0.0`), so `.fmax` on all-negative
    /// values and `.fmin` on all-positive values never clamp toward `0.0`.
    fn emitSubgroupReduce(self: *Compiler, op: ir.GpuSubgroupOp, src_id: InstId, dst: ValLoc) EmitError!void {
        if (dst.kind == .none) return;
        const src = self.locs[src_id.index()];
        try self.waitLoc(src);
        const tmp_v = self.sc_v2;
        const saved_exec = self.sc_s0;
        const res_s = self.sc_s1;

        const dpp_op: u6 = switch (op) {
            .fadd => enc.Vop2.add_f32,
            .fmax => enc.Vop2.max_f32,
            .fmin => enc.Vop2.min_f32,
            else => return failWhy(self.opts, error.Unsupported, "unsupported gpu_subgroup op"),
        };
        const identity_bits: u32 = switch (op) {
            .fadd => 0x0000_0000, // +0.0
            .fmax => 0xff80_0000, // -Inf
            .fmin => 0x7f80_0000, // +Inf
            else => unreachable,
        };

        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, saved_exec, enc.src_exec_lo));
        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, enc.src_exec_lo, enc.src_neg1));
        try self.emitMovLitV(tmp_v, identity_bits);
        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, enc.src_exec_lo, saved_exec));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, tmp_v, try self.locToSrc9(src)));
        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, enc.src_exec_lo, enc.src_neg1));

        const steps = [_]struct { ctrl: u9, row_mask: u4 }{
            .{ .ctrl = enc.Dpp.row_shr_1, .row_mask = 0xf },
            .{ .ctrl = enc.Dpp.row_shr_2, .row_mask = 0xf },
            .{ .ctrl = enc.Dpp.row_shr_4, .row_mask = 0xf },
            .{ .ctrl = enc.Dpp.row_shr_8, .row_mask = 0xf },
            .{ .ctrl = enc.Dpp.row_bcast_15, .row_mask = 0xa },
            .{ .ctrl = enc.Dpp.row_bcast_31, .row_mask = 0x8 },
        };
        for (steps) |st| {
            // GCN5/Vega hazard: VALU/DPP write -> DPP src0 read requires 2 wait states (`s_nop 1`).
            try self.code.append(self.gpa, enc.sopp(enc.Sopp.nop, 1));
            const w = enc.vop2Dpp(dpp_op, tmp_v, tmp_v, tmp_v, st.ctrl, st.row_mask, 0xf, false);
            try self.code.appendSlice(self.gpa, &w);
        }
        // GCN5/Vega hazard: VALU/DPP write -> `v_readlane_b32` src0 read requires 4 wait states (`s_nop 3`).
        try self.code.append(self.gpa, enc.sopp(enc.Sopp.nop, 3));
        const rl = enc.vop3a(enc.Vop3.readlane_b32, res_s, enc.vgpr(tmp_v), enc.inlineConst(63).?, 0);
        try self.code.appendSlice(self.gpa, &rl);
        try self.code.append(self.gpa, enc.sop1(enc.Sop1.mov_b64, enc.src_exec_lo, saved_exec));
        try self.code.append(self.gpa, enc.vop1(enc.Vop1.mov_b32, dst.reg, enc.sgpr(res_s)));
    }
};

// --- Bitset helpers ---

inline fn testBit(bits: []const u64, idx: u32) bool {
    return (bits[idx >> 6] & (@as(u64, 1) << @intCast(idx & 63))) != 0;
}

inline fn setBit(bits: []u64, idx: u32) void {
    bits[idx >> 6] |= (@as(u64, 1) << @intCast(idx & 63));
}

// --- Minimal valid ELF64 `.hsaco` container builder ---

/// Packages a 64-byte `amdhsa` kernel descriptor (`vaddr = 0x100`) and `gfx90c` `.text`
/// (`vaddr = 0x200`, `kernel_code_entry_byte_offset = 256`) into a standalone ELF64 `.hsaco`.
///
/// Both `PT_LOAD` segments keep `p_offset == p_vaddr` so they satisfy `p_align = 0x1000`
/// congruence as well as `std.zest.gpu.kfd.parseHsaco` strict bounds checking.
pub fn buildHsacoElf(
    gpa: Allocator,
    entry_name: []const u8,
    code_words: []const u32,
    kernarg_size: u32,
    group_segment_size: u32,
    vgpr_count: u32,
    sgpr_count: u32,
) EmitError![]u8 {
    return buildHsacoElfWithAbi(
        gpa,
        entry_name,
        code_words,
        kernarg_size,
        group_segment_size,
        vgpr_count,
        sgpr_count,
        false,
    );
}

/// Packages a 64-byte `amdhsa` kernel descriptor (`vaddr = 0x100`) and `gfx90c` `.text`
/// (`vaddr = 0x200`, `kernel_code_entry_byte_offset = 256`) into a standalone ELF64 `.hsaco`,
/// optionally enabling `enable_sgpr_workgroup_id_y` (`s5`) in `COMPUTE_PGM_RSRC2`.
pub fn buildHsacoElfWithAbi(
    gpa: Allocator,
    entry_name: []const u8,
    code_words: []const u32,
    kernarg_size: u32,
    group_segment_size: u32,
    vgpr_count: u32,
    sgpr_count: u32,
    enable_wg_id_y: bool,
) EmitError![]u8 {
    if (entry_name.len == 0) return error.Unsupported;
    if (std.mem.indexOfScalar(u8, entry_name, 0) != null) return error.Unsupported;
    if (vgpr_count > vgpr_limit or sgpr_count > sgpr_limit or group_segment_size > max_lds_bytes) return error.OutOfRegisters;

    // Exact GCN5 (`gfx90c`) granule formulas: allocates `(g+1)*4` VGPRs and `(g+1)*8` SGPRs,
    // reserving +4 extra SGPRs (+2 `xnack_mask`, +2 `vcc`) matching `llvm-mc -mcpu=gfx90c`.
    const gran_vgpr: u32 = (@max(vgpr_count, 4) - 1) / 4;
    const gran_sgpr: u32 = (@max(sgpr_count + 4, 8) - 1) / 8;
    if (gran_vgpr > 63 or gran_sgpr > 15) return error.OutOfRegisters;

    // Matching `llvm-mc -mcpu=gfx90c`: `COMPUTE_PGM_RSRC2.LDS_SIZE` stays 0 for HSA code
    // objects because CP MEC computes hardware LDS allocation from `AqlDispatchPacket.group_segment_size`
    // (populated from `kd.group_segment_fixed_size` at `kd_off + 0x00`).
    const rsrc1: u32 = rsrc1_float_flags | (gran_sgpr << 6) | gran_vgpr;
    const rsrc2: u32 = rsrc2_abi_flags | (if (enable_wg_id_y) rsrc2_enable_wg_id_y else 0);

    const code_bytes = std.math.mul(usize, code_words.len, 4) catch return error.OutOfMemory;
    const text_off: usize = @intCast(text_vaddr);
    const kd_off: usize = @intCast(kd_vaddr);

    // String tables.
    const shstrtab = "\x00.rodata\x00.text\x00.symtab\x00.strtab\x00.shstrtab\x00";
    // `.strtab` layout: `\x00<entry>.kd\x00<entry>\x00`.
    const kd_name_off: u32 = 1;
    const entry_len_u32 = std.math.cast(u32, entry_name.len) orelse return error.OutOfMemory;
    const fn_name_off: u32 = std.math.add(u32, std.math.add(u32, 1, entry_len_u32) catch return error.OutOfMemory, 4) catch return error.OutOfMemory;
    const strtab_len: usize = std.math.add(
        usize,
        std.math.add(usize, 1 + 4 + 1, entry_name.len) catch return error.OutOfMemory,
        entry_name.len,
    ) catch return error.OutOfMemory;

    const text_end = std.math.add(usize, text_off, code_bytes) catch return error.OutOfMemory;
    const symtab_off: usize = alignUpChecked(text_end, 8) catch return error.OutOfMemory;
    const symtab_len: usize = 3 * 24; // NULL, <entry>.kd, <entry>
    const strtab_off: usize = std.math.add(usize, symtab_off, symtab_len) catch return error.OutOfMemory;
    const shstrtab_off: usize = std.math.add(usize, strtab_off, strtab_len) catch return error.OutOfMemory;
    const shstrtab_end: usize = std.math.add(usize, shstrtab_off, shstrtab.len) catch return error.OutOfMemory;
    const shoff: usize = alignUpChecked(shstrtab_end, 8) catch return error.OutOfMemory;
    const total_len: usize = std.math.add(usize, shoff, 6 * 64) catch return error.OutOfMemory;

    const out = try gpa.alloc(u8, total_len);
    @memset(out, 0);

    // 1. ELF64 header (64 bytes).
    out[0] = 0x7f;
    out[1] = 'E';
    out[2] = 'L';
    out[3] = 'F';
    out[4] = 2; // ELFCLASS64
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[7] = 64; // ELFOSABI_AMDGPU_HSA
    out[8] = 2; // ABI version 2
    writeInt(u16, out, 16, 3); // ET_DYN
    writeInt(u16, out, 18, 224); // EM_AMDGPU
    writeInt(u32, out, 20, 1); // EV_CURRENT
    writeInt(u64, out, 32, 64); // e_phoff
    writeInt(u64, out, 40, shoff); // e_shoff
    writeInt(u32, out, 48, elf_e_flags_gfx90c); // e_flags
    writeInt(u16, out, 52, 64); // e_ehsize
    writeInt(u16, out, 54, 56); // e_phentsize
    writeInt(u16, out, 56, 2); // e_phnum
    writeInt(u16, out, 58, 64); // e_shentsize
    writeInt(u16, out, 60, 6); // e_shnum
    writeInt(u16, out, 62, 5); // e_shstrndx = .shstrtab

    // 2. Program headers: PH0 (.rodata, PF_R), PH1 (.text, PF_R | PF_X).
    writePhdr(out[0x40..0x78], 1, 4, kd_off, kd_vaddr, 64, 64, 0x1000);
    writePhdr(out[0x78..0xb0], 1, 5, text_off, text_vaddr, code_bytes, code_bytes, 0x1000);

    // 3. 64-byte `amdhsa` kernel descriptor at `kd_off` (`0x100`).
    writeInt(u32, out, kd_off + 0x00, group_segment_size);
    writeInt(u32, out, kd_off + 0x04, 0); // private_segment_fixed_size
    writeInt(u32, out, kd_off + 0x08, kernarg_size);
    writeInt(i64, out, kd_off + 0x10, kd_entry_byte_offset);
    writeInt(u32, out, kd_off + 0x30, rsrc1);
    writeInt(u32, out, kd_off + 0x34, rsrc2);
    writeInt(u32, out, kd_off + 0x38, kd_props_flags);

    // 4. `.text` machine words at `text_off` (`0x200`).
    for (code_words, 0..) |w, i| {
        writeInt(u32, out, text_off + i * 4, w);
    }

    // 5. `.symtab`: [0]=UNDEF, [1]=<entry>.kd (STT_OBJECT), [2]=<entry> (STT_FUNC).
    writeSym(out[symtab_off + 24 .. symtab_off + 48], kd_name_off, 0x11, 2, 1, kd_vaddr, 64);
    writeSym(out[symtab_off + 48 .. symtab_off + 72], fn_name_off, 0x12, 2, 2, text_vaddr, code_bytes);

    // 6. `.strtab` & `.shstrtab`.
    @memcpy(out[strtab_off + 1 .. strtab_off + 1 + entry_name.len], entry_name);
    @memcpy(out[strtab_off + 1 + entry_name.len .. strtab_off + 1 + entry_name.len + 3], ".kd");
    @memcpy(out[strtab_off + fn_name_off .. strtab_off + fn_name_off + entry_name.len], entry_name);
    @memcpy(out[shstrtab_off .. shstrtab_off + shstrtab.len], shstrtab);

    // 7. Section headers: [0]=NULL, [1]=.rodata, [2]=.text, [3]=.symtab, [4]=.strtab, [5]=.shstrtab.
    writeShdr(out[shoff + 1 * 64 ..][0..64], 1, 1, 0x02, kd_vaddr, kd_off, 64, 0, 0, 64, 0); // .rodata
    writeShdr(out[shoff + 2 * 64 ..][0..64], 9, 1, 0x06, text_vaddr, text_off, code_bytes, 0, 0, 256, 0); // .text
    writeShdr(out[shoff + 3 * 64 ..][0..64], 15, 2, 0x00, 0, symtab_off, symtab_len, 4, 1, 8, 24); // .symtab
    writeShdr(out[shoff + 4 * 64 ..][0..64], 23, 3, 0x00, 0, strtab_off, strtab_len, 0, 0, 1, 0); // .strtab
    writeShdr(out[shoff + 5 * 64 ..][0..64], 31, 3, 0x00, 0, shstrtab_off, shstrtab.len, 0, 0, 1, 0); // .shstrtab

    return out;
}

inline fn alignUpChecked(val: usize, alignment: usize) error{Overflow}!usize {
    const added = try std.math.add(usize, val, alignment - 1);
    return added & ~(alignment - 1);
}

inline fn writeInt(comptime T: type, buf: []u8, off: usize, val: T) void {
    const n = @sizeOf(T);
    std.mem.writeInt(T, buf[off .. off + n][0..n], val, .little);
}

fn writePhdr(buf: []u8, p_type: u32, p_flags: u32, p_offset: usize, p_vaddr: u64, p_filesz: usize, p_memsz: usize, p_align: u64) void {
    writeInt(u32, buf, 0, p_type);
    writeInt(u32, buf, 4, p_flags);
    writeInt(u64, buf, 8, p_offset);
    writeInt(u64, buf, 16, p_vaddr);
    writeInt(u64, buf, 24, p_vaddr); // p_paddr
    writeInt(u64, buf, 32, p_filesz);
    writeInt(u64, buf, 40, p_memsz);
    writeInt(u64, buf, 48, p_align);
}

fn writeSym(buf: []u8, st_name: u32, st_info: u8, st_other: u8, st_shndx: u16, st_value: u64, st_size: usize) void {
    writeInt(u32, buf, 0, st_name);
    buf[4] = st_info;
    buf[5] = st_other;
    writeInt(u16, buf, 6, st_shndx);
    writeInt(u64, buf, 8, st_value);
    writeInt(u64, buf, 16, st_size);
}

fn writeShdr(
    buf: []u8,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: usize,
    sh_size: usize,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
) void {
    writeInt(u32, buf, 0, sh_name);
    writeInt(u32, buf, 4, sh_type);
    writeInt(u64, buf, 8, sh_flags);
    writeInt(u64, buf, 16, sh_addr);
    writeInt(u64, buf, 24, sh_offset);
    writeInt(u64, buf, 32, sh_size);
    writeInt(u32, buf, 40, sh_link);
    writeInt(u32, buf, 44, sh_info);
    writeInt(u64, buf, 48, sh_addralign);
    writeInt(u64, buf, 56, sh_entsize);
}
