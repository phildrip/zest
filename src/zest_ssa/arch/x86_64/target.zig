//! x86_64 TargetDesc and `.auto` (zigcc) ABI register mapping for ZestSSA.
//!
//! Register indices mirror `src/codegen/x86_64/abi.zig`'s `gp_regs` and
//! `sse_avx_regs` so ABI compatibility with stock `x86_64/CodeGen.zig` is exact.

const std = @import("std");
const assert = std.debug.assert;

const bits = @import("../../../codegen/x86_64/bits.zig");
const Register = bits.Register;
const mach = @import("../../mach.zig");
const RegClass = mach.RegClass;
const PhysReg = mach.PhysReg;
const TargetDesc = mach.TargetDesc;

/// GP physical register indices (`0..14`), matching `abi.zig:gp_regs` order plus `rbp`
/// at index 14 (unlocked only under `-fomit-frame-pointer` when `frame_layout.canOmitFramePointer`
/// guarantees `has_frame == false`).
pub const gp = struct {
    pub const rax = PhysReg.fromIndex(0);
    pub const rdx = PhysReg.fromIndex(1);
    pub const rbx = PhysReg.fromIndex(2);
    pub const rcx = PhysReg.fromIndex(3);
    pub const rsi = PhysReg.fromIndex(4);
    pub const rdi = PhysReg.fromIndex(5);
    pub const r8 = PhysReg.fromIndex(6);
    pub const r9 = PhysReg.fromIndex(7);
    /// Reserved RA scratch register under `.auto` (caller-saved, not in `int_param_regs`).
    pub const r10 = PhysReg.fromIndex(8);
    /// Callee-saved GP registers ordered so zero-penalty `r11, r14, r15` are allocated
    /// before `r12` (forces SIB on `[r12]`), `r13`, and `rbp` (both require disp8=0 on `[r]`).
    pub const r11 = PhysReg.fromIndex(9);
    pub const r14 = PhysReg.fromIndex(10);
    pub const r15 = PhysReg.fromIndex(11);
    pub const r12 = PhysReg.fromIndex(12);
    pub const r13 = PhysReg.fromIndex(13);
    /// 6th callee-saved GP register under `-fomit-frame-pointer` (SysV / Win64 / `.auto`).
    pub const rbp = PhysReg.fromIndex(14);
};

/// FP/XMM physical register indices (`0..15`), matching `xmm0..xmm15`.
pub const fp = struct {
    pub const xmm0 = PhysReg.fromIndex(0);
    pub const xmm1 = PhysReg.fromIndex(1);
    pub const xmm2 = PhysReg.fromIndex(2);
    pub const xmm3 = PhysReg.fromIndex(3);
    pub const xmm4 = PhysReg.fromIndex(4);
    pub const xmm5 = PhysReg.fromIndex(5);
    pub const xmm6 = PhysReg.fromIndex(6);
    pub const xmm7 = PhysReg.fromIndex(7);
    pub const xmm8 = PhysReg.fromIndex(8);
    pub const xmm9 = PhysReg.fromIndex(9);
    pub const xmm10 = PhysReg.fromIndex(10);
    pub const xmm11 = PhysReg.fromIndex(11);
    pub const xmm12 = PhysReg.fromIndex(12);
    pub const xmm13 = PhysReg.fromIndex(13);
    pub const xmm14 = PhysReg.fromIndex(14);
    /// Reserved RA FP scratch register.
    pub const xmm15 = PhysReg.fromIndex(15);
};

pub const gp_to_bits = [15]Register{
    .rax, .rdx, .rbx, .rcx, .rsi, .rdi, .r8,
    .r9,  .r10, .r11, .r14, .r15, .r12, .r13,
    .rbp,
};

pub const fp_to_bits = [16]Register{
    .xmm0, .xmm1, .xmm2,  .xmm3,  .xmm4,  .xmm5,  .xmm6,  .xmm7,
    .xmm8, .xmm9, .xmm10, .xmm11, .xmm12, .xmm13, .xmm14, .xmm15,
};

/// Zig `.auto` (`zigcc`) calling convention on x86_64:
/// - Caller-saved GP: rax, rdx, rbx, rcx, rsi, rdi, r8, r9 (plus scratch r10)
/// - Callee-saved GP: r11, r12, r13, r14, r15
/// - Caller-saved FP: xmm0..xmm14 (plus scratch xmm15); 0 callee-saved FP
pub const auto_target_desc: TargetDesc = .{
    .gp_allocatable = 0b11_1110_1111_1111, // bits 0..7 and 9..13 (excludes scratch bit 8 = r10)
    .fp_allocatable = 0b0111_1111_1111_1111, // bits 0..14 (excludes scratch bit 15 = xmm15)
    .gp_caller_saved = 0b00_0000_1111_1111, // rax, rdx, rbx, rcx, rsi, rdi, r8, r9
    .gp_callee_saved = 0b11_1110_0000_0000, // r11, r12, r13, r14, r15
    .fp_caller_saved = 0b0111_1111_1111_1111, // xmm0..xmm14
    .fp_callee_saved = 0,
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// Same as `auto_target_desc` when `any_error_tracing` is enabled: excludes `r9`
/// (`err_ret_trace_reg`) from `gp_allocatable` and `gp_caller_saved` so ZestSSA
/// never clobbers the caller's error return trace pointer.
pub const auto_target_desc_err_trace: TargetDesc = .{
    .gp_allocatable = 0b11_1110_0111_1111, // excludes bit 7 (r9) and bit 8 (r10 scratch)
    .fp_allocatable = 0b0111_1111_1111_1111,
    .gp_caller_saved = 0b00_0000_0111_1111, // rax, rdx, rbx, rcx, rsi, rdi, r8
    .gp_callee_saved = 0b11_1110_0000_0000, // r11, r12, r13, r14, r15
    .fp_caller_saved = 0b0111_1111_1111_1111,
    .fp_callee_saved = 0,
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// Kernel-safe `.auto` (`zigcc`) calling convention on x86_64:
/// Swaps `rbx` and `r11` so `rbx` is callee-saved and `r11` is caller-saved,
/// matching System V AMD64 callee-saved registers for Linux `objtool` ORC validation.
pub const auto_target_desc_kernel: TargetDesc = .{
    .gp_allocatable = 0b11_1110_1111_1111, // bits 0..7 and 9..13 (excludes scratch bit 8 = r10)
    .fp_allocatable = 0b0111_1111_1111_1111, // bits 0..14 (excludes scratch bit 15 = xmm15)
    .gp_caller_saved = 0b00_0010_1111_1011, // rax, rdx, rcx, rsi, rdi, r8, r9, r11
    .gp_callee_saved = 0b11_1100_0000_0100, // rbx, r14, r15, r12, r13
    .fp_caller_saved = 0b0111_1111_1111_1111, // xmm0..xmm14
    .fp_callee_saved = 0,
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// Same as `auto_target_desc_kernel` when `any_error_tracing` is enabled (excludes `r9`).
pub const auto_target_desc_kernel_err_trace: TargetDesc = .{
    .gp_allocatable = 0b11_1110_0111_1111, // excludes bit 7 (r9) and bit 8 (r10 scratch)
    .fp_allocatable = 0b0111_1111_1111_1111,
    .gp_caller_saved = 0b00_0010_0111_1011, // rax, rdx, rcx, rsi, rdi, r8, r11
    .gp_callee_saved = 0b11_1100_0000_0100, // rbx, r14, r15, r12, r13
    .fp_caller_saved = 0b0111_1111_1111_1111,
    .fp_callee_saved = 0,
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// System V AMD64 C calling convention (`callconv(.c)` / `.x86_64_sysv`) on x86_64:
/// - Caller-saved GP: rax, rdx, rcx, rsi, rdi, r8, r9, r11 (plus scratch r10)
/// - Callee-saved GP: rbx, r12, r13, r14, r15
/// - Caller-saved FP: xmm0..xmm14 (plus scratch xmm15); 0 callee-saved FP
pub const sysv_target_desc: TargetDesc = .{
    .gp_allocatable = 0b11_1110_1111_1111, // bits 0..7 and 9..13 (excludes scratch bit 8 = r10)
    .fp_allocatable = 0b0111_1111_1111_1111, // bits 0..14 (excludes scratch bit 15 = xmm15)
    .gp_caller_saved = 0b00_0010_1111_1011, // rax, rdx, rcx, rsi, rdi, r8, r9, r11
    .gp_callee_saved = 0b11_1100_0000_0100, // rbx, r14, r15, r12, r13
    .fp_caller_saved = 0b0111_1111_1111_1111, // xmm0..xmm14
    .fp_callee_saved = 0,
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// System V AMD64 integer parameter registers (`rdi, rsi, rdx, rcx, r8, r9`).
pub const sysv_int_param_regs = [6]PhysReg{
    gp.rdi, gp.rsi, gp.rdx, gp.rcx, gp.r8, gp.r9,
};

/// Microsoft x64 (Win64) C calling convention (`callconv(.c)` / `.x86_64_win`) on x86_64:
/// - Caller-saved GP: rax, rdx, rcx, r8, r9, r11 (plus scratch r10)
/// - Callee-saved GP: rbx, rsi, rdi, r12, r13, r14, r15
/// - Caller-saved FP: xmm0..xmm5
/// - Callee-saved FP: xmm6..xmm14 (plus scratch xmm15, saved/restored by `emit_mir` when touched)
pub const win64_target_desc: TargetDesc = .{
    .gp_allocatable = 0b11_1110_1111_1111, // bits 0..7 and 9..13 (excludes scratch bit 8 = r10)
    .fp_allocatable = 0b0111_1111_1111_1111, // bits 0..14 (excludes scratch bit 15 = xmm15)
    .gp_caller_saved = 0b00_0010_1100_1011, // rax, rdx, rcx, r8, r9, r11
    .gp_callee_saved = 0b11_1100_0011_0100, // rbx, rsi, rdi, r14, r15, r12, r13
    .fp_caller_saved = 0b0000_0000_0011_1111, // xmm0..xmm5
    .fp_callee_saved = 0b0111_1111_1100_0000, // xmm6..xmm14
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// Win64 positional integer parameter registers (slots 0..3 -> `rcx, rdx, r8, r9`).
pub const win64_int_param_regs = [4]PhysReg{
    gp.rcx, gp.rdx, gp.r8, gp.r9,
};

/// Win64 positional FP/SSE parameter registers (slots 0..3 -> `xmm0, xmm1, xmm2, xmm3`).
pub const win64_fp_param_regs = [4]PhysReg{
    fp.xmm0, fp.xmm1, fp.xmm2, fp.xmm3,
};

/// Unlocks `%rbp` (index 14) as an additional callee-saved GP register on any x86_64
/// calling convention when the frame pointer is guaranteed to be omitted.
///
/// Why: Under SysV, Win64, and Zig `.auto`, `rbp` is callee-saved, so exposing it increases
/// the call-crossing GP budget from 5 (`rbx, r12..r15`) to 6 — eliminating register spills
/// in loop-heavy / call-heavy functions to match GCC/Clang.
pub fn withOmitFramePointer(desc: TargetDesc) TargetDesc {
    var out = desc;
    out.gp_allocatable |= gp.rbp.mask();
    out.gp_callee_saved |= gp.rbp.mask();
    return out;
}

pub const auto_target_desc_omit_fp: TargetDesc = withOmitFramePointer(auto_target_desc);
pub const auto_target_desc_err_trace_omit_fp: TargetDesc = withOmitFramePointer(auto_target_desc_err_trace);
pub const auto_target_desc_kernel_omit_fp: TargetDesc = withOmitFramePointer(auto_target_desc_kernel);
pub const auto_target_desc_kernel_err_trace_omit_fp: TargetDesc = withOmitFramePointer(auto_target_desc_kernel_err_trace);
pub const sysv_target_desc_omit_fp: TargetDesc = withOmitFramePointer(sysv_target_desc);
pub const win64_target_desc_omit_fp: TargetDesc = withOmitFramePointer(win64_target_desc);

/// Full clobber mask for a `.auto`, `.x86_64_sysv`, or `.x86_64_win` call (caller-saved + scratch).
pub const auto_call_clobbers_gp: u64 = auto_target_desc.gp_caller_saved | gp.r10.mask();
pub const auto_call_clobbers_gp_err_trace: u64 = auto_target_desc_err_trace.gp_caller_saved | gp.r10.mask();
pub const auto_call_clobbers_gp_kernel: u64 = auto_target_desc_kernel.gp_caller_saved | gp.r10.mask();
pub const auto_call_clobbers_gp_kernel_err_trace: u64 = auto_target_desc_kernel_err_trace.gp_caller_saved | gp.r10.mask();
pub const sysv_call_clobbers_gp: u64 = sysv_target_desc.gp_caller_saved | gp.r10.mask();
pub const win64_call_clobbers_gp: u64 = win64_target_desc.gp_caller_saved | gp.r10.mask();
pub const auto_call_clobbers_fp: u64 = auto_target_desc.fp_caller_saved | fp.xmm15.mask();
/// Win64 preserves lower 128 bits of `xmm6..xmm15`, so non-AVX2 callers only lose `xmm0..xmm5`.
/// (AVX2 callers conservatively use `auto_call_clobbers_fp` because upper 128-bit YMM lanes are volatile.)
pub const win64_call_clobbers_fp: u64 = win64_target_desc.fp_caller_saved;

/// `.auto` integer parameter registers (shrinks by 1 when `any_error_tracing` reserves `r9`).
pub const auto_int_param_regs = [8]PhysReg{
    gp.rax, gp.rdx, gp.rbx, gp.rcx, gp.rsi, gp.rdi, gp.r8, gp.r9,
};

/// Kernel-safe `.auto` integer parameter registers (`r11` replaces `rbx`).
pub const auto_int_param_regs_kernel = [8]PhysReg{
    gp.rax, gp.rdx, gp.r11, gp.rcx, gp.rsi, gp.rdi, gp.r8, gp.r9,
};

/// `.auto` SSE parameter registers.
pub const auto_sse_param_regs = [8]PhysReg{
    fp.xmm0, fp.xmm1, fp.xmm2, fp.xmm3, fp.xmm4, fp.xmm5, fp.xmm6, fp.xmm7,
};

/// `.auto` integer return registers.
pub const auto_int_return_regs = [2]PhysReg{
    gp.rax, gp.rdx,
};

/// `.auto` SSE return register.
pub const auto_sse_return_reg = fp.xmm0;

pub fn gpReg(pr: PhysReg, byte_size: u8) Register {
    const r64 = gp_to_bits[pr.index()];
    return switch (byte_size) {
        1 => r64.to8(),
        2 => r64.to16(),
        4 => r64.to32(),
        8 => r64,
        else => unreachable,
    };
}

pub fn gpReg64(pr: PhysReg) Register {
    return gp_to_bits[pr.index()];
}

pub fn fpReg(pr: PhysReg) Register {
    return fp_to_bits[pr.index()];
}

pub fn fpReg256(pr: PhysReg) Register {
    return fp_to_bits[pr.index()].to256();
}

pub fn fpRegWidth(pr: PhysReg, byte_size: u8) Register {
    return if (byte_size == 32) fp_to_bits[pr.index()].to256() else fp_to_bits[pr.index()];
}

pub fn memSize(byte_size: u8) bits.Memory.Size {
    return switch (byte_size) {
        1 => .byte,
        2 => .word,
        4 => .dword,
        8 => .qword,
        16 => .xword,
        32 => .yword,
        else => unreachable,
    };
}
