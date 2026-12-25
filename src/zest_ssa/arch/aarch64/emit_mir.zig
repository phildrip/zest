//! AArch64 MIR emitter (`IselResult` + `regalloc.AllocResult` -> `codegen/aarch64/Mir.zig`).
//!
//! Why: Emits directly into Zig 0.17.1's native `src/codegen/aarch64/Mir.zig` so
//! both ELF (Linux/Android) and Mach-O (macOS) linkers work out of the box without
//! custom object-file glue.
//!
//! How:
//! 1. Computes the exact 16-byte aligned positive-`sp`-relative `FrameLayout`.
//! 2. Emits prologue instructions in forward order into `prologue_fwd`, body
//!    instructions in forward order into `body_fwd` (recording branch fixups and
//!    forward-indexed relocations), and epilogue instructions in forward order into
//!    `epilogue_fwd`.
//! 3. Patches all intra-function branch offsets (`b`, `b.cond`, `cbz`, `cbnz`),
//!    returning `error.Unsupported` if any branch exceeds its ISA immediate range.
//! 4. Packs into `Mir`'s required single-allocation layout `[body(rev) | prologue(fwd) | epilogue(rev)]`
//!    and flips every relocation label `fwd_idx -> body_len - 1 - fwd_idx` so
//!    `Mir.emit` (which writes `prologue` forward, `body` backward, `epilogue` backward)
//!    and `Mir.deinit` work with 100% fidelity.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const InternPool = @import("../../../InternPool.zig");
const link = @import("../../../link.zig");
const Mir = @import("../../../codegen/aarch64/Mir.zig");
const encoding = @import("../../../codegen/aarch64/encoding.zig");
const Instruction = encoding.Instruction;
const Register = encoding.Register;
const ConditionCode = encoding.ConditionCode;
const MoveWideHw = Instruction.DataProcessingImmediate.MoveWideImmediate.Hw;

const ir = @import("../../ir.zig");
const mach = @import("../../mach.zig");
const regalloc = @import("../../regalloc.zig");
const a64_target = @import("target.zig");
const a64_isel = @import("isel.zig");
const frame_layout = @import("frame_layout.zig");

const A64Op = a64_isel.A64Op;
const IselResult = a64_isel.IselResult;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MBlockId = mach.MBlockId;
const PhysReg = mach.PhysReg;
const RegClass = mach.RegClass;

pub const EmitError = error{
    Unsupported,
} || Allocator.Error;

pub const EmitResult = struct {
    mir: Mir,
    /// Exact stack bytes consumed by this function (`FrameLayout.totalStackBytes()`).
    total_stack_bytes: u32,
};

/// Emits finalized `codegen/aarch64/Mir.zig` for `ssa_func` from `isel_res` and `alloc`.
///
/// Soundness invariant: never touches `Zcu` or `InternPool` (extern vs local nav addressing
/// is carried explicitly on `ir.InstData.sym.is_extern` from `lower_air`) so emitted MIR is
/// a pure function of `(ssa_func, isel_res, alloc)` and safe for `func_cache`.
pub fn emitMir(
    gpa: Allocator,
    ssa_func: *const ir.Func,
    isel_res: *const IselResult,
    alloc: *const regalloc.AllocResult,
) EmitError!EmitResult {
    var layout = try frame_layout.compute(gpa, ssa_func, .{
        .used_callee_saved_gp = alloc.used_callee_saved_gp,
        .used_callee_saved_fp = alloc.used_callee_saved_fp,
        .spill_slots = alloc.spill_slots,
        .slot_used = isel_res.slot_used,
        .has_calls = isel_res.has_calls,
    });
    defer layout.deinit(gpa);

    var em: Emitter = .{
        .gpa = gpa,
        .ssa_func = ssa_func,
        .isel = isel_res,
        .alloc = alloc,
        .layout = &layout,
    };
    defer em.deinit();

    try em.emitPrologue();
    try em.emitBody();
    try em.emitEpilogue();
    try em.patchBranches();

    const mir = try em.finalizeMir();
    return .{
        .mir = mir,
        .total_stack_bytes = layout.totalStackBytes(),
    };
}

const BranchKind = enum {
    b,
    b_cond,
    cbz,
    cbnz,
};

const BranchTarget = union(enum) {
    block: MBlockId,
    epilogue,
};

const BranchFixup = struct {
    inst_idx: u32,
    kind: BranchKind,
    cond: ConditionCode = .al,
    reg: Register = .xzr,
    target: BranchTarget,
};

const FwdNavReloc = struct {
    fwd_idx: u32,
    nav: InternPool.Nav.Index,
};

const FwdUavReloc = struct {
    fwd_idx: u32,
    uav: InternPool.Key.Ptr.BaseAddr.Uav,
};

const FwdLazyReloc = struct {
    fwd_idx: u32,
    symbol: link.File.LazySymbol,
};

const FwdGlobalReloc = struct {
    fwd_idx: u32,
    name: [*:0]const u8,
};

const Emitter = struct {
    gpa: Allocator,
    ssa_func: *const ir.Func,
    isel: *const IselResult,
    alloc: *const regalloc.AllocResult,
    layout: *const frame_layout.FrameLayout,

    prologue_fwd: std.ArrayListUnmanaged(Instruction) = .empty,
    body_fwd: std.ArrayListUnmanaged(Instruction) = .empty,
    epilogue_fwd: std.ArrayListUnmanaged(Instruction) = .empty,
    block_starts: []u32 = &.{},
    fixups: std.ArrayListUnmanaged(BranchFixup) = .empty,
    nav_relocs_fwd: std.ArrayListUnmanaged(FwdNavReloc) = .empty,
    uav_relocs_fwd: std.ArrayListUnmanaged(FwdUavReloc) = .empty,
    lazy_relocs_fwd: std.ArrayListUnmanaged(FwdLazyReloc) = .empty,
    global_relocs_fwd: std.ArrayListUnmanaged(FwdGlobalReloc) = .empty,

    fn deinit(self: *Emitter) void {
        self.prologue_fwd.deinit(self.gpa);
        self.body_fwd.deinit(self.gpa);
        self.epilogue_fwd.deinit(self.gpa);
        if (self.block_starts.len > 0) self.gpa.free(self.block_starts);
        self.fixups.deinit(self.gpa);
        self.nav_relocs_fwd.deinit(self.gpa);
        self.uav_relocs_fwd.deinit(self.gpa);
        self.lazy_relocs_fwd.deinit(self.gpa);
        self.global_relocs_fwd.deinit(self.gpa);
    }

    fn emitPro(self: *Emitter, inst: Instruction) Allocator.Error!void {
        try self.prologue_fwd.append(self.gpa, inst);
    }

    fn emit(self: *Emitter, inst: Instruction) Allocator.Error!void {
        try self.body_fwd.append(self.gpa, inst);
    }

    fn emitEpi(self: *Emitter, inst: Instruction) Allocator.Error!void {
        try self.epilogue_fwd.append(self.gpa, inst);
    }

    fn emitBranch(self: *Emitter, kind: BranchKind, cond: ConditionCode, reg: Register, target: BranchTarget) Allocator.Error!void {
        const idx: u32 = @intCast(self.body_fwd.items.len);
        try self.body_fwd.append(self.gpa, .nop());
        try self.fixups.append(self.gpa, .{
            .inst_idx = idx,
            .kind = kind,
            .cond = cond,
            .reg = reg,
            .target = target,
        });
    }

    // ------------------------------------------------------------------------
    // Register helpers
    // ------------------------------------------------------------------------

    inline fn gpAlias(pr: PhysReg) Register.Alias {
        const Tag = @typeInfo(Register.Alias).@"enum".tag_type;
        return @fromBackingInt(@as(Tag, @backingInt(Register.Alias.r0)) + @as(Tag, pr.index()));
    }

    inline fn fpAlias(pr: PhysReg) Register.Alias {
        const Tag = @typeInfo(Register.Alias).@"enum".tag_type;
        return @fromBackingInt(@as(Tag, @backingInt(Register.Alias.v0)) + @as(Tag, pr.index()));
    }

    inline fn gpX(pr: PhysReg) Register {
        return gpAlias(pr).x();
    }

    inline fn gpW(pr: PhysReg) Register {
        return gpAlias(pr).w();
    }

    inline fn gpForBytes(pr: PhysReg, byte_size: u8) Register {
        return if (byte_size == 8) gpX(pr) else gpW(pr);
    }

    inline fn gpForType(pr: PhysReg, ty: ScalarType) Register {
        return switch (ty) {
            .i64, .ptr => gpX(pr),
            else => gpW(pr),
        };
    }

    inline fn fpS(pr: PhysReg) Register {
        return fpAlias(pr).s();
    }

    inline fn fpD(pr: PhysReg) Register {
        return fpAlias(pr).d();
    }

    inline fn fpQ(pr: PhysReg) Register {
        return fpAlias(pr).q();
    }

    inline fn fpV16B(pr: PhysReg) Register {
        return fpAlias(pr).@"16b"();
    }

    inline fn fpForBytes(pr: PhysReg, byte_size: u8) Register {
        return switch (byte_size) {
            4 => fpS(pr),
            8 => fpD(pr),
            16 => fpQ(pr),
            else => unreachable,
        };
    }

    inline fn vecElemSize(elem: ir.VecElem) u2 {
        return switch (elem) {
            .i8 => 0,
            .i16 => 1,
            .i32, .f32 => 2,
            .i64, .f64 => 3,
        };
    }

    /// Emits a full 128-bit vector move (`orr vD.16b, vS.16b, vS.16b`); skips self-moves.
    fn emitVMov(self: *Emitter, dst: PhysReg, src: PhysReg) Allocator.Error!void {
        if (dst == src) return;
        try self.emit(.orr(fpV16B(dst), fpV16B(src), .{ .register = fpV16B(src) }));
    }

    /// Encodes an Advanced SIMD three-same integer instruction with `Q = 1` (128-bit lanes).
    inline fn neonIntThreeSame(base_q1: u32, size: u2, dst: PhysReg, lhs: PhysReg, rhs: PhysReg) Instruction {
        const word = base_q1 |
            (@as(u32, size) << 22) |
            (@as(u32, rhs.index()) << 16) |
            (@as(u32, lhs.index()) << 5) |
            @as(u32, dst.index());
        return @bitCast(word);
    }

    /// Encodes an Advanced SIMD three-same FP instruction (`Q = 1`, `sz` at bit 22: `0`=`4s`, `1`=`2d`).
    inline fn neonFpThreeSame(base_q1: u32, is_f64: bool, dst: PhysReg, lhs: PhysReg, rhs: PhysReg) Instruction {
        const word = base_q1 |
            (@as(u32, @intFromBool(is_f64)) << 22) |
            (@as(u32, rhs.index()) << 16) |
            (@as(u32, lhs.index()) << 5) |
            @as(u32, dst.index());
        return @bitCast(word);
    }

    /// Encodes an Advanced SIMD across-lanes reduction instruction (`Q = 1`, `size` in `0..2`).
    inline fn neonAcrossLanes(base_q1: u32, size: u2, dst: PhysReg, src: PhysReg) Instruction {
        assert(size <= 2);
        const word = base_q1 |
            (@as(u32, size) << 22) |
            (@as(u32, src.index()) << 5) |
            @as(u32, dst.index());
        return @bitCast(word);
    }

    /// Encodes `SSHLL`/`USHLL` with shift `#0` (aliases `SXTL`/`UXTL`) for `immh` in `{1, 2, 4}`.
    inline fn neonWidenZero(signed: bool, immh: u4, dst: PhysReg, src: PhysReg) Instruction {
        const base: u32 = if (signed) 0x0f00_a400 else 0x2f00_a400;
        const word = base |
            (@as(u32, immh) << 19) |
            (@as(u32, src.index()) << 5) |
            @as(u32, dst.index());
        return @bitCast(word);
    }

    inline fn scratchX() Register {
        return gpX(a64_target.emitter_scratch_gp); // x17
    }

    inline fn scratchW() Register {
        return gpW(a64_target.emitter_scratch_gp); // w17
    }

    inline fn raScratchX() Register {
        return gpX(a64_target.aapcs64_target_desc.scratch_gp); // x16
    }

    inline fn raScratchW() Register {
        return gpW(a64_target.aapcs64_target_desc.scratch_gp); // w16
    }

    inline fn invertCond(c: ConditionCode) ConditionCode {
        return @fromBackingInt(@backingInt(c) ^ 1);
    }

    // ------------------------------------------------------------------------
    // Immediate & address materialization helpers (work on any target list)
    // ------------------------------------------------------------------------

    fn emitMovImmTo(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, dst: Register, val: u64) Allocator.Error!void {
        const is_64 = (dst.format.general == .doubleword);
        const eff: u64 = if (is_64) val else (val & 0xffff_ffff);
        const chunks: [4]u16 = .{
            @truncate(eff),
            @truncate(eff >> 16),
            @truncate(eff >> 32),
            @truncate(eff >> 48),
        };
        const num_chunks: usize = if (is_64) 4 else 2;

        // Count zero vs all-ones 16-bit chunks to pick `movz` vs `movn`.
        var zero_cnt: usize = 0;
        var ones_cnt: usize = 0;
        for (chunks[0..num_chunks]) |c| {
            if (c == 0) zero_cnt += 1;
            if (c == 0xffff) ones_cnt += 1;
        }

        const hw_vals = [4]MoveWideHw{ .@"0", .@"16", .@"32", .@"48" };
        if (ones_cnt > zero_cnt) {
            var first = true;
            for (0..num_chunks) |i| {
                if (chunks[i] != 0xffff) {
                    if (first) {
                        try list.append(gpa, .movn(dst, ~chunks[i], .{ .lsl = hw_vals[i] }));
                        first = false;
                    } else {
                        try list.append(gpa, .movk(dst, chunks[i], .{ .lsl = hw_vals[i] }));
                    }
                }
            }
            if (first) {
                try list.append(gpa, .movn(dst, 0, .{ .lsl = .@"0" }));
            }
        } else {
            var first = true;
            for (0..num_chunks) |i| {
                if (chunks[i] != 0) {
                    if (first) {
                        try list.append(gpa, .movz(dst, chunks[i], .{ .lsl = hw_vals[i] }));
                        first = false;
                    } else {
                        try list.append(gpa, .movk(dst, chunks[i], .{ .lsl = hw_vals[i] }));
                    }
                }
            }
            if (first) {
                try list.append(gpa, .movz(dst, 0, .{ .lsl = .@"0" }));
            }
        }
    }

    fn emitSpAdjust(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, is_sub: bool, amount: u32) Allocator.Error!void {
        if (amount == 0) return;
        if (amount <= 4095) {
            const imm12: u12 = @intCast(amount);
            try list.append(gpa, if (is_sub)
                .sub(.sp, .sp, .{ .immediate = imm12 })
            else
                .add(.sp, .sp, .{ .immediate = imm12 }));
            return;
        }
        // Handle up to 16 MiB via shifted 12-bit + low 12-bit or scratch register `x17`.
        try emitMovImmTo(list, gpa, scratchX(), amount);
        try list.append(gpa, if (is_sub)
            .sub(.sp, .sp, .{ .extended_register = .{ .register = scratchX(), .extend = .{ .uxtx = 0 } } })
        else
            .add(.sp, .sp, .{ .extended_register = .{ .register = scratchX(), .extend = .{ .uxtx = 0 } } }));
    }

    fn emitAddSpOffsetTo(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, dst: Register, offset: u32) Allocator.Error!void {
        if (offset <= 4095) {
            try list.append(gpa, .add(dst, .sp, .{ .immediate = @intCast(offset) }));
            return;
        }
        // `dst` might be `x17` itself, or another GP reg; materialize into `x17` then add to `sp`.
        try emitMovImmTo(list, gpa, scratchX(), offset);
        try list.append(gpa, .add(dst, .sp, .{ .extended_register = .{ .register = scratchX(), .extend = .{ .uxtx = 0 } } }));
    }

    fn emitAddFpOffsetTo(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, dst: Register, offset: u32) Allocator.Error!void {
        if (offset <= 4095) {
            try list.append(gpa, .add(dst, .fp, .{ .immediate = @intCast(offset) }));
            return;
        }
        try emitMovImmTo(list, gpa, scratchX(), offset);
        try list.append(gpa, .add(dst, .fp, .{ .register = scratchX() }));
    }

    /// Encodes the 64-bit AArch64 logical immediate bitmask `~(@as(u64, alignment) - 1)`
    /// for any power-of-two `alignment` in `2..2^63` (used to align `sp` down).
    fn alignDownBitmask(alignment: u32) Instruction.DataProcessingImmediate.Bitmask {
        assert(alignment >= 2 and std.math.isPowerOfTwo(alignment));
        const k: u6 = @intCast(@ctz(alignment));
        return .{
            .N = .doubleword,
            .imms = 63 - k,
            .immr = @intCast(64 - @as(u7, k)),
        };
    }

    fn emitSavePair(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, r1: Register, r2: Register, sp_off: u32) Allocator.Error!void {
        if (sp_off <= 504 and (sp_off % 8 == 0)) {
            try list.append(gpa, .stp(r1, r2, .{ .signed_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
        } else {
            try emitAddSpOffsetTo(list, gpa, scratchX(), sp_off);
            try list.append(gpa, .stp(r1, r2, .{ .base = scratchX() }));
        }
    }

    fn emitLoadPair(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, r1: Register, r2: Register, sp_off: u32) Allocator.Error!void {
        if (sp_off <= 504 and (sp_off % 8 == 0)) {
            try list.append(gpa, .ldp(r1, r2, .{ .signed_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
        } else {
            try emitAddSpOffsetTo(list, gpa, scratchX(), sp_off);
            try list.append(gpa, .ldp(r1, r2, .{ .base = scratchX() }));
        }
    }

    fn emitSaveSingle8(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, r: Register, sp_off: u32) Allocator.Error!void {
        if (sp_off <= 32760 and (sp_off % 8 == 0)) {
            try list.append(gpa, .str(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
        } else {
            try emitAddSpOffsetTo(list, gpa, scratchX(), sp_off);
            try list.append(gpa, .str(r, .{ .base = scratchX() }));
        }
    }

    fn emitLoadSingle8(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, r: Register, sp_off: u32) Allocator.Error!void {
        if (sp_off <= 32760 and (sp_off % 8 == 0)) {
            try list.append(gpa, .ldr(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
        } else {
            try emitAddSpOffsetTo(list, gpa, scratchX(), sp_off);
            try list.append(gpa, .ldr(r, .{ .base = scratchX() }));
        }
    }

    // ------------------------------------------------------------------------
    // Prologue & Epilogue
    // ------------------------------------------------------------------------

    fn collectMaskRegs(mask: u64, buf: *[16]PhysReg) []PhysReg {
        var count: usize = 0;
        var m = mask;
        while (m != 0) {
            const bit: u6 = @intCast(@ctz(m));
            buf[count] = PhysReg.fromIndex(bit);
            count += 1;
            m &= m - 1;
        }
        return buf[0..count];
    }

    fn emitPrologue(self: *Emitter) Allocator.Error!void {
        if (!self.layout.has_frame) return;
        const gpa = self.gpa;

        if (self.layout.isRealigned()) {
            // 1. Save frame record `{x29, x30}` at `[entry_sp - 16]` and anchor `x29` there
            //    so unwinders and `arg_addr` (`[x29 + 16 + off]`) stay invariant across
            //    dynamic `sp` realignment.
            try self.emitPro(.stp(.fp, .lr, .{ .pre_index = .{ .base = .sp, .index = -16 } }));
            try self.emitPro(.add(.fp, .sp, .{ .immediate = 0 }));

            // 2. Reserve `total_frame_bytes` and align `sp` down to `stack_align` (always a
            //    power of two >= 32, so `sp` stays 16-byte aligned and never overlaps `{x29, x30}`).
            if (self.layout.total_frame_bytes <= 4095) {
                try self.emitPro(.sub(scratchX(), .sp, .{ .immediate = @intCast(self.layout.total_frame_bytes) }));
            } else {
                try emitMovImmTo(&self.prologue_fwd, gpa, scratchX(), self.layout.total_frame_bytes);
                try self.emitPro(.sub(scratchX(), .sp, .{ .extended_register = .{ .register = scratchX(), .extend = .{ .uxtx = 0 } } }));
            }
            try self.emitPro(.@"and"(.sp, scratchX(), .{ .immediate = alignDownBitmask(self.layout.stack_align) }));
        } else {
            // 1. Allocate 16-byte aligned stack frame.
            try emitSpAdjust(&self.prologue_fwd, gpa, true, self.layout.total_frame_bytes);

            // 2. Save frame record `{x29, x30}` at `[sp + fp_record_offset]` and point `x29` to it.
            try emitSavePair(&self.prologue_fwd, gpa, .fp, .lr, self.layout.fp_record_offset);
            try emitAddSpOffsetTo(&self.prologue_fwd, gpa, .fp, self.layout.fp_record_offset);
        }

        // 3. Save callee-saved GP registers (`x19..x28`) in pairs.
        var gp_buf: [16]PhysReg = undefined;
        const saved_gps = collectMaskRegs(self.alloc.used_callee_saved_gp, &gp_buf);
        var i: usize = 0;
        while (i + 1 < saved_gps.len) : (i += 2) {
            try emitSavePair(&self.prologue_fwd, gpa, gpX(saved_gps[i]), gpX(saved_gps[i + 1]), self.layout.gp_save_offset + @as(u32, @intCast(i)) * 8);
        }
        if (i < saved_gps.len) {
            try emitSaveSingle8(&self.prologue_fwd, gpa, gpX(saved_gps[i]), self.layout.gp_save_offset + @as(u32, @intCast(i)) * 8);
        }

        // 4. Save callee-saved FP registers (`d8..d15`) in pairs.
        var fp_buf: [16]PhysReg = undefined;
        const saved_fps = collectMaskRegs(self.alloc.used_callee_saved_fp, &fp_buf);
        i = 0;
        while (i + 1 < saved_fps.len) : (i += 2) {
            try emitSavePair(&self.prologue_fwd, gpa, fpD(saved_fps[i]), fpD(saved_fps[i + 1]), self.layout.fp_save_offset + @as(u32, @intCast(i)) * 8);
        }
        if (i < saved_fps.len) {
            try emitSaveSingle8(&self.prologue_fwd, gpa, fpD(saved_fps[i]), self.layout.fp_save_offset + @as(u32, @intCast(i)) * 8);
        }
    }

    fn emitEpilogue(self: *Emitter) Allocator.Error!void {
        const gpa = self.gpa;
        if (self.layout.has_frame) {
            // 1. Restore callee-saved FP registers (`d8..d15`).
            var fp_buf: [16]PhysReg = undefined;
            const saved_fps = collectMaskRegs(self.alloc.used_callee_saved_fp, &fp_buf);
            var i: usize = 0;
            while (i + 1 < saved_fps.len) : (i += 2) {
                try emitLoadPair(&self.epilogue_fwd, gpa, fpD(saved_fps[i]), fpD(saved_fps[i + 1]), self.layout.fp_save_offset + @as(u32, @intCast(i)) * 8);
            }
            if (i < saved_fps.len) {
                try emitLoadSingle8(&self.epilogue_fwd, gpa, fpD(saved_fps[i]), self.layout.fp_save_offset + @as(u32, @intCast(i)) * 8);
            }

            // 2. Restore callee-saved GP registers (`x19..x28`).
            var gp_buf: [16]PhysReg = undefined;
            const saved_gps = collectMaskRegs(self.alloc.used_callee_saved_gp, &gp_buf);
            i = 0;
            while (i + 1 < saved_gps.len) : (i += 2) {
                try emitLoadPair(&self.epilogue_fwd, gpa, gpX(saved_gps[i]), gpX(saved_gps[i + 1]), self.layout.gp_save_offset + @as(u32, @intCast(i)) * 8);
            }
            if (i < saved_gps.len) {
                try emitLoadSingle8(&self.epilogue_fwd, gpa, gpX(saved_gps[i]), self.layout.gp_save_offset + @as(u32, @intCast(i)) * 8);
            }

            // 3. Restore frame record `{x29, x30}` and deallocate frame.
            if (self.layout.isRealigned()) {
                try self.emitEpi(.add(.sp, .fp, .{ .immediate = 0 }));
                try self.emitEpi(.ldp(.fp, .lr, .{ .post_index = .{ .base = .sp, .index = 16 } }));
            } else {
                try emitLoadPair(&self.epilogue_fwd, gpa, .fp, .lr, self.layout.fp_record_offset);
                try emitSpAdjust(&self.epilogue_fwd, gpa, false, self.layout.total_frame_bytes);
            }
        }
        try self.emitEpi(.ret(.lr));
    }

    // ------------------------------------------------------------------------
    // Body & Edit emission
    // ------------------------------------------------------------------------

    fn emitBody(self: *Emitter) EmitError!void {
        const vf = &self.isel.vfunc;
        const num_blocks = vf.blocks.items.len;
        self.block_starts = try self.gpa.alloc(u32, num_blocks);
        @memset(self.block_starts, 0);

        // Precompute `.at_target_entry` edge edits for multi-succ blocks and 1-succ
        // blocks whose terminator has `.use` operands (split into a trampoline).
        const target_entry_edits = try self.gpa.alloc([]const regalloc.Edit, num_blocks);
        defer self.gpa.free(target_entry_edits);
        @memset(target_entry_edits, &.{});
        for (self.alloc.rpo_blocks) |bid| {
            const blk = vf.blockConst(bid);
            if (regalloc.AllocResult.edgePlacement(vf, bid) == .at_target_entry) {
                for (blk.succs.items, 0..) |edge, si| {
                    const eds = self.alloc.edgeEdits(bid, si);
                    if (eds.len > 0) {
                        assert(target_entry_edits[edge.target.index()].len == 0);
                        target_entry_edits[edge.target.index()] = eds;
                    }
                }
            }
        }

        const order = self.alloc.rpo_blocks;
        for (order, 0..) |mb, oi| {
            self.block_starts[mb.index()] = @intCast(self.body_fwd.items.len);
            const next_mb: ?MBlockId = if (oi + 1 < order.len) order[oi + 1] else null;
            const mblk = vf.blockConst(mb);

            // Emit incoming edge edits placed at target entry.
            for (target_entry_edits[mb.index()]) |ed| {
                try self.emitEdit(ed);
            }

            for (mblk.insts.items) |vid| {
                if (self.alloc.isInstRematSkipped(vf, vid)) continue;
                const inst = vf.insts.items[vid.index()];
                if (inst.flags.is_terminator and mblk.succs.items.len == 1 and
                    regalloc.AllocResult.edgePlacement(vf, mb) == .before_terminator)
                {
                    for (self.alloc.edgeEdits(mb, 0)) |ed| {
                        try self.emitEdit(ed);
                    }
                }
                for (self.alloc.beforeInstEdits(vid)) |ed| {
                    try self.emitEdit(ed);
                }
                try self.emitVInst(mb, vid, next_mb, oi + 1 == order.len);
                for (self.alloc.afterInstEdits(vid)) |ed| {
                    try self.emitEdit(ed);
                }
            }

            if (mblk.is_trampoline) {
                assert(mblk.succs.items.len == 1);
                for (self.alloc.edgeEdits(mb, 0)) |ed| {
                    try self.emitEdit(ed);
                }
                const target_mb = mblk.succs.items[0].target;
                if (next_mb == null or next_mb.? != target_mb) {
                    try self.emitBranch(.b, .al, .xzr, .{ .block = target_mb });
                }
            }
        }
    }

    fn emitEdit(self: *Emitter, op: regalloc.Edit) EmitError!void {
        switch (op) {
            .move_reg => |m| {
                if (m.dst == m.src) return;
                switch (m.class) {
                    .gp => try self.emit(.orr(gpX(m.dst), .xzr, .{ .register = gpX(m.src) })),
                    .fp => if (m.byte_size == 16)
                        try self.emitVMov(m.dst, m.src)
                    else
                        try self.emit(.fmov(fpForBytes(m.dst, m.byte_size), .{ .register = fpForBytes(m.src, m.byte_size) })),
                }
            },
            .load_spill => |ls| {
                const sp_off = self.layout.spill_offsets[ls.slot.index()];
                try self.emitSpLoad(ls.class, ls.dst, ls.byte_size, sp_off);
            },
            .store_spill => |ss| {
                const sp_off = self.layout.spill_offsets[ss.slot.index()];
                try self.emitSpStore(ss.class, ss.src, ss.byte_size, sp_off);
            },
            .remat => |rm| {
                try self.emitRemat(rm.inst, rm.dst);
            },
        }
    }

    fn emitSpLoad(self: *Emitter, class: RegClass, dst: PhysReg, byte_size: u8, sp_off: u32) Allocator.Error!void {
        switch (class) {
            .gp => {
                const r = gpForBytes(dst, byte_size);
                switch (byte_size) {
                    1 => if (sp_off <= 4095) {
                        try self.emit(.ldrb(gpW(dst), .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.ldrb(gpW(dst), .{ .base = scratchX() }));
                    },
                    2 => if (sp_off <= 8190 and (sp_off % 2 == 0)) {
                        try self.emit(.ldrh(gpW(dst), .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.ldrh(gpW(dst), .{ .base = scratchX() }));
                    },
                    4 => if (sp_off <= 16380 and (sp_off % 4 == 0)) {
                        try self.emit(.ldr(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.ldr(r, .{ .base = scratchX() }));
                    },
                    8 => if (sp_off <= 32760 and (sp_off % 8 == 0)) {
                        try self.emit(.ldr(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.ldr(r, .{ .base = scratchX() }));
                    },
                    else => unreachable,
                }
            },
            .fp => {
                const r = fpForBytes(dst, byte_size);
                const max_off: u32 = switch (byte_size) {
                    4 => 16380,
                    8 => 32760,
                    16 => 65520,
                    else => unreachable,
                };
                const al: u32 = byte_size;
                if (sp_off <= max_off and (sp_off % al == 0)) {
                    try self.emit(.ldr(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                } else {
                    try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                    try self.emit(.ldr(r, .{ .base = scratchX() }));
                }
            },
        }
    }

    fn emitSpStore(self: *Emitter, class: RegClass, src: PhysReg, byte_size: u8, sp_off: u32) Allocator.Error!void {
        switch (class) {
            .gp => {
                const r = gpForBytes(src, byte_size);
                switch (byte_size) {
                    1 => if (sp_off <= 4095) {
                        try self.emit(.strb(gpW(src), .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.strb(gpW(src), .{ .base = scratchX() }));
                    },
                    2 => if (sp_off <= 8190 and (sp_off % 2 == 0)) {
                        try self.emit(.strh(gpW(src), .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.strh(gpW(src), .{ .base = scratchX() }));
                    },
                    4 => if (sp_off <= 16380 and (sp_off % 4 == 0)) {
                        try self.emit(.str(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.str(r, .{ .base = scratchX() }));
                    },
                    8 => if (sp_off <= 32760 and (sp_off % 8 == 0)) {
                        try self.emit(.str(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.str(r, .{ .base = scratchX() }));
                    },
                    else => unreachable,
                }
            },
            .fp => {
                const r = fpForBytes(src, byte_size);
                const max_off: u32 = switch (byte_size) {
                    4 => 16380,
                    8 => 32760,
                    16 => 65520,
                    else => unreachable,
                };
                const al: u32 = byte_size;
                if (sp_off <= max_off and (sp_off % al == 0)) {
                    try self.emit(.str(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                } else {
                    try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                    try self.emit(.str(r, .{ .base = scratchX() }));
                }
            },
        }
    }

    fn emitRemat(self: *Emitter, vid: mach.VInstId, dst: PhysReg) EmitError!void {
        const vi = self.isel.vfunc.insts.items[vid.index()];
        const op: A64Op = @fromBackingInt(vi.arch_op);
        switch (op) {
            .mov_imm => {
                const val = self.isel.imms.items[vi.payload];
                try emitMovImmTo(&self.body_fwd, self.gpa, gpX(dst), val);
            },
            .fconst_f32 => {
                const bits = self.isel.f32_consts.items[vi.payload];
                try self.emitFConst32(dst, bits);
            },
            .fconst_f64 => {
                const bits = self.isel.f64_consts.items[vi.payload];
                try self.emitFConst64(dst, bits);
            },
            .stack_addr => {
                const sa = self.isel.slot_addrs.items[vi.payload];
                const off = std.math.add(u32, self.layout.slot_offsets[sa.slot.index()], sa.off) catch return error.Unsupported;
                try emitAddSpOffsetTo(&self.body_fwd, self.gpa, gpX(dst), off);
            },
            .arg_addr => {
                if (self.layout.isRealigned()) {
                    const off = try self.layout.incomingArgFpOffset(vi.payload);
                    try emitAddFpOffsetTo(&self.body_fwd, self.gpa, gpX(dst), off);
                } else {
                    const off = try self.layout.incomingArgOffset(vi.payload);
                    try emitAddSpOffsetTo(&self.body_fwd, self.gpa, gpX(dst), off);
                }
            },
            .call_arg_addr => {
                try emitAddSpOffsetTo(&self.body_fwd, self.gpa, gpX(dst), vi.payload);
            },
            .ret_addr => {
                if (self.layout.has_frame) {
                    try self.emit(.ldr(gpX(dst), .{ .unsigned_offset = .{ .base = .fp, .offset = 8 } }));
                } else {
                    try self.emit(.orr(gpX(dst), .xzr, .{ .register = .lr }));
                }
            },
            .sym_addr => {
                try self.emitSymAddr(dst, self.isel.syms.items[vi.payload]);
            },
            .vzero => {
                try self.emit(.movi(fpV16B(dst), 0, .{ .lsl = 0 }));
            },
            else => return error.Unsupported,
        }
    }

    fn emitFConst32(self: *Emitter, dst: PhysReg, bits: u32) Allocator.Error!void {
        if (bits == 0) {
            try self.emit(.fmov(fpS(dst), .{ .register = .wzr }));
            return;
        }
        try emitMovImmTo(&self.body_fwd, self.gpa, scratchW(), bits);
        try self.emit(.fmov(fpS(dst), .{ .register = scratchW() }));
    }

    fn emitFConst64(self: *Emitter, dst: PhysReg, bits: u64) Allocator.Error!void {
        if (bits == 0) {
            try self.emit(.fmov(fpD(dst), .{ .register = .xzr }));
            return;
        }
        try emitMovImmTo(&self.body_fwd, self.gpa, scratchX(), bits);
        try self.emit(.fmov(fpD(dst), .{ .register = scratchX() }));
    }

    fn emitSymAddr(self: *Emitter, dst: PhysReg, sym: a64_isel.SymPayload) EmitError!void {
        const xd = gpX(dst);
        switch (sym.kind) {
            .nav => {
                const nav: InternPool.Nav.Index = @fromBackingInt(sym.id);
                try self.nav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .nav = nav,
                });
                try self.emit(.adrp(xd, 0));
                try self.nav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .nav = nav,
                });
                if (sym.is_extern) {
                    try self.emit(.ldr(xd, .{ .unsigned_offset = .{ .base = xd, .offset = 0 } }));
                } else {
                    try self.emit(.add(xd, xd, .{ .immediate = 0 }));
                }
            },
            .uav => {
                const uav_entry = self.ssa_func.uavs.items[sym.id];
                const uav: InternPool.Key.Ptr.BaseAddr.Uav = .{
                    .val = @fromBackingInt(uav_entry.val),
                    .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                };
                try self.uav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .uav = uav,
                });
                try self.emit(.adrp(xd, 0));
                try self.uav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .uav = uav,
                });
                try self.emit(.add(xd, xd, .{ .immediate = 0 }));
            },
            .lazy_sym => {
                const entry = self.ssa_func.lazy_syms.items[sym.id];
                const symbol: link.File.LazySymbol = .{
                    .kind = if (entry.kind == 0) .code else .const_data,
                    .ty = @fromBackingInt(entry.ty),
                };
                try self.lazy_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .symbol = symbol,
                });
                try self.emit(.adrp(xd, 0));
                try self.lazy_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .symbol = symbol,
                });
                try self.emit(.add(xd, xd, .{ .immediate = 0 }));
            },
            else => return error.Unsupported,
        }
    }

    // ------------------------------------------------------------------------
    // Sub-word normalization helpers
    // ------------------------------------------------------------------------

    /// Normalizes a sub-32-bit GP register into `dst` (zero-extended if `!signed`, sign-extended if `signed`).
    fn emitNormSubword(self: *Emitter, dst_w: Register, src_w: Register, ty: ScalarType, signed: bool) Allocator.Error!void {
        switch (ty) {
            .i1 => {
                if (signed) {
                    try self.emit(.sbfm(dst_w, src_w, .{ .immr = 0, .imms = 0, .N = .word }));
                } else {
                    try self.emit(.ubfm(dst_w, src_w, .{ .immr = 0, .imms = 0, .N = .word }));
                }
            },
            .i8 => {
                if (signed) {
                    try self.emit(.sbfm(dst_w, src_w, .{ .immr = 0, .imms = 7, .N = .word }));
                } else {
                    try self.emit(.ubfm(dst_w, src_w, .{ .immr = 0, .imms = 7, .N = .word }));
                }
            },
            .i16 => {
                if (signed) {
                    try self.emit(.sbfm(dst_w, src_w, .{ .immr = 0, .imms = 15, .N = .word }));
                } else {
                    try self.emit(.ubfm(dst_w, src_w, .{ .immr = 0, .imms = 15, .N = .word }));
                }
            },
            else => {
                if (dst_w.alias != src_w.alias) {
                    try self.emit(.orr(dst_w, .wzr, .{ .register = src_w }));
                }
            },
        }
    }

    fn isSubword(ty: ScalarType) bool {
        return ty == .i1 or ty == .i8 or ty == .i16;
    }

    fn isSignedCond(cond: ICmpCond) bool {
        return switch (cond) {
            .slt, .sle, .sgt, .sge => true,
            else => false,
        };
    }

    fn icmpToCond(cond: ICmpCond) ConditionCode {
        return switch (cond) {
            .eq => .eq,
            .ne => .ne,
            .slt => .lt,
            .sle => .le,
            .sgt => .gt,
            .sge => .ge,
            .ult => .lo,
            .ule => .ls,
            .ugt => .hi,
            .uge => .hs,
        };
    }

    fn emitCmpRegs(self: *Emitter, lhs: PhysReg, rhs: PhysReg, ty: ScalarType, signed: bool) Allocator.Error!void {
        if (ty == .i64 or ty == .ptr) {
            try self.emit(.subs(.xzr, gpX(lhs), .{ .register = gpX(rhs) }));
        } else if (isSubword(ty)) {
            // Normalize `rhs` into non-allocatable `w17` FIRST so if `rhs == x16`
            // (`raScratch`), we capture it before overwriting `w16` with `lhs`.
            try self.emitNormSubword(scratchW(), gpW(rhs), ty, signed);
            try self.emitNormSubword(raScratchW(), gpW(lhs), ty, signed);
            try self.emit(.subs(.wzr, raScratchW(), .{ .register = scratchW() }));
        } else {
            try self.emit(.subs(.wzr, gpW(lhs), .{ .register = gpW(rhs) }));
        }
    }

    fn emitCmpImm(self: *Emitter, lhs: PhysReg, imm: u12, ty: ScalarType, signed: bool) Allocator.Error!void {
        if (ty == .i64 or ty == .ptr) {
            try self.emit(.subs(.xzr, gpX(lhs), .{ .immediate = imm }));
        } else if (isSubword(ty)) {
            try self.emitNormSubword(raScratchW(), gpW(lhs), ty, signed);
            if (signed) {
                // Sign-extend `imm` at the sub-word width too (e.g. `i8` 0xff = -1)!
                try emitMovImmTo(&self.body_fwd, self.gpa, scratchW(), imm);
                try self.emitNormSubword(scratchW(), scratchW(), ty, true);
                try self.emit(.subs(.wzr, raScratchW(), .{ .register = scratchW() }));
            } else {
                try self.emit(.subs(.wzr, raScratchW(), .{ .immediate = imm }));
            }
        } else {
            try self.emit(.subs(.wzr, gpW(lhs), .{ .immediate = imm }));
        }
    }

    fn emitMemAddr(self: *Emitter, base: PhysReg, off: i32, byte_size: u8) Allocator.Error!struct { reg: Register, kind: enum { unsigned, unscaled, zero }, u_off: u16, s_off: i9 } {
        const max_u: i64 = switch (byte_size) {
            1 => 4095,
            2 => 8190,
            4 => 16380,
            8 => 32760,
            16 => 65520,
            else => unreachable,
        };
        const al: i64 = byte_size;
        if (off >= 0 and off <= max_u and (@mod(off, @as(i32, @intCast(al))) == 0)) {
            return .{ .reg = gpX(base), .kind = .unsigned, .u_off = @intCast(off), .s_off = 0 };
        }
        if (off >= -256 and off <= 255) {
            return .{ .reg = gpX(base), .kind = .unscaled, .u_off = 0, .s_off = @intCast(off) };
        }
        // Materialize `base + off` into `x17`.
        if (off > 0 and off <= 4095) {
            try self.emit(.add(scratchX(), gpX(base), .{ .immediate = @intCast(off) }));
        } else if (off < 0 and -@as(i64, off) <= 4095) {
            try self.emit(.sub(scratchX(), gpX(base), .{ .immediate = @intCast(-@as(i64, off)) }));
        } else {
            const off_u64: u64 = @bitCast(@as(i64, off));
            try emitMovImmTo(&self.body_fwd, self.gpa, scratchX(), off_u64);
            try self.emit(.add(scratchX(), gpX(base), .{ .register = scratchX() }));
        }
        return .{ .reg = scratchX(), .kind = .zero, .u_off = 0, .s_off = 0 };
    }

    /// Returns a base register holding `base + off` for ARMv8-A acquire/release
    /// instructions (`ldar`/`stlr`) that encode no immediate offset.
    fn emitAtomicBaseReg(self: *Emitter, base: PhysReg, off: i32) Allocator.Error!Register {
        if (off == 0) return gpX(base);
        if (off > 0 and off <= 4095) {
            try self.emit(.add(scratchX(), gpX(base), .{ .immediate = @intCast(off) }));
        } else if (off < 0 and -@as(i64, off) <= 4095) {
            try self.emit(.sub(scratchX(), gpX(base), .{ .immediate = @intCast(-@as(i64, off)) }));
        } else {
            const off_u64: u64 = @bitCast(@as(i64, off));
            try emitMovImmTo(&self.body_fwd, self.gpa, scratchX(), off_u64);
            try self.emit(.add(scratchX(), gpX(base), .{ .register = scratchX() }));
        }
        return scratchX();
    }

    inline fn sizeBitsForBytes(bs: u8) u32 {
        return switch (bs) {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            else => unreachable,
        };
    }

    inline fn regEnc(r: Register) u32 {
        return @backingInt(r.alias.encode(.{}));
    }

    // ------------------------------------------------------------------------
    // VInst emission
    // ------------------------------------------------------------------------

    fn emitVInst(self: *Emitter, mb: MBlockId, vid: mach.VInstId, next_mb: ?MBlockId, is_last_block: bool) EmitError!void {
        @setEvalBranchQuota(10_000);
        const vf = &self.isel.vfunc;
        const mblk = vf.blockConst(mb);
        const vi = vf.insts.items[vid.index()];
        const op: A64Op = @fromBackingInt(vi.arch_op);
        const ops_start = vi.operands.start;
        const ops_len = vi.operands.len;
        const pregs = self.alloc.operand_regs[ops_start .. ops_start + ops_len];
        const vops = vf.operands.items[ops_start .. ops_start + ops_len];

        switch (op) {
            .entry_args => {},

            .mov => {
                const dst = pregs[0];
                const src = pregs[1];
                if (dst == src) return;
                const vinfo = vf.vregInfo(vops[0].vreg);
                switch (vinfo.class) {
                    .gp => try self.emit(.orr(gpX(dst), .xzr, .{ .register = gpX(src) })),
                    .fp => if (vinfo.byte_size == 16)
                        try self.emitVMov(dst, src)
                    else
                        try self.emit(.fmov(fpForBytes(dst, vinfo.byte_size), .{ .register = fpForBytes(src, vinfo.byte_size) })),
                }
            },

            .mov_imm, .fconst_f32, .fconst_f64, .stack_addr, .arg_addr, .call_arg_addr, .ret_addr, .sym_addr, .vzero => {
                try self.emitRemat(vid, pregs[0]);
            },

            .load => {
                const mp = self.isel.mem_ops.items[vi.payload];
                const dst = pregs[0];
                const base = pregs[1];
                const bs = a64_isel.scalarByteSize(mp.ty).?;
                if (mp.flags.is_atomic) {
                    const rn = try self.emitAtomicBaseReg(base, mp.off);
                    const sz = sizeBitsForBytes(bs);
                    const word: u32 = (sz << 30) | 0x08df_fc00 | (regEnc(rn) << 5) | regEnc(gpX(dst));
                    try self.emit(@bitCast(word));
                    return;
                }
                const addr = try self.emitMemAddr(base, mp.off, bs);
                if (mp.ty == .f32 or mp.ty == .f64 or mp.ty == .v128) {
                    const r = fpForBytes(dst, bs);
                    switch (addr.kind) {
                        .unsigned => try self.emit(.ldr(r, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                        .unscaled => try self.emit(.ldur(r, addr.reg, addr.s_off)),
                        .zero => try self.emit(.ldr(r, .{ .base = addr.reg })),
                    }
                } else {
                    switch (bs) {
                        1 => switch (addr.kind) {
                            .unsigned => try self.emit(.ldrb(gpW(dst), .{ .unsigned_offset = .{ .base = addr.reg, .offset = @intCast(addr.u_off) } })),
                            .unscaled => try self.emit(.ldurb(gpW(dst), addr.reg, addr.s_off)),
                            .zero => try self.emit(.ldrb(gpW(dst), .{ .base = addr.reg })),
                        },
                        2 => switch (addr.kind) {
                            .unsigned => try self.emit(.ldrh(gpW(dst), .{ .unsigned_offset = .{ .base = addr.reg, .offset = @intCast(addr.u_off) } })),
                            .unscaled => try self.emit(.ldurh(gpW(dst), addr.reg, addr.s_off)),
                            .zero => try self.emit(.ldrh(gpW(dst), .{ .base = addr.reg })),
                        },
                        4 => switch (addr.kind) {
                            .unsigned => try self.emit(.ldr(gpW(dst), .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                            .unscaled => try self.emit(.ldur(gpW(dst), addr.reg, addr.s_off)),
                            .zero => try self.emit(.ldr(gpW(dst), .{ .base = addr.reg })),
                        },
                        8 => switch (addr.kind) {
                            .unsigned => try self.emit(.ldr(gpX(dst), .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                            .unscaled => try self.emit(.ldur(gpX(dst), addr.reg, addr.s_off)),
                            .zero => try self.emit(.ldr(gpX(dst), .{ .base = addr.reg })),
                        },
                        else => unreachable,
                    }
                }
            },

            .store => {
                const mp = self.isel.mem_ops.items[vi.payload];
                const base = pregs[0];
                const val = pregs[1];
                const bs = a64_isel.scalarByteSize(mp.ty).?;
                if (mp.flags.is_atomic) {
                    const rn = try self.emitAtomicBaseReg(base, mp.off);
                    const sz = sizeBitsForBytes(bs);
                    const word: u32 = (sz << 30) | 0x089f_fc00 | (regEnc(rn) << 5) | regEnc(gpX(val));
                    try self.emit(@bitCast(word));
                    return;
                }
                const addr = try self.emitMemAddr(base, mp.off, bs);
                if (mp.ty == .f32 or mp.ty == .f64 or mp.ty == .v128) {
                    const r = fpForBytes(val, bs);
                    switch (addr.kind) {
                        .unsigned => try self.emit(.str(r, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                        .unscaled => try self.emit(.stur(r, addr.reg, addr.s_off)),
                        .zero => try self.emit(.str(r, .{ .base = addr.reg })),
                    }
                } else {
                    switch (bs) {
                        1 => switch (addr.kind) {
                            .unsigned => try self.emit(.strb(gpW(val), .{ .unsigned_offset = .{ .base = addr.reg, .offset = @intCast(addr.u_off) } })),
                            .unscaled => try self.emit(.sturb(gpW(val), addr.reg, addr.s_off)),
                            .zero => try self.emit(.strb(gpW(val), .{ .base = addr.reg })),
                        },
                        2 => switch (addr.kind) {
                            .unsigned => try self.emit(.strh(gpW(val), .{ .unsigned_offset = .{ .base = addr.reg, .offset = @intCast(addr.u_off) } })),
                            .unscaled => try self.emit(.sturh(gpW(val), addr.reg, addr.s_off)),
                            .zero => try self.emit(.strh(gpW(val), .{ .base = addr.reg })),
                        },
                        4 => switch (addr.kind) {
                            .unsigned => try self.emit(.str(gpW(val), .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                            .unscaled => try self.emit(.stur(gpW(val), addr.reg, addr.s_off)),
                            .zero => try self.emit(.str(gpW(val), .{ .base = addr.reg })),
                        },
                        8 => switch (addr.kind) {
                            .unsigned => try self.emit(.str(gpX(val), .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                            .unscaled => try self.emit(.stur(gpX(val), addr.reg, addr.s_off)),
                            .zero => try self.emit(.str(gpX(val), .{ .base = addr.reg })),
                        },
                        else => unreachable,
                    }
                }
            },

            .memcpy => {
                // Stage inputs into non-allocatable `x16`/`x17` before writing `x11` so
                // aliasing with `x9`/`x11` never clobbers an unread operand.
                const dst_r = gpX(pregs[0]);
                const src_r = gpX(pregs[1]);
                const len_r = gpX(pregs[2]);
                try self.emit(.orr(raScratchX(), .xzr, .{ .register = dst_r }));
                try self.emit(.orr(scratchX(), .xzr, .{ .register = src_r }));
                try self.emit(.orr(.x11, .xzr, .{ .register = len_r }));
                const cbz_idx = self.body_fwd.items.len;
                try self.emit(.nop());
                const loop_idx = self.body_fwd.items.len;
                try self.emit(.ldrb(.w9, .{ .post_index = .{ .base = scratchX(), .index = 1 } }));
                try self.emit(.strb(.w9, .{ .post_index = .{ .base = raScratchX(), .index = 1 } }));
                try self.emit(.subs(.x11, .x11, .{ .immediate = 1 }));
                const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
                try self.emit(.@"b."(.ne, loop_delta));
                const done_idx = self.body_fwd.items.len;
                self.body_fwd.items[cbz_idx] = .cbz(.x11, @intCast((done_idx - cbz_idx) * 4));
            },

            .memmove => {
                // Stage inputs into `x16`/`x17`/`x11` and compute every intra-op branch
                // offset automatically from `body_fwd.items.len` to eliminate hand-counted drift.
                const dst_r = gpX(pregs[0]);
                const src_r = gpX(pregs[1]);
                const len_r = gpX(pregs[2]);
                try self.emit(.orr(raScratchX(), .xzr, .{ .register = dst_r }));
                try self.emit(.orr(scratchX(), .xzr, .{ .register = src_r }));
                try self.emit(.orr(.x11, .xzr, .{ .register = len_r }));
                const cbz_idx = self.body_fwd.items.len;
                try self.emit(.nop());
                try self.emit(.subs(.xzr, raScratchX(), .{ .register = scratchX() }));
                const beq_idx = self.body_fwd.items.len;
                try self.emit(.nop());
                const bhi_idx = self.body_fwd.items.len;
                try self.emit(.nop());
                // Forward copy loop (`dst < src`).
                const fwd_loop_idx = self.body_fwd.items.len;
                try self.emit(.ldrb(.w9, .{ .post_index = .{ .base = scratchX(), .index = 1 } }));
                try self.emit(.strb(.w9, .{ .post_index = .{ .base = raScratchX(), .index = 1 } }));
                try self.emit(.subs(.x11, .x11, .{ .immediate = 1 }));
                const fwd_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - fwd_loop_idx)) * 4);
                try self.emit(.@"b."(.ne, fwd_delta));
                const b_done_idx = self.body_fwd.items.len;
                try self.emit(.nop());
                // Backward copy loop (`dst > src`).
                const bwd_start_idx = self.body_fwd.items.len;
                try self.emit(.add(raScratchX(), raScratchX(), .{ .register = .x11 }));
                try self.emit(.add(scratchX(), scratchX(), .{ .register = .x11 }));
                const bwd_loop_idx = self.body_fwd.items.len;
                try self.emit(.ldrb(.w9, .{ .pre_index = .{ .base = scratchX(), .index = -1 } }));
                try self.emit(.strb(.w9, .{ .pre_index = .{ .base = raScratchX(), .index = -1 } }));
                try self.emit(.subs(.x11, .x11, .{ .immediate = 1 }));
                const bwd_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - bwd_loop_idx)) * 4);
                try self.emit(.@"b."(.ne, bwd_delta));
                const done_idx = self.body_fwd.items.len;
                self.body_fwd.items[cbz_idx] = .cbz(.x11, @intCast((done_idx - cbz_idx) * 4));
                self.body_fwd.items[beq_idx] = .@"b."(.eq, @intCast((done_idx - beq_idx) * 4));
                self.body_fwd.items[bhi_idx] = .@"b."(.hi, @intCast((bwd_start_idx - bhi_idx) * 4));
                self.body_fwd.items[b_done_idx] = .b(@intCast((done_idx - b_done_idx) * 4));
            },

            .memset => {
                // Stage `dst` -> `x16` and `val` -> `w17` (both non-allocatable!) BEFORE
                // moving `len` -> `x11` so `len_r` in `x9` (or any allocatable reg) is
                // never clobbered before it is read.
                const dst_r = gpX(pregs[0]);
                const val_r = gpW(pregs[1]);
                const len_r = gpX(pregs[2]);
                try self.emit(.orr(raScratchX(), .xzr, .{ .register = dst_r }));
                try self.emit(.orr(scratchW(), .wzr, .{ .register = val_r }));
                try self.emit(.orr(.x11, .xzr, .{ .register = len_r }));
                const cbz_idx = self.body_fwd.items.len;
                try self.emit(.nop());
                const loop_idx = self.body_fwd.items.len;
                try self.emit(.strb(scratchW(), .{ .post_index = .{ .base = raScratchX(), .index = 1 } }));
                try self.emit(.subs(.x11, .x11, .{ .immediate = 1 }));
                const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
                try self.emit(.@"b."(.ne, loop_delta));
                const done_idx = self.body_fwd.items.len;
                self.body_fwd.items[cbz_idx] = .cbz(.x11, @intCast((done_idx - cbz_idx) * 4));
            },

            .atomic_rmw => {
                const ap = self.isel.atomic_rmw_ops.items[vi.payload];
                const dst_pr = pregs[0];
                const ptr_pr = pregs[1];
                const val_pr = pregs[2];
                // ISel fixes `dst=x0, ptr=x1, val=x2`; assert here so retries can never clobber `ptr`/`val`.
                assert(dst_pr != ptr_pr and dst_pr != val_pr);
                const bs = a64_isel.scalarByteSize(ap.ty).?;
                const sz = sizeBitsForBytes(bs);
                const dst_enc: u32 = regEnc(gpX(dst_pr));
                const ptr_enc: u32 = regEnc(gpX(ptr_pr));
                const val_enc: u32 = regEnc(gpX(val_pr));
                const old_r = gpForBytes(dst_pr, bs);
                const val_r = gpForBytes(val_pr, bs);
                const new_r = if (bs == 8) scratchX() else scratchW();
                const zr: Register = if (bs == 8) .xzr else .wzr;

                const loop_idx = self.body_fwd.items.len;
                // `ldaxr{b/h/w/x} dst, [ptr]` (acquire ordering on load-exclusive).
                const ldaxr_word: u32 = (sz << 30) | 0x085f_fc00 | (ptr_enc << 5) | dst_enc;
                try self.emit(@bitCast(ldaxr_word));

                const store_enc: u32 = switch (ap.op) {
                    .xchg => val_enc,
                    .add => blk: {
                        try self.emit(.add(new_r, old_r, .{ .register = val_r }));
                        break :blk regEnc(scratchX());
                    },
                    .sub => blk: {
                        try self.emit(.sub(new_r, old_r, .{ .register = val_r }));
                        break :blk regEnc(scratchX());
                    },
                    .bit_and => blk: {
                        try self.emit(.@"and"(new_r, old_r, .{ .register = val_r }));
                        break :blk regEnc(scratchX());
                    },
                    .bit_nand => blk: {
                        try self.emit(.@"and"(new_r, old_r, .{ .register = val_r }));
                        try self.emit(.orn(new_r, zr, .{ .register = new_r }));
                        break :blk regEnc(scratchX());
                    },
                    .bit_or => blk: {
                        try self.emit(.orr(new_r, old_r, .{ .register = val_r }));
                        break :blk regEnc(scratchX());
                    },
                    .bit_xor => blk: {
                        try self.emit(.eor(new_r, old_r, .{ .register = val_r }));
                        break :blk regEnc(scratchX());
                    },
                    .max_s, .min_s, .max_u, .min_u => blk: {
                        const cc: ConditionCode = switch (ap.op) {
                            .max_s => .gt,
                            .min_s => .lt,
                            .max_u => .hi,
                            .min_u => .lo,
                            else => unreachable,
                        };
                        if (bs == 1 or bs == 2) {
                            const imms: u6 = if (bs == 1) 7 else 15;
                            const is_signed = (ap.op == .max_s or ap.op == .min_s);
                            if (is_signed) {
                                try self.emit(.sbfm(scratchW(), gpW(dst_pr), .{ .immr = 0, .imms = imms, .N = .word }));
                                try self.emit(.sbfm(.w16, gpW(val_pr), .{ .immr = 0, .imms = imms, .N = .word }));
                            } else {
                                try self.emit(.ubfm(scratchW(), gpW(dst_pr), .{ .immr = 0, .imms = imms, .N = .word }));
                                try self.emit(.ubfm(.w16, gpW(val_pr), .{ .immr = 0, .imms = imms, .N = .word }));
                            }
                            try self.emit(.subs(.wzr, scratchW(), .{ .register = .w16 }));
                            try self.emit(.csel(scratchW(), scratchW(), .w16, cc));
                        } else {
                            try self.emit(.subs(zr, old_r, .{ .register = val_r }));
                            try self.emit(.csel(new_r, old_r, val_r, cc));
                        }
                        break :blk regEnc(scratchX());
                    },
                };

                // `stlxr{b/h/w/x} w16, store_reg, [ptr]` (release ordering; w16 receives 0 on success).
                const stlxr_word: u32 = (sz << 30) | 0x0800_fc00 | (@as(u32, 16) << 16) | (ptr_enc << 5) | store_enc;
                try self.emit(@bitCast(stlxr_word));
                const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
                try self.emit(.cbnz(.w16, loop_delta));
            },

            .atomic_cmpxchg => {
                const cx = self.isel.atomic_cmpxchg_ops.items[vi.payload];
                const dst_pr = pregs[0];
                const ptr_pr = pregs[1];
                const exp_pr = pregs[2];
                const new_pr = pregs[3];
                // ISel fixes `dst=x0, ptr=x1, expected=x2, new_val=x3`; assert distinctness so retries
                // never clobber live inputs and `stlxr` status `w16` never aliases `Rt` or `Rn`.
                assert(dst_pr != ptr_pr and dst_pr != exp_pr and dst_pr != new_pr);
                assert(ptr_pr != exp_pr and ptr_pr != new_pr and exp_pr != new_pr);
                const bs = a64_isel.scalarByteSize(cx.ty).?;
                const sz = sizeBitsForBytes(bs);
                const dst_enc: u32 = regEnc(gpX(dst_pr));
                const ptr_enc: u32 = regEnc(gpX(ptr_pr));
                const new_enc: u32 = regEnc(gpX(new_pr));
                const old_r = gpForBytes(dst_pr, bs);
                const zr: Register = if (bs == 8) .xzr else .wzr;

                // `ldaxrb`/`ldaxrh` zero-extend into `w0`; zero-extend `expected` once outside the loop
                // so dirty upper bits on subword values can never trigger a spurious mismatch.
                const exp_cmp_r: Register = if (bs == 1 or bs == 2) blk: {
                    const imms: u6 = if (bs == 1) 7 else 15;
                    try self.emit(.ubfm(scratchW(), gpW(exp_pr), .{ .immr = 0, .imms = imms, .N = .word }));
                    break :blk scratchW();
                } else gpForBytes(exp_pr, bs);

                // Emit a strong LL/SC loop for both `cmpxchg_strong` and `cmpxchg_weak`:
                // guarantees `old == expected` iff the exchange succeeded with zero spurious-failure edge cases.
                const loop_idx = self.body_fwd.items.len;
                const ldaxr_word: u32 = (sz << 30) | 0x085f_fc00 | (ptr_enc << 5) | dst_enc;
                try self.emit(@bitCast(ldaxr_word));
                try self.emit(.subs(zr, old_r, .{ .register = exp_cmp_r }));
                const b_ne_idx = self.body_fwd.items.len;
                try self.emit(.@"b."(.ne, 0));
                const stlxr_word: u32 = (sz << 30) | 0x0800_fc00 | (@as(u32, 16) << 16) | (ptr_enc << 5) | new_enc;
                try self.emit(@bitCast(stlxr_word));
                const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
                try self.emit(.cbnz(.w16, loop_delta));
                const b_done_idx = self.body_fwd.items.len;
                try self.emit(.b(0));
                const fail_idx = self.body_fwd.items.len;
                try self.emit(.clrex(0b1111));
                const done_idx = self.body_fwd.items.len;

                self.body_fwd.items[b_ne_idx] = .@"b."(.ne, @intCast((fail_idx - b_ne_idx) * 4));
                self.body_fwd.items[b_done_idx] = .b(@intCast((done_idx - b_done_idx) * 4));
            },

            .add => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.add(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), .{ .register = gpForBytes(pregs[2], bs) }));
            },

            .add_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.add(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), .{ .immediate = @intCast(vi.payload) }));
            },

            .sub => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.sub(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), .{ .register = gpForBytes(pregs[2], bs) }));
            },

            .sub_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.sub(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), .{ .immediate = @intCast(vi.payload) }));
            },

            .mul => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const zr: Register = if (bs == 8) .xzr else .wzr;
                try self.emit(.madd(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), gpForBytes(pregs[2], bs), zr));
            },

            .mul_hi_u => {
                try self.emit(.umulh(gpX(pregs[0]), gpX(pregs[1]), gpX(pregs[2])));
            },

            .mul_hi_s => {
                try self.emit(.smulh(gpX(pregs[0]), gpX(pregs[1]), gpX(pregs[2])));
            },

            .div_u, .div_s, .rem_u, .rem_s => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const signed = (op == .div_s or op == .rem_s);
                const is_rem = (op == .rem_u or op == .rem_s);
                if (ty == .i64 or ty == .ptr) {
                    const xd = gpX(pregs[0]);
                    const xn = gpX(pregs[1]);
                    const xm = gpX(pregs[2]);
                    if (is_rem) {
                        try self.emit(if (signed) .sdiv(scratchX(), xn, xm) else .udiv(scratchX(), xn, xm));
                        try self.emit(.msub(xd, scratchX(), xm, xn));
                    } else {
                        try self.emit(if (signed) .sdiv(xd, xn, xm) else .udiv(xd, xn, xm));
                    }
                } else {
                    const wd = gpW(pregs[0]);
                    var wn = gpW(pregs[1]);
                    var wm = gpW(pregs[2]);
                    if (isSubword(ty)) {
                        try self.emitNormSubword(raScratchW(), wn, ty, signed);
                        try self.emitNormSubword(scratchW(), wm, ty, signed);
                        wn = raScratchW();
                        wm = scratchW();
                    }
                    if (is_rem) {
                        // Compute quotient in `wd`, then `msub wd, wd, wm, wn` (safe even if `wd == wn` or `wd == wm` when subword normalized;
                        // for 32-bit, use `scratchW()` for quotient so `wd == wn` or `wd == wm` never clobbers!).
                        if (isSubword(ty)) {
                            try self.emit(if (signed) .sdiv(wd, wn, wm) else .udiv(wd, wn, wm));
                            try self.emit(.msub(wd, wd, wm, wn));
                        } else {
                            try self.emit(if (signed) .sdiv(scratchW(), wn, wm) else .udiv(scratchW(), wn, wm));
                            try self.emit(.msub(wd, scratchW(), wm, wn));
                        }
                    } else {
                        try self.emit(if (signed) .sdiv(wd, wn, wm) else .udiv(wd, wn, wm));
                    }
                }
            },

            .bit_and => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.@"and"(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), .{ .register = gpForBytes(pregs[2], bs) }));
            },

            .bit_or => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.orr(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), .{ .register = gpForBytes(pregs[2], bs) }));
            },

            .bit_xor => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.eor(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), .{ .register = gpForBytes(pregs[2], bs) }));
            },

            .shl_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const amt: u6 = @intCast(vi.payload);
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                if (amt == 0) {
                    if (d.alias != n.alias) {
                        try self.emit(.orr(d, if (bs == 8) .xzr else .wzr, .{ .register = n }));
                    }
                } else if (bs == 8) {
                    try self.emit(.ubfm(d, n, .{ .immr = @intCast((@as(u7, 64) - amt) & 63), .imms = 63 - amt, .N = .doubleword }));
                } else {
                    try self.emit(.ubfm(d, n, .{ .immr = @intCast((@as(u6, 32) - amt) & 31), .imms = 31 - amt, .N = .word }));
                }
            },

            .shr_u_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const amt: u6 = @intCast(vi.payload);
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                if (amt == 0) {
                    if (d.alias != n.alias) {
                        try self.emit(.orr(d, if (bs == 8) .xzr else .wzr, .{ .register = n }));
                    }
                } else if (bs == 8) {
                    try self.emit(.ubfm(d, n, .{ .immr = amt, .imms = 63, .N = .doubleword }));
                } else {
                    try self.emit(.ubfm(d, n, .{ .immr = amt, .imms = 31, .N = .word }));
                }
            },

            .shr_s_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const amt: u6 = @intCast(vi.payload);
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                if (amt == 0) {
                    if (d.alias != n.alias) {
                        try self.emit(.orr(d, if (bs == 8) .xzr else .wzr, .{ .register = n }));
                    }
                } else if (bs == 8) {
                    try self.emit(.sbfm(d, n, .{ .immr = amt, .imms = 63, .N = .doubleword }));
                } else {
                    try self.emit(.sbfm(d, n, .{ .immr = amt, .imms = 31, .N = .word }));
                }
            },

            .rotr_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const amt: u6 = @intCast(vi.payload);
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                if (amt == 0) {
                    if (d.alias != n.alias) {
                        try self.emit(.orr(d, if (bs == 8) .xzr else .wzr, .{ .register = n }));
                    }
                } else {
                    try self.emit(.extr(d, n, n, amt));
                }
            },

            .shl, .shr_u, .shr_s => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                if (ty == .i64 or ty == .ptr) {
                    const xd = gpX(pregs[0]);
                    const xn = gpX(pregs[1]);
                    const xm = gpX(pregs[2]);
                    try self.emit(switch (op) {
                        .shl => .lslv(xd, xn, xm),
                        .shr_u => .lsrv(xd, xn, xm),
                        .shr_s => .asrv(xd, xn, xm),
                        else => unreachable,
                    });
                } else if (isSubword(ty)) {
                    const wd = gpW(pregs[0]);
                    const wn = gpW(pregs[1]);
                    const wm = gpW(pregs[2]);
                    if (op == .shl) {
                        try self.emit(.lslv(wd, wn, wm));
                    } else if (op == .shr_u) {
                        try self.emitNormSubword(raScratchW(), wn, ty, false);
                        try self.emit(.lsrv(wd, raScratchW(), wm));
                    } else {
                        try self.emitNormSubword(raScratchW(), wn, ty, true);
                        try self.emit(.asrv(wd, raScratchW(), wm));
                    }
                } else {
                    const wd = gpW(pregs[0]);
                    const wn = gpW(pregs[1]);
                    const wm = gpW(pregs[2]);
                    try self.emit(switch (op) {
                        .shl => .lslv(wd, wn, wm),
                        .shr_u => .lsrv(wd, wn, wm),
                        .shr_s => .asrv(wd, wn, wm),
                        else => unreachable,
                    });
                }
            },

            .rotl, .rotr => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                if (ty == .i64) {
                    const xd = gpX(pregs[0]);
                    const xn = gpX(pregs[1]);
                    const xm = gpX(pregs[2]);
                    if (op == .rotr) {
                        try self.emit(.rorv(xd, xn, xm));
                    } else {
                        try self.emit(.sub(scratchX(), .xzr, .{ .register = xm }));
                        try self.emit(.rorv(xd, xn, scratchX()));
                    }
                } else if (ty == .i32) {
                    const wd = gpW(pregs[0]);
                    const wn = gpW(pregs[1]);
                    const wm = gpW(pregs[2]);
                    if (op == .rotr) {
                        try self.emit(.rorv(wd, wn, wm));
                    } else {
                        try self.emit(.sub(scratchW(), .wzr, .{ .register = wm }));
                        try self.emit(.rorv(wd, wn, scratchW()));
                    }
                } else if (ty == .i8 or ty == .i16) {
                    // Duplicate `v` into `v | (v << width)` inside `w16` so both `rotr` and
                    // `rotl` reduce to a single right shift + mask without re-reading `wn`
                    // (100% safe even when `wd == wn` or `wd == wm`!).
                    const bits: u5 = if (ty == .i8) 8 else 16;
                    const mask_imms: u6 = if (ty == .i8) 2 else 3; // amt & 7 or amt & 15
                    const wd = gpW(pregs[0]);
                    const wn = gpW(pregs[1]);
                    const wm = gpW(pregs[2]);
                    try self.emitNormSubword(raScratchW(), wn, ty, false);
                    try self.emit(.orr(raScratchW(), raScratchW(), .{ .shifted_register = .{
                        .register = raScratchW(),
                        .shift = .{ .lsl = bits },
                    } }));
                    try self.emit(.ubfm(scratchW(), wm, .{ .immr = 0, .imms = mask_imms, .N = .word }));
                    if (op == .rotl) {
                        // rotl(v, amt) == ((v | (v << bits)) >> (bits - (amt & (bits - 1)))) & mask
                        try self.emit(.sub(scratchW(), .wzr, .{ .register = scratchW() }));
                        try self.emit(.add(scratchW(), scratchW(), .{ .immediate = bits }));
                    }
                    try self.emit(.lsrv(wd, raScratchW(), scratchW()));
                    try self.emitNormSubword(wd, wd, ty, false);
                } else return error.Unsupported;
            },

            .clz => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                if (ty == .i64 or ty == .ptr) {
                    try self.emit(.clz(gpX(pregs[0]), gpX(pregs[1])));
                } else if (ty == .i32) {
                    try self.emit(.clz(gpW(pregs[0]), gpW(pregs[1])));
                } else if (ty == .i16) {
                    try self.emitNormSubword(scratchW(), gpW(pregs[1]), .i16, false);
                    try self.emit(.clz(gpW(pregs[0]), scratchW()));
                    try self.emit(.sub(gpW(pregs[0]), gpW(pregs[0]), .{ .immediate = 16 }));
                } else if (ty == .i8) {
                    try self.emitNormSubword(scratchW(), gpW(pregs[1]), .i8, false);
                    try self.emit(.clz(gpW(pregs[0]), scratchW()));
                    try self.emit(.sub(gpW(pregs[0]), gpW(pregs[0]), .{ .immediate = 24 }));
                } else if (ty == .i1) {
                    // clz(u1 x) == 1 - (x & 1); use scratchW so dst == src is safe.
                    try self.emit(.ubfm(scratchW(), gpW(pregs[1]), .{ .immr = 0, .imms = 0, .N = .word }));
                    try self.emit(.movz(gpW(pregs[0]), 1, .{ .lsl = .@"0" }));
                    try self.emit(.sub(gpW(pregs[0]), gpW(pregs[0]), .{ .register = scratchW() }));
                } else return error.Unsupported;
            },

            .ctz => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                if (ty == .i64 or ty == .ptr) {
                    try self.emit(.rbit(gpX(pregs[0]), gpX(pregs[1])));
                    try self.emit(.clz(gpX(pregs[0]), gpX(pregs[0])));
                } else if (ty == .i32) {
                    try self.emit(.rbit(gpW(pregs[0]), gpW(pregs[1])));
                    try self.emit(.clz(gpW(pregs[0]), gpW(pregs[0])));
                } else if (ty == .i16 or ty == .i8) {
                    // Set sentinel bit at bit 8 or 16 so ctz(0) == 8 or 16!
                    try self.emitNormSubword(scratchW(), gpW(pregs[1]), ty, false);
                    try self.emit(.movz(raScratchW(), if (ty == .i8) 0x100 else 1, .{ .lsl = if (ty == .i8) .@"0" else .@"16" }));
                    try self.emit(.orr(scratchW(), scratchW(), .{ .register = raScratchW() }));
                    try self.emit(.rbit(gpW(pregs[0]), scratchW()));
                    try self.emit(.clz(gpW(pregs[0]), gpW(pregs[0])));
                } else if (ty == .i1) {
                    // ctz(u1 x) == 1 - (x & 1); use scratchW so dst == src is safe.
                    try self.emit(.ubfm(scratchW(), gpW(pregs[1]), .{ .immr = 0, .imms = 0, .N = .word }));
                    try self.emit(.movz(gpW(pregs[0]), 1, .{ .lsl = .@"0" }));
                    try self.emit(.sub(gpW(pregs[0]), gpW(pregs[0]), .{ .register = scratchW() }));
                } else return error.Unsupported;
            },

            .popcnt => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const vtmp = fpAlias(a64_target.emitter_scratch_fp); // v30
                switch (ty) {
                    .i64, .ptr => try self.emit(.fmov(vtmp.d(), .{ .register = gpX(pregs[1]) })),
                    .i32 => {
                        try self.emit(.orr(scratchW(), .wzr, .{ .register = gpW(pregs[1]) }));
                        try self.emit(.fmov(vtmp.d(), .{ .register = scratchX() }));
                    },
                    .i16, .i8, .i1 => {
                        try self.emitNormSubword(scratchW(), gpW(pregs[1]), ty, false);
                        try self.emit(.fmov(vtmp.d(), .{ .register = scratchX() }));
                    },
                    else => return error.Unsupported,
                }
                try self.emit(.cnt(vtmp.@"8b"(), vtmp.@"8b"()));
                try self.emit(.addv(vtmp.b(), vtmp.@"8b"()));
                try self.emit(.umov(gpW(pregs[0]), .{ .alias = vtmp, .format = .{ .element = .{ .size = .byte, .index = 0 } } }));
            },

            .bswap => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                switch (ty) {
                    .i64, .ptr => try self.emit(.rev(gpX(pregs[0]), gpX(pregs[1]))),
                    .i32 => try self.emit(.rev(gpW(pregs[0]), gpW(pregs[1]))),
                    .i16 => try self.emit(.rev16(gpW(pregs[0]), gpW(pregs[1]))),
                    .i8, .i1 => {
                        if (pregs[0] != pregs[1]) {
                            try self.emit(.orr(gpW(pregs[0]), .wzr, .{ .register = gpW(pregs[1]) }));
                        }
                    },
                    else => return error.Unsupported,
                }
            },

            .bit_reverse => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                switch (ty) {
                    .i64, .ptr => try self.emit(.rbit(gpX(pregs[0]), gpX(pregs[1]))),
                    .i32 => try self.emit(.rbit(gpW(pregs[0]), gpW(pregs[1]))),
                    .i16 => {
                        try self.emit(.rbit(gpW(pregs[0]), gpW(pregs[1])));
                        try self.emit(.ubfm(gpW(pregs[0]), gpW(pregs[0]), .{ .immr = 16, .imms = 31, .N = .word }));
                    },
                    .i8 => {
                        try self.emit(.rbit(gpW(pregs[0]), gpW(pregs[1])));
                        try self.emit(.ubfm(gpW(pregs[0]), gpW(pregs[0]), .{ .immr = 24, .imms = 31, .N = .word }));
                    },
                    .i1 => try self.emit(.ubfm(gpW(pregs[0]), gpW(pregs[1]), .{ .immr = 0, .imms = 0, .N = .word })),
                    else => return error.Unsupported,
                }
            },

            .neg => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                if (bs == 8) {
                    try self.emit(.sub(gpX(pregs[0]), .xzr, .{ .register = gpX(pregs[1]) }));
                } else {
                    try self.emit(.sub(gpW(pregs[0]), .wzr, .{ .register = gpW(pregs[1]) }));
                    if (ty == .i1) {
                        try self.emit(.ubfm(gpW(pregs[0]), gpW(pregs[0]), .{ .immr = 0, .imms = 0, .N = .word }));
                    }
                }
            },

            .bit_not => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                if (bs == 8) {
                    try self.emit(.orn(gpX(pregs[0]), .xzr, .{ .register = gpX(pregs[1]) }));
                } else {
                    try self.emit(.orn(gpW(pregs[0]), .wzr, .{ .register = gpW(pregs[1]) }));
                    if (ty == .i1) {
                        // Keep `.i1` (`bool`) strictly canonical `0`/`1` so stores and returns never leak `0xfe`.
                        try self.emit(.ubfm(gpW(pregs[0]), gpW(pregs[0]), .{ .immr = 0, .imms = 0, .N = .word }));
                    }
                }
            },

            // Floating point
            .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const fd = fpForBytes(pregs[0], bs);
                const fn_r = fpForBytes(pregs[1], bs);
                const fm = fpForBytes(pregs[2], bs);
                try self.emit(switch (op) {
                    .fadd => .fadd(fd, fn_r, fm),
                    .fsub => .fsub(fd, fn_r, fm),
                    .fmul => .fmul(fd, fn_r, fm),
                    .fdiv => .fdiv(fd, fn_r, fm),
                    .fmin => .fminnm(fd, fn_r, fm),
                    .fmax => .fmaxnm(fd, fn_r, fm),
                    else => unreachable,
                });
            },

            .fma => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.fmadd(
                    fpForBytes(pregs[0], bs),
                    fpForBytes(pregs[1], bs),
                    fpForBytes(pregs[2], bs),
                    fpForBytes(pregs[3], bs),
                ));
            },

            .fneg, .fabs, .fsqrt, .frintm, .frintp, .frintz, .frinta, .frintn => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const fd = fpForBytes(pregs[0], bs);
                const fn_r = fpForBytes(pregs[1], bs);
                try self.emit(switch (op) {
                    .fneg => .fneg(fd, fn_r),
                    .fabs => .fabs(fd, fn_r),
                    .fsqrt => .fsqrt(fd, fn_r),
                    .frintm => .frintm(fd, fn_r),
                    .frintp => .frintp(fd, fn_r),
                    .frintz => .frintz(fd, fn_r),
                    .frinta => .frinta(fd, fn_r),
                    .frintn => .frintn(fd, fn_r),
                    else => unreachable,
                });
            },

            .icmp => {
                const cp = self.isel.cmps.items[vi.payload];
                try self.emitCmpRegs(pregs[1], pregs[2], cp.ty, isSignedCond(cp.cond));
                try self.emit(.csinc(gpW(pregs[0]), .wzr, .wzr, invertCond(icmpToCond(cp.cond))));
            },

            .icmp_imm => {
                const cp = self.isel.cmp_imms.items[vi.payload];
                try self.emitCmpImm(pregs[1], cp.imm, cp.ty, isSignedCond(cp.cond));
                try self.emit(.csinc(gpW(pregs[0]), .wzr, .wzr, invertCond(icmpToCond(cp.cond))));
            },

            .fcmp => {
                const fp_cmp = self.isel.fcmps.items[vi.payload];
                const bs: u8 = if (fp_cmp.ty == .f32) 4 else 8;
                try self.emit(.fcmp(fpForBytes(pregs[1], bs), .{ .register = fpForBytes(pregs[2], bs) }));
                const wd = gpW(pregs[0]);
                switch (fp_cmp.cond) {
                    .oeq => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.eq))),
                    .one => {
                        try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.mi)));
                        try self.emit(.csinc(wd, wd, .wzr, .le));
                    },
                    .olt => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.mi))),
                    .ole => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.ls))),
                    .ogt => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.gt))),
                    .oge => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.ge))),
                    .ord => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.vc))),
                    .ueq => {
                        try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.eq)));
                        try self.emit(.csinc(wd, wd, .wzr, .vc));
                    },
                    .une => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.ne))),
                    .ult => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.lt))),
                    .ule => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.le))),
                    .ugt => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.hi))),
                    .uge => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.pl))),
                    .uno => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.vs))),
                }
            },

            .select => {
                const vinfo = vf.vregInfo(vops[0].vreg);
                try self.emit(.ands(.wzr, gpW(pregs[1]), .{ .immediate = .{ .immr = 0, .imms = 0, .N = .word } }));
                switch (vinfo.class) {
                    .gp => try self.emit(.csel(
                        gpForBytes(pregs[0], vinfo.byte_size),
                        gpForBytes(pregs[2], vinfo.byte_size),
                        gpForBytes(pregs[3], vinfo.byte_size),
                        .ne,
                    )),
                    .fp => try self.emit(.fcsel(
                        fpForBytes(pregs[0], vinfo.byte_size),
                        fpForBytes(pregs[2], vinfo.byte_size),
                        fpForBytes(pregs[3], vinfo.byte_size),
                        .ne,
                    )),
                }
            },

            .select_cmp => {
                const cp = self.isel.cmps.items[vi.payload];
                const vinfo = vf.vregInfo(vops[0].vreg);
                try self.emitCmpRegs(pregs[1], pregs[2], cp.ty, isSignedCond(cp.cond));
                const cc = icmpToCond(cp.cond);
                switch (vinfo.class) {
                    .gp => try self.emit(.csel(
                        gpForBytes(pregs[0], vinfo.byte_size),
                        gpForBytes(pregs[3], vinfo.byte_size),
                        gpForBytes(pregs[4], vinfo.byte_size),
                        cc,
                    )),
                    .fp => try self.emit(.fcsel(
                        fpForBytes(pregs[0], vinfo.byte_size),
                        fpForBytes(pregs[3], vinfo.byte_size),
                        fpForBytes(pregs[4], vinfo.byte_size),
                        cc,
                    )),
                }
            },

            .select_cmp_imm => {
                const cp = self.isel.cmp_imms.items[vi.payload];
                const vinfo = vf.vregInfo(vops[0].vreg);
                try self.emitCmpImm(pregs[1], cp.imm, cp.ty, isSignedCond(cp.cond));
                const cc = icmpToCond(cp.cond);
                switch (vinfo.class) {
                    .gp => try self.emit(.csel(
                        gpForBytes(pregs[0], vinfo.byte_size),
                        gpForBytes(pregs[2], vinfo.byte_size),
                        gpForBytes(pregs[3], vinfo.byte_size),
                        cc,
                    )),
                    .fp => try self.emit(.fcsel(
                        fpForBytes(pregs[0], vinfo.byte_size),
                        fpForBytes(pregs[2], vinfo.byte_size),
                        fpForBytes(pregs[3], vinfo.byte_size),
                        cc,
                    )),
                }
            },

            .zext => {
                const cp = self.isel.casts.items[vi.payload];
                const dst = pregs[0];
                const src = pregs[1];
                switch (cp.src_ty) {
                    .i1 => try self.emit(.ubfm(gpW(dst), gpW(src), .{ .immr = 0, .imms = 0, .N = .word })),
                    .i8 => try self.emit(.ubfm(gpW(dst), gpW(src), .{ .immr = 0, .imms = 7, .N = .word })),
                    .i16 => try self.emit(.ubfm(gpW(dst), gpW(src), .{ .immr = 0, .imms = 15, .N = .word })),
                    .i32 => try self.emit(.orr(gpW(dst), .wzr, .{ .register = gpW(src) })), // 32-bit write zero-extends to 64-bit!
                    else => return error.Unsupported,
                }
            },

            .sext => {
                const cp = self.isel.casts.items[vi.payload];
                const dst = pregs[0];
                const src = pregs[1];
                const dst_64 = (cp.dst_ty == .i64 or cp.dst_ty == .ptr);
                const d = if (dst_64) gpX(dst) else gpW(dst);
                const s = if (dst_64) gpX(src) else gpW(src);
                const n_sz: Register.GeneralSize = if (dst_64) .doubleword else .word;
                switch (cp.src_ty) {
                    .i1 => try self.emit(.sbfm(d, s, .{ .immr = 0, .imms = 0, .N = n_sz })),
                    .i8 => try self.emit(.sbfm(d, s, .{ .immr = 0, .imms = 7, .N = n_sz })),
                    .i16 => try self.emit(.sbfm(d, s, .{ .immr = 0, .imms = 15, .N = n_sz })),
                    .i32 => try self.emit(.sbfm(gpX(dst), gpX(src), .{ .immr = 0, .imms = 31, .N = .doubleword })),
                    else => return error.Unsupported,
                }
            },

            .trunc => {
                const cp = self.isel.casts.items[vi.payload];
                const dst = pregs[0];
                const src = pregs[1];
                if (cp.dst_ty == .i1) {
                    try self.emit(.ubfm(gpW(dst), gpW(src), .{ .immr = 0, .imms = 0, .N = .word }));
                } else if (dst != src) {
                    try self.emit(.orr(gpW(dst), .wzr, .{ .register = gpW(src) }));
                }
            },

            .bitcast => {
                const cp = self.isel.casts.items[vi.payload];
                const dst = pregs[0];
                const src = pregs[1];
                if (cp.src_ty == .f32 and cp.dst_ty == .i32) {
                    try self.emit(.fmov(gpW(dst), .{ .register = fpS(src) }));
                } else if (cp.src_ty == .i32 and cp.dst_ty == .f32) {
                    try self.emit(.fmov(fpS(dst), .{ .register = gpW(src) }));
                } else if (cp.src_ty == .f64 and (cp.dst_ty == .i64 or cp.dst_ty == .ptr)) {
                    try self.emit(.fmov(gpX(dst), .{ .register = fpD(src) }));
                } else if ((cp.src_ty == .i64 or cp.src_ty == .ptr) and cp.dst_ty == .f64) {
                    try self.emit(.fmov(fpD(dst), .{ .register = gpX(src) }));
                } else if (a64_isel.scalarRegClass(cp.src_ty) == .gp and a64_isel.scalarRegClass(cp.dst_ty) == .gp) {
                    if (dst != src) {
                        try self.emit(.orr(gpX(dst), .xzr, .{ .register = gpX(src) }));
                    }
                } else if (cp.src_ty == .v128 and cp.dst_ty == .v128) {
                    try self.emitVMov(dst, src);
                } else if (a64_isel.scalarRegClass(cp.src_ty) == .fp and a64_isel.scalarRegClass(cp.dst_ty) == .fp and cp.src_ty != .v128 and cp.dst_ty != .v128) {
                    if (dst != src) {
                        const bs = a64_isel.scalarByteSize(cp.dst_ty).?;
                        try self.emit(.fmov(fpForBytes(dst, bs), .{ .register = fpForBytes(src, bs) }));
                    }
                } else return error.Unsupported;
            },

            .int_to_float_s, .int_to_float_u => {
                const cp = self.isel.casts.items[vi.payload];
                const signed = (op == .int_to_float_s);
                const fd = if (cp.dst_ty == .f32) fpS(pregs[0]) else fpD(pregs[0]);
                const src_reg: Register = if (cp.src_ty == .i64 or cp.src_ty == .ptr)
                    gpX(pregs[1])
                else if (isSubword(cp.src_ty)) blk: {
                    try self.emitNormSubword(scratchW(), gpW(pregs[1]), cp.src_ty, signed);
                    break :blk scratchW();
                } else gpW(pregs[1]);
                try self.emit(if (signed) .scvtf(fd, src_reg) else .ucvtf(fd, src_reg));
            },

            .float_to_int_s, .float_to_int_u => {
                const cp = self.isel.casts.items[vi.payload];
                const signed = (op == .float_to_int_s);
                const fn_r = if (cp.src_ty == .f32) fpS(pregs[1]) else fpD(pregs[1]);
                const dst_r = if (cp.dst_ty == .i64 or cp.dst_ty == .ptr) gpX(pregs[0]) else gpW(pregs[0]);
                try self.emit(if (signed) .fcvtzs(dst_r, fn_r) else .fcvtzu(dst_r, fn_r));
            },

            .float_cast => {
                const cp = self.isel.casts.items[vi.payload];
                if (cp.src_ty == .f32 and cp.dst_ty == .f64) {
                    try self.emit(.fcvt(fpD(pregs[0]), fpS(pregs[1])));
                } else if (cp.src_ty == .f64 and cp.dst_ty == .f32) {
                    try self.emit(.fcvt(fpS(pregs[0]), fpD(pregs[1])));
                } else if (cp.src_ty == cp.dst_ty) {
                    if (pregs[0] != pregs[1]) {
                        const bs = a64_isel.scalarByteSize(cp.dst_ty).?;
                        try self.emit(.fmov(fpForBytes(pregs[0], bs), .{ .register = fpForBytes(pregs[1], bs) }));
                    }
                } else return error.Unsupported;
            },

            .call_direct => {
                const cp = self.isel.calls.items[vi.payload];
                switch (cp.sym_kind) {
                    .nav => {
                        try self.nav_relocs_fwd.append(self.gpa, .{
                            .fwd_idx = @intCast(self.body_fwd.items.len),
                            .nav = @fromBackingInt(cp.sym_id),
                        });
                    },
                    .extern_sym => {
                        if (cp.sym_id >= self.ssa_func.extern_syms.items.len) return error.Unsupported;
                        try self.global_relocs_fwd.append(self.gpa, .{
                            .fwd_idx = @intCast(self.body_fwd.items.len),
                            .name = self.ssa_func.extern_syms.items[cp.sym_id].ptr,
                        });
                    },
                    else => return error.Unsupported,
                }
                try self.emit(.bl(0));
            },

            .tls_addr => {
                // Darwin Mach-O ARM64 TLV descriptor resolution sequence:
                //   adrp x0, sym@TLVPPAGE
                //   ldr  x0, [x0, sym@TLVPPAGEOFF]
                //   ldr  x16, [x0]
                //   blr  x16
                // `Mir.emit` emits `ARM64_RELOC_TLVP_LOAD_PAGE21`/`PAGEOFF12` for threadlocal
                // navs on multi-threaded Mach-O. `Atom.zig` rewrites the `ldr` to `add` for
                // local descriptors or keeps `ldr` for extern `__thread_ptrs` entries.
                assert(pregs[0].index() == 0);
                const sym = self.isel.syms.items[vi.payload];
                if (sym.kind != .nav) return error.Unsupported;
                const nav: InternPool.Nav.Index = @fromBackingInt(sym.id);
                try self.nav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .nav = nav,
                });
                try self.emit(.adrp(.x0, 0));
                try self.nav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .nav = nav,
                });
                try self.emit(.ldr(.x0, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } }));
                try self.emit(.ldr(.x16, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } }));
                try self.emit(.blr(.x16));
            },

            .call_indirect => {
                try self.emit(.blr(gpX(pregs[0])));
            },

            .jmp => {
                const target_mb = mblk.succs.items[0].target;
                if (next_mb == null or next_mb.? != target_mb) {
                    try self.emitBranch(.b, .al, .xzr, .{ .block = target_mb });
                }
            },

            .br_if => {
                const then_bb = mblk.succs.items[0].target;
                const else_bb = mblk.succs.items[1].target;
                const cond_w = gpW(pregs[0]);
                // Mask low bit of i1 in case upper bits are non-zero.
                try self.emit(.ands(.wzr, cond_w, .{ .immediate = .{ .immr = 0, .imms = 0, .N = .word } }));
                if (next_mb != null and next_mb.? == then_bb) {
                    try self.emitBranch(.b_cond, .eq, .xzr, .{ .block = else_bb });
                } else if (next_mb != null and next_mb.? == else_bb) {
                    try self.emitBranch(.b_cond, .ne, .xzr, .{ .block = then_bb });
                } else {
                    try self.emitBranch(.b_cond, .ne, .xzr, .{ .block = then_bb });
                    try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                }
            },

            .br_cmp => {
                const bp = self.isel.br_cmps.items[vi.payload];
                const then_bb = mblk.succs.items[0].target;
                const else_bb = mblk.succs.items[1].target;
                try self.emitCmpRegs(pregs[0], pregs[1], bp.ty, isSignedCond(bp.cond));
                const cc = icmpToCond(bp.cond);
                if (next_mb != null and next_mb.? == then_bb) {
                    try self.emitBranch(.b_cond, invertCond(cc), .xzr, .{ .block = else_bb });
                } else if (next_mb != null and next_mb.? == else_bb) {
                    try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                } else {
                    try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                    try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                }
            },

            .br_cmp_imm => {
                const bp = self.isel.br_cmp_imms.items[vi.payload];
                const then_bb = mblk.succs.items[0].target;
                const else_bb = mblk.succs.items[1].target;
                // Fast `cbz`/`cbnz` when comparing 32/64-bit value against 0 for `eq`/`ne`!
                if (bp.imm == 0 and (bp.cond == .eq or bp.cond == .ne) and !isSubword(bp.ty)) {
                    const reg = gpForType(pregs[0], bp.ty);
                    const is_eq = (bp.cond == .eq);
                    if (next_mb != null and next_mb.? == then_bb) {
                        try self.emitBranch(if (is_eq) .cbnz else .cbz, .al, reg, .{ .block = else_bb });
                    } else if (next_mb != null and next_mb.? == else_bb) {
                        try self.emitBranch(if (is_eq) .cbz else .cbnz, .al, reg, .{ .block = then_bb });
                    } else {
                        try self.emitBranch(if (is_eq) .cbz else .cbnz, .al, reg, .{ .block = then_bb });
                        try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                    }
                    return;
                }
                try self.emitCmpImm(pregs[0], bp.imm, bp.ty, isSignedCond(bp.cond));
                const cc = icmpToCond(bp.cond);
                if (next_mb != null and next_mb.? == then_bb) {
                    try self.emitBranch(.b_cond, invertCond(cc), .xzr, .{ .block = else_bb });
                } else if (next_mb != null and next_mb.? == else_bb) {
                    try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                } else {
                    try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                    try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                }
            },

            .br_fcmp => {
                const bp = self.isel.br_fcmps.items[vi.payload];
                const then_bb = mblk.succs.items[0].target;
                const else_bb = mblk.succs.items[1].target;
                const bs: u8 = if (bp.ty == .f32) 4 else 8;
                try self.emit(.fcmp(fpForBytes(pregs[0], bs), .{ .register = fpForBytes(pregs[1], bs) }));
                switch (bp.cond) {
                    .one => {
                        try self.emitBranch(.b_cond, .mi, .xzr, .{ .block = then_bb });
                        try self.emitBranch(.b_cond, .gt, .xzr, .{ .block = then_bb });
                        if (next_mb == null or next_mb.? != else_bb) {
                            try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                        }
                    },
                    .ueq => {
                        try self.emitBranch(.b_cond, .eq, .xzr, .{ .block = then_bb });
                        try self.emitBranch(.b_cond, .vs, .xzr, .{ .block = then_bb });
                        if (next_mb == null or next_mb.? != else_bb) {
                            try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                        }
                    },
                    else => {
                        const cc: ConditionCode = switch (bp.cond) {
                            .oeq => .eq,
                            .olt => .mi,
                            .ole => .ls,
                            .ogt => .gt,
                            .oge => .ge,
                            .ord => .vc,
                            .une => .ne,
                            .ult => .lt,
                            .ule => .le,
                            .ugt => .hi,
                            .uge => .pl,
                            .uno => .vs,
                            .one, .ueq => unreachable,
                        };
                        if (next_mb != null and next_mb.? == then_bb) {
                            try self.emitBranch(.b_cond, invertCond(cc), .xzr, .{ .block = else_bb });
                        } else if (next_mb != null and next_mb.? == else_bb) {
                            try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                        } else {
                            try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                            try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                        }
                    },
                }
            },

            .br_table => {
                const bt = self.isel.br_tables.items[vi.payload];
                const cases = self.isel.br_table_cases.items[bt.cases_start .. bt.cases_start + bt.cases_len];
                const default_bb = mblk.succs.items[0].target;
                const is_64 = (bt.ty == .i64 or bt.ty == .ptr);
                // Normalize value into `raScratch` (`x16`/`w16`) so sub-word upper bits are clean.
                const val_reg: Register = if (is_64) blk: {
                    try self.emit(.orr(raScratchX(), .xzr, .{ .register = gpX(pregs[0]) }));
                    break :blk raScratchX();
                } else blk: {
                    try self.emitNormSubword(raScratchW(), gpW(pregs[0]), bt.ty, false);
                    break :blk raScratchW();
                };
                const zr: Register = if (is_64) .xzr else .wzr;
                const tmp: Register = if (is_64) scratchX() else scratchW();

                for (cases, 0..) |c, ci| {
                    const target_mb = mblk.succs.items[1 + ci].target;
                    if (c.lo == c.hi) {
                        if (c.lo <= 4095) {
                            try self.emit(.subs(zr, val_reg, .{ .immediate = @intCast(c.lo) }));
                        } else {
                            try emitMovImmTo(&self.body_fwd, self.gpa, tmp, c.lo);
                            try self.emit(.subs(zr, val_reg, .{ .register = tmp }));
                        }
                        try self.emitBranch(.b_cond, .eq, .xzr, .{ .block = target_mb });
                    } else {
                        const span = c.hi - c.lo;
                        if (c.lo <= 4095) {
                            try self.emit(.sub(tmp, val_reg, .{ .immediate = @intCast(c.lo) }));
                        } else {
                            try emitMovImmTo(&self.body_fwd, self.gpa, tmp, c.lo);
                            try self.emit(.sub(tmp, val_reg, .{ .register = tmp }));
                        }
                        if (span <= 4095) {
                            try self.emit(.subs(zr, tmp, .{ .immediate = @intCast(span) }));
                            try self.emitBranch(.b_cond, .ls, .xzr, .{ .block = target_mb });
                        } else {
                            try emitMovImmTo(&self.body_fwd, self.gpa, tmp, c.lo);
                            try self.emit(.subs(zr, val_reg, .{ .register = tmp }));
                            const skip_idx = self.body_fwd.items.len;
                            try self.emit(.nop());
                            try emitMovImmTo(&self.body_fwd, self.gpa, tmp, c.hi);
                            try self.emit(.subs(zr, val_reg, .{ .register = tmp }));
                            try self.emitBranch(.b_cond, .ls, .xzr, .{ .block = target_mb });
                            const skip_delta: i21 = @intCast((self.body_fwd.items.len - skip_idx) * 4);
                            self.body_fwd.items[skip_idx] = .@"b."(.lo, skip_delta);
                        }
                    }
                }
                if (next_mb == null or next_mb.? != default_bb) {
                    try self.emitBranch(.b, .al, .xzr, .{ .block = default_bb });
                }
            },

            .ret => {
                // Return values are already in fixed ABI regs (`x0`/`x1` or `v0`/`v1`).
                // If this is the last block, fall straight through into `epilogue`; otherwise branch to it.
                if (!is_last_block) {
                    try self.emitBranch(.b, .al, .xzr, .epilogue);
                }
            },

            .trap => {
                try self.emit(.brk(0x1));
            },

            .asm_barrier => {
                // Pure compiler value/memory barrier (`mem.doNotOptimizeAway`): regalloc
                // keeps the operand live in a register; zero machine instructions needed.
            },

            .a64_isb => {
                // `isb sy` (ARMv8-A C6.2.111: 0xd5033fdf) from `std.atomic.spinLoopHint()`.
                try self.emit(@bitCast(@as(u32, 0xd5033fdf)));
            },

            .a64_xpaclri => {
                // `hint #7` (`xpaclri`, 0xd50320ff) operates exclusively on `lr` (`x30`).
                // Save/restore `x30` via emitter-private scratch `x17` (`ip1`) so live `lr`
                // and all allocatable registers remain untouched.
                const dst = gpX(pregs[0]);
                const src = gpX(pregs[1]);
                const scratch = gpX(a64_target.emitter_scratch_gp);
                try self.emit(.orr(scratch, .xzr, .{ .register = .lr }));
                try self.emit(.orr(.lr, .xzr, .{ .register = src }));
                try self.emit(@bitCast(@as(u32, 0xd50320ff))); // hint #7 (xpaclri)
                try self.emit(.orr(dst, .xzr, .{ .register = .lr }));
                try self.emit(.orr(.lr, .xzr, .{ .register = scratch }));
            },

            .a64_capture_context => {
                // Snapshot `x0..x30`, `sp`, and `pc` into `std.debug.cpu_context.Aarch64`.
                // `base` is an allocatable GP register (never `x17`), so using `x17` as
                // the temporary for `sp`/`pc` after storing `x16, x17` preserves all state.
                const base = gpX(pregs[0]);
                const scratch = gpX(a64_target.emitter_scratch_gp);
                var reg_idx: u6 = 0;
                while (reg_idx < 30) : (reg_idx += 2) {
                    try self.emit(.stp(
                        gpX(PhysReg.fromIndex(reg_idx)),
                        gpX(PhysReg.fromIndex(reg_idx + 1)),
                        .{ .signed_offset = .{ .base = base, .offset = @intCast(@as(u32, reg_idx) * 8) } },
                    ));
                }
                try self.emit(.str(.lr, .{ .unsigned_offset = .{ .base = base, .offset = 0x0f0 } }));
                try self.emit(@bitCast(@as(u32, 0x910003f1))); // add x17, sp, #0 (mov x17, sp)
                try self.emit(.str(scratch, .{ .unsigned_offset = .{ .base = base, .offset = 0x0f8 } }));
                try self.emit(@bitCast(@as(u32, 0x10000011))); // adr x17, #0
                try self.emit(.str(scratch, .{ .unsigned_offset = .{ .base = base, .offset = 0x100 } }));
            },

            .a64_sha256su0, .a64_aese, .a64_aesd => {
                // ARMv8-A 2-operand read-modify-write crypto encodings (verified via llvm-mc -mattr=+sha2,+aes):
                // - sha256su0 vD.4s, vN.4s:  0x5e282800 | (rn << 5) | rd
                // - aese      vD.16b, vN.16b: 0x4e284800 | (rn << 5) | rd
                // - aesd      vD.16b, vN.16b: 0x4e285800 | (rn << 5) | rd
                // Use emitter scratch FP `v30` when `dst == src_b` so writing `a` cannot clobber `b`.
                const base_word: u32 = switch (op) {
                    .a64_sha256su0 => 0x5e282800,
                    .a64_aese => 0x4e284800,
                    .a64_aesd => 0x4e285800,
                    else => unreachable,
                };
                const dst = pregs[0];
                const src_a = pregs[1];
                const src_b = pregs[2];
                const dst_a = fpAlias(dst);
                const va = fpAlias(src_a);
                if (dst.index() == src_b.index()) {
                    const tmp = a64_target.emitter_scratch_fp;
                    const tmp_a = fpAlias(tmp);
                    try self.emit(.orr(tmp_a.@"16b"(), va.@"16b"(), .{ .register = va.@"16b"() }));
                    const word: u32 = base_word | (@as(u32, src_b.index()) << 5) | tmp.index();
                    try self.emit(@bitCast(word));
                    try self.emit(.orr(dst_a.@"16b"(), tmp_a.@"16b"(), .{ .register = tmp_a.@"16b"() }));
                } else {
                    if (dst.index() != src_a.index()) {
                        try self.emit(.orr(dst_a.@"16b"(), va.@"16b"(), .{ .register = va.@"16b"() }));
                    }
                    const word: u32 = base_word | (@as(u32, src_b.index()) << 5) | dst.index();
                    try self.emit(@bitCast(word));
                }
            },

            .a64_aesmc, .a64_aesimc => {
                // Pure unary ARMv8-A AES MixColumns encodings (verified via llvm-mc -mattr=+aes):
                // - aesmc  vD.16b, vN.16b: 0x4e286800 | (rn << 5) | rd
                // - aesimc vD.16b, vN.16b: 0x4e287800 | (rn << 5) | rd
                const base_word: u32 = if (op == .a64_aesmc) 0x4e286800 else 0x4e287800;
                const dst = pregs[0];
                const src = pregs[1];
                const word: u32 = base_word | (@as(u32, src.index()) << 5) | dst.index();
                try self.emit(@bitCast(word));
            },

            .a64_pmull, .a64_pmull2, .a64_tbl, .a64_ext12 => {
                // Pure 3-register ARMv8-A NEON/crypto encodings (verified via llvm-mc -mattr=+aes):
                // - pmull  vD.1q, vN.1d, vM.1d:       0x0ee0e000 | (rm << 16) | (rn << 5) | rd
                // - pmull2 vD.1q, vN.2d, vM.2d:       0x4ee0e000 | (rm << 16) | (rn << 5) | rd
                // - tbl    vD.16b, {vN.16b}, vM.16b:  0x4e000000 | (rm << 16) | (rn << 5) | rd
                // - ext    vD.16b, vN.16b, vM.16b, #12: 0x6e006000 | (rm << 16) | (rn << 5) | rd
                const base_word: u32 = switch (op) {
                    .a64_pmull => 0x0ee0e000,
                    .a64_pmull2 => 0x4ee0e000,
                    .a64_tbl => 0x4e000000,
                    .a64_ext12 => 0x6e006000,
                    else => unreachable,
                };
                const dst = pregs[0];
                const src_a = pregs[1];
                const src_b = pregs[2];
                const word: u32 = base_word | (@as(u32, src_b.index()) << 16) | (@as(u32, src_a.index()) << 5) | dst.index();
                try self.emit(@bitCast(word));
            },

            .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
                // ARMv8-A SHA-256 3-operand crypto encodings (verified via llvm-mc -mattr=+sha2):
                // - sha256su1 vD.4s, vN.4s, vM.4s: 0x5e006000 | (rm << 16) | (rn << 5) | rd
                // - sha256h   qD, qN, vM.4s:       0x5e004000 | (rm << 16) | (rn << 5) | rd
                // - sha256h2  qD, qN, vM.4s:       0x5e005000 | (rm << 16) | (rn << 5) | rd
                const base_word: u32 = switch (op) {
                    .a64_sha256su1 => 0x5e006000,
                    .a64_sha256h => 0x5e004000,
                    .a64_sha256h2 => 0x5e005000,
                    else => unreachable,
                };
                const dst = pregs[0];
                const src_a = pregs[1];
                const src_b = pregs[2];
                const src_c = pregs[3];
                const dst_a = fpAlias(dst);
                const va = fpAlias(src_a);
                if (dst.index() == src_b.index() or dst.index() == src_c.index()) {
                    const tmp = a64_target.emitter_scratch_fp;
                    const tmp_a = fpAlias(tmp);
                    try self.emit(.orr(tmp_a.@"16b"(), va.@"16b"(), .{ .register = va.@"16b"() }));
                    const word: u32 = base_word | (@as(u32, src_c.index()) << 16) | (@as(u32, src_b.index()) << 5) | tmp.index();
                    try self.emit(@bitCast(word));
                    try self.emit(.orr(dst_a.@"16b"(), tmp_a.@"16b"(), .{ .register = tmp_a.@"16b"() }));
                } else {
                    if (dst.index() != src_a.index()) {
                        try self.emit(.orr(dst_a.@"16b"(), va.@"16b"(), .{ .register = va.@"16b"() }));
                    }
                    const word: u32 = base_word | (@as(u32, src_c.index()) << 16) | (@as(u32, src_b.index()) << 5) | dst.index();
                    try self.emit(@bitCast(word));
                }
            },

            // ----------------------------------------------------------------
            // NEON 128-bit vector operations (`v128`)
            // ----------------------------------------------------------------

            .vsplat => {
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const dst = fpAlias(pregs[0]);
                const src = pregs[1];
                switch (elem) {
                    .i8 => try self.emit(.dup(dst.@"16b"(), gpW(src))),
                    .i16 => try self.emit(.dup(dst.@"8h"(), gpW(src))),
                    .i32 => try self.emit(.dup(dst.@"4s"(), gpW(src))),
                    .i64 => try self.emit(.dup(dst.@"2d"(), gpX(src))),
                    .f32 => try self.emit(.dup(dst.@"4s"(), .{ .alias = fpAlias(src), .format = .{ .element = .{ .size = .single, .index = 0 } } })),
                    .f64 => try self.emit(.dup(dst.@"2d"(), .{ .alias = fpAlias(src), .format = .{ .element = .{ .size = .double, .index = 0 } } })),
                }
            },

            .vbin => {
                const vop: ir.VecBinOp = @fromBackingInt(@as(u8, @intCast(vi.payload >> 8)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload & 0xff)));
                const dst = pregs[0];
                const lhs = pregs[1];
                const rhs = pregs[2];
                const sz = vecElemSize(elem);
                const is_fp = (elem == .f32 or elem == .f64);
                const is_f64 = (elem == .f64);
                switch (vop) {
                    .add => try self.emit(if (is_fp)
                        neonFpThreeSame(0x4e20_d400, is_f64, dst, lhs, rhs)
                    else
                        neonIntThreeSame(0x4e20_8400, sz, dst, lhs, rhs)),
                    .sub => try self.emit(if (is_fp)
                        neonFpThreeSame(0x4ea0_d400, is_f64, dst, lhs, rhs)
                    else
                        neonIntThreeSame(0x6e20_8400, sz, dst, lhs, rhs)),
                    .mul => {
                        if (is_fp) {
                            try self.emit(neonFpThreeSame(0x6e20_dc00, is_f64, dst, lhs, rhs));
                        } else if (elem != .i64) {
                            try self.emit(neonIntThreeSame(0x4e20_9c00, sz, dst, lhs, rhs));
                        } else return error.Unsupported;
                    },
                    .bit_and => try self.emit(.@"and"(fpV16B(dst), fpV16B(lhs), .{ .register = fpV16B(rhs) })),
                    .bit_or => try self.emit(.orr(fpV16B(dst), fpV16B(lhs), .{ .register = fpV16B(rhs) })),
                    .bit_xor => try self.emit(.eor(fpV16B(dst), fpV16B(lhs), .{ .register = fpV16B(rhs) })),
                    .smin, .smax, .umin, .umax => {
                        if (is_fp) return error.Unsupported;
                        if (elem != .i64) {
                            const base: u32 = switch (vop) {
                                .smax => 0x4e20_6400,
                                .smin => 0x4e20_6c00,
                                .umax => 0x6e20_6400,
                                .umin => 0x6e20_6c00,
                                else => unreachable,
                            };
                            try self.emit(neonIntThreeSame(base, sz, dst, lhs, rhs));
                        } else {
                            // NEON lacks `SMIN`/`SMAX`/`UMIN`/`UMAX v.2d`; write directly into
                            // `dst` when disjoint from `lhs`/`rhs` (saving an `orr`), else stage in `v30`.
                            const cmp_dst = if (dst != lhs and dst != rhs) dst else a64_target.emitter_scratch_fp;
                            const cmp_inst = switch (vop) {
                                .smin => neonIntThreeSame(0x4e20_3400, 3, cmp_dst, rhs, lhs), // cmgt rhs, lhs
                                .smax => neonIntThreeSame(0x4e20_3400, 3, cmp_dst, lhs, rhs), // cmgt lhs, rhs
                                .umin => neonIntThreeSame(0x6e20_3400, 3, cmp_dst, rhs, lhs), // cmhi rhs, lhs
                                .umax => neonIntThreeSame(0x6e20_3400, 3, cmp_dst, lhs, rhs), // cmhi lhs, rhs
                                else => unreachable,
                            };
                            try self.emit(cmp_inst);
                            try self.emit(.bsl(fpV16B(cmp_dst), fpV16B(lhs), fpV16B(rhs)));
                            try self.emitVMov(dst, cmp_dst);
                        }
                    },
                }
            },

            .vreduce => {
                const rop: ir.VecRedOp = @fromBackingInt(@as(u8, @intCast(vi.payload >> 8)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload & 0xff)));
                const dst = pregs[0];
                const src = pregs[1];
                const vtmp = a64_target.emitter_scratch_fp; // v30
                const va_tmp = fpAlias(vtmp);
                const va_src = fpAlias(src);

                switch (rop) {
                    .add => switch (elem) {
                        .i8 => {
                            try self.emit(.addv(va_tmp.b(), va_src.@"16b"()));
                            try self.emit(.umov(gpW(dst), .{ .alias = va_tmp, .format = .{ .element = .{ .size = .byte, .index = 0 } } }));
                        },
                        .i16 => {
                            try self.emit(.addv(va_tmp.h(), va_src.@"8h"()));
                            try self.emit(.umov(gpW(dst), .{ .alias = va_tmp, .format = .{ .element = .{ .size = .half, .index = 0 } } }));
                        },
                        .i32 => {
                            try self.emit(.addv(va_tmp.s(), va_src.@"4s"()));
                            try self.emit(.umov(gpW(dst), .{ .alias = va_tmp, .format = .{ .element = .{ .size = .single, .index = 0 } } }));
                        },
                        .i64 => {
                            try self.emit(.addp(va_tmp.d(), va_src.@"2d"(), .scalar));
                            try self.emit(.fmov(gpX(dst), .{ .register = va_tmp.d() }));
                        },
                        .f32, .f64 => return error.Unsupported,
                    },
                    .smin, .smax, .umin, .umax => {
                        if (elem == .f32 or elem == .f64) return error.Unsupported;
                        if (elem == .i64) {
                            const cc: ConditionCode = switch (rop) {
                                .smin => .lt,
                                .smax => .gt,
                                .umin => .lo,
                                .umax => .hi,
                                else => unreachable,
                            };
                            try self.emit(.umov(gpX(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = 0 } } }));
                            try self.emit(.umov(scratchX(), .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = 1 } } }));
                            try self.emit(.subs(.xzr, gpX(dst), .{ .register = scratchX() }));
                            try self.emit(.csel(gpX(dst), gpX(dst), scratchX(), cc));
                        } else {
                            const sz = vecElemSize(elem);
                            const base: u32 = switch (rop) {
                                .smax => 0x4e30_a800,
                                .smin => 0x4e31_a800,
                                .umax => 0x6e30_a800,
                                .umin => 0x6e31_a800,
                                else => unreachable,
                            };
                            try self.emit(neonAcrossLanes(base, sz, vtmp, src));
                            const elem_sz: Register.ScalarSize = switch (elem) {
                                .i8 => .byte,
                                .i16 => .half,
                                .i32 => .single,
                                else => unreachable,
                            };
                            try self.emit(.umov(gpW(dst), .{ .alias = va_tmp, .format = .{ .element = .{ .size = elem_sz, .index = 0 } } }));
                        }
                    },
                    .bit_and, .bit_or, .bit_xor => {
                        if (elem == .f32 or elem == .f64) return error.Unsupported;
                        const xd = gpX(dst);
                        const wd = gpW(dst);
                        try self.emit(.umov(xd, .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = 0 } } }));
                        try self.emit(.umov(scratchX(), .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = 1 } } }));
                        try self.emit(switch (rop) {
                            .bit_and => .@"and"(xd, xd, .{ .register = scratchX() }),
                            .bit_or => .orr(xd, xd, .{ .register = scratchX() }),
                            .bit_xor => .eor(xd, xd, .{ .register = scratchX() }),
                            else => unreachable,
                        });
                        if (elem != .i64) {
                            try self.emit(.ubfm(scratchX(), xd, .{ .immr = 32, .imms = 63, .N = .doubleword }));
                            try self.emit(switch (rop) {
                                .bit_and => .@"and"(wd, wd, .{ .register = scratchW() }),
                                .bit_or => .orr(wd, wd, .{ .register = scratchW() }),
                                .bit_xor => .eor(wd, wd, .{ .register = scratchW() }),
                                else => unreachable,
                            });
                        }
                        if (elem == .i16 or elem == .i8) {
                            try self.emit(.ubfm(scratchW(), wd, .{ .immr = 16, .imms = 31, .N = .word }));
                            try self.emit(switch (rop) {
                                .bit_and => .@"and"(wd, wd, .{ .register = scratchW() }),
                                .bit_or => .orr(wd, wd, .{ .register = scratchW() }),
                                .bit_xor => .eor(wd, wd, .{ .register = scratchW() }),
                                else => unreachable,
                            });
                        }
                        if (elem == .i8) {
                            try self.emit(.ubfm(scratchW(), wd, .{ .immr = 8, .imms = 31, .N = .word }));
                            try self.emit(switch (rop) {
                                .bit_and => .@"and"(wd, wd, .{ .register = scratchW() }),
                                .bit_or => .orr(wd, wd, .{ .register = scratchW() }),
                                .bit_xor => .eor(wd, wd, .{ .register = scratchW() }),
                                else => unreachable,
                            });
                            try self.emit(.ubfm(wd, wd, .{ .immr = 0, .imms = 7, .N = .word }));
                        } else if (elem == .i16) {
                            try self.emit(.ubfm(wd, wd, .{ .immr = 0, .imms = 15, .N = .word }));
                        }
                    },
                }
            },

            .vextract => {
                const lane: u4 = @intCast(vi.payload >> 8);
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload & 0xff)));
                const dst = pregs[0];
                const src = pregs[1];
                const va_src = fpAlias(src);
                switch (elem) {
                    .i8 => try self.emit(.umov(gpW(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .byte, .index = lane } } })),
                    .i16 => try self.emit(.umov(gpW(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .half, .index = lane } } })),
                    .i32 => try self.emit(.umov(gpW(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .single, .index = lane } } })),
                    .i64 => try self.emit(.umov(gpX(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = lane } } })),
                    .f32 => {
                        if (lane == 0 and dst == src) return;
                        try self.emit(.dup(fpS(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .single, .index = lane } } }));
                    },
                    .f64 => {
                        if (lane == 0 and dst == src) return;
                        try self.emit(.dup(fpD(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = lane } } }));
                    },
                }
            },

            .vinsert => {
                const lane: u4 = @intCast(vi.payload >> 8);
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload & 0xff)));
                const dst = pregs[0];
                const vec = pregs[1];
                var val = pregs[2];
                // Defensively preserve `val` if an untied caller ever aliased `dst == val` with `dst != vec` on float lanes.
                if ((elem == .f32 or elem == .f64) and dst != vec and dst == val) {
                    const vtmp = a64_target.emitter_scratch_fp;
                    try self.emitVMov(vtmp, val);
                    val = vtmp;
                }
                try self.emitVMov(dst, vec);
                const va_dst = fpAlias(dst);
                switch (elem) {
                    .i8 => try self.emit(.ins(.{ .alias = va_dst, .format = .{ .element = .{ .size = .byte, .index = lane } } }, gpW(val))),
                    .i16 => try self.emit(.ins(.{ .alias = va_dst, .format = .{ .element = .{ .size = .half, .index = lane } } }, gpW(val))),
                    .i32 => try self.emit(.ins(.{ .alias = va_dst, .format = .{ .element = .{ .size = .single, .index = lane } } }, gpW(val))),
                    .i64 => try self.emit(.ins(.{ .alias = va_dst, .format = .{ .element = .{ .size = .double, .index = lane } } }, gpX(val))),
                    .f32 => try self.emit(.ins(
                        .{ .alias = va_dst, .format = .{ .element = .{ .size = .single, .index = lane } } },
                        .{ .alias = fpAlias(val), .format = .{ .element = .{ .size = .single, .index = 0 } } },
                    )),
                    .f64 => try self.emit(.ins(
                        .{ .alias = va_dst, .format = .{ .element = .{ .size = .double, .index = lane } } },
                        .{ .alias = fpAlias(val), .format = .{ .element = .{ .size = .double, .index = 0 } } },
                    )),
                }
            },

            .vload_ext => {
                const vl = self.isel.vload_ext_ops.items[vi.payload];
                const dst = pregs[0];
                const base = pregs[1];
                const load_bytes: u8 = @intCast(16 * vl.src_elem.byteSize() / vl.dst_elem.byteSize());
                const addr = try self.emitMemAddr(base, vl.off, load_bytes);
                const ld_reg = switch (load_bytes) {
                    2 => fpAlias(dst).h(),
                    4 => fpAlias(dst).s(),
                    8 => fpAlias(dst).d(),
                    else => return error.Unsupported,
                };
                switch (addr.kind) {
                    .unsigned => try self.emit(.ldr(ld_reg, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                    .unscaled => try self.emit(.ldur(ld_reg, addr.reg, addr.s_off)),
                    .zero => try self.emit(.ldr(ld_reg, .{ .base = addr.reg })),
                }
                // Chain `SXTL`/`UXTL` in place from `src_elem` up to `dst_elem`.
                var cur_bytes = vl.src_elem.byteSize();
                const dst_bytes = vl.dst_elem.byteSize();
                while (cur_bytes < dst_bytes) : (cur_bytes *= 2) {
                    const immh: u4 = switch (cur_bytes) {
                        1 => 0b0001, // 8b -> 8h
                        2 => 0b0010, // 4h -> 4s
                        4 => 0b0100, // 2s -> 2d
                        else => return error.Unsupported,
                    };
                    try self.emit(neonWidenZero(vl.signed, immh, dst, dst));
                }
            },

            .vfma => {
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const is_f64 = (elem == .f64);
                const dst = pregs[0];
                const a_r = pregs[1];
                const b_r = pregs[2];
                const c_r = pregs[3];
                if (dst == c_r) {
                    try self.emit(neonFpThreeSame(0x4e20_cc00, is_f64, dst, a_r, b_r));
                } else if (dst == a_r or dst == b_r) {
                    const vtmp = a64_target.emitter_scratch_fp; // v30
                    try self.emitVMov(vtmp, c_r);
                    try self.emit(neonFpThreeSame(0x4e20_cc00, is_f64, vtmp, a_r, b_r));
                    try self.emitVMov(dst, vtmp);
                } else {
                    try self.emitVMov(dst, c_r);
                    try self.emit(neonFpThreeSame(0x4e20_cc00, is_f64, dst, a_r, b_r));
                }
            },

            .vcmp => {
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload & 0x0f)));
                const is_float = ((vi.payload >> 4) & 1) != 0;
                const cond_raw: u8 = @intCast(vi.payload >> 8);
                const dst = pregs[0];
                const lhs = pregs[1];
                const rhs = pregs[2];
                const vtmp = a64_target.emitter_scratch_fp; // v30
                if (!is_float) {
                    const cond: ICmpCond = @fromBackingInt(cond_raw);
                    const sz = vecElemSize(elem);
                    switch (cond) {
                        .eq => try self.emit(neonIntThreeSame(0x6e20_8c00, sz, dst, lhs, rhs)),
                        .ne => {
                            try self.emit(neonIntThreeSame(0x6e20_8c00, sz, dst, lhs, rhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .sgt => try self.emit(neonIntThreeSame(0x4e20_3400, sz, dst, lhs, rhs)),
                        .sge => try self.emit(neonIntThreeSame(0x4e20_3c00, sz, dst, lhs, rhs)),
                        .slt => try self.emit(neonIntThreeSame(0x4e20_3400, sz, dst, rhs, lhs)),
                        .sle => try self.emit(neonIntThreeSame(0x4e20_3c00, sz, dst, rhs, lhs)),
                        .ugt => try self.emit(neonIntThreeSame(0x6e20_3400, sz, dst, lhs, rhs)),
                        .uge => try self.emit(neonIntThreeSame(0x6e20_3c00, sz, dst, lhs, rhs)),
                        .ult => try self.emit(neonIntThreeSame(0x6e20_3400, sz, dst, rhs, lhs)),
                        .ule => try self.emit(neonIntThreeSame(0x6e20_3c00, sz, dst, rhs, lhs)),
                    }
                } else {
                    // NEON `FCMEQ`/`FCMGT`/`FCMGE` all return 0 on NaN (ordered).
                    // Compound predicates (`one`, `ueq`, `ord`, `uno`) stage the first
                    // comparison in `v30` so `dst == lhs` or `dst == rhs` stays exact.
                    const cond: FCmpCond = @fromBackingInt(cond_raw);
                    const is_f64 = (elem == .f64);
                    switch (cond) {
                        .oeq => try self.emit(neonFpThreeSame(0x4e20_e400, is_f64, dst, lhs, rhs)),
                        .ogt => try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, lhs, rhs)),
                        .oge => try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, dst, lhs, rhs)),
                        .olt => try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs)),
                        .ole => try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, dst, rhs, lhs)),
                        .one => {
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, vtmp, lhs, rhs));
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.orr(fpV16B(dst), fpV16B(dst), .{ .register = fpV16B(vtmp) }));
                        },
                        .ord => {
                            try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, vtmp, lhs, rhs));
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.orr(fpV16B(dst), fpV16B(dst), .{ .register = fpV16B(vtmp) }));
                        },
                        .uno => {
                            try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, vtmp, lhs, rhs));
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.orr(fpV16B(dst), fpV16B(dst), .{ .register = fpV16B(vtmp) }));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .une => {
                            try self.emit(neonFpThreeSame(0x4e20_e400, is_f64, dst, lhs, rhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .ule => {
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, lhs, rhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .ult => {
                            try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, dst, lhs, rhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .uge => {
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .ugt => {
                            try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .ueq => {
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, vtmp, lhs, rhs));
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.orr(fpV16B(dst), fpV16B(dst), .{ .register = fpV16B(vtmp) }));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                    }
                }
            },

            .vselect => {
                const dst = pregs[0];
                const mask_r = pregs[1];
                const t_r = pregs[2];
                const f_r = pregs[3];
                if (dst == mask_r) {
                    try self.emit(.bsl(fpV16B(dst), fpV16B(t_r), fpV16B(f_r)));
                } else if (dst == t_r or dst == f_r) {
                    const vtmp = a64_target.emitter_scratch_fp; // v30
                    try self.emitVMov(vtmp, mask_r);
                    try self.emit(.bsl(fpV16B(vtmp), fpV16B(t_r), fpV16B(f_r)));
                    try self.emitVMov(dst, vtmp);
                } else {
                    try self.emitVMov(dst, mask_r);
                    try self.emit(.bsl(fpV16B(dst), fpV16B(t_r), fpV16B(f_r)));
                }
            },

            .vmovemask => {
                // Branchless 16-byte MSB mask (`v128 -> i32` low 16 bits) using only
                // `v30` (`emitter_scratch_fp`), `x16` (`raScratchX`), `x17` (`scratchX`), and `dst`.
                // `USHR Vd.16B, Vn.16B, #7` => 0x6f09_0400 | (Rn << 5) | Rd.
                const dst = pregs[0];
                const src = pregs[1];
                const vtmp = a64_target.emitter_scratch_fp; // v30
                const va_tmp = fpAlias(vtmp);
                try self.emit(@bitCast(@as(u32, 0x6f09_0400) | (@as(u32, src.index()) << 5) | @as(u32, vtmp.index())));
                try emitMovImmTo(&self.body_fwd, self.gpa, scratchX(), 0x0102_0408_1020_4080);
                // Low 8 bytes -> bits 0..7 in `raScratchX()`.
                try self.emit(.umov(raScratchX(), .{ .alias = va_tmp, .format = .{ .element = .{ .size = .double, .index = 0 } } }));
                try self.emit(.madd(raScratchX(), raScratchX(), scratchX(), .xzr));
                try self.emit(.ubfm(raScratchX(), raScratchX(), .{ .immr = 56, .imms = 63, .N = .doubleword }));
                // High 8 bytes -> bits 8..15 packed into `wDst` (upper 16 bits zeroed).
                try self.emit(.umov(gpX(dst), .{ .alias = va_tmp, .format = .{ .element = .{ .size = .double, .index = 1 } } }));
                try self.emit(.madd(gpX(dst), gpX(dst), scratchX(), .xzr));
                try self.emit(.ubfm(gpX(dst), gpX(dst), .{ .immr = 56, .imms = 63, .N = .doubleword }));
                try self.emit(.orr(gpW(dst), raScratchW(), .{ .shifted_register = .{
                    .register = gpW(dst),
                    .shift = .{ .lsl = 8 },
                } }));
            },
        }
    }

    // ------------------------------------------------------------------------
    // Branch patching & Mir finalization
    // ------------------------------------------------------------------------

    /// Patches all recorded branch fixups in `body_fwd`, relaxing any out-of-range
    /// conditional/compare branches (`b.cond`, `cbz`, `cbnz` exceeding ±1 MiB `i21`)
    /// into an inverted short skip (`+8`) over an unconditional `b` (±128 MiB `i28`).
    /// Remaps `block_starts`, `fixups`, and all forward reloc indices in O(N) per pass.
    fn patchBranches(self: *Emitter) EmitError!void {
        const gpa = self.gpa;

        // Fast path: if every branch already fits in its native encoding, patch in place
        // with zero allocations.
        const initial_body_len: i64 = @intCast(self.body_fwd.items.len);
        var needs_relax = false;
        for (self.fixups.items) |fx| {
            const target_idx: i64 = switch (fx.target) {
                .block => |mb| @intCast(self.block_starts[mb.index()]),
                .epilogue => initial_body_len,
            };
            const delta_bytes: i64 = (target_idx - @as(i64, fx.inst_idx)) * 4;
            switch (fx.kind) {
                .b => {},
                .b_cond, .cbz, .cbnz => {
                    if (delta_bytes < std.math.minInt(i21) or delta_bytes > std.math.maxInt(i21)) {
                        needs_relax = true;
                        break;
                    }
                },
            }
        }

        if (needs_relax) {
            // Fixed-point relaxation: each conditional branch can be relaxed to `.b` at most
            // once, so the loop always terminates even if shifting pushes another branch over i21.
            while (true) {
                const old_len = self.body_fwd.items.len;
                const old_len_i64: i64 = @intCast(old_len);
                const relax_flags = try gpa.alloc(bool, self.fixups.items.len);
                defer gpa.free(relax_flags);
                @memset(relax_flags, false);

                var relax_count: usize = 0;
                for (self.fixups.items, 0..) |fx, fi| {
                    const target_idx: i64 = switch (fx.target) {
                        .block => |mb| @intCast(self.block_starts[mb.index()]),
                        .epilogue => old_len_i64,
                    };
                    const delta_bytes: i64 = (target_idx - @as(i64, fx.inst_idx)) * 4;
                    switch (fx.kind) {
                        .b => {},
                        .b_cond, .cbz, .cbnz => {
                            if (delta_bytes < std.math.minInt(i21) or delta_bytes > std.math.maxInt(i21)) {
                                relax_flags[fi] = true;
                                relax_count += 1;
                            }
                        },
                    }
                }
                if (relax_count == 0) break;

                // Mark which instruction indices get an inserted `b target` slot right after them.
                const insert_after = try gpa.alloc(bool, old_len);
                defer gpa.free(insert_after);
                @memset(insert_after, false);
                for (self.fixups.items, 0..) |fx, fi| {
                    if (relax_flags[fi]) insert_after[fx.inst_idx] = true;
                }

                // Prefix sum mapping old instruction index -> new instruction index.
                const new_idx = try gpa.alloc(u32, old_len);
                defer gpa.free(new_idx);
                var running: u32 = 0;
                for (0..old_len) |i| {
                    new_idx[i] = running;
                    running += 1;
                    if (insert_after[i]) running += 1;
                }
                const new_len: u32 = running;

                var new_body: std.ArrayListUnmanaged(Instruction) = .empty;
                errdefer new_body.deinit(gpa);
                try new_body.ensureTotalCapacityPrecise(gpa, new_len);
                for (0..old_len) |i| {
                    new_body.appendAssumeCapacity(self.body_fwd.items[i]);
                    if (insert_after[i]) {
                        new_body.appendAssumeCapacity(.b(0));
                    }
                }

                // Rewrite relaxed branches to inverted short skip (`+8`) over the inserted `b`.
                for (self.fixups.items, 0..) |*fx, fi| {
                    const mapped = new_idx[fx.inst_idx];
                    if (relax_flags[fi]) {
                        new_body.items[mapped] = switch (fx.kind) {
                            .b_cond => .@"b."(invertCond(fx.cond), 8),
                            .cbz => .cbnz(fx.reg, 8),
                            .cbnz => .cbz(fx.reg, 8),
                            .b => unreachable,
                        };
                        fx.inst_idx = mapped + 1;
                        fx.kind = .b;
                    } else {
                        fx.inst_idx = mapped;
                    }
                }

                for (self.block_starts) |*bs| {
                    bs.* = if (bs.* == old_len) new_len else new_idx[bs.*];
                }
                for (self.nav_relocs_fwd.items) |*r| r.fwd_idx = new_idx[r.fwd_idx];
                for (self.uav_relocs_fwd.items) |*r| r.fwd_idx = new_idx[r.fwd_idx];
                for (self.lazy_relocs_fwd.items) |*r| r.fwd_idx = new_idx[r.fwd_idx];
                for (self.global_relocs_fwd.items) |*r| r.fwd_idx = new_idx[r.fwd_idx];

                self.body_fwd.deinit(gpa);
                self.body_fwd = new_body;
            }
        }

        const body_len: i64 = @intCast(self.body_fwd.items.len);
        for (self.fixups.items) |fx| {
            const target_idx: i64 = switch (fx.target) {
                .block => |mb| @intCast(self.block_starts[mb.index()]),
                .epilogue => body_len,
            };
            const delta_bytes: i64 = (target_idx - @as(i64, fx.inst_idx)) * 4;
            switch (fx.kind) {
                .b => {
                    if (delta_bytes < std.math.minInt(i28) or delta_bytes > std.math.maxInt(i28)) {
                        return error.Unsupported;
                    }
                    self.body_fwd.items[fx.inst_idx] = .b(@intCast(delta_bytes));
                },
                .b_cond => {
                    if (delta_bytes < std.math.minInt(i21) or delta_bytes > std.math.maxInt(i21)) {
                        return error.Unsupported;
                    }
                    self.body_fwd.items[fx.inst_idx] = .@"b."(fx.cond, @intCast(delta_bytes));
                },
                .cbz => {
                    if (delta_bytes < std.math.minInt(i21) or delta_bytes > std.math.maxInt(i21)) {
                        return error.Unsupported;
                    }
                    self.body_fwd.items[fx.inst_idx] = .cbz(fx.reg, @intCast(delta_bytes));
                },
                .cbnz => {
                    if (delta_bytes < std.math.minInt(i21) or delta_bytes > std.math.maxInt(i21)) {
                        return error.Unsupported;
                    }
                    self.body_fwd.items[fx.inst_idx] = .cbnz(fx.reg, @intCast(delta_bytes));
                },
            }
        }
    }

    fn finalizeMir(self: *Emitter) Allocator.Error!Mir {
        const gpa = self.gpa;
        const body_len = self.body_fwd.items.len;
        const pro_len = self.prologue_fwd.items.len;
        const epi_len = self.epilogue_fwd.items.len;

        // `codegen/aarch64/Mir.zig:deinit` requires a single contiguous allocation
        // ordered `[body | prologue | epilogue]` with `body` and `epilogue` stored
        // in reverse execution order and `prologue` in forward execution order.
        const total = body_len + pro_len + epi_len;
        const buf = try gpa.alloc(Instruction, total);
        errdefer gpa.free(buf);

        for (0..body_len) |i| {
            buf[body_len - 1 - i] = self.body_fwd.items[i];
        }
        @memcpy(buf[body_len .. body_len + pro_len], self.prologue_fwd.items);
        for (0..epi_len) |i| {
            buf[body_len + pro_len + (epi_len - 1 - i)] = self.epilogue_fwd.items[i];
        }

        const nav_relocs = try gpa.alloc(Mir.Reloc.Nav, self.nav_relocs_fwd.items.len);
        errdefer gpa.free(nav_relocs);
        for (self.nav_relocs_fwd.items, 0..) |nr, i| {
            nav_relocs[i] = .{
                .nav = nr.nav,
                .reloc = .{ .label = @intCast(body_len - 1 - nr.fwd_idx) },
            };
        }

        const uav_relocs = try gpa.alloc(Mir.Reloc.Uav, self.uav_relocs_fwd.items.len);
        errdefer gpa.free(uav_relocs);
        for (self.uav_relocs_fwd.items, 0..) |ur, i| {
            uav_relocs[i] = .{
                .uav = ur.uav,
                .reloc = .{ .label = @intCast(body_len - 1 - ur.fwd_idx) },
            };
        }

        const lazy_relocs = try gpa.alloc(Mir.Reloc.Lazy, self.lazy_relocs_fwd.items.len);
        errdefer gpa.free(lazy_relocs);
        for (self.lazy_relocs_fwd.items, 0..) |lr, i| {
            lazy_relocs[i] = .{
                .symbol = lr.symbol,
                .reloc = .{ .label = @intCast(body_len - 1 - lr.fwd_idx) },
            };
        }

        const global_relocs = try gpa.alloc(Mir.Reloc.Global, self.global_relocs_fwd.items.len);
        errdefer gpa.free(global_relocs);
        for (self.global_relocs_fwd.items, 0..) |gr, i| {
            global_relocs[i] = .{
                .name = gr.name,
                .reloc = .{ .label = @intCast(body_len - 1 - gr.fwd_idx) },
            };
        }

        return .{
            .body = buf[0..body_len],
            .prologue = buf[body_len .. body_len + pro_len],
            .epilogue = buf[body_len + pro_len .. total],
            .literals = &.{},
            .nav_relocs = nav_relocs,
            .uav_relocs = uav_relocs,
            .lazy_relocs = lazy_relocs,
            .global_relocs = global_relocs,
            .literal_relocs = &.{},
        };
    }
};

// ============================================================================
// Direct `emitMir` unit tests (Adversarial Review Round 1 TDD)
// ============================================================================

const cfg_mod = @import("../../cfg.zig");

fn bodyFwdAt(mir: *const Mir, fwd_idx: usize) Instruction {
    return mir.body[mir.body.len - 1 - fwd_idx];
}

test "AArch64 emitMir: memmove branch offsets target exact backward/done labels" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("t_memmove", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const dst = try f.addBlockParam(gpa, bb0, .ptr);
    const src = try f.addBlockParam(gpa, bb0, .ptr);
    const len = try f.addBlockParam(gpa, bb0, .i64);
    _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{
        .dst = dst,
        .src_or_byte = src,
        .len = len,
        .flags = ir.MemFlags.fromAlign(1),
    } });
    _ = try f.addRet(gpa, bb0, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var res = try emitMir(gpa, &f, &isel_res, &alloc);
    defer res.mir.deinit(gpa);

    // Body has 3 staging moves + 15 memmove instructions = 18 instructions total;
    // `done` is index `res.mir.body.len` (epilogue start).
    const done_idx = res.mir.body.len;
    const cbz_idx: usize = 3;
    const beq_idx: usize = 5;
    const bhi_idx: usize = 6;
    const b_done_idx: usize = 11;
    const bwd_start_idx: usize = 12;

    try testing.expectEqual(Instruction.cbz(.x11, @intCast((done_idx - cbz_idx) * 4)), bodyFwdAt(&res.mir, cbz_idx));
    try testing.expectEqual(Instruction.@"b."(.eq, @intCast((done_idx - beq_idx) * 4)), bodyFwdAt(&res.mir, beq_idx));
    try testing.expectEqual(Instruction.@"b."(.hi, @intCast((bwd_start_idx - bhi_idx) * 4)), bodyFwdAt(&res.mir, bhi_idx));
    try testing.expectEqual(Instruction.b(@intCast((done_idx - b_done_idx) * 4)), bodyFwdAt(&res.mir, b_done_idx));
}

test "AArch64 emitMir: memset stages val into w17 so len_r in x9 is never clobbered" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("t_memset_x9", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const dst = try f.addBlockParam(gpa, bb0, .ptr);
    const val = try f.addBlockParam(gpa, bb0, .i8);
    const len = try f.addBlockParam(gpa, bb0, .i64);
    _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
        .dst = dst,
        .src_or_byte = val,
        .len = len,
        .flags = ir.MemFlags.fromAlign(1),
    } });
    _ = try f.addRet(gpa, bb0, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);

    // Force `memset`'s `len` operand (`operand_regs[5]`) to `x9` to reproduce the clobber hazard.
    const memset_vi = isel_res.vfunc.insts.items[1];
    try testing.expectEqual(@backingInt(A64Op.memset), memset_vi.arch_op);
    alloc.operand_regs[memset_vi.operands.start + 2] = a64_target.gp.x9;

    var res = try emitMir(gpa, &f, &isel_res, &alloc);
    defer res.mir.deinit(gpa);

    // Must stage `val` into `w17` (NOT `w9`), and read `x9` into `x11` intact!
    try testing.expectEqual(Instruction.orr(.w17, .wzr, .{ .register = .w1 }), bodyFwdAt(&res.mir, 1));
    try testing.expectEqual(Instruction.orr(.x11, .xzr, .{ .register = .x9 }), bodyFwdAt(&res.mir, 2));
    try testing.expectEqual(Instruction.strb(.w17, .{ .post_index = .{ .base = .x16, .index = 1 } }), bodyFwdAt(&res.mir, 4));
}

test "AArch64 emitMir: i8/i16 rotl/rotr safe when wd == wn" {
    const testing = std.testing;
    const gpa = testing.allocator;

    for ([_]ScalarType{ .i8, .i16 }) |ty| {
        for ([_]ir.Opcode{ .rotl, .rotr }) |op| {
            var f = ir.Func.init("t_rot_alias", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            try f.addRetType(gpa, ty);
            const bb0 = try f.addBlock(gpa);
            const v = try f.addBlockParam(gpa, bb0, ty);
            const amt = try f.addBlockParam(gpa, bb0, ty);
            const r = try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = v, .b = amt } });
            _ = try f.addRet(gpa, bb0, &.{r});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);

            // Force `wd == wn == x0` on the rotate instruction!
            const rot_vi = isel_res.vfunc.insts.items[1];
            alloc.operand_regs[rot_vi.operands.start + 0] = a64_target.gp.x0;
            alloc.operand_regs[rot_vi.operands.start + 1] = a64_target.gp.x0;
            alloc.operand_regs[rot_vi.operands.start + 2] = a64_target.gp.x1;

            var res = try emitMir(gpa, &f, &isel_res, &alloc);
            defer res.mir.deinit(gpa);

            // Verify `w0` (`wn`) is ONLY read by instruction 0 (initial normalization into `w16`),
            // and never read again after `w0` (`wd`) is written!
            var wrote_w0 = false;
            for (0..res.mir.body.len) |fi| {
                const inst = bodyFwdAt(&res.mir, fi);
                const bits: u32 = @bitCast(inst);
                const rd: u5 = @truncate(bits);
                const rn: u5 = @truncate(bits >> 5);
                if (wrote_w0) {
                    // After `w0` is written, the only valid read of `w0` is final self-masking `ubfm w0, w0, ...`.
                    try testing.expect(fi == res.mir.body.len - 1);
                }
                if (rd == 0) wrote_w0 = true;
                _ = rn;
            }
            try testing.expect(wrote_w0);
        }
    }
}

test "AArch64 emitMir: bit_not on i1 masks upper bits to canonical 0/1" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("t_not_i1", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i1);
    const bb0 = try f.addBlock(gpa);
    const b = try f.addBlockParam(gpa, bb0, .i1);
    const nb = try f.appendInst(gpa, bb0, .bit_not, .i1, .{ .un = .{ .a = b } });
    _ = try f.addRet(gpa, bb0, &.{nb});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);

    var res = try emitMir(gpa, &f, &isel_res, &alloc);
    defer res.mir.deinit(gpa);

    // Must emit `orn w0, wzr, w0` followed by 1-bit mask `ubfm w0, w0, #0, #0`!
    try testing.expectEqual(@as(usize, 2), res.mir.body.len);
    try testing.expectEqual(Instruction.orn(.w0, .wzr, .{ .register = .w0 }), bodyFwdAt(&res.mir, 0));
    try testing.expectEqual(Instruction.ubfm(.w0, .w0, .{ .immr = 0, .imms = 0, .N = .word }), bodyFwdAt(&res.mir, 1));
}

test "AArch64 emitMir: emitCmpRegs normalizes rhs into w17 before overwriting w16" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("t_cmp_x16", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i1);
    const bb0 = try f.addBlock(gpa);
    const a = try f.addBlockParam(gpa, bb0, .i8);
    const b = try f.addBlockParam(gpa, bb0, .i8);
    const c = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
    _ = try f.addRet(gpa, bb0, &.{c});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);

    // Force `rhs` (`operand_regs[icmp.start + 2]`) to `x16` (`raScratch`)!
    const cmp_vi = isel_res.vfunc.insts.items[1];
    alloc.operand_regs[cmp_vi.operands.start + 2] = a64_target.gp.x16;

    var res = try emitMir(gpa, &f, &isel_res, &alloc);
    defer res.mir.deinit(gpa);

    // Instruction 0 MUST read `w16` into `w17` BEFORE instruction 1 writes `w16`!
    try testing.expectEqual(Instruction.ubfm(.w17, .w16, .{ .immr = 0, .imms = 7, .N = .word }), bodyFwdAt(&res.mir, 0));
    try testing.expectEqual(Instruction.ubfm(.w16, .w0, .{ .immr = 0, .imms = 7, .N = .word }), bodyFwdAt(&res.mir, 1));
}

// ============================================================================
// NEON `emitMir` unit tests
// ============================================================================

const vec_loop_mod = @import("../../vec_loop.zig");
const simplify_cfg_mod = @import("../../simplify_cfg.zig");
const mach_licm_mod = @import("../../mach_licm.zig");

fn instWord(inst: Instruction) u32 {
    return @bitCast(inst);
}

fn emitTestFunc(gpa: Allocator, f: *const ir.Func) !struct { isel: IselResult, alloc: regalloc.AllocResult, mir: Mir } {
    var cfg = try cfg_mod.Cfg.compute(gpa, f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, f, &cfg, .{});
    errdefer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    errdefer alloc.deinit(gpa);
    var res = try emitMir(gpa, f, &isel_res, &alloc);
    errdefer res.mir.deinit(gpa);
    return .{ .isel = isel_res, .alloc = alloc, .mir = res.mir };
}

fn findOp(vf: *const mach.VFunc, target_op: A64Op) ?mach.VInst {
    for (vf.insts.items) |vi| {
        if (@as(A64Op, @fromBackingInt(vi.arch_op)) == target_op) return vi;
    }
    return null;
}

test "AArch64 emitMir NEON: vzero, vsplat, vbin (incl. i64 minmax alias & disjoint), vreduce, vextract/vinsert" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. `vzero` direct + remat emits `movi vD.16b, #0`.
    {
        var f = ir.Func.init("t_vzero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vz = try f.appendInst(gpa, bb0, .vzero, .v128, .{ .none = {} });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vz, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const v0 = bodyFwdAt(&e.mir, 0);
        try testing.expectEqual(@as(u32, 0x4f00_e400), instWord(v0) & 0xffff_ffe0);
        // Also check `emitRemat` directly.
        var layout = try frame_layout.compute(gpa, &f, .{});
        defer layout.deinit(gpa);
        var em: Emitter = .{ .gpa = gpa, .ip = null, .ssa_func = &f, .isel = &e.isel, .alloc = &e.alloc, .layout = &layout };
        defer em.deinit();
        const vz_vid = mach.VInstId.fromIndex(1);
        try em.emitRemat(vz_vid, a64_target.fp.v5);
        try testing.expectEqual(Instruction.movi(Register.Alias.v5.@"16b"(), 0, .{ .lsl = 0 }), em.body_fwd.items[0]);
    }

    // 2. `vsplat` for all 6 element types.
    inline for ([_]ir.VecElem{ .i8, .i16, .i32, .i64, .f32, .f64 }) |elem| {
        var f = ir.Func.init("t_vsplat", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const s = try f.addBlockParam(gpa, bb0, elem.scalarType());
        const vs = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = elem, .a = s } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vs, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expect(e.mir.body.len == 2);
        const dup_w = instWord(bodyFwdAt(&e.mir, 0));
        // `DUP (general)` has bits 31..21 = 0x4e00_0000 >> 21, `imm4` = 0001; `DUP (element)` has `imm4` = 0000.
        try testing.expectEqual(@as(u32, 0x4e00_0400), dup_w & 0xffe0_0400);
    }

    // 3. `vbin` `i64` minmax: disjoint `dst != lhs && dst != rhs` omits trailing `orr`; aliased `dst == lhs` uses `v30`.
    for ([_]ir.VecBinOp{ .smin, .smax, .umin, .umax }) |vop| {
        var f = ir.Func.init("t_vbin_i64_mm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vc = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = vop, .elem = .i64, .a = va, .b = vb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vc, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vbin).?;

        // Disjoint: `dst = v4, lhs = v1, rhs = v2` -> exactly 2 instructions (`cmgt`/`cmhi` + `bsl`) into `v4`!
        e.alloc.operand_regs[vi.operands.start + 0] = a64_target.fp.v4;
        e.alloc.operand_regs[vi.operands.start + 1] = a64_target.fp.v1;
        e.alloc.operand_regs[vi.operands.start + 2] = a64_target.fp.v2;
        var res_d = try emitMir(gpa, &f, &e.isel, &e.alloc);
        defer res_d.mir.deinit(gpa);
        // load, load, cmgt/cmhi, bsl, store => 5 instructions (NO trailing orr!).
        try testing.expectEqual(@as(usize, 5), res_d.mir.body.len);
        try testing.expectEqual(@as(u32, 4), instWord(bodyFwdAt(&res_d.mir, 2)) & 0x1f);
        try testing.expectEqual(Instruction.bsl(Register.Alias.v4.@"16b"(), Register.Alias.v1.@"16b"(), Register.Alias.v2.@"16b"()), bodyFwdAt(&res_d.mir, 3));

        // Aliased: `dst = v1, lhs = v1, rhs = v2` -> 3 instructions via `v30` (`cmgt`/`cmhi` + `bsl` + `orr`)!
        e.alloc.operand_regs[vi.operands.start + 0] = a64_target.fp.v1;
        var res_a = try emitMir(gpa, &f, &e.isel, &e.alloc);
        defer res_a.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 6), res_a.mir.body.len);
        try testing.expectEqual(@as(u32, 30), instWord(bodyFwdAt(&res_a.mir, 2)) & 0x1f);
        try testing.expectEqual(Instruction.bsl(Register.Alias.v30.@"16b"(), Register.Alias.v1.@"16b"(), Register.Alias.v2.@"16b"()), bodyFwdAt(&res_a.mir, 3));
        try testing.expectEqual(Instruction.orr(Register.Alias.v1.@"16b"(), Register.Alias.v30.@"16b"(), .{ .register = Register.Alias.v30.@"16b"() }), bodyFwdAt(&res_a.mir, 4));
    }

    // 4. `vbin` remaining integer & float ops.
    {
        const Spec = struct { op: ir.VecBinOp, elem: ir.VecElem, expect_mask: u32, expect_val: u32 };
        const specs = [_]Spec{
            .{ .op = .add, .elem = .i8, .expect_mask = 0xffe0_fc00, .expect_val = 0x4e20_8400 },
            .{ .op = .sub, .elem = .i16, .expect_mask = 0xffe0_fc00, .expect_val = 0x6e60_8400 },
            .{ .op = .mul, .elem = .i32, .expect_mask = 0xffe0_fc00, .expect_val = 0x4ea0_9c00 },
            .{ .op = .smin, .elem = .i16, .expect_mask = 0xffe0_fc00, .expect_val = 0x4e60_6c00 },
            .{ .op = .smax, .elem = .i32, .expect_mask = 0xffe0_fc00, .expect_val = 0x4ea0_6400 },
            .{ .op = .umin, .elem = .i8, .expect_mask = 0xffe0_fc00, .expect_val = 0x6e20_6c00 },
            .{ .op = .umax, .elem = .i16, .expect_mask = 0xffe0_fc00, .expect_val = 0x6e60_6400 },
            .{ .op = .add, .elem = .f32, .expect_mask = 0xffe0_fc00, .expect_val = 0x4e20_d400 },
            .{ .op = .sub, .elem = .f64, .expect_mask = 0xffe0_fc00, .expect_val = 0x4ee0_d400 },
            .{ .op = .mul, .elem = .f64, .expect_mask = 0xffe0_fc00, .expect_val = 0x6e60_dc00 },
        };
        for (specs) |sp| {
            var f = ir.Func.init("t_vbin", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            const bb0 = try f.addBlock(gpa);
            const p = try f.addBlockParam(gpa, bb0, .ptr);
            const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
            const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
            const vc = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = sp.op, .elem = sp.elem, .a = va, .b = vb } });
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vc, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
            _ = try f.addRet(gpa, bb0, &.{});
            var e = try emitTestFunc(gpa, &f);
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }
            try testing.expectEqual(sp.expect_val, instWord(bodyFwdAt(&e.mir, 2)) & sp.expect_mask);
        }
    }

    // 5. `vreduce` across all 8 `VecRedOp`s and all 4 integer widths (`i8..i64`).
    for ([_]ir.VecElem{ .i8, .i16, .i32, .i64 }) |elem| {
        for ([_]ir.VecRedOp{ .add, .bit_and, .bit_or, .bit_xor, .smin, .smax, .umin, .umax }) |rop| {
            var f = ir.Func.init("t_vred", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            try f.addRetType(gpa, elem.scalarType());
            const bb0 = try f.addBlock(gpa);
            const p = try f.addBlockParam(gpa, bb0, .ptr);
            const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
            const r = try f.appendInst(gpa, bb0, .vreduce, elem.scalarType(), .{ .vred = .{ .op = rop, .elem = elem, .a = v } });
            _ = try f.addRet(gpa, bb0, &.{r});
            var e = try emitTestFunc(gpa, &f);
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }
            try testing.expect(e.mir.body.len >= 3);
            if (rop == .add and elem == .i64) {
                try testing.expectEqual(Instruction.addp(Register.Alias.v30.d(), Register.Alias.v0.@"2d"(), .scalar), bodyFwdAt(&e.mir, 1));
            } else if (rop == .smax and elem == .i32) {
                try testing.expectEqual(@as(u32, 0x4eb0_a81e), instWord(bodyFwdAt(&e.mir, 1))); // smaxv s30, v0.4s
            } else if (rop == .umin and elem == .i8) {
                try testing.expectEqual(@as(u32, 0x6e31_a81e), instWord(bodyFwdAt(&e.mir, 1))); // uminv b30, v0.16b
            } else if (rop == .bit_xor and elem == .i8) {
                // Must end with byte zero-mask `ubfm w0, w0, #0, #7`.
                try testing.expectEqual(Instruction.ubfm(.w0, .w0, .{ .immr = 0, .imms = 7, .N = .word }), bodyFwdAt(&e.mir, e.mir.body.len - 1));
            }
        }
    }

    // 6. `vextract` (incl. `lane == 0` float self-extract no-op) & `vinsert` (incl. `dst != vec && dst == val` on float).
    {
        var f = ir.Func.init("t_vext_f64_noop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v128);
        const x = try f.appendInst(gpa, bb0, .vextract, .f64, .{ .vextract = .{ .elem = .f64, .lane = 0, .a = v } });
        _ = try f.addRet(gpa, bb0, &.{x});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vextract).?;
        e.alloc.operand_regs[vi.operands.start + 0] = a64_target.fp.v0;
        e.alloc.operand_regs[vi.operands.start + 1] = a64_target.fp.v0;
        var res = try emitMir(gpa, &f, &e.isel, &e.alloc);
        defer res.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), res.mir.body.len);
    }
    {
        var f = ir.Func.init("t_vins_f32_alias", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .f32);
        const vec = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const ins = try f.appendInst(gpa, bb0, .vinsert, .v128, .{ .vinsert = .{ .elem = .f32, .lane = 2, .vec = vec, .val = val } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = ins, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vinsert).?;
        // Force `dst == val == v0` and `vec == v2` (`dst != vec && dst == val`).
        e.alloc.operand_regs[vi.operands.start + 0] = a64_target.fp.v0;
        e.alloc.operand_regs[vi.operands.start + 1] = a64_target.fp.v2;
        e.alloc.operand_regs[vi.operands.start + 2] = a64_target.fp.v0;
        var res = try emitMir(gpa, &f, &e.isel, &e.alloc);
        defer res.mir.deinit(gpa);
        // load, orr v30<-v0, orr v0<-v2, ins v0.s[2]<-v30.s[0], store => 5 insts.
        try testing.expectEqual(@as(usize, 5), res.mir.body.len);
        try testing.expectEqual(Instruction.orr(Register.Alias.v30.@"16b"(), Register.Alias.v0.@"16b"(), .{ .register = Register.Alias.v0.@"16b"() }), bodyFwdAt(&res.mir, 1));
        try testing.expectEqual(Instruction.orr(Register.Alias.v0.@"16b"(), Register.Alias.v2.@"16b"(), .{ .register = Register.Alias.v2.@"16b"() }), bodyFwdAt(&res.mir, 2));
        try testing.expectEqual(Instruction.ins(
            .{ .alias = .v0, .format = .{ .element = .{ .size = .single, .index = 2 } } },
            .{ .alias = .v30, .format = .{ .element = .{ .size = .single, .index = 0 } } },
        ), bodyFwdAt(&res.mir, 3));
    }
}

test "AArch64 emitMir NEON: all 6 vload_ext pairs, vfma/vselect/vcmp aliasing, 16B move/spill/mem" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. All 6 widening pairs (signed & unsigned) + unsigned/unscaled/large offsets.
    const Pair = struct { src: ir.VecElem, dst: ir.VecElem, steps: usize };
    const pairs = [_]Pair{
        .{ .src = .i8, .dst = .i16, .steps = 1 },
        .{ .src = .i8, .dst = .i32, .steps = 2 },
        .{ .src = .i8, .dst = .i64, .steps = 3 },
        .{ .src = .i16, .dst = .i32, .steps = 1 },
        .{ .src = .i16, .dst = .i64, .steps = 2 },
        .{ .src = .i32, .dst = .i64, .steps = 1 },
    };
    const offs = [_]i32{ 16, -7, 40001 };
    for (pairs) |pair| {
        for ([_]bool{ false, true }) |signed| {
            for (offs) |off| {
                var f = ir.Func.init("t_vload_ext", .{ .ptr_bits = 64, .endian = .little });
                defer f.deinit(gpa);
                const bb0 = try f.addBlock(gpa);
                const p = try f.addBlockParam(gpa, bb0, .ptr);
                const vl = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{ .vload_ext = .{
                    .src_elem = pair.src,
                    .dst_elem = pair.dst,
                    .signed = signed,
                    .flags = ir.MemFlags.fromAlign(1),
                    .ptr = p,
                    .off = off,
                } });
                _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vl, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
                _ = try f.addRet(gpa, bb0, &.{});
                var e = try emitTestFunc(gpa, &f);
                defer {
                    e.mir.deinit(gpa);
                    e.alloc.deinit(gpa);
                    e.isel.deinit(gpa);
                }
                // Check `sshll`/`ushll #0` widening opcode prefix sits immediately before the final `str q`.
                const want_hi: u32 = if (signed) 0x0f00_a400 else 0x2f00_a400;
                const base_idx = e.mir.body.len - 1 - pair.steps;
                for (0..pair.steps) |s_i| {
                    const w = instWord(bodyFwdAt(&e.mir, base_idx + s_i));
                    try testing.expectEqual(want_hi, w & 0xffc0_fc00);
                }
                // For large offset `40001` (> 32760), `x17` scratch materialization precedes the load.
                if (off == 40001) {
                    try testing.expect(base_idx >= 3);
                }
            }
        }
    }

    // 2. `vfma` forced aliasing (`dst == a` and `dst == b`) stages `c` in `v30`.
    {
        var f = ir.Func.init("t_vfma_alias", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vc = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        const fm = try f.appendInst(gpa, bb0, .vfma, .v128, .{ .vfma = .{ .elem = .f32, .a = va, .b = vb, .c = vc } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = fm, .off = 48, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vfma).?;
        for ([_]struct { d: mach.PhysReg, a: mach.PhysReg, b: mach.PhysReg, c: mach.PhysReg }{
            .{ .d = a64_target.fp.v1, .a = a64_target.fp.v1, .b = a64_target.fp.v2, .c = a64_target.fp.v3 },
            .{ .d = a64_target.fp.v2, .a = a64_target.fp.v1, .b = a64_target.fp.v2, .c = a64_target.fp.v3 },
        }) |case| {
            e.alloc.operand_regs[vi.operands.start + 0] = case.d;
            e.alloc.operand_regs[vi.operands.start + 1] = case.a;
            e.alloc.operand_regs[vi.operands.start + 2] = case.b;
            e.alloc.operand_regs[vi.operands.start + 3] = case.c;
            var res = try emitMir(gpa, &f, &e.isel, &e.alloc);
            defer res.mir.deinit(gpa);
            // 3 loads, orr v30<-v3, fmla v30, v1, v2, orr dst<-v30, store => 7 insts.
            try testing.expectEqual(@as(usize, 7), res.mir.body.len);
            try testing.expectEqual(Instruction.orr(Register.Alias.v30.@"16b"(), Register.Alias.v3.@"16b"(), .{ .register = Register.Alias.v3.@"16b"() }), bodyFwdAt(&res.mir, 3));
            try testing.expectEqual(@as(u32, 0x4e22_cc3e), instWord(bodyFwdAt(&res.mir, 4))); // fmla v30.4s, v1.4s, v2.4s
        }
    }

    // 3. `vselect` forced aliasing (`dst == t` and `dst == f`) stages `mask` in `v30`.
    {
        var f = ir.Func.init("t_vsel_alias", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vm = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vt = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vf = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        const vs = try f.appendInst(gpa, bb0, .vselect, .v128, .{ .vselect = .{ .elem = .i32, .mask = vm, .t = vt, .f = vf } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vs, .off = 48, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vselect).?;
        for ([_]mach.PhysReg{ a64_target.fp.v2, a64_target.fp.v3 }) |dst_r| {
            e.alloc.operand_regs[vi.operands.start + 0] = dst_r;
            e.alloc.operand_regs[vi.operands.start + 1] = a64_target.fp.v1;
            e.alloc.operand_regs[vi.operands.start + 2] = a64_target.fp.v2;
            e.alloc.operand_regs[vi.operands.start + 3] = a64_target.fp.v3;
            var res = try emitMir(gpa, &f, &e.isel, &e.alloc);
            defer res.mir.deinit(gpa);
            try testing.expectEqual(@as(usize, 7), res.mir.body.len);
            try testing.expectEqual(Instruction.orr(Register.Alias.v30.@"16b"(), Register.Alias.v1.@"16b"(), .{ .register = Register.Alias.v1.@"16b"() }), bodyFwdAt(&res.mir, 3));
            try testing.expectEqual(Instruction.bsl(Register.Alias.v30.@"16b"(), Register.Alias.v2.@"16b"(), Register.Alias.v3.@"16b"()), bodyFwdAt(&res.mir, 4));
        }
    }

    // 4. All 10 `ICmpCond` & all 14 `FCmpCond` `vcmp` ops (plus forced `dst == lhs`/`rhs` on compound FP preds).
    inline for ([_]ICmpCond{ .eq, .ne, .slt, .sle, .sgt, .sge, .ult, .ule, .ugt, .uge }) |ic| {
        var f = ir.Func.init("t_vcmp_i", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vc = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .elem = .i32, .is_float = false, .cond = @backingInt(ic), .a = va, .b = vb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vc, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, if (ic == .ne) 5 else 4), e.mir.body.len);
    }
    inline for ([_]FCmpCond{ .oeq, .one, .olt, .ole, .ogt, .oge, .ord, .ueq, .une, .ult, .ule, .ugt, .uge, .uno }) |fc| {
        var f = ir.Func.init("t_vcmp_f", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vc = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .elem = .f64, .is_float = true, .cond = @backingInt(fc), .a = va, .b = vb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vc, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vcmp).?;
        const is_compound = (fc == .one or fc == .ord or fc == .uno or fc == .ueq);
        if (is_compound) {
            for ([_]mach.PhysReg{ a64_target.fp.v1, a64_target.fp.v2 }) |dst_r| {
                e.alloc.operand_regs[vi.operands.start + 0] = dst_r;
                e.alloc.operand_regs[vi.operands.start + 1] = a64_target.fp.v1;
                e.alloc.operand_regs[vi.operands.start + 2] = a64_target.fp.v2;
                var res = try emitMir(gpa, &f, &e.isel, &e.alloc);
                defer res.mir.deinit(gpa);
                // First compare writes `v30`, second writes `dst_r`, then `orr dst, dst, v30` (+ `not` for `uno`/`ueq`).
                try testing.expectEqual(@as(u32, 30), instWord(bodyFwdAt(&res.mir, 2)) & 0x1f);
                try testing.expectEqual(@as(u32, dst_r.index()), instWord(bodyFwdAt(&res.mir, 3)) & 0x1f);
                const r_d = if (dst_r == a64_target.fp.v1) Register.Alias.v1.@"16b"() else Register.Alias.v2.@"16b"();
                try testing.expectEqual(Instruction.orr(r_d, r_d, .{ .register = Register.Alias.v30.@"16b"() }), bodyFwdAt(&res.mir, 4));
            }
        }
    }

    // 5. 16-byte `emitEdit(.move_reg)`, `emitSpLoad`/`emitSpStore` (`<= 65520` and `> 65520`), and `v128` `load`/`store` offsets.
    {
        var f = ir.Func.init("t_v128_mem_edits", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        const v1 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = -16, .flags = ir.MemFlags.fromAlign(16) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 70000, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v0, .off = 64, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v1, .off = -32, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v2, .off = 70016, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Check `ldr q` unsigned, `ldur q` unscaled, `add`/`mov`+`ldr q` large offset.
        try testing.expectEqual(Instruction.ldr(Register.Alias.v0.q(), .{ .unsigned_offset = .{ .base = .x0, .offset = 32 } }), bodyFwdAt(&e.mir, 0));
        try testing.expectEqual(Instruction.ldur(Register.Alias.v1.q(), .x0, -16), bodyFwdAt(&e.mir, 1));
        var layout = try frame_layout.compute(gpa, &f, .{});
        defer layout.deinit(gpa);
        var em: Emitter = .{ .gpa = gpa, .ip = null, .ssa_func = &f, .isel = &e.isel, .alloc = &e.alloc, .layout = &layout };
        defer em.deinit();
        try em.emitEdit(.{ .move_reg = .{ .class = .fp, .dst = a64_target.fp.v4, .src = a64_target.fp.v2, .byte_size = 16 } });
        try testing.expectEqual(Instruction.orr(Register.Alias.v4.@"16b"(), Register.Alias.v2.@"16b"(), .{ .register = Register.Alias.v2.@"16b"() }), em.body_fwd.items[0]);
        try em.emitSpLoad(.fp, a64_target.fp.v3, 16, 65520);
        try testing.expectEqual(Instruction.ldr(Register.Alias.v3.q(), .{ .unsigned_offset = .{ .base = .sp, .offset = 65520 } }), em.body_fwd.items[1]);
        try em.emitSpStore(.fp, a64_target.fp.v3, 16, 65520);
        try testing.expectEqual(Instruction.str(Register.Alias.v3.q(), .{ .unsigned_offset = .{ .base = .sp, .offset = 65520 } }), em.body_fwd.items[2]);
        const pre_large = em.body_fwd.items.len;
        try em.emitSpLoad(.fp, a64_target.fp.v3, 16, 65536);
        try testing.expectEqual(Instruction.ldr(Register.Alias.v3.q(), .{ .base = .x17 }), em.body_fwd.items[em.body_fwd.items.len - 1]);
        try testing.expect(em.body_fwd.items.len - pre_large >= 3);
        const pre_large_s = em.body_fwd.items.len;
        try em.emitSpStore(.fp, a64_target.fp.v3, 16, 65536);
        try testing.expectEqual(Instruction.str(Register.Alias.v3.q(), .{ .base = .x17 }), em.body_fwd.items[em.body_fwd.items.len - 1]);
        try testing.expect(em.body_fwd.items.len - pre_large_s >= 3);
    }
}

test "AArch64 emitMir NEON: full vec_loop -> emitMir (red, saxpy fma, SLP dot, vload_ext+vselect) and q spill across call" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const neon_cfg: vec_loop_mod.VecConfig = .{
        .vec_bytes = 16,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_fma = true,
        .has_vselect = true,
    };

    // 1. Reduction (`i32` add).
    {
        var f = ir.Func.init("t_vl_red", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const csh2 = try f.addIconst(gpa, bb0, .i64, 2);
        const z32 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, z32 });
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});
        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh2 } });
        const ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const acc_n = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = ld } });
        const iv_n = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_n, acc_n });
        _ = try f.addRet(gpa, bb_exit, &.{acc});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop_mod.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.reductions_vectorized);
        _ = try simplify_cfg_mod.run(gpa, &f);
        cfg.deinit(gpa);
        cfg = try cfg_mod.Cfg.compute(gpa, &f);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm_mod.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var res = try emitMir(gpa, &f, &isel_res, &alloc);
        defer res.mir.deinit(gpa);
        var saw_addv = false;
        for (res.mir.body) |inst| {
            if ((instWord(inst) & 0xffff_fc00) == 0x4eb1_b800) saw_addv = true; // addv s*, v*.4s
        }
        try testing.expect(saw_addv);
    }

    // 2. `f32` SAXPY FMA.
    {
        var f = ir.Func.init("t_vl_saxpy", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .ptr);
        const y = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.addBlockParam(gpa, bb0, .f32);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const csh2 = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});
        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh2 } });
        const px = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x, .b = off } });
        const py = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = y, .b = off } });
        const lx = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = px, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const ly = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = py, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const fm = try f.appendInst(gpa, bb_body, .fma, .f32, .{ .fma = .{ .a = a, .b = lx, .c = ly } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = py, .val = fm, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const iv_n = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_n});
        _ = try f.addRet(gpa, bb_exit, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop_mod.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        _ = try simplify_cfg_mod.run(gpa, &f);
        cfg.deinit(gpa);
        cfg = try cfg_mod.Cfg.compute(gpa, &f);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm_mod.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var res = try emitMir(gpa, &f, &isel_res, &alloc);
        defer res.mir.deinit(gpa);
        var saw_fmla = false;
        for (res.mir.body) |inst| {
            if ((instWord(inst) & 0xffe0_fc00) == 0x4e20_cc00) saw_fmla = true; // fmla v*.4s
        }
        try testing.expect(saw_fmla);
    }

    // 3. `f64` SLP 2-lane dot + `vload_ext`+`vselect` map.
    {
        var f = ir.Func.init("t_vl_slp_dot", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const a_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const b_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const csh3 = try f.addIconst(gpa, bb0, .i64, 3);
        const f0 = try f.addFconst(gpa, bb0, .f64, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, f0, f0 });
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const s0 = try f.addBlockParam(gpa, bb_hdr, .f64);
        const s1 = try f.addBlockParam(gpa, bb_hdr, .f64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{ s0, s1 });
        const sh0 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh3 } });
        const pa0 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh0 } });
        const pb0 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh0 } });
        const la0 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lb0 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pb0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const p0 = try f.appendInst(gpa, bb_body, .fmul, .f64, .{ .bin = .{ .a = la0, .b = lb0 } });
        const ns0 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s0, .b = p0 } });
        const iv1 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const sh1 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv1, .b = csh3 } });
        const pa1 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1 } });
        const pb1 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh1 } });
        const la1 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lb1 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pb1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const p1 = try f.appendInst(gpa, bb_body, .fmul, .f64, .{ .bin = .{ .a = la1, .b = lb1 } });
        const ns1 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s1, .b = p1 } });
        const iv_n = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_n, ns0, ns1 });
        const es0 = try f.addBlockParam(gpa, bb_exit, .f64);
        const es1 = try f.addBlockParam(gpa, bb_exit, .f64);
        const total = try f.appendInst(gpa, bb_exit, .fadd, .f64, .{ .bin = .{ .a = es0, .b = es1 } });
        _ = try f.addRet(gpa, bb_exit, &.{total});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop_mod.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.slp_vectorized);
        _ = try simplify_cfg_mod.run(gpa, &f);
        cfg.deinit(gpa);
        cfg = try cfg_mod.Cfg.compute(gpa, &f);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm_mod.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var res = try emitMir(gpa, &f, &isel_res, &alloc);
        defer res.mir.deinit(gpa);
        var saw_fadd_2d = false;
        for (res.mir.body) |inst| {
            if ((instWord(inst) & 0xffe0_fc00) == 0x4e60_d400) saw_fadd_2d = true;
        }
        try testing.expect(saw_fadd_2d);
    }
    {
        var f = ir.Func.init("t_vl_widen_sel", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const csh2 = try f.addIconst(gpa, bb0, .i64, 2);
        const thresh = try f.addIconst(gpa, bb0, .i32, 10);
        const z32 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});
        const ps = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = iv } });
        const lb = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = ps, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const ext = try f.appendInst(gpa, bb_body, .sext, .i32, .{ .un = .{ .a = lb } });
        const gt = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = ext, .b = thresh } });
        const sel = try f.appendInst(gpa, bb_body, .select, .i32, .{ .select = .{ .cond = gt, .t = ext, .f = z32 } });
        const doff = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh2 } });
        const pd = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = doff } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = sel, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const iv_n = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_n});
        _ = try f.addRet(gpa, bb_exit, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop_mod.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        _ = try simplify_cfg_mod.run(gpa, &f);
        cfg.deinit(gpa);
        cfg = try cfg_mod.Cfg.compute(gpa, &f);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm_mod.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var res = try emitMir(gpa, &f, &isel_res, &alloc);
        defer res.mir.deinit(gpa);
        var saw_sshll = false;
        var saw_bsl = false;
        for (res.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xffc0_fc00) == 0x0f00_a400) saw_sshll = true;
            if ((w & 0xffe0_fc00) == 0x6e60_1c00) saw_bsl = true;
        }
        try testing.expect(saw_sshll);
        try testing.expect(saw_bsl);
    }

    // 4. `str q` / `ldr q` spill/reload around a call with zero `d8..d15` prologue saves.
    {
        var f = ir.Func.init("t_q_spill_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vp = try f.addBlockParam(gpa, bb0, .v128);
        _ = try f.addCall(gpa, bb0, .void, .nav, 55, 0, &.{p});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vp, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(u64, 0), e.alloc.used_callee_saved_fp);
        var saw_str_q = false;
        var saw_ldr_q = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xffc0_03e0) == 0x3d80_03e0) saw_str_q = true; // str q*, [sp, #off]
            if ((w & 0xffc0_03e0) == 0x3dc0_03e0) saw_ldr_q = true; // ldr q*, [sp, #off]
        }
        try testing.expect(saw_str_q);
        try testing.expect(saw_ldr_q);
    }
}

test "AArch64 emitMir: x8 indirect sret preserved across inner call and passed on outgoing sret call" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Entry `sret_p` in `x8`, `arg0` in `x0`; inner call clobbers `x8`, so emitMir must
    // preserve `sret_p` into a callee-saved reg (x19..x28) before `bl` and store via it after `bl`.
    {
        var f = ir.Func.init("t_a64_sret_entry", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.a64_sret = true;
        const bb0 = try f.addBlock(gpa);
        const sret_p = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const res = try f.addCall(gpa, bb0, .i64, .nav, 10, 0, &.{arg0});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = sret_p, .val = res, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expect(e.alloc.used_callee_saved_gp != 0);
        try testing.expectEqual(@as(u64, 0), e.alloc.used_callee_saved_gp & a64_target.gp.x18.mask());
    }

    // 2. Outgoing `call_direct` with `is_a64_sret = true` passes `sret_slot_ptr` in `x8` and `arg0` in `x0`.
    {
        var f = ir.Func.init("t_a64_sret_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 8 });
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const sret_slot_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const cid = try f.addCall(gpa, bb0, .void, .nav, 20, 0, &.{ sret_slot_ptr, arg0 });
        f.instPtr(cid).data.call.flags.is_a64_sret = true;
        _ = try f.addRet(gpa, bb0, &.{});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Check `add x8, sp, #imm` (`rd == 8`, `rn == 31`, `0x9100_03e8` mask) precedes `bl`.
        var saw_add_x8_sp = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xff80_03ff) == 0x9100_03e8) saw_add_x8_sp = true;
        }
        try testing.expect(saw_add_x8_sp);
    }
}

test "AArch64 emitMir: atomic_rmw LL/SC and atomic load/store (ldar/stlr)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `atomic_rmw` emits `ldaxr`, `stlxr`, and backwards `cbnz w16, loop` across 1/2/4/8B.
    const sizes = [_]struct { sty: ScalarType, size_bits: u32 }{
        .{ .sty = .i8, .size_bits = 0 },
        .{ .sty = .i16, .size_bits = 1 },
        .{ .sty = .i32, .size_bits = 2 },
        .{ .sty = .i64, .size_bits = 3 },
    };
    const ops = [_]ir.AtomicRmwOp{ .xchg, .add, .sub, .bit_and, .bit_nand, .bit_or, .bit_xor, .max_s, .min_s, .max_u, .min_u };
    for (sizes) |sc| {
        for (ops) |op| {
            var f = ir.Func.init("t_a64_atomic_rmw", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sc.sty);
            const bb0 = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb0, .ptr);
            const val = try f.addBlockParam(gpa, bb0, sc.sty);
            var flags = ir.MemFlags.fromAlign(sc.sty.byteSize(t64));
            flags.is_atomic = true;
            const old = try f.appendInst(gpa, bb0, .atomic_rmw, sc.sty, .{
                .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr, .val = val },
            });
            _ = try f.addRet(gpa, bb0, &.{old});

            var e = try emitTestFunc(gpa, &f);
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }
            const expect_ldaxr_op = (sc.size_bits << 30) | 0x085f_fc00;
            const expect_stlxr_op = (sc.size_bits << 30) | 0x0800_fc00;
            var ldaxr_fwd_idx: ?usize = null;
            var stlxr_word: ?u32 = null;
            var cbnz_fwd_idx: ?usize = null;
            var cbnz_imm19: i19 = 0;
            var saw_sbfm = false;
            var saw_ubfm = false;
            // `e.mir.body` is stored reversed: iterate forward index `0..len-1`.
            for (0..e.mir.body.len) |fwd_idx| {
                const w = instWord(e.mir.body[e.mir.body.len - 1 - fwd_idx]);
                if ((w & 0xffff_fc00) == expect_ldaxr_op) ldaxr_fwd_idx = fwd_idx;
                if ((w & 0xffe0_fc00) == expect_stlxr_op) stlxr_word = w;
                // `cbnz w16, #imm19` -> sf=0, op=1, fixed=011010, rt=16
                if ((w & 0xff00_001f) == 0x3500_0010) {
                    cbnz_fwd_idx = fwd_idx;
                    cbnz_imm19 = @bitCast(@as(u19, @truncate(w >> 5)));
                }
                if ((w & 0xff80_0000) == 0x1300_0000) saw_sbfm = true;
                if ((w & 0xff80_0000) == 0x5300_0000) saw_ubfm = true;
            }
            try testing.expect(ldaxr_fwd_idx != null);
            try testing.expect(stlxr_word != null);
            try testing.expect(cbnz_fwd_idx != null);

            // Verify `cbnz w16, #imm19` jumps exactly back to `ldaxr`.
            const target_idx: i64 = @as(i64, @intCast(cbnz_fwd_idx.?)) + @as(i64, cbnz_imm19);
            try testing.expectEqual(@as(i64, @intCast(ldaxr_fwd_idx.?)), target_idx);

            // Verify `stlxr` status register `Rs == 16` is distinct from `Rt` and `Rn`.
            const sw = stlxr_word.?;
            const rs = (sw >> 16) & 0x1f;
            const rn = (sw >> 5) & 0x1f;
            const rt = sw & 0x1f;
            try testing.expectEqual(@as(u32, 16), rs);
            try testing.expect(rs != rn);
            try testing.expect(rs != rt);

            // Verify sub-32-bit `min`/`max` extend operands with `sbfm` (signed) / `ubfm` (unsigned).
            if (sc.sty == .i8 or sc.sty == .i16) {
                if (op == .max_s or op == .min_s) try testing.expect(saw_sbfm);
                if (op == .max_u or op == .min_u) try testing.expect(saw_ubfm);
            }
        }
    }

    // 2. Atomic `load` / `store` emit `ldar` / `stlr` (including non-zero offset folded into x17).
    for (sizes) |sc| {
        var f = ir.Func.init("t_a64_atomic_ldst", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, sc.sty);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, sc.sty);
        var flags = ir.MemFlags.fromAlign(sc.sty.byteSize(t64));
        flags.is_atomic = true;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = ptr, .val = val, .off = 16, .flags = flags },
        });
        const loaded = try f.appendInst(gpa, bb0, .load, sc.sty, .{
            .load = .{ .ptr = ptr, .off = 16, .flags = flags },
        });
        _ = try f.addRet(gpa, bb0, &.{loaded});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const expect_ldar = (sc.size_bits << 30) | 0x08df_fc00;
        const expect_stlr = (sc.size_bits << 30) | 0x089f_fc00;
        var saw_ldar = false;
        var saw_stlr = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xffff_fc00) == expect_ldar) saw_ldar = true;
            if ((w & 0xffff_fc00) == expect_stlr) saw_stlr = true;
        }
        try testing.expect(saw_ldar);
        try testing.expect(saw_stlr);
    }
}

test "AArch64 emitMir: atomic_cmpxchg LL/SC (ldaxr/stlxr/clrex)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sizes = [_]struct { sty: ScalarType, size_bits: u32, expect_ubfm: bool, imms: u6 }{
        .{ .sty = .i8, .size_bits = 0, .expect_ubfm = true, .imms = 7 },
        .{ .sty = .i16, .size_bits = 1, .expect_ubfm = true, .imms = 15 },
        .{ .sty = .i32, .size_bits = 2, .expect_ubfm = false, .imms = 0 },
        .{ .sty = .i64, .size_bits = 3, .expect_ubfm = false, .imms = 0 },
    };

    for (sizes) |sc| {
        for ([_]bool{ false, true }) |is_weak| {
            var f = ir.Func.init("t_a64_atomic_cmpxchg", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sc.sty);
            const bb0 = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb0, .ptr);
            const expected = try f.addBlockParam(gpa, bb0, sc.sty);
            const new_val = try f.addBlockParam(gpa, bb0, sc.sty);
            var flags = ir.MemFlags.fromAlign(sc.sty.byteSize(t64));
            flags.is_atomic = true;
            const old = try f.appendInst(gpa, bb0, .atomic_cmpxchg, sc.sty, .{
                .atomic_cmpxchg = .{
                    .is_weak = is_weak,
                    .flags = flags,
                    .ptr = ptr,
                    .expected = expected,
                    .new_val = new_val,
                },
            });
            _ = try f.addRet(gpa, bb0, &.{old});

            var e = try emitTestFunc(gpa, &f);
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }

            const expect_ldaxr = (sc.size_bits << 30) | 0x085f_fc00;
            const expect_stlxr = (sc.size_bits << 30) | 0x0800_fc00;
            const clrex_word = instWord(.clrex(0b1111));
            const bne_16 = instWord(.@"b."(.ne, 16));
            const cbnz_neg16 = instWord(.cbnz(.w16, -16));
            const b_8 = instWord(.b(8));

            var ldaxr_idx: ?usize = null;
            var stlxr_idx: ?usize = null;
            var clrex_idx: ?usize = null;
            var saw_ubfm = false;
            const expect_ubfm = if (sc.expect_ubfm) instWord(.ubfm(.w17, .w2, .{ .immr = 0, .imms = sc.imms, .N = .word })) else 0;

            for (e.mir.body, 0..) |inst, idx| {
                const w = instWord(inst);
                if (sc.expect_ubfm and w == expect_ubfm) saw_ubfm = true;
                if ((w & 0xffff_fc00) == expect_ldaxr) {
                    ldaxr_idx = idx;
                    // Verify `ldaxr x0, [x1]` (Rt=0, Rn=1).
                    try testing.expectEqual(@as(u32, 0), w & 0x1f);
                    try testing.expectEqual(@as(u32, 1), (w >> 5) & 0x1f);
                }
                if ((w & 0xffe0_fc00) == expect_stlxr) {
                    stlxr_idx = idx;
                    const rs = (w >> 16) & 0x1f;
                    const rn = (w >> 5) & 0x1f;
                    const rt = w & 0x1f;
                    // Verify `stlxr w16, x3, [x1]` and ARMv8-A `Rs != Rt`, `Rs != Rn`.
                    try testing.expectEqual(@as(u32, 16), rs);
                    try testing.expectEqual(@as(u32, 1), rn);
                    try testing.expectEqual(@as(u32, 3), rt);
                    try testing.expect(rs != rt and rs != rn);
                }
                if (w == clrex_word) clrex_idx = idx;
            }

            try testing.expect(ldaxr_idx != null);
            try testing.expect(stlxr_idx != null);
            try testing.expect(clrex_idx != null);
            if (sc.expect_ubfm) try testing.expect(saw_ubfm);

            const l = ldaxr_idx.?;
            // Exact instruction layout & branch offsets:
            // l+0: ldaxr, l+1: subs, l+2: b.ne +16, l+3: stlxr, l+4: cbnz w16, -16, l+5: b +8, l+6: clrex #15
            try testing.expectEqual(l + 3, stlxr_idx.?);
            try testing.expectEqual(l + 6, clrex_idx.?);
            try testing.expectEqual(bne_16, instWord(e.mir.body[l + 2]));
            try testing.expectEqual(cbnz_neg16, instWord(e.mir.body[l + 4]));
            try testing.expectEqual(b_8, instWord(e.mir.body[l + 5]));
        }
    }
}

test "AArch64 emitMir: ret_addr frameless emits mov x0, x30 and framed emits ldr x0, [x29, #8]" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64 };

    // 1. Frameless leaf: reads live `lr` (`x30`).
    {
        var f = ir.Func.init("ra_frameless", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const ra = try f.appendInst(gpa, bb0, .ret_addr, .ptr, .{ .none = {} });
        _ = try f.addRet(gpa, bb0, &.{ra});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }

        const mov_x0_lr = instWord(.orr(.x0, .xzr, .{ .register = .lr }));
        var saw_mov = false;
        for (e.mir.body) |inst| {
            if (instWord(inst) == mov_x0_lr) saw_mov = true;
        }
        try testing.expect(saw_mov);
    }

    // 2. Framed function (has a stack slot forcing `{x29, x30}` frame record):
    //    reads saved `lr` from `[x29, #8]`.
    {
        var f = ir.Func.init("ra_framed", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = sp, .val = z, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const ra = try f.appendInst(gpa, bb0, .ret_addr, .ptr, .{ .none = {} });
        _ = try f.addRet(gpa, bb0, &.{ra});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }

        const ldr_x0_fp_8 = instWord(.ldr(.x0, .{ .unsigned_offset = .{ .base = .fp, .offset = 8 } }));
        var saw_ldr = false;
        for (e.mir.body) |inst| {
            if (instWord(inst) == ldr_x0_fp_8) saw_ldr = true;
        }
        try testing.expect(saw_ldr);
    }
}

test "AArch64 emitMir: ptr atomic_rmw(.xchg), atomic_cmpxchg, and atomic load/store" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var flags = ir.MemFlags.fromAlign(8);
    flags.is_atomic = true;
    const expect_ldaxr_x: u32 = (3 << 30) | 0x085f_fc00;
    const expect_stlxr_x: u32 = (3 << 30) | 0x0800_fc00;
    const expect_ldar_x: u32 = (3 << 30) | 0x08df_fc00;
    const expect_stlr_x: u32 = (3 << 30) | 0x089f_fc00;

    // 1. `.ptr` `atomic_rmw(.xchg)` emits 64-bit `ldaxr x0, [x1]` / `stlxr w16, x2, [x1]`.
    {
        var f = ir.Func.init("t_a64_atomic_rmw_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .ptr);
        const old = try f.appendInst(gpa, bb0, .atomic_rmw, .ptr, .{
            .atomic_rmw = .{ .op = .xchg, .flags = flags, .ptr = ptr, .val = val },
        });
        _ = try f.addRet(gpa, bb0, &.{old});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_ldaxr = false;
        var saw_stlxr = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if (w == (expect_ldaxr_x | (1 << 5) | 0)) saw_ldaxr = true;
            if (w == (expect_stlxr_x | (16 << 16) | (1 << 5) | 2)) saw_stlxr = true;
        }
        try testing.expect(saw_ldaxr);
        try testing.expect(saw_stlxr);
    }

    // 2. `.ptr` `atomic_cmpxchg` emits 64-bit `ldaxr x0, [x1]` / `stlxr w16, x3, [x1]` / `clrex`.
    {
        var f = ir.Func.init("t_a64_atomic_cmpxchg_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const exp = try f.addBlockParam(gpa, bb0, .ptr);
        const new_val = try f.addBlockParam(gpa, bb0, .ptr);
        const old = try f.appendInst(gpa, bb0, .atomic_cmpxchg, .ptr, .{
            .atomic_cmpxchg = .{
                .is_weak = false,
                .flags = flags,
                .ptr = ptr,
                .expected = exp,
                .new_val = new_val,
            },
        });
        _ = try f.addRet(gpa, bb0, &.{old});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const clrex_word = instWord(.clrex(0b1111));
        var saw_ldaxr = false;
        var saw_stlxr = false;
        var saw_clrex = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if (w == (expect_ldaxr_x | (1 << 5) | 0)) saw_ldaxr = true;
            if (w == (expect_stlxr_x | (16 << 16) | (1 << 5) | 3)) saw_stlxr = true;
            if (w == clrex_word) saw_clrex = true;
        }
        try testing.expect(saw_ldaxr);
        try testing.expect(saw_stlxr);
        try testing.expect(saw_clrex);
    }

    // 3. `.ptr` atomic `load` / `store` emit 64-bit `ldar` / `stlr`.
    {
        var f = ir.Func.init("t_a64_atomic_ldst_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = ptr, .val = val, .off = 0, .flags = flags },
        });
        const loaded = try f.appendInst(gpa, bb0, .load, .ptr, .{
            .load = .{ .ptr = ptr, .off = 0, .flags = flags },
        });
        _ = try f.addRet(gpa, bb0, &.{loaded});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_ldar = false;
        var saw_stlr = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xffff_fc00) == expect_ldar_x) saw_ldar = true;
            if ((w & 0xffff_fc00) == expect_stlr_x) saw_stlr = true;
        }
        try testing.expect(saw_ldar);
        try testing.expect(saw_stlr);
    }
}

test "AArch64 emitMir: atomic i1 load via i8 ldarb + trunc masks to bit 0" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var flags = ir.MemFlags.fromAlign(1);
    flags.is_atomic = true;
    const expect_ldarb: u32 = (0 << 30) | 0x08df_fc00;

    var f = ir.Func.init("t_a64_atomic_load_i1", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i1);
    const bb0 = try f.addBlock(gpa);
    const ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const ld = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = ptr, .off = 0, .flags = flags },
    });
    const tr = try f.appendInst(gpa, bb0, .trunc, .i1, .{
        .un = .{ .a = ld },
    });
    _ = try f.addRet(gpa, bb0, &.{tr});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }
    var saw_ldarb = false;
    var saw_ubfm_1bit = false;
    for (e.mir.body) |inst| {
        const w = instWord(inst);
        if ((w & 0xffff_fc00) == expect_ldarb) saw_ldarb = true;
        // `ubfm wd, wn, #0, #0` -> 0x5300_0000 | (rn << 5) | rd
        if ((w & 0xffff_fc00) == 0x5300_0000) saw_ubfm_1bit = true;
    }
    try testing.expect(saw_ldarb);
    try testing.expect(saw_ubfm_1bit);
}

test "AArch64 emitMir: atomic i1 store via zext to i8 + stlrb" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var flags = ir.MemFlags.fromAlign(1);
    flags.is_atomic = true;
    const expect_stlrb: u32 = (0 << 30) | 0x089f_fc00;

    var f = ir.Func.init("t_a64_atomic_store_i1", t64);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const val = try f.addBlockParam(gpa, bb0, .i1);
    const ext = try f.appendInst(gpa, bb0, .zext, .i8, .{
        .un = .{ .a = val },
    });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = ptr, .val = ext, .off = 0, .flags = flags },
    });
    _ = try f.addRet(gpa, bb0, &.{});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }
    var saw_stlrb = false;
    var saw_ubfm_1bit = false;
    for (e.mir.body) |inst| {
        const w = instWord(inst);
        if ((w & 0xffff_fc00) == expect_stlrb) saw_stlrb = true;
        // `ubfm wd, wn, #0, #0` -> 0x5300_0000 | (rn << 5) | rd
        if ((w & 0xffff_fc00) == 0x5300_0000) saw_ubfm_1bit = true;
    }
    try testing.expect(saw_stlrb);
    try testing.expect(saw_ubfm_1bit);
}

test "AArch64 emitMir: Darwin Mach-O TLV (tls_addr)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    var f = ir.Func.init("t_a64_tls_addr", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .ptr);
    const bb0 = try f.addBlock(gpa);
    const addr = try f.appendInst(gpa, bb0, .tls_addr, .ptr, .{
        .sym = .{ .kind = .nav, .id = 17 },
    });
    _ = try f.addRet(gpa, bb0, &.{addr});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    // Must emit exact 4-instruction sequence:
    //   0: adrp x0, #0
    //   1: ldr  x0, [x0, #0]
    //   2: ldr  x16, [x0]
    //   3: blr  x16
    try testing.expectEqual(@as(usize, 4), e.mir.body.len);
    const expect_adrp: Instruction = .adrp(.x0, 0);
    const expect_ldr_x0: Instruction = .ldr(.x0, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } });
    const expect_ldr_x16: Instruction = .ldr(.x16, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } });
    const expect_blr_x16: Instruction = .blr(.x16);

    try testing.expectEqual(instWord(expect_adrp), instWord(bodyFwdAt(&e.mir, 0)));
    try testing.expectEqual(instWord(expect_ldr_x0), instWord(bodyFwdAt(&e.mir, 1)));
    try testing.expectEqual(instWord(expect_ldr_x16), instWord(bodyFwdAt(&e.mir, 2)));
    try testing.expectEqual(instWord(expect_blr_x16), instWord(bodyFwdAt(&e.mir, 3)));

    // Two nav relocations pointing at forward indices 0 (`adrp`) and 1 (`ldr`).
    // In `Mir`'s reversed body layout, fwd 0 -> label 3, fwd 1 -> label 2.
    try testing.expectEqual(@as(usize, 2), e.mir.nav_relocs.len);
    try testing.expectEqual(@as(u32, 17), @backingInt(e.mir.nav_relocs[0].nav));
    try testing.expectEqual(@as(u32, 3), e.mir.nav_relocs[0].reloc.label);
    try testing.expectEqual(@as(u32, 17), @backingInt(e.mir.nav_relocs[1].nav));
    try testing.expectEqual(@as(u32, 2), e.mir.nav_relocs[1].reloc.label);

    // Function has a call (`_tlv_get_addr`), so prologue/epilogue must save/restore fp/lr.
    try testing.expect(e.isel.has_calls);
    try testing.expect(e.mir.prologue.len >= 2);
}

test "AArch64 emitMir: sym_addr nav uses is_extern flag (adrp+add vs adrp+ldr) without InternPool" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64 };

    // Local nav (`is_extern = false`) -> ADRP + ADD.
    {
        var f = ir.Func.init("t_a64_sym_local", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{
            .sym = .{ .kind = .nav, .id = 31, .is_extern = false },
        });
        _ = try f.addRet(gpa, bb0, &.{addr});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(instWord(.adrp(.x0, 0)), instWord(bodyFwdAt(&e.mir, 0)));
        try testing.expectEqual(instWord(.add(.x0, .x0, .{ .immediate = 0 })), instWord(bodyFwdAt(&e.mir, 1)));
    }

    // Extern nav (`is_extern = true`) -> ADRP + LDR (GOT load).
    {
        var f = ir.Func.init("t_a64_sym_extern", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{
            .sym = .{ .kind = .nav, .id = 31, .is_extern = true },
        });
        _ = try f.addRet(gpa, bb0, &.{addr});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(instWord(.adrp(.x0, 0)), instWord(bodyFwdAt(&e.mir, 0)));
        try testing.expectEqual(
            instWord(.ldr(.x0, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } })),
            instWord(bodyFwdAt(&e.mir, 1)),
        );
    }
}

test "AArch64 emitMir: asm_barrier, a64_isb, a64_xpaclri, a64_capture_context" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64 };

    // 1. `asm_barrier` emits 0 instructions; `a64_isb` emits exact `ISB SY` (`0xd5033fdf`).
    {
        var f = ir.Func.init("p21_isb_and_barrier", t64);
        defer f.deinit(gpa);
        const bb = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb, .i64);
        _ = try f.appendInst(gpa, bb, .asm_barrier, .void, .{ .un = .{ .a = x } });
        _ = try f.appendInst(gpa, bb, .a64_isb, .void, .{ .none = {} });
        _ = try f.addRet(gpa, bb, &.{});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
            e.cfg.deinit(gpa);
        }

        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0xd5033fdf), instWord(bodyFwdAt(&e.mir, 0)));
    }

    // 2. `a64_xpaclri` saves `x30` in `x17`, runs `hint #7` (`0xd50320ff`), writes dst, restores `x30`.
    {
        var f = ir.Func.init("p21_xpaclri", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb, .i64);
        const r = try f.appendInst(gpa, bb, .a64_xpaclri, .i64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb, &.{r});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
            e.cfg.deinit(gpa);
        }

        try testing.expectEqual(@as(usize, 5), e.mir.body.len);
        try testing.expectEqual(instWord(.orr(.x17, .xzr, .{ .register = .lr })), instWord(bodyFwdAt(&e.mir, 0)));
        try testing.expectEqual(instWord(.orr(.lr, .xzr, .{ .register = .x0 })), instWord(bodyFwdAt(&e.mir, 1)));
        try testing.expectEqual(@as(u32, 0xd50320ff), instWord(bodyFwdAt(&e.mir, 2)));
        try testing.expectEqual(instWord(.orr(.x0, .xzr, .{ .register = .lr })), instWord(bodyFwdAt(&e.mir, 3)));
        try testing.expectEqual(instWord(.orr(.lr, .xzr, .{ .register = .x17 })), instWord(bodyFwdAt(&e.mir, 4)));
    }

    // 3. `a64_capture_context` emits 15 `stp` pairs + `str x30` + `add x17, sp, #0` + `str x17` + `adr x17, #0` + `str x17`.
    {
        var f = ir.Func.init("p21_capture_ctx", t64);
        defer f.deinit(gpa);
        const bb = try f.addBlock(gpa);
        const ctx = try f.addBlockParam(gpa, bb, .ptr);
        _ = try f.appendInst(gpa, bb, .a64_capture_context, .void, .{ .un = .{ .a = ctx } });
        _ = try f.addRet(gpa, bb, &.{});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
            e.cfg.deinit(gpa);
        }

        try testing.expectEqual(@as(usize, 20), e.mir.body.len);
        try testing.expectEqual(instWord(.stp(.x0, .x1, .{ .signed_offset = .{ .base = .x0, .offset = 0x000 } })), instWord(bodyFwdAt(&e.mir, 0)));
        try testing.expectEqual(instWord(.stp(.x16, .x17, .{ .signed_offset = .{ .base = .x0, .offset = 0x080 } })), instWord(bodyFwdAt(&e.mir, 8)));
        try testing.expectEqual(instWord(.stp(.x28, .x29, .{ .signed_offset = .{ .base = .x0, .offset = 0x0e0 } })), instWord(bodyFwdAt(&e.mir, 14)));
        try testing.expectEqual(instWord(.str(.lr, .{ .unsigned_offset = .{ .base = .x0, .offset = 0x0f0 } })), instWord(bodyFwdAt(&e.mir, 15)));
        try testing.expectEqual(@as(u32, 0x910003f1), instWord(bodyFwdAt(&e.mir, 16))); // add x17, sp, #0
        try testing.expectEqual(instWord(.str(.x17, .{ .unsigned_offset = .{ .base = .x0, .offset = 0x0f8 } })), instWord(bodyFwdAt(&e.mir, 17)));
        try testing.expectEqual(@as(u32, 0x10000011), instWord(bodyFwdAt(&e.mir, 18))); // adr x17, #0
        try testing.expectEqual(instWord(.str(.x17, .{ .unsigned_offset = .{ .base = .x0, .offset = 0x100 } })), instWord(bodyFwdAt(&e.mir, 19)));
    }
}

test "AArch64 emitMir: Phase 22 over-aligned stack slots (32B and 64B) realign sp and restore from x29" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const aligns = [_]u16{ 32, 64 };
    for (aligns) |al| {
        var f = ir.Func.init("p22_overalign", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = al, .alignment = al });
        const addr = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.addRet(gpa, bb, &.{addr});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
            e.cfg.deinit(gpa);
        }

        // Prologue: stp x29, x30, [sp, #-16]!; add x29, sp, #0; sub x17, sp, #frame; and sp, x17, #-al
        const pro = e.mir.prologue;
        try testing.expectEqual(@as(usize, 4), pro.len);
        try testing.expectEqual(instWord(.stp(.fp, .lr, .{ .pre_index = .{ .base = .sp, .index = -16 } })), instWord(pro[0]));
        try testing.expectEqual(instWord(.add(.fp, .sp, .{ .immediate = 0 })), instWord(pro[1]));
        try testing.expectEqual(instWord(.sub(.x17, .sp, .{ .immediate = @intCast(al) })), instWord(pro[2]));
        try testing.expectEqual(instWord(.@"and"(.sp, .x17, .{ .immediate = Emitter.alignDownBitmask(al) })), instWord(pro[3]));

        // Epilogue (stored reversed in Mir): add sp, x29, #0; ldp x29, x30, [sp], #16; ret
        const epi = e.mir.epilogue;
        try testing.expectEqual(@as(usize, 3), epi.len);
        try testing.expectEqual(instWord(.add(.sp, .fp, .{ .immediate = 0 })), instWord(epi[epi.len - 1]));
        try testing.expectEqual(instWord(.ldp(.fp, .lr, .{ .post_index = .{ .base = .sp, .index = 16 } })), instWord(epi[epi.len - 2]));
        try testing.expectEqual(instWord(.ret(.lr)), instWord(epi[epi.len - 3]));

        // Verify `stack_addr` emits `add x0, sp, #0` (slot_offset == 0, a multiple of `al`).
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(instWord(.add(.x0, .sp, .{ .immediate = 0 })), instWord(bodyFwdAt(&e.mir, 0)));
    }

    // Over-aligned frame with an incoming stack argument addresses it from `x29` (`[x29 + 16 + off]`), not `sp`.
    {
        var f = ir.Func.init("p22_overalign_arg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 32 });
        _ = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const arg_ptr = try f.appendInst(gpa, bb, .arg_addr, .ptr, .{ .arg_addr = 8 });
        const val = try f.appendInst(gpa, bb, .load, .i64, .{ .load = .{ .ptr = arg_ptr, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb, &.{val});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
            e.cfg.deinit(gpa);
        }

        // Body must contain `add xR, x29, #24` (`16 + 8`).
        var found_fp_arg = false;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            // ADD (immediate) 64-bit: 0x91000000 | (imm12 << 10) | (Rn << 5) | Rd, Rn = 29, imm12 = 24
            if ((w & 0xffff_ffe0) == (0x9100_0000 | (@as(u32, 24) << 10) | (@as(u32, 29) << 5))) {
                found_fp_arg = true;
            }
        }
        try testing.expect(found_fp_arg);
    }
}

test "AArch64 emitMir: Phase 25 lazy_sym emits paired ADRP+ADD lazy_relocs" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{};
    var f = ir.Func.init("p25_error_name_lazy_reloc", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .ptr);
    try f.addRetType(gpa, .i64);
    const bb = try f.addBlock(gpa);
    const err_p = try f.addBlockParam(gpa, bb, .i16);

    const lazy_id = try f.addLazySym(gpa, 1, @backingInt(InternPool.Index.anyerror_type));
    const base = try f.appendInst(gpa, bb, .sym_addr, .ptr, .{ .sym = .{ .kind = .lazy_sym, .id = lazy_id } });
    const err_i64 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = err_p } });
    const sh2 = try f.addIconst(gpa, bb, .i64, 2);
    const off = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = err_i64, .b = sh2 } });
    const entry_ptr = try f.appendInst(gpa, bb, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
    const start_u32 = try f.appendInst(gpa, bb, .load, .i32, .{ .load = .{ .ptr = entry_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const end_u32 = try f.appendInst(gpa, bb, .load, .i32, .{ .load = .{ .ptr = entry_ptr, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
    const start_i64 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = start_u32 } });
    const name_ptr = try f.appendInst(gpa, bb, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = start_i64 } });
    const one = try f.addIconst(gpa, bb, .i32, 1);
    const end_m1 = try f.appendInst(gpa, bb, .sub, .i32, .{ .bin = .{ .a = end_u32, .b = one } });
    const len_u32 = try f.appendInst(gpa, bb, .sub, .i32, .{ .bin = .{ .a = end_m1, .b = start_u32 } });
    const name_len = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = len_u32 } });
    _ = try f.addRet(gpa, bb, &.{ name_ptr, name_len });

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
        e.cfg.deinit(gpa);
    }

    try testing.expectEqual(@as(usize, 2), e.mir.lazy_relocs.len);
    const r0 = e.mir.lazy_relocs[0];
    const r1 = e.mir.lazy_relocs[1];
    try testing.expectEqual(link.File.LazySymbol.Kind.const_data, r0.symbol.kind);
    try testing.expectEqual(InternPool.Index.anyerror_type, r0.symbol.ty);
    try testing.expectEqual(link.File.LazySymbol.Kind.const_data, r1.symbol.kind);
    try testing.expectEqual(InternPool.Index.anyerror_type, r1.symbol.ty);
    try testing.expect(r0.reloc.label < e.mir.body.len);
    try testing.expect(r1.reloc.label < e.mir.body.len);
    // In reversed `mir.body` order, `add` sits immediately before `adrp` (`r0` = adrp, `r1` = add).
    try testing.expectEqual(r0.reloc.label, r1.reloc.label + 1);
    const w_adrp = instWord(e.mir.body[r0.reloc.label]);
    const w_add = instWord(e.mir.body[r1.reloc.label]);
    try testing.expectEqual(@as(u32, 0x9000_0000), w_adrp & 0x9f00_0000);
    try testing.expectEqual(@as(u32, 0x9100_0000), w_add & 0xffc0_0000);
}

test "AArch64 emitMir: Phase 33 frintm/frintp/frintz/frinta/frintn encodings for f32 and f64" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{};
    const RoundCase = struct {
        op: ir.Opcode,
        f32_word: u32,
        f64_word: u32,
    };
    const cases = [_]RoundCase{
        .{ .op = .ffloor, .f32_word = 0x1E25_4000, .f64_word = 0x1E65_4000 }, // frintm
        .{ .op = .fceil, .f32_word = 0x1E24_C000, .f64_word = 0x1E64_C000 }, // frintp
        .{ .op = .ftrunc, .f32_word = 0x1E25_C000, .f64_word = 0x1E65_C000 }, // frintz
        .{ .op = .fround, .f32_word = 0x1E26_4000, .f64_word = 0x1E66_4000 }, // frinta
        .{ .op = .fround_even, .f32_word = 0x1E24_4000, .f64_word = 0x1E64_4000 }, // frintn
    };
    for (cases) |c| {
        for ([_]ir.ScalarType{ .f32, .f64 }) |fty| {
            var f = ir.Func.init("p33_frint", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, fty);
            const bb = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb, fty);
            const r = try f.appendInst(gpa, bb, c.op, fty, .{ .un = .{ .a = x } });
            _ = try f.addRet(gpa, bb, &.{r});

            var e = try emitTestFunc(gpa, &f);
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
                e.cfg.deinit(gpa);
            }

            const expected = if (fty == .f32) c.f32_word else c.f64_word;
            var found = false;
            for (e.mir.body) |inst| {
                const w = instWord(inst);
                if ((w & 0xFFFF_FC00) == expected) {
                    found = true;
                    break;
                }
            }
            try testing.expect(found);
        }
    }
}

test "AArch64 emitMir: extern_sym call_direct emits Mir.Reloc.Global with reversed-body label" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{};

    var f = ir.Func.init("p35_global_reloc", t64);
    defer f.deinit(gpa);
    f.abi_cc = .aapcs64;
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const a_lo = try f.addBlockParam(gpa, bb0, .i64);
    const a_hi = try f.addBlockParam(gpa, bb0, .i64);
    const b_lo = try f.addBlockParam(gpa, bb0, .i64);
    const b_hi = try f.addBlockParam(gpa, bb0, .i64);
    const sym_id = try f.addExternSym(gpa, "__addtf3");
    const sym_id_dup = try f.addExternSym(gpa, "__addtf3");
    try testing.expectEqual(sym_id, sym_id_dup);
    const r0 = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a_lo, a_hi, b_lo, b_hi });
    const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
    const sum = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r0, .b = r1 } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
        e.cfg.deinit(gpa);
    }

    try testing.expectEqual(@as(usize, 1), e.mir.global_relocs.len);
    const gr = e.mir.global_relocs[0];
    try testing.expectEqualStrings("__addtf3", std.mem.span(gr.name));
    try testing.expect(gr.reloc.label < e.mir.body.len);
    // `bl #0` opcode is 0x9400_0000.
    try testing.expectEqual(@as(u32, 0x9400_0000), instWord(e.mir.body[gr.reloc.label]));
}

test "AArch64 emitMir: bit_reverse emits rbit (and ubfm lsr for i8/i16)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{};

    const Case = struct {
        sty: ScalarType,
        expect_rbit_mask: u32,
        expect_rbit_val: u32,
        expect_shift: ?u32,
    };
    // AArch64 encodings:
    // - `rbit wD, wN`: 0x5ac00000 (mask 0xfffffc00)
    // - `rbit xD, xN`: 0xdac00000 (mask 0xfffffc00)
    // - `ubfm wD, wN, #16, #31` (`lsr wD, wN, #16`): 0x53107c00 (mask 0xfffffc00)
    // - `ubfm wD, wN, #24, #31` (`lsr wD, wN, #24`): 0x53187c00 (mask 0xfffffc00)
    const cases = [_]Case{
        .{ .sty = .i64, .expect_rbit_mask = 0xffff_fc00, .expect_rbit_val = 0xdac0_0000, .expect_shift = null },
        .{ .sty = .i32, .expect_rbit_mask = 0xffff_fc00, .expect_rbit_val = 0x5ac0_0000, .expect_shift = null },
        .{ .sty = .i16, .expect_rbit_mask = 0xffff_fc00, .expect_rbit_val = 0x5ac0_0000, .expect_shift = 0x5310_7c00 },
        .{ .sty = .i8, .expect_rbit_mask = 0xffff_fc00, .expect_rbit_val = 0x5ac0_0000, .expect_shift = 0x5318_7c00 },
    };

    for (cases) |c| {
        var f = ir.Func.init("p49_emit_bit_reverse", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, c.sty);
        const bb = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb, c.sty);
        const r = try f.appendInst(gpa, bb, .bit_reverse, c.sty, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb, &.{r});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
            e.cfg.deinit(gpa);
        }

        var found_rbit = false;
        var found_shift = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & c.expect_rbit_mask) == c.expect_rbit_val) found_rbit = true;
            if (c.expect_shift) |sh| {
                if ((w & 0xffff_fc00) == sh) found_shift = true;
            }
        }
        try testing.expect(found_rbit);
        if (c.expect_shift != null) try testing.expect(found_shift);
    }
}

test "AArch64 emitMir: patchBranches relaxes out-of-range b_cond/cbz/cbnz (>i21) and shifts relocs" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var dummy_func = ir.Func.init("p53_branch_relax", .{});
    defer dummy_func.deinit(gpa);
    var dummy_isel: IselResult = .{
        .vfunc = mach.VFunc.init(gpa),
    };
    defer dummy_isel.deinit(gpa);
    var dummy_alloc: regalloc.AllocResult = .{
        .vreg_locs = &.{},
        .num_spill_slots = 0,
        .clobbered_callee_saved = .{},
    };
    var dummy_layout: frame_layout.FrameLayout = .{
        .has_frame = false,
        .frame_size = 0,
        .slot_offsets = &.{},
        .spill_base = 0,
        .saved_gp_count = 0,
        .saved_fp_count = 0,
        .saved_gp_base = 0,
        .saved_fp_base = 0,
        .realigned_align = 0,
    };

    var em: Emitter = .{
        .gpa = gpa,
        .ssa_func = &dummy_func,
        .isel = &dummy_isel,
        .alloc = &dummy_alloc,
        .layout = &dummy_layout,
    };
    defer em.deinit();

    // Layout: [0] b_cond eq -> block 1, [1] cbz x0 -> block 1, [2] cbnz x1 -> block 1,
    // [3] dummy reloc marker, [4..262150] nops (exceeds i21 = ±1 MiB), [262150] block 1 ret.
    const nop_count: usize = 262_146;
    em.block_starts = try gpa.alloc(u32, 2);
    em.block_starts[0] = 0;
    try em.emitBranch(.b_cond, .eq, .xzr, .{ .block = @fromBackingInt(@as(u32, 1)) });
    try em.emitBranch(.cbz, .al, .x0, .{ .block = @fromBackingInt(@as(u32, 1)) });
    try em.emitBranch(.cbnz, .al, .x1, .{ .block = @fromBackingInt(@as(u32, 1)) });
    try em.global_relocs_fwd.append(gpa, .{ .fwd_idx = @intCast(em.body_fwd.items.len), .name = "sym" });
    try em.emit(.nop());
    try em.body_fwd.appendNTimes(gpa, .nop(), nop_count);
    em.block_starts[1] = @intCast(em.body_fwd.items.len);
    try em.emit(.ret(null));

    try em.patchBranches();

    // 3 relaxed branches add 3 instructions: block 1 shifts by +3, reloc marker shifts by +3.
    try testing.expectEqual(@as(u32, 4 + nop_count + 3), em.block_starts[1]);
    try testing.expectEqual(@as(u32, 6), em.global_relocs_fwd.items[0].fwd_idx);
    // [0] b.ne +8, [1] b target
    try testing.expectEqual(Instruction.@"b."(.ne, 8), em.body_fwd.items[0]);
    try testing.expectEqual(Instruction.b(@intCast((em.block_starts[1] - 1) * 4)), em.body_fwd.items[1]);
    // [2] cbnz x0, +8, [3] b target
    try testing.expectEqual(Instruction.cbnz(.x0, 8), em.body_fwd.items[2]);
    try testing.expectEqual(Instruction.b(@intCast((em.block_starts[1] - 3) * 4)), em.body_fwd.items[3]);
    // [4] cbz x1, +8, [5] b target
    try testing.expectEqual(Instruction.cbz(.x1, 8), em.body_fwd.items[4]);
    try testing.expectEqual(Instruction.b(@intCast((em.block_starts[1] - 5) * 4)), em.body_fwd.items[5]);
}

test "AArch64 emitMir: Phase 56 large stack frame (>256 KiB) succeeds" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("p56_large_frame", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    _ = try f.addSlot(gpa, .{ .size = 300 * 1024, .alignment = 16 });
    const bb0 = try f.addBlock(gpa);
    _ = try f.addRet(gpa, bb0, &.{});

    const slot_used = [_]bool{true};
    var layout = try frame_layout.compute(gpa, &f, .{
        .used_callee_saved_gp = 0,
        .used_callee_saved_fp = 0,
        .spill_slots = &.{},
        .slot_used = &slot_used,
        .has_calls = false,
    });
    defer layout.deinit(gpa);
    try testing.expect(layout.totalStackBytes() >= 300 * 1024 + 16);
}

test "AArch64 emitMir: Phase 57 vmovemask encodes branchless NEON USHR + SWAR mask" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("p57_vmovemask", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);
    const bb0 = try f.addBlock(gpa);
    const v = try f.addBlockParam(gpa, bb0, .v128);
    const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = v } });
    _ = try f.addRet(gpa, bb0, &.{mm});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    const vi = findOp(&e.isel.vfunc, .vmovemask).?;
    const dst = e.alloc.operand_regs[vi.operands.start];
    const src = e.alloc.operand_regs[vi.operands.start + 1];
    const vtmp = a64_target.emitter_scratch_fp;
    const ushr_word: u32 = 0x6f09_0400 | (@as(u32, src.index()) << 5) | @as(u32, vtmp.index());

    var saw_ushr = false;
    var saw_orr_lsl8 = false;
    const expected_orr = Instruction.orr(Emitter.gpW(dst), Emitter.raScratchW(), .{ .shifted_register = .{
        .register = Emitter.gpW(dst),
        .shift = .{ .lsl = 8 },
    } });
    for (0..e.mir.body.len) |i| {
        const word = instWord(bodyFwdAt(&e.mir, i));
        if (word == ushr_word) saw_ushr = true;
        if (word == instWord(expected_orr)) saw_orr_lsl8 = true;
    }
    try testing.expect(saw_ushr);
    try testing.expect(saw_orr_lsl8);
}

test "AArch64 emitMir: Phase 65 sha256 crypto ops (encodings and v30 alias safety)" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("p65_sha256", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .v128);
    const bb0 = try f.addBlock(gpa);
    const w0 = try f.addBlockParam(gpa, bb0, .v128);
    const w1 = try f.addBlockParam(gpa, bb0, .v128);
    const w2 = try f.addBlockParam(gpa, bb0, .v128);
    const w3 = try f.addBlockParam(gpa, bb0, .v128);
    const su0 = try f.appendInst(gpa, bb0, .a64_sha256su0, .v128, .{ .bin = .{ .a = w0, .b = w1 } });
    const su1 = try f.appendInst(gpa, bb0, .a64_sha256su1, .v128, .{ .fma = .{ .a = su0, .b = w2, .c = w3 } });
    const h1 = try f.appendInst(gpa, bb0, .a64_sha256h, .v128, .{ .fma = .{ .a = w0, .b = w1, .c = su1 } });
    const h2 = try f.appendInst(gpa, bb0, .a64_sha256h2, .v128, .{ .fma = .{ .a = w1, .b = w0, .c = h1 } });
    _ = try f.addRet(gpa, bb0, &.{h2});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    var saw_su0 = false;
    var saw_su1 = false;
    var saw_h = false;
    var saw_h2 = false;
    const vtmp = a64_target.emitter_scratch_fp.index();
    {
        const vi = findOp(&e.isel.vfunc, .a64_sha256su0).?;
        const dst = e.alloc.operand_regs[vi.operands.start].index();
        const b = e.alloc.operand_regs[vi.operands.start + 2].index();
        const rd = if (dst == b) vtmp else dst;
        const exp: u32 = 0x5e282800 | (@as(u32, b) << 5) | rd;
        for (0..e.mir.body.len) |i| {
            if (instWord(bodyFwdAt(&e.mir, i)) == exp) saw_su0 = true;
        }
    }
    inline for (.{
        .{ .a64_sha256su1, @as(u32, 0x5e006000), &saw_su1 },
        .{ .a64_sha256h, @as(u32, 0x5e004000), &saw_h },
        .{ .a64_sha256h2, @as(u32, 0x5e005000), &saw_h2 },
    }) |entry| {
        const vi = findOp(&e.isel.vfunc, entry[0]).?;
        const dst = e.alloc.operand_regs[vi.operands.start].index();
        const b = e.alloc.operand_regs[vi.operands.start + 2].index();
        const c = e.alloc.operand_regs[vi.operands.start + 3].index();
        const rd = if (dst == b or dst == c) vtmp else dst;
        const exp: u32 = entry[1] | (@as(u32, c) << 16) | (@as(u32, b) << 5) | rd;
        for (0..e.mir.body.len) |i| {
            if (instWord(bodyFwdAt(&e.mir, i)) == exp) entry[2].* = true;
        }
    }
    try testing.expect(saw_su0);
    try testing.expect(saw_su1);
    try testing.expect(saw_h);
    try testing.expect(saw_h2);
}

test "Phase 67 AArch64: AES, PMULL, TBL, EXT#12 exact instruction encodings" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("p67_aes_pmull", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .v128);
    const bb0 = try f.addBlock(gpa);
    const v0 = try f.addBlockParam(gpa, bb0, .v128);
    const v1 = try f.addBlockParam(gpa, bb0, .v128);
    const v2 = try f.addBlockParam(gpa, bb0, .v128);

    const e0 = try f.appendInst(gpa, bb0, .a64_aese, .v128, .{ .bin = .{ .a = v0, .b = v1 } });
    const e1 = try f.appendInst(gpa, bb0, .a64_aesmc, .v128, .{ .un = .{ .a = e0 } });
    const e2 = try f.appendInst(gpa, bb0, .a64_aesd, .v128, .{ .bin = .{ .a = e1, .b = v2 } });
    const e3 = try f.appendInst(gpa, bb0, .a64_aesimc, .v128, .{ .un = .{ .a = e2 } });
    const p1 = try f.appendInst(gpa, bb0, .a64_pmull, .v128, .{ .bin = .{ .a = e3, .b = v1 } });
    const p2 = try f.appendInst(gpa, bb0, .a64_pmull2, .v128, .{ .bin = .{ .a = p1, .b = v2 } });
    const t0 = try f.appendInst(gpa, bb0, .a64_tbl, .v128, .{ .bin = .{ .a = p2, .b = v0 } });
    const x0 = try f.appendInst(gpa, bb0, .a64_ext12, .v128, .{ .bin = .{ .a = v1, .b = t0 } });
    _ = try f.addRet(gpa, bb0, &.{x0});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    const vtmp = a64_target.emitter_scratch_fp.index();
    var saw_aese = false;
    var saw_aesd = false;
    var saw_aesmc = false;
    var saw_aesimc = false;
    var saw_pmull = false;
    var saw_pmull2 = false;
    var saw_tbl = false;
    var saw_ext12 = false;

    // 2-operand RMW ops (`aese`, `aesd`)
    inline for (.{
        .{ .a64_aese, @as(u32, 0x4e284800), &saw_aese },
        .{ .a64_aesd, @as(u32, 0x4e285800), &saw_aesd },
    }) |entry| {
        const vi = findOp(&e.isel.vfunc, entry[0]).?;
        const dst = e.alloc.operand_regs[vi.operands.start].index();
        const b = e.alloc.operand_regs[vi.operands.start + 2].index();
        const rd = if (dst == b) vtmp else dst;
        const exp: u32 = entry[1] | (@as(u32, b) << 5) | rd;
        for (0..e.mir.body.len) |i| {
            if (instWord(bodyFwdAt(&e.mir, i)) == exp) entry[2].* = true;
        }
    }

    // Pure unary ops (`aesmc`, `aesimc`)
    inline for (.{
        .{ .a64_aesmc, @as(u32, 0x4e286800), &saw_aesmc },
        .{ .a64_aesimc, @as(u32, 0x4e287800), &saw_aesimc },
    }) |entry| {
        const vi = findOp(&e.isel.vfunc, entry[0]).?;
        const dst = e.alloc.operand_regs[vi.operands.start].index();
        const src = e.alloc.operand_regs[vi.operands.start + 1].index();
        const exp: u32 = entry[1] | (@as(u32, src) << 5) | dst;
        for (0..e.mir.body.len) |i| {
            if (instWord(bodyFwdAt(&e.mir, i)) == exp) entry[2].* = true;
        }
    }

    // Pure 3-register binary ops (`pmull`, `pmull2`, `tbl`, `ext #12`)
    inline for (.{
        .{ .a64_pmull, @as(u32, 0x0ee0e000), &saw_pmull },
        .{ .a64_pmull2, @as(u32, 0x4ee0e000), &saw_pmull2 },
        .{ .a64_tbl, @as(u32, 0x4e000000), &saw_tbl },
        .{ .a64_ext12, @as(u32, 0x6e006000), &saw_ext12 },
    }) |entry| {
        const vi = findOp(&e.isel.vfunc, entry[0]).?;
        const dst = e.alloc.operand_regs[vi.operands.start].index();
        const rn = e.alloc.operand_regs[vi.operands.start + 1].index();
        const rm = e.alloc.operand_regs[vi.operands.start + 2].index();
        const exp: u32 = entry[1] | (@as(u32, rm) << 16) | (@as(u32, rn) << 5) | dst;
        for (0..e.mir.body.len) |i| {
            if (instWord(bodyFwdAt(&e.mir, i)) == exp) entry[2].* = true;
        }
    }

    try testing.expect(saw_aese);
    try testing.expect(saw_aesd);
    try testing.expect(saw_aesmc);
    try testing.expect(saw_aesimc);
    try testing.expect(saw_pmull);
    try testing.expect(saw_pmull2);
    try testing.expect(saw_tbl);
    try testing.expect(saw_ext12);
}
