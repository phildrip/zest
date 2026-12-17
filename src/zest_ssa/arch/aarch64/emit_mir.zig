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
pub fn emitMir(
    gpa: Allocator,
    ip: ?*const InternPool,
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
        .ip = ip,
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

const Emitter = struct {
    gpa: Allocator,
    ip: ?*const InternPool,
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

    fn deinit(self: *Emitter) void {
        self.prologue_fwd.deinit(self.gpa);
        self.body_fwd.deinit(self.gpa);
        self.epilogue_fwd.deinit(self.gpa);
        if (self.block_starts.len > 0) self.gpa.free(self.block_starts);
        self.fixups.deinit(self.gpa);
        self.nav_relocs_fwd.deinit(self.gpa);
        self.uav_relocs_fwd.deinit(self.gpa);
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

    inline fn fpForBytes(pr: PhysReg, byte_size: u8) Register {
        return if (byte_size == 4) fpS(pr) else fpD(pr);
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

        // 1. Allocate 16-byte aligned stack frame.
        try emitSpAdjust(&self.prologue_fwd, gpa, true, self.layout.total_frame_bytes);

        // 2. Save frame record `{x29, x30}` at `[sp + fp_record_offset]` and point `x29` to it.
        try emitSavePair(&self.prologue_fwd, gpa, .fp, .lr, self.layout.fp_record_offset);
        try emitAddSpOffsetTo(&self.prologue_fwd, gpa, .fp, self.layout.fp_record_offset);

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
            try emitLoadPair(&self.epilogue_fwd, gpa, .fp, .lr, self.layout.fp_record_offset);
            try emitSpAdjust(&self.epilogue_fwd, gpa, false, self.layout.total_frame_bytes);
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
                    .fp => try self.emit(.fmov(fpForBytes(m.dst, m.byte_size), .{ .register = fpForBytes(m.src, m.byte_size) })),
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
                const max_off: u32 = if (byte_size == 4) 16380 else 32760;
                const al: u32 = if (byte_size == 4) 4 else 8;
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
                const max_off: u32 = if (byte_size == 4) 16380 else 32760;
                const al: u32 = if (byte_size == 4) 4 else 8;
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
                const off = try self.layout.incomingArgOffset(vi.payload);
                try emitAddSpOffsetTo(&self.body_fwd, self.gpa, gpX(dst), off);
            },
            .call_arg_addr => {
                try emitAddSpOffsetTo(&self.body_fwd, self.gpa, gpX(dst), vi.payload);
            },
            .sym_addr => {
                try self.emitSymAddr(dst, self.isel.syms.items[vi.payload]);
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
                const is_extern = if (self.ip) |ip_ptr| ip_ptr.getNav(nav).getExtern(ip_ptr) != null else false;
                try self.nav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .nav = nav,
                });
                try self.emit(.adrp(xd, 0));
                try self.nav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .nav = nav,
                });
                if (is_extern) {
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
                    .fp => try self.emit(.fmov(fpForBytes(dst, vinfo.byte_size), .{ .register = fpForBytes(src, vinfo.byte_size) })),
                }
            },

            .mov_imm, .fconst_f32, .fconst_f64, .stack_addr, .arg_addr, .call_arg_addr, .sym_addr => {
                try self.emitRemat(vid, pregs[0]);
            },

            .load => {
                const mp = self.isel.mem_ops.items[vi.payload];
                const dst = pregs[0];
                const base = pregs[1];
                const bs = a64_isel.scalarByteSize(mp.ty).?;
                const addr = try self.emitMemAddr(base, mp.off, bs);
                if (mp.ty == .f32 or mp.ty == .f64) {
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
                const addr = try self.emitMemAddr(base, mp.off, bs);
                if (mp.ty == .f32 or mp.ty == .f64) {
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

            .fneg, .fabs, .fsqrt => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const fd = fpForBytes(pregs[0], bs);
                const fn_r = fpForBytes(pregs[1], bs);
                try self.emit(switch (op) {
                    .fneg => .fneg(fd, fn_r),
                    .fabs => .fabs(fd, fn_r),
                    .fsqrt => .fsqrt(fd, fn_r),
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
                } else if (a64_isel.scalarRegClass(cp.src_ty) == .fp and a64_isel.scalarRegClass(cp.dst_ty) == .fp) {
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
                assert(cp.sym_kind == .nav);
                try self.nav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .nav = @fromBackingInt(cp.sym_id),
                });
                try self.emit(.bl(0));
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
        }
    }

    // ------------------------------------------------------------------------
    // Branch patching & Mir finalization
    // ------------------------------------------------------------------------

    fn patchBranches(self: *Emitter) EmitError!void {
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

        return .{
            .body = buf[0..body_len],
            .prologue = buf[body_len .. body_len + pro_len],
            .epilogue = buf[body_len + pro_len .. total],
            .literals = &.{},
            .nav_relocs = nav_relocs,
            .uav_relocs = uav_relocs,
            .lazy_relocs = &.{},
            .global_relocs = &.{},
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
    var res = try emitMir(gpa, null, &f, &isel_res, &alloc);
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

    var res = try emitMir(gpa, null, &f, &isel_res, &alloc);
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

            var res = try emitMir(gpa, null, &f, &isel_res, &alloc);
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

    var res = try emitMir(gpa, null, &f, &isel_res, &alloc);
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

    var res = try emitMir(gpa, null, &f, &isel_res, &alloc);
    defer res.mir.deinit(gpa);

    // Instruction 0 MUST read `w16` into `w17` BEFORE instruction 1 writes `w16`!
    try testing.expectEqual(Instruction.ubfm(.w17, .w16, .{ .immr = 0, .imms = 7, .N = .word }), bodyFwdAt(&res.mir, 0));
    try testing.expectEqual(Instruction.ubfm(.w16, .w0, .{ .immr = 0, .imms = 7, .N = .word }), bodyFwdAt(&res.mir, 1));
}
