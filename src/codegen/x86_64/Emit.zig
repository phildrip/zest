//! This file contains the functionality for emitting x86_64 MIR as machine code

lower: Lower,
bin_file: *link.File,
pt: Zcu.PerThread,
pic: bool,
atom_id: link.File.AtomId,
debug_output: link.File.DebugInfoOutput,
w: *std.Io.Writer,
/// Bitmask `(align - 1)` for padding x86_64 loop headers relative to function start.
/// Computed by `computeLoopAlignMask` and clamped to the function's actual emitted
/// alignment so loop padding never exceeds the function's own linker alignment guarantee.
loop_align_mask: u32 = 0,

prev_di_loc: Loc,
/// Relative to the beginning of `code`.
prev_di_pc: usize,

code_offset_mapping: std.ArrayList(u32),
relocs: std.ArrayList(Reloc),
table_relocs: std.ArrayList(TableReloc),

pub const Error = Lower.Error || codegen.Error || std.Io.Writer.Error || error{
    EmitFail,
} || std.posix.MMapError || std.posix.MRemapError || link.File.UpdateDebugInfoError;

fn isZeroBytePseudo(inst: Mir.Inst) bool {
    if (inst.tag != .pseudo) return false;
    return switch (inst.ops) {
        .pseudo_dead_none,
        .pseudo_cfi_def_cfa_ri_s,
        .pseudo_cfi_def_cfa_register_r,
        .pseudo_cfi_def_cfa_offset_i_s,
        .pseudo_cfi_adjust_cfa_offset_i_s,
        .pseudo_cfi_offset_ri_s,
        .pseudo_cfi_val_offset_ri_s,
        .pseudo_cfi_rel_offset_ri_s,
        .pseudo_cfi_register_rr,
        .pseudo_cfi_restore_r,
        .pseudo_cfi_undefined_r,
        .pseudo_cfi_same_value_r,
        .pseudo_cfi_remember_state_none,
        .pseudo_cfi_restore_state_none,
        .pseudo_cfi_escape_bytes,
        .pseudo_dbg_prologue_end_none,
        .pseudo_dbg_line_stmt_line_column,
        .pseudo_dbg_line_line_column,
        .pseudo_dbg_epilogue_begin_line_column,
        .pseudo_dbg_enter_block_none,
        .pseudo_dbg_leave_block_none,
        .pseudo_dbg_enter_inline_func,
        .pseudo_dbg_leave_inline_func,
        .pseudo_dbg_end_none,
        .pseudo_dbg_arg_i_s,
        .pseudo_dbg_arg_i_u,
        .pseudo_dbg_arg_i_64,
        .pseudo_dbg_arg_ro,
        .pseudo_dbg_arg_fa,
        .pseudo_dbg_arg_m,
        .pseudo_dbg_arg_val,
        .pseudo_dbg_var_args_none,
        .pseudo_dbg_var_i_s,
        .pseudo_dbg_var_i_u,
        .pseudo_dbg_var_i_64,
        .pseudo_dbg_var_ro,
        .pseudo_dbg_var_fa,
        .pseudo_dbg_var_m,
        .pseudo_dbg_var_val,
        => true,
        else => false,
    };
}

fn resolveJumpTarget(mir: Mir, start: Mir.Inst.Index) Mir.Inst.Index {
    var cur = start;
    var steps: u32 = 0;
    while (steps < 32 and cur < mir.instructions.len) : (steps += 1) {
        const inst = mir.instructions.get(cur);
        if (inst.tag == .j and inst.ops == .inst and inst.data.inst.fixes == ._mp) {
            const next = inst.data.inst.inst;
            if (next == cur) break;
            cur = next;
        } else if (isZeroBytePseudo(inst)) {
            if (cur + 1 >= mir.instructions.len) break;
            cur += 1;
        } else {
            break;
        }
    }
    return cur;
}

fn isFallthrough(
    mir: Mir,
    from_next: Mir.Inst.Index,
    target: Mir.Inst.Index,
    jump_targets: *const std.DynamicBitSetUnmanaged,
    from_uncond: bool,
) bool {
    if (target < from_next or target >= mir.instructions.len) return false;
    var cur = from_next;
    var dead_region = from_uncond;
    while (cur < target) : (cur += 1) {
        if (jump_targets.isSet(cur)) dead_region = false;
        const inst = mir.instructions.get(cur);
        if (isZeroBytePseudo(inst)) continue;
        if (inst.tag == .j and inst.ops == .inst and inst.data.inst.fixes == ._mp) {
            if (dead_region or resolveJumpTarget(mir, inst.data.inst.inst) == target) {
                continue;
            }
        }
        return false;
    }
    return true;
}

fn shortJumpOpcode(mnemonic: @import("Encoding.zig").Mnemonic) ?u8 {
    return switch (mnemonic) {
        .jmp => 0xeb,
        .jo => 0x70,
        .jno => 0x71,
        .jb, .jc, .jnae => 0x72,
        .jae, .jnb, .jnc => 0x73,
        .je, .jz => 0x74,
        .jne, .jnz => 0x75,
        .jbe, .jna => 0x76,
        .ja, .jnbe => 0x77,
        .js => 0x78,
        .jns => 0x79,
        .jp, .jpe => 0x7a,
        .jnp, .jpo => 0x7b,
        .jl, .jnge => 0x7c,
        .jge, .jnl => 0x7d,
        .jle, .jng => 0x7e,
        .jg, .jnle => 0x7f,
        else => null,
    };
}

fn emitAlignNops(emit: *Emit, count: usize) Error!void {
    const nop_table: [9][]const u8 = .{
        &.{0x90},
        &.{ 0x66, 0x90 },
        &.{ 0x0f, 0x1f, 0x00 },
        &.{ 0x0f, 0x1f, 0x40, 0x00 },
        &.{ 0x0f, 0x1f, 0x44, 0x00, 0x00 },
        &.{ 0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00 },
        &.{ 0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00 },
        &.{ 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 },
        &.{ 0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 },
    };
    const has_nopl = emit.lower.target.cpu.has(.x86, .nopl);
    var rem = count;
    while (rem > 0) {
        const bytes: []const u8 = if (has_nopl)
            nop_table[@min(rem, 9) - 1]
        else if (rem >= 2)
            &.{ 0x66, 0x90 }
        else
            &.{0x90};
        emit.w.writeAll(bytes) catch return error.OutOfMemory;
        rem -= bytes.len;
    }
}

fn isLocalMemBase(mir: Mir, payload: u32) bool {
    const mem = mir.extraData(Mir.Memory, payload).data;
    return switch (mem.info.base) {
        .none, .reg, .frame => true,
        else => false,
    };
}

/// Sound conservative upper bound on emitted bytes for a single MIR instruction.
/// Returns `null` for multi-instruction pseudos or symbol/TLS/GOT reloc operands.
fn maxMirInstBytes(mir: Mir, mi: Mir.Inst) ?u32 {
    if (isZeroBytePseudo(mi)) return 0;
    if (mi.tag == .pseudo) return null;
    return switch (mi.ops) {
        .none => 4,
        .r => 6,
        .rr => 7,
        .rrr, .rrrr, .rrri, .rri_s, .rri_u => 10,
        .ri_s, .ri_u, .i_s, .i_u, .ii, .ir => 9,
        .ri_64 => 10,
        .inst => 6,
        .rm, .mr => if (isLocalMemBase(mir, mi.data.rx.payload)) 11 else null,
        .m => if (isLocalMemBase(mir, mi.data.x.payload)) 11 else null,
        .mi_s, .mi_u => if (isLocalMemBase(mir, mi.data.x.payload + 1)) 14 else null,
        .rmr, .mrr, .rrm => if (isLocalMemBase(mir, mi.data.rrx.payload)) 12 else null,
        .rmi, .mri => if (isLocalMemBase(mir, mi.data.rix.payload)) 13 else null,
        .rmi_s, .rmi_u => if (isLocalMemBase(mir, mi.data.rx.payload + 1)) 14 else null,
        .rrmi => if (isLocalMemBase(mir, mi.data.rrix.payload)) 13 else null,
        .rrmr => if (isLocalMemBase(mir, mi.data.rrrx.payload)) 13 else null,
        else => null,
    };
}

/// Computes the bitmask `(align - 1)` used to pad x86_64 loop headers relative to
/// function start. Clamped to the function's actual emitted alignment (`func_align - 1`)
/// so explicit `align(N)` (e.g. `align(16)` / `align(1)`), `.small`, and lazy functions
/// never emit NOP padding beyond the function's own linker alignment guarantee.
pub fn computeLoopAlignMask(
    target: *const std.Target,
    opt_mode: std.builtin.OptimizeMode,
    explicit_align: InternPool.Alignment,
) u32 {
    if (target.cpu.arch != .x86_64) return 0;
    const want_align: u32 = switch (opt_mode) {
        .fast, .safe => 32,
        .debug => 16,
        .small => 1,
    };
    const func_align_ip: InternPool.Alignment = switch (explicit_align) {
        .none => target_util.functionAlignment(target, opt_mode),
        else => |a| a.maxStrict(target_util.minFunctionAlignment(target)),
    };
    const func_align: u64 = func_align_ip.toByteUnits() orelse 1;
    const eff_align: u32 = @intCast(@min(@as(u64, want_align), func_align));
    return if (eff_align <= 1) 0 else eff_align - 1;
}

fn loopAlignMask(emit: *const Emit) u32 {
    return emit.loop_align_mask;
}

fn canUseShortJump(
    emit: *const Emit,
    mir_index: Mir.Inst.Index,
    target: Mir.Inst.Index,
    loop_headers: *const std.DynamicBitSetUnmanaged,
) bool {
    if (target <= mir_index) {
        const target_off: i64 = @intCast(emit.code_offset_mapping.items[target]);
        const end_off: i64 = @intCast(emit.w.end + 2);
        const disp = target_off - end_off;
        return disp >= -128 and disp <= 127;
    }
    if (target - mir_index > 40) return false;
    const max_align_pad = loopAlignMask(emit);
    var bound: u32 = 0;
    var k: Mir.Inst.Index = mir_index + 1;
    while (k < target) : (k += 1) {
        if (loop_headers.isSet(k)) bound += max_align_pad;
        const step = maxMirInstBytes(emit.lower.mir, emit.lower.mir.instructions.get(k)) orelse return false;
        bound += step;
        if (bound > 127) return false;
    }
    if (loop_headers.isSet(target)) bound += max_align_pad;
    return bound <= 127;
}

fn emitShortJump(emit: *Emit, opcode: u8, target: Mir.Inst.Index) Error!void {
    const start_offset: u32 = @intCast(emit.w.end);
    emit.w.writeAll(&.{ opcode, 0x00 }) catch return error.OutOfMemory;
    try emit.relocs.append(emit.lower.allocator, .{
        .inst_offset = start_offset,
        .inst_length = 2,
        .source_offset = 1,
        .source_length = 1,
        .target = target,
        .target_offset = 0,
    });
}

fn invertJcc(mnemonic: @import("Encoding.zig").Mnemonic) ?@import("Encoding.zig").Mnemonic {
    return switch (mnemonic) {
        .je, .jz => .jne,
        .jne, .jnz => .je,
        .jl, .jnge => .jge,
        .jge, .jnl => .jl,
        .jle, .jng => .jg,
        .jg, .jnle => .jle,
        .jb, .jc, .jnae => .jae,
        .jae, .jnc, .jnb => .jb,
        .jbe, .jna => .ja,
        .ja, .jnbe => .jbe,
        .js => .jns,
        .jns => .js,
        .jo => .jno,
        .jno => .jo,
        .jp, .jpe => .jnp,
        .jnp, .jpo => .jp,
        else => null,
    };
}

fn findNextNonPseudo(mir: Mir, start: Mir.Inst.Index) ?Mir.Inst.Index {
    var cur = start;
    while (cur < mir.instructions.len) : (cur += 1) {
        if (!isZeroBytePseudo(mir.instructions.get(cur))) return cur;
    }
    return null;
}

fn tableHasTargetInRange(table: []const Mir.Inst.Index, lo_exclusive: Mir.Inst.Index, hi_inclusive: Mir.Inst.Index) bool {
    for (table) |entry| {
        if (entry > lo_exclusive and entry <= hi_inclusive) return true;
    }
    return false;
}

/// Returns true iff `mi` is an unconditional `jmp` (direct `.inst`, indirect `.r`, or `.m`).
/// Note: symbol-reloc tail jumps use `.extern_func`/`.nav`/`.uav`/`.lazy_sym` with `fixes == ._`.
fn isMirUncondJmp(mi: Mir.Inst) bool {
    if (mi.tag != .j) return false;
    return switch (mi.ops) {
        .inst => mi.data.inst.fixes == ._mp,
        .r => mi.data.r.fixes == ._mp,
        .m => mi.data.x.fixes == ._mp,
        else => false,
    };
}

/// Returns true iff `mi` unconditionally terminates linear fallthrough to `cur + 1`
/// (unconditional jump, symbol/external-thunk tail jump, `ret`, `ud2`, or `int3` trap).
fn isMirNoFallthrough(mi: Mir.Inst) bool {
    if (isMirUncondJmp(mi)) return true;
    return switch (mi.tag) {
        .j => switch (mi.ops) {
            .extern_func, .nav, .uav, .lazy_sym => true,
            else => false,
        },
        .ret, .ud => true,
        .int => mi.ops == .none,
        else => false,
    };
}

/// Returns true iff backward-jump source `target_i` (`start_r <= target_i`) is reachable
/// from `start_r` in the MIR CFG while staying strictly within `[start_r, mir_len)`.
///
/// Why this distinguishes real loop headers from cold-branch merge blocks:
/// - In any real natural loop laid out header-first, every loop block lies at `>= start_r`,
///   so the latch `target_i` is reachable from `start_r` without ever jumping `< start_r`.
/// - When an out-of-line cold `if`-arm (entered from `< start_r`) rejoins a straight-line
///   merge block `start_r` via a backward `jmp`, `target_i` is NOT reachable from `start_r`
///   without first exiting `< start_r` (e.g. via an enclosing outer loop header). Rejecting
///   those false backward edges eliminates 15–31B fallthrough NOP pads on hot straight-line
///   paths while keeping every real loop header 32B-aligned.
/// - Checking `raw == target_i or t == target_i or t == start_r` ensures jump-chain latches
///   (e.g. a `br_table` entry pointing directly to `target_i = jmp start_r`, where
///   `resolveJumpTarget` follows past `target_i` back to `start_r`) are still recognized.
pub fn isReachableWithinTail(
    mir: Mir,
    start_r: Mir.Inst.Index,
    target_i: Mir.Inst.Index,
    visited_gen: []u32,
    gen: u32,
    work: *std.ArrayListUnmanaged(Mir.Inst.Index),
    gpa: std.mem.Allocator,
) error{OutOfMemory}!bool {
    if (start_r == target_i) return true;
    const mir_len: Mir.Inst.Index = @intCast(mir.instructions.len);
    work.clearRetainingCapacity();
    visited_gen[start_r] = gen;
    try work.append(gpa, start_r);

    // Bounded instruction budget keeps worst-case compile time O(1) on giant CFGs.
    var budget: usize = 4096;
    while (work.items.len > 0 and budget > 0) {
        var cur = work.pop().?;
        while (cur < mir_len and budget > 0) {
            if (cur == target_i) return true;
            budget -= 1;
            const mi = mir.instructions.get(cur);
            switch (mi.ops) {
                .inst, .pseudo_j_z_and_np_inst, .pseudo_j_nz_or_p_inst => {
                    const raw = mi.data.inst.inst;
                    const t = resolveJumpTarget(mir, raw);
                    if (raw == target_i or t == target_i or t == start_r) return true;
                    if (t >= start_r and t < mir_len and visited_gen[t] != gen) {
                        visited_gen[t] = gen;
                        try work.append(gpa, t);
                    }
                    if (isMirUncondJmp(mi)) break;
                },
                else => {
                    // Only treat `jmp *reg`/`jmp *mem` or retpoline `jmp __x86_indirect_thunk_*`
                    // as jump-table dispatches; `jmp __x86_return_thunk` must stop fallthrough
                    // without falsely looping back through `mir.table`.
                    const is_retpoline_table_jmp = mi.tag == .j and mi.ops == .extern_func and
                        if (mi.data.extern_func.toSlice(&mir)) |sym|
                            std.mem.startsWith(u8, sym, "__x86_indirect_thunk_")
                        else
                            false;
                    if ((isMirUncondJmp(mi) or is_retpoline_table_jmp) and mir.table.len > 0) {
                        for (mir.table) |entry| {
                            const t = resolveJumpTarget(mir, entry);
                            if (entry == target_i or t == target_i or t == start_r) return true;
                            if (t >= start_r and t < mir_len and visited_gen[t] != gen) {
                                visited_gen[t] = gen;
                                try work.append(gpa, t);
                            }
                        }
                        break;
                    }
                    if (isMirNoFallthrough(mi)) break;
                },
            }
            cur += 1;
            if (cur >= mir_len) break;
            if (visited_gen[cur] == gen) break;
            visited_gen[cur] = gen;
        }
    }
    return false;
}

pub fn emitMir(emit: *Emit) Error!void {
    const comp = emit.bin_file.comp;
    const gpa = comp.gpa;
    try emit.code_offset_mapping.resize(gpa, emit.lower.mir.instructions.len);
    emit.relocs.clearRetainingCapacity();
    emit.table_relocs.clearRetainingCapacity();
    var local_index: usize = 0;
    var skip_jmp_index: ?Mir.Inst.Index = null;
    const mir_len = emit.lower.mir.instructions.len;
    var jump_targets = try std.DynamicBitSetUnmanaged.initEmpty(gpa, mir_len);
    defer jump_targets.deinit(gpa);
    var loop_headers = try std.DynamicBitSetUnmanaged.initEmpty(gpa, mir_len);
    defer loop_headers.deinit(gpa);
    for (emit.lower.mir.table) |entry| {
        if (entry < mir_len) jump_targets.set(entry);
        const r = resolveJumpTarget(emit.lower.mir, entry);
        if (r < mir_len) jump_targets.set(r);
    }
    const visited_gen = try gpa.alloc(u32, mir_len);
    defer gpa.free(visited_gen);
    @memset(visited_gen, 0);
    var gen: u32 = 0;
    var reach_work: std.ArrayListUnmanaged(Mir.Inst.Index) = .empty;
    defer reach_work.deinit(gpa);

    for (0..mir_len) |i| {
        const mi = emit.lower.mir.instructions.get(@intCast(i));
        switch (mi.ops) {
            .inst => {
                const r = resolveJumpTarget(emit.lower.mir, mi.data.inst.inst);
                if (r < mir_len) {
                    jump_targets.set(r);
                    if (r <= i and !loop_headers.isSet(r)) {
                        gen += 1;
                        if (try isReachableWithinTail(emit.lower.mir, r, @intCast(i), visited_gen, gen, &reach_work, gpa)) {
                            loop_headers.set(r);
                        }
                    }
                }
            },
            .pseudo_j_z_and_np_inst, .pseudo_j_nz_or_p_inst => {
                const r = resolveJumpTarget(emit.lower.mir, mi.data.inst.inst);
                if (r < mir_len) {
                    jump_targets.set(r);
                    if (r <= i and !loop_headers.isSet(r)) {
                        gen += 1;
                        if (try isReachableWithinTail(emit.lower.mir, r, @intCast(i), visited_gen, gen, &reach_work, gpa)) {
                            loop_headers.set(r);
                        }
                    }
                }
                if (i + 1 < mir_len) {
                    const rn = resolveJumpTarget(emit.lower.mir, @intCast(i + 1));
                    if (rn < mir_len) jump_targets.set(rn);
                }
            },
            .pseudo_probe_align_ri_s => {
                jump_targets.set(i);
                if (i + 1 < mir_len) {
                    const rn = resolveJumpTarget(emit.lower.mir, @intCast(i + 1));
                    if (rn < mir_len) jump_targets.set(rn);
                }
            },
            .pseudo_probe_adjust_loop_rr => {
                jump_targets.set(i);
            },
            .rm => if (mi.tag == .lea) {
                const mem = emit.lower.mir.extraData(Mir.Memory, mi.data.rx.payload).data;
                if (mem.info.base == .rip_inst and mem.base < mir_len) {
                    jump_targets.set(mem.base);
                    const r = resolveJumpTarget(emit.lower.mir, mem.base);
                    if (r < mir_len) jump_targets.set(r);
                }
            },
            else => {},
        }
    }
    var after_uncond_jmp = false;
    for (0..mir_len) |mir_i| {
        const mir_index: Mir.Inst.Index = @intCast(mir_i);
        if (loop_headers.isSet(mir_index)) {
            const align_mask: usize = loopAlignMask(emit);
            if (align_mask > 0) {
                const pad = ((align_mask + 1) - (emit.w.end & align_mask)) & align_mask;
                if (pad > 0) try emitAlignNops(emit, pad);
            }
        }
        emit.code_offset_mapping.items[mir_index] = @intCast(emit.w.end);
        if (jump_targets.isSet(mir_index)) after_uncond_jmp = false;
        const raw_mir_inst = emit.lower.mir.instructions.get(mir_index);
        if (after_uncond_jmp and raw_mir_inst.tag == .j and raw_mir_inst.ops == .inst and raw_mir_inst.data.inst.fixes == ._mp) {
            continue;
        }
        if (skip_jmp_index == mir_index) {
            skip_jmp_index = null;
            after_uncond_jmp = true;
            continue;
        }
        const lowered = try emit.lower.lowerMir(mir_index);
        var lowered_relocs = lowered.relocs;
        lowered_inst: for (lowered.insts, 0..) |lowered_inst, lowered_index| {
            if (lowered_inst.prefix == .directive) {
                const start_offset: u32 = @intCast(emit.w.end);
                switch (emit.debug_output) {
                    inline .dwarf, .dwarf2, .eh_frame => |dwarf| switch (lowered_inst.encoding.mnemonic) {
                        .@".cfi_def_cfa" => try dwarf.genDebugFrame(start_offset, .{ .def_cfa = .{
                            .reg = lowered_inst.ops[0].reg.dwarfNum(),
                            .off = lowered_inst.ops[1].imm.signed,
                        } }),
                        .@".cfi_def_cfa_register" => try dwarf.genDebugFrame(start_offset, .{
                            .def_cfa_register = lowered_inst.ops[0].reg.dwarfNum(),
                        }),
                        .@".cfi_def_cfa_offset" => try dwarf.genDebugFrame(start_offset, .{
                            .def_cfa_offset = lowered_inst.ops[0].imm.signed,
                        }),
                        .@".cfi_adjust_cfa_offset" => try dwarf.genDebugFrame(start_offset, .{
                            .adjust_cfa_offset = lowered_inst.ops[0].imm.signed,
                        }),
                        .@".cfi_offset" => try dwarf.genDebugFrame(start_offset, .{ .offset = .{
                            .reg = lowered_inst.ops[0].reg.dwarfNum(),
                            .off = lowered_inst.ops[1].imm.signed,
                        } }),
                        .@".cfi_val_offset" => try dwarf.genDebugFrame(start_offset, .{ .val_offset = .{
                            .reg = lowered_inst.ops[0].reg.dwarfNum(),
                            .off = lowered_inst.ops[1].imm.signed,
                        } }),
                        .@".cfi_rel_offset" => try dwarf.genDebugFrame(start_offset, .{ .rel_offset = .{
                            .reg = lowered_inst.ops[0].reg.dwarfNum(),
                            .off = lowered_inst.ops[1].imm.signed,
                        } }),
                        .@".cfi_register" => try dwarf.genDebugFrame(start_offset, .{ .register = .{
                            lowered_inst.ops[0].reg.dwarfNum(),
                            lowered_inst.ops[1].reg.dwarfNum(),
                        } }),
                        .@".cfi_restore" => try dwarf.genDebugFrame(start_offset, .{
                            .restore = lowered_inst.ops[0].reg.dwarfNum(),
                        }),
                        .@".cfi_undefined" => try dwarf.genDebugFrame(start_offset, .{
                            .undefined = lowered_inst.ops[0].reg.dwarfNum(),
                        }),
                        .@".cfi_same_value" => try dwarf.genDebugFrame(start_offset, .{
                            .same_value = lowered_inst.ops[0].reg.dwarfNum(),
                        }),
                        .@".cfi_remember_state" => try dwarf.genDebugFrame(start_offset, .remember_state),
                        .@".cfi_restore_state" => try dwarf.genDebugFrame(start_offset, .restore_state),
                        .@".cfi_escape" => try dwarf.genDebugFrame(start_offset, .{
                            .escape = lowered_inst.ops[0].bytes,
                        }),
                        else => unreachable,
                    },
                    .none => {},
                }
                continue;
            }
            after_uncond_jmp = false;
            var reloc_info_buf: [2]RelocInfo = undefined;
            var reloc_info_index: usize = 0;
            const ip = &emit.pt.zcu.intern_pool;
            while (lowered_relocs.len > 0 and
                lowered_relocs[0].lowered_inst_index == lowered_index) : ({
                lowered_relocs = lowered_relocs[1..];
                reloc_info_index += 1;
            }) reloc_info_buf[reloc_info_index] = .{
                .op_index = lowered_relocs[0].op_index,
                .off = lowered_relocs[0].off,
                .target = target: switch (lowered_relocs[0].target) {
                    .inst => |inst| .{ .inst = if (lowered_relocs[0].off == 0)
                        resolveJumpTarget(emit.lower.mir, inst)
                    else
                        inst },
                    .table => .table,
                    .nav => |nav| {
                        const symbol_id = try emit.bin_file.navSymbol(nav);
                        const target_symbol: RelocInfo.Target.Symbol = if (ip.getNav(nav).getExtern(ip)) |@"extern"| .{
                            .symbol = symbol_id,
                            .is_extern = switch (@"extern".visibility) {
                                .default => true,
                                .hidden, .protected => false,
                            },
                            .is_dll_import = @"extern".is_dll_import,
                            .force_pcrel_direct = switch (@"extern".relocation) {
                                .any => false,
                                .pcrel => true,
                            },
                        } else .{ .symbol = symbol_id, .is_extern = false };
                        if (ip.getNav(nav).resolved.?.@"threadlocal" and comp.config.any_non_single_threaded) {
                            break :target .{ .tlv = target_symbol };
                        } else {
                            break :target .{ .symbol = target_symbol };
                        }
                    },
                    .uav => |uav| .{ .symbol = .{
                        .symbol = try emit.bin_file.uavSymbol(
                            emit.pt,
                            uav.val,
                            Type.fromInterned(uav.orig_ty).ptrAlignment(emit.pt.zcu),
                        ),
                        .is_extern = false,
                    } },
                    .lazy_sym => |lazy_sym| .{ .symbol = .{
                        .symbol = if (emit.bin_file.cast(.elf)) |elf_file|
                            @fromBackingInt(@intCast(
                                elf_file.zigObjectPtr().?.getOrCreateMetadataForLazySymbol(elf_file, emit.pt, lazy_sym) catch |err|
                                    return emit.fail("{s} creating lazy symbol", .{@errorName(err)}),
                            ))
                        else if (emit.bin_file.cast(.elf2)) |elf|
                            try elf.lazySymbol(lazy_sym)
                        else if (emit.bin_file.cast(.macho)) |macho_file|
                            @fromBackingInt(@intCast(macho_file.getZigObject().?.getOrCreateMetadataForLazySymbol(macho_file, emit.pt, lazy_sym) catch |err|
                                return emit.fail("{s} creating lazy symbol", .{@errorName(err)})))
                        else if (emit.bin_file.cast(.coff)) |coff|
                            @fromBackingInt(@intCast(@backingInt(try coff.lazySymbol(lazy_sym))))
                        else
                            return emit.fail("lazy symbols unimplemented for {s}", .{@tagName(emit.bin_file.tag)}),
                        .is_extern = false,
                    } },
                    .extern_func => |extern_func| .{ .symbol = .{
                        .symbol = if (emit.bin_file.cast(.elf)) |elf_file|
                            @fromBackingInt(@intCast(try elf_file.getGlobalSymbol(extern_func.toSlice(&emit.lower.mir).?, null)))
                        else if (emit.bin_file.cast(.elf2)) |elf| try elf.externSymbol(.{
                            .name = extern_func.toSlice(&emit.lower.mir).?,
                            .lib_name = null,
                            .type = .FUNC,
                        }) else if (emit.bin_file.cast(.macho)) |macho_file|
                            @fromBackingInt(@intCast(try macho_file.getGlobalSymbol(extern_func.toSlice(&emit.lower.mir).?, null)))
                        else if (emit.bin_file.cast(.coff)) |coff| @fromBackingInt(@intCast(@backingInt(try coff.globalSymbol(.{
                            .name = extern_func.toSlice(&emit.lower.mir).?,
                        })))) else return emit.fail("external symbol unimplemented for {s}", .{@tagName(emit.bin_file.tag)}),
                        .is_extern = true,
                    } },
                },
            };
            const reloc_info = reloc_info_buf[0..reloc_info_index];
            for (reloc_info) |*reloc| switch (reloc.target) {
                .inst, .table => {},
                .symbol => |target| {
                    switch (lowered_inst.encoding.mnemonic) {
                        .call, .jmp => {
                            reloc.target = .{ .branch = target };
                            if (target.is_dll_import and emit.bin_file.cast(.coff) != null) {
                                try emit.encodeInst(try .new(.none, lowered_inst.encoding.mnemonic, &.{
                                    .{ .mem = .initRip(.ptr, 0) },
                                }, emit.lower.target), reloc_info);
                            } else {
                                try emit.encodeInst(lowered_inst, reloc_info);
                            }
                            continue :lowered_inst;
                        },
                        else => {},
                    }
                    if (emit.bin_file.cast(.elf) != null or emit.bin_file.cast(.elf2) != null) {
                        if (!emit.pic) switch (lowered_inst.encoding.mnemonic) {
                            .lea => try emit.encodeInst(try .new(.none, .mov, &.{
                                lowered_inst.ops[0],
                                .{ .imm = .s(0) },
                            }, emit.lower.target), reloc_info),
                            else => {
                                var new_ops = lowered_inst.ops;
                                const old_sib = lowered_inst.ops[reloc.op_index].mem.sib;
                                new_ops[reloc.op_index] = .{ .mem = .initSib(old_sib.ptr_size, .{
                                    .scale_index = if (old_sib.scale_index.scale != 0) old_sib.scale_index else null,
                                }) };
                                try emit.encodeInst(try .new(
                                    lowered_inst.prefix,
                                    lowered_inst.encoding.mnemonic,
                                    &new_ops,
                                    emit.lower.target,
                                ), reloc_info);
                            },
                        } else if (target.is_extern and !target.force_pcrel_direct) switch (lowered_inst.encoding.mnemonic) {
                            .lea => try emit.encodeInst(try .new(.none, .mov, &.{
                                lowered_inst.ops[0],
                                .{ .mem = .initRip(.ptr, 0) },
                            }, emit.lower.target), reloc_info),
                            .mov => {
                                assert(reloc.op_index == 1);
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    lowered_inst.ops[0],
                                    .{ .mem = .initRip(.ptr, 0) },
                                }, emit.lower.target), reloc_info);
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    lowered_inst.ops[0],
                                    .{ .mem = .initSib(lowered_inst.ops[reloc.op_index].mem.sib.ptr_size, .{ .base = .{
                                        .reg = lowered_inst.ops[0].reg.to64(),
                                    } }) },
                                }, emit.lower.target), &.{});
                            },
                            else => unreachable,
                        } else switch (lowered_inst.encoding.mnemonic) {
                            .lea => try emit.encodeInst(try .new(.none, .lea, &.{
                                lowered_inst.ops[0],
                                .{ .mem = .initRip(.none, 0) },
                            }, emit.lower.target), reloc_info),
                            .mov, .cmp => {
                                var new_ops = lowered_inst.ops;
                                new_ops[reloc.op_index] = .{ .mem = .initRip(lowered_inst.ops[reloc.op_index].mem.sib.ptr_size, 0) };
                                try emit.encodeInst(try .new(
                                    lowered_inst.prefix,
                                    lowered_inst.encoding.mnemonic,
                                    &new_ops,
                                    emit.lower.target,
                                ), reloc_info);
                            },
                            else => unreachable,
                        }
                    } else if (emit.bin_file.cast(.macho)) |_| {
                        if (target.is_extern and !target.force_pcrel_direct) switch (lowered_inst.encoding.mnemonic) {
                            .lea => try emit.encodeInst(try .new(.none, .mov, &.{
                                lowered_inst.ops[0],
                                .{ .mem = .initRip(.ptr, 0) },
                            }, emit.lower.target), reloc_info),
                            .mov => {
                                assert(reloc.op_index == 1);
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    lowered_inst.ops[0],
                                    .{ .mem = .initRip(.ptr, 0) },
                                }, emit.lower.target), reloc_info);
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    lowered_inst.ops[0],
                                    .{ .mem = .initSib(lowered_inst.ops[reloc.op_index].mem.sib.ptr_size, .{ .base = .{
                                        .reg = lowered_inst.ops[0].reg.to64(),
                                    } }) },
                                }, emit.lower.target), &.{});
                            },
                            else => unreachable,
                        } else switch (lowered_inst.encoding.mnemonic) {
                            .lea => try emit.encodeInst(try .new(.none, .lea, &.{
                                lowered_inst.ops[0],
                                .{ .mem = .initRip(.none, 0) },
                            }, emit.lower.target), reloc_info),
                            .mov, .cmp => {
                                var new_ops = lowered_inst.ops;
                                new_ops[reloc.op_index] = .{ .mem = .initRip(lowered_inst.ops[reloc.op_index].mem.sib.ptr_size, 0) };
                                try emit.encodeInst(try .new(
                                    lowered_inst.prefix,
                                    lowered_inst.encoding.mnemonic,
                                    &new_ops,
                                    emit.lower.target,
                                ), reloc_info);
                            },
                            else => unreachable,
                        }
                    } else if (emit.bin_file.cast(.coff)) |_| {
                        if (target.is_dll_import) switch (lowered_inst.encoding.mnemonic) {
                            .lea => try emit.encodeInst(try .new(.none, .mov, &.{
                                lowered_inst.ops[0],
                                .{ .mem = .initRip(.ptr, 0) },
                            }, emit.lower.target), reloc_info),
                            .mov => {
                                assert(reloc.op_index == 1);
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    lowered_inst.ops[0],
                                    .{ .mem = .initRip(.ptr, 0) },
                                }, emit.lower.target), reloc_info);
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    lowered_inst.ops[0],
                                    .{ .mem = .initSib(lowered_inst.ops[reloc.op_index].mem.sib.ptr_size, .{ .base = .{
                                        .reg = lowered_inst.ops[0].reg.to64(),
                                    } }) },
                                }, emit.lower.target), &.{});
                            },
                            else => unreachable,
                        } else switch (lowered_inst.encoding.mnemonic) {
                            .lea => try emit.encodeInst(try .new(.none, .lea, &.{
                                lowered_inst.ops[0],
                                .{ .mem = .initRip(.none, 0) },
                            }, emit.lower.target), reloc_info),
                            .mov, .cmp => {
                                var new_ops = lowered_inst.ops;
                                new_ops[reloc.op_index] = .{ .mem = .initRip(lowered_inst.ops[reloc.op_index].mem.sib.ptr_size, 0) };
                                try emit.encodeInst(try .new(
                                    lowered_inst.prefix,
                                    lowered_inst.encoding.mnemonic,
                                    &new_ops,
                                    emit.lower.target,
                                ), reloc_info);
                            },
                            else => unreachable,
                        }
                    } else return emit.fail("TODO implement relocs for {s}", .{
                        @tagName(emit.bin_file.tag),
                    });
                    continue :lowered_inst;
                },
                .branch, .tls => unreachable,
                .tlv => |target| {
                    if (emit.bin_file.cast(.elf) != null or emit.bin_file.cast(.elf2) != null) {
                        // TODO handle extern TLS vars, i.e., emit GD model
                        if (emit.pic) switch (lowered_inst.encoding.mnemonic) {
                            .lea, .mov => {
                                // Here, we currently assume local dynamic TLS vars, and so
                                // we emit LD model.
                                try emit.encodeInst(try .new(.none, .lea, &.{
                                    .{ .reg = .rdi },
                                    .{ .mem = .initRip(.none, 0) },
                                }, emit.lower.target), &.{.{
                                    .op_index = 1,
                                    .target = .{ .tls = target.symbol },
                                }});
                                try emit.encodeInst(try .new(.none, .call, &.{
                                    .{ .imm = .s(0) },
                                }, emit.lower.target), &.{.{
                                    .op_index = 0,
                                    .target = .{ .branch = .{
                                        .symbol = if (emit.bin_file.cast(.elf)) |elf_file| @fromBackingInt(@intCast(try elf_file.getGlobalSymbol(
                                            "__tls_get_addr",
                                            if (comp.config.link_libc) "c" else null,
                                        ))) else if (emit.bin_file.cast(.elf2)) |elf| try elf.externSymbol(.{
                                            .name = "__tls_get_addr",
                                            .lib_name = if (comp.config.link_libc) "c" else null,
                                            .type = .FUNC,
                                        }) else unreachable,
                                        .is_extern = true,
                                    } },
                                }});
                                try emit.encodeInst(try .new(.none, lowered_inst.encoding.mnemonic, &.{
                                    lowered_inst.ops[0],
                                    .{ .mem = .initSib(.none, .{
                                        .base = .{ .reg = .rax },
                                        .disp = std.math.minInt(i32),
                                    }) },
                                }, emit.lower.target), reloc_info);
                            },
                            else => unreachable,
                        } else switch (lowered_inst.encoding.mnemonic) {
                            .lea, .mov => {
                                // Since we are linking statically, we emit LE model directly.
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    .{ .reg = .rax },
                                    .{ .mem = .initSib(.qword, .{ .base = .{ .reg = .fs } }) },
                                }, emit.lower.target), &.{});
                                try emit.encodeInst(try .new(.none, lowered_inst.encoding.mnemonic, &.{
                                    lowered_inst.ops[0],
                                    .{ .mem = .initSib(.none, .{
                                        .base = .{ .reg = .rax },
                                        .disp = std.math.minInt(i32),
                                    }) },
                                }, emit.lower.target), reloc_info);
                            },
                            else => unreachable,
                        }
                    } else if (emit.bin_file.cast(.macho)) |_| switch (lowered_inst.encoding.mnemonic) {
                        .lea => {
                            try emit.encodeInst(try .new(.none, .mov, &.{
                                .{ .reg = .rdi },
                                .{ .mem = .initRip(.ptr, 0) },
                            }, emit.lower.target), reloc_info);
                            try emit.encodeInst(try .new(.none, .call, &.{
                                .{ .mem = .initSib(.qword, .{ .base = .{ .reg = .rdi } }) },
                            }, emit.lower.target), &.{});
                            try emit.encodeInst(try .new(.none, .mov, &.{
                                lowered_inst.ops[0],
                                .{ .reg = .rax },
                            }, emit.lower.target), &.{});
                        },
                        .mov => {
                            try emit.encodeInst(try .new(.none, .mov, &.{
                                .{ .reg = .rdi },
                                .{ .mem = .initRip(.ptr, 0) },
                            }, emit.lower.target), reloc_info);
                            try emit.encodeInst(try .new(.none, .call, &.{
                                .{ .mem = .initSib(.qword, .{ .base = .{ .reg = .rdi } }) },
                            }, emit.lower.target), &.{});
                            try emit.encodeInst(try .new(.none, .mov, &.{
                                lowered_inst.ops[0],
                                .{ .mem = .initSib(.qword, .{ .base = .{ .reg = .rax } }) },
                            }, emit.lower.target), &.{});
                        },
                        else => unreachable,
                    } else if (emit.bin_file.cast(.coff)) |coff| {
                        switch (emit.lower.target.cpu.arch) {
                            else => unreachable,
                            .x86 => {
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    .{ .reg = .eax },
                                    .{ .mem = .initSib(.qword, .{
                                        .base = .{ .reg = .fs },
                                        .disp = 4 * 11,
                                    }) },
                                }, emit.lower.target), &.{});
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    .{ .reg = .edi },
                                    .{ .mem = .initSib(.dword, .{}) },
                                }, emit.lower.target), &.{.{
                                    .op_index = 1,
                                    .target = .{ .symbol = .{
                                        .symbol = @fromBackingInt(@intCast(@backingInt(
                                            try coff.globalSymbol(.{ .name = "__tls_index" }),
                                        ))),
                                        .is_extern = false,
                                    } },
                                }});
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    .{ .reg = .eax },
                                    .{ .mem = .initSib(.dword, .{
                                        .base = .{ .reg = .eax },
                                        .scale_index = .{ .index = .edi, .scale = 4 },
                                    }) },
                                }, emit.lower.target), &.{});
                                try emit.encodeInst(try .new(.none, lowered_inst.encoding.mnemonic, &.{
                                    lowered_inst.ops[0],
                                    .{ .mem = .initSib(lowered_inst.ops[1].mem.sib.ptr_size, .{
                                        .base = .{ .reg = .eax },
                                        .disp = std.math.minInt(i32),
                                    }) },
                                }, emit.lower.target), reloc_info);
                            },
                            .x86_64 => {
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    .{ .reg = .rax },
                                    .{ .mem = .initSib(.qword, .{
                                        .base = .{ .reg = .gs },
                                        .disp = 8 * 11,
                                    }) },
                                }, emit.lower.target), &.{});
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    .{ .reg = .edi },
                                    .{ .mem = .initRip(.dword, 0) },
                                }, emit.lower.target), &.{.{
                                    .op_index = 1,
                                    .target = .{ .symbol = .{
                                        .symbol = @fromBackingInt(@intCast(@backingInt(
                                            try coff.globalSymbol(.{ .name = "_tls_index" }),
                                        ))),
                                        .is_extern = false,
                                    } },
                                }});
                                try emit.encodeInst(try .new(.none, .mov, &.{
                                    .{ .reg = .rax },
                                    .{ .mem = .initSib(.qword, .{
                                        .base = .{ .reg = .rax },
                                        .scale_index = .{ .index = .rdi, .scale = 8 },
                                    }) },
                                }, emit.lower.target), &.{});
                                try emit.encodeInst(try .new(.none, lowered_inst.encoding.mnemonic, &.{
                                    lowered_inst.ops[0],
                                    .{ .mem = .initSib(lowered_inst.ops[1].mem.sib.ptr_size, .{
                                        .base = .{ .reg = .rax },
                                        .disp = std.math.minInt(i32),
                                    }) },
                                }, emit.lower.target), reloc_info);
                            },
                        }
                    } else return emit.fail("TODO implement relocs for {s}", .{
                        @tagName(emit.bin_file.tag),
                    });
                    continue :lowered_inst;
                },
            };
            if (lowered.insts.len == 1 and
                reloc_info.len == 1 and
                reloc_info[0].off == 0 and
                reloc_info[0].target == .inst)
            {
                if (lowered_inst.encoding.mnemonic == .jmp and
                    isFallthrough(emit.lower.mir, mir_index + 1, reloc_info[0].target.inst, &jump_targets, true))
                {
                    after_uncond_jmp = true;
                    continue :lowered_inst;
                }
                if (invertJcc(lowered_inst.encoding.mnemonic)) |inv_mnem| {
                    const jcc_target = reloc_info[0].target.inst;
                    if (findNextNonPseudo(emit.lower.mir, mir_index + 1)) |jmp_idx| {
                        const next_inst = emit.lower.mir.instructions.get(jmp_idx);
                        if (next_inst.tag == .j and
                            next_inst.ops == .inst and
                            next_inst.data.inst.fixes == ._mp and
                            isFallthrough(emit.lower.mir, jmp_idx + 1, jcc_target, &jump_targets, true) and
                            !tableHasTargetInRange(emit.lower.mir.table, mir_index, jmp_idx))
                        {
                            const jmp_target = resolveJumpTarget(emit.lower.mir, next_inst.data.inst.inst);
                            if (jmp_target <= mir_index or jmp_target > jmp_idx) {
                                skip_jmp_index = jmp_idx;
                                after_uncond_jmp = false;
                                if (!isFallthrough(emit.lower.mir, jmp_idx + 1, jmp_target, &jump_targets, true)) {
                                    reloc_info[0].target = .{ .inst = jmp_target };
                                    if (lowered_inst.prefix == .none and
                                        canUseShortJump(emit, mir_index, jmp_target, &loop_headers))
                                    {
                                        if (shortJumpOpcode(inv_mnem)) |op| {
                                            try emitShortJump(emit, op, jmp_target);
                                            continue :lowered_inst;
                                        }
                                    }
                                    try emit.encodeInst(try .new(
                                        lowered_inst.prefix,
                                        inv_mnem,
                                        &.{lowered_inst.ops[0]},
                                        emit.lower.target,
                                    ), reloc_info);
                                }
                                continue :lowered_inst;
                            }
                        }
                    }
                }
                if (lowered_inst.prefix == .none and
                    canUseShortJump(emit, mir_index, reloc_info[0].target.inst, &loop_headers))
                {
                    if (shortJumpOpcode(lowered_inst.encoding.mnemonic)) |op| {
                        try emitShortJump(emit, op, reloc_info[0].target.inst);
                        after_uncond_jmp = lowered_inst.encoding.mnemonic == .jmp;
                        continue :lowered_inst;
                    }
                }
            }
            try emit.encodeInst(lowered_inst, reloc_info);
            after_uncond_jmp = lowered_inst.encoding.mnemonic == .jmp and lowered.insts.len == 1 and reloc_info.len == 1 and reloc_info[0].target == .inst;
        }
        assert(lowered_relocs.len == 0);

        if (lowered.insts.len == 0) {
            const mir_inst = emit.lower.mir.instructions.get(mir_index);
            assert(mir_inst.tag == .pseudo);
            switch (mir_inst.ops) {
                else => unreachable,
                .pseudo_dbg_prologue_end_none => switch (emit.debug_output) {
                    inline .dwarf, .dwarf2 => |dwarf| {
                        try dwarf.setPrologueEnd();
                        log.debug("mirDbgPrologueEnd (line={d}, col={d})", .{
                            emit.prev_di_loc.line, emit.prev_di_loc.column,
                        });
                    },
                    .eh_frame, .none => {},
                },
                .pseudo_dbg_line_stmt_line_column => try emit.dbgAdvanceLineAndPc(.{
                    .line = mir_inst.data.line_column.line,
                    .column = mir_inst.data.line_column.column,
                    .is_stmt = true,
                }),
                .pseudo_dbg_line_line_column => try emit.dbgAdvanceLineAndPc(.{
                    .line = mir_inst.data.line_column.line,
                    .column = mir_inst.data.line_column.column,
                    .is_stmt = false,
                }),
                .pseudo_dbg_epilogue_begin_line_column => {
                    switch (emit.debug_output) {
                        inline .dwarf, .dwarf2 => |dwarf| {
                            try dwarf.setEpilogueBegin();
                            log.debug("mirDbgEpilogueBegin (line={d}, col={d})", .{
                                emit.prev_di_loc.line, emit.prev_di_loc.column,
                            });
                        },
                        .eh_frame, .none => {},
                    }
                    try emit.dbgAdvanceLineAndPc(.{
                        .line = mir_inst.data.line_column.line,
                        .column = mir_inst.data.line_column.column,
                    });
                },
                .pseudo_dbg_enter_block_none => switch (emit.debug_output) {
                    inline .dwarf, .dwarf2 => |dwarf| {
                        log.debug("mirDbgEnterBlock (line={d}, col={d})", .{
                            emit.prev_di_loc.line, emit.prev_di_loc.column,
                        });
                        try dwarf.enterBlock(emit.w.end);
                    },
                    .eh_frame, .none => {},
                },
                .pseudo_dbg_leave_block_none => switch (emit.debug_output) {
                    inline .dwarf, .dwarf2 => |dwarf| {
                        log.debug("mirDbgLeaveBlock (line={d}, col={d})", .{
                            emit.prev_di_loc.line, emit.prev_di_loc.column,
                        });
                        try dwarf.leaveBlock(emit.w.end);
                    },
                    .eh_frame, .none => {},
                },
                .pseudo_dbg_enter_inline_func => switch (emit.debug_output) {
                    inline .dwarf, .dwarf2 => |dwarf| {
                        log.debug("mirDbgEnterInline (line={d}, col={d})", .{
                            emit.prev_di_loc.line, emit.prev_di_loc.column,
                        });
                        try dwarf.enterInlineFunc(mir_inst.data.ip_index, emit.w.end, emit.prev_di_loc.line, emit.prev_di_loc.column);
                    },
                    .eh_frame, .none => {},
                },
                .pseudo_dbg_leave_inline_func => switch (emit.debug_output) {
                    inline .dwarf, .dwarf2 => |dwarf| {
                        log.debug("mirDbgLeaveInline (line={d}, col={d})", .{
                            emit.prev_di_loc.line, emit.prev_di_loc.column,
                        });
                        try dwarf.leaveInlineFunc(mir_inst.data.ip_index, emit.w.end);
                    },
                    .eh_frame, .none => {},
                },
                .pseudo_dbg_end_none => try emit.dbgAdvanceLineAndPc(.{
                    .line = emit.prev_di_loc.line,
                    .column = emit.prev_di_loc.column,
                    .end = true,
                }),
                .pseudo_dbg_arg_i_s,
                .pseudo_dbg_arg_i_u,
                .pseudo_dbg_arg_i_64,
                .pseudo_dbg_arg_ro,
                .pseudo_dbg_arg_fa,
                .pseudo_dbg_arg_m,
                .pseudo_dbg_var_i_s,
                .pseudo_dbg_var_i_u,
                .pseudo_dbg_var_i_64,
                .pseudo_dbg_var_ro,
                .pseudo_dbg_var_fa,
                .pseudo_dbg_var_m,
                => switch (emit.debug_output) {
                    inline .dwarf, .dwarf2 => |dwarf, tag| {
                        const DwarfLoc, const addr_loc = switch (tag) {
                            .dwarf => .{ link.File.Dwarf.Loc, "addr_reloc" },
                            .dwarf2 => .{ link.File.Dwarf2.Loc, "addrx_sym" },
                            .eh_frame, .none => comptime unreachable,
                        };
                        var loc_buf: [2]DwarfLoc = undefined;
                        const loc: DwarfLoc = loc: switch (mir_inst.ops) {
                            else => unreachable,
                            .pseudo_dbg_arg_i_s,
                            .pseudo_dbg_arg_i_u,
                            .pseudo_dbg_var_i_s,
                            .pseudo_dbg_var_i_u,
                            => .{ .stack_value = stack_value: {
                                loc_buf[0] = switch (emit.lower.imm(mir_inst.ops, mir_inst.data.i.i)) {
                                    .signed => |s| .{ .consts = s },
                                    .unsigned => |u| .{ .constu = u },
                                };
                                break :stack_value &loc_buf[0];
                            } },
                            .pseudo_dbg_arg_i_64, .pseudo_dbg_var_i_64 => .{ .stack_value = stack_value: {
                                loc_buf[0] = .{ .constu = mir_inst.data.i64 };
                                break :stack_value &loc_buf[0];
                            } },
                            .pseudo_dbg_arg_fa, .pseudo_dbg_var_fa => {
                                const reg_off = emit.lower.mir.resolveFrameAddr(mir_inst.data.fa);
                                break :loc .{ .plus = .{
                                    reg: {
                                        loc_buf[0] = .{ .breg = reg_off.reg.dwarfNum() };
                                        break :reg &loc_buf[0];
                                    },
                                    off: {
                                        loc_buf[1] = .{ .consts = reg_off.off };
                                        break :off &loc_buf[1];
                                    },
                                } };
                            },
                            .pseudo_dbg_arg_m, .pseudo_dbg_var_m => {
                                const mem = emit.lower.mir.resolveMemoryExtra(mir_inst.data.x.payload).decode();
                                break :loc .{ .plus = .{
                                    base: {
                                        loc_buf[0] = switch (mem.base()) {
                                            .none => .{ .constu = 0 },
                                            .reg => |reg| .{ .breg = reg.dwarfNum() },
                                            .frame, .table, .rip_table, .rip_inst => unreachable,
                                            .nav => |nav| @unionInit(
                                                DwarfLoc,
                                                addr_loc,
                                                try emit.bin_file.navSymbol(nav),
                                            ),
                                            .uav => |uav| @unionInit(
                                                DwarfLoc,
                                                addr_loc,
                                                try emit.bin_file.uavSymbol(
                                                    emit.pt,
                                                    uav.val,
                                                    Type.fromInterned(uav.orig_ty)
                                                        .ptrAlignment(emit.pt.zcu),
                                                ),
                                            ),
                                            .lazy_sym, .extern_func => unreachable,
                                        };
                                        break :base &loc_buf[0];
                                    },
                                    disp: {
                                        loc_buf[1] = switch (mem.disp()) {
                                            .signed => |s| .{ .consts = s },
                                            .unsigned => |u| .{ .constu = u },
                                        };
                                        break :disp &loc_buf[1];
                                    },
                                } };
                            },
                        };

                        const local = &emit.lower.mir.locals[local_index];
                        local_index += 1;
                        try dwarf.genLocalVarDebugInfo(
                            switch (mir_inst.ops) {
                                else => unreachable,
                                .pseudo_dbg_arg_i_s,
                                .pseudo_dbg_arg_i_u,
                                .pseudo_dbg_arg_i_64,
                                .pseudo_dbg_arg_ro,
                                .pseudo_dbg_arg_fa,
                                .pseudo_dbg_arg_m,
                                => .arg,
                                .pseudo_dbg_var_i_s,
                                .pseudo_dbg_var_i_u,
                                .pseudo_dbg_var_i_64,
                                .pseudo_dbg_var_ro,
                                .pseudo_dbg_var_fa,
                                .pseudo_dbg_var_m,
                                => .local_var,
                            },
                            local.name.toSlice(&emit.lower.mir),
                            .fromInterned(local.type),
                            loc,
                        );
                    },
                    .eh_frame, .none => local_index += 1,
                },
                .pseudo_dbg_arg_val, .pseudo_dbg_var_val => switch (emit.debug_output) {
                    inline .dwarf, .dwarf2 => |dwarf| {
                        const local = &emit.lower.mir.locals[local_index];
                        local_index += 1;
                        try dwarf.genLocalConstDebugInfo(
                            switch (mir_inst.ops) {
                                else => unreachable,
                                .pseudo_dbg_arg_val => .comptime_arg,
                                .pseudo_dbg_var_val => .local_const,
                            },
                            local.name.toSlice(&emit.lower.mir),
                            .fromInterned(mir_inst.data.ip_index),
                        );
                    },
                    .eh_frame, .none => local_index += 1,
                },
                .pseudo_dbg_var_args_none => switch (emit.debug_output) {
                    inline .dwarf, .dwarf2 => |dwarf| try dwarf.genVarArgsDebugInfo(),
                    .eh_frame, .none => {},
                },
                .pseudo_dead_none => {},
            }
        }
    }
    for (emit.relocs.items) |reloc| {
        const target = emit.code_offset_mapping.items[reloc.target];
        const disp = @as(i64, @intCast(target)) - @as(i64, @intCast(reloc.inst_offset + reloc.inst_length)) + reloc.target_offset;
        const inst_bytes = emit.w.buffered()[reloc.inst_offset..][0..reloc.inst_length];
        switch (reloc.source_length) {
            else => unreachable,
            inline 1, 4 => |source_length| std.mem.writeInt(
                @Int(.signed, @as(u16, 8) * source_length),
                inst_bytes[reloc.source_offset..][0..source_length],
                @intCast(disp),
                .little,
            ),
        }
    }
    if (emit.lower.mir.table.len > 0) {
        if (emit.lower.mir.table_rel32) {
            // Compact 4-byte PC-relative jump table (`entry = target_off - table_off`):
            // halves `.text` footprint vs 8-byte absolute entries and requires zero external
            // linker relocations, making it safe across ELF/elf2/MachO/COFF and PIC/PIE.
            const table_offset = std.mem.alignForward(u32, @intCast(emit.w.end), 4);
            try emit.w.splatByteAll(0, table_offset - emit.w.end);
            const inst_bytes = emit.w.buffered();
            for (emit.table_relocs.items) |table_reloc| {
                const disp = (@as(i64, table_offset) + table_reloc.target_offset) -
                    @as(i64, table_reloc.source_offset + 4);
                std.mem.writeInt(
                    i32,
                    inst_bytes[table_reloc.source_offset..][0..4],
                    @intCast(disp),
                    .little,
                );
            }
            for (emit.lower.mir.table) |entry| {
                const rel = @as(i64, emit.code_offset_mapping.items[entry]) - @as(i64, table_offset);
                var buf: [4]u8 = undefined;
                std.mem.writeInt(i32, &buf, @intCast(rel), .little);
                emit.w.writeAll(&buf) catch return error.OutOfMemory;
            }
        } else {
            const ptr_size = @divExact(emit.lower.target.ptrBitWidth(), 8);
            var table_offset = std.mem.alignForward(u32, @intCast(emit.w.end), ptr_size);
            if (emit.bin_file.cast(.elf)) |elf_file| {
                const zo = elf_file.zigObjectPtr().?;
                const atom = zo.symbol(@backingInt(emit.atom_id)).atom(elf_file).?;

                for (emit.table_relocs.items) |table_reloc| try atom.addReloc(gpa, .{
                    .r_offset = table_reloc.source_offset,
                    .r_info = @as(u64, @backingInt(emit.atom_id)) << 32 | @backingInt(std.elf.R_X86_64.@"32S"),
                    .r_addend = @as(i64, table_offset) + table_reloc.target_offset,
                }, zo);
                for (emit.lower.mir.table) |entry| {
                    try atom.addReloc(gpa, .{
                        .r_offset = table_offset,
                        .r_info = @as(u64, @backingInt(emit.atom_id)) << 32 | @backingInt(std.elf.R_X86_64.@"64"),
                        .r_addend = emit.code_offset_mapping.items[entry],
                    }, zo);
                    table_offset += ptr_size;
                }
                try emit.w.splatByteAll(0, table_offset - emit.w.end);
            } else if (emit.bin_file.cast(.elf2)) |elf| {
                for (emit.table_relocs.items) |table_reloc| try elf.addReloc(
                    emit.atom_id,
                    table_reloc.source_offset,
                    elf.symbolForAtom(emit.atom_id),
                    @as(i64, table_offset) + table_reloc.target_offset,
                    .{ .X86_64 = .@"32S" },
                );
                for (emit.lower.mir.table) |entry| {
                    try elf.addReloc(
                        emit.atom_id,
                        table_offset,
                        elf.symbolForAtom(emit.atom_id),
                        emit.code_offset_mapping.items[entry],
                        .{ .X86_64 = .@"64" },
                    );
                    table_offset += ptr_size;
                }
                try emit.w.splatByteAll(0, table_offset - emit.w.end);
            } else unreachable;
        }
    }
}

pub fn deinit(emit: *Emit) void {
    const gpa = emit.bin_file.comp.gpa;
    emit.code_offset_mapping.deinit(gpa);
    emit.relocs.deinit(gpa);
    emit.table_relocs.deinit(gpa);
    emit.* = undefined;
}

const RelocInfo = struct {
    op_index: Lower.InstOpIndex,
    off: i32 = 0,
    target: Target,

    const Target = union(enum) {
        inst: Mir.Inst.Index,
        table,
        branch: Symbol,
        symbol: Symbol,
        tlv: Symbol,
        tls: link.File.SymbolId,

        const Symbol = struct {
            symbol: link.File.SymbolId,
            is_extern: bool,
            is_dll_import: bool = false,
            force_pcrel_direct: bool = false,
        };
    };
};

fn encodeInst(emit: *Emit, lowered_inst: Instruction, reloc_info: []const RelocInfo) Error!void {
    const comp = emit.bin_file.comp;
    const gpa = comp.gpa;
    const start_offset: u32 = @intCast(emit.w.end);
    lowered_inst.encode(emit.w, .{}) catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        else => |e| return e,
    };
    const end_offset: u32 = @intCast(emit.w.end);
    for (reloc_info) |reloc| switch (reloc.target) {
        .inst => |target_inst| {
            const inst_length: u4 = @intCast(end_offset - start_offset);
            const reloc_offset, const reloc_length = reloc_offset_length: {
                var reloc_offset = inst_length;
                var op_index: usize = lowered_inst.ops.len;
                while (true) {
                    op_index -= 1;
                    const op = lowered_inst.encoding.data.ops[op_index];
                    if (op == .none) continue;
                    const is_mem = op.isMemory();
                    const enc_length: u4 = if (is_mem) switch (lowered_inst.ops[op_index].mem.sib.base) {
                        .rip_inst => 4,
                        else => unreachable,
                    } else @intCast(@divCeil(op.immBitSize(), 8));
                    reloc_offset -= enc_length;
                    if (op_index == reloc.op_index) break :reloc_offset_length .{ reloc_offset, enc_length };
                    assert(!is_mem);
                }
            };
            try emit.relocs.append(emit.lower.allocator, .{
                .inst_offset = start_offset,
                .inst_length = inst_length,
                .source_offset = reloc_offset,
                .source_length = reloc_length,
                .target = target_inst,
                .target_offset = reloc.off,
            });
        },
        .table => try emit.table_relocs.append(emit.lower.allocator, .{
            .source_offset = end_offset - 4,
            .target_offset = reloc.off,
        }),
        .symbol => |target| {
            // Instructions like `movb/w/l/q $imm, sym(%rip)` and `cmpb/w/l/q $imm, sym(%rip)`
            // place trailing immediate bytes AFTER the 4-byte `disp32` relocation field.
            // Walk trailing non-memory immediate operands backwards to compute exact
            // `r_offset = end_offset - 4 - imm_bytes` and RIP-relative `addend = reloc.off - 4 - imm_bytes`.
            var imm_bytes: u32 = 0;
            if (reloc.op_index < lowered_inst.ops.len) {
                var oi: usize = lowered_inst.ops.len;
                while (oi > reloc.op_index + 1) {
                    oi -= 1;
                    const enc_op = lowered_inst.encoding.data.ops[oi];
                    if (enc_op == .none or enc_op == .unity) continue;
                    if (enc_op.isImmediate()) {
                        imm_bytes += @intCast(@divCeil(enc_op.immBitSize(), 8));
                    }
                }
            }
            const disp_end = end_offset - imm_bytes;
            const disp_off = disp_end - 4;
            if (emit.bin_file.cast(.elf)) |elf_file| {
                const zo = elf_file.zigObjectPtr().?;
                const atom = zo.symbol(@backingInt(emit.atom_id)).atom(elf_file).?;
                const r_type: std.elf.R_X86_64 = if (!emit.pic)
                    .@"32S"
                else if (target.is_extern and !target.force_pcrel_direct)
                    .GOTPCREL
                else
                    .PC32;
                try atom.addReloc(gpa, .{
                    .r_offset = disp_off,
                    .r_info = @as(u64, @backingInt(target.symbol)) << 32 | @backingInt(r_type),
                    .r_addend = if (emit.pic) reloc.off - 4 - @as(i64, imm_bytes) else reloc.off,
                }, zo);
            } else if (emit.bin_file.cast(.macho)) |macho_file| {
                const zo = macho_file.getZigObject().?;
                const atom = zo.symbols.items[@backingInt(emit.atom_id)].getAtom(macho_file).?;
                const rel_type: @import("../../link/MachO/Relocation.zig").Type = if (target.is_extern and !target.force_pcrel_direct)
                    .got_load
                else switch (imm_bytes) {
                    0 => .signed,
                    1 => .signed1,
                    2 => .signed2,
                    4 => .signed4,
                    else => unreachable,
                };
                try atom.addReloc(macho_file, .{
                    .tag = .@"extern",
                    .offset = disp_off,
                    .target = @backingInt(target.symbol),
                    .addend = reloc.off,
                    .type = rel_type,
                    .meta = .{
                        .pcrel = true,
                        .has_subtractor = false,
                        .length = 2,
                        .symbolnum = @intCast(@backingInt(target.symbol)),
                    },
                });
            } else if (emit.bin_file.cast(.elf2)) |elf| try elf.addReloc(
                emit.atom_id,
                disp_off,
                target.symbol,
                if (emit.pic) reloc.off - 4 - @as(i64, imm_bytes) else reloc.off,
                .{ .X86_64 = rt: {
                    if (!emit.pic) break :rt .@"32S";
                    if (target.is_extern and !target.force_pcrel_direct) break :rt .GOTPCREL;
                    break :rt .PC32;
                } },
            ) else if (emit.bin_file.cast(.coff)) |coff| try coff.addReloc(
                @fromBackingInt(@intCast(@backingInt(emit.atom_id))),
                disp_off,
                @fromBackingInt(@intCast(@backingInt(target.symbol))),
                .{ .known = reloc.off },
                .{ .AMD64 = switch (imm_bytes) {
                    0 => .REL32,
                    1 => .REL32_1,
                    2 => .REL32_2,
                    4 => .REL32_4,
                    else => unreachable,
                } },
            ) else unreachable;
        },
        .branch => |target| if (emit.bin_file.cast(.elf)) |elf_file| {
            const zo = elf_file.zigObjectPtr().?;
            const atom = zo.symbol(@backingInt(emit.atom_id)).atom(elf_file).?;
            const r_type: std.elf.R_X86_64 = .PLT32;
            try atom.addReloc(gpa, .{
                .r_offset = end_offset - 4,
                .r_info = @as(u64, @backingInt(target.symbol)) << 32 | @backingInt(r_type),
                .r_addend = reloc.off - 4,
            }, zo);
        } else if (emit.bin_file.cast(.elf2)) |elf| try elf.addReloc(
            emit.atom_id,
            end_offset - 4,
            target.symbol,
            reloc.off - 4,
            .{ .X86_64 = .PLT32 },
        ) else if (emit.bin_file.cast(.macho)) |macho_file| {
            const zo = macho_file.getZigObject().?;
            const atom = zo.symbols.items[@backingInt(emit.atom_id)].getAtom(macho_file).?;
            try atom.addReloc(macho_file, .{
                .tag = .@"extern",
                .offset = end_offset - 4,
                .target = @backingInt(target.symbol),
                .addend = reloc.off,
                .type = .branch,
                .meta = .{
                    .pcrel = true,
                    .has_subtractor = false,
                    .length = 2,
                    .symbolnum = @intCast(@backingInt(target.symbol)),
                },
            });
        } else if (emit.bin_file.cast(.coff)) |coff| try coff.addReloc(
            @fromBackingInt(@intCast(@backingInt(emit.atom_id))),
            end_offset - 4,
            @fromBackingInt(@intCast(@backingInt(target.symbol))),
            .{ .known = reloc.off },
            .{ .AMD64 = .REL32 },
        ) else return emit.fail("TODO implement {s} reloc for {s}", .{
            @tagName(reloc.target), @tagName(emit.bin_file.tag),
        }),
        .tls => |target_symbol| if (emit.bin_file.cast(.elf)) |elf_file| {
            const zo = elf_file.zigObjectPtr().?;
            const atom = zo.symbol(@backingInt(emit.atom_id)).atom(elf_file).?;
            const r_type: std.elf.R_X86_64 = if (emit.pic) .TLSLD else unreachable;
            try atom.addReloc(gpa, .{
                .r_offset = end_offset - 4,
                .r_info = @as(u64, @backingInt(target_symbol)) << 32 | @backingInt(r_type),
                .r_addend = reloc.off - 4,
            }, zo);
        } else if (emit.bin_file.cast(.elf2)) |elf| try elf.addReloc(
            emit.atom_id,
            end_offset - 4,
            target_symbol,
            reloc.off - 4,
            .{ .X86_64 = if (emit.pic) .TLSLD else unreachable },
        ) else return emit.fail("TODO implement {s} reloc for {s}", .{
            @tagName(reloc.target), @tagName(emit.bin_file.tag),
        }),
        .tlv => |target| if (emit.bin_file.cast(.elf)) |elf_file| {
            const zo = elf_file.zigObjectPtr().?;
            const atom = zo.symbol(@backingInt(emit.atom_id)).atom(elf_file).?;
            const r_type: std.elf.R_X86_64 = if (emit.pic) .DTPOFF32 else .TPOFF32;
            try atom.addReloc(gpa, .{
                .r_offset = end_offset - 4,
                .r_info = @as(u64, @backingInt(target.symbol)) << 32 | @backingInt(r_type),
                .r_addend = reloc.off,
            }, zo);
        } else if (emit.bin_file.cast(.elf2)) |elf| try elf.addReloc(
            emit.atom_id,
            end_offset - 4,
            target.symbol,
            reloc.off,
            .{ .X86_64 = if (emit.pic) .DTPOFF32 else .TPOFF32 },
        ) else if (emit.bin_file.cast(.macho)) |macho_file| {
            const zo = macho_file.getZigObject().?;
            const atom = zo.symbols.items[@backingInt(emit.atom_id)].getAtom(macho_file).?;
            try atom.addReloc(macho_file, .{
                .tag = .@"extern",
                .offset = end_offset - 4,
                .target = @backingInt(target.symbol),
                .addend = reloc.off,
                .type = .tlv,
                .meta = .{
                    .pcrel = true,
                    .has_subtractor = false,
                    .length = 2,
                    .symbolnum = @intCast(@backingInt(target.symbol)),
                },
            });
        } else if (emit.bin_file.cast(.coff)) |coff| try coff.addReloc(
            @fromBackingInt(@intCast(@backingInt(emit.atom_id))),
            end_offset - 4,
            @fromBackingInt(@intCast(@backingInt(target.symbol))),
            .{ .known = reloc.off },
            .{ .AMD64 = .SECREL },
        ) else return emit.fail("TODO implement {s} reloc for {s}", .{
            @tagName(reloc.target), @tagName(emit.bin_file.tag),
        }),
    };
}

fn fail(emit: *Emit, comptime format: []const u8, args: anytype) Error {
    return switch (emit.lower.fail(format, args)) {
        error.LowerFail => error.EmitFail,
        else => |e| e,
    };
}

const Reloc = struct {
    /// Offset of the instruction.
    inst_offset: u32,
    /// Length of the instruction.
    inst_length: u4,
    /// Offset of the relocation within the instruction.
    source_offset: u4,
    /// Length of the relocation.
    source_length: u4,
    /// Target of the relocation.
    target: Mir.Inst.Index,
    /// Offset from the target.
    target_offset: i32,
};

const TableReloc = struct {
    /// Offset of the relocation.
    source_offset: u32,
    /// Offset from the start of the table.
    target_offset: i32,
};

const Loc = struct {
    line: u32,
    column: u32,
    is_stmt: ?bool = null,
    end: bool = false,
};

fn dbgAdvanceLineAndPc(emit: *Emit, loc: Loc) Error!void {
    switch (emit.debug_output) {
        inline .dwarf, .dwarf2 => |dwarf| {
            const delta_line = @as(i33, loc.line) - @as(i33, emit.prev_di_loc.line);
            const delta_pc: usize = emit.w.end - emit.prev_di_pc;
            log.debug("  (advance pc={d} and line={d})", .{ delta_pc, delta_line });
            if (loc.is_stmt) |is_stmt| if (is_stmt != emit.prev_di_loc.is_stmt) try dwarf.negateStmt();
            if (loc.column != emit.prev_di_loc.column) try dwarf.setColumn(loc.column);
            try dwarf.advanceLineAndPc(delta_line, delta_pc, loc.end);
            emit.prev_di_loc = loc;
            emit.prev_di_pc = emit.w.end;
        },
        .eh_frame, .none => {},
    }
}

const assert = std.debug.assert;
const bits = @import("bits.zig");
const codegen = @import("../../codegen.zig");
const Emit = @This();
const encoder = @import("encoder.zig");
const Instruction = encoder.Instruction;
const InternPool = @import("../../InternPool.zig");
const link = @import("../../link.zig");
const log = std.log.scoped(.emit);
const Lower = @import("Lower.zig");
const Mir = @import("Mir.zig");
const std = @import("std");
const target_util = @import("../../target.zig");
const Type = @import("../../Type.zig");
const Zcu = @import("../../Zcu.zig");
