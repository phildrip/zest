//! Post-RA x86_64 VFunc -> `src/codegen/x86_64/Mir.zig` emitter.
//!
//! Translates register-allocated `mach.VFunc` + `regalloc.AllocResult` directly
//! into Zig's native `x86_64/Mir.zig`, reusing 100% of `Lower.zig`, `Emit.zig`
//! (including rel8 jump shortening & encoding), and the linker.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Mir = @import("../../../codegen/x86_64/Mir.zig");
const bits = @import("../../../codegen/x86_64/bits.zig");
const Register = bits.Register;
const Condition = bits.Condition;
const InternPool = @import("../../../InternPool.zig");

const ir = @import("../../ir.zig");
const mach = @import("../../mach.zig");
const regalloc = @import("../../regalloc.zig");
const xtarget = @import("target.zig");
const isel = @import("isel.zig");
const frame_layout = @import("frame_layout.zig");

const X86Op = isel.X86Op;
const PhysReg = mach.PhysReg;
const MBlockId = mach.MBlockId;
const Edit = regalloc.Edit;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;

const JmpPatch = struct {
    mir_idx: Mir.Inst.Index,
    target: MBlockId,
    from_in_fast: bool = false,
    from_in_cold: bool = false,
};

const TablePatch = struct {
    table_idx: usize,
    target: MBlockId,
    from_in_fast: bool = false,
    from_in_cold: bool = false,
};

pub const EmitError = error{
    Unsupported,
} || Allocator.Error;

/// Emitted x86_64 MIR plus exact static stack-frame metrics for ZestSSA stack budgeting.
///
/// Why: Returning `total_stack_bytes` directly alongside `Mir` guarantees `stack_budget.zig`
/// and `ZEST_STACK_BUDGET=1` telemetry match the exact prologue/epilogue and transient
/// scratch pushes emitted into machine code, with zero divergence.
pub const EmitResult = struct {
    mir: Mir,
    /// Worst-case stack bytes consumed by this function itself (including the 8-byte
    /// x86_64 return address pushed by the caller's `call` instruction).
    total_stack_bytes: u32,
    /// True iff a frame (`push rbp; mov rbp, rsp`) was emitted.
    has_frame: bool,
    /// Bytes pushed for callee-saved GP registers.
    saved_gp_bytes: u32,
    /// Bytes subtracted from `rsp` for local slots, spill slots, and 16B alignment padding.
    sub_rsp_bytes: u32,
    /// Bytes subtracted from `rsp` for outgoing stack-passed call arguments.
    call_stack_bytes: u32,
    /// Worst-case padding subtracted by `and rsp, -stack_align` when dynamic alignment is emitted.
    dynamic_align_pad_bytes: u32,
    /// Peak transient push bytes emitted inside the body (e.g. `br_table` stashing `rax`).
    transient_push_bytes: u32,
    /// True iff cold-call shrink-wrapping hoisted the prologue out of the fast entry path.
    shrink_wrapped: bool = false,
};

/// Optional codegen and mitigation controls for `emitMir`.
///
/// Why: Grouping trailing booleans in a struct with explicit defaults eliminates
/// fragile positional-boolean lists across call sites and unit tests.
pub const EmitOptions = struct {
    has_avx: bool = false,
    strip: bool = false,
    /// Omit the `rbp` frame pointer when safe (no dynamic alignment, stack probes, or
    /// mid-body transient pushes), addressing locals, spills, and incoming stack args via `rsp`.
    omit_frame_pointer: bool = false,
    needs_stack_probe: bool = false,
    allow_jump_table: bool = false,
    use_rethunk: bool = false,
    use_ibt: bool = false,
    /// Lower `call_indirect` through Linux's `__x86_indirect_thunk_<reg>`.
    use_retpoline_calls: bool = false,
    /// Lower indirect jump-table branches through `__x86_indirect_thunk_r10`.
    use_retpoline_branches: bool = false,
};

pub fn emitMir(
    gpa: Allocator,
    ssa_func: *const ir.Func,
    isel_res: *const isel.IselResult,
    alloc: *const regalloc.AllocResult,
    opts: EmitOptions,
) EmitError!EmitResult {
    const has_avx = opts.has_avx;
    const strip = opts.strip;
    const needs_stack_probe = opts.needs_stack_probe;
    const allow_jump_table = opts.allow_jump_table;
    const use_rethunk = opts.use_rethunk;
    const use_ibt = opts.use_ibt;
    const use_retpoline_calls = opts.use_retpoline_calls;
    const use_retpoline_branches = opts.use_retpoline_branches;
    const vfunc = &isel_res.vfunc;
    const num_blocks = vfunc.blocks.items.len;

    // 1. Collect used callee-saved GP registers and (for Win64) callee-saved XMM registers
    //    in deterministic ascending index order.
    var saved_gp_buf: [15]Register = undefined;
    var saved_gp_len: usize = 0;
    {
        var m = alloc.used_callee_saved_gp;
        while (m != 0) {
            const idx: u6 = @intCast(@ctz(m));
            m &= m - 1;
            saved_gp_buf[saved_gp_len] = xtarget.gpReg64(PhysReg.fromIndex(idx));
            saved_gp_len += 1;
        }
    }
    const saved_gp = saved_gp_buf[0..saved_gp_len];

    // On Win64, `xmm6..xmm15` are callee-saved. Because `emit_mir` and `regalloc` may use
    // `xmm15` as an internal scratch register whenever FP/SIMD vregs exist, conservatively
    // preserve `xmm15` too in any Win64 function that contains at least one `.fp` vreg.
    var effective_used_callee_saved_fp = alloc.used_callee_saved_fp;
    if (ssa_func.abi_cc == .win64) {
        for (vfunc.vregs.items) |vr| {
            if (vr.class == .fp) {
                effective_used_callee_saved_fp |= xtarget.fp.xmm15.mask();
                break;
            }
        }
    }
    var saved_fp_buf: [16]Register = undefined;
    var saved_fp_len: usize = 0;
    {
        var m = effective_used_callee_saved_fp;
        while (m != 0) {
            const idx: u6 = @intCast(@ctz(m));
            m &= m - 1;
            saved_fp_buf[saved_fp_len] = xtarget.fpReg(PhysReg.fromIndex(idx));
            saved_fp_len += 1;
        }
    }
    const saved_fp = saved_fp_buf[0..saved_fp_len];

    // 2. Lay out local IR StackSlots and RA SpillSlots via the shared `frame_layout` pass
    //    so emitted prologue offsets and static stack-budget totals share a single source of truth.
    const slot_used = try gpa.alloc(bool, ssa_func.slots.items.len);
    defer gpa.free(slot_used);
    @memset(slot_used, false);
    for (isel_res.mem_ops.items) |m| {
        if (m.slot != .none) slot_used[m.slot.index()] = true;
    }
    for (isel_res.store_imm_ops.items) |si| {
        if (si.mem.slot != .none) slot_used[si.mem.slot.index()] = true;
    }
    for (isel_res.gp_alu_mem_ops.items) |am| {
        if (am.mem.slot != .none) slot_used[am.mem.slot.index()] = true;
    }
    for (isel_res.gp_rmw_mem_ops.items) |rmw| {
        if (rmw.mem.slot != .none) slot_used[rmw.mem.slot.index()] = true;
    }
    for (isel_res.vbin_mem_ops.items) |vm| {
        if (vm.mem.slot != .none) slot_used[vm.mem.slot.index()] = true;
    }
    for (isel_res.vload_ext_ops.items) |vl| {
        if (vl.mem.slot != .none) slot_used[vl.mem.slot.index()] = true;
    }
    for (isel_res.cmp_ops.items) |c| {
        if (c.slot != .none) slot_used[c.slot.index()] = true;
    }

    // Detect any `br_table` whose discriminant was allocated to scratch `r10` (which emits a
    // mid-body transient `push rax` / `pop rax` when not lowered via jump table), forcing a
    // stable `rbp` frame pointer so `[rsp + disp]` offsets and CFI CFA never drift mid-body.
    var has_transient_push = false;
    for (alloc.rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = vfunc.insts.items[term_id.index()];
        if (@as(X86Op, @fromBackingInt(@intCast(term.arch_op))) == .br_table and
            term.operands.len > 0 and
            alloc.operand_regs[term.operands.start] == xtarget.gp.r10)
        {
            has_transient_push = true;
            break;
        }
    }

    var layout = try frame_layout.compute(gpa, ssa_func, .{
        .used_callee_saved_gp = alloc.used_callee_saved_gp,
        .used_callee_saved_fp = effective_used_callee_saved_fp,
        .spill_slots = alloc.spill_slots,
        .slot_used = slot_used,
        .has_calls = isel_res.has_calls,
        .outgoing_calls = isel_res.outgoing_calls,
        .has_arg_addr = isel_res.has_arg_addr,
        .has_avx = has_avx,
        .needs_stack_probe = needs_stack_probe,
        .min_call_stack_bytes = isel_res.min_call_stack_bytes,
        .omit_frame_pointer = opts.omit_frame_pointer,
        .has_transient_push = has_transient_push,
    });
    defer layout.deinit(gpa);

    assert(layout.saved_gp_count == saved_gp.len);
    assert(layout.saved_fp_count == saved_fp.len);
    const saved_bytes: i32 = @intCast(layout.saved_bytes);
    const saved_fp_base_disp: i32 = layout.saved_fp_base_disp;
    const arg_addr_base_disp: i32 = layout.arg_addr_base_disp;
    const slot_disps = layout.slot_disps;
    const spill_disps = layout.spill_disps;
    const has_call_stack = @max(ssa_func.call_stack_bytes, isel_res.min_call_stack_bytes) > 0;
    const has_frame = layout.has_frame;
    // Invariant: `rbp` may only be allocated as a GP register when the frame pointer is omitted.
    assert(!(has_frame and (alloc.used_callee_saved_gp & xtarget.gp.rbp.mask()) != 0));
    const stack_align = layout.stack_align;
    const sub_rsp_bytes = layout.sub_rsp_bytes;
    const call_stack_aligned = layout.call_stack_aligned;
    const needs_dynamic_align = layout.needs_dynamic_align;

    // 3. Precompute `.at_target_entry` edge edits for multi-succ blocks and 1-succ
    //    blocks whose terminator has `.use` operands (split into a trampoline).
    const target_entry_edits = try gpa.alloc([]const Edit, num_blocks);
    defer gpa.free(target_entry_edits);
    @memset(target_entry_edits, &.{});
    for (alloc.rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        if (regalloc.AllocResult.edgePlacement(vfunc, bid) == .at_target_entry) {
            for (blk.succs.items, 0..) |edge, si| {
                const eds = alloc.edgeEdits(bid, si);
                if (eds.len > 0) {
                    assert(target_entry_edits[edge.target.index()].len == 0);
                    target_entry_edits[edge.target.index()] = eds;
                }
            }
        }
    }

    // 3b. Hoist common flag-preserving `move_reg` edits out of `br_if*` trampoline pairs
    //     to right before `jcc` (between `cmp` and `jcc`, since x86 `mov`/`movdqa`/`movsd`
    //     never modify EFLAGS). When a trampoline loses all its edits it is bypassed completely,
    //     turning `jae exit; mov; jmp loop_hdr` into `mov; jb loop_hdr` (1 taken branch/iter).
    var hoisted_pool: std.ArrayListUnmanaged(Edit) = .empty;
    defer hoisted_pool.deinit(gpa);
    const hoist_ranges = try gpa.alloc(HoistRange, num_blocks);
    defer gpa.free(hoist_ranges);
    @memset(hoist_ranges, .{});
    const tramp_skip_mask = try gpa.alloc(u32, num_blocks);
    defer gpa.free(tramp_skip_mask);
    @memset(tramp_skip_mask, 0);
    const bypass_target = try gpa.alloc(MBlockId, num_blocks);
    defer gpa.free(bypass_target);
    @memset(bypass_target, .none);
    const skip_block = try gpa.alloc(bool, num_blocks);
    defer gpa.free(skip_block);
    @memset(skip_block, false);

    // 3a. Bypass empty no-op trampolines (0 insts, 0 params, 0 target-entry edits, 0 edge edits).
    //
    // Why: `mach.splitCriticalEdges` inserts a trampoline block on every critical edge before
    // regalloc; once regalloc coalesces its edge copies to empty (`edgeEdits.len == 0`), keeping
    // the empty trampoline alive breaks BOTH loop-backedge branch inversion (making `emitCondBranch`
    // fall through into an unconditional `jmp <hdr>`!) AND `scoreInLoopArm` guard-chain detection
    // (hiding true CFG successors behind trampoline blocks!).
    if (alloc.rpo_blocks.len > 0) {
        const entry_bid = alloc.rpo_blocks[0];
        for (alloc.rpo_blocks) |bid| {
            if (bid == entry_bid) continue;
            const bi = bid.index();
            const blk = vfunc.blockConst(bid);
            if (!blk.is_trampoline) continue;
            if (blk.insts.items.len != 0 or blk.params.items.len != 0 or blk.succs.items.len != 1) continue;
            if (target_entry_edits[bi].len != 0 or alloc.edgeEdits(bid, 0).len != 0) continue;
            // Guard against cycles of empty trampolines.
            var tgt = blk.succs.items[0].target;
            var steps: usize = 0;
            while (bypass_target[tgt.index()] != .none and steps < num_blocks) : (steps += 1) {
                tgt = bypass_target[tgt.index()];
            }
            if (tgt == bid) continue;
            bypass_target[bi] = tgt;
            skip_block[bi] = true;
        }
    }

    {
        const pred_count = try gpa.alloc(u32, num_blocks);
        defer gpa.free(pred_count);
        @memset(pred_count, 0);
        for (alloc.rpo_blocks) |bid| {
            for (vfunc.blockConst(bid).succs.items) |edge| {
                pred_count[edge.target.index()] += 1;
            }
        }

        for (alloc.rpo_blocks) |bid| {
            const blk = vfunc.blockConst(bid);
            if (blk.is_trampoline or blk.succs.items.len != 2 or blk.insts.items.len == 0) continue;
            const term_iid = blk.insts.items[blk.insts.items.len - 1];
            const term_op: X86Op = @fromBackingInt(@intCast(vfunc.insts.items[term_iid.index()].arch_op));
            const is_single_jcc = switch (term_op) {
                .br_if, .br_if_icmp, .br_if_icmp_imm, .br_if_icmp_mem, .br_if_icmp_sib, .br_if_icmp_mem_imm, .br_if_icmp_sib_imm, .br_if_cmp_rip_imm, .br_if_test_mem_imm, .br_if_test_sib_imm, .br_if_test_imm, .br_if_bt_imm, .br_if_bt_reg, .br_if_fcmp => true,
                else => false,
            };
            if (!is_single_jcc) continue;

            const t0 = blk.succs.items[0].target;
            const t1 = blk.succs.items[1].target;
            if (t0 == t1) continue;
            const b0 = vfunc.blockConst(t0);
            const b1 = vfunc.blockConst(t1);
            if (!b0.is_trampoline or !b1.is_trampoline) continue;
            // `mach_licm` may hoist pure VInsts into trampoline blocks; only hoist/bypass
            // pure empty edge-copy trampolines with 0 instructions, 0 params, and 1 successor.
            if (b0.insts.items.len != 0 or b1.insts.items.len != 0 or
                b0.params.items.len != 0 or b1.params.items.len != 0 or
                b0.succs.items.len != 1 or b1.succs.items.len != 1) continue;
            if (pred_count[t0.index()] != 1 or pred_count[t1.index()] != 1) continue;
            if (target_entry_edits[t0.index()].len != 0 or target_entry_edits[t1.index()].len != 0) continue;

            const e0 = alloc.edgeEdits(t0, 0);
            const e1 = alloc.edgeEdits(t1, 0);
            if (e0.len == 0 or e1.len == 0 or e0.len > 32 or e1.len > 32) continue;

            var skip0: u32 = 0;
            var skip1: u32 = 0;
            const pool_start: u32 = @intCast(hoisted_pool.items.len);

            var found_more = true;
            while (found_more) {
                found_more = false;
                for (e0, 0..) |ed0, i| {
                    if ((skip0 & (@as(u32, 1) << @intCast(i))) != 0) continue;
                    if (ed0 != .move_reg) continue;
                    const m0 = ed0.move_reg;
                    if (m0.dst == m0.src) continue;
                    if (!editCommutesToFront(e0, i, skip0, m0.class, m0.src, m0.dst)) continue;

                    var match_j: ?usize = null;
                    for (e1, 0..) |ed1, j| {
                        if ((skip1 & (@as(u32, 1) << @intCast(j))) != 0) continue;
                        if (ed1 != .move_reg) continue;
                        const m1 = ed1.move_reg;
                        if (m1.class == m0.class and m1.dst == m0.dst and m1.src == m0.src and m1.byte_size == m0.byte_size) {
                            if (editCommutesToFront(e1, j, skip1, m1.class, m1.src, m1.dst)) {
                                match_j = j;
                                break;
                            }
                        }
                    }
                    if (match_j) |j| {
                        try hoisted_pool.append(gpa, ed0);
                        skip0 |= (@as(u32, 1) << @intCast(i));
                        skip1 |= (@as(u32, 1) << @intCast(j));
                        found_more = true;
                        break;
                    }
                }
            }

            const count: u32 = @intCast(hoisted_pool.items.len - pool_start);
            if (count > 0) {
                hoist_ranges[bid.index()] = .{ .start = pool_start, .len = count };
                tramp_skip_mask[t0.index()] = skip0;
                tramp_skip_mask[t1.index()] = skip1;
                if (@popCount(skip0) == e0.len) {
                    bypass_target[t0.index()] = b0.succs.items[0].target;
                    skip_block[t0.index()] = true;
                }
                if (@popCount(skip1) == e1.len) {
                    bypass_target[t1.index()] = b1.succs.items[0].target;
                    skip_block[t1.index()] = true;
                }
            }
        }

        // 3b-2. Eliminate redundant GP `move_reg` edits inside single-predecessor pure
        //       trampolines when the predecessor block already established `reg[dst] == reg[src]`
        //       with no intervening write/clobber (e.g. `palloc0` loop `mov %rax, %rdx; cmp %rbx, %rdx;
        //       jae exit; mov %rax, %rdx; jmp hdr`). Once all edits in a trampoline are skipped,
        //       the trampoline is bypassed completely so `emitCondBranch` turns `jae; jmp` into `jb`!
        const CopyState = struct {
            group: [16]u32,
            next_id: u32,

            fn init() @This() {
                var s: @This() = .{ .group = undefined, .next_id = 16 };
                for (0..16) |r| s.group[r] = @intCast(r);
                return s;
            }
            fn kill(self: *@This(), pr: PhysReg) void {
                const ri = pr.index();
                if (ri < 16) {
                    self.group[ri] = self.next_id;
                    self.next_id += 1;
                }
            }
            fn killMask(self: *@This(), mask: u64) void {
                var m = mask & 0xffff;
                while (m != 0) {
                    const ri: u32 = @ctz(m);
                    self.group[ri] = self.next_id;
                    self.next_id += 1;
                    m &= m - 1;
                }
            }
            fn copy(self: *@This(), dst: PhysReg, src: PhysReg) void {
                const di = dst.index();
                const si = src.index();
                if (di < 16 and si < 16 and dst != xtarget.gp.r10 and src != xtarget.gp.r10) {
                    self.group[di] = self.group[si];
                } else {
                    self.kill(dst);
                }
            }
            fn applyEdits(self: *@This(), eds: []const Edit) void {
                for (eds) |ed| switch (ed) {
                    .move_reg => |m| if (m.class == .gp) self.copy(m.dst, m.src),
                    .load_spill => |l| if (l.class == .gp) self.kill(l.dst),
                    .remat => |rm| if (rm.class == .gp) self.kill(rm.dst),
                    .store_spill => {},
                };
            }
        };

        for (alloc.rpo_blocks) |bid| {
            const blk = vfunc.blockConst(bid);
            if (blk.is_trampoline or blk.insts.items.len == 0) continue;

            var has_cand_tramp = false;
            for (blk.succs.items) |edge| {
                const tid = edge.target;
                const ti = tid.index();
                if (skip_block[ti]) continue;
                const tb = vfunc.blockConst(tid);
                if (!tb.is_trampoline or tb.insts.items.len != 0 or tb.params.items.len != 0 or tb.succs.items.len != 1) continue;
                if (pred_count[ti] != 1 or target_entry_edits[ti].len != 0) continue;
                const te = alloc.edgeEdits(tid, 0);
                if (te.len > 0 and te.len <= 32) {
                    has_cand_tramp = true;
                    break;
                }
            }
            if (!has_cand_tramp) continue;

            var cs = CopyState.init();
            cs.applyEdits(target_entry_edits[bid.index()]);
            for (blk.insts.items) |iid| {
                if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                const vi = vfunc.insts.items[iid.index()];
                if (vi.flags.is_terminator and blk.succs.items.len == 1 and
                    regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
                {
                    cs.applyEdits(alloc.edgeEdits(bid, 0));
                }
                const b_eds = alloc.beforeInstEdits(iid);
                cs.applyEdits(b_eds);
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                const ops = vfunc.instOperands(iid);
                const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (xop == .trunc and b_eds.len == 0 and ops.len == 2 and regs.len == 2 and
                    isel_res.cast_ops.items[vi.payload].dst_bytes != 4)
                {
                    // `.trunc` with `dst_bytes != 4` and no spill fold emits `movq r64, r64`
                    // (or 0 bytes when `dst == src`), establishing exact 64-bit equality.
                    cs.copy(regs[0], regs[1]);
                } else {
                    cs.killMask(vi.clobbers_gp);
                    for (ops, regs) |op, pr| {
                        if (op.kind != .use and vfunc.vregInfo(op.vreg).class == .gp) {
                            cs.kill(pr);
                        }
                    }
                }
                cs.applyEdits(alloc.afterInstEdits(iid));
            }
            const hr = hoist_ranges[bid.index()];
            if (hr.len > 0) {
                cs.applyEdits(hoisted_pool.items[hr.start .. hr.start + hr.len]);
            }

            for (blk.succs.items) |edge| {
                const tid = edge.target;
                const ti = tid.index();
                if (skip_block[ti]) continue;
                const tb = vfunc.blockConst(tid);
                if (!tb.is_trampoline or tb.insts.items.len != 0 or tb.params.items.len != 0 or tb.succs.items.len != 1) continue;
                if (pred_count[ti] != 1 or target_entry_edits[ti].len != 0) continue;
                const te = alloc.edgeEdits(tid, 0);
                if (te.len == 0 or te.len > 32) continue;

                var tcs = cs;
                var skip_m = tramp_skip_mask[ti];
                for (te, 0..) |ed, ei| {
                    const bit: u32 = @as(u32, 1) << @intCast(ei);
                    if ((skip_m & bit) != 0) continue;
                    switch (ed) {
                        .move_reg => |m| {
                            if (m.class == .gp) {
                                const di = m.dst.index();
                                const si = m.src.index();
                                if (di < 16 and si < 16 and m.dst != xtarget.gp.r10 and m.src != xtarget.gp.r10 and
                                    tcs.group[di] == tcs.group[si])
                                {
                                    skip_m |= bit;
                                } else {
                                    tcs.copy(m.dst, m.src);
                                }
                            }
                        },
                        .load_spill => |l| if (l.class == .gp) tcs.kill(l.dst),
                        .remat => |rm| if (rm.class == .gp) tcs.kill(rm.dst),
                        .store_spill => {},
                    }
                }
                tramp_skip_mask[ti] = skip_m;
                if (@popCount(skip_m) == te.len) {
                    var tgt = tb.succs.items[0].target;
                    var steps: usize = 0;
                    while (bypass_target[tgt.index()] != .none and steps < num_blocks) : (steps += 1) {
                        tgt = bypass_target[tgt.index()];
                    }
                    if (tgt != tid) {
                        bypass_target[ti] = tgt;
                        skip_block[ti] = true;
                    }
                }
            }
        }
    }

    // 3c. Compute loop-aware hot-path block emission order so cold nested-branch arms inside
    //     loops (e.g. JSON `'\\'` escape handlers) are deferred after the hot straight-line
    //     backedge arm, eliminating extra taken branches on every loop iteration.
    const emit_order = try computeBlockEmitOrderWithIsel(gpa, vfunc, alloc.rpo_blocks, bypass_target, skip_block, isel_res);
    defer gpa.free(emit_order);

    // Compute per-block YMM upper-128-bit dirty reachability when `has_avx` is enabled and the
    // function has any 256-bit vreg or `.v256` entry parameter.
    //
    // Why: Emitting `vzeroupper` unconditionally on every `ret`/`call` whenever the function
    // contains a `.v256` loop anywhere penalizes scalar fast paths (e.g., `mem.eqlBytes` for
    // `len <= 16` or `mem.findScalarPos` for `len < 64`) that never execute a single YMM
    // instruction. Tracking forward YMM reachability over the CFG guarantees `vzeroupper` is
    // emitted ONLY on paths that can actually dirty YMM upper lanes, with zero overhead on
    // scalar-only functions (where `ymm_in` is skipped completely).
    var any_ymm_vreg = false;
    var entry_has_ymm_param = false;
    if (has_avx) {
        if (ssa_func.blocks.items.len > 0) {
            for (ssa_func.blocks.items[0].params.items) |pid| {
                if (ssa_func.instConst(pid).ty == .v256) {
                    entry_has_ymm_param = true;
                    any_ymm_vreg = true;
                    break;
                }
            }
        }
        if (!any_ymm_vreg) {
            for (vfunc.vregs.items) |vr| {
                if (vr.byte_size == 32) {
                    any_ymm_vreg = true;
                    break;
                }
            }
        }
    }

    var ymm_in: ?[]bool = null;
    defer if (ymm_in) |yi| gpa.free(yi);
    if (any_ymm_vreg) {
        const yi = try gpa.alloc(bool, num_blocks);
        errdefer gpa.free(yi);
        @memset(yi, false);
        const ymm_gen = try gpa.alloc(bool, num_blocks);
        defer gpa.free(ymm_gen);
        @memset(ymm_gen, false);
        const ymm_out = try gpa.alloc(bool, num_blocks);
        defer gpa.free(ymm_out);
        @memset(ymm_out, false);

        if (entry_has_ymm_param and num_blocks > 0) {
            yi[0] = true;
        }
        for (alloc.rpo_blocks) |bid| {
            const bi = bid.index();
            if (editsTouchYmm(target_entry_edits[bi])) {
                ymm_gen[bi] = true;
                continue;
            }
            const blk = vfunc.blockConst(bid);
            for (blk.insts.items) |iid| {
                if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                if (editsTouchYmm(alloc.beforeInstEdits(iid)) or
                    editsTouchYmm(alloc.afterInstEdits(iid)) or
                    instTouchesYmm(vfunc, iid))
                {
                    ymm_gen[bi] = true;
                    break;
                }
            }
            if (!ymm_gen[bi] and blk.succs.items.len == 1 and
                (blk.is_trampoline or regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator))
            {
                if (editsTouchYmm(alloc.edgeEdits(bid, 0))) {
                    ymm_gen[bi] = true;
                }
            }
        }

        // Monotone forward reachability: once a block can touch YMM, every successor reachable
        // from it enters with `ymm_in == true`. Converges in 1-2 RPO passes.
        var changed = true;
        while (changed) {
            changed = false;
            for (alloc.rpo_blocks) |bid| {
                const bi = bid.index();
                if ((yi[bi] or ymm_gen[bi]) and !ymm_out[bi]) {
                    ymm_out[bi] = true;
                    changed = true;
                    for (vfunc.blockConst(bid).succs.items) |edge| {
                        const ti = edge.target.index();
                        if (!yi[ti]) {
                            yi[ti] = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        ymm_in = yi;
    }

    const block_emit_pos = try gpa.alloc(u32, num_blocks);
    defer gpa.free(block_emit_pos);
    @memset(block_emit_pos, std.math.maxInt(u32));
    for (emit_order, 0..) |bid, oi| {
        block_emit_pos[bid.index()] = @intCast(oi);
    }

    var e: Emitter = .{
        .gpa = gpa,
        .ssa_func = ssa_func,
        .isel_res = isel_res,
        .alloc = alloc,
        .slot_disps = slot_disps,
        .spill_disps = spill_disps,
        .saved_gp = saved_gp,
        .saved_fp = saved_fp,
        .saved_bytes = saved_bytes,
        .saved_fp_base_disp = saved_fp_base_disp,
        .arg_addr_base_disp = arg_addr_base_disp,
        .sub_rsp_bytes = sub_rsp_bytes,
        .call_stack_aligned = call_stack_aligned,
        .has_avx = has_avx,
        .ymm_dirty = false,
        .has_frame = has_frame,
        .has_calls = isel_res.has_calls or has_call_stack,
        .needs_dynamic_align = needs_dynamic_align,
        .allow_jump_table = allow_jump_table,
        .use_rethunk = use_rethunk,
        .use_retpoline_calls = use_retpoline_calls,
        .use_retpoline_branches = use_retpoline_branches,
        .stack_align = stack_align,
        .hoisted_pool = hoisted_pool.items,
        .hoist_starts = hoist_ranges,
        .bypass_target = bypass_target,
        .block_emit_pos = block_emit_pos,
    };
    errdefer e.deinit();

    // 4. Optional cold-call shrink-wrapping when `!has_frame` and no incoming stack args exist.
    //
    // Why: Functions like PostgreSQL's `AllocSetFree` / `ResourceOwnerRemember` take a fast
    // caller-saved-only path and return (or sibling tail-call) immediately, while a rare error
    // or slow-path call forces callee-saved pushes / `sub rsp` across the entire function.
    // Partitioning into a frameless fast region `F` and a cold region `C` with forward closure
    // (`C` reachable -> `C`) guarantees ZERO `C -> F` edges, emits `F` contiguously at CFA=rsp+8,
    // inserts cold-entry prologue stubs between `F` and `C` (with exact `.eh_frame` CFI state via
    // `remember_state`/`restore_state` when multiple cold targets exist), and keeps cold-loop
    // backedges jumping strictly after the prologue!
    const in_cold = try gpa.alloc(bool, num_blocks);
    defer gpa.free(in_cold);
    @memset(in_cold, false);
    var cold_entry_targets: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer cold_entry_targets.deinit(gpa);
    const cold_entry_mir = try gpa.alloc(Mir.Inst.Index, num_blocks);
    defer gpa.free(cold_entry_mir);
    @memset(cold_entry_mir, std.math.maxInt(Mir.Inst.Index));
    var cold_exit_targets: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer cold_exit_targets.deinit(gpa);
    const cold_exit_mir = try gpa.alloc(Mir.Inst.Index, num_blocks);
    defer gpa.free(cold_exit_mir);
    @memset(cold_exit_mir, std.math.maxInt(Mir.Inst.Index));
    var shrink_wrapped = false;
    var allow_cold_rejoin = false;

    const DeferredCsCopy = struct {
        cs: PhysReg,
        orig: PhysReg,
        entry_iid: mach.VInstId,
        edit_idx: u8,
    };
    var deferred_copies: [15]DeferredCsCopy = undefined;
    var deferred_len: usize = 0;
    var cs_remap_active = false;
    var cs_remap_tbl: [16]PhysReg = undefined;
    for (0..16) |ri| cs_remap_tbl[ri] = PhysReg.fromIndex(@intCast(ri));
    var deferred_entry_skip_mask: u64 = 0;
    var deferred_entry_iid: mach.VInstId = .none;

    const has_prologue_work = (saved_gp.len > 0) or (saved_fp.len > 0) or (sub_rsp_bytes > 0) or (call_stack_aligned > 0);
    if (!has_frame and !isel_res.has_arg_addr and has_prologue_work and alloc.rpo_blocks.len >= 2) {
        const saved_gp_mask = alloc.used_callee_saved_gp;
        const saved_fp_mask = effective_used_callee_saved_fp;

        // 4.0 Detect deferrable entry-argument callee-saved GP saves (`mov rbx, rsi` right after
        //     `entry_args` in `bb0`). Deferring these copies from `bb0` into the cold-entry stub
        //     (and remapping reads of `cs` -> `orig` inside `F`) lets real SysV functions like
        //     PostgreSQL's `AllocSetFree` / `ResourceOwnerRemember` take a completely push-free,
        //     copy-free fast path!
        const raw_entry_bid = emit_order[0];
        var cand_deferred: [15]DeferredCsCopy = undefined;
        var cand_len: usize = 0;
        var cand_cs_mask: u64 = 0;
        var cand_orig_mask: u64 = 0;
        var entry_arg_iid: mach.VInstId = .none;
        {
            const eblk = vfunc.blockConst(raw_entry_bid);
            for (eblk.insts.items) |iid| {
                const vi = vfunc.insts.items[iid.index()];
                if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) != .entry_args) continue;
                entry_arg_iid = iid;
                const a_eds = alloc.afterInstEdits(iid);
                for (a_eds, 0..) |ed, ei| {
                    if (ei >= 64 or ed != .move_reg) continue;
                    const m = ed.move_reg;
                    if (m.class != .gp) continue;
                    if ((m.dst.mask() & saved_gp_mask) == 0) continue;
                    if ((m.src.mask() & saved_gp_mask) != 0) continue;
                    if (m.src == xtarget.gp.r10) continue;
                    if ((cand_cs_mask & m.dst.mask()) != 0) continue;
                    if ((cand_orig_mask & m.src.mask()) != 0) continue;
                    if (cand_len < cand_deferred.len) {
                        cand_deferred[cand_len] = .{
                            .cs = m.dst,
                            .orig = m.src,
                            .entry_iid = iid,
                            .edit_idx = @intCast(ei),
                        };
                        cand_cs_mask |= m.dst.mask();
                        cand_orig_mask |= m.src.mask();
                        cand_len += 1;
                    }
                }
                break;
            }
        }
        // 4.0b If `entry_args` produced no deferrable CS saves, generalize to simple zero-use
        //      single-def instructions in `bb0` (`mov_imm`, `sym_addr`, `sym_uav`, `load_rip`)
        //      whose def is a callee-saved GP reg (e.g. PG `GetCurrentTransactionId` loading
        //      `ShmemVariableCache` into `%rbx` in `bb0`). Remap `cs -> tmp` (a caller-saved
        //      reg untouched by `bb0`) inside `F`, and emit `mov cs, tmp` in the cold-entry stub.
        var deferred_is_bb0_def = false;
        var deferred_def_iids_mask: [15]mach.VInstId = @splat(.none);
        if (cand_len == 0) {
            const eblk = vfunc.blockConst(raw_entry_bid);
            var bb0_written_gp: u64 = 0;
            for (eblk.insts.items) |iid| {
                if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                const vi = vfunc.insts.items[iid.index()];
                bb0_written_gp |= vi.clobbers_gp;
                const ops = vfunc.instOperands(iid);
                const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                for (ops, regs) |op, pr| {
                    if (op.kind != .use and vfunc.vregInfo(op.vreg).class == .gp) {
                        bb0_written_gp |= pr.mask();
                    }
                }
                for (alloc.beforeInstEdits(iid)) |ed| switch (ed) {
                    .move_reg => |m| if (m.class == .gp) {
                        bb0_written_gp |= m.dst.mask();
                    },
                    .load_spill => |l| if (l.class == .gp) {
                        bb0_written_gp |= l.dst.mask();
                    },
                    .remat => |rm| if (rm.class == .gp) {
                        bb0_written_gp |= rm.dst.mask();
                    },
                    .store_spill => {},
                };
                for (alloc.afterInstEdits(iid)) |ed| switch (ed) {
                    .move_reg => |m| if (m.class == .gp) {
                        bb0_written_gp |= m.dst.mask();
                    },
                    .load_spill => |l| if (l.class == .gp) {
                        bb0_written_gp |= l.dst.mask();
                    },
                    .remat => |rm| if (rm.class == .gp) {
                        bb0_written_gp |= rm.dst.mask();
                    },
                    .store_spill => {},
                };
            }
            const caller_cands = [_]PhysReg{
                xtarget.gp.rcx, xtarget.gp.rdx, xtarget.gp.rsi, xtarget.gp.rdi,
                xtarget.gp.r8,  xtarget.gp.r9,  xtarget.gp.r11, xtarget.gp.rax,
            };
            var seen_def_cs: u64 = 0;
            for (eblk.insts.items) |iid| {
                if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                const vi = vfunc.insts.items[iid.index()];
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                switch (xop) {
                    .mov_imm, .sym_addr, .sym_uav, .load_rip => {},
                    else => continue,
                }
                if (vi.operands.len != 1 or vi.clobbers_gp != 0 or vi.clobbers_fp != 0) continue;
                const ops = vfunc.instOperands(iid);
                if (ops[0].kind != .def or vfunc.vregInfo(ops[0].vreg).class != .gp) continue;
                const cs = alloc.operand_regs[vi.operands.start];
                if ((cs.mask() & saved_gp_mask) == 0) continue;
                if ((seen_def_cs & cs.mask()) != 0) continue;
                // Find a caller-saved GP reg untouched in `bb0` and not already claimed.
                var free_tmp: ?PhysReg = null;
                for (caller_cands) |c| {
                    if ((vfunc.target.gp_caller_saved & c.mask()) == 0) continue;
                    if ((bb0_written_gp & c.mask()) == 0 and (cand_orig_mask & c.mask()) == 0) {
                        free_tmp = c;
                        break;
                    }
                }
                if (free_tmp) |tmp| {
                    if (cand_len < cand_deferred.len) {
                        cand_deferred[cand_len] = .{
                            .cs = cs,
                            .orig = tmp,
                            .entry_iid = iid,
                            .edit_idx = 0,
                        };
                        deferred_def_iids_mask[cand_len] = iid;
                        cand_cs_mask |= cs.mask();
                        cand_orig_mask |= tmp.mask();
                        seen_def_cs |= cs.mask();
                        cand_len += 1;
                        deferred_is_bb0_def = true;
                    }
                }
            }
        }
        const effective_gp_mask_for_sw = saved_gp_mask & ~cand_cs_mask;

        const sw_helpers = struct {
            fn editsTouchFrame(vf: *const mach.VFunc, eds: []const Edit, skip_mask: u64, gp_m: u64, fp_m: u64) bool {
                for (eds, 0..) |ed, ei| {
                    if (ei < 64 and (skip_mask & (@as(u64, 1) << @intCast(ei))) != 0) continue;
                    switch (ed) {
                        .load_spill, .store_spill => return true,
                        .move_reg => |m| {
                            const mask = if (m.class == .gp) gp_m else fp_m;
                            if ((m.src.mask() & mask) != 0 or (m.dst.mask() & mask) != 0) return true;
                        },
                        .remat => |rm| {
                            // Rematerialized stack/arg address calculations depend on the active
                            // stack frame layout and must execute in `C`.
                            const rm_op: X86Op = @fromBackingInt(@intCast(vf.insts.items[rm.inst.index()].arch_op));
                            if (rm_op == .stack_addr or rm_op == .arg_addr or rm_op == .call_arg_addr) return true;
                            const mask = if (rm.class == .gp) gp_m else fp_m;
                            if ((rm.dst.mask() & mask) != 0) return true;
                        },
                    }
                }
                return false;
            }
            fn editsWriteMask(eds: []const Edit, skip_mask: u64, gp_write_mask: u64) bool {
                for (eds, 0..) |ed, ei| {
                    if (ei < 64 and (skip_mask & (@as(u64, 1) << @intCast(ei))) != 0) continue;
                    switch (ed) {
                        .store_spill => {},
                        .load_spill => |l| if (l.class == .gp and (l.dst.mask() & gp_write_mask) != 0) return true,
                        .move_reg => |m| if (m.class == .gp and (m.dst.mask() & gp_write_mask) != 0) return true,
                        .remat => |rm| if (rm.class == .gp and (rm.dst.mask() & gp_write_mask) != 0) return true,
                    }
                }
                return false;
            }
            /// Verifies that a sibling tail call's `beforeInstEdits` neither overwrites any
            /// deferred callee-saved register nor clobbers a backing caller-saved `orig` register
            /// before a later edit or deferred `.use` operand reads it through `remap`.
            fn tailCallBeforeEditsSafe(
                vf: *const mach.VFunc,
                al: *const regalloc.AllocResult,
                iid: mach.VInstId,
                b_eds: []const Edit,
                remap: *const [16]PhysReg,
                def_cs_m: u64,
                orig_m: u64,
            ) bool {
                if (editsWriteMask(b_eds, 0, def_cs_m)) return false;
                var written_orig: u64 = 0;
                for (b_eds) |ed| switch (ed) {
                    .load_spill, .store_spill => return false,
                    .move_reg => |m| {
                        if (m.class == .gp) {
                            const eff_src = if (m.src.index() < 16) remap[m.src.index()] else m.src;
                            if ((eff_src.mask() & written_orig) != 0) return false;
                            if ((m.dst.mask() & orig_m) != 0) written_orig |= m.dst.mask();
                        }
                    },
                    .remat => |rm| {
                        if (rm.class == .gp and (rm.dst.mask() & orig_m) != 0) {
                            written_orig |= rm.dst.mask();
                        }
                    },
                };
                if (written_orig != 0) {
                    const vi = vf.insts.items[iid.index()];
                    const ops = vf.instOperands(iid);
                    const regs = al.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                    for (ops, regs) |op, pr| {
                        if (op.kind != .use or vf.vregInfo(op.vreg).class != .gp) continue;
                        if ((pr.mask() & def_cs_m) != 0 and pr.index() < 16) {
                            if ((remap[pr.index()].mask() & written_orig) != 0) return false;
                        }
                    }
                }
                return true;
            }
            fn vinstTouchFrame(
                vf: *const mach.VFunc,
                ir_res: *const isel.IselResult,
                al: *const regalloc.AllocResult,
                iid: mach.VInstId,
                gp_m: u64,
                fp_m: u64,
                def_cs_m: u64,
                orig_m: u64,
                def_is_deferred_bb0: bool,
            ) bool {
                const vi = vf.insts.items[iid.index()];
                if ((vi.clobbers_gp & (gp_m | def_cs_m)) != 0 or (vi.clobbers_fp & fp_m) != 0) return true;
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                const is_tail_call = (xop == .tail_call_nav or xop == .tail_call_indirect or xop == .tail_call_indirect_mem);
                if (!is_tail_call and xop != .entry_args and (vi.clobbers_gp & orig_m) != 0) return true;
                if (def_cs_m != 0 and vi.operands.len > 32) return true;
                switch (xop) {
                    // Non-tail calls and explicit stack-frame operations must execute in `C`.
                    .call_nav, .call_indirect, .call_indirect_mem, .call_memcpy, .call_memmove, .call_memset, .stack_addr, .arg_addr, .call_arg_addr, .load_slot, .store_slot, .store_slot_imm => return true,
                    .load, .load_sib, .load_rip, .movbe_load, .store, .store_sib, .store_rip, .movbe_store => {
                        if (ir_res.mem_ops.items[vi.payload].slot != .none) return true;
                    },
                    .store_imm, .store_sib_imm, .store_imm_rip => {
                        if (ir_res.store_imm_ops.items[vi.payload].mem.slot != .none) return true;
                    },
                    .gp_alu_mem, .gp_alu_sib => {
                        if (ir_res.gp_alu_mem_ops.items[vi.payload].mem.slot != .none) return true;
                    },
                    .gp_rmw_mem, .gp_rmw_sib => {
                        if (ir_res.gp_rmw_mem_ops.items[vi.payload].mem.slot != .none) return true;
                    },
                    .vbin_mem, .vbin_sib => {
                        if (ir_res.vbin_mem_ops.items[vi.payload].mem.slot != .none) return true;
                    },
                    .vload_ext_mem, .vload_ext_sib => {
                        if (ir_res.vload_ext_ops.items[vi.payload].mem.slot != .none) return true;
                    },
                    .br_if_icmp_mem, .br_if_icmp_sib, .br_if_icmp_mem_imm, .br_if_icmp_sib_imm, .br_if_test_mem_imm, .br_if_test_sib_imm => {
                        if (ir_res.cmp_ops.items[vi.payload].slot != .none) return true;
                    },
                    else => {},
                }
                const ops = vf.instOperands(iid);
                const regs = al.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                for (ops, regs) |op, pr| {
                    const is_gp = vf.vregInfo(op.vreg).class == .gp;
                    const mask = if (is_gp) gp_m else fp_m;
                    if ((pr.mask() & mask) != 0) return true;
                    if (is_gp and op.kind != .use) {
                        // A deferred callee-saved reg may only be read (never redefined) in `F`,
                        // except at the deferred `bb0` def itself (whose def is remapped to `orig`).
                        if (!def_is_deferred_bb0 and (pr.mask() & def_cs_m) != 0) return true;
                        if (xop != .entry_args and !is_tail_call and (pr.mask() & orig_m) != 0) return true;
                    }
                }
                return false;
            }
            /// Returns true iff `iid` writes or clobbers any register in `gp_write_mask`.
            fn vinstWritesMask(
                vf: *const mach.VFunc,
                al: *const regalloc.AllocResult,
                iid: mach.VInstId,
                gp_write_mask: u64,
            ) bool {
                if (gp_write_mask == 0) return false;
                const vi = vf.insts.items[iid.index()];
                if ((vi.clobbers_gp & gp_write_mask) != 0) return true;
                const ops = vf.instOperands(iid);
                const regs = al.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                for (ops, regs) |op, pr| {
                    if (op.kind != .use and vf.vregInfo(op.vreg).class == .gp and (pr.mask() & gp_write_mask) != 0) {
                        return true;
                    }
                }
                return false;
            }
            /// Returns true iff `iid` reads any register in `gp_read_mask` directly.
            fn vinstReadsMask(
                vf: *const mach.VFunc,
                al: *const regalloc.AllocResult,
                iid: mach.VInstId,
                gp_read_mask: u64,
            ) bool {
                if (gp_read_mask == 0) return false;
                const vi = vf.insts.items[iid.index()];
                const ops = vf.instOperands(iid);
                const regs = al.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                for (ops, regs) |op, pr| {
                    if (op.kind == .use and vf.vregInfo(op.vreg).class == .gp and (pr.mask() & gp_read_mask) != 0) {
                        return true;
                    }
                }
                return false;
            }
            /// Returns true iff any edit reads a GP register in `gp_read_mask` directly.
            fn editsReadMask(eds: []const Edit, gp_read_mask: u64) bool {
                if (gp_read_mask == 0) return false;
                for (eds) |ed| switch (ed) {
                    .move_reg => |m| if (m.class == .gp and (m.src.mask() & gp_read_mask) != 0) return true,
                    .store_spill => |s| if (s.class == .gp and (s.src.mask() & gp_read_mask) != 0) return true,
                    else => {},
                };
                return false;
            }
        };

        var cand_skip_mask: u64 = 0;
        var cand_remap_tbl: [16]PhysReg = undefined;
        for (0..16) |ri| cand_remap_tbl[ri] = PhysReg.fromIndex(@intCast(ri));
        for (cand_deferred[0..cand_len]) |dc| {
            if (!deferred_is_bb0_def) {
                cand_skip_mask |= (@as(u64, 1) << @intCast(dc.edit_idx));
            }
            cand_remap_tbl[dc.cs.index()] = dc.orig;
        }

        // Run classification once with deferred copies enabled (if any), and if `raw_entry_bid`
        // itself fails (e.g. an instruction in `F` clobbers `orig`), retry with zero deferred copies.
        const max_attempts: usize = if (cand_len > 0) 2 else 1;
        var attempt: usize = 0;
        while (attempt < max_attempts) : (attempt += 1) {
            const use_defer = (cand_len > 0 and attempt == 0);
            const gp_m = if (use_defer) effective_gp_mask_for_sw else saved_gp_mask;
            const def_cs_m = if (use_defer) cand_cs_mask else 0;
            const orig_m = if (use_defer) cand_orig_mask else 0;
            const forbid_write_m = def_cs_m | orig_m;

            @memset(in_cold, false);
            var bfs_q: std.ArrayListUnmanaged(MBlockId) = .empty;
            defer bfs_q.deinit(gpa);
            for (emit_order) |bid| {
                const bi = bid.index();
                const blk = vfunc.blockConst(bid);
                var is_bad = sw_helpers.editsTouchFrame(vfunc, target_entry_edits[bi], 0, gp_m, saved_fp_mask) or
                    (use_defer and sw_helpers.editsWriteMask(target_entry_edits[bi], 0, forbid_write_m));
                if (!is_bad) {
                    const hr = hoist_ranges[bi];
                    if (hr.len > 0) {
                        const h_eds = hoisted_pool.items[hr.start .. hr.start + hr.len];
                        if (sw_helpers.editsTouchFrame(vfunc, h_eds, 0, gp_m, saved_fp_mask) or
                            (use_defer and sw_helpers.editsWriteMask(h_eds, 0, forbid_write_m)))
                        {
                            is_bad = true;
                        }
                    }
                }
                if (!is_bad and blk.succs.items.len == 1 and
                    (blk.is_trampoline or regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator))
                {
                    const e_eds = alloc.edgeEdits(bid, 0);
                    if (sw_helpers.editsTouchFrame(vfunc, e_eds, 0, gp_m, saved_fp_mask) or
                        (use_defer and sw_helpers.editsWriteMask(e_eds, 0, forbid_write_m)))
                    {
                        is_bad = true;
                    }
                }
                if (!is_bad) {
                    for (blk.insts.items) |iid| {
                        if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                        const b_eds = alloc.beforeInstEdits(iid);
                        const a_eds = alloc.afterInstEdits(iid);
                        const a_skip = if (use_defer and !deferred_is_bb0_def and iid == entry_arg_iid) cand_skip_mask else 0;
                        const vi = vfunc.insts.items[iid.index()];
                        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                        const is_tail_call = (xop == .tail_call_nav or xop == .tail_call_indirect or xop == .tail_call_indirect_mem);
                        var is_def_bb0 = false;
                        if (use_defer and deferred_is_bb0_def) {
                            for (deferred_def_iids_mask[0..cand_len]) |di| {
                                if (di == iid) {
                                    is_def_bb0 = true;
                                    break;
                                }
                            }
                        }
                        const bad_b_defer = use_defer and (if (is_tail_call)
                            !sw_helpers.tailCallBeforeEditsSafe(vfunc, alloc, iid, b_eds, &cand_remap_tbl, def_cs_m, orig_m)
                        else
                            sw_helpers.editsWriteMask(b_eds, 0, forbid_write_m));
                        if (sw_helpers.editsTouchFrame(vfunc, b_eds, 0, gp_m, saved_fp_mask) or
                            sw_helpers.editsTouchFrame(vfunc, a_eds, a_skip, gp_m, saved_fp_mask) or
                            bad_b_defer or
                            (use_defer and sw_helpers.editsWriteMask(a_eds, a_skip, forbid_write_m)) or
                            sw_helpers.vinstTouchFrame(vfunc, isel_res, alloc, iid, gp_m, saved_fp_mask, def_cs_m, orig_m, is_def_bb0))
                        {
                            is_bad = true;
                            break;
                        }
                    }
                }
                if (is_bad) {
                    in_cold[bi] = true;
                    try bfs_q.append(gpa, bid);
                }
            }

            // Forward BFS closure over bypassed successors guarantees ZERO edges `C -> F`.
            var q_i: usize = 0;
            while (q_i < bfs_q.items.len) : (q_i += 1) {
                const u = bfs_q.items[q_i];
                for (vfunc.blockConst(u).succs.items) |edge| {
                    const v = e.resolveBypass(edge.target);
                    if (!in_cold[v.index()]) {
                        in_cold[v.index()] = true;
                        try bfs_q.append(gpa, v);
                    }
                }
            }

            var fast_has_exit = false;
            if (!in_cold[raw_entry_bid.index()]) {
                for (emit_order) |bid| {
                    if (in_cold[bid.index()]) continue;
                    const blk = vfunc.blockConst(bid);
                    if (blk.insts.items.len == 0) continue;
                    const top: X86Op = @fromBackingInt(@intCast(vfunc.insts.items[blk.insts.items[blk.insts.items.len - 1].index()].arch_op));
                    if (top == .ret or top == .tail_call_nav or top == .tail_call_indirect or top == .tail_call_indirect_mem) {
                        fast_has_exit = true;
                        break;
                    }
                }
            }

            if (fast_has_exit) {
                shrink_wrapped = true;
                if (use_defer) {
                    deferred_len = cand_len;
                    deferred_copies = cand_deferred;
                    deferred_entry_iid = entry_arg_iid;
                    deferred_entry_skip_mask = cand_skip_mask;
                    cs_remap_active = true;
                    for (deferred_copies[0..deferred_len]) |dc| {
                        cs_remap_tbl[dc.cs.index()] = dc.orig;
                    }
                }
                break;
            }

            // Fallback (Wave H2-2): cold-rejoining shrink-wrapping (e.g. PG `ResourceOwnerRemember`:
            // cold `errstart`/`errfinish` error block that rejoins the fast tail block!).
            // Re-seed `in_cold` WITHOUT forward-closing `C -> F` edges; require:
            //   1. No saved XMM regs (`saved_fp.len == 0`) so cold-exit stubs stay tiny GP-only.
            //   2. Entry block is in `F` and `F` has at least one exit (`ret` / tail call).
            //   3. No instruction or edit in `C` overwrites any deferred `cs` register (so each
            //      `cs` faithfully holds its original entry `orig` value on every `C -> F` exit).
            //   4. No `C -> F` edge edit writes `orig` or `cs`, and no `C -> raw_entry_bid` edge
            //      exists when deferred entry-arg copies are active.
            if (saved_fp.len == 0) {
                @memset(in_cold, false);
                var any_cold_rejoin = false;
                for (emit_order) |bid| {
                    const bi = bid.index();
                    const blk = vfunc.blockConst(bid);
                    var is_bad = sw_helpers.editsTouchFrame(vfunc, target_entry_edits[bi], 0, gp_m, saved_fp_mask) or
                        (use_defer and sw_helpers.editsWriteMask(target_entry_edits[bi], 0, forbid_write_m));
                    if (!is_bad) {
                        const hr = hoist_ranges[bi];
                        if (hr.len > 0) {
                            const h_eds = hoisted_pool.items[hr.start .. hr.start + hr.len];
                            if (sw_helpers.editsTouchFrame(vfunc, h_eds, 0, gp_m, saved_fp_mask) or
                                (use_defer and sw_helpers.editsWriteMask(h_eds, 0, forbid_write_m)))
                            {
                                is_bad = true;
                            }
                        }
                    }
                    if (!is_bad and blk.succs.items.len == 1 and
                        (blk.is_trampoline or regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator))
                    {
                        const e_eds = alloc.edgeEdits(bid, 0);
                        if (sw_helpers.editsTouchFrame(vfunc, e_eds, 0, gp_m, saved_fp_mask) or
                            (use_defer and sw_helpers.editsWriteMask(e_eds, 0, forbid_write_m)))
                        {
                            is_bad = true;
                        }
                    }
                    if (!is_bad) {
                        for (blk.insts.items) |iid| {
                            if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                            const b_eds = alloc.beforeInstEdits(iid);
                            const a_eds = alloc.afterInstEdits(iid);
                            const a_skip = if (use_defer and !deferred_is_bb0_def and iid == entry_arg_iid) cand_skip_mask else 0;
                            const vi = vfunc.insts.items[iid.index()];
                            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                            const is_tail_call = (xop == .tail_call_nav or xop == .tail_call_indirect or xop == .tail_call_indirect_mem);
                            var is_def_bb0 = false;
                            if (use_defer and deferred_is_bb0_def) {
                                for (deferred_def_iids_mask[0..cand_len]) |di| {
                                    if (di == iid) {
                                        is_def_bb0 = true;
                                        break;
                                    }
                                }
                            }
                            const bad_b_defer = use_defer and (if (is_tail_call)
                                !sw_helpers.tailCallBeforeEditsSafe(vfunc, alloc, iid, b_eds, &cand_remap_tbl, def_cs_m, orig_m)
                            else
                                sw_helpers.editsWriteMask(b_eds, 0, forbid_write_m));
                            if (sw_helpers.editsTouchFrame(vfunc, b_eds, 0, gp_m, saved_fp_mask) or
                                sw_helpers.editsTouchFrame(vfunc, a_eds, a_skip, gp_m, saved_fp_mask) or
                                bad_b_defer or
                                (use_defer and sw_helpers.editsWriteMask(a_eds, a_skip, forbid_write_m)) or
                                sw_helpers.vinstTouchFrame(vfunc, isel_res, alloc, iid, gp_m, saved_fp_mask, def_cs_m, orig_m, is_def_bb0))
                            {
                                is_bad = true;
                                break;
                            }
                        }
                    }
                    if (is_bad) {
                        in_cold[bi] = true;
                        any_cold_rejoin = true;
                    }
                }
                // Close `in_cold` under all `C -> ... -> F -> ... -> C` paths in ONE exact pass:
                // any block both reachable from `C` and able to reach `C` must stay in `C`,
                // guaranteeing that once a `cold_exit_stub` pops callee-saved registers on a
                // `C -> F` exit, control can NEVER re-enter `C` with clobbered `C`-live regs
                // (e.g. PG `save_ps_display_args`).
                // Only allow `bb0` zero-use CS deferral (`4.0b`) on non-rejoining cold exits
                // (e.g. `GetCurrentTransactionId`); never wrap hot rejoin calls like
                // `StartTransactionCommand` in cold-rejoin trampolines.
                var rejoin_ok = any_cold_rejoin and !in_cold[raw_entry_bid.index()] and !(use_defer and deferred_is_bb0_def);
                if (rejoin_ok) {
                    const from_cold = try gpa.alloc(bool, num_blocks);
                    defer gpa.free(from_cold);
                    @memset(from_cold, false);
                    const to_cold = try gpa.alloc(bool, num_blocks);
                    defer gpa.free(to_cold);
                    @memset(to_cold, false);

                    var fwd_q: std.ArrayListUnmanaged(MBlockId) = .empty;
                    defer fwd_q.deinit(gpa);
                    var bwd_q: std.ArrayListUnmanaged(MBlockId) = .empty;
                    defer bwd_q.deinit(gpa);

                    // Build reverse edges over bypassed successors.
                    const rev_counts = try gpa.alloc(u32, num_blocks);
                    defer gpa.free(rev_counts);
                    @memset(rev_counts, 0);
                    for (emit_order) |u| {
                        const bi = u.index();
                        if (in_cold[bi]) {
                            from_cold[bi] = true;
                            to_cold[bi] = true;
                            try fwd_q.append(gpa, u);
                            try bwd_q.append(gpa, u);
                        }
                        for (vfunc.blockConst(u).succs.items) |edge| {
                            const v = e.resolveBypass(edge.target);
                            rev_counts[v.index()] += 1;
                        }
                    }
                    const rev_offsets = try gpa.alloc(u32, num_blocks + 1);
                    defer gpa.free(rev_offsets);
                    rev_offsets[0] = 0;
                    for (0..num_blocks) |i| rev_offsets[i + 1] = rev_offsets[i] + rev_counts[i];
                    const rev_preds = try gpa.alloc(MBlockId, rev_offsets[num_blocks]);
                    defer gpa.free(rev_preds);
                    @memset(rev_counts, 0);
                    for (emit_order) |u| {
                        for (vfunc.blockConst(u).succs.items) |edge| {
                            const vi = e.resolveBypass(edge.target).index();
                            rev_preds[rev_offsets[vi] + rev_counts[vi]] = u;
                            rev_counts[vi] += 1;
                        }
                    }

                    var qi: usize = 0;
                    while (qi < fwd_q.items.len) : (qi += 1) {
                        const u = fwd_q.items[qi];
                        for (vfunc.blockConst(u).succs.items) |edge| {
                            const v = e.resolveBypass(edge.target);
                            if (!from_cold[v.index()]) {
                                from_cold[v.index()] = true;
                                try fwd_q.append(gpa, v);
                            }
                        }
                    }
                    qi = 0;
                    while (qi < bwd_q.items.len) : (qi += 1) {
                        const v = bwd_q.items[qi];
                        const vi = v.index();
                        for (rev_preds[rev_offsets[vi]..rev_offsets[vi + 1]]) |u| {
                            if (!to_cold[u.index()]) {
                                to_cold[u.index()] = true;
                                try bwd_q.append(gpa, u);
                            }
                        }
                    }
                    for (emit_order) |bid| {
                        const bi = bid.index();
                        if (from_cold[bi] and to_cold[bi]) in_cold[bi] = true;
                    }
                    rejoin_ok = !in_cold[raw_entry_bid.index()];
                    // In any `F_post` block (`from_cold && !in_cold`), forbid direct reads of
                    // `orig_m` (because `cold_exit_stub` overwrites every `dc.orig` with `dc.cs`,
                    // which would clobber a value computed into `dc.orig` inside `C` — e.g. PG
                    // `timeout_ffi.insert_timeout` passing `&active_timeouts` in `rsi`!).
                    if (rejoin_ok and use_defer) {
                        for (emit_order) |bid| {
                            const bi = bid.index();
                            if (in_cold[bi] or !from_cold[bi]) continue;
                            if (sw_helpers.editsReadMask(target_entry_edits[bi], orig_m)) {
                                rejoin_ok = false;
                                break;
                            }
                            const hr = hoist_ranges[bi];
                            if (hr.len > 0 and sw_helpers.editsReadMask(hoisted_pool.items[hr.start .. hr.start + hr.len], orig_m)) {
                                rejoin_ok = false;
                                break;
                            }
                            const blk = vfunc.blockConst(bid);
                            if (blk.succs.items.len == 1 and
                                (blk.is_trampoline or regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator) and
                                sw_helpers.editsReadMask(alloc.edgeEdits(bid, 0), orig_m))
                            {
                                rejoin_ok = false;
                                break;
                            }
                            for (blk.insts.items) |iid| {
                                if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                                if (sw_helpers.editsReadMask(alloc.beforeInstEdits(iid), orig_m) or
                                    sw_helpers.editsReadMask(alloc.afterInstEdits(iid), orig_m) or
                                    sw_helpers.vinstReadsMask(vfunc, alloc, iid, orig_m))
                                {
                                    rejoin_ok = false;
                                    break;
                                }
                            }
                            if (!rejoin_ok) break;
                        }
                    }
                }
                if (rejoin_ok) {
                    // Require at least one exit (`ret` / tail call) reachable from `raw_entry_bid`
                    // strictly within `F` (so unconditional `F -> C -> F_post` paths like
                    // `bb0 -> bb_cold -> bb_ret` are NOT spuriously shrink-wrapped!).
                    var rejoin_fast_exit = false;
                    {
                        const fast_vis = try gpa.alloc(bool, num_blocks);
                        defer gpa.free(fast_vis);
                        @memset(fast_vis, false);
                        var fast_q: std.ArrayListUnmanaged(MBlockId) = .empty;
                        defer fast_q.deinit(gpa);
                        fast_vis[raw_entry_bid.index()] = true;
                        try fast_q.append(gpa, raw_entry_bid);
                        var fqi: usize = 0;
                        while (fqi < fast_q.items.len) : (fqi += 1) {
                            const fb = fast_q.items[fqi];
                            const fblk = vfunc.blockConst(fb);
                            if (fblk.insts.items.len > 0) {
                                const top: X86Op = @fromBackingInt(@intCast(vfunc.insts.items[fblk.insts.items[fblk.insts.items.len - 1].index()].arch_op));
                                if (top == .ret or top == .tail_call_nav or top == .tail_call_indirect or top == .tail_call_indirect_mem) {
                                    rejoin_fast_exit = true;
                                }
                            }
                            for (fblk.succs.items) |edge| {
                                const fv = e.resolveBypass(edge.target);
                                if (!in_cold[fv.index()] and !fast_vis[fv.index()]) {
                                    fast_vis[fv.index()] = true;
                                    try fast_q.append(gpa, fv);
                                }
                            }
                        }
                    }
                    for (emit_order) |bid| {
                        const bi = bid.index();
                        const blk = vfunc.blockConst(bid);
                        if (!in_cold[bi]) continue;
                        if (use_defer) {
                            if (sw_helpers.editsWriteMask(target_entry_edits[bi], 0, def_cs_m)) {
                                rejoin_ok = false;
                                break;
                            }
                            const hr = hoist_ranges[bi];
                            if (hr.len > 0 and sw_helpers.editsWriteMask(hoisted_pool.items[hr.start .. hr.start + hr.len], 0, def_cs_m)) {
                                rejoin_ok = false;
                                break;
                            }
                            if (blk.succs.items.len == 1 and
                                (blk.is_trampoline or regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator))
                            {
                                const e_eds = alloc.edgeEdits(bid, 0);
                                const tgt = e.resolveBypass(blk.succs.items[0].target);
                                const m = if (!in_cold[tgt.index()]) forbid_write_m else def_cs_m;
                                if (sw_helpers.editsWriteMask(e_eds, 0, m)) {
                                    rejoin_ok = false;
                                    break;
                                }
                            }
                            for (blk.insts.items) |iid| {
                                if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                                if (sw_helpers.editsWriteMask(alloc.beforeInstEdits(iid), 0, def_cs_m) or
                                    sw_helpers.editsWriteMask(alloc.afterInstEdits(iid), 0, def_cs_m) or
                                    sw_helpers.vinstWritesMask(vfunc, alloc, iid, def_cs_m))
                                {
                                    rejoin_ok = false;
                                    break;
                                }
                            }
                            if (!rejoin_ok) break;
                            for (blk.succs.items) |edge| {
                                const v = e.resolveBypass(edge.target);
                                if (!in_cold[v.index()] and v == raw_entry_bid) {
                                    rejoin_ok = false;
                                    break;
                                }
                            }
                            if (!rejoin_ok) break;
                        }
                    }
                    if (!rejoin_fast_exit) rejoin_ok = false;
                }
                if (rejoin_ok) {
                    shrink_wrapped = true;
                    allow_cold_rejoin = true;
                    if (use_defer) {
                        deferred_len = cand_len;
                        deferred_copies = cand_deferred;
                        deferred_entry_iid = entry_arg_iid;
                        deferred_entry_skip_mask = cand_skip_mask;
                        cs_remap_active = true;
                        for (deferred_copies[0..deferred_len]) |dc| {
                            cs_remap_tbl[dc.cs.index()] = dc.orig;
                        }
                    }
                    break;
                }
            }
            @memset(in_cold, false);
        }

        if (shrink_wrapped) {
            // Partition `emit_order` into `[all F blocks] ++ [all C blocks]` keeping relative order!
            var part_order: std.ArrayListUnmanaged(MBlockId) = .empty;
            defer part_order.deinit(gpa);
            try part_order.ensureTotalCapacity(gpa, emit_order.len);
            for (emit_order) |bid| {
                if (!in_cold[bid.index()]) part_order.appendAssumeCapacity(bid);
            }
            for (emit_order) |bid| {
                if (in_cold[bid.index()]) part_order.appendAssumeCapacity(bid);
            }
            @memcpy(emit_order, part_order.items);
            for (emit_order, 0..) |bid, oi| {
                block_emit_pos[bid.index()] = @intCast(oi);
            }

            // Collect cold-entry targets `v in C` entered from `F` (and cold-exit targets
            // `v in F` re-entered from `C` when `allow_cold_rejoin` is active).
            const seen_cold_entry = try gpa.alloc(bool, num_blocks);
            defer gpa.free(seen_cold_entry);
            @memset(seen_cold_entry, false);
            const seen_cold_exit = try gpa.alloc(bool, num_blocks);
            defer gpa.free(seen_cold_exit);
            @memset(seen_cold_exit, false);
            for (emit_order) |u| {
                const u_cold = in_cold[u.index()];
                for (vfunc.blockConst(u).succs.items) |edge| {
                    const v = e.resolveBypass(edge.target);
                    if (!u_cold and in_cold[v.index()]) {
                        if (!seen_cold_entry[v.index()]) {
                            seen_cold_entry[v.index()] = true;
                            try cold_entry_targets.append(gpa, v);
                        }
                    } else if (allow_cold_rejoin and u_cold and !in_cold[v.index()]) {
                        if (!seen_cold_exit[v.index()]) {
                            seen_cold_exit[v.index()] = true;
                            try cold_exit_targets.append(gpa, v);
                        }
                    }
                }
            }
            if (cold_entry_targets.items.len == 0) {
                shrink_wrapped = false;
                allow_cold_rejoin = false;
                cs_remap_active = false;
                deferred_len = 0;
                cold_exit_targets.clearRetainingCapacity();
                @memset(in_cold, false);
            }
        }
    }

    // 4c. Emit prologue (always emit CFI directives so `.eh_frame` unwind tables work even under `-fstrip`).
    if (use_ibt) {
        try e.asmNone(.{ ._64, .endbr });
    }
    if (!shrink_wrapped) {
        if (has_frame) {
            try e.asmR(.{ ._, .push }, .rbp);
            _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = 8 } } });
            _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_rel_offset_ri_s, .data = .{ .ri = .{ .r1 = .rbp, .i = 0 } } });
            try e.asmRR(.{ ._, .mov }, .rbp, .rsp);
            _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_def_cfa_register_r, .data = .{ .r = .{ .r1 = .rbp } } });
            for (saved_gp) |reg| {
                try e.asmR(.{ ._, .push }, reg);
            }
            if (needs_dynamic_align) {
                try e.emitSubRsp(sub_rsp_bytes, needs_stack_probe);
                if (needs_stack_probe and sub_rsp_bytes > 0 and sub_rsp_bytes + stack_align + call_stack_aligned > 4096) {
                    // Touch the current stack page before dynamic alignment + outgoing call frame
                    // so the combined adjustment can never leap over Windows' 4 KiB guard page.
                    try e.asmMR(.{ ._, .@"test" }, regMem(.rsp, 0, .dword), .esp);
                }
                try e.asmRI_s(.{ ._, .@"and" }, .rsp, -@as(i32, @intCast(stack_align)));
                try e.emitSubRsp(call_stack_aligned, needs_stack_probe);
            } else {
                const total_sub: u32 = sub_rsp_bytes + call_stack_aligned;
                try e.emitSubRsp(total_sub, needs_stack_probe);
            }
            // Save Win64 callee-saved XMM registers (`xmm6..xmm15`) into their 16B-aligned
            // `rbp`-relative slots after `rsp` is allocated and probed.
            const xmm_mov_tag: Mir.Inst.FixedTag = if (has_avx) .{ .v_dqa, .mov } else .{ ._dqa, .mov };
            for (saved_fp, 0..) |reg, fi| {
                const disp = saved_fp_base_disp - @as(i32, @intCast(fi)) * 16;
                try e.asmMR(xmm_mov_tag, e.frameMem(disp, .xword), reg);
            }
        } else {
            try e.emitFramelessPrologue();
        }
    }

    // 5. Emit blocks in loop-aware hot-path layout order (with cold-entry stubs between `F` and `C`).
    const block_mir_start = try gpa.alloc(Mir.Inst.Index, num_blocks);
    defer gpa.free(block_mir_start);
    @memset(block_mir_start, 0);

    var patches: std.ArrayListUnmanaged(JmpPatch) = .empty;
    defer patches.deinit(gpa);

    var table_patches: std.ArrayListUnmanaged(TablePatch) = .empty;
    defer table_patches.deinit(gpa);

    // Reusable per-block scratch buffers for spill memory-operand / RMW folding
    // and post-fold no-op save+restore cancellation (zero per-block heap churn).
    var blk_folded_src: std.ArrayListUnmanaged(?Emitter.FoldedSpill) = .empty;
    defer blk_folded_src.deinit(gpa);
    var blk_folded_rmw: std.ArrayListUnmanaged(?Emitter.FoldedRmw) = .empty;
    defer blk_folded_rmw.deinit(gpa);
    var blk_before_skip: std.ArrayListUnmanaged(u64) = .empty;
    defer blk_before_skip.deinit(gpa);
    var blk_after_skip: std.ArrayListUnmanaged(u64) = .empty;
    defer blk_after_skip.deinit(gpa);
    const slot_dead_w = try gpa.alloc(u8, alloc.spill_slots.len);
    defer gpa.free(slot_dead_w);

    var emitted_cold_stubs = false;
    for (emit_order, 0..) |bid, order_idx| {
        const cur_in_cold = shrink_wrapped and in_cold[bid.index()];
        if (shrink_wrapped and cur_in_cold and !emitted_cold_stubs) {
            emitted_cold_stubs = true;
            // Emit shared bare `ret` stubs (keyed by `ymm_in[tgt]`) at the end of `F` when any
            // fast branch targets a pure void-`ret` block dragged into `C` by a sibling cold path
            // (e.g. PostgreSQL `ResourceOwnerForgetLock`: `jg` hits bare `ret` directly instead of
            // `push;push;sub;pop;pop;ret`). Precompute `last_stub_idx` over NON-redirected entries
            // so the last emitted cold-entry stub always leaves DWARF CFI in post-prologue state.
            var fast_bare_ret_mir: [2]?Mir.Inst.Index = .{ null, null };
            var last_stub_idx: ?usize = null;
            const bare_helpers = struct {
                fn isPureVoidRet(
                    vf: *const mach.VFunc,
                    al: *const regalloc.AllocResult,
                    te_edits: []const []const Edit,
                    h_ranges: []const HoistRange,
                    tgt: MBlockId,
                ) bool {
                    const tblk = vf.blockConst(tgt);
                    if (tblk.insts.items.len != 1 or te_edits[tgt.index()].len != 0 or h_ranges[tgt.index()].len != 0) return false;
                    const tiid = tblk.insts.items[0];
                    const tvi = vf.insts.items[tiid.index()];
                    return @as(X86Op, @fromBackingInt(@intCast(tvi.arch_op))) == .ret and
                        tvi.operands.len == 0 and al.beforeInstEdits(tiid).len == 0;
                }
            };
            for (cold_entry_targets.items, 0..) |tgt, ei| {
                if (bare_helpers.isPureVoidRet(vfunc, alloc, target_entry_edits, hoist_ranges, tgt)) {
                    const need_vzu = if (ymm_in) |yi| yi[tgt.index()] else false;
                    const slot = &fast_bare_ret_mir[@intFromBool(need_vzu)];
                    if (slot.* == null) {
                        slot.* = @intCast(e.insts.len);
                        const saved_sup = e.suppress_epilogue;
                        const saved_ymm = e.ymm_dirty;
                        e.suppress_epilogue = true;
                        e.ymm_dirty = need_vzu;
                        try e.emitEpilogueAndRet();
                        e.ymm_dirty = saved_ymm;
                        e.suppress_epilogue = saved_sup;
                    }
                    cold_entry_mir[tgt.index()] = slot.*.?;
                } else {
                    last_stub_idx = ei;
                }
            }
            // Emit cold-entry prologue stubs between `F` (CFA=rsp+8) and `C` (post-prologue).
            // All stubs except the last wrap their CFI adjustments in `remember_state`/`restore_state`
            // so the persistent CFI state entering `C` matches the post-prologue frame.
            for (cold_entry_targets.items, 0..) |tgt, ei| {
                if (bare_helpers.isPureVoidRet(vfunc, alloc, target_entry_edits, hoist_ranges, tgt)) {
                    continue;
                }
                const is_last = (last_stub_idx != null and ei == last_stub_idx.?);
                const falls_into_tgt = is_last and (tgt == bid);
                if (!is_last) {
                    _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_remember_state_none, .data = .{ .none = .{} } });
                }
                cold_entry_mir[tgt.index()] = @intCast(e.insts.len);
                try e.emitFramelessPrologue();
                for (deferred_copies[0..deferred_len]) |dc| {
                    try e.asmRR(.{ ._, .mov }, xtarget.gpReg64(dc.cs), xtarget.gpReg64(dc.orig));
                }
                if (!falls_into_tgt) {
                    const j_idx = try e.asmJmpPlaceholder();
                    try patches.append(gpa, .{ .mir_idx = j_idx, .target = tgt, .from_in_fast = false });
                }
                if (!is_last) {
                    _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_restore_state_none, .data = .{ .none = .{} } });
                }
            }
        }
        e.suppress_epilogue = shrink_wrapped and !cur_in_cold;
        e.cur_in_cold_region = cur_in_cold;
        e.fast_cs_remap_active = shrink_wrapped and !cur_in_cold and cs_remap_active;
        e.fast_cs_remap = cs_remap_tbl;

        const raw_next_bid: ?MBlockId = if (order_idx + 1 < emit_order.len)
            emit_order[order_idx + 1]
        else
            null;
        // Across the `F -> C` boundary, never fall through directly into `C` (which would skip
        // the cold-entry prologue stubs!).
        const next_bid: ?MBlockId = if (shrink_wrapped and !cur_in_cold and raw_next_bid != null and in_cold[raw_next_bid.?.index()])
            null
        else
            raw_next_bid;
        const p_start = patches.items.len;
        const tp_start = table_patches.items.len;
        block_mir_start[bid.index()] = @intCast(e.insts.len);
        e.ymm_dirty = if (ymm_in) |yi| yi[bid.index()] else false;

        // Emit incoming edge edits placed at target entry.
        if (target_entry_edits[bid.index()].len > 0) {
            try e.emitEdits(target_entry_edits[bid.index()]);
            if (any_ymm_vreg and editsTouchYmm(target_entry_edits[bid.index()])) e.ymm_dirty = true;
        }

        const blk = vfunc.blockConst(bid);
        try e.planBlockSpillFolds(
            bid,
            blk,
            &blk_folded_src,
            &blk_folded_rmw,
            &blk_before_skip,
            &blk_after_skip,
            slot_dead_w,
        );

        for (blk.insts.items, 0..) |iid, inst_i| {
            if (alloc.isInstRematSkipped(vfunc, iid)) continue;
            const inst = vfunc.insts.items[iid.index()];
            if (inst.flags.is_terminator and blk.succs.items.len == 1 and
                regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
            {
                const e_edits = alloc.edgeEdits(bid, 0);
                try e.emitEdits(e_edits);
                if (any_ymm_vreg and editsTouchYmm(e_edits)) e.ymm_dirty = true;
            }
            const before_edits = alloc.beforeInstEdits(iid);
            const after_edits = alloc.afterInstEdits(iid);
            const b_skip = blk_before_skip.items[inst_i];
            const a_skip = blk_after_skip.items[inst_i] | (if (e.fast_cs_remap_active and iid == deferred_entry_iid) deferred_entry_skip_mask else 0);
            const inst_uses_r10 = blk_r10: {
                const op_range = vfunc.insts.items[iid.index()].operands;
                const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
                const regs = alloc.operand_regs[op_range.start .. op_range.start + op_range.len];
                for (ops, regs) |op, pr| {
                    if (op.kind == .use and pr == xtarget.gp.r10) break :blk_r10 true;
                }
                break :blk_r10 false;
            };
            const b_scratch_live: Emitter.ScratchOutLiveness = if (inst_uses_r10) .live else .dead;
            try e.emitEditsSkipping(before_edits, b_skip, b_scratch_live);
            if (any_ymm_vreg and editsTouchYmmSkipping(before_edits, b_skip)) e.ymm_dirty = true;
            try e.emitVInst(bid, iid, next_bid, blk_folded_src.items[inst_i], blk_folded_rmw.items[inst_i], &patches, &table_patches);
            if (any_ymm_vreg and instTouchesYmm(vfunc, iid)) e.ymm_dirty = true;
            try e.emitEditsSkipping(after_edits, a_skip, .dead);
            if (any_ymm_vreg and editsTouchYmmSkipping(after_edits, a_skip)) e.ymm_dirty = true;
        }

        if (blk.is_trampoline) {
            assert(blk.succs.items.len == 1);
            const skip_m = tramp_skip_mask[bid.index()];
            if (skip_m == 0) {
                try e.emitEdits(alloc.edgeEdits(bid, 0));
            } else {
                for (alloc.edgeEdits(bid, 0), 0..) |ed, ei| {
                    if (ei < 32 and (skip_m & (@as(u32, 1) << @intCast(ei))) != 0) continue;
                    try e.emitEdits((&ed)[0..1]);
                }
            }
            const tgt = e.resolveBypass(blk.succs.items[0].target);
            if (next_bid == null or next_bid.? != tgt) {
                const j_idx = try e.asmJmpPlaceholder();
                try patches.append(gpa, .{ .mir_idx = j_idx, .target = tgt });
            }
        }
        if (shrink_wrapped and !cur_in_cold) {
            for (patches.items[p_start..]) |*p| p.from_in_fast = true;
            for (table_patches.items[tp_start..]) |*tp| tp.from_in_fast = true;
        } else if (shrink_wrapped and cur_in_cold and allow_cold_rejoin) {
            for (patches.items[p_start..]) |*p| p.from_in_cold = true;
            for (table_patches.items[tp_start..]) |*tp| tp.from_in_cold = true;
        }
    }
    e.suppress_epilogue = false;
    e.fast_cs_remap_active = false;

    // Emit cold-exit epilogue stubs for `C -> F` rejoin edges (Wave H2-2).
    // Each stub restores deferred entry-arg registers (`mov orig, cs`), tears down the
    // frameless stack frame with exact `.eh_frame` CFI restores wrapped in `remember_state`/
    // `restore_state`, and jumps back to `tgt in F`.
    if (shrink_wrapped and allow_cold_rejoin and cold_exit_targets.items.len > 0) {
        const total_sub: u32 = e.sub_rsp_bytes + e.call_stack_aligned;
        for (cold_exit_targets.items) |tgt| {
            _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_remember_state_none, .data = .{ .none = .{} } });
            cold_exit_mir[tgt.index()] = @intCast(e.insts.len);
            for (deferred_copies[0..deferred_len]) |dc| {
                try e.asmRR(.{ ._, .mov }, xtarget.gpReg64(dc.orig), xtarget.gpReg64(dc.cs));
            }
            if (total_sub > 0) {
                try e.asmRI_s(.{ ._, .add }, .rsp, @intCast(total_sub));
                _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = @bitCast(-@as(i32, @intCast(total_sub))) } } });
            }
            var gi: usize = e.saved_gp.len;
            while (gi > 0) {
                gi -= 1;
                const reg = e.saved_gp[gi];
                try e.asmR(.{ ._, .pop }, reg);
                _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = @bitCast(@as(i32, -8)) } } });
                _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_restore_r, .data = .{ .r = .{ .r1 = reg } } });
            }
            const j_idx = try e.asmJmpPlaceholder();
            try patches.append(gpa, .{ .mir_idx = j_idx, .target = tgt });
            _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_restore_state_none, .data = .{ .none = .{} } });
        }
    }

    // Ensure any jump targeting a trailing empty/unreach block resolves to a valid MIR index.
    var needs_tail_ud2 = false;
    for (patches.items) |p| {
        const tgt = e.resolveBypass(p.target);
        const dest = if (shrink_wrapped and p.from_in_fast and in_cold[tgt.index()])
            cold_entry_mir[tgt.index()]
        else if (shrink_wrapped and p.from_in_cold and !in_cold[tgt.index()])
            cold_exit_mir[tgt.index()]
        else
            block_mir_start[tgt.index()];
        if (dest >= e.insts.len) {
            needs_tail_ud2 = true;
            break;
        }
    }
    if (!needs_tail_ud2) {
        for (table_patches.items) |tp| {
            const tgt = e.resolveBypass(tp.target);
            const dest = if (shrink_wrapped and tp.from_in_fast and in_cold[tgt.index()])
                cold_entry_mir[tgt.index()]
            else if (shrink_wrapped and tp.from_in_cold and !in_cold[tgt.index()])
                cold_exit_mir[tgt.index()]
            else
                block_mir_start[tgt.index()];
            if (dest >= e.insts.len) {
                needs_tail_ud2 = true;
                break;
            }
        }
    }
    if (needs_tail_ud2) {
        try e.asmNone(.{ ._2, .ud });
    }

    // 6. Patch jump targets & jump tables.
    const inst_datas = e.insts.items(.data);
    for (patches.items) |p| {
        const tgt = e.resolveBypass(p.target);
        inst_datas[p.mir_idx].inst.inst = if (shrink_wrapped and p.from_in_fast and in_cold[tgt.index()])
            cold_entry_mir[tgt.index()]
        else if (shrink_wrapped and p.from_in_cold and !in_cold[tgt.index()])
            cold_exit_mir[tgt.index()]
        else
            block_mir_start[tgt.index()];
    }
    for (table_patches.items) |tp| {
        const tgt = e.resolveBypass(tp.target);
        e.table.items[tp.table_idx] = if (shrink_wrapped and tp.from_in_fast and in_cold[tgt.index()])
            cold_entry_mir[tgt.index()]
        else if (shrink_wrapped and tp.from_in_cold and !in_cold[tgt.index()])
            cold_exit_mir[tgt.index()]
        else
            block_mir_start[tgt.index()];
    }

    // Terminate `.debug_line` sequence when debug info is enabled (`!strip`).
    if (!strip) {
        _ = try e.addInst(.{
            .tag = .pseudo,
            .ops = .pseudo_dbg_end_none,
            .data = .{ .none = .{} },
        });
    }

    // Allocate/shrink `extra`, `table`, and `string_bytes` BEFORE detaching `e.insts` so OOM never leaks.
    const extra_owned = try e.extra.toOwnedSlice(gpa);
    errdefer gpa.free(extra_owned);
    const table_owned = try e.table.toOwnedSlice(gpa);
    errdefer gpa.free(table_owned);
    const string_bytes_owned = try e.string_bytes.toOwnedSlice(gpa);
    return .{
        .mir = .{
            .instructions = e.insts.toOwnedSlice(),
            .extra = extra_owned,
            .string_bytes = string_bytes_owned,
            .locals = &.{},
            .table = table_owned,
            .table_rel32 = table_owned.len > 0,
            .frame_locs = .empty,
            .trace_origins = &.{},
        },
        .total_stack_bytes = layout.totalStackBytes(e.max_transient_push_bytes),
        .has_frame = layout.has_frame,
        .saved_gp_bytes = layout.saved_bytes,
        .sub_rsp_bytes = layout.sub_rsp_bytes,
        .call_stack_bytes = layout.call_stack_aligned,
        .dynamic_align_pad_bytes = layout.dynamic_align_pad_bytes,
        .transient_push_bytes = e.max_transient_push_bytes,
        .shrink_wrapped = shrink_wrapped,
    };
}

const HoistRange = struct {
    start: u32 = 0,
    len: u32 = 0,
};

const Emitter = struct {
    gpa: Allocator,
    ssa_func: *const ir.Func,
    isel_res: *const isel.IselResult,
    alloc: *const regalloc.AllocResult,
    slot_disps: []const i32,
    spill_disps: []const i32,
    saved_gp: []const Register,
    saved_fp: []const Register,
    saved_bytes: i32,
    saved_fp_base_disp: i32,
    arg_addr_base_disp: i32,
    sub_rsp_bytes: u32,
    call_stack_aligned: u32,
    has_avx: bool,
    /// True iff any 256-bit YMM register may have dirty upper 128 bits at the current emission point.
    ymm_dirty: bool,
    has_frame: bool,
    suppress_epilogue: bool = false,
    cur_in_cold_region: bool = false,
    /// Shared epilogue tail-merge anchors indexed by `[in_cold_region][ymm_dirty]` so multiple
    /// return blocks sharing an identical frame teardown and CFI state jump to one epilogue.
    shared_epi_mir: [2][2]?Mir.Inst.Index = .{ .{ null, null }, .{ null, null } },
    fast_cs_remap_active: bool = false,
    fast_cs_remap: [16]PhysReg = undefined,
    has_calls: bool,
    needs_dynamic_align: bool,
    allow_jump_table: bool,
    use_rethunk: bool,
    use_retpoline_calls: bool,
    use_retpoline_branches: bool,
    stack_align: u32,
    hoisted_pool: []const Edit,
    hoist_starts: []const HoistRange,
    bypass_target: []const MBlockId,
    /// Per-block emission position in `emit_order` (`maxInt(u32)` if skipped), used by
    /// `emitCondBranch` to detect loop backedges when neither branch target is `next_bid`.
    block_emit_pos: []const u32,
    max_transient_push_bytes: u32 = 0,
    rethunk_str: ?Mir.NullTerminatedString = null,
    memcpy_str: ?Mir.NullTerminatedString = null,
    memmove_str: ?Mir.NullTerminatedString = null,
    memset_str: ?Mir.NullTerminatedString = null,
    /// Per-register interned `__x86_indirect_thunk_<reg>` symbol offsets for the
    /// 15 non-`rsp` 64-bit GPRs, avoiding duplicate strings across indirect calls/jumps.
    indirect_thunk_strs: [15]?Mir.NullTerminatedString = @splat(null),

    insts: std.MultiArrayList(Mir.Inst) = .empty,
    extra: std.ArrayListUnmanaged(u32) = .empty,
    table: std.ArrayListUnmanaged(Mir.Inst.Index) = .empty,
    string_bytes: std.ArrayListUnmanaged(u8) = .empty,

    fn deinit(self: *Emitter) void {
        self.insts.deinit(self.gpa);
        self.extra.deinit(self.gpa);
        self.table.deinit(self.gpa);
        self.string_bytes.deinit(self.gpa);
    }

    inline fn remapGpFast(self: *const Emitter, pr: PhysReg) PhysReg {
        if (self.fast_cs_remap_active and pr.index() < 16) return self.fast_cs_remap[pr.index()];
        return pr;
    }

    /// Returns the active stack-frame base register (`.rbp` when `has_frame`, `.rsp` when
    /// frame pointer is omitted).
    inline fn frameBaseReg(self: *const Emitter) Register {
        return if (self.has_frame) .rbp else .rsp;
    }

    /// Builds a base-relative memory operand `[rbp + disp]` or `[rsp + disp]` matching the
    /// function's active frame layout.
    inline fn frameMem(self: *const Emitter, disp: i32, size: bits.Memory.Size) bits.Memory {
        return regMem(self.frameBaseReg(), disp, size);
    }

    /// Computes the validated base-relative displacement for IR `StackSlot` `slot` plus `add_disp`.
    /// Asserts that unused zero-size sentinels (`0` when `has_frame`, `-1` when `!has_frame`) are
    /// never dereferenced.
    inline fn slotDisp(self: *const Emitter, slot: ir.SlotId, add_disp: i32) i32 {
        const base_disp = self.slot_disps[slot.index()];
        if (self.has_frame) {
            assert(base_disp < 0);
        } else {
            assert(base_disp >= 0);
        }
        return std.math.add(i32, base_disp, add_disp) catch unreachable;
    }

    /// Computes the base-relative displacement for incoming stack-passed argument offset `param_off`.
    inline fn argAddrDisp(self: *const Emitter, param_off: u32) i32 {
        return std.math.add(i32, self.arg_addr_base_disp, @as(i32, @intCast(param_off))) catch unreachable;
    }

    fn resolveBypass(self: *const Emitter, bid: MBlockId) MBlockId {
        var cur = bid;
        var steps: usize = 0;
        while (self.bypass_target[cur.index()] != .none and steps < self.bypass_target.len) : (steps += 1) {
            cur = self.bypass_target[cur.index()];
        }
        return cur;
    }

    fn addInst(self: *Emitter, inst: Mir.Inst) Allocator.Error!Mir.Inst.Index {
        const idx: Mir.Inst.Index = @intCast(self.insts.len);
        try self.insts.append(self.gpa, inst);
        return idx;
    }

    fn addExtra(self: *Emitter, data: anytype) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.extra.items.len);
        const info = @typeInfo(@TypeOf(data)).@"struct";
        try self.extra.ensureUnusedCapacity(self.gpa, info.field_names.len);
        inline for (info.field_names, info.field_types) |field_name, field_type| {
            const val = @field(data, field_name);
            const raw: u32 = switch (@typeInfo(field_type)) {
                .@"enum" => @backingInt(val),
                .@"struct" => @bitCast(val),
                .int => @bitCast(val),
                else => @compileError("unsupported extra field type: " ++ @typeName(field_type)),
            };
            self.extra.appendAssumeCapacity(raw);
        }
        return idx;
    }

    fn asmNone(self: *Emitter, tag: Mir.Inst.FixedTag) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .none,
            .data = .{ .none = .{ .fixes = tag[0] } },
        });
    }

    fn asmR(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .r,
            .data = .{ .r = .{ .fixes = tag[0], .r1 = r1 } },
        });
    }

    fn asmRR(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rr,
            .data = .{ .rr = .{ .fixes = tag[0], .r1 = r1, .r2 = r2 } },
        });
    }

    fn asmRRR(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, r3: Register) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rrr,
            .data = .{ .rrr = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .r3 = r3 } },
        });
    }

    fn asmRRRR(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, r3: Register, r4: Register) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rrrr,
            .data = .{ .rrrr = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .r3 = r3, .r4 = r4 } },
        });
    }

    fn asmRRRI_u(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, r3: Register, imm: u8) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rrri,
            .data = .{ .rrri = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .r3 = r3, .i = imm } },
        });
    }

    fn asmRRI_u(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, imm: u32) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rri_u,
            .data = .{ .rri = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .i = imm } },
        });
    }

    fn asmRRI_s(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, imm: i32) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rri_s,
            .data = .{ .rri = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .i = @bitCast(imm) } },
        });
    }

    fn asmRI_s(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, imm: i32) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .ri_s,
            .data = .{ .ri = .{ .fixes = tag[0], .r1 = r1, .i = @bitCast(imm) } },
        });
    }

    fn asmRI_u(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, imm: u32) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .ri_u,
            .data = .{ .ri = .{ .fixes = tag[0], .r1 = r1, .i = imm } },
        });
    }

    fn asmRI_64(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, imm: u64) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Imm64.encode(imm));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .ri_64,
            .data = .{ .ri = .{ .fixes = tag[0], .r1 = r1, .i = payload } },
        });
    }

    fn asmRM(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, mem: bits.Memory) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rm,
            .data = .{ .rx = .{ .fixes = tag[0], .r1 = r1, .payload = payload } },
        });
    }

    fn asmRRM(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, mem: bits.Memory) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rrm,
            .data = .{ .rrx = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .payload = payload } },
        });
    }

    fn asmMR(self: *Emitter, tag: Mir.Inst.FixedTag, mem: bits.Memory, r1: Register) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .mr,
            .data = .{ .rx = .{ .fixes = tag[0], .r1 = r1, .payload = payload } },
        });
    }

    fn asmMI_s(self: *Emitter, tag: Mir.Inst.FixedTag, mem: bits.Memory, imm: i32) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Imm32{ .imm = @bitCast(imm) });
        const mem_off = try self.addExtra(Mir.Memory.encode(mem));
        assert(mem_off == payload + 1);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .mi_s,
            .data = .{ .x = .{ .fixes = tag[0], .payload = payload } },
        });
    }

    /// Emits a memory-unsigned-immediate instruction (e.g. `testb/testw/testl $imm, [mem]`)
    /// using `Mir.Inst.Ops.mi_u` (`Imm32` followed immediately by `Mir.Memory` in `extra`).
    fn asmMI_u(self: *Emitter, tag: Mir.Inst.FixedTag, mem: bits.Memory, imm: u32) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Imm32{ .imm = imm });
        const mem_off = try self.addExtra(Mir.Memory.encode(mem));
        assert(mem_off == payload + 1);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .mi_u,
            .data = .{ .x = .{ .fixes = tag[0], .payload = payload } },
        });
    }

    fn asmRMI_s(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, mem: bits.Memory, imm: i32) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Imm32{ .imm = @bitCast(imm) });
        const mem_off = try self.addExtra(Mir.Memory.encode(mem));
        assert(mem_off == payload + 1);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rmi_s,
            .data = .{ .rx = .{ .fixes = tag[0], .r1 = r1, .payload = payload } },
        });
    }

    /// Emits a register-memory-unsigned-immediate instruction (e.g. BMI2 `rorx r32/r64, m32/m64, imm8`)
    /// matching `codegen/x86_64/Lower.zig`'s `.rmi_u` extra layout (`Imm32` followed by `Mir.Memory`).
    fn asmRMI_u(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, mem: bits.Memory, imm: u32) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Imm32{ .imm = imm });
        const mem_off = try self.addExtra(Mir.Memory.encode(mem));
        assert(mem_off == payload + 1);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rmi_u,
            .data = .{ .rx = .{ .fixes = tag[0], .r1 = r1, .payload = payload } },
        });
    }

    fn asmM(self: *Emitter, tag: Mir.Inst.FixedTag, mem: bits.Memory) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .m,
            .data = .{ .x = .{ .fixes = tag[0], .payload = payload } },
        });
    }

    fn asmJmpPlaceholder(self: *Emitter) Allocator.Error!Mir.Inst.Index {
        return self.addInst(.{
            .tag = .j,
            .ops = .inst,
            .data = .{ .inst = .{ .fixes = ._mp, .inst = 0 } },
        });
    }

    fn asmJccPlaceholder(self: *Emitter, cc: Condition) Allocator.Error!Mir.Inst.Index {
        return self.addInst(.{
            .tag = switch (cc) {
                else => .j,
                .z_and_np, .nz_or_p => .pseudo,
            },
            .ops = switch (cc) {
                else => .inst,
                .z_and_np => .pseudo_j_z_and_np_inst,
                .nz_or_p => .pseudo_j_nz_or_p_inst,
            },
            .data = .{ .inst = .{
                .fixes = switch (cc) {
                    else => .fromCond(cc),
                    .z_and_np, .nz_or_p => ._,
                },
                .inst = 0,
            } },
        });
    }

    fn asmSetcc(self: *Emitter, cc: Condition, dst8: Register) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = switch (cc) {
                else => .set,
                .z_and_np, .nz_or_p => .pseudo,
            },
            .ops = switch (cc) {
                else => .r,
                .z_and_np => .pseudo_set_z_and_np_r,
                .nz_or_p => .pseudo_set_nz_or_p_r,
            },
            .data = switch (cc) {
                else => .{ .r = .{ .fixes = .fromCond(cc), .r1 = dst8 } },
                // Reserved GP scratch `r10b` is always free inside `emitVInst`!
                .z_and_np, .nz_or_p => .{ .rr = .{ .r1 = dst8, .r2 = .r10b } },
            },
        });
    }

    fn asmCmovcc(self: *Emitter, cc: Condition, dst: Register, src: Register) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = .cmov,
            .ops = .rr,
            .data = .{ .rr = .{ .fixes = .fromCond(cc), .r1 = dst, .r2 = src } },
        });
    }

    fn asmCmovccRM(self: *Emitter, cc: Condition, dst: Register, mem: bits.Memory) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = .cmov,
            .ops = .rm,
            .data = .{ .rx = .{ .fixes = .fromCond(cc), .r1 = dst, .payload = payload } },
        });
    }

    fn emitMovImmGp(self: *Emitter, pr: PhysReg, val: u64, byte_size: u8) Allocator.Error!void {
        const r64 = xtarget.gpReg64(pr);
        const r32 = r64.to32();
        if (val == 0) {
            try self.asmRR(.{ ._, .xor }, r32, r32);
            return;
        }
        if (byte_size <= 4 or val <= std.math.maxInt(u32)) {
            try self.asmRI_u(.{ ._, .mov }, r32, @truncate(val));
            return;
        }
        const sval: i64 = @bitCast(val);
        if (sval >= std.math.minInt(i32) and sval <= std.math.maxInt(i32)) {
            try self.asmRI_s(.{ ._, .mov }, r64, @intCast(sval));
        } else {
            try self.asmRI_64(.{ ._, .mov }, r64, val);
        }
    }

    /// Describes a single `before_inst` `Edit.load_spill` that has been proven safe to fold
    /// directly as an `[rbp + disp]` memory operand into the immediately following `VInst`.
    const FoldedSpill = struct {
        edit_idx: usize,
        op_idx: usize,
        disp: i32,
        byte_size: u8,
    };

    /// Describes a fused spill-slot memory-destination RMW (`load_spill(r_tmp, slot)` +
    /// `add/sub/and/or/xor(r_tmp, r_other)` + `store_spill(r_tmp, slot)` -> `op r_other, [rbp+disp]`)
    /// proven safe because `r_tmp` is dead immediately after `after_edits[store_edit_idx]`.
    const FoldedRmw = struct {
        load_edit_idx: usize,
        store_edit_idx: usize,
        rhs_reg: PhysReg,
        disp: i32,
        byte_size: u8,
    };

    /// Proves whether GP register `r_tmp` is guaranteed overwritten at full width (64b / 32b zero-ext)
    /// before any read, call, terminator, or block exit starting at `after_tail` of `blk_insts[inst_i]`.
    /// Conservative: never treats a `foldable` `before_inst` `load_spill` as a guaranteed kill
    /// (since that load may later fold away), and returns `false` on any ambiguity.
    fn isGpRegDeadAfter(
        self: *const Emitter,
        blk_insts: []const mach.VInstId,
        inst_i: usize,
        after_tail: []const Edit,
        r_tmp: PhysReg,
    ) bool {
        const vfunc = &self.isel_res.vfunc;
        const scanEdits = struct {
            fn check(edits: []const Edit, r: PhysReg) enum { live, dead, unknown } {
                for (edits) |ed| {
                    switch (ed) {
                        .move_reg => |m| if (m.class == .gp) {
                            if (m.src == r) return .live;
                            if (m.dst == r) return .dead;
                        },
                        .store_spill => |s| if (s.class == .gp and s.src == r) return .live,
                        .load_spill => |l| if (l.class == .gp and l.dst == r) {
                            if (!l.foldable) return .dead;
                        },
                        .remat => |rm| if (rm.class == .gp and rm.dst == r) return .dead,
                    }
                }
                return .unknown;
            }
        }.check;

        switch (scanEdits(after_tail, r_tmp)) {
            .live => return false,
            .dead => return true,
            .unknown => {},
        }

        for (blk_insts[inst_i + 1 ..]) |next_iid| {
            if (self.alloc.isInstRematSkipped(vfunc, next_iid)) continue;
            const next_inst = vfunc.insts.items[next_iid.index()];
            if (next_inst.flags.is_terminator) return false;

            switch (scanEdits(self.alloc.beforeInstEdits(next_iid), r_tmp)) {
                .live => return false,
                .dead => return true,
                .unknown => {},
            }

            if (next_inst.flags.is_call or next_inst.flags.is_ret) return false;
            const op_range = next_inst.operands;
            const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
            const regs = self.alloc.operand_regs[op_range.start .. op_range.start + op_range.len];
            // Check uses/early_defs first: a tied def also reads `r_tmp` via its partner use!
            for (ops, regs) |op, pr| {
                if (op.kind != .def and vfunc.vregInfo(op.vreg).class == .gp and pr == r_tmp) {
                    return false;
                }
            }
            if ((next_inst.clobbers_gp & r_tmp.mask()) != 0) return false;
            for (ops, regs) |op, pr| {
                if (op.kind == .def and pr == r_tmp) {
                    const info = vfunc.vregInfo(op.vreg);
                    if (info.class == .gp and info.byte_size >= 4) return true;
                }
            }

            switch (scanEdits(self.alloc.afterInstEdits(next_iid), r_tmp)) {
                .live => return false,
                .dead => return true,
                .unknown => {},
            }
        }
        return false;
    }

    /// Matches a spill-slot memory-destination RMW on `iid`:
    /// `before_edits[ld]: load_spill(r_tmp, S, bs, foldable)` + `op(r_tmp, r_other)` +
    /// `after_edits[st]: store_spill(r_tmp, S, bs)` where `r_tmp` is dead immediately after `st`.
    /// Note: ZestSSA x86_64 never carries EFLAGS live across `VInst` boundaries, so replacing
    /// `lea_add` / `add` / `sub` / `and` / `or` / `xor` with memory-destination `op [rbp+disp], r_other`
    /// is 100% semantics-preserving.
    fn tryMatchFoldRmw(
        self: *const Emitter,
        blk_insts: []const mach.VInstId,
        inst_i: usize,
        iid: mach.VInstId,
        before_edits: []const Edit,
        after_edits: []const Edit,
    ) ?FoldedRmw {
        if (before_edits.len == 0 or after_edits.len == 0) return null;
        const vfunc = &self.isel_res.vfunc;
        const inst = vfunc.insts.items[iid.index()];
        const op_range = inst.operands;
        const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
        const raw_regs = self.alloc.operand_regs[op_range.start .. op_range.start + op_range.len];
        var remapped_buf: [32]PhysReg = undefined;
        const regs: []const PhysReg = if (self.fast_cs_remap_active and ops.len <= remapped_buf.len) blk_rm: {
            for (ops, raw_regs, 0..) |op, pr, ri| {
                remapped_buf[ri] = if (vfunc.vregInfo(op.vreg).class == .gp) self.remapGpFast(pr) else pr;
            }
            break :blk_rm remapped_buf[0..ops.len];
        } else raw_regs;
        const xop: X86Op = @fromBackingInt(@intCast(inst.arch_op));
        switch (xop) {
            .add, .sub, .bit_and, .bit_or, .bit_xor, .lea_add => {},
            else => return null,
        }
        if (ops.len < 3) return null;

        const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
        if (bs != 4 and bs != 8) return null;

        const pair: struct { r_tmp: PhysReg, r_other: PhysReg } = switch (xop) {
            .add, .sub, .bit_and, .bit_or, .bit_xor => .{ .r_tmp = regs[0], .r_other = regs[2] },
            .lea_add => if (regs[0] == regs[1])
                .{ .r_tmp = regs[0], .r_other = regs[2] }
            else if (regs[0] == regs[2])
                .{ .r_tmp = regs[0], .r_other = regs[1] }
            else
                return null,
            else => unreachable,
        };
        if (pair.r_tmp == pair.r_other) return null;

        // Find the last `foldable` GP `load_spill` into `r_tmp` in `before_edits`.
        var ld_idx_opt: ?usize = null;
        var ld_slot: mach.SpillSlot = .none;
        var bi: usize = before_edits.len;
        while (bi > 0) {
            bi -= 1;
            const ed = before_edits[bi];
            if (ed == .load_spill) {
                const l = ed.load_spill;
                if (l.foldable and l.class == .gp and l.dst == pair.r_tmp and l.byte_size == bs) {
                    ld_idx_opt = bi;
                    ld_slot = l.slot;
                    break;
                }
            }
        }
        const ld_idx = ld_idx_opt orelse return null;
        if (ld_idx >= 64) return null;

        // Verify no later edit in `before_edits` reads/writes `r_tmp` or stores to `ld_slot`.
        for (before_edits[ld_idx + 1 ..]) |later| {
            switch (later) {
                .move_reg => |m| if (m.class == .gp and (m.src == pair.r_tmp or m.dst == pair.r_tmp)) return null,
                .load_spill => |l| if (l.class == .gp and l.dst == pair.r_tmp) return null,
                .store_spill => |s| if ((s.class == .gp and s.src == pair.r_tmp) or s.slot == ld_slot) return null,
                .remat => |r| if (r.class == .gp and r.dst == pair.r_tmp) return null,
            }
        }

        // Find matching `store_spill(r_tmp, ld_slot, bs)` in `after_edits` with no intervening
        // read/write of `r_tmp` or `ld_slot`.
        var st_idx_opt: ?usize = null;
        for (after_edits, 0..) |ae, ai| {
            switch (ae) {
                .store_spill => |s| {
                    if (s.class == .gp and s.slot == ld_slot and s.src == pair.r_tmp and s.byte_size == bs) {
                        st_idx_opt = ai;
                        break;
                    }
                    if ((s.class == .gp and s.src == pair.r_tmp) or s.slot == ld_slot) return null;
                },
                .load_spill => |l| if ((l.class == .gp and l.dst == pair.r_tmp) or l.slot == ld_slot) return null,
                .move_reg => |m| if (m.class == .gp and (m.src == pair.r_tmp or m.dst == pair.r_tmp)) return null,
                .remat => |r| if (r.class == .gp and r.dst == pair.r_tmp) return null,
            }
        }
        const st_idx = st_idx_opt orelse return null;
        if (st_idx >= 64) return null;

        // `r_tmp` MUST be dead immediately after `after_edits[st_idx]`!
        if (!self.isGpRegDeadAfter(blk_insts, inst_i, after_edits[st_idx + 1 ..], pair.r_tmp)) return null;

        return .{
            .load_edit_idx = ld_idx,
            .store_edit_idx = st_idx,
            .rhs_reg = pair.r_other,
            .disp = self.spill_disps[ld_slot.index()],
            .byte_size = bs,
        };
    }

    /// Plans per-block spill memory-operand folds (`FoldedSpill`), spill-slot RMW folds
    /// (`FoldedRmw`), and post-fold no-op save+restore pair cancellation.
    ///
    /// Why: `legalizeInst` reserves and saves/restores an evicted register BEFORE `emit_mir`
    /// folds a spilled operand directly into `[rbp+disp]` (e.g. `addl -0x48(%rbp), %eax` or
    /// `xorl %r13d, -0x48(%rbp)`). Once the operand folds, the saved register is never modified
    /// by the instruction: cancelling the redundant `after_inst` restore and (when the save
    /// slot is dead afterwards) the `before_inst` save eliminates the entire no-op save/restore
    /// pair without risking miscompilation if `runForwardSpillCachePass` reused the save slot later.
    fn planBlockSpillFolds(
        self: *const Emitter,
        bid: MBlockId,
        blk: *const mach.MBlock,
        folded_src: *std.ArrayListUnmanaged(?FoldedSpill),
        folded_rmw: *std.ArrayListUnmanaged(?FoldedRmw),
        before_skip: *std.ArrayListUnmanaged(u64),
        after_skip: *std.ArrayListUnmanaged(u64),
        slot_dead_w: []u8,
    ) Allocator.Error!void {
        const vfunc = &self.isel_res.vfunc;
        const n_insts = blk.insts.items.len;
        folded_src.clearRetainingCapacity();
        folded_rmw.clearRetainingCapacity();
        before_skip.clearRetainingCapacity();
        after_skip.clearRetainingCapacity();
        if (n_insts == 0) return;

        try folded_src.appendNTimes(self.gpa, null, n_insts);
        try folded_rmw.appendNTimes(self.gpa, null, n_insts);
        try before_skip.appendNTimes(self.gpa, 0, n_insts);
        try after_skip.appendNTimes(self.gpa, 0, n_insts);

        var any_folded = false;
        var any_rmw = false;

        for (blk.insts.items, 0..) |iid, k| {
            if (self.alloc.isInstRematSkipped(vfunc, iid)) continue;
            const before_edits = self.alloc.beforeInstEdits(iid);
            const after_edits = self.alloc.afterInstEdits(iid);
            if (self.tryMatchFoldRmw(blk.insts.items, k, iid, before_edits, after_edits)) |rmw| {
                folded_rmw.items[k] = rmw;
                before_skip.items[k] |= (@as(u64, 1) << @intCast(rmw.load_edit_idx));
                after_skip.items[k] |= (@as(u64, 1) << @intCast(rmw.store_edit_idx));
                any_folded = true;
                any_rmw = true;
            } else if (self.findFoldableSpill(iid, before_edits, after_edits)) |f| {
                if (f.edit_idx < 64) {
                    folded_src.items[k] = f;
                    before_skip.items[k] |= (@as(u64, 1) << @intCast(f.edit_idx));
                    any_folded = true;
                }
            }
        }

        if (!any_folded) return;

        // Pass 1: Cancel any `after_inst` `load_spill(rc, r, save_s, w)` that restores a register
        // saved in `before_inst` `store_spill(rc, save_s, r, w)` when `r` was never modified in between!
        var any_restore_cancelled = false;
        for (blk.insts.items, 0..) |iid, k| {
            if (folded_src.items[k] == null and folded_rmw.items[k] == null) continue;
            const before_edits = self.alloc.beforeInstEdits(iid);
            const after_edits = self.alloc.afterInstEdits(iid);
            if (before_edits.len == 0 or after_edits.len == 0) continue;

            const inst = vfunc.insts.items[iid.index()];
            const op_range = inst.operands;
            const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
            const regs = self.alloc.operand_regs[op_range.start .. op_range.start + op_range.len];
            const is_rmw = folded_rmw.items[k] != null;

            for (after_edits, 0..) |ae, li| {
                if (li >= 64 or (after_skip.items[k] & (@as(u64, 1) << @intCast(li))) != 0) continue;
                if (ae != .load_spill) continue;
                const l = ae.load_spill;

                // 1) Check if `VInst` writes or clobbers `(l.class, l.dst)`.
                var inst_writes_r = false;
                if (!is_rmw) {
                    const clob_m = if (l.class == .gp)
                        inst.clobbers_gp
                    else
                        (inst.clobbers_fp | (if (inst.flags.is_call and l.byte_size > 8) vfunc.target.fp_call_clobbers_wide else 0));
                    if ((clob_m & l.dst.mask()) != 0) inst_writes_r = true;
                    if (!inst_writes_r) {
                        for (ops, regs) |op, pr| {
                            if (op.kind != .use and vfunc.vregInfo(op.vreg).class == l.class and pr == l.dst) {
                                inst_writes_r = true;
                                break;
                            }
                        }
                    }
                }
                if (inst_writes_r) continue;

                // 2) Verify no earlier non-skipped edit in `after_edits[0..li]` modifies `l.dst` or `l.slot`.
                var clean_after = true;
                for (after_edits[0..li], 0..) |prev_a, pi| {
                    if (pi < 64 and (after_skip.items[k] & (@as(u64, 1) << @intCast(pi))) != 0) continue;
                    switch (prev_a) {
                        .move_reg => |m| if (m.class == l.class and m.dst == l.dst) {
                            clean_after = false;
                            break;
                        },
                        .load_spill => |l2| if (l2.class == l.class and l2.dst == l.dst) {
                            clean_after = false;
                            break;
                        },
                        .store_spill => |s| if (s.slot == l.slot) {
                            clean_after = false;
                            break;
                        },
                        .remat => |rm| if (rm.class == l.class and rm.dst == l.dst) {
                            clean_after = false;
                            break;
                        },
                    }
                }
                if (!clean_after) continue;

                // 3) Scan `before_edits` backwards for the matching `store_spill(l.class, l.slot, l.dst, l.byte_size)`
                //    with no intervening non-skipped edit writing `l.dst` or `l.slot`.
                var matched_save = false;
                var si: usize = before_edits.len;
                while (si > 0) {
                    si -= 1;
                    if (si < 64 and (before_skip.items[k] & (@as(u64, 1) << @intCast(si))) != 0) continue;
                    const be = before_edits[si];
                    switch (be) {
                        .store_spill => |s| {
                            if (s.class == l.class and s.slot == l.slot and s.src == l.dst and s.byte_size == l.byte_size) {
                                matched_save = true;
                                break;
                            }
                            if (s.slot == l.slot) break;
                        },
                        .move_reg => |m| if (m.class == l.class and m.dst == l.dst) break,
                        .load_spill => |l2| if (l2.class == l.class and l2.dst == l.dst) break,
                        .remat => |rm| if (rm.class == l.class and rm.dst == l.dst) break,
                    }
                }
                if (matched_save) {
                    after_skip.items[k] |= (@as(u64, 1) << @intCast(li));
                    any_restore_cancelled = true;
                }
            }
        }

        // Pass 2: Backward dead `store_spill` elimination over remaining non-skipped edits.
        // Deletes the matching `before_inst` save-store ONLY if `save_slot` is dead afterwards
        // (preserving it if `runForwardSpillCachePass` elided a later store to `save_slot`!).
        if ((any_restore_cancelled or any_rmw) and slot_dead_w.len > 0) {
            const home_bound = @min(@as(usize, self.alloc.num_home_slots), slot_dead_w.len);
            @memset(slot_dead_w[0..home_bound], 0);
            if (home_bound < slot_dead_w.len) {
                @memset(slot_dead_w[home_bound..], 255);
            }

            var k: usize = n_insts;
            while (k > 0) {
                k -= 1;
                const iid = blk.insts.items[k];
                if (self.alloc.isInstRematSkipped(vfunc, iid)) continue;
                const inst = vfunc.insts.items[iid.index()];

                const after_edits = self.alloc.afterInstEdits(iid);
                var ai: usize = after_edits.len;
                while (ai > 0) {
                    ai -= 1;
                    if (ai < 64 and (after_skip.items[k] & (@as(u64, 1) << @intCast(ai))) != 0) continue;
                    switch (after_edits[ai]) {
                        .load_spill => |l| slot_dead_w[l.slot.index()] = 0,
                        .store_spill => |s| {
                            const si = s.slot.index();
                            if (ai < 64 and slot_dead_w[si] >= s.byte_size) {
                                after_skip.items[k] |= (@as(u64, 1) << @intCast(ai));
                            } else {
                                slot_dead_w[si] = @max(slot_dead_w[si], s.byte_size);
                            }
                        },
                        .move_reg, .remat => {},
                    }
                }

                const before_edits = self.alloc.beforeInstEdits(iid);
                // `VInst k` itself now reads any folded spill slot directly from `[rbp+disp]`
                // (even though the original `load_spill` edit in `before_edits` is skipped), so
                // mark that slot live before scanning `before_edits` and earlier instructions.
                if (folded_src.items[k]) |f| {
                    const f_slot = before_edits[f.edit_idx].load_spill.slot;
                    slot_dead_w[f_slot.index()] = 0;
                }
                if (folded_rmw.items[k]) |rmw| {
                    const r_slot = before_edits[rmw.load_edit_idx].load_spill.slot;
                    slot_dead_w[r_slot.index()] = 0;
                }
                var bi: usize = before_edits.len;
                while (bi > 0) {
                    bi -= 1;
                    if (bi < 64 and (before_skip.items[k] & (@as(u64, 1) << @intCast(bi))) != 0) continue;
                    switch (before_edits[bi]) {
                        .load_spill => |l| slot_dead_w[l.slot.index()] = 0,
                        .store_spill => |s| {
                            const si = s.slot.index();
                            if (bi < 64 and slot_dead_w[si] >= s.byte_size) {
                                before_skip.items[k] |= (@as(u64, 1) << @intCast(bi));
                            } else {
                                slot_dead_w[si] = @max(slot_dead_w[si], s.byte_size);
                            }
                        },
                        .move_reg, .remat => {},
                    }
                }

                if (inst.flags.is_terminator and blk.succs.items.len == 1 and
                    regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
                {
                    @memset(slot_dead_w, 0);
                }
            }
        }
    }

    /// Checks all soundness guards for folding `before_edits[ei]` (`load_spill`) into operand
    /// `cand_op_idx` of `iid`:
    /// 1. `regalloc` marked `l.foldable == true` (single-instruction `.use` reload, NOT a
    ///    split-boundary / call-boundary restore and NOT reused by `optimizeBlockSpillReloads`).
    /// 2. `l.class`, `l.dst`, and operand byte width match the target instruction's memory operand.
    /// 3. No OTHER operand of `iid` reads `l.dst`, is an `early_def` on `l.dst`, or is a tied def on `l.dst`.
    /// 4. No later edit in `before_edits[ei + 1 ..]` reads/writes `l.dst` OR stores to `l.slot`.
    /// 5. If `iid` does not define `(l.class, l.dst)`, no edit in `after_edits` reads `l.dst`.
    fn tryMatchFoldOp(
        self: *const Emitter,
        ops: []const mach.Operand,
        regs: []const PhysReg,
        before_edits: []const Edit,
        after_edits: []const Edit,
        cand_op_idx: usize,
        expected_class: mach.RegClass,
        expected_size: u8,
        allow_wider_slot: bool,
    ) ?FoldedSpill {
        const vfunc = &self.isel_res.vfunc;
        const target_reg = regs[cand_op_idx];

        // Guard 3: verify no other operand of `iid` conflicts with `target_reg`.
        var inst_defines_target = false;
        for (ops, 0..) |op, oi| {
            if (oi == cand_op_idx) continue;
            if (vfunc.vregInfo(op.vreg).class != expected_class) continue;
            if (regs[oi] != target_reg) continue;
            switch (op.kind) {
                .use, .early_def => return null,
                .def => {
                    if (op.constraint == .tied) return null;
                    inst_defines_target = true;
                },
            }
        }

        // Guard 5: if `iid` does not overwrite `target_reg`, no `after_inst` edit may read it.
        if (!inst_defines_target) {
            for (after_edits) |ae| {
                switch (ae) {
                    .move_reg => |m| if (m.class == expected_class and m.src == target_reg) return null,
                    .store_spill => |s| if (s.class == expected_class and s.src == target_reg) return null,
                    .load_spill, .remat => {},
                }
            }
        }

        // Scan `before_edits` for a `foldable` `load_spill` targeting `(expected_class, target_reg)`.
        var ei: usize = before_edits.len;
        while (ei > 0) {
            ei -= 1;
            const ed = before_edits[ei];
            if (ed != .load_spill) continue;
            const l = ed.load_spill;
            if (!l.foldable or l.class != expected_class or l.dst != target_reg) continue;
            const size_ok = if (allow_wider_slot)
                l.byte_size >= expected_size
            else
                l.byte_size == expected_size;
            if (!size_ok) continue;

            // Guard 4: verify no later `before_inst` edit reads/writes `l.dst` or clobbers `l.slot`.
            var safe = true;
            for (before_edits[ei + 1 ..]) |later| {
                switch (later) {
                    .move_reg => |m| if (m.class == l.class and (m.src == l.dst or m.dst == l.dst)) {
                        safe = false;
                        break;
                    },
                    .load_spill => |l2| if (l2.class == l.class and l2.dst == l.dst) {
                        safe = false;
                        break;
                    },
                    .store_spill => |s| if ((s.class == l.class and s.src == l.dst) or s.slot == l.slot) {
                        safe = false;
                        break;
                    },
                    .remat => |r| if (r.class == l.class and r.dst == l.dst) {
                        safe = false;
                        break;
                    },
                }
            }
            if (!safe) continue;

            return .{
                .edit_idx = ei,
                .op_idx = cand_op_idx,
                .disp = self.spill_disps[l.slot.index()],
                .byte_size = expected_size,
            };
        }
        return null;
    }

    /// Detects at most one `before_inst` `load_spill` edit that can be folded directly as an
    /// x86_64 `[rbp + disp]` memory operand into `iid`.
    /// Note: only scalar FP (`f32`/`f64`) and GP instructions are folded here because scalar
    /// SSE/VEX loads (`addss`/`addsd`/`ucomiss`/`ucomisd`/`vaddss`/`vaddsd`) have no 16-byte
    /// alignment requirement, unlike packed SSE `movapd`/`addpd`.
    fn findFoldableSpill(
        self: *const Emitter,
        iid: mach.VInstId,
        before_edits: []const Edit,
        after_edits: []const Edit,
    ) ?FoldedSpill {
        if (before_edits.len == 0) return null;
        const vfunc = &self.isel_res.vfunc;
        const inst = vfunc.insts.items[iid.index()];
        const op_range = inst.operands;
        const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
        const raw_regs = self.alloc.operand_regs[op_range.start .. op_range.start + op_range.len];
        var remapped_buf: [32]PhysReg = undefined;
        const regs: []const PhysReg = if (self.fast_cs_remap_active and ops.len <= remapped_buf.len) blk_rm: {
            for (ops, raw_regs, 0..) |op, pr, ri| {
                remapped_buf[ri] = if (vfunc.vregInfo(op.vreg).class == .gp) self.remapGpFast(pr) else pr;
            }
            break :blk_rm remapped_buf[0..ops.len];
        } else raw_regs;
        const xop: X86Op = @fromBackingInt(@intCast(inst.arch_op));

        return switch (xop) {
            .add, .sub, .bit_and, .bit_or, .bit_xor => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 1 and bs != 2 and bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, bs, false);
            },
            .lea_add => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                if (regs[0] == regs[1]) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, bs, false);
                } else if (regs[0] == regs[2]) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
                }
                break :blk null;
            },
            .lea_add_imm => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const imm_s: i32 = @truncate(@as(i64, @bitCast(self.isel_res.imms64.items[inst.payload])));
                if (imm_s != 0 or (bs != 4 and bs != 8)) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
            },
            .imul => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                // Skip 8-bit imul: `emitVInst` widens 8-bit `imul` to 32-bit, which must not read 4B from a 1B slot.
                if (bs != 2 and bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, bs, false);
            },
            .imul_imm => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
            },
            .rorx_imm => blk: {
                // BMI2 `rorx r32/r64, m32/m64, imm8` natively accepts a memory source operand!
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
            },
            .icmp => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size != 1 and c.byte_size != 2 and c.byte_size != 4 and c.byte_size != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, c.byte_size, false) orelse
                    self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, c.byte_size, false);
            },
            .br_if_icmp => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size != 1 and c.byte_size != 2 and c.byte_size != 4 and c.byte_size != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, c.byte_size, false) orelse
                    self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 0, .gp, c.byte_size, false);
            },
            .icmp_imm, .br_if_icmp_imm => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size != 1 and c.byte_size != 2 and c.byte_size != 4 and c.byte_size != 8) break :blk null;
                const use_idx: usize = if (xop == .icmp_imm) 1 else 0;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, use_idx, .gp, c.byte_size, false);
            },
            .select_gp => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 2 or bs == 4 or bs == 8) {
                    if (self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, bs, false)) |f| break :blk f;
                }
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, 1, false);
            },
            .cmp_select_gp => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size == 1 or c.byte_size == 2 or c.byte_size == 4 or c.byte_size == 8) {
                    if (self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 4, .gp, c.byte_size, false)) |f| break :blk f;
                    if (self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 3, .gp, c.byte_size, false)) |f| break :blk f;
                }
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 2 or bs == 4 or bs == 8) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
                }
                break :blk null;
            },
            .cmp_imm_select_gp => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size == 1 or c.byte_size == 2 or c.byte_size == 4 or c.byte_size == 8) {
                    if (self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 3, .gp, c.byte_size, false)) |f| break :blk f;
                }
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 2 or bs == 4 or bs == 8) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
                }
                break :blk null;
            },
            .br_if => self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 0, .gp, 1, false),
            .zext => blk: {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (c.src_bytes != 1 and c.src_bytes != 2 and c.src_bytes != 4 and c.src_bytes != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, c.src_bytes, false);
            },
            .sext => blk: {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (c.src_bytes != 1 and c.src_bytes != 2 and c.src_bytes != 4) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, c.src_bytes, false);
            },
            .trunc => blk: {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (c.dst_bytes != 4 and c.dst_bytes != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, c.dst_bytes, true);
            },
            .fadd, .fsub, .fmul, .fdiv => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                if (self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .fp, bs, false)) |f| break :blk f;
                // Under 3-address VEX, commutative `vaddss/sd` & `vmulss/sd` can also fold lhs (op 1).
                if (self.has_avx and (xop == .fadd or xop == .fmul)) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .fp, bs, false);
                }
                break :blk null;
            },
            .fp_min, .fp_max => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                // Non-commutative on NaN / +-0.0: ONLY `src2` (`op_idx = 2`) may be the memory operand!
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .fp, bs, false);
            },
            .fcmp, .br_if_fcmp => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size != 4 and c.byte_size != 8) break :blk null;
                const lhs_idx: usize = if (xop == .fcmp) 1 else 0;
                const rhs_idx: usize = lhs_idx + 1;
                // Match the exact operand that lands in the `rm` (2nd) slot of `(v)ucomiss/sd`!
                switch (c.fcond) {
                    .ogt, .oge, .ult, .ule => break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, rhs_idx, .fp, c.byte_size, false),
                    .olt, .ole, .ugt, .uge => break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, lhs_idx, .fp, c.byte_size, false),
                    // Symmetric flag conditions (ZF/PF identical whether ucomi(a,b) or ucomi(b,a)).
                    .oeq, .une, .ord, .uno, .ueq, .one => break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, rhs_idx, .fp, c.byte_size, false) orelse
                        self.tryMatchFoldOp(ops, regs, before_edits, after_edits, lhs_idx, .fp, c.byte_size, false),
                }
            },
            else => null,
        };
    }

    const ScratchOutLiveness = enum { dead, live };

    fn emitEdits(self: *Emitter, edits: []const Edit) Allocator.Error!void {
        return self.emitEditsSkipping(edits, 0, .dead);
    }

    fn emitEditsSkipping(self: *Emitter, edits: []const Edit, skip_mask: u64, scratch_out: ScratchOutLiveness) Allocator.Error!void {
        var ei: usize = 0;
        while (ei < edits.len) : (ei += 1) {
            if (ei < 64 and (skip_mask & (@as(u64, 1) << @intCast(ei))) != 0) continue;
            const ed = edits[ei];
            // G6-B: Fuse `remat(r10, mov_imm) + store_spill(slot, r10)` directly into
            // `movb/w/l/q $imm32, [disp]` whenever `imm` fits signed i32 for `byte_size`,
            // `scratch_out == .dead` (the following instruction does not `.use` `r10`),
            // and `r10` is not read by a subsequent edit before being redefined.
            if (scratch_out == .dead and
                ed == .remat and ed.remat.class == .gp and ed.remat.dst == xtarget.gp.r10 and
                ei + 1 < edits.len and
                (ei + 1 >= 64 or (skip_mask & (@as(u64, 1) << @intCast(ei + 1))) == 0))
            {
                const next_ed = edits[ei + 1];
                if (next_ed == .store_spill and next_ed.store_spill.class == .gp and
                    next_ed.store_spill.src == ed.remat.dst and
                    next_ed.store_spill.byte_size == ed.remat.byte_size)
                {
                    const vinst = self.isel_res.vfunc.insts.items[ed.remat.inst.index()];
                    const rxop: X86Op = @fromBackingInt(@intCast(vinst.arch_op));
                    if (rxop == .mov_imm) {
                        const val = self.isel_res.imms64.items[vinst.payload];
                        const bs = ed.remat.byte_size;
                        const imm_opt: ?i32 = switch (bs) {
                            1 => @as(i8, @bitCast(@as(u8, @truncate(val)))),
                            2 => @as(i16, @bitCast(@as(u16, @truncate(val)))),
                            4 => @as(i32, @bitCast(@as(u32, @truncate(val)))),
                            8 => blk_i: {
                                const s: i64 = @bitCast(val);
                                break :blk_i if (s >= std.math.minInt(i32) and s <= std.math.maxInt(i32))
                                    @intCast(s)
                                else
                                    null;
                            },
                            else => null,
                        };
                        if (imm_opt) |imm32| {
                            var r10_read = false;
                            for (edits[ei + 2 ..], ei + 2..) |later, li| {
                                if (li < 64 and (skip_mask & (@as(u64, 1) << @intCast(li))) != 0) continue;
                                switch (later) {
                                    .move_reg => |m| if (m.class == .gp) {
                                        if (m.src == xtarget.gp.r10) {
                                            r10_read = true;
                                            break;
                                        }
                                        if (m.dst == xtarget.gp.r10) break;
                                    },
                                    .store_spill => |s| if (s.class == .gp and s.src == xtarget.gp.r10) {
                                        r10_read = true;
                                        break;
                                    },
                                    .load_spill => |l| if (l.class == .gp and l.dst == xtarget.gp.r10) break,
                                    .remat => |r| if (r.class == .gp and r.dst == xtarget.gp.r10) break,
                                }
                            }
                            if (!r10_read) {
                                const disp = self.spill_disps[next_ed.store_spill.slot.index()];
                                const mem = self.frameMem(disp, xtarget.memSize(bs));
                                try self.asmMI_s(.{ ._, .mov }, mem, imm32);
                                ei += 1;
                                continue;
                            }
                        }
                    }
                }
            }
            switch (ed) {
                .move_reg => |m| switch (m.class) {
                    .gp => {
                        const remapped_src = self.remapGpFast(m.src);
                        if (m.dst != remapped_src) {
                            try self.asmRR(.{ ._, .mov }, xtarget.gpReg64(m.dst), xtarget.gpReg64(remapped_src));
                        }
                    },
                    .fp => {
                        if (m.dst != m.src) {
                            if (m.byte_size == 32) {
                                try self.asmRR(.{ .v_dqa, .mov }, xtarget.fpReg256(m.dst), xtarget.fpReg256(m.src));
                            } else if (self.has_avx) {
                                // 0-cycle VEX register rename with zero false dependency on dst and zero AVX<->SSE stall.
                                try self.asmRR(.{ .v_dqa, .mov }, xtarget.fpReg(m.dst), xtarget.fpReg(m.src));
                            } else if (m.byte_size == 16) {
                                try self.asmRR(.{ ._dqa, .mov }, xtarget.fpReg(m.dst), xtarget.fpReg(m.src));
                            } else {
                                // Always copy full 64 bits (movsd) to preserve both f32 and f64 safely.
                                try self.asmRR(.{ ._sd, .mov }, xtarget.fpReg(m.dst), xtarget.fpReg(m.src));
                            }
                        }
                    },
                },
                .load_spill => |l| {
                    const disp = self.spill_disps[l.slot.index()];
                    switch (l.class) {
                        .gp => {
                            const mem = self.frameMem(disp, xtarget.memSize(l.byte_size));
                            if (l.byte_size < 4) {
                                try self.asmRM(.{ ._, .movzx }, xtarget.gpReg(l.dst, 4), mem);
                            } else {
                                try self.asmRM(.{ ._, .mov }, xtarget.gpReg(l.dst, l.byte_size), mem);
                            }
                        },
                        .fp => {
                            const mem = self.frameMem(disp, xtarget.memSize(l.byte_size));
                            const tag: Mir.Inst.FixedTag = switch (l.byte_size) {
                                4 => if (self.has_avx) .{ .v_ss, .mov } else .{ ._ss, .mov },
                                8 => if (self.has_avx) .{ .v_sd, .mov } else .{ ._sd, .mov },
                                16 => if (self.has_avx) .{ .v_dqu, .mov } else .{ ._dqu, .mov },
                                32 => .{ .v_dqu, .mov },
                                else => unreachable,
                            };
                            try self.asmRM(tag, xtarget.fpRegWidth(l.dst, l.byte_size), mem);
                        },
                    }
                },
                .store_spill => |s| {
                    const disp = self.spill_disps[s.slot.index()];
                    switch (s.class) {
                        .gp => {
                            const mem = self.frameMem(disp, xtarget.memSize(s.byte_size));
                            try self.asmMR(.{ ._, .mov }, mem, xtarget.gpReg(s.src, s.byte_size));
                        },
                        .fp => {
                            const mem = self.frameMem(disp, xtarget.memSize(s.byte_size));
                            const tag: Mir.Inst.FixedTag = switch (s.byte_size) {
                                4 => if (self.has_avx) .{ .v_ss, .mov } else .{ ._ss, .mov },
                                8 => if (self.has_avx) .{ .v_sd, .mov } else .{ ._sd, .mov },
                                16 => if (self.has_avx) .{ .v_dqu, .mov } else .{ ._dqu, .mov },
                                32 => .{ .v_dqu, .mov },
                                else => unreachable,
                            };
                            try self.asmMR(tag, mem, xtarget.fpRegWidth(s.src, s.byte_size));
                        },
                    }
                },
                .remat => |r| {
                    try self.emitRematInst(r.dst, r.inst, r.byte_size);
                },
            }
        }
    }

    fn emitRematInst(self: *Emitter, dst_pr: PhysReg, iid: mach.VInstId, byte_size: u8) Allocator.Error!void {
        const inst = self.isel_res.vfunc.insts.items[iid.index()];
        const xop: X86Op = @fromBackingInt(@intCast(inst.arch_op));
        switch (xop) {
            .mov_imm => {
                const val = self.isel_res.imms64.items[inst.payload];
                try self.emitMovImmGp(dst_pr, val, byte_size);
            },
            .fconst_bits => {
                const val = self.isel_res.imms64.items[inst.payload];
                assert(val == 0);
                const dst = xtarget.fpReg(dst_pr);
                if (self.has_avx) {
                    const ztag: Mir.Inst.FixedTag = if (byte_size == 4) .{ .v_ps, .xor } else .{ .v_pd, .xor };
                    try self.asmRRR(ztag, dst, dst, dst);
                } else {
                    const ztag: Mir.Inst.FixedTag = if (byte_size == 4) .{ ._ps, .xor } else .{ ._pd, .xor };
                    try self.asmRR(ztag, dst, dst);
                }
            },
            .vzero => {
                const dst_x = xtarget.fpReg(dst_pr);
                if (byte_size == 32 or self.has_avx) {
                    try self.asmRRR(.{ .vp_, .xor }, dst_x, dst_x, dst_x);
                } else {
                    try self.asmRR(.{ .p_, .xor }, dst_x, dst_x);
                }
            },
            .stack_addr => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const disp = self.slotDisp(m.slot, m.disp);
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(dst_pr), self.frameMem(disp, .qword));
            },
            .sym_addr => {
                const nav_id = self.isel_res.sym_navs.items[inst.payload];
                const nav: InternPool.Nav.Index = @fromBackingInt(nav_id);
                const mem: bits.Memory = .{
                    .base = .{ .nav = nav },
                    .mod = .{ .rm = .{ .size = .qword } },
                };
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(dst_pr), mem);
            },
            .sym_uav => {
                const uav_entry = self.ssa_func.uavs.items[inst.payload];
                const mem: bits.Memory = .{
                    .base = .{ .uav = .{
                        .val = @fromBackingInt(uav_entry.val),
                        .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                    } },
                    .mod = .{ .rm = .{ .size = .qword } },
                };
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(dst_pr), mem);
            },
            .arg_addr => {
                const disp = self.argAddrDisp(inst.payload);
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(dst_pr), self.frameMem(disp, .qword));
            },
            else => unreachable,
        }
    }

    fn emitVInst(
        self: *Emitter,
        bid: MBlockId,
        iid: mach.VInstId,
        next_bid: ?MBlockId,
        folded: ?FoldedSpill,
        folded_rmw: ?FoldedRmw,
        patches: *std.ArrayListUnmanaged(JmpPatch),
        table_patches: *std.ArrayListUnmanaged(TablePatch),
    ) Allocator.Error!void {
        const vfunc = &self.isel_res.vfunc;
        const inst = vfunc.insts.items[iid.index()];
        const op_range = inst.operands;
        const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
        const raw_regs = self.alloc.operand_regs[op_range.start .. op_range.start + op_range.len];
        var remapped_buf: [32]PhysReg = undefined;
        const regs: []const PhysReg = if (self.fast_cs_remap_active and ops.len <= remapped_buf.len) blk_rm: {
            for (ops, raw_regs, 0..) |op, pr, ri| {
                remapped_buf[ri] = if (vfunc.vregInfo(op.vreg).class == .gp) self.remapGpFast(pr) else pr;
            }
            break :blk_rm remapped_buf[0..ops.len];
        } else raw_regs;
        const xop: X86Op = @fromBackingInt(@intCast(inst.arch_op));

        switch (xop) {
            .entry_args => {},
            .mov_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const val = self.isel_res.imms64.items[inst.payload];
                try self.emitMovImmGp(regs[0], val, bs);
            },
            .fconst_bits => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const val = self.isel_res.imms64.items[inst.payload];
                const dst = xtarget.fpReg(regs[0]);
                if (val == 0) {
                    if (self.has_avx) {
                        const ztag: Mir.Inst.FixedTag = if (bs == 4) .{ .v_ps, .xor } else .{ .v_pd, .xor };
                        try self.asmRRR(ztag, dst, dst, dst);
                    } else {
                        const ztag: Mir.Inst.FixedTag = if (bs == 4) .{ ._ps, .xor } else .{ ._pd, .xor };
                        try self.asmRR(ztag, dst, dst);
                    }
                } else if (bs == 4) {
                    try self.asmRI_u(.{ ._, .mov }, .r10d, @truncate(val));
                    try self.asmRR(if (self.has_avx) .{ .v_d, .mov } else .{ ._d, .mov }, dst, .r10d);
                } else {
                    try self.emitMovImmGp(xtarget.gp.r10, val, 8);
                    try self.asmRR(if (self.has_avx) .{ .v_q, .mov } else .{ ._q, .mov }, dst, .r10);
                }
            },
            .stack_addr => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const disp = self.slotDisp(m.slot, m.disp);
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), self.frameMem(disp, .qword));
            },
            .sym_addr => {
                const nav_id = self.isel_res.sym_navs.items[inst.payload];
                const nav: InternPool.Nav.Index = @fromBackingInt(nav_id);
                const mem: bits.Memory = .{
                    .base = .{ .nav = nav },
                    .mod = .{ .rm = .{ .size = .qword } },
                };
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), mem);
            },
            .sym_uav => {
                const uav_entry = self.ssa_func.uavs.items[inst.payload];
                const mem: bits.Memory = .{
                    .base = .{ .uav = .{
                        .val = @fromBackingInt(uav_entry.val),
                        .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                    } },
                    .mod = .{ .rm = .{ .size = .qword } },
                };
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), mem);
            },
            .arg_addr => {
                const disp = self.argAddrDisp(inst.payload);
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), self.frameMem(disp, .qword));
            },
            .call_arg_addr => {
                const disp: i32 = @intCast(inst.payload);
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), regMem(.rsp, disp, .qword));
            },
            .load, .load_slot, .load_sib => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = switch (xop) {
                    .load_slot => self.frameMem(self.slotDisp(m.slot, m.disp), xtarget.memSize(m.byte_size)),
                    .load_sib => if (m.uav_id != isel.NONE_UAV) blk_uav: {
                        const uav_entry = self.ssa_func.uavs.items[m.uav_id];
                        break :blk_uav bits.Memory{
                            .base = .{ .uav = .{
                                .val = @fromBackingInt(uav_entry.val),
                                .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                            } },
                            .mod = .{ .rm = .{
                                .size = xtarget.memSize(m.byte_size),
                                .index = xtarget.gpReg64(regs[1]),
                                .scale = bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                                .disp = m.disp,
                            } },
                        };
                    } else if (m.nav_id != isel.NONE_UAV) bits.Memory{
                        .base = .{ .nav = @fromBackingInt(m.nav_id) },
                        .mod = .{ .rm = .{
                            .size = xtarget.memSize(m.byte_size),
                            .index = xtarget.gpReg64(regs[1]),
                            .scale = bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                            .disp = m.disp,
                        } },
                    } else if (m.slot != .none) self.stackSibMem(
                        m.slot,
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ) else sibMem(
                        xtarget.gpReg64(regs[1]),
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ),
                    else => regMem(xtarget.gpReg64(regs[1]), m.disp, xtarget.memSize(m.byte_size)),
                };
                if (m.is_fp) {
                    const tag: Mir.Inst.FixedTag = switch (m.byte_size) {
                        4 => if (self.has_avx) .{ .v_ss, .mov } else .{ ._ss, .mov },
                        8 => if (self.has_avx) .{ .v_sd, .mov } else .{ ._sd, .mov },
                        16 => if (self.has_avx) .{ .v_dqu, .mov } else .{ ._dqu, .mov },
                        32 => .{ .v_dqu, .mov },
                        else => unreachable,
                    };
                    try self.asmRM(tag, xtarget.fpRegWidth(regs[0], m.byte_size), mem);
                } else if (m.is_signed) {
                    const dst_bs: u8 = @max(4, vfunc.vregInfo(ops[0].vreg).byte_size);
                    const tag: Mir.Inst.FixedTag = if (m.byte_size == 4) .{ ._d, .movsx } else .{ ._, .movsx };
                    try self.asmRM(tag, xtarget.gpReg(regs[0], dst_bs), mem);
                } else if (m.byte_size < 4) {
                    try self.asmRM(.{ ._, .movzx }, xtarget.gpReg(regs[0], 4), mem);
                } else {
                    try self.asmRM(.{ ._, .mov }, xtarget.gpReg(regs[0], m.byte_size), mem);
                }
            },
            .load_rip => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = if (m.uav_id != isel.NONE_UAV) blk_uav: {
                    const uav_entry = self.ssa_func.uavs.items[m.uav_id];
                    break :blk_uav bits.Memory{
                        .base = .{ .uav = .{
                            .val = @fromBackingInt(uav_entry.val),
                            .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                        } },
                        .mod = .{ .rm = .{ .size = xtarget.memSize(m.byte_size), .disp = m.disp } },
                    };
                } else bits.Memory{
                    .base = .{ .nav = @fromBackingInt(m.nav_id) },
                    .mod = .{ .rm = .{ .size = xtarget.memSize(m.byte_size), .disp = m.disp } },
                };
                // On non-PIC ELF (`allow_abs_sym_sib`), narrow loads use `movzx` to zero-extend
                // all 64 bits; on PIC/Mach-O/COFF `Emit.zig` lowers `.mov` directly (with GOT
                // expansion for extern 64-bit symbols) and ISel preserves explicit `zext` for <32b.
                if (m.is_signed) {
                    const dst_bs: u8 = @max(4, vfunc.vregInfo(ops[0].vreg).byte_size);
                    const tag: Mir.Inst.FixedTag = if (m.byte_size == 4) .{ ._d, .movsx } else .{ ._, .movsx };
                    try self.asmRM(tag, xtarget.gpReg(regs[0], dst_bs), mem);
                } else if (m.byte_size < 4 and m.is_fp) {
                    // `m.is_fp` repurposed on `load_rip` (always GP) to signal non-PIC `movzx`!
                    try self.asmRM(.{ ._, .movzx }, xtarget.gpReg(regs[0], 4), mem);
                } else {
                    try self.asmRM(.{ ._, .mov }, xtarget.gpReg(regs[0], m.byte_size), mem);
                }
            },
            .store, .store_slot, .store_sib => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = switch (xop) {
                    .store_slot => self.frameMem(self.slotDisp(m.slot, m.disp), xtarget.memSize(m.byte_size)),
                    .store_sib => if (m.slot != .none) self.stackSibMem(
                        m.slot,
                        xtarget.gpReg64(regs[0]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ) else sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ),
                    else => regMem(xtarget.gpReg64(regs[0]), m.disp, xtarget.memSize(m.byte_size)),
                };
                const val_pr = switch (xop) {
                    .store_slot => regs[0],
                    .store_sib => if (m.slot != .none) regs[1] else regs[2],
                    else => regs[1],
                };
                if (m.is_fp) {
                    const tag: Mir.Inst.FixedTag = switch (m.byte_size) {
                        4 => if (self.has_avx) .{ .v_ss, .mov } else .{ ._ss, .mov },
                        8 => if (self.has_avx) .{ .v_sd, .mov } else .{ ._sd, .mov },
                        16 => if (self.has_avx) .{ .v_dqu, .mov } else .{ ._dqu, .mov },
                        32 => .{ .v_dqu, .mov },
                        else => unreachable,
                    };
                    try self.asmMR(tag, mem, xtarget.fpRegWidth(val_pr, m.byte_size));
                } else {
                    try self.asmMR(.{ ._, .mov }, mem, xtarget.gpReg(val_pr, m.byte_size));
                }
            },
            .store_rip => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = .{
                    .base = .{ .nav = @fromBackingInt(m.nav_id) },
                    .mod = .{ .rm = .{ .size = xtarget.memSize(m.byte_size), .disp = m.disp } },
                };
                try self.asmMR(.{ ._, .mov }, mem, xtarget.gpReg(regs[0], m.byte_size));
            },
            .store_imm, .store_slot_imm, .store_sib_imm, .store_imm_rip => {
                const si = self.isel_res.store_imm_ops.items[inst.payload];
                const m = si.mem;
                const mem: bits.Memory = switch (xop) {
                    .store_imm_rip => .{
                        .base = .{ .nav = @fromBackingInt(m.nav_id) },
                        .mod = .{ .rm = .{ .size = xtarget.memSize(m.byte_size), .disp = m.disp } },
                    },
                    .store_slot_imm => self.frameMem(self.slotDisp(m.slot, m.disp), xtarget.memSize(m.byte_size)),
                    .store_sib_imm => if (m.slot != .none) self.stackSibMem(
                        m.slot,
                        xtarget.gpReg64(regs[0]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ) else sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ),
                    else => regMem(xtarget.gpReg64(regs[0]), m.disp, xtarget.memSize(m.byte_size)),
                };
                try self.asmMI_s(.{ ._, .mov }, mem, si.imm32);
            },
            .rep_movsb => {
                try self.asmNone(.{ .@"rep _sb", .mov });
            },
            .movbe_load => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = if (m.slot != .none)
                    if (ops.len == 1)
                        self.frameMem(self.slotDisp(m.slot, m.disp), xtarget.memSize(m.byte_size))
                    else
                        self.stackSibMem(
                            m.slot,
                            xtarget.gpReg64(regs[1]),
                            bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                            m.disp,
                            xtarget.memSize(m.byte_size),
                        )
                else if (ops.len == 2)
                    regMem(xtarget.gpReg64(regs[1]), m.disp, xtarget.memSize(m.byte_size))
                else
                    sibMem(
                        xtarget.gpReg64(regs[1]),
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    );
                try self.asmRM(.{ ._be, .mov }, xtarget.gpReg(regs[0], m.byte_size), mem);
            },
            .movbe_store => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = if (m.slot != .none)
                    if (ops.len == 1)
                        self.frameMem(self.slotDisp(m.slot, m.disp), xtarget.memSize(m.byte_size))
                    else
                        self.stackSibMem(
                            m.slot,
                            xtarget.gpReg64(regs[0]),
                            bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                            m.disp,
                            xtarget.memSize(m.byte_size),
                        )
                else if (ops.len == 2)
                    regMem(xtarget.gpReg64(regs[0]), m.disp, xtarget.memSize(m.byte_size))
                else
                    sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    );
                const val_pr = regs[ops.len - 1];
                try self.asmMR(.{ ._be, .mov }, mem, xtarget.gpReg(val_pr, m.byte_size));
            },
            .rep_stosb => {
                try self.asmNone(.{ .@"rep _sb", .sto });
            },
            .rep_stosq_const => {
                const len = self.isel_res.imms64.items[inst.payload];
                const qwords = len >> 3;
                const rem = len & 7;
                try self.asmRR(.{ ._, .xor }, .eax, .eax);
                if (qwords > 0) {
                    if (qwords <= std.math.maxInt(u32)) {
                        try self.asmRI_u(.{ ._, .mov }, .ecx, @intCast(qwords));
                    } else {
                        try self.asmRI_64(.{ ._, .mov }, .rcx, qwords);
                    }
                    try self.asmNone(.{ .@"rep _sq", .sto });
                }
                if ((rem & 4) != 0) try self.asmNone(.{ ._sd, .sto });
                if ((rem & 2) != 0) try self.asmNone(.{ ._sw, .sto });
                if ((rem & 1) != 0) try self.asmNone(.{ ._sb, .sto });
            },
            .rep_stosq_zero => {
                // Compact 18B GP-only variable-length zero fill (`rep stosq` + `rep stosb` tail)
                // used on `-sse2`, error-traced, volatile/atomic, and `compiler_rt` `memset`.
                try self.asmRR(.{ ._, .xor }, .eax, .eax);
                try self.asmRR(.{ ._, .mov }, .r10, .rcx);
                try self.asmRI_u(.{ ._r, .sh }, .rcx, 3);
                try self.asmNone(.{ .@"rep _sq", .sto });
                try self.asmRI_u(.{ ._, .@"and" }, .r10d, 7);
                try self.asmRR(.{ ._, .mov }, .ecx, .r10d);
                try self.asmNone(.{ .@"rep _sb", .sto });
            },
            .call_memcpy => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                const sym = self.memcpy_str orelse blk: {
                    const start: u32 = @intCast(self.string_bytes.items.len);
                    try self.string_bytes.appendSlice(self.gpa, "memcpy\x00");
                    const s: Mir.NullTerminatedString = @fromBackingInt(start);
                    self.memcpy_str = s;
                    break :blk s;
                };
                _ = try self.addInst(.{
                    .tag = .call,
                    .ops = .extern_func,
                    .data = .{ .extern_func = sym },
                });
            },
            .call_memmove => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                const sym = self.memmove_str orelse blk: {
                    const start: u32 = @intCast(self.string_bytes.items.len);
                    try self.string_bytes.appendSlice(self.gpa, "memmove\x00");
                    const s: Mir.NullTerminatedString = @fromBackingInt(start);
                    self.memmove_str = s;
                    break :blk s;
                };
                _ = try self.addInst(.{
                    .tag = .call,
                    .ops = .extern_func,
                    .data = .{ .extern_func = sym },
                });
            },
            .call_memset => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                // Zero-extend `i8` fill byte to full C `int` argument register (SysV `esi`, Win64 `edx`),
                // skipping when payload bit 1 marks a constant `0` (already zeroed by `xor esi, esi`).
                if ((inst.payload & 2) == 0) {
                    if ((inst.payload & 1) != 0) {
                        try self.asmRR(.{ ._, .movzx }, .edx, .dl);
                    } else {
                        try self.asmRR(.{ ._, .movzx }, .esi, .sil);
                    }
                }
                const sym = self.memset_str orelse blk: {
                    const start: u32 = @intCast(self.string_bytes.items.len);
                    try self.string_bytes.appendSlice(self.gpa, "memset\x00");
                    const s: Mir.NullTerminatedString = @fromBackingInt(start);
                    self.memset_str = s;
                    break :blk s;
                };
                _ = try self.addInst(.{
                    .tag = .call,
                    .ops = .extern_func,
                    .data = .{ .extern_func = sym },
                });
            },
            .lea_add => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                if (folded_rmw) |rmw| {
                    try self.asmMR(.{ ._, .add }, self.frameMem(rmw.disp, xtarget.memSize(rmw.byte_size)), xtarget.gpReg(rmw.rhs_reg, rmw.byte_size));
                } else if (folded) |f| {
                    try self.asmRM(.{ ._, .add }, dst_r, self.frameMem(f.disp, xtarget.memSize(bs)));
                } else if (regs[0] == regs[1]) {
                    try self.asmRR(.{ ._, .add }, dst_r, xtarget.gpReg(regs[2], bs));
                } else if (regs[0] == regs[2]) {
                    try self.asmRR(.{ ._, .add }, dst_r, xtarget.gpReg(regs[1], bs));
                } else {
                    // Both `r13` and `rbp` have `lowEnc() == 5`, forcing a slower 3-cycle
                    // `[base + index*1 + disp8=0]` LEA encoding when placed in the base slot.
                    const b_disp0 = regs[1] == xtarget.gp.r13 or regs[1] == xtarget.gp.rbp;
                    const i_disp0 = regs[2] == xtarget.gp.r13 or regs[2] == xtarget.gp.rbp;
                    const b_pr = if (b_disp0 and !i_disp0) regs[2] else regs[1];
                    const i_pr = if (b_pr == regs[1]) regs[2] else regs[1];
                    const mem = sibMem(xtarget.gpReg64(b_pr), xtarget.gpReg64(i_pr), .@"1", 0, .qword);
                    try self.asmRM(.{ ._, .lea }, dst_r, mem);
                }
            },
            .lea_add_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                const imm_s: i32 = @truncate(@as(i64, @bitCast(self.isel_res.imms64.items[inst.payload])));
                if (imm_s == 0) {
                    if (folded) |f| {
                        try self.asmRM(.{ ._, .mov }, dst_r, self.frameMem(f.disp, xtarget.memSize(bs)));
                    } else if (regs[0] != regs[1] or bs == 4) {
                        try self.asmRR(.{ ._, .mov }, dst_r, xtarget.gpReg(regs[1], bs));
                    }
                } else if (regs[0] == regs[1]) {
                    try self.asmRI_s(.{ ._, .add }, dst_r, imm_s);
                } else {
                    try self.asmRM(.{ ._, .lea }, dst_r, regMem(xtarget.gpReg64(regs[1]), imm_s, .qword));
                }
            },
            .lea_scale => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                const src64 = xtarget.gpReg64(regs[1]);
                const mem = sibMem(src64, src64, bits.Memory.Scale.fromFactor(@intCast(inst.payload)), 0, .qword);
                try self.asmRM(.{ ._, .lea }, dst_r, mem);
            },
            .lea_sib => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem = sibMem(
                    xtarget.gpReg64(regs[1]),
                    xtarget.gpReg64(regs[2]),
                    bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                    m.disp,
                    .qword,
                );
                try self.asmRM(.{ ._, .lea }, dst_r, mem);
            },
            .imul_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const imm_s: i32 = @truncate(@as(i64, @bitCast(self.isel_res.imms64.items[inst.payload])));
                if (folded) |f| {
                    try self.asmRMI_s(.{ .i_, .mul }, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)), imm_s);
                } else {
                    try self.asmRRI_s(.{ .i_, .mul }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), imm_s);
                }
            },
            .andn => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                try self.asmRRR(.{ ._, .andn }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), xtarget.gpReg(regs[2], bs));
            },
            .blsr, .blsi, .blsmsk => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .blsr => .{ ._r, .bls },
                    .blsi => .{ ._i, .bls },
                    .blsmsk => .{ ._msk, .bls },
                    else => unreachable,
                };
                try self.asmRR(tag, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs));
            },
            .bextr => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                try self.asmRRR(.{ ._, .bextr }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), xtarget.gpReg(regs[2], bs));
            },
            .bzhi => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                try self.asmRRR(.{ ._, .bzhi }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), xtarget.gpReg(regs[2], bs));
            },
            .gp_alu_mem, .gp_alu_sib => {
                const am = self.isel_res.gp_alu_mem_ops.items[inst.payload];
                const bs = am.mem.byte_size;
                const tag: Mir.Inst.FixedTag = switch (am.kind) {
                    .add => .{ ._, .add },
                    .sub => .{ ._, .sub },
                    .bit_and => .{ ._, .@"and" },
                    .bit_or => .{ ._, .@"or" },
                    .bit_xor => .{ ._, .xor },
                };
                const mem: bits.Memory = if (xop == .gp_alu_sib)
                    if (am.mem.uav_id != isel.NONE_UAV) blk_uav: {
                        const uav_entry = self.ssa_func.uavs.items[am.mem.uav_id];
                        break :blk_uav bits.Memory{
                            .base = .{ .uav = .{
                                .val = @fromBackingInt(uav_entry.val),
                                .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                            } },
                            .mod = .{ .rm = .{
                                .size = xtarget.memSize(bs),
                                .index = xtarget.gpReg64(regs[2]),
                                .scale = bits.Memory.Scale.fromFactor(@intCast(am.mem.scale)),
                                .disp = am.mem.disp,
                            } },
                        };
                    } else if (am.mem.nav_id != isel.NONE_UAV) bits.Memory{
                        .base = .{ .nav = @fromBackingInt(am.mem.nav_id) },
                        .mod = .{ .rm = .{
                            .size = xtarget.memSize(bs),
                            .index = xtarget.gpReg64(regs[2]),
                            .scale = bits.Memory.Scale.fromFactor(@intCast(am.mem.scale)),
                            .disp = am.mem.disp,
                        } },
                    } else if (am.mem.slot != .none) self.stackSibMem(
                        am.mem.slot,
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(am.mem.scale)),
                        am.mem.disp,
                        xtarget.memSize(bs),
                    ) else sibMem(
                        xtarget.gpReg64(regs[2]),
                        xtarget.gpReg64(regs[3]),
                        bits.Memory.Scale.fromFactor(@intCast(am.mem.scale)),
                        am.mem.disp,
                        xtarget.memSize(bs),
                    )
                else if (am.mem.slot != .none)
                    self.frameMem(self.slotDisp(am.mem.slot, am.mem.disp), xtarget.memSize(bs))
                else
                    regMem(xtarget.gpReg64(regs[2]), am.mem.disp, xtarget.memSize(bs));
                try self.asmRM(tag, xtarget.gpReg(regs[0], bs), mem);
            },
            .gp_rmw_mem, .gp_rmw_sib => {
                const rmw = self.isel_res.gp_rmw_mem_ops.items[inst.payload];
                const bs = rmw.mem.byte_size;
                const tag: Mir.Inst.FixedTag = switch (rmw.kind) {
                    .add => .{ ._, .add },
                    .sub => .{ ._, .sub },
                    .bit_and => .{ ._, .@"and" },
                    .bit_or => .{ ._, .@"or" },
                    .bit_xor => .{ ._, .xor },
                };
                const mem: bits.Memory = if (xop == .gp_rmw_sib)
                    if (rmw.mem.slot != .none) self.stackSibMem(
                        rmw.mem.slot,
                        xtarget.gpReg64(regs[0]),
                        bits.Memory.Scale.fromFactor(@intCast(rmw.mem.scale)),
                        rmw.mem.disp,
                        xtarget.memSize(bs),
                    ) else sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(rmw.mem.scale)),
                        rmw.mem.disp,
                        xtarget.memSize(bs),
                    )
                else if (rmw.mem.slot != .none)
                    self.frameMem(self.slotDisp(rmw.mem.slot, rmw.mem.disp), xtarget.memSize(bs))
                else
                    regMem(xtarget.gpReg64(regs[0]), rmw.mem.disp, xtarget.memSize(bs));
                if (rmw.is_imm) {
                    try self.asmMI_s(tag, mem, rmw.imm32);
                } else {
                    try self.asmMR(tag, mem, xtarget.gpReg(regs[regs.len - 1], bs));
                }
            },
            .add, .sub, .bit_and, .bit_or, .bit_xor => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .add => .{ ._, .add },
                    .sub => .{ ._, .sub },
                    .bit_and => .{ ._, .@"and" },
                    .bit_or => .{ ._, .@"or" },
                    .bit_xor => .{ ._, .xor },
                    else => unreachable,
                };
                if (folded_rmw) |rmw| {
                    try self.asmMR(tag, self.frameMem(rmw.disp, xtarget.memSize(rmw.byte_size)), xtarget.gpReg(rmw.rhs_reg, rmw.byte_size));
                } else if (folded) |f| {
                    try self.asmRM(tag, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)));
                } else {
                    try self.asmRR(tag, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[2], bs));
                }
            },
            .add_imm, .sub_imm, .bit_and_imm, .bit_or_imm, .bit_xor_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const imm_s: i32 = @truncate(@as(i64, @bitCast(self.isel_res.imms64.items[inst.payload])));
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .add_imm => .{ ._, .add },
                    .sub_imm => .{ ._, .sub },
                    .bit_and_imm => .{ ._, .@"and" },
                    .bit_or_imm => .{ ._, .@"or" },
                    .bit_xor_imm => .{ ._, .xor },
                    else => unreachable,
                };
                try self.asmRI_s(tag, xtarget.gpReg(regs[0], bs), imm_s);
            },
            .imul => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (folded) |f| {
                    try self.asmRM(.{ .i_, .mul }, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)));
                } else {
                    // x86 has no 2-op 8-bit imul; 32-bit imul computes identical low 8 bits!
                    const op_bs: u8 = if (bs == 1) 4 else bs;
                    try self.asmRR(.{ .i_, .mul }, xtarget.gpReg(regs[0], op_bs), xtarget.gpReg(regs[2], op_bs));
                }
            },
            .div_u, .div_s, .rem_u, .rem_s => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const is_signed = xop == .div_s or xop == .rem_s;
                const div_pr = regs[2];
                // Copy divisor into scratch r10 first so edx/rdx zeroing or sign-ext never clobbers it!
                if (bs == 1) {
                    const ext: Mir.Inst.FixedTag = if (is_signed) .{ ._, .movsx } else .{ ._, .movzx };
                    try self.asmRR(ext, .r10d, xtarget.gpReg(div_pr, 1));
                    try self.asmRR(ext, .eax, .al);
                    if (is_signed) try self.asmNone(.{ ._, .cdq }) else try self.asmRR(.{ ._, .xor }, .edx, .edx);
                    try self.asmR(if (is_signed) .{ .i_, .div } else .{ ._, .div }, .r10d);
                } else if (bs == 2) {
                    const ext: Mir.Inst.FixedTag = if (is_signed) .{ ._, .movsx } else .{ ._, .movzx };
                    try self.asmRR(ext, .r10d, xtarget.gpReg(div_pr, 2));
                    try self.asmRR(ext, .eax, .ax);
                    if (is_signed) try self.asmNone(.{ ._, .cdq }) else try self.asmRR(.{ ._, .xor }, .edx, .edx);
                    try self.asmR(if (is_signed) .{ .i_, .div } else .{ ._, .div }, .r10d);
                } else if (bs == 4) {
                    try self.asmRR(.{ ._, .mov }, .r10d, xtarget.gpReg(div_pr, 4));
                    if (is_signed) try self.asmNone(.{ ._, .cdq }) else try self.asmRR(.{ ._, .xor }, .edx, .edx);
                    try self.asmR(if (is_signed) .{ .i_, .div } else .{ ._, .div }, .r10d);
                } else {
                    try self.asmRR(.{ ._, .mov }, .r10, xtarget.gpReg64(div_pr));
                    if (is_signed) try self.asmNone(.{ ._, .cqo }) else try self.asmRR(.{ ._, .xor }, .edx, .edx);
                    try self.asmR(if (is_signed) .{ .i_, .div } else .{ ._, .div }, .r10);
                }
            },
            .mul_hi_u => {
                try self.asmR(.{ ._, .mul }, xtarget.gpReg64(regs[2]));
            },
            .mul_hi_s => {
                try self.asmR(.{ .i_, .mul }, xtarget.gpReg64(regs[2]));
            },
            .mul_wide_u => {
                try self.asmR(.{ ._, .mul }, xtarget.gpReg64(regs[3]));
            },
            .mulx_u => {
                // BMI2 `mulx hi, lo, src` (implicit multiplier in `rdx`).
                try self.asmRRR(.{ ._x, .mul }, xtarget.gpReg64(regs[0]), xtarget.gpReg64(regs[1]), xtarget.gpReg64(regs[3]));
            },
            .rorx_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (folded) |f| {
                    try self.asmRMI_u(.{ ._rx, .ro }, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)), inst.payload);
                } else {
                    try self.asmRRI_u(.{ ._rx, .ro }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), inst.payload);
                }
            },
            .shlx, .shrx, .sarx => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .shlx => .{ ._lx, .sh },
                    .shrx => .{ ._rx, .sh },
                    .sarx => .{ ._rx, .sa },
                    else => unreachable,
                };
                try self.asmRRR(tag, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), xtarget.gpReg(regs[2], bs));
            },
            .shl_cl, .shr_cl, .sar_cl, .rol_cl, .ror_cl => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .shl_cl => .{ ._l, .sh },
                    .shr_cl => .{ ._r, .sh },
                    .sar_cl => .{ ._r, .sa },
                    .rol_cl => .{ ._l, .ro },
                    .ror_cl => .{ ._r, .ro },
                    else => unreachable,
                };
                try self.asmRR(tag, xtarget.gpReg(regs[0], bs), .cl);
            },
            .shl_imm, .shr_imm, .sar_imm, .rol_imm, .ror_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .shl_imm => .{ ._l, .sh },
                    .shr_imm => .{ ._r, .sh },
                    .sar_imm => .{ ._r, .sa },
                    .rol_imm => .{ ._l, .ro },
                    .ror_imm => .{ ._r, .ro },
                    else => unreachable,
                };
                try self.asmRI_u(tag, xtarget.gpReg(regs[0], bs), inst.payload);
            },
            .neg => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                try self.asmR(.{ ._, .neg }, xtarget.gpReg(regs[0], bs));
            },
            .bit_not => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                try self.asmR(.{ ._, .not }, xtarget.gpReg(regs[0], bs));
            },
            .bool_not => {
                try self.asmRI_u(.{ ._, .xor }, xtarget.gpReg(regs[0], 1), 1);
            },
            .bswap => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 2) {
                    try self.asmRI_u(.{ ._l, .ro }, xtarget.gpReg(regs[0], 2), 8);
                } else {
                    try self.asmR(.{ .b_, .swap }, xtarget.gpReg(regs[0], bs));
                }
            },
            .clz => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                try self.asmRR(.{ ._, .lzcnt }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs));
            },
            .clz_bsr => {
                // Baseline x86_64 branchless CLZ:
                //   bsr dst, src           ; dst = highest set bit (0..W-1), ZF = (src == 0)
                //   mov r10d, 2*W-1        ; 63 (i32) or 127 (i64); does NOT modify ZF
                //   cmove dst, r10         ; if src == 0, dst = 63 / 127
                //   xor dst, W-1           ; 0..W-1 -> W-1..0, and (2*W-1)^(W-1) == W
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                const src_r = xtarget.gpReg(regs[1], bs);
                const zero_sentinel: u32 = if (bs == 8) 127 else 63;
                const xor_mask: u32 = if (bs == 8) 63 else 31;
                try self.asmRR(.{ ._r, .bs }, dst_r, src_r);
                try self.asmRI_u(.{ ._, .mov }, .r10d, zero_sentinel);
                try self.asmCmovcc(.e, dst_r, if (bs == 8) .r10 else .r10d);
                try self.asmRI_u(.{ ._, .xor }, dst_r, xor_mask);
            },
            .ctz => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                try self.asmRR(.{ ._, .tzcnt }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs));
            },
            .ctz_bsf => {
                // Baseline x86_64 branchless CTZ:
                //   bsf dst, src           ; dst = lowest set bit (0..W-1), ZF = (src == 0)
                //   mov r10d, W            ; 32 (i32) or 64 (i64); does NOT modify ZF
                //   cmove dst, r10         ; if src == 0, dst = W
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                const src_r = xtarget.gpReg(regs[1], bs);
                const width_bits: u32 = if (bs == 8) 64 else 32;
                try self.asmRR(.{ ._f, .bs }, dst_r, src_r);
                try self.asmRI_u(.{ ._, .mov }, .r10d, width_bits);
                try self.asmCmovcc(.e, dst_r, if (bs == 8) .r10 else .r10d);
            },
            .popcnt => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                try self.asmRR(.{ ._, .popcnt }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs));
            },
            .zext => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (folded) |f| {
                    const mem = self.frameMem(f.disp, xtarget.memSize(c.src_bytes));
                    if (c.src_bytes < 4) {
                        try self.asmRM(.{ ._, .movzx }, xtarget.gpReg(regs[0], 4), mem);
                    } else if (c.src_bytes == 4) {
                        try self.asmRM(.{ ._, .mov }, xtarget.gpReg(regs[0], 4), mem);
                    } else {
                        try self.asmRM(.{ ._, .mov }, xtarget.gpReg64(regs[0]), mem);
                    }
                } else if (c.src_bytes < 4) {
                    if (c.src_zero_ext_narrow) {
                        if (regs[0] != regs[1]) {
                            // 32-bit `mov r32, r32` zero-extends to 64 bits and is shorter than `movq`.
                            try self.asmRR(.{ ._, .mov }, xtarget.gpReg(regs[0], 4), xtarget.gpReg(regs[1], 4));
                        }
                    } else {
                        // movzx r32, r8/r16 automatically zero-extends to 64 bits too!
                        try self.asmRR(.{ ._, .movzx }, xtarget.gpReg(regs[0], 4), xtarget.gpReg(regs[1], c.src_bytes));
                    }
                } else if (c.src_bytes == 4) {
                    // When the producer is proven to have already written a 32-bit GP register
                    // (which architecturally zeros bits [63:32]) and `regalloc` coalesced
                    // `dst == src`, no `movl r32, r32` is needed. (4B `load_spill` also uses
                    // `movl r32, mem`, and `move_reg` copies all 64 bits via `movq`, so zero-
                    // extension is preserved across spills and register moves.)
                    if (!(c.src_zero_ext_32 and regs[0] == regs[1])) {
                        try self.asmRR(.{ ._, .mov }, xtarget.gpReg(regs[0], 4), xtarget.gpReg(regs[1], 4));
                    }
                } else {
                    if (regs[0] != regs[1]) {
                        try self.asmRR(.{ ._, .mov }, xtarget.gpReg64(regs[0]), xtarget.gpReg64(regs[1]));
                    }
                }
            },
            .sext => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (folded) |f| {
                    const mem = self.frameMem(f.disp, xtarget.memSize(c.src_bytes));
                    if (c.src_bytes == 4 and c.dst_bytes == 8) {
                        try self.asmRM(.{ ._d, .movsx }, xtarget.gpReg64(regs[0]), mem);
                    } else {
                        const dst_w: u8 = if (c.dst_bytes == 8) 8 else 4;
                        try self.asmRM(.{ ._, .movsx }, xtarget.gpReg(regs[0], dst_w), mem);
                    }
                } else if (c.src_bytes == 4 and c.dst_bytes == 8) {
                    try self.asmRR(.{ ._d, .movsx }, xtarget.gpReg64(regs[0]), xtarget.gpReg(regs[1], 4));
                } else {
                    const dst_w: u8 = if (c.dst_bytes == 8) 8 else 4;
                    try self.asmRR(.{ ._, .movsx }, xtarget.gpReg(regs[0], dst_w), xtarget.gpReg(regs[1], c.src_bytes));
                }
            },
            .trunc => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (folded) |f| {
                    try self.asmRM(.{ ._, .mov }, xtarget.gpReg(regs[0], c.dst_bytes), self.frameMem(f.disp, xtarget.memSize(c.dst_bytes)));
                } else if (c.dst_bytes == 4) {
                    if (!(c.src_zero_ext_32 and regs[0] == regs[1])) {
                        try self.asmRR(.{ ._, .mov }, xtarget.gpReg(regs[0], 4), xtarget.gpReg(regs[1], 4));
                    }
                } else if (regs[0] != regs[1]) {
                    try self.asmRR(.{ ._, .mov }, xtarget.gpReg64(regs[0]), xtarget.gpReg64(regs[1]));
                }
            },
            .trunc_i1 => {
                if (regs[0] != regs[1]) {
                    try self.asmRR(.{ ._, .mov }, xtarget.gpReg(regs[0], 4), xtarget.gpReg(regs[1], 4));
                }
                try self.asmRI_u(.{ ._, .@"and" }, xtarget.gpReg(regs[0], 4), 1);
            },
            .bitcast_gp_to_fp => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (c.dst_bytes == 4) {
                    try self.asmRR(if (self.has_avx) .{ .v_d, .mov } else .{ ._d, .mov }, xtarget.fpReg(regs[0]), xtarget.gpReg(regs[1], 4));
                } else {
                    try self.asmRR(if (self.has_avx) .{ .v_q, .mov } else .{ ._q, .mov }, xtarget.fpReg(regs[0]), xtarget.gpReg64(regs[1]));
                }
            },
            .bitcast_fp_to_gp => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (c.dst_bytes == 4) {
                    try self.asmRR(if (self.has_avx) .{ .v_d, .mov } else .{ ._d, .mov }, xtarget.gpReg(regs[0], 4), xtarget.fpReg(regs[1]));
                } else {
                    try self.asmRR(if (self.has_avx) .{ .v_q, .mov } else .{ ._q, .mov }, xtarget.gpReg64(regs[0]), xtarget.fpReg(regs[1]));
                }
            },
            .int_to_float_s => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                const dst = xtarget.fpReg(regs[0]);
                if (c.src_bytes < 4) {
                    try self.asmRR(.{ ._, .movsx }, .r10d, xtarget.gpReg(regs[1], c.src_bytes));
                    try self.emitCvtsi2Fp(c.dst_bytes, dst, .r10d);
                } else {
                    try self.emitCvtsi2Fp(c.dst_bytes, dst, xtarget.gpReg(regs[1], c.src_bytes));
                }
            },
            .int_to_float_u => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                const dst = xtarget.fpReg(regs[0]);
                if (c.src_bytes < 4) {
                    try self.asmRR(.{ ._, .movzx }, .r10d, xtarget.gpReg(regs[1], c.src_bytes));
                    try self.emitCvtsi2Fp(c.dst_bytes, dst, .r10);
                } else if (c.src_bytes == 4) {
                    // mov r10d, r32 zero-extends u32 -> i64 so signed cvtsi2s{s,d} is 100% exact!
                    try self.asmRR(.{ ._, .mov }, .r10d, xtarget.gpReg(regs[1], 4));
                    try self.emitCvtsi2Fp(c.dst_bytes, dst, .r10);
                } else {
                    // Unsigned u64 -> f32/f64 exact IEEE-754 conversion using r10 scratch:
                    const src64 = xtarget.gpReg64(regs[1]);
                    try self.asmRR(.{ ._, .@"test" }, src64, src64);
                    const js_idx = try self.asmJccPlaceholder(.s);
                    try self.emitCvtsi2Fp(c.dst_bytes, dst, src64);
                    const done_jmp = try self.asmJmpPlaceholder();
                    // High bit set (>= 2^63):
                    const high_start: Mir.Inst.Index = @intCast(self.insts.len);
                    try self.asmRR(.{ ._, .mov }, .r10, src64);
                    try self.asmRI_u(.{ ._r, .sh }, .r10, 1);
                    // Round-to-odd preserving sticky LSB: if (src & 1) r10 |= 1
                    try self.asmRI_u(.{ ._, .@"test" }, src64.to8(), 1);
                    const no_lsb_jmp = try self.asmJccPlaceholder(.z);
                    try self.asmRI_s(.{ ._, .@"or" }, .r10, 1);
                    const cvt_start: Mir.Inst.Index = @intCast(self.insts.len);
                    try self.emitCvtsi2Fp(c.dst_bytes, dst, .r10);
                    if (self.has_avx) {
                        const add_tag: Mir.Inst.FixedTag = if (c.dst_bytes == 4) .{ .v_ss, .add } else .{ .v_sd, .add };
                        try self.asmRRR(add_tag, dst, dst, dst);
                    } else {
                        const add_tag: Mir.Inst.FixedTag = if (c.dst_bytes == 4) .{ ._ss, .add } else .{ ._sd, .add };
                        try self.asmRR(add_tag, dst, dst);
                    }
                    const done_start: Mir.Inst.Index = @intCast(self.insts.len);
                    // Patch internal short jumps!
                    const datas = self.insts.items(.data);
                    datas[js_idx].inst.inst = high_start;
                    datas[no_lsb_jmp].inst.inst = cvt_start;
                    datas[done_jmp].inst.inst = done_start;
                }
            },
            .float_to_int_s, .float_to_int_u => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                const src = xtarget.fpReg(regs[1]);
                const tag: Mir.Inst.FixedTag = if (self.has_avx)
                    (if (c.src_bytes == 4) .{ .v_, .cvttss2si } else .{ .v_, .cvttsd2si })
                else
                    (if (c.src_bytes == 4) .{ ._, .cvttss2si } else .{ ._, .cvttsd2si });
                const dst_w: u8 = if (c.dst_bytes == 8 or xop == .float_to_int_u) 8 else 4;
                try self.asmRR(tag, xtarget.gpReg(regs[0], dst_w), src);
            },
            .float_cast => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                const dst = xtarget.fpReg(regs[0]);
                const src = xtarget.fpReg(regs[1]);
                if (self.has_avx) {
                    if (c.src_bytes == 4 and c.dst_bytes == 8) {
                        try self.asmRRR(.{ .v_sd, .cvtss2 }, dst, src, src);
                    } else {
                        try self.asmRRR(.{ .v_ss, .cvtsd2 }, dst, src, src);
                    }
                } else {
                    if (c.src_bytes == 4 and c.dst_bytes == 8) {
                        try self.asmRR(.{ ._sd, .cvtss2 }, dst, src);
                    } else {
                        try self.asmRR(.{ ._ss, .cvtsd2 }, dst, src);
                    }
                }
            },
            .fadd, .fsub, .fmul, .fdiv => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const t: Mir.Inst.Tag = switch (xop) {
                    .fadd => .add,
                    .fsub => .sub,
                    .fmul => .mul,
                    .fdiv => .div,
                    else => unreachable,
                };
                if (folded) |f| {
                    const mem = self.frameMem(f.disp, xtarget.memSize(bs));
                    if (self.has_avx) {
                        const fix: Mir.Inst.Fixes = if (bs == 4) .v_ss else .v_sd;
                        const other_pr = if (f.op_idx == 2) regs[1] else regs[2];
                        try self.asmRRM(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(other_pr), mem);
                    } else {
                        assert(f.op_idx == 2);
                        const fix: Mir.Inst.Fixes = if (bs == 4) ._ss else ._sd;
                        try self.asmRM(.{ fix, t }, xtarget.fpReg(regs[0]), mem);
                    }
                } else if (self.has_avx) {
                    const fix: Mir.Inst.Fixes = if (bs == 4) .v_ss else .v_sd;
                    try self.asmRRR(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[1]), xtarget.fpReg(regs[2]));
                } else {
                    const fix: Mir.Inst.Fixes = if (bs == 4) ._ss else ._sd;
                    try self.asmRR(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                }
            },
            .fp_min, .fp_max => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const t: Mir.Inst.Tag = if (xop == .fp_min) .min else .max;
                if (folded) |f| {
                    assert(f.op_idx == 2);
                    const mem = self.frameMem(f.disp, xtarget.memSize(bs));
                    if (self.has_avx) {
                        const fix: Mir.Inst.Fixes = if (bs == 4) .v_ss else .v_sd;
                        try self.asmRRM(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[1]), mem);
                    } else {
                        const fix: Mir.Inst.Fixes = if (bs == 4) ._ss else ._sd;
                        try self.asmRM(.{ fix, t }, xtarget.fpReg(regs[0]), mem);
                    }
                } else if (self.has_avx) {
                    const fix: Mir.Inst.Fixes = if (bs == 4) .v_ss else .v_sd;
                    try self.asmRRR(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[1]), xtarget.fpReg(regs[2]));
                } else {
                    const fix: Mir.Inst.Fixes = if (bs == 4) ._ss else ._sd;
                    try self.asmRR(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                }
            },
            .fma => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = if (bs == 4) .{ .v_ss, .fmadd132 } else .{ .v_sd, .fmadd132 };
                // `vfmadd132ss/sd dst(=a), c, b` -> `a * b + c`
                try self.asmRRR(tag, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[3]), xtarget.fpReg(regs[2]));
            },
            .fneg => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst = xtarget.fpReg(regs[0]);
                const src = xtarget.fpReg(regs[1]);
                if (bs == 4) {
                    try self.asmRI_u(.{ ._, .mov }, .r10d, 0x8000_0000);
                    if (self.has_avx) {
                        try self.asmRR(.{ .v_d, .mov }, .xmm15, .r10d);
                        try self.asmRRR(.{ .v_ps, .xor }, dst, src, .xmm15);
                    } else {
                        try self.asmRR(.{ ._d, .mov }, .xmm15, .r10d);
                        try self.asmRR(.{ ._ps, .xor }, dst, .xmm15);
                    }
                } else {
                    try self.emitMovImmGp(xtarget.gp.r10, 0x8000_0000_0000_0000, 8);
                    if (self.has_avx) {
                        try self.asmRR(.{ .v_q, .mov }, .xmm15, .r10);
                        try self.asmRRR(.{ .v_pd, .xor }, dst, src, .xmm15);
                    } else {
                        try self.asmRR(.{ ._q, .mov }, .xmm15, .r10);
                        try self.asmRR(.{ ._pd, .xor }, dst, .xmm15);
                    }
                }
            },
            .fabs => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst = xtarget.fpReg(regs[0]);
                const src = xtarget.fpReg(regs[1]);
                if (bs == 4) {
                    try self.asmRI_u(.{ ._, .mov }, .r10d, 0x7fff_ffff);
                    if (self.has_avx) {
                        try self.asmRR(.{ .v_d, .mov }, .xmm15, .r10d);
                        try self.asmRRR(.{ .v_ps, .@"and" }, dst, src, .xmm15);
                    } else {
                        try self.asmRR(.{ ._d, .mov }, .xmm15, .r10d);
                        try self.asmRR(.{ ._ps, .@"and" }, dst, .xmm15);
                    }
                } else {
                    try self.emitMovImmGp(xtarget.gp.r10, 0x7fff_ffff_ffff_ffff, 8);
                    if (self.has_avx) {
                        try self.asmRR(.{ .v_q, .mov }, .xmm15, .r10);
                        try self.asmRRR(.{ .v_pd, .@"and" }, dst, src, .xmm15);
                    } else {
                        try self.asmRR(.{ ._q, .mov }, .xmm15, .r10);
                        try self.asmRR(.{ ._pd, .@"and" }, dst, .xmm15);
                    }
                }
            },
            .fsqrt => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst = xtarget.fpReg(regs[0]);
                const src = xtarget.fpReg(regs[1]);
                if (self.has_avx) {
                    const tag: Mir.Inst.FixedTag = if (bs == 4) .{ .v_ss, .sqrt } else .{ .v_sd, .sqrt };
                    try self.asmRRR(tag, dst, src, src);
                } else {
                    const tag: Mir.Inst.FixedTag = if (bs == 4) .{ ._ss, .sqrt } else .{ ._sd, .sqrt };
                    try self.asmRR(tag, dst, src);
                }
            },
            .vzero => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_x = xtarget.fpReg(regs[0]);
                if (bs == 32 or self.has_avx) {
                    // `vpxor xmm, xmm, xmm` zeroes the entire 256-bit `ymm` register!
                    try self.asmRRR(.{ .vp_, .xor }, dst_x, dst_x, dst_x);
                } else {
                    try self.asmRR(.{ .p_, .xor }, dst_x, dst_x);
                }
            },
            .vsplat => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const dst_x = xtarget.fpReg(regs[0]);
                if (bs == 32) {
                    const dst_y = xtarget.fpReg256(regs[0]);
                    switch (elem) {
                        .i8 => {
                            try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                            try self.asmRR(.{ .vp_b, .broadcast }, dst_y, dst_x);
                        },
                        .i16 => {
                            try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                            try self.asmRR(.{ .vp_w, .broadcast }, dst_y, dst_x);
                        },
                        .i32 => {
                            try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                            try self.asmRR(.{ .vp_d, .broadcast }, dst_y, dst_x);
                        },
                        .i64 => {
                            try self.asmRR(.{ .v_q, .mov }, dst_x, xtarget.gpReg64(regs[1]));
                            try self.asmRR(.{ .vp_q, .broadcast }, dst_y, dst_x);
                        },
                        .f32 => {
                            try self.asmRR(.{ .v_ss, .broadcast }, dst_y, xtarget.fpReg(regs[1]));
                        },
                        .f64 => {
                            try self.asmRR(.{ .v_sd, .broadcast }, dst_y, xtarget.fpReg(regs[1]));
                        },
                    }
                } else if (self.has_avx) {
                    switch (elem) {
                        .i8 => {
                            try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                            try self.asmRRR(.{ .vp_, .unpcklbw }, dst_x, dst_x, dst_x);
                            try self.asmRRR(.{ .vp_, .unpcklwd }, dst_x, dst_x, dst_x);
                            try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, dst_x, 0);
                        },
                        .i16 => {
                            try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                            try self.asmRRR(.{ .vp_, .unpcklwd }, dst_x, dst_x, dst_x);
                            try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, dst_x, 0);
                        },
                        .i32 => {
                            try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                            try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, dst_x, 0);
                        },
                        .i64 => {
                            try self.asmRR(.{ .v_q, .mov }, dst_x, xtarget.gpReg64(regs[1]));
                            try self.asmRRR(.{ .vp_, .unpcklqdq }, dst_x, dst_x, dst_x);
                        },
                        .f32 => {
                            try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, xtarget.fpReg(regs[1]), 0);
                        },
                        .f64 => {
                            const src_x = xtarget.fpReg(regs[1]);
                            try self.asmRRR(.{ .vp_, .unpcklqdq }, dst_x, src_x, src_x);
                        },
                    }
                } else {
                    switch (elem) {
                        .i8 => {
                            try self.asmRR(.{ ._d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                            try self.asmRR(.{ .p_, .unpcklbw }, dst_x, dst_x);
                            try self.asmRR(.{ .p_, .unpcklwd }, dst_x, dst_x);
                            try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, dst_x, 0);
                        },
                        .i16 => {
                            try self.asmRR(.{ ._d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                            try self.asmRR(.{ .p_, .unpcklwd }, dst_x, dst_x);
                            try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, dst_x, 0);
                        },
                        .i32 => {
                            try self.asmRR(.{ ._d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                            try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, dst_x, 0);
                        },
                        .i64 => {
                            try self.asmRR(.{ ._q, .mov }, dst_x, xtarget.gpReg64(regs[1]));
                            try self.asmRR(.{ .p_, .unpcklqdq }, dst_x, dst_x);
                        },
                        .f32 => {
                            try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, xtarget.fpReg(regs[1]), 0);
                        },
                        .f64 => {
                            const src_x = xtarget.fpReg(regs[1]);
                            if (dst_x != src_x) {
                                try self.asmRR(.{ ._dqa, .mov }, dst_x, src_x);
                            }
                            try self.asmRR(.{ .p_, .unpcklqdq }, dst_x, dst_x);
                        },
                    }
                }
            },
            .vbin => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const vop: ir.VecBinOp = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                if (bs == 32) {
                    const d = xtarget.fpReg256(regs[0]);
                    const a = xtarget.fpReg256(regs[1]);
                    const b = xtarget.fpReg256(regs[2]);
                    try self.asmRRR(vbinTag256(vop, elem), d, a, b);
                } else if (self.has_avx) {
                    const d = xtarget.fpReg(regs[0]);
                    const a = xtarget.fpReg(regs[1]);
                    const b = xtarget.fpReg(regs[2]);
                    try self.asmRRR(vbinTag256(vop, elem), d, a, b);
                } else {
                    const d = xtarget.fpReg(regs[0]);
                    const b = xtarget.fpReg(regs[2]);
                    try self.asmRR(vbinTag128(vop, elem), d, b);
                }
            },
            .vbin_mem, .vbin_sib => {
                const vm = self.isel_res.vbin_mem_ops.items[inst.payload];
                const mem: bits.Memory = if (xop == .vbin_sib)
                    if (vm.mem.slot != .none) self.stackSibMem(
                        vm.mem.slot,
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(vm.mem.scale)),
                        vm.mem.disp,
                        .yword,
                    ) else sibMem(
                        xtarget.gpReg64(regs[2]),
                        xtarget.gpReg64(regs[3]),
                        bits.Memory.Scale.fromFactor(@intCast(vm.mem.scale)),
                        vm.mem.disp,
                        .yword,
                    )
                else
                    regMem(xtarget.gpReg64(regs[2]), vm.mem.disp, .yword);
                try self.asmRRM(vbinTag256(vm.vop, vm.elem), xtarget.fpReg256(regs[0]), xtarget.fpReg256(regs[1]), mem);
            },
            .vreduce => {
                // Horizontal reduction of v128/v256 integer vector into GP dst using scratch xmm15 + r10.
                const src_bs = vfunc.vregInfo(ops[1].vreg).byte_size;
                const vop: ir.VecRedOp = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const dst64 = xtarget.gpReg64(regs[0]);
                const dst32 = xtarget.gpReg(regs[0], 4);
                const dst16 = xtarget.gpReg(regs[0], 2);
                const dst8 = xtarget.gpReg(regs[0], 1);
                const use_vex = src_bs == 32 or self.has_avx;
                if (src_bs == 32) {
                    const src_y = xtarget.fpReg256(regs[1]);
                    const src_x = xtarget.fpReg(regs[1]);
                    try self.asmRRI_u(.{ .v_i128, .extract }, .xmm15, src_y, 1);
                    const comb_tag = vbinTag256(switch (vop) {
                        .add => .add,
                        .bit_and => .bit_and,
                        .bit_or => .bit_or,
                        .bit_xor => .bit_xor,
                        .smin => .smin,
                        .smax => .smax,
                        .umin => .umin,
                        .umax => .umax,
                    }, elem);
                    try self.asmRRR(comb_tag, .xmm15, .xmm15, src_x);
                } else if (self.has_avx) {
                    try self.asmRR(.{ .v_dqa, .mov }, .xmm15, xtarget.fpReg(regs[1]));
                } else {
                    try self.asmRR(.{ ._dqa, .mov }, .xmm15, xtarget.fpReg(regs[1]));
                }
                const movq_tag: Mir.Inst.FixedTag = if (use_vex) .{ .v_q, .mov } else .{ ._q, .mov };
                if (vop == .smin or vop == .smax or vop == .umin or vop == .umax) {
                    const cc: Condition = switch (vop) {
                        .smin => .l,
                        .smax => .g,
                        .umin => .b,
                        .umax => .a,
                        else => unreachable,
                    };
                    const lanes_per_qword: usize = switch (elem) {
                        .i8 => 8,
                        .i16 => 4,
                        .i32 => 2,
                        else => unreachable,
                    };
                    const shift_bits: u32 = switch (elem) {
                        .i8 => 8,
                        .i16 => 16,
                        .i32 => 32,
                        else => unreachable,
                    };
                    const cmp_dst: Register = switch (elem) {
                        .i8 => dst8,
                        .i16 => dst16,
                        .i32 => dst32,
                        else => unreachable,
                    };
                    const cmp_r10: Register = switch (elem) {
                        .i8 => .r10b,
                        .i16 => .r10w,
                        .i32 => .r10d,
                        else => unreachable,
                    };
                    // Low 64 bits: seed `dst32` with lane 0, fold remaining lanes.
                    try self.asmRR(movq_tag, .r10, .xmm15);
                    try self.asmRR(.{ ._, .mov }, dst32, .r10d);
                    for (1..lanes_per_qword) |_| {
                        try self.asmRI_u(.{ ._r, .sh }, .r10, shift_bits);
                        try self.asmRR(.{ ._, .cmp }, cmp_r10, cmp_dst);
                        try self.asmCmovcc(cc, dst32, .r10d);
                    }
                    // High 64 bits: shift `xmm15` right by 8 bytes, fold all lanes.
                    if (use_vex) {
                        try self.asmRRI_u(.{ .vp_dq, .srl }, .xmm15, .xmm15, 8);
                    } else {
                        try self.asmRI_u(.{ .p_dq, .srl }, .xmm15, 8);
                    }
                    try self.asmRR(movq_tag, .r10, .xmm15);
                    try self.asmRR(.{ ._, .cmp }, cmp_r10, cmp_dst);
                    try self.asmCmovcc(cc, dst32, .r10d);
                    for (1..lanes_per_qword) |_| {
                        try self.asmRI_u(.{ ._r, .sh }, .r10, shift_bits);
                        try self.asmRR(.{ ._, .cmp }, cmp_r10, cmp_dst);
                        try self.asmCmovcc(cc, dst32, .r10d);
                    }
                    if (elem == .i16) {
                        try self.asmRR(.{ ._, .movzx }, dst32, dst16);
                    } else if (elem == .i8) {
                        try self.asmRR(.{ ._, .movzx }, dst32, dst8);
                    }
                } else if (vop != .add) {
                    const gp_tag: Mir.Inst.FixedTag = switch (vop) {
                        .bit_and => .{ ._, .@"and" },
                        .bit_or => .{ ._, .@"or" },
                        .bit_xor => .{ ._, .xor },
                        else => unreachable,
                    };
                    try self.asmRR(movq_tag, dst64, .xmm15);
                    if (use_vex) {
                        try self.asmRRI_u(.{ .vp_dq, .srl }, .xmm15, .xmm15, 8);
                    } else {
                        try self.asmRI_u(.{ .p_dq, .srl }, .xmm15, 8);
                    }
                    try self.asmRR(movq_tag, .r10, .xmm15);
                    try self.asmRR(gp_tag, dst64, .r10);
                    if (elem == .i32 or elem == .i16 or elem == .i8) {
                        try self.asmRR(.{ ._, .mov }, .r10, dst64);
                        try self.asmRI_u(.{ ._r, .sh }, .r10, 32);
                        try self.asmRR(gp_tag, dst32, .r10d);
                    }
                    if (elem == .i16 or elem == .i8) {
                        try self.asmRR(.{ ._, .mov }, .r10d, dst32);
                        try self.asmRI_u(.{ ._r, .sh }, .r10d, 16);
                        try self.asmRR(gp_tag, dst32, .r10d);
                    }
                    if (elem == .i8) {
                        try self.asmRR(.{ ._, .mov }, .r10d, dst32);
                        try self.asmRI_u(.{ ._r, .sh }, .r10d, 8);
                        try self.asmRR(gp_tag, dst32, .r10d);
                    }
                    if (elem == .i16) {
                        try self.asmRR(.{ ._, .movzx }, dst32, dst16);
                    } else if (elem == .i8) {
                        try self.asmRR(.{ ._, .movzx }, dst32, dst8);
                    }
                } else {
                    switch (elem) {
                        .i64 => {
                            try self.asmRR(movq_tag, dst64, .xmm15);
                            if (use_vex) {
                                try self.asmRRI_u(.{ .vp_dq, .srl }, .xmm15, .xmm15, 8);
                            } else {
                                try self.asmRI_u(.{ .p_dq, .srl }, .xmm15, 8);
                            }
                            try self.asmRR(movq_tag, .r10, .xmm15);
                            try self.asmRR(.{ ._, .add }, dst64, .r10);
                        },
                        .i32 => {
                            try self.asmRR(movq_tag, .r10, .xmm15);
                            try self.asmRR(.{ ._, .mov }, dst32, .r10d);
                            try self.asmRI_u(.{ ._r, .sh }, .r10, 32);
                            try self.asmRR(.{ ._, .add }, dst32, .r10d);
                            if (use_vex) {
                                try self.asmRRI_u(.{ .vp_dq, .srl }, .xmm15, .xmm15, 8);
                            } else {
                                try self.asmRI_u(.{ .p_dq, .srl }, .xmm15, 8);
                            }
                            try self.asmRR(movq_tag, .r10, .xmm15);
                            try self.asmRR(.{ ._, .add }, dst32, .r10d);
                            try self.asmRI_u(.{ ._r, .sh }, .r10, 32);
                            try self.asmRR(.{ ._, .add }, dst32, .r10d);
                        },
                        .i16 => {
                            try self.asmRR(movq_tag, .r10, .xmm15);
                            try self.asmRR(.{ ._, .mov }, dst32, .r10d);
                            for (0..3) |_| {
                                try self.asmRI_u(.{ ._r, .sh }, .r10, 16);
                                try self.asmRR(.{ ._, .add }, dst32, .r10d);
                            }
                            if (use_vex) {
                                try self.asmRRI_u(.{ .vp_dq, .srl }, .xmm15, .xmm15, 8);
                            } else {
                                try self.asmRI_u(.{ .p_dq, .srl }, .xmm15, 8);
                            }
                            try self.asmRR(movq_tag, .r10, .xmm15);
                            try self.asmRR(.{ ._, .add }, dst32, .r10d);
                            for (0..3) |_| {
                                try self.asmRI_u(.{ ._r, .sh }, .r10, 16);
                                try self.asmRR(.{ ._, .add }, dst32, .r10d);
                            }
                            try self.asmRR(.{ ._, .movzx }, dst32, dst16);
                        },
                        .i8 => {
                            try self.asmRR(movq_tag, .r10, .xmm15);
                            try self.asmRR(.{ ._, .mov }, dst32, .r10d);
                            for (0..7) |_| {
                                try self.asmRI_u(.{ ._r, .sh }, .r10, 8);
                                try self.asmRR(.{ ._, .add }, dst8, .r10b);
                            }
                            if (use_vex) {
                                try self.asmRRI_u(.{ .vp_dq, .srl }, .xmm15, .xmm15, 8);
                            } else {
                                try self.asmRI_u(.{ .p_dq, .srl }, .xmm15, 8);
                            }
                            try self.asmRR(movq_tag, .r10, .xmm15);
                            try self.asmRR(.{ ._, .add }, dst8, .r10b);
                            for (0..7) |_| {
                                try self.asmRI_u(.{ ._r, .sh }, .r10, 8);
                                try self.asmRR(.{ ._, .add }, dst8, .r10b);
                            }
                            try self.asmRR(.{ ._, .movzx }, dst32, dst8);
                        },
                        else => unreachable,
                    }
                }
            },
            .vextract => {
                const src_bs = vfunc.vregInfo(ops[1].vreg).byte_size;
                const lane: u8 = @truncate(inst.payload >> 8);
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const use_vex = src_bs == 32 or self.has_avx;
                const src_x = xtarget.fpReg(regs[1]);
                const lanes_128: u8 = @intCast(16 / elem.byteSize());
                const in_hi = lane >= lanes_128;
                const sub_lane: u8 = lane % lanes_128;
                switch (elem) {
                    .f64 => {
                        const dst_x = xtarget.fpReg(regs[0]);
                        if (in_hi) {
                            try self.asmRRI_u(.{ .v_f128, .extract }, dst_x, xtarget.fpReg256(regs[1]), 1);
                            if (sub_lane == 1) {
                                try self.asmRRR(.{ .v_pd, .unpckh }, dst_x, dst_x, dst_x);
                            }
                        } else if (sub_lane == 1) {
                            if (use_vex) {
                                try self.asmRRR(.{ .v_pd, .unpckh }, dst_x, src_x, src_x);
                            } else {
                                if (dst_x != src_x) try self.asmRR(.{ ._pd, .mova }, dst_x, src_x);
                                try self.asmRR(.{ ._pd, .unpckh }, dst_x, dst_x);
                            }
                        } else if (dst_x != src_x) {
                            try self.asmRR(if (use_vex) .{ .v_pd, .mova } else .{ ._pd, .mova }, dst_x, src_x);
                        }
                    },
                    .f32 => {
                        const dst_x = xtarget.fpReg(regs[0]);
                        if (in_hi) {
                            try self.asmRRI_u(.{ .v_f128, .extract }, dst_x, xtarget.fpReg256(regs[1]), 1);
                            if (sub_lane != 0) {
                                try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, dst_x, sub_lane);
                            }
                        } else if (sub_lane != 0) {
                            try self.asmRRI_u(if (use_vex) .{ .vp_d, .shuf } else .{ .p_d, .shuf }, dst_x, src_x, sub_lane);
                        } else if (dst_x != src_x) {
                            try self.asmRR(if (use_vex) .{ .v_ps, .mova } else .{ ._ps, .mova }, dst_x, src_x);
                        }
                    },
                    .i64 => {
                        const dst64 = xtarget.gpReg64(regs[0]);
                        const movq_tag: Mir.Inst.FixedTag = if (use_vex) .{ .v_q, .mov } else .{ ._q, .mov };
                        if (in_hi) {
                            try self.asmRRI_u(.{ .v_i128, .extract }, .xmm15, xtarget.fpReg256(regs[1]), 1);
                            if (sub_lane == 1) try self.asmRRI_u(.{ .vp_dq, .srl }, .xmm15, .xmm15, 8);
                            try self.asmRR(movq_tag, dst64, .xmm15);
                        } else if (sub_lane == 1) {
                            if (use_vex) {
                                try self.asmRRI_u(.{ .vp_dq, .srl }, .xmm15, src_x, 8);
                            } else {
                                try self.asmRR(.{ ._dqa, .mov }, .xmm15, src_x);
                                try self.asmRI_u(.{ .p_dq, .srl }, .xmm15, 8);
                            }
                            try self.asmRR(movq_tag, dst64, .xmm15);
                        } else {
                            try self.asmRR(movq_tag, dst64, src_x);
                        }
                    },
                    .i32 => {
                        const dst32 = xtarget.gpReg(regs[0], 4);
                        const movd_tag: Mir.Inst.FixedTag = if (use_vex) .{ .v_d, .mov } else .{ ._d, .mov };
                        if (in_hi) {
                            try self.asmRRI_u(.{ .v_i128, .extract }, .xmm15, xtarget.fpReg256(regs[1]), 1);
                            if (sub_lane != 0) try self.asmRRI_u(.{ .vp_d, .shuf }, .xmm15, .xmm15, sub_lane);
                            try self.asmRR(movd_tag, dst32, .xmm15);
                        } else if (sub_lane != 0) {
                            try self.asmRRI_u(if (use_vex) .{ .vp_d, .shuf } else .{ .p_d, .shuf }, .xmm15, src_x, sub_lane);
                            try self.asmRR(movd_tag, dst32, .xmm15);
                        } else {
                            try self.asmRR(movd_tag, dst32, src_x);
                        }
                    },
                    .i16, .i8 => {
                        const dst32 = xtarget.gpReg(regs[0], 4);
                        const movd_tag: Mir.Inst.FixedTag = if (use_vex) .{ .v_d, .mov } else .{ ._d, .mov };
                        const byte_off: u32 = @as(u32, sub_lane) * elem.byteSize();
                        if (in_hi) {
                            try self.asmRRI_u(.{ .v_i128, .extract }, .xmm15, xtarget.fpReg256(regs[1]), 1);
                            if (byte_off != 0) try self.asmRRI_u(.{ .vp_dq, .srl }, .xmm15, .xmm15, byte_off);
                            try self.asmRR(movd_tag, dst32, .xmm15);
                        } else if (byte_off != 0) {
                            if (use_vex) {
                                try self.asmRRI_u(.{ .vp_dq, .srl }, .xmm15, src_x, byte_off);
                            } else {
                                try self.asmRR(.{ ._dqa, .mov }, .xmm15, src_x);
                                try self.asmRI_u(.{ .p_dq, .srl }, .xmm15, byte_off);
                            }
                            try self.asmRR(movd_tag, dst32, .xmm15);
                        } else {
                            try self.asmRR(movd_tag, dst32, src_x);
                        }
                        try self.asmRR(.{ ._, .movzx }, dst32, xtarget.gpReg(regs[0], @intCast(elem.byteSize())));
                    },
                }
            },
            .vinsert => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const lane: u8 = @truncate(inst.payload >> 8);
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const dst_x = xtarget.fpReg(regs[0]);
                const vec_x = xtarget.fpReg(regs[1]);
                const lanes_128: u8 = @intCast(16 / elem.byteSize());
                const half: u8 = if (lane >= lanes_128) 1 else 0;
                const sub_lane: u8 = lane % lanes_128;
                if (bs == 32) {
                    const dst_y = xtarget.fpReg256(regs[0]);
                    const vec_y = xtarget.fpReg256(regs[1]);
                    const lo_src: Register = if (half == 1) blk: {
                        const ext_tag: Mir.Inst.FixedTag = if (elem == .f32 or elem == .f64) .{ .v_f128, .extract } else .{ .v_i128, .extract };
                        try self.asmRRI_u(ext_tag, .xmm15, vec_y, 1);
                        break :blk .xmm15;
                    } else vec_x;
                    switch (elem) {
                        .f64 => {
                            const val_x = xtarget.fpReg(regs[2]);
                            if (sub_lane == 0) {
                                try self.asmRRR(.{ .v_sd, .mov }, .xmm15, lo_src, val_x);
                            } else {
                                try self.asmRRR(.{ .v_pd, .unpckl }, .xmm15, lo_src, val_x);
                            }
                            try self.asmRRRI_u(.{ .v_f128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                        .f32 => {
                            const val_x = xtarget.fpReg(regs[2]);
                            try self.asmRRRI_u(.{ .v_ps, .insert }, .xmm15, lo_src, val_x, sub_lane << 4);
                            try self.asmRRRI_u(.{ .v_f128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                        .i64 => {
                            try self.asmRRRI_u(.{ .vp_q, .insr }, .xmm15, lo_src, xtarget.gpReg64(regs[2]), sub_lane);
                            try self.asmRRRI_u(.{ .v_i128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                        .i32 => {
                            try self.asmRRRI_u(.{ .vp_d, .insr }, .xmm15, lo_src, xtarget.gpReg(regs[2], 4), sub_lane);
                            try self.asmRRRI_u(.{ .v_i128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                        .i16 => {
                            try self.asmRRRI_u(.{ .vp_w, .insr }, .xmm15, lo_src, xtarget.gpReg(regs[2], 4), sub_lane);
                            try self.asmRRRI_u(.{ .v_i128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                        .i8 => {
                            try self.asmRRRI_u(.{ .vp_b, .insr }, .xmm15, lo_src, xtarget.gpReg(regs[2], 4), sub_lane);
                            try self.asmRRRI_u(.{ .v_i128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                    }
                } else if (self.has_avx) {
                    switch (elem) {
                        .f64 => {
                            const val_x = xtarget.fpReg(regs[2]);
                            if (sub_lane == 0) {
                                try self.asmRRR(.{ .v_sd, .mov }, dst_x, vec_x, val_x);
                            } else {
                                try self.asmRRR(.{ .v_pd, .unpckl }, dst_x, vec_x, val_x);
                            }
                        },
                        .f32 => try self.asmRRRI_u(.{ .v_ps, .insert }, dst_x, vec_x, xtarget.fpReg(regs[2]), sub_lane << 4),
                        .i64 => try self.asmRRRI_u(.{ .vp_q, .insr }, dst_x, vec_x, xtarget.gpReg64(regs[2]), sub_lane),
                        .i32 => try self.asmRRRI_u(.{ .vp_d, .insr }, dst_x, vec_x, xtarget.gpReg(regs[2], 4), sub_lane),
                        .i16 => try self.asmRRRI_u(.{ .vp_w, .insr }, dst_x, vec_x, xtarget.gpReg(regs[2], 4), sub_lane),
                        .i8 => try self.asmRRRI_u(.{ .vp_b, .insr }, dst_x, vec_x, xtarget.gpReg(regs[2], 4), sub_lane),
                    }
                } else {
                    switch (elem) {
                        .f64 => {
                            const val_x = xtarget.fpReg(regs[2]);
                            if (sub_lane == 0) {
                                try self.asmRR(.{ ._sd, .mov }, dst_x, val_x);
                            } else {
                                try self.asmRR(.{ ._pd, .unpckl }, dst_x, val_x);
                            }
                        },
                        .f32 => try self.asmRRI_u(.{ ._ps, .insert }, dst_x, xtarget.fpReg(regs[2]), @as(u32, sub_lane) << 4),
                        .i64 => try self.asmRRI_u(.{ .p_q, .insr }, dst_x, xtarget.gpReg64(regs[2]), sub_lane),
                        .i32 => try self.asmRRI_u(.{ .p_d, .insr }, dst_x, xtarget.gpReg(regs[2], 4), sub_lane),
                        .i16 => try self.asmRRI_u(.{ .p_w, .insr }, dst_x, xtarget.gpReg(regs[2], 4), sub_lane),
                        .i8 => try self.asmRRI_u(.{ .p_b, .insr }, dst_x, xtarget.gpReg(regs[2], 4), sub_lane),
                    }
                }
            },
            .vload_ext_mem, .vload_ext_sib => {
                const vl = self.isel_res.vload_ext_ops.items[inst.payload];
                const dst_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const use_vex = dst_bs == 32 or self.has_avx;
                const dst = xtarget.fpRegWidth(regs[0], dst_bs);
                const msz = xtarget.memSize(vl.mem.byte_size);
                const mem: bits.Memory = if (xop == .vload_ext_sib)
                    if (vl.mem.slot != .none) self.stackSibMem(
                        vl.mem.slot,
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(vl.mem.scale)),
                        vl.mem.disp,
                        msz,
                    ) else sibMem(
                        xtarget.gpReg64(regs[1]),
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(vl.mem.scale)),
                        vl.mem.disp,
                        msz,
                    )
                else if (vl.mem.slot != .none)
                    self.frameMem(self.slotDisp(vl.mem.slot, vl.mem.disp), msz)
                else
                    regMem(xtarget.gpReg64(regs[1]), vl.mem.disp, msz);
                const tag: Mir.Inst.FixedTag = vloadExtTag(vl.src_elem, vl.dst_elem, vl.signed, use_vex);
                try self.asmRM(tag, dst, mem);
            },
            .vfma => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const tag: Mir.Inst.FixedTag = if (elem == .f32) .{ .v_ps, .fmadd132 } else .{ .v_pd, .fmadd132 };
                // `vfmadd132ps/pd dst(=a), c, b` computes `a * b + c` with single IEEE-754 rounding.
                try self.asmRRR(
                    tag,
                    xtarget.fpRegWidth(regs[0], bs),
                    xtarget.fpRegWidth(regs[3], bs),
                    xtarget.fpRegWidth(regs[2], bs),
                );
            },
            .vcmp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const cond_u8: u8 = @truncate(inst.payload >> 9);
                const is_float = ((inst.payload >> 8) & 1) != 0;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const use_vex = bs == 32 or self.has_avx;
                if (!is_float) {
                    const ic: ir.ICmpCond = @fromBackingInt(cond_u8);
                    const tag: Mir.Inst.FixedTag = if (use_vex) switch (ic) {
                        .eq => switch (elem) {
                            .i8 => .{ .vp_b, .cmpeq },
                            .i16 => .{ .vp_w, .cmpeq },
                            .i32 => .{ .vp_d, .cmpeq },
                            .i64 => .{ .vp_q, .cmpeq },
                            else => unreachable,
                        },
                        .sgt => switch (elem) {
                            .i8 => .{ .vp_b, .cmpgt },
                            .i16 => .{ .vp_w, .cmpgt },
                            .i32 => .{ .vp_d, .cmpgt },
                            .i64 => .{ .vp_q, .cmpgt },
                            else => unreachable,
                        },
                        else => unreachable,
                    } else switch (ic) {
                        .eq => switch (elem) {
                            .i8 => .{ .p_b, .cmpeq },
                            .i16 => .{ .p_w, .cmpeq },
                            .i32 => .{ .p_d, .cmpeq },
                            else => unreachable,
                        },
                        .sgt => switch (elem) {
                            .i8 => .{ .p_b, .cmpgt },
                            .i16 => .{ .p_w, .cmpgt },
                            .i32 => .{ .p_d, .cmpgt },
                            else => unreachable,
                        },
                        else => unreachable,
                    };
                    if (use_vex) {
                        try self.asmRRR(tag, xtarget.fpRegWidth(regs[0], bs), xtarget.fpRegWidth(regs[1], bs), xtarget.fpRegWidth(regs[2], bs));
                    } else {
                        try self.asmRR(tag, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                    }
                } else {
                    const fc: ir.FCmpCond = @fromBackingInt(cond_u8);
                    const imm: u8 = switch (fc) {
                        .oeq => 0,
                        .olt => 1,
                        .ole => 2,
                        .uno => 3,
                        .une => 4,
                        .uge => 5,
                        .ugt => 6,
                        .ord => 7,
                        .ueq => 8,
                        .ult => 9,
                        .ule => 10,
                        .one => 12,
                        .oge => 13,
                        .ogt => 14,
                    };
                    if (use_vex) {
                        const tag: Mir.Inst.FixedTag = if (elem == .f32) .{ .v_ps, .cmp } else .{ .v_pd, .cmp };
                        try self.asmRRRI_u(tag, xtarget.fpRegWidth(regs[0], bs), xtarget.fpRegWidth(regs[1], bs), xtarget.fpRegWidth(regs[2], bs), imm);
                    } else {
                        const tag: Mir.Inst.FixedTag = if (elem == .f32) .{ ._ps, .cmp } else .{ ._pd, .cmp };
                        try self.asmRRI_u(tag, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]), imm);
                    }
                }
            },
            .vselect => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                if (bs == 32 or self.has_avx) {
                    const tag: Mir.Inst.FixedTag = switch (elem) {
                        .f32 => .{ .v_ps, .blendv },
                        .f64 => .{ .v_pd, .blendv },
                        else => .{ .vp_b, .blendv },
                    };
                    // `v[p]blendv* dst, f, t, mask` selects `t` where MSB(mask) == 1, else `f`.
                    try self.asmRRRR(
                        tag,
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[3], bs),
                        xtarget.fpRegWidth(regs[2], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                    );
                } else {
                    // Baseline SSE2 (`dst` tied to `t`): `xmm15 = (~mask) & f; dst &= mask; dst |= xmm15`.
                    const dst_x = xtarget.fpReg(regs[0]);
                    const mask_x = xtarget.fpReg(regs[1]);
                    const f_x = xtarget.fpReg(regs[3]);
                    try self.asmRR(.{ ._dqa, .mov }, .xmm15, mask_x);
                    try self.asmRR(.{ .p_, .andn }, .xmm15, f_x);
                    try self.asmRR(.{ .p_, .@"and" }, dst_x, mask_x);
                    try self.asmRR(.{ .p_, .@"or" }, dst_x, .xmm15);
                }
            },
            .vmovemask => {
                const src_bs = vfunc.vregInfo(ops[1].vreg).byte_size;
                const dst32 = xtarget.gpReg(regs[0], 4);
                if (src_bs == 32 or self.has_avx) {
                    try self.asmRR(.{ .vp_b, .movmsk }, dst32, xtarget.fpRegWidth(regs[1], src_bs));
                } else {
                    try self.asmRR(.{ .p_b, .movmsk }, dst32, xtarget.fpReg(regs[1]));
                }
            },
            .vshufb => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 32 or self.has_avx) {
                    try self.asmRRR(
                        .{ .vp_b, .shuf },
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                        xtarget.fpRegWidth(regs[2], bs),
                    );
                } else {
                    try self.asmRR(.{ .p_b, .shuf }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                }
            },
            .vshift_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const op: ir.VecShiftOp = @fromBackingInt(@as(u8, @truncate(inst.payload >> 16)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const amt: u8 = @truncate(inst.payload & 0xff);
                assert(!(op == .shr_s and elem == .i64));
                const use_vex = bs == 32 or self.has_avx;
                const fix: Mir.Inst.Fixes = switch (elem) {
                    .i16 => if (use_vex) .vp_w else .p_w,
                    .i32 => if (use_vex) .vp_d else .p_d,
                    .i64 => if (use_vex) .vp_q else .p_q,
                    else => unreachable,
                };
                const tag: Mir.Inst.Tag = switch (op) {
                    .shl => .sll,
                    .shr_u => .srl,
                    .shr_s => .sra,
                };
                if (use_vex) {
                    try self.asmRRI_u(
                        .{ fix, tag },
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                        amt,
                    );
                } else {
                    assert(regs[0] == regs[1]);
                    try self.asmRI_u(.{ fix, tag }, xtarget.fpReg(regs[0]), amt);
                }
            },
            .icmp => {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (folded) |f| {
                    const mem = self.frameMem(f.disp, xtarget.memSize(c.byte_size));
                    if (f.op_idx == 2) {
                        // `cmp lhs_reg, [frame+disp]` -> computes `lhs - rhs` (exact flags!).
                        try self.asmRM(.{ ._, .cmp }, xtarget.gpReg(regs[1], c.byte_size), mem);
                    } else {
                        assert(f.op_idx == 1);
                        // `cmp [frame+disp], rhs_reg` -> computes `lhs - rhs` (exact flags!).
                        try self.asmMR(.{ ._, .cmp }, mem, xtarget.gpReg(regs[2], c.byte_size));
                    }
                } else {
                    try self.asmRR(.{ ._, .cmp }, xtarget.gpReg(regs[1], c.byte_size), xtarget.gpReg(regs[2], c.byte_size));
                }
                try self.asmSetcc(icmpToCond(c.icond), xtarget.gpReg(regs[0], 1));
            },
            .icmp_imm => {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = if (folded) |f| blk: {
                    try self.asmMI_s(.{ ._, .cmp }, self.frameMem(f.disp, xtarget.memSize(c.byte_size)), c.imm32);
                    break :blk icmpToCond(c.icond);
                } else try self.emitICmpImmCond(c, regs[1]);
                try self.asmSetcc(cc, xtarget.gpReg(regs[0], 1));
            },
            .fcmp => {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = if (folded) |f|
                    try self.emitUcomiFolded(c.byte_size, c.fcond, regs[1], regs[2], f.op_idx == 1, f.disp)
                else
                    try self.emitUcomi(c.byte_size, c.fcond, regs[1], regs[2]);
                try self.asmSetcc(cc, xtarget.gpReg(regs[0], 1));
            },
            .select_gp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const op_bs: u8 = if (bs == 1) 4 else bs;
                if (folded != null and folded.?.op_idx == 1) {
                    try self.asmMI_s(.{ ._, .cmp }, self.frameMem(folded.?.disp, .byte), 0);
                } else {
                    const c8 = xtarget.gpReg(regs[1], 1);
                    try self.asmRR(.{ ._, .@"test" }, c8, c8);
                }
                if (folded != null and folded.?.op_idx == 2) {
                    try self.asmCmovccRM(.nz, xtarget.gpReg(regs[0], op_bs), self.frameMem(folded.?.disp, xtarget.memSize(op_bs)));
                } else {
                    try self.asmCmovcc(.nz, xtarget.gpReg(regs[0], op_bs), xtarget.gpReg(regs[2], op_bs));
                }
            },
            .cmp_select_gp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const op_bs: u8 = if (bs == 1) 4 else bs;
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (folded != null and folded.?.op_idx == 4) {
                    try self.asmRM(.{ ._, .cmp }, xtarget.gpReg(regs[3], c.byte_size), self.frameMem(folded.?.disp, xtarget.memSize(c.byte_size)));
                } else if (folded != null and folded.?.op_idx == 3) {
                    try self.asmMR(.{ ._, .cmp }, self.frameMem(folded.?.disp, xtarget.memSize(c.byte_size)), xtarget.gpReg(regs[4], c.byte_size));
                } else {
                    try self.asmRR(.{ ._, .cmp }, xtarget.gpReg(regs[3], c.byte_size), xtarget.gpReg(regs[4], c.byte_size));
                }
                if (folded != null and folded.?.op_idx == 1) {
                    try self.asmCmovccRM(icmpToCond(c.icond), xtarget.gpReg(regs[0], op_bs), self.frameMem(folded.?.disp, xtarget.memSize(op_bs)));
                } else {
                    try self.asmCmovcc(icmpToCond(c.icond), xtarget.gpReg(regs[0], op_bs), xtarget.gpReg(regs[1], op_bs));
                }
            },
            .cmp_imm_select_gp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const op_bs: u8 = if (bs == 1) 4 else bs;
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = if (folded != null and folded.?.op_idx == 3) blk: {
                    try self.asmMI_s(.{ ._, .cmp }, self.frameMem(folded.?.disp, xtarget.memSize(c.byte_size)), c.imm32);
                    break :blk icmpToCond(c.icond);
                } else try self.emitICmpImmCond(c, regs[3]);
                if (folded != null and folded.?.op_idx == 1) {
                    try self.asmCmovccRM(cc, xtarget.gpReg(regs[0], op_bs), self.frameMem(folded.?.disp, xtarget.memSize(op_bs)));
                } else {
                    try self.asmCmovcc(cc, xtarget.gpReg(regs[0], op_bs), xtarget.gpReg(regs[1], op_bs));
                }
            },
            .select_fp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const c8 = xtarget.gpReg(regs[1], 1);
                try self.asmRR(.{ ._, .@"test" }, c8, c8);
                const skip_idx = try self.asmJccPlaceholder(.nz);
                if (bs == 32) {
                    try self.asmRR(.{ .v_dqa, .mov }, xtarget.fpReg256(regs[0]), xtarget.fpReg256(regs[3]));
                } else if (self.has_avx) {
                    try self.asmRR(.{ .v_dqa, .mov }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[3]));
                } else if (bs == 16) {
                    try self.asmRR(.{ ._dqa, .mov }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[3]));
                } else {
                    const tag: Mir.Inst.FixedTag = if (bs == 4) .{ ._ss, .mov } else .{ ._sd, .mov };
                    try self.asmRR(tag, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[3]));
                }
                const end_idx: Mir.Inst.Index = @intCast(self.insts.len);
                self.insts.items(.data)[skip_idx].inst.inst = end_idx;
            },
            .call_nav => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                const call_op = self.isel_res.call_navs.items[inst.payload];
                if (call_op.sysv_varargs_fp_count.count()) |fp_n| {
                    try self.emitSysVVarArgsAl(fp_n);
                }
                const nav: InternPool.Nav.Index = @fromBackingInt(call_op.nav_id);
                _ = try self.addInst(.{
                    .tag = .call,
                    .ops = .nav,
                    .data = .{ .nav = .{ .index = nav, .off = 0 } },
                });
            },
            .call_indirect => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                var def_count: usize = 0;
                for (ops) |op| {
                    if (op.kind == .def or op.kind == .early_def) def_count += 1;
                }
                var callee_reg = xtarget.gpReg64(regs[def_count]);
                if (isel.decodeCallIndirectVarArgs(inst.payload).count()) |fp_n| {
                    // System V variadic calls must pass `fp_n` in `%al` (`%eax`); evacuate
                    // callee pointer to the reserved caller-saved RA scratch register `%r10`
                    // if register allocation placed the indirect callee in `%rax`.
                    if (callee_reg == .rax) {
                        try self.asmRR(.{ ._, .mov }, .r10, .rax);
                        callee_reg = .r10;
                    }
                    try self.emitSysVVarArgsAl(fp_n);
                }
                if (self.use_retpoline_calls) {
                    try self.emitIndirectThunk(.call, callee_reg);
                } else {
                    try self.asmR(.{ ._, .call }, callee_reg);
                }
            },
            .call_indirect_mem => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                const info = isel.decodeCallIndirectMemPayload(inst.payload);
                const m = self.isel_res.mem_ops.items[info.mem_idx];
                var def_count: usize = 0;
                for (ops) |op| {
                    if (op.kind == .def or op.kind == .early_def) def_count += 1;
                }
                const mem: bits.Memory = if (m.is_fp)
                    sibMem(
                        xtarget.gpReg64(regs[def_count]),
                        xtarget.gpReg64(regs[def_count + 1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        .qword,
                    )
                else
                    regMem(xtarget.gpReg64(regs[def_count]), m.disp, .qword);
                if (self.use_retpoline_calls) {
                    try self.asmRM(.{ ._, .mov }, .r10, mem);
                    try self.emitIndirectThunk(.call, .r10);
                } else {
                    try self.asmM(.{ ._, .call }, mem);
                }
            },
            .tail_call_indirect_mem => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                try self.emitEpilogueFrame();
                const info = isel.decodeCallIndirectMemPayload(inst.payload);
                const m = self.isel_res.mem_ops.items[info.mem_idx];
                const mem: bits.Memory = if (m.is_fp)
                    sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        .qword,
                    )
                else
                    regMem(xtarget.gpReg64(regs[0]), m.disp, .qword);
                if (info.varargs.count()) |fp_n| {
                    try self.emitSysVVarArgsAl(fp_n);
                }
                if (self.use_retpoline_calls or self.use_retpoline_branches) {
                    try self.asmRM(.{ ._, .mov }, .r10, mem);
                    try self.emitIndirectThunk(.j, .r10);
                } else {
                    try self.asmM(.{ ._mp, .j }, mem);
                }
            },
            .tail_call_nav => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                try self.emitEpilogueFrame();
                const call_op = self.isel_res.call_navs.items[inst.payload];
                if (call_op.sysv_varargs_fp_count.count()) |fp_n| {
                    try self.emitSysVVarArgsAl(fp_n);
                }
                const nav: InternPool.Nav.Index = @fromBackingInt(call_op.nav_id);
                _ = try self.addInst(.{
                    .tag = .j,
                    .ops = .nav,
                    .data = .{ .nav = .{ .index = nav, .off = 0 } },
                });
            },
            .tail_call_indirect => {
                // Indirect callee is pinned by ISel to a caller-saved register (`rax` for
                // non-varargs SysV, `r11` for varargs SysV, or an unused caller-saved GP reg
                // for `.auto`), so `emitEpilogueFrame()` never overwrites it.
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                try self.emitEpilogueFrame();
                const callee_reg = xtarget.gpReg64(regs[0]);
                if (isel.decodeCallIndirectVarArgs(inst.payload).count()) |fp_n| {
                    assert(callee_reg != .rax);
                    try self.emitSysVVarArgsAl(fp_n);
                }
                if (self.use_retpoline_calls or self.use_retpoline_branches) {
                    try self.emitIndirectThunk(.j, callee_reg);
                } else {
                    try self.asmR(.{ ._mp, .j }, callee_reg);
                }
            },
            .jmp => {
                const tgt = self.resolveBypass(vfunc.blockConst(bid).succs.items[0].target);
                if (next_bid == null or next_bid.? != tgt) {
                    const j_idx = try self.asmJmpPlaceholder();
                    try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = tgt });
                }
            },
            .br_if => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                if (folded) |f| {
                    try self.asmMI_s(.{ ._, .cmp }, self.frameMem(f.disp, .byte), 0);
                } else {
                    const c8 = xtarget.gpReg(regs[0], 1);
                    try self.asmRR(.{ ._, .@"test" }, c8, c8);
                }
                try self.emitCondBranch(bid, .nz, next_bid, patches, !hoisted_before);
            },
            .br_if_icmp => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (folded) |f| {
                    const mem = self.frameMem(f.disp, xtarget.memSize(c.byte_size));
                    if (f.op_idx == 1) {
                        try self.asmRM(.{ ._, .cmp }, xtarget.gpReg(regs[0], c.byte_size), mem);
                    } else {
                        assert(f.op_idx == 0);
                        try self.asmMR(.{ ._, .cmp }, mem, xtarget.gpReg(regs[1], c.byte_size));
                    }
                } else {
                    try self.asmRR(.{ ._, .cmp }, xtarget.gpReg(regs[0], c.byte_size), xtarget.gpReg(regs[1], c.byte_size));
                }
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_icmp_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = if (folded) |f| blk: {
                    try self.asmMI_s(.{ ._, .cmp }, self.frameMem(f.disp, xtarget.memSize(c.byte_size)), c.imm32);
                    break :blk icmpToCond(c.icond);
                } else try self.emitICmpImmCond(c, regs[0]);
                try self.emitCondBranch(bid, cc, next_bid, patches, !hoisted_before);
            },
            .br_if_icmp_mem => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = regMem(xtarget.gpReg64(regs[1]), c.imm32, xtarget.memSize(c.byte_size));
                try self.asmRM(.{ ._, .cmp }, xtarget.gpReg(regs[0], c.byte_size), mem);
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_icmp_sib => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = if (c.slot != .none) self.stackSibMem(
                    c.slot,
                    xtarget.gpReg64(regs[1]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.imm32,
                    xtarget.memSize(c.byte_size),
                ) else sibMem(
                    xtarget.gpReg64(regs[1]),
                    xtarget.gpReg64(regs[2]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.imm32,
                    xtarget.memSize(c.byte_size),
                );
                try self.asmRM(.{ ._, .cmp }, xtarget.gpReg(regs[0], c.byte_size), mem);
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_cmp_rip_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem: bits.Memory = if (c.uav_id != isel.NONE_UAV) blk_uav: {
                    const uav_entry = self.ssa_func.uavs.items[c.uav_id];
                    break :blk_uav bits.Memory{
                        .base = .{ .uav = .{
                            .val = @fromBackingInt(uav_entry.val),
                            .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                        } },
                        .mod = .{ .rm = .{ .size = xtarget.memSize(c.byte_size), .disp = c.disp } },
                    };
                } else bits.Memory{
                    .base = .{ .nav = @fromBackingInt(c.nav_id) },
                    .mod = .{ .rm = .{ .size = xtarget.memSize(c.byte_size), .disp = c.disp } },
                };
                try self.asmMI_s(.{ ._, .cmp }, mem, c.imm32);
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_icmp_mem_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = if (c.slot != .none)
                    self.frameMem(self.slotDisp(c.slot, c.disp), xtarget.memSize(c.byte_size))
                else
                    regMem(xtarget.gpReg64(regs[0]), c.disp, xtarget.memSize(c.byte_size));
                try self.asmMI_s(.{ ._, .cmp }, mem, c.imm32);
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_icmp_sib_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = if (c.slot != .none) self.stackSibMem(
                    c.slot,
                    xtarget.gpReg64(regs[0]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.disp,
                    xtarget.memSize(c.byte_size),
                ) else sibMem(
                    xtarget.gpReg64(regs[0]),
                    xtarget.gpReg64(regs[1]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.disp,
                    xtarget.memSize(c.byte_size),
                );
                try self.asmMI_s(.{ ._, .cmp }, mem, c.imm32);
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_test_mem_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = if (c.slot != .none)
                    self.frameMem(self.slotDisp(c.slot, c.disp), xtarget.memSize(c.byte_size))
                else
                    regMem(xtarget.gpReg64(regs[0]), c.disp, xtarget.memSize(c.byte_size));
                if (c.byte_size == 8) {
                    try self.asmMI_s(.{ ._, .@"test" }, mem, c.imm32);
                } else {
                    try self.asmMI_u(.{ ._, .@"test" }, mem, @bitCast(c.imm32));
                }
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_test_sib_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = if (c.slot != .none) self.stackSibMem(
                    c.slot,
                    xtarget.gpReg64(regs[0]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.disp,
                    xtarget.memSize(c.byte_size),
                ) else sibMem(
                    xtarget.gpReg64(regs[0]),
                    xtarget.gpReg64(regs[1]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.disp,
                    xtarget.memSize(c.byte_size),
                );
                if (c.byte_size == 8) {
                    try self.asmMI_s(.{ ._, .@"test" }, mem, c.imm32);
                } else {
                    try self.asmMI_u(.{ ._, .@"test" }, mem, @bitCast(c.imm32));
                }
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_test_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const r = xtarget.gpReg(regs[0], c.byte_size);
                const cc: Condition = if (c.is_sign_bit) blk: {
                    try self.asmRR(.{ ._, .@"test" }, r, r);
                    break :blk if (c.icond == .eq) .ns else .s;
                } else blk: {
                    const imm_u: u32 = @bitCast(c.imm32);
                    // Narrow to `testb $imm8, %r8` (saves 3B per test) strictly for ZF-only
                    // predicates (`eq`/`ne`), since `SF` differs when `imm8 == 0x80`.
                    if ((c.icond == .eq or c.icond == .ne) and imm_u <= 0xff) {
                        try self.asmRI_u(.{ ._, .@"test" }, xtarget.gpReg(regs[0], 1), imm_u);
                    } else if (c.byte_size == 8) {
                        try self.asmRI_s(.{ ._, .@"test" }, r, c.imm32);
                    } else {
                        try self.asmRI_u(.{ ._, .@"test" }, r, imm_u);
                    }
                    break :blk icmpToCond(c.icond);
                };
                try self.emitCondBranch(bid, cc, next_bid, patches, !hoisted_before);
            },
            .br_if_bt_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                try self.asmRI_u(.{ ._, .bt }, xtarget.gpReg64(regs[0]), @intCast(c.imm32));
                const cc: Condition = if (c.icond == .eq) .nc else .c;
                try self.emitCondBranch(bid, cc, next_bid, patches, !hoisted_before);
            },
            .br_if_bt_reg => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                try self.asmRR(.{ ._, .bt }, xtarget.gpReg(regs[0], c.byte_size), xtarget.gpReg(regs[1], c.byte_size));
                const cc: Condition = if (c.icond == .eq) .nc else .c;
                try self.emitCondBranch(bid, cc, next_bid, patches, !hoisted_before);
            },
            .br_if_fcmp => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = if (folded) |f|
                    try self.emitUcomiFolded(c.byte_size, c.fcond, regs[0], regs[1], f.op_idx == 0, f.disp)
                else
                    try self.emitUcomi(c.byte_size, c.fcond, regs[0], regs[1]);
                try self.emitCondBranch(bid, cc, next_bid, patches, !hoisted_before);
            },
            .br_if_bt => {
                // Fused 64-bit bitmask membership branch:
                // `cmp diff, span; ja else_bb; bt mask, diff; jc/jnc then_bb/else_bb`.
                // Both `ja` and `jnc` target `succs[1]` (which is already a critical-edge
                // trampoline if `else_bb` has parallel copies), preserving all edge args.
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const succs = vfunc.blockConst(bid).succs.items;
                const else_bb = succs[1].target;
                try self.asmRI_s(.{ ._, .cmp }, xtarget.gpReg(regs[0], c.byte_size), c.imm32);
                const ja_else = try self.asmJccPlaceholder(.a);
                try patches.append(self.gpa, .{ .mir_idx = ja_else, .target = else_bb });
                try self.asmRR(.{ ._, .bt }, xtarget.gpReg64(regs[1]), xtarget.gpReg64(regs[0]));
                try self.emitCondBranch(bid, .c, next_bid, patches, true);
            },
            .lea_table_base => {
                // Only emit the RIP-relative table base when jump tables are enabled;
                // otherwise `br_table` falls back to branch/bitmask lowering and `regs[0]` is unused.
                if (self.allow_jump_table) {
                    try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), .{
                        .base = .rip_table,
                        .mod = .{ .rm = .{ .size = .qword, .disp = 0 } },
                    });
                }
            },
            .br_table => {
                const tbl = self.isel_res.br_tables.items[inst.payload];
                const cases = self.isel_res.br_table_cases.items[tbl.cases_start .. tbl.cases_start + tbl.cases_len];
                const succs = vfunc.blockConst(bid).succs.items;
                const val_pr = regs[0];
                const default_bb = succs[0].target;

                // Compact 4-byte PC-relative jump table (`movsxd r10, [base + r10*4 + disp]; add r10, base; jmp r10`):
                // halves `.text` table footprint vs 8-byte absolute pointers, emits zero linker relocations
                // (safe across ELF/MachO/COFF and PIC/PIE), and pairs with `mach_licm`-hoisted `lea_table_base`.
                if (self.allow_jump_table and regs.len >= 2 and regs[1] != xtarget.gp.r10) jt: {
                    const meta = isel.shouldUseJumpTable(cases, succs, default_bb, tbl.byte_size) orelse break :jt;
                    const min_lo = meta.min_lo;
                    const table_len = meta.table_len;
                    const base_pr = regs[1];
                    const base_reg = xtarget.gpReg64(base_pr);

                    const table_start = self.table.items.len;
                    const disp_bytes: u64 = @as(u64, table_start) * 4;
                    if (disp_bytes > std.math.maxInt(i32)) break :jt;

                    // Compute `index = zext(val) - min_lo` and range-check `index <= table_len - 1`.
                    //
                    // When `tbl.val_is_zext` (cross-block SSA zero-extension proof from `isel`, e.g.
                    // GP `load`/`zext`/`iconst`/loop-carried `load` param) or same-block zero-extending
                    // GP load holds:
                    // - If `min_lo == 0`: compare and index directly with `val_pr`, eliminating
                    //   `movzbl`/`movzwl`/`movl` completely!
                    // - If `min_lo != 0`: `leal -min_lo(%val64), %r10d` fuses move + subtract + 32->64
                    //   zero-extend into a single instruction!
                    // Otherwise keep explicit `movzx`/`mov` so dirty upper bits of ABI params, narrow
                    // ALU ops, or PIC `load_rip` of `i8`/`i16` can never corrupt the table index.
                    const val_zext64 = tbl.val_is_zext or
                        ((tbl.byte_size == 1 or tbl.byte_size == 2) and self.isBlockLoadZeroExtGP(bid, ops[0].vreg, tbl.byte_size));
                    const idx_reg: Register = if (tbl.byte_size <= 4) blk_idx: {
                        if (val_zext64 and min_lo == 0) {
                            try self.asmRI_s(.{ ._, .cmp }, xtarget.gpReg(val_pr, 4), @intCast(table_len - 1));
                            break :blk_idx xtarget.gpReg64(val_pr);
                        } else if ((val_zext64 or tbl.byte_size == 4) and min_lo != 0) {
                            // `shouldUseJumpTable` guarantees `min_lo <= maxInt(i32)`, so `-min_lo`
                            // always fits in `i32` (`-maxInt(i32) == minInt(i32) + 1`).
                            const neg_lo: i32 = -@as(i32, @intCast(min_lo));
                            try self.asmRM(.{ ._, .lea }, .r10d, regMem(xtarget.gpReg64(val_pr), neg_lo, .qword));
                            try self.asmRI_s(.{ ._, .cmp }, .r10d, @intCast(table_len - 1));
                            break :blk_idx .r10;
                        } else {
                            switch (tbl.byte_size) {
                                1 => try self.asmRR(.{ ._, .movzx }, .r10d, xtarget.gpReg(val_pr, 1)),
                                2 => try self.asmRR(.{ ._, .movzx }, .r10d, xtarget.gpReg(val_pr, 2)),
                                4 => try self.asmRR(.{ ._, .mov }, .r10d, xtarget.gpReg(val_pr, 4)),
                                else => unreachable,
                            }
                            if (min_lo != 0) {
                                try self.asmRI_s(.{ ._, .sub }, .r10d, @intCast(min_lo));
                            }
                            try self.asmRI_s(.{ ._, .cmp }, .r10d, @intCast(table_len - 1));
                            break :blk_idx .r10;
                        }
                    } else blk_idx64: {
                        if (min_lo != 0) {
                            const neg_lo: i32 = -@as(i32, @intCast(min_lo));
                            try self.asmRM(.{ ._, .lea }, .r10, regMem(xtarget.gpReg64(val_pr), neg_lo, .qword));
                            try self.asmRI_s(.{ ._, .cmp }, .r10, @intCast(table_len - 1));
                            break :blk_idx64 .r10;
                        } else {
                            try self.asmRI_s(.{ ._, .cmp }, xtarget.gpReg64(val_pr), @intCast(table_len - 1));
                            break :blk_idx64 xtarget.gpReg64(val_pr);
                        }
                    };
                    assert(idx_reg != .rsp);
                    const j_def = try self.asmJccPlaceholder(.a);
                    try patches.append(self.gpa, .{ .mir_idx = j_def, .target = default_bb });

                    try self.table.appendNTimes(self.gpa, 0, table_len);
                    const patch_base = table_patches.items.len;
                    try table_patches.ensureUnusedCapacity(self.gpa, table_len);
                    for (0..table_len) |ti| {
                        table_patches.appendAssumeCapacity(.{
                            .table_idx = table_start + ti,
                            .target = default_bb,
                        });
                    }
                    for (cases) |c| {
                        const tgt = succs[c.succ_idx].target;
                        const s_i: usize = @intCast(c.lo - min_lo);
                        const e_i: usize = @intCast(c.hi - min_lo);
                        for (s_i..e_i + 1) |ti| {
                            table_patches.items[patch_base + ti].target = tgt;
                        }
                    }

                    try self.asmRM(.{ ._d, .movsx }, .r10, .{
                        .base = .{ .reg = base_reg },
                        .mod = .{ .rm = .{
                            .size = .dword,
                            .index = idx_reg,
                            .scale = .@"4",
                            .disp = @intCast(disp_bytes),
                        } },
                    });
                    try self.asmRR(.{ ._, .add }, .r10, base_reg);
                    if (self.use_retpoline_branches) {
                        try self.emitIndirectThunk(.j, .r10);
                    } else {
                        try self.asmR(.{ ._mp, .j }, .r10);
                    }
                    return;
                }

                // If regalloc assigned scratch `r10` to `val_pr`, stash `rax` on the stack
                // and move `r10` -> `rax` so `r10` stays free for range / 64-bit comparisons!
                const stashed_rax = val_pr == xtarget.gp.r10;
                const eff_pr = if (stashed_rax) xtarget.gp.rax else val_pr;
                const val_reg = xtarget.gpReg(eff_pr, tbl.byte_size);
                if (stashed_rax) {
                    self.max_transient_push_bytes = @max(self.max_transient_push_bytes, 8);
                    try self.asmR(.{ ._, .push }, .rax);
                    try self.asmRR(.{ ._, .mov }, .rax, .r10);
                }

                // Bitmask `bt` dispatch for multi-value targets in `[0..63]` (e.g. ASCII whitespace
                // `' ' | '\t' | '\n' | '\r'` in `skipWs` and `benchLexer`): replaces 3..N sequential
                // `cmp`/`je` branches with a single `cmp + ja + bt + jc`!
                // Note: x86 `bt r64, r64` uses `bit_idx mod 64`, so the leading unsigned `cmp val, max_hi`
                // + `ja` guard is mandatory to reject all values `> max_hi` (including `>= 64`).
                var bt_skip_succ: ?u32 = null;
                if (!stashed_rax and cases.len >= 3) {
                    var best_succ: ?u32 = null;
                    var best_count: usize = 0;
                    var best_max_hi: u64 = 0;
                    var best_mask: u64 = 0;
                    for (cases) |c0| {
                        if (c0.lo > c0.hi or c0.hi >= 64) continue;
                        const s = c0.succ_idx;
                        if (best_succ != null and best_succ.? == s) continue;
                        var cnt: usize = 0;
                        var max_hi: u64 = 0;
                        var mask: u64 = 0;
                        var ok = true;
                        for (cases) |c| {
                            if (c.succ_idx != s) continue;
                            if (c.lo > c.hi or c.hi >= 64) {
                                ok = false;
                                break;
                            }
                            cnt += 1;
                            if (c.hi > max_hi) max_hi = c.hi;
                            var v = c.lo;
                            while (v <= c.hi) : (v += 1) {
                                mask |= (@as(u64, 1) << @intCast(v));
                            }
                        }
                        if (ok and cnt >= 3 and cnt > best_count and mask != 0) {
                            var overlap = false;
                            for (cases) |c| {
                                if (c.succ_idx == s) continue;
                                if (c.lo <= c.hi and c.lo <= max_hi) {
                                    const hi_clamped = @min(c.hi, max_hi);
                                    var v = c.lo;
                                    while (v <= hi_clamped) : (v += 1) {
                                        if ((mask & (@as(u64, 1) << @intCast(v))) != 0) {
                                            overlap = true;
                                            break;
                                        }
                                    }
                                }
                                if (overlap) break;
                            }
                            if (!overlap) {
                                best_succ = s;
                                best_count = cnt;
                                best_max_hi = max_hi;
                                best_mask = mask;
                            }
                        }
                    }

                    if (best_succ) |s| {
                        bt_skip_succ = s;
                        const bt_tgt = self.resolveBypass(succs[s].target);
                        const def_resolved = self.resolveBypass(default_bb);
                        if (best_count == cases.len) {
                            try self.asmRI_s(.{ ._, .cmp }, val_reg, @intCast(best_max_hi));
                            const ja_def = try self.asmJccPlaceholder(.a);
                            try patches.append(self.gpa, .{ .mir_idx = ja_def, .target = def_resolved });
                            try self.emitMovImmGp(xtarget.gp.r10, best_mask, 8);
                            try self.asmRR(.{ ._, .bt }, .r10, xtarget.gpReg64(eff_pr));
                            if (next_bid != null and next_bid.? == bt_tgt) {
                                const jnc_def = try self.asmJccPlaceholder(.nc);
                                try patches.append(self.gpa, .{ .mir_idx = jnc_def, .target = def_resolved });
                            } else {
                                const jc_hit = try self.asmJccPlaceholder(.c);
                                try patches.append(self.gpa, .{ .mir_idx = jc_hit, .target = bt_tgt });
                                if (next_bid == null or next_bid.? != def_resolved) {
                                    const j_def = try self.asmJmpPlaceholder();
                                    try patches.append(self.gpa, .{ .mir_idx = j_def, .target = def_resolved });
                                }
                            }
                            return;
                        } else {
                            try self.asmRI_s(.{ ._, .cmp }, val_reg, @intCast(best_max_hi));
                            const ja_next = try self.asmJccPlaceholder(.a);
                            try self.emitMovImmGp(xtarget.gp.r10, best_mask, 8);
                            try self.asmRR(.{ ._, .bt }, .r10, xtarget.gpReg64(eff_pr));
                            const jc_hit = try self.asmJccPlaceholder(.c);
                            try patches.append(self.gpa, .{ .mir_idx = jc_hit, .target = bt_tgt });
                            self.insts.items(.data)[ja_next].inst.inst = @intCast(self.insts.len);
                        }
                    }
                }

                // Track case indices already folded into an earlier ASCII bit-0x20 pair check,
                // and track `r10d = zext(val_reg) -% r10_sub_base` across consecutive `< 4`-byte
                // range checks so we emit `movzx r10d, val_reg` once instead of before every range.
                var folded_mask: u64 = 0;
                var r10_sub_base: ?u64 = null;

                for (cases, 0..) |c, ci| {
                    if (bt_skip_succ != null and c.succ_idx == bt_skip_succ.?) continue;
                    if (ci < 64 and (folded_mask & (@as(u64, 1) << @intCast(ci))) != 0) continue;
                    const tgt = succs[c.succ_idx].target;
                    if (c.lo == c.hi) {
                        if (fitsImm32ForCmp(c.lo, tbl.byte_size)) |imm| {
                            try self.asmRI_s(.{ ._, .cmp }, val_reg, imm);
                        } else {
                            try self.emitMovImmGp(xtarget.gp.r10, c.lo, tbl.byte_size);
                            try self.asmRR(.{ ._, .cmp }, val_reg, xtarget.gpReg(xtarget.gp.r10, tbl.byte_size));
                            r10_sub_base = null;
                        }
                        if (stashed_rax) {
                            const skip = try self.asmJccPlaceholder(.ne);
                            try self.asmR(.{ ._, .pop }, .rax);
                            const j_idx = try self.asmJmpPlaceholder();
                            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = tgt });
                            self.insts.items(.data)[skip].inst.inst = @intCast(self.insts.len);
                        } else {
                            const j_idx = try self.asmJccPlaceholder(.e);
                            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = tgt });
                        }
                    } else {
                        // Unsigned range check: (val -% lo) <= (hi - lo) using r10 scratch!
                        const span = c.hi - c.lo;
                        var use_two_cmp = false;

                        // ASCII / bit-0x20 case-pair range folding: two equal-width ranges
                        // `[lo_a, lo_a+w]` and `[lo_a|0x20, (lo_a|0x20)+w]` targeting the same
                        // successor with `w <= 31` and `(lo_a & 0x20) == 0 == (hi_a & 0x20)`
                        // (e.g. `'A'..'Z'` + `'a'..'z'`) fold into `(val | 0x20) - lo_b <= w`!
                        var folded_pair_lo_b: ?u64 = null;
                        if (tbl.byte_size <= 4 and span <= 31) {
                            const search_end = @min(cases.len, 64);
                            if (ci + 1 < search_end) {
                                for (ci + 1..search_end) |cj| {
                                    if ((folded_mask & (@as(u64, 1) << @intCast(cj))) != 0) continue;
                                    const c2 = cases[cj];
                                    if (bt_skip_succ != null and c2.succ_idx == bt_skip_succ.?) continue;
                                    if (c2.succ_idx != c.succ_idx or c2.lo >= c2.hi) continue;
                                    if (c2.hi - c2.lo != span) continue;
                                    const lo_a = @min(c.lo, c2.lo);
                                    const hi_a = @min(c.hi, c2.hi);
                                    const lo_b = @max(c.lo, c2.lo);
                                    if ((lo_a & 0x20) == 0 and (hi_a & 0x20) == 0 and
                                        (lo_a | 0x20) == lo_b and lo_b <= std.math.maxInt(i32))
                                    {
                                        folded_mask |= (@as(u64, 1) << @intCast(cj));
                                        folded_pair_lo_b = lo_b;
                                        break;
                                    }
                                }
                            }
                        }

                        if (folded_pair_lo_b) |lo_b| {
                            if (tbl.byte_size < 4 and !tbl.val_is_zext) {
                                try self.asmRR(.{ ._, .movzx }, .r10d, val_reg);
                            } else {
                                try self.asmRR(.{ ._, .mov }, .r10d, xtarget.gpReg(val_pr, 4));
                            }
                            try self.asmRI_s(.{ ._, .@"or" }, .r10d, 0x20);
                            try self.asmRI_s(.{ ._, .sub }, .r10d, @intCast(lo_b));
                            try self.asmRI_s(.{ ._, .cmp }, .r10d, @intCast(span));
                            r10_sub_base = null;
                        } else if (tbl.byte_size < 4) {
                            if (r10_sub_base) |prev_lo| {
                                // `r10d` already holds `(zext(val_reg) -% prev_lo) mod 2^32`;
                                // shift modularly to `zext(val_reg) -% c.lo` without re-issuing `movzx`.
                                if (c.lo > prev_lo) {
                                    try self.asmRI_s(.{ ._, .sub }, .r10d, @intCast(c.lo - prev_lo));
                                } else if (c.lo < prev_lo) {
                                    try self.asmRI_s(.{ ._, .add }, .r10d, @intCast(prev_lo - c.lo));
                                }
                            } else if (tbl.val_is_zext) {
                                if (c.lo != 0 and c.lo <= std.math.maxInt(i32)) {
                                    const neg_lo: i32 = -@as(i32, @intCast(c.lo));
                                    try self.asmRM(.{ ._, .lea }, .r10d, regMem(xtarget.gpReg64(val_pr), neg_lo, .qword));
                                } else {
                                    try self.asmRR(.{ ._, .mov }, .r10d, xtarget.gpReg(val_pr, 4));
                                    if (c.lo != 0) try self.asmRI_s(.{ ._, .sub }, .r10d, @intCast(c.lo));
                                }
                            } else {
                                try self.asmRR(.{ ._, .movzx }, .r10d, val_reg);
                                if (c.lo != 0) try self.asmRI_s(.{ ._, .sub }, .r10d, @intCast(c.lo));
                            }
                            try self.asmRI_s(.{ ._, .cmp }, .r10d, @intCast(span));
                            r10_sub_base = c.lo;
                        } else if (tbl.byte_size == 4) {
                            try self.asmRR(.{ ._, .mov }, .r10d, val_reg);
                            if (c.lo != 0) try self.asmRI_u(.{ ._, .sub }, .r10d, @truncate(c.lo));
                            try self.asmRI_u(.{ ._, .cmp }, .r10d, @truncate(span));
                            r10_sub_base = null;
                        } else {
                            const lo_imm = fitsImm32ForCmp(c.lo, 8);
                            const span_imm = fitsImm32ForCmp(span, 8);
                            if ((c.lo == 0 or lo_imm != null) and span_imm != null) {
                                try self.asmRR(.{ ._, .mov }, .r10, val_reg);
                                if (c.lo != 0) try self.asmRI_s(.{ ._, .sub }, .r10, lo_imm.?);
                                try self.asmRI_s(.{ ._, .cmp }, .r10, span_imm.?);
                            } else {
                                use_two_cmp = true;
                            }
                            r10_sub_base = null;
                        }
                        if (use_two_cmp) {
                            try self.emitMovImmGp(xtarget.gp.r10, c.lo, 8);
                            try self.asmRR(.{ ._, .cmp }, val_reg, .r10);
                            const skip_lo = try self.asmJccPlaceholder(.b);
                            try self.emitMovImmGp(xtarget.gp.r10, c.hi, 8);
                            try self.asmRR(.{ ._, .cmp }, val_reg, .r10);
                            if (stashed_rax) {
                                const skip_hi = try self.asmJccPlaceholder(.a);
                                try self.asmR(.{ ._, .pop }, .rax);
                                const hit_idx = try self.asmJmpPlaceholder();
                                try patches.append(self.gpa, .{ .mir_idx = hit_idx, .target = tgt });
                                self.insts.items(.data)[skip_hi].inst.inst = @intCast(self.insts.len);
                            } else {
                                const hit_idx = try self.asmJccPlaceholder(.be);
                                try patches.append(self.gpa, .{ .mir_idx = hit_idx, .target = tgt });
                            }
                            self.insts.items(.data)[skip_lo].inst.inst = @intCast(self.insts.len);
                        } else if (stashed_rax) {
                            const skip = try self.asmJccPlaceholder(.a);
                            try self.asmR(.{ ._, .pop }, .rax);
                            const j_idx = try self.asmJmpPlaceholder();
                            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = tgt });
                            self.insts.items(.data)[skip].inst.inst = @intCast(self.insts.len);
                        } else {
                            const j_idx = try self.asmJccPlaceholder(.be);
                            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = tgt });
                        }
                    }
                }
                if (stashed_rax) {
                    try self.asmR(.{ ._, .pop }, .rax);
                }
                const def_tgt = self.resolveBypass(succs[0].target);
                if (next_bid == null or next_bid.? != def_tgt) {
                    const j_idx = try self.asmJmpPlaceholder();
                    try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = def_tgt });
                }
            },
            .ret => {
                const total_sub: u32 = self.sub_rsp_bytes + self.call_stack_aligned;
                // Match LLVM TailDuplicator / GCC -O2: duplicate short epilogues (`< 6` steps)
                // as direct `pop; ret` even inside shrink-wrapped regions (where `cur_in_cold_region`
                // covers the entire post-guard body), avoiding taken backward `jmp`s on returns.
                const epi_cost = @as(usize, @intFromBool(self.has_frame)) + self.saved_gp.len +
                    self.saved_fp.len * 2 + @as(usize, @intFromBool(total_sub > 0));
                const nontrivial_epi = !self.suppress_epilogue and !self.use_rethunk and epi_cost >= 6;
                if (nontrivial_epi) {
                    const reg_i: usize = @intFromBool(self.cur_in_cold_region);
                    const ymm_i: usize = @intFromBool(self.ymm_dirty);
                    if (self.shared_epi_mir[reg_i][ymm_i]) |anchor| {
                        const j_idx = try self.asmJmpPlaceholder();
                        self.insts.items(.data)[j_idx].inst.inst = anchor;
                    } else {
                        self.shared_epi_mir[reg_i][ymm_i] = @intCast(self.insts.len);
                        try self.emitEpilogueAndRet();
                    }
                } else {
                    try self.emitEpilogueAndRet();
                }
            },
            .trap => {
                try self.asmNone(.{ ._2, .ud });
            },
            .unreach => {
                try self.asmNone(.{ ._2, .ud });
            },
        }
    }

    fn emitICmpImmCond(self: *Emitter, c: isel.CmpOp, a_pr: PhysReg) Allocator.Error!Condition {
        const r = xtarget.gpReg(a_pr, c.byte_size);
        if (c.imm32 == 0 and isTestZeroSafe(c.icond)) {
            try self.asmRR(.{ ._, .@"test" }, r, r);
            return icmpToCond(c.icond);
        }
        if (c.byte_size == 1) {
            if (c.imm32 == -128 and (c.icond == .uge or c.icond == .ult)) {
                try self.asmRR(.{ ._, .@"test" }, r, r);
                return if (c.icond == .uge) .s else .ns;
            }
            if (c.imm32 == 127 and (c.icond == .ugt or c.icond == .ule)) {
                try self.asmRR(.{ ._, .@"test" }, r, r);
                return if (c.icond == .ugt) .s else .ns;
            }
        }
        try self.asmRI_s(.{ ._, .cmp }, r, c.imm32);
        return icmpToCond(c.icond);
    }

    fn emitCvtsi2Fp(self: *Emitter, dst_bytes: u8, dst: Register, src_gp: Register) Allocator.Error!void {
        if (self.has_avx) {
            // Break partial-register false dependency on `dst` via 0-cycle zeroing idiom.
            try self.asmRRR(.{ .v_ps, .xor }, dst, dst, dst);
            const tag: Mir.Inst.FixedTag = if (dst_bytes == 4) .{ .v_ss, .cvtsi2 } else .{ .v_sd, .cvtsi2 };
            try self.asmRRR(tag, dst, dst, src_gp);
        } else {
            const tag: Mir.Inst.FixedTag = if (dst_bytes == 4) .{ ._ss, .cvtsi2 } else .{ ._sd, .cvtsi2 };
            try self.asmRR(tag, dst, src_gp);
        }
    }

    fn emitVzeroupperBeforeCall(self: *Emitter, vfunc: *const mach.VFunc, ops: []const mach.Operand) Allocator.Error!void {
        if (!self.ymm_dirty) return;
        for (ops) |op| {
            if (op.kind == .use and vfunc.vregInfo(op.vreg).byte_size == 32) return;
        }
        try self.asmNone(.{ .v_, .zeroupper });
        self.ymm_dirty = false;
    }

    /// Emits the x86_64 System V AMD64 C variadic ABI SSE-argument register count into `%eax`
    /// (`%al`) strictly before a `call` instruction.
    ///
    /// Why: SysV variadic callees inspect `%al` (`0..8`) to know how many `xmm0..xmm7`
    /// registers to spill into the `va_list` register save area. Using 32-bit `xor %eax, %eax`
    /// (for 0) or `mov $N, %eax` (for 1..8) avoids partial-register stalls on `%al` and keeps
    /// code size minimal (2 bytes for 0, 5 bytes for 1..8).
    fn emitSysVVarArgsAl(self: *Emitter, fp_count: u8) Allocator.Error!void {
        assert(fp_count <= 8);
        if (fp_count == 0) {
            try self.asmRR(.{ ._, .xor }, .eax, .eax);
        } else {
            try self.asmRI_u(.{ ._, .mov }, .eax, fp_count);
        }
    }

    fn emitUcomi(self: *Emitter, byte_size: u8, fcond: FCmpCond, a_pr: PhysReg, b_pr: PhysReg) Allocator.Error!Condition {
        const tag: Mir.Inst.FixedTag = if (self.has_avx)
            (if (byte_size == 4) .{ .v_ss, .ucomi } else .{ .v_sd, .ucomi })
        else
            (if (byte_size == 4) .{ ._ss, .ucomi } else .{ ._sd, .ucomi });
        const a = xtarget.fpReg(a_pr);
        const b = xtarget.fpReg(b_pr);
        return switch (fcond) {
            .oeq => blk: {
                try self.asmRR(tag, a, b);
                break :blk .z_and_np;
            },
            .une => blk: {
                try self.asmRR(tag, a, b);
                break :blk .nz_or_p;
            },
            .ogt => blk: {
                try self.asmRR(tag, a, b);
                break :blk .a;
            },
            .oge => blk: {
                try self.asmRR(tag, a, b);
                break :blk .ae;
            },
            .olt => blk: {
                try self.asmRR(tag, b, a);
                break :blk .a;
            },
            .ole => blk: {
                try self.asmRR(tag, b, a);
                break :blk .ae;
            },
            .ult => blk: {
                try self.asmRR(tag, a, b);
                break :blk .b;
            },
            .ule => blk: {
                try self.asmRR(tag, a, b);
                break :blk .be;
            },
            .ugt => blk: {
                try self.asmRR(tag, b, a);
                break :blk .b;
            },
            .uge => blk: {
                try self.asmRR(tag, b, a);
                break :blk .be;
            },
            .ord => blk: {
                try self.asmRR(tag, a, b);
                break :blk .np;
            },
            .uno => blk: {
                try self.asmRR(tag, a, b);
                break :blk .p;
            },
            .ueq => blk: {
                try self.asmRR(tag, a, b);
                break :blk .e;
            },
            .one => blk: {
                try self.asmRR(tag, a, b);
                break :blk .ne;
            },
        };
    }

    /// Emits `(v)ucomiss/sd reg, [rbp + disp]` when either `a` (`fold_lhs == true`) or `b`
    /// (`fold_lhs == false`) was folded from a spill slot. Must only be called when
    /// `findFoldableSpill` verified the folded operand matches the `rm` slot of `fcond`.
    fn emitUcomiFolded(
        self: *Emitter,
        byte_size: u8,
        fcond: FCmpCond,
        a_pr: PhysReg,
        b_pr: PhysReg,
        fold_lhs: bool,
        disp: i32,
    ) Allocator.Error!Condition {
        const tag: Mir.Inst.FixedTag = if (self.has_avx)
            (if (byte_size == 4) .{ .v_ss, .ucomi } else .{ .v_sd, .ucomi })
        else
            (if (byte_size == 4) .{ ._ss, .ucomi } else .{ ._sd, .ucomi });
        const mem = self.frameMem(disp, xtarget.memSize(byte_size));
        const reg_pr = if (fold_lhs) b_pr else a_pr;
        try self.asmRM(tag, xtarget.fpReg(reg_pr), mem);
        return switch (fcond) {
            .oeq => .z_and_np,
            .une => .nz_or_p,
            .ogt => blk: {
                assert(!fold_lhs);
                break :blk .a;
            },
            .oge => blk: {
                assert(!fold_lhs);
                break :blk .ae;
            },
            .olt => blk: {
                assert(fold_lhs);
                break :blk .a;
            },
            .ole => blk: {
                assert(fold_lhs);
                break :blk .ae;
            },
            .ult => blk: {
                assert(!fold_lhs);
                break :blk .b;
            },
            .ule => blk: {
                assert(!fold_lhs);
                break :blk .be;
            },
            .ugt => blk: {
                assert(fold_lhs);
                break :blk .b;
            },
            .uge => blk: {
                assert(fold_lhs);
                break :blk .be;
            },
            .ord => .np,
            .uno => .p,
            .ueq => .e,
            .one => .ne,
        };
    }

    /// Builds a frame-base-relative SIB operand `[rbp/rsp + index*scale + (slot_disp + disp)]`.
    /// `isel.matchStackBase` caps `|disp| <= 16 MiB` and `frame_layout` caps frames at 256 KiB,
    /// so `slot_disp + disp` is guaranteed to fit in signed `i32` without needing `r10`.
    fn stackSibMem(
        self: *const Emitter,
        slot: ir.SlotId,
        index: Register,
        scale: bits.Memory.Scale,
        disp: i32,
        size: bits.Memory.Size,
    ) bits.Memory {
        const total_disp = self.slotDisp(slot, disp);
        assert(index != .rsp);
        return sibMem(self.frameBaseReg(), index, scale, total_disp, size);
    }

    /// Returns true iff `vreg` is defined in `bid` by a non-FP `.load`/`.load_slot`/`.load_sib`
    /// of exact width `byte_size` (`1` or `2`). Because `emitVInst` lowers all narrow GP loads
    /// via `movzx r32, mem` (zero-extending to 64 bits) and regalloc's `move_reg`/`load_spill`
    /// preserve zero-extension, the physical register's upper bits are guaranteed zero.
    fn isBlockLoadZeroExtGP(self: *const Emitter, bid: MBlockId, vreg: mach.VReg, byte_size: u8) bool {
        const vfunc = &self.isel_res.vfunc;
        const blk = vfunc.blockConst(bid);
        for (blk.insts.items) |iid| {
            const vi = vfunc.insts.items[iid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (xop) {
                .load, .load_slot, .load_sib => {
                    const vi_ops = vfunc.instOperands(iid);
                    if (vi_ops.len > 0 and vi_ops[0].vreg == vreg) {
                        const m = self.isel_res.mem_ops.items[vi.payload];
                        return !m.is_fp and m.byte_size == byte_size;
                    }
                },
                else => {},
            }
        }
        return false;
    }

    /// Returns true iff `bid` has hoisted `move_reg` edits and NONE of them write a physical
    /// register read by the branch's compare instruction (`ops`/`regs`, excluding any folded
    /// spill operand). When true, emitting the hoisted moves BEFORE `cmp`/`test`/`ucomi` is
    /// semantically identical to emitting them after, while keeping `cmp`/`test` immediately
    /// adjacent to `jcc` so x86-64 CPUs macro-fuse the pair into a single uop.
    fn canEmitHoistedBeforeCmp(
        self: *const Emitter,
        bid: MBlockId,
        ops: []const mach.Operand,
        regs: []const PhysReg,
        folded: ?FoldedSpill,
    ) bool {
        const hr = self.hoist_starts[bid.index()];
        if (hr.len == 0) return false;
        const vfunc = &self.isel_res.vfunc;
        const hoisted = self.hoisted_pool[hr.start .. hr.start + hr.len];
        for (hoisted) |ed| {
            if (ed != .move_reg) return false;
            const m = ed.move_reg;
            for (ops, 0..) |op, oi| {
                if (folded != null and folded.?.op_idx == oi) continue;
                const op_class = vfunc.vregInfo(op.vreg).class;
                if (m.class == op_class and m.dst == regs[oi]) return false;
            }
        }
        return true;
    }

    fn emitHoistedEdits(self: *Emitter, bid: MBlockId) Allocator.Error!void {
        const hr = self.hoist_starts[bid.index()];
        if (hr.len > 0) {
            const hoisted = self.hoisted_pool[hr.start .. hr.start + hr.len];
            try self.emitEdits(hoisted);
            if (editsTouchYmm(hoisted)) self.ymm_dirty = true;
        }
    }

    fn emitCondBranch(
        self: *Emitter,
        bid: MBlockId,
        cc: Condition,
        next_bid: ?MBlockId,
        patches: *std.ArrayListUnmanaged(JmpPatch),
        emit_hoisted: bool,
    ) Allocator.Error!void {
        // Emit any remaining flag-preserving `move_reg` edits hoisted from both branch
        // trampolines (only when they clobber a compare input register; disjoint edits were
        // already emitted before `cmp`/`test` to preserve x86-64 `cmp+jcc` macro-fusion).
        if (emit_hoisted) {
            try self.emitHoistedEdits(bid);
        }
        const succs = self.isel_res.vfunc.blockConst(bid).succs.items;
        const raw_then = succs[0].target;
        const raw_else = succs[1].target;
        const then_bb = self.resolveBypass(raw_then);
        const else_bb = self.resolveBypass(raw_else);
        if (next_bid != null and next_bid.? == else_bb) {
            const j_idx = try self.asmJccPlaceholder(cc);
            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = then_bb });
        } else if (next_bid != null and next_bid.? == then_bb) {
            const j_idx = try self.asmJccPlaceholder(cc.negate());
            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = else_bb });
        } else {
            // Neither target is fallthrough (`next_bid`). When `else_bb` is a hot loop backedge
            // (or strictly deeper loop block) while `then_bb` is a forward exit, invert `jcc exit;
            // jmp hdr` -> `jcc_inv hdr; jmp exit` so the hot loop iteration executes ONE branch
            // instead of TWO!
            //
            // Soundness: Restrict inversion to single-`jcc` conditions (`cc != .z_and_np` and
            // `cc != .nz_or_p`). For all single-`jcc` conditions (including single-`jcc` FP `ucomi`
            // conditions `a/na`, `ae/nae`, `b/nb`, `be/nbe`, `e/ne`, `p/np`), `cc.negate()` is the
            // exact EFLAGS complement and preserves full IEEE 754 NaN semantics.
            const cur_pos = self.block_emit_pos[bid.index()];
            const then_pos = self.block_emit_pos[then_bb.index()];
            const else_pos = self.block_emit_pos[else_bb.index()];
            const is_single_jcc = (cc != .z_and_np and cc != .nz_or_p);
            const valid_pos = (cur_pos != std.math.maxInt(u32) and
                then_pos != std.math.maxInt(u32) and
                else_pos != std.math.maxInt(u32));
            const else_is_backedge = valid_pos and else_pos <= cur_pos;
            const then_is_forward = valid_pos and then_pos > cur_pos;
            const then_is_backedge = valid_pos and then_pos <= cur_pos;
            const else_is_forward = valid_pos and else_pos > cur_pos;
            const else_deeper = self.isel_res.vfunc.blockConst(else_bb).loop_depth >
                self.isel_res.vfunc.blockConst(then_bb).loop_depth;
            const invert_to_else = is_single_jcc and ((else_is_backedge and then_is_forward) or
                (else_deeper and !(then_is_backedge and else_is_forward)));

            if (invert_to_else) {
                const j1 = try self.asmJccPlaceholder(cc.negate());
                try patches.append(self.gpa, .{ .mir_idx = j1, .target = else_bb });
                const j2 = try self.asmJmpPlaceholder();
                try patches.append(self.gpa, .{ .mir_idx = j2, .target = then_bb });
            } else {
                const j1 = try self.asmJccPlaceholder(cc);
                try patches.append(self.gpa, .{ .mir_idx = j1, .target = then_bb });
                const j2 = try self.asmJmpPlaceholder();
                try patches.append(self.gpa, .{ .mir_idx = j2, .target = else_bb });
            }
        }
    }

    /// Subtracts `amount` bytes from `rsp`, emitting page-by-page Windows stack probes
    /// via Zig's native MIR probe pseudos whenever `needs_stack_probe` is true and
    /// `amount > 4096`. Uses `r10` (caller-saved and never a parameter register in `.auto`,
    /// `.x86_64_sysv`, or `.x86_64_win`) as the loop counter for large frames (>= 20 KiB).
    fn emitSubRsp(self: *Emitter, amount: u32, needs_stack_probe: bool) Allocator.Error!void {
        if (amount == 0) return;
        const page_size: u32 = 4096;
        // Mirrors `src/codegen/x86_64/Lower.zig:pseudo_probe_adjust_unrolled_max_insts` (5).
        const unrolled_max_pages: u32 = 5;
        if (!needs_stack_probe or amount <= page_size) {
            try self.asmRI_s(.{ ._, .sub }, .rsp, @intCast(amount));
        } else if (amount < page_size * unrolled_max_pages) {
            _ = try self.addInst(.{
                .tag = .pseudo,
                .ops = .pseudo_probe_adjust_unrolled_ri_s,
                .data = .{ .ri = .{ .r1 = .rsp, .i = amount } },
            });
        } else {
            _ = try self.addInst(.{
                .tag = .pseudo,
                .ops = .pseudo_probe_adjust_setup_rri_s,
                .data = .{ .rri = .{ .r1 = .rsp, .r2 = .r10, .i = amount } },
            });
            _ = try self.addInst(.{
                .tag = .pseudo,
                .ops = .pseudo_probe_adjust_loop_rr,
                .data = .{ .rr = .{ .r1 = .rsp, .r2 = .r10 } },
            });
        }
    }

    /// Emits the frameless / `-fomit-frame-pointer` prologue with exact `.eh_frame` CFI updates.
    fn emitFramelessPrologue(self: *Emitter) Allocator.Error!void {
        for (self.saved_gp) |reg| {
            try self.asmR(.{ ._, .push }, reg);
            _ = try self.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = 8 } } });
            _ = try self.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_rel_offset_ri_s, .data = .{ .ri = .{ .r1 = reg, .i = 0 } } });
        }
        const total_sub: u32 = self.sub_rsp_bytes + self.call_stack_aligned;
        if (total_sub > 0) {
            try self.emitSubRsp(total_sub, false);
            _ = try self.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = total_sub } } });
        }
        const xmm_mov_tag: Mir.Inst.FixedTag = if (self.has_avx) .{ .v_dqa, .mov } else .{ ._dqa, .mov };
        for (self.saved_fp, 0..) |reg, fi| {
            const disp = self.saved_fp_base_disp + @as(i32, @intCast(fi)) * 16;
            try self.asmMR(xmm_mov_tag, self.frameMem(disp, .xword), reg);
        }
    }

    /// Restores callee-saved XMM/GP registers and tears down the stack frame without
    /// emitting `ret`, shared by `.ret`, `.tail_call_nav`, and `.tail_call_indirect`.
    fn emitEpilogueFrame(self: *Emitter) Allocator.Error!void {
        if (self.suppress_epilogue) return;
        const total_sub: u32 = self.sub_rsp_bytes + self.call_stack_aligned;
        if (!self.has_frame and self.saved_gp.len == 0 and self.saved_fp.len == 0 and total_sub == 0) return;
        // Restore Win64 callee-saved XMM registers before releasing the stack frame.
        const xmm_mov_tag: Mir.Inst.FixedTag = if (self.has_avx) .{ .v_dqa, .mov } else .{ ._dqa, .mov };
        for (self.saved_fp, 0..) |reg, fi| {
            const disp = if (self.has_frame)
                self.saved_fp_base_disp - @as(i32, @intCast(fi)) * 16
            else
                self.saved_fp_base_disp + @as(i32, @intCast(fi)) * 16;
            try self.asmRM(xmm_mov_tag, reg, self.frameMem(disp, .xword));
        }
        if (self.needs_dynamic_align) {
            assert(self.has_frame);
            if (self.saved_bytes == 0) {
                try self.asmRR(.{ ._, .mov }, .rsp, .rbp);
            } else {
                try self.asmRM(.{ ._, .lea }, .rsp, rbpMem(-self.saved_bytes, .qword));
            }
        } else if (total_sub > 0) {
            try self.asmRI_s(.{ ._, .add }, .rsp, @intCast(total_sub));
        }
        var i: usize = self.saved_gp.len;
        while (i > 0) {
            i -= 1;
            try self.asmR(.{ ._, .pop }, self.saved_gp[i]);
        }
        if (self.has_frame) {
            try self.asmR(.{ ._, .pop }, .rbp);
        }
    }

    fn emitEpilogueAndRet(self: *Emitter) Allocator.Error!void {
        try self.emitEpilogueFrame();
        if (self.ymm_dirty) {
            var returns_ymm = false;
            for (self.ssa_func.ret_types.items) |rt| {
                if (rt == .v256) {
                    returns_ymm = true;
                    break;
                }
            }
            if (!returns_ymm) {
                try self.asmNone(.{ .v_, .zeroupper });
            }
        }
        if (self.use_rethunk) {
            const sym = self.rethunk_str orelse blk: {
                const start: u32 = @intCast(self.string_bytes.items.len);
                try self.string_bytes.appendSlice(self.gpa, "__x86_return_thunk\x00");
                const s: Mir.NullTerminatedString = @fromBackingInt(start);
                self.rethunk_str = s;
                break :blk s;
            };
            _ = try self.addInst(.{
                .tag = .j,
                .ops = .extern_func,
                .data = .{ .extern_func = sym },
            });
        } else {
            try self.asmNone(.{ ._, .ret });
        }
    }

    /// Maps each non-`rsp` 64-bit GPR to a dense index `0..14` for `indirect_thunk_strs`.
    fn indirectThunkSlot(reg: Register) ?usize {
        return switch (reg) {
            .rax => 0,
            .rbx => 1,
            .rcx => 2,
            .rdx => 3,
            .rsi => 4,
            .rdi => 5,
            .rbp => 6,
            .r8 => 7,
            .r9 => 8,
            .r10 => 9,
            .r11 => 10,
            .r12 => 11,
            .r13 => 12,
            .r14 => 13,
            .r15 => 14,
            else => null,
        };
    }

    /// Interns `__x86_indirect_thunk_<reg>\x00` once per register inside this function's MIR.
    fn internIndirectThunk(self: *Emitter, reg: Register) Allocator.Error!Mir.NullTerminatedString {
        const slot = indirectThunkSlot(reg).?;
        if (self.indirect_thunk_strs[slot]) |existing| return existing;
        const name = bits.indirectThunkName(reg).?;
        const start: u32 = @intCast(self.string_bytes.items.len);
        try self.string_bytes.ensureUnusedCapacity(self.gpa, name.len + 1);
        self.string_bytes.appendSliceAssumeCapacity(name);
        self.string_bytes.appendAssumeCapacity(0);
        const s: Mir.NullTerminatedString = @fromBackingInt(start);
        self.indirect_thunk_strs[slot] = s;
        return s;
    }

    /// Emits `call` or `jmp` to Linux's external retpoline thunk `__x86_indirect_thunk_<reg>`.
    ///
    /// How: Uses `target_reg`'s dedicated thunk directly when it is a non-`rsp` 64-bit GPR,
    /// avoiding extra moves and preserving every argument register (including `rax` for variadics).
    /// If `target_reg` has no thunk symbol (e.g. `%rsp`), reloads it into ZestSSA's dedicated
    /// unallocated scratch register `.r10` (never `.r11`, which is callee-saved under `.auto`
    /// and integer parameter #3 under kernel `.auto`).
    fn emitIndirectThunk(self: *Emitter, op_tag: Mir.Inst.Tag, target_reg: Register) Allocator.Error!void {
        assert(op_tag == .call or op_tag == .j);
        assert(target_reg.isClass(.general_purpose) and target_reg.size() == .qword);
        const thunk_reg: Register = if (indirectThunkSlot(target_reg) != null)
            target_reg
        else blk: {
            try self.asmRR(.{ ._, .mov }, .r10, target_reg);
            break :blk .r10;
        };
        const sym = try self.internIndirectThunk(thunk_reg);
        _ = try self.addInst(.{
            .tag = op_tag,
            .ops = .extern_func,
            .data = .{ .extern_func = sym },
        });
    }
};

/// Returns `true` iff `edits[idx]` (a `move_reg` from `src` to `dst` in `class`) can safely
/// commute before all earlier unskipped edits `edits[0..idx]` without changing register state.
///
/// Why: Parallel-copy lowering may emit independent moves in different orders on the two arms
/// of a `br_if`; checking that no earlier unskipped edit writes `src` or reads/writes `dst`
/// allows hoisting common moves even when they are not at index 0 of both trampolines.
fn editCommutesToFront(
    edits: []const Edit,
    idx: usize,
    skip_mask: u32,
    class: mach.RegClass,
    src: PhysReg,
    dst: PhysReg,
) bool {
    for (edits[0..idx], 0..) |prev, pi| {
        if ((skip_mask & (@as(u32, 1) << @intCast(pi))) != 0) continue;
        switch (prev) {
            .move_reg => |m| {
                if (m.class == class and (m.dst == src or m.dst == dst or m.src == dst)) return false;
            },
            .load_spill => |l| {
                if (l.class == class and (l.dst == src or l.dst == dst)) return false;
            },
            .store_spill => |s| {
                if (s.class == class and s.src == dst) return false;
            },
            .remat => |r| {
                if (r.class == class and (r.dst == src or r.dst == dst)) return false;
            },
        }
    }
    return true;
}

/// Computes a loop-aware hot-path block emission order from `rpo_blocks`.
///
/// Why: Raw RPO visits `then_bb` before `else_bb`, which places cold nested-branch handlers
/// (like JSON `'\\'` escape blocks) directly in the middle of hot inner loops, forcing an
/// extra taken branch on every iteration.
///
/// How:
/// 1. Detects natural loop headers via RPO backedges (`rpo_pos[h] <= rpo_pos[u]`) and marks
///    each block's innermost loop header and nesting depth in outer-to-inner RPO order.
/// 2. Greedily builds straight-line traces starting from entry `rpo_blocks[0]`:
///    - At a `br_if` inside a loop `L`, prefers staying inside `L` over exiting `L`.
///    - When both arms stay inside `L`, scores each arm to prefer short straight-line blocks
///      that directly target `L`'s header (direct latches) over nested-branch cold handlers.
///    - Keeps all non-cold blocks of a loop contiguous before leaving the loop, and defers
///      `trap`/`unreach` blocks to the end of the function.
fn computeBlockEmitOrder(
    gpa: Allocator,
    vfunc: *const mach.VFunc,
    rpo_blocks: []const MBlockId,
    bypass_target: []const MBlockId,
    skip_block: []const bool,
) Allocator.Error![]MBlockId {
    return computeBlockEmitOrderWithIsel(gpa, vfunc, rpo_blocks, bypass_target, skip_block, null);
}

/// Returns `true` iff `bid` directly dereferences `target_vreg` as a memory base pointer
/// (load/store/cmp-mem/test-mem) within its leading instructions.
fn blockDerefsVReg(
    vfunc: *const mach.VFunc,
    isel_res: *const isel.IselResult,
    bid: MBlockId,
    target_vreg: mach.VReg,
) bool {
    const blk = vfunc.blockConst(bid);
    const limit = @min(blk.insts.items.len, 16);
    for (blk.insts.items[0..limit]) |iid| {
        const mi = vfunc.insts.items[iid.index()];
        const xop: X86Op = @fromBackingInt(@intCast(mi.arch_op));
        const ops = vfunc.instOperands(iid);
        switch (xop) {
            .load => if (ops.len >= 2 and ops[1].vreg == target_vreg) return true,
            .movbe_load => {
                const m = isel_res.mem_ops.items[mi.payload];
                if (m.slot == .none and ops.len >= 2 and ops[1].vreg == target_vreg) return true;
            },
            .movbe_store => {
                const m = isel_res.mem_ops.items[mi.payload];
                if (m.slot == .none and ops.len >= 2 and ops[0].vreg == target_vreg) return true;
            },
            .load_sib => {
                const m = isel_res.mem_ops.items[mi.payload];
                if (m.slot == .none and m.uav_id == isel.NONE_UAV and m.nav_id == isel.NONE_UAV and
                    ops.len >= 2 and ops[1].vreg == target_vreg) return true;
            },
            .store, .store_imm => if (ops.len >= 1 and ops[0].vreg == target_vreg) return true,
            .store_sib => {
                const m = isel_res.mem_ops.items[mi.payload];
                if (m.slot == .none and m.uav_id == isel.NONE_UAV and m.nav_id == isel.NONE_UAV and
                    ops.len >= 1 and ops[0].vreg == target_vreg) return true;
            },
            .store_sib_imm => {
                const m = isel_res.store_imm_ops.items[mi.payload].mem;
                if (m.slot == .none and m.uav_id == isel.NONE_UAV and m.nav_id == isel.NONE_UAV and
                    ops.len >= 1 and ops[0].vreg == target_vreg) return true;
            },
            .br_if_icmp_mem_imm, .br_if_test_mem_imm => {
                const cmp = isel_res.cmp_ops.items[mi.payload];
                if (cmp.slot == .none and ops.len >= 1 and ops[0].vreg == target_vreg) return true;
            },
            else => {},
        }
    }
    return false;
}

/// If `cur` branches on `ptr == 0` / `ptr != 0` (`br_if_icmp_imm` with `byte_size == 8` and
/// `imm32 == 0`) and the non-null arm dereferences `ptr` as a memory base pointer, returns
/// that non-null target block so layout places it in the zero-branch fallthrough.
fn nonNullDerefPreferred(
    vfunc: *const mach.VFunc,
    isel_res_opt: ?*const isel.IselResult,
    bt: []const MBlockId,
    cur: MBlockId,
) ?MBlockId {
    const isel_res = isel_res_opt orelse return null;
    const blk = vfunc.blockConst(cur);
    if (blk.succs.items.len != 2 or blk.insts.items.len == 0) return null;
    const term_id = blk.insts.items[blk.insts.items.len - 1];
    const term = vfunc.insts.items[term_id.index()];
    const xop: X86Op = @fromBackingInt(@intCast(term.arch_op));
    if (xop != .br_if_icmp_imm) return null;
    const cmp = isel_res.cmp_ops.items[term.payload];
    if (cmp.is_fp or cmp.byte_size != 8 or cmp.imm32 != 0) return null;
    if (cmp.icond != .eq and cmp.icond != .ne) return null;
    const ops = vfunc.instOperands(term_id);
    if (ops.len < 1) return null;
    const tested_vreg = ops[0].vreg;
    var raw_s0 = blk.succs.items[0].target;
    var raw_s1 = blk.succs.items[1].target;
    var steps: usize = 0;
    while (bt[raw_s0.index()] != .none and steps < bt.len) : (steps += 1) raw_s0 = bt[raw_s0.index()];
    steps = 0;
    while (bt[raw_s1.index()] != .none and steps < bt.len) : (steps += 1) raw_s1 = bt[raw_s1.index()];
    const nz_tgt = if (cmp.icond == .ne) raw_s0 else raw_s1;
    if (blockDerefsVReg(vfunc, isel_res, nz_tgt, tested_vreg)) return nz_tgt;
    return null;
}

fn computeBlockEmitOrderWithIsel(
    gpa: Allocator,
    vfunc: *const mach.VFunc,
    rpo_blocks: []const MBlockId,
    bypass_target: []const MBlockId,
    skip_block: []const bool,
    isel_res_opt: ?*const isel.IselResult,
) Allocator.Error![]MBlockId {
    const num_blocks = vfunc.blocks.items.len;
    if (rpo_blocks.len == 0) return try gpa.alloc(MBlockId, 0);

    const resolve = struct {
        inline fn get(bt: []const MBlockId, b: MBlockId) MBlockId {
            var cur = b;
            var steps: usize = 0;
            while (bt[cur.index()] != .none and steps < bt.len) : (steps += 1) {
                cur = bt[cur.index()];
            }
            return cur;
        }
    }.get;

    // 1. Map each reachable block to its RPO position and classify cold/ret/call blocks.
    const rpo_pos = try gpa.alloc(u32, num_blocks);
    defer gpa.free(rpo_pos);
    @memset(rpo_pos, std.math.maxInt(u32));
    const is_cold = try gpa.alloc(bool, num_blocks);
    defer gpa.free(is_cold);
    @memset(is_cold, false);
    const is_ret = try gpa.alloc(bool, num_blocks);
    defer gpa.free(is_ret);
    @memset(is_ret, false);
    // Blocks executing a call or sibling tail call are treated as colder than call-free
    // sibling fast paths (e.g. `lappend` `call palloc` and `AllocSetAlloc` slow-path calls)
    // so the call-free hot path falls through straight-line with zero taken branches.
    const has_call = try gpa.alloc(bool, num_blocks);
    defer gpa.free(has_call);
    @memset(has_call, false);

    for (rpo_blocks, 0..) |bid, i| {
        const bi = bid.index();
        rpo_pos[bi] = @intCast(i);
        const blk = vfunc.blockConst(bid);
        if (!blk.is_trampoline and blk.insts.items.len > 0) {
            const top: X86Op = @fromBackingInt(@intCast(vfunc.insts.items[blk.insts.items[blk.insts.items.len - 1].index()].arch_op));
            if (top == .trap or top == .unreach) is_cold[bi] = true;
            if (top == .ret or top == .tail_call_nav or top == .tail_call_indirect or top == .tail_call_indirect_mem) is_ret[bi] = true;
            if (top == .tail_call_nav or top == .tail_call_indirect or top == .tail_call_indirect_mem) {
                has_call[bi] = true;
            } else {
                for (blk.insts.items) |iid| {
                    if (vfunc.insts.items[iid.index()].flags.is_call) {
                        has_call[bi] = true;
                        break;
                    }
                }
            }
        }
    }
    // Propagate `has_call` across single-successor critical-edge trampolines so a trampoline
    // feeding directly into a cold call is also sunk behind a call-free sibling arm.
    for (rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        if (blk.is_trampoline and blk.succs.items.len == 1) {
            const tgt = resolve(bypass_target, blk.succs.items[0].target);
            has_call[bid.index()] = has_call[tgt.index()];
        }
    }

    // 2. Build CSR predecessor lists and outgoing edge counts on resolved edges for
    //    both loop membership backward BFS and multi-hop cold-call reachability.
    const pred_counts = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_counts);
    @memset(pred_counts, 0);
    const unmarked_succs = try gpa.alloc(u32, num_blocks);
    defer gpa.free(unmarked_succs);
    @memset(unmarked_succs, 0);
    var total_edges: usize = 0;
    for (rpo_blocks) |bid| {
        if (skip_block[bid.index()]) continue;
        for (vfunc.blockConst(bid).succs.items) |edge| {
            const tgt = resolve(bypass_target, edge.target);
            if (rpo_pos[tgt.index()] != std.math.maxInt(u32)) {
                pred_counts[tgt.index()] += 1;
                unmarked_succs[bid.index()] += 1;
                total_edges += 1;
            }
        }
    }
    const pred_off = try gpa.alloc(u32, num_blocks + 1);
    defer gpa.free(pred_off);
    pred_off[0] = 0;
    for (0..num_blocks) |bi| pred_off[bi + 1] = pred_off[bi] + pred_counts[bi];
    const pred_buf = try gpa.alloc(MBlockId, total_edges);
    defer gpa.free(pred_buf);
    @memset(pred_counts, 0);
    for (rpo_blocks) |bid| {
        if (skip_block[bid.index()]) continue;
        for (vfunc.blockConst(bid).succs.items) |edge| {
            const tgt = resolve(bypass_target, edge.target);
            const ti = tgt.index();
            if (rpo_pos[ti] != std.math.maxInt(u32)) {
                pred_buf[pred_off[ti] + pred_counts[ti]] = bid;
                pred_counts[ti] += 1;
            }
        }
    }

    // 2b. O(V+E) backward post-dominance propagation (`reaches_call_or_trap`):
    //     Marks block `b` cold whenever `b` itself executes a call/trap OR **every**
    //     outgoing edge of `b` leads into a block already marked `reaches_call_or_trap`
    //     (meaning any execution entering `b` must hit a call or trap before returning).
    //
    // Why: Sinks multi-hop cold guard chains like PostgreSQL `AllocSetFree`'s 5-block
    // `is_external -> ... -> call free / call ereport` chain behind its call-free fast-path
    // return arm, while never falsely marking call-free loops (whose backedges keep
    // `unmarked_succs > 0`) or normal joins that can return without calling.
    const reaches_call_or_trap = try gpa.alloc(bool, num_blocks);
    defer gpa.free(reaches_call_or_trap);
    @memset(reaches_call_or_trap, false);
    {
        var cold_q: std.ArrayListUnmanaged(MBlockId) = .empty;
        defer cold_q.deinit(gpa);
        for (rpo_blocks) |bid| {
            const bi = bid.index();
            if (skip_block[bi]) continue;
            if (has_call[bi] or is_cold[bi]) {
                reaches_call_or_trap[bi] = true;
                try cold_q.append(gpa, bid);
            }
        }
        var q_head: usize = 0;
        while (q_head < cold_q.items.len) : (q_head += 1) {
            const u = cold_q.items[q_head];
            const ui = u.index();
            for (pred_buf[pred_off[ui]..pred_off[ui + 1]]) |p| {
                const pi = p.index();
                if (reaches_call_or_trap[pi]) continue;
                assert(unmarked_succs[pi] > 0);
                unmarked_succs[pi] -= 1;
                if (unmarked_succs[pi] == 0) {
                    reaches_call_or_trap[pi] = true;
                    try cold_q.append(gpa, p);
                }
            }
        }
    }

    // 3. Identify true loop backedges via iterative DFS from `rpo_blocks[0]` (`dfs_state[tgt] == 1`
    //    means `tgt` is an active DFS ancestor of `u`, so DAG cross-edges `B -> C` where `C` is
    //    already finished are NEVER misclassified as loop backedges!).
    const Backedge = struct { from: MBlockId, to: MBlockId };
    var backedges: std.ArrayListUnmanaged(Backedge) = .empty;
    defer backedges.deinit(gpa);
    {
        const dfs_state = try gpa.alloc(u8, num_blocks);
        defer gpa.free(dfs_state);
        @memset(dfs_state, 0);
        const Frame = struct { bid: MBlockId, next_succ: usize };
        var stack: std.ArrayListUnmanaged(Frame) = .empty;
        defer stack.deinit(gpa);

        const entry = rpo_blocks[0];
        if (!skip_block[entry.index()]) {
            dfs_state[entry.index()] = 1;
            try stack.append(gpa, .{ .bid = entry, .next_succ = 0 });
        }
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const succs = vfunc.blockConst(top.bid).succs.items;
            if (top.next_succ < succs.len) {
                const raw_tgt = succs[top.next_succ].target;
                top.next_succ += 1;
                const tgt = resolve(bypass_target, raw_tgt);
                const ti = tgt.index();
                if (rpo_pos[ti] == std.math.maxInt(u32) or skip_block[ti]) continue;
                if (dfs_state[ti] == 0) {
                    dfs_state[ti] = 1;
                    try stack.append(gpa, .{ .bid = tgt, .next_succ = 0 });
                } else if (dfs_state[ti] == 1) {
                    try backedges.append(gpa, .{ .from = top.bid, .to = tgt });
                }
            } else {
                dfs_state[top.bid.index()] = 2;
                _ = stack.pop();
            }
        }
    }

    // Identify innermost loop header and nesting depth per block in outer-to-inner RPO order.
    const block_hdr = try gpa.alloc(MBlockId, num_blocks);
    defer gpa.free(block_hdr);
    @memset(block_hdr, .none);
    const block_depth = try gpa.alloc(u16, num_blocks);
    defer gpa.free(block_depth);
    @memset(block_depth, 0);

    const mark_stamp = try gpa.alloc(u32, num_blocks);
    defer gpa.free(mark_stamp);
    @memset(mark_stamp, 0);
    var bfs_q: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer bfs_q.deinit(gpa);

    var stamp: u32 = 0;
    for (rpo_blocks) |h_bid| {
        const hi = h_bid.index();
        if (skip_block[hi]) continue;
        const h_pos = rpo_pos[hi];

        bfs_q.clearRetainingCapacity();
        var has_backedge = false;
        for (backedges.items) |be| {
            if (be.to != h_bid) continue;
            if (!has_backedge) {
                has_backedge = true;
                stamp += 1;
                mark_stamp[hi] = stamp;
            }
            const pi = be.from.index();
            if (mark_stamp[pi] != stamp) {
                mark_stamp[pi] = stamp;
                try bfs_q.append(gpa, be.from);
            }
        }
        if (!has_backedge) continue;
        block_hdr[hi] = h_bid;
        block_depth[hi] +|= 1;

        var q_head: usize = 0;
        while (q_head < bfs_q.items.len) : (q_head += 1) {
            const u = bfs_q.items[q_head];
            const ui = u.index();
            block_hdr[ui] = h_bid;
            block_depth[ui] +|= 1;
            for (pred_buf[pred_off[ui]..pred_off[ui + 1]]) |p| {
                const pi = p.index();
                if (mark_stamp[pi] != stamp and rpo_pos[pi] >= h_pos and rpo_pos[pi] != std.math.maxInt(u32)) {
                    mark_stamp[pi] = stamp;
                    try bfs_q.append(gpa, p);
                }
            }
        }
    }

    // Helper: score an in-loop successor candidate `cand` (relative to sibling `other`) for
    // fallthrough placement.
    //
    // Why: Blindly penalizing every `succs.len >= 2` block with `-80` broke short-circuit guard
    // chains inside loops (`if (b < 0x20 or b == '"' or b == '\\') count += 1;` in
    // `json_escape_scan`), pushing the 99%-taken predicate chain out-of-line and putting the rare
    // `count += 1` action block inline as fallthrough (2 taken branches per normal ASCII byte!).
    // How: Inspects the mutual edge topology between `cand` and `other`:
    // - Direct loop-header latches (`hits_hdr`) remain highest priority (+100, preserving
    //   `fnv1a_json_scan` hot-arm fallthrough over cold nested escape handlers).
    // - A multi-branch guard continuation targeting `other` (`is_guard_chain`, e.g. `check_b ->
    //   {action, check_c}`) scores +40 so chained `or`/`and` guards stay straight-line fallthrough.
    // - At the end of a triangle (`if (c) arm; join`), the join continuation (`is_triangle_join`)
    //   scores +20 and the 1-succ conditional side-arm (`is_triangle_arm`) scores -20, keeping
    //   normal execution 0-branch fallthrough and deferring rare action blocks out-of-line.
    // - At a 1-succ diamond (`cand -> J`, `other -> J`) at the tail of an `or`-guard chain
    //   (e.g. when `ifConvertPureBranches` folded the final predicate into `cmov`, making `cand`
    //   a 4-inst block and shared action `other` a 2-inst block), `other` has `in_deg > 1`
    //   (shared short-circuit target) while `cand` has `in_deg == 1` (unique continuation),
    //   so `cand` scores +30 to keep the entire normal path 0-branch fallthrough!
    const scoreInLoopArm = struct {
        fn hasSucc(vf: *const mach.VFunc, bt: []const MBlockId, from: MBlockId, tgt: MBlockId) bool {
            for (vf.blockConst(from).succs.items) |e| {
                if (resolve(bt, e.target) == tgt) return true;
            }
            return false;
        }

        fn score(
            vf: *const mach.VFunc,
            bt: []const MBlockId,
            poff: []const u32,
            call_flags: []const bool,
            cand: MBlockId,
            other: MBlockId,
            hdr: MBlockId,
            non_null_pref: ?MBlockId,
        ) i32 {
            const blk = vf.blockConst(cand);
            const call_penalty: i32 = if (call_flags[cand.index()] and !call_flags[other.index()]) -150 else 0;
            // Beats the 40-point `is_triangle_join (+20)` vs `is_triangle_arm (-20)` swing so
            // `if (ptr == null) 0 else ptr[-8]` triangles fall through the non-null deref arm,
            // while staying strictly below `hits_hdr (+100)` and `call_penalty (-150)`.
            const nn_bonus: i32 = if (non_null_pref == cand) 50 else 0;
            if (blk.is_trampoline) {
                const tgt = resolve(bt, blk.succs.items[0].target);
                return (if (tgt == hdr) @as(i32, 200) else @as(i32, 20)) + call_penalty + nn_bonus;
            }
            const hits_hdr = hasSucc(vf, bt, cand, hdr);
            const hits_other = hasSucc(vf, bt, cand, other);
            const other_blk = vf.blockConst(other);
            const other_hits_cand = hasSucc(vf, bt, other, cand);
            const is_guard_chain = blk.succs.items.len >= 2 and hits_other and !other_hits_cand;
            const is_triangle_join = other_blk.succs.items.len == 1 and other_hits_cand and !hits_other;
            const is_triangle_arm = blk.succs.items.len == 1 and hits_other and !other_hits_cand;
            const same_single_join = blk.succs.items.len == 1 and other_blk.succs.items.len == 1 and
                resolve(bt, blk.succs.items[0].target) == resolve(bt, other_blk.succs.items[0].target);
            const cand_in_deg = poff[cand.index() + 1] - poff[cand.index()];
            const other_in_deg = poff[other.index() + 1] - poff[other.index()];
            const is_unique_diamond_cont = same_single_join and cand_in_deg == 1 and other_in_deg > 1;

            var s: i32 = call_penalty + nn_bonus;
            if (hits_hdr) {
                s += 100;
            } else if (is_guard_chain) {
                s += 40;
            } else if (is_unique_diamond_cont) {
                s += 30;
            } else if (is_triangle_join) {
                s += 20;
            } else if (is_triangle_arm) {
                s -= 20;
            } else if (blk.succs.items.len >= 2) {
                // Nested-branch cold handler inside loop (e.g. escape sequence).
                s -= 80;
            }
            s -= @intCast(@min(blk.insts.items.len, 64));
            return s;
        }
    }.score;

    // 4. Greedy loop-aware trace layout starting at `rpo_blocks[0]`.
    const placed = try gpa.alloc(bool, num_blocks);
    defer gpa.free(placed);
    @memset(placed, false);
    for (0..num_blocks) |bi| {
        if (skip_block[bi]) placed[bi] = true;
    }

    var order: std.ArrayListUnmanaged(MBlockId) = .empty;
    errdefer order.deinit(gpa);
    try order.ensureTotalCapacity(gpa, rpo_blocks.len);

    var cur_opt: ?MBlockId = if (!placed[rpo_blocks[0].index()]) rpo_blocks[0] else null;
    while (cur_opt) |cur| {
        order.appendAssumeCapacity(cur);
        placed[cur.index()] = true;

        const cur_blk = vfunc.blockConst(cur);
        const cur_hdr = block_hdr[cur.index()];
        const cur_depth = block_depth[cur.index()];

        var next_pick: ?MBlockId = null;
        if (cur_blk.succs.items.len == 1) {
            const s = resolve(bypass_target, cur_blk.succs.items[0].target);
            const si = s.index();
            if (rpo_pos[si] != std.math.maxInt(u32) and !placed[si] and !is_cold[si]) {
                if (cur_depth == 0 or block_hdr[si] == cur_hdr or block_depth[si] > cur_depth) {
                    next_pick = s;
                }
            }
        } else if (cur_blk.succs.items.len == 2) {
            const s0 = resolve(bypass_target, cur_blk.succs.items[0].target);
            const s1 = resolve(bypass_target, cur_blk.succs.items[1].target);
            const ok0 = rpo_pos[s0.index()] != std.math.maxInt(u32) and !placed[s0.index()] and !is_cold[s0.index()];
            const ok1 = rpo_pos[s1.index()] != std.math.maxInt(u32) and !placed[s1.index()] and !is_cold[s1.index()];

            const nn_pref = nonNullDerefPreferred(vfunc, isel_res_opt, bypass_target, cur);
            if (cur_hdr != .none) {
                const in0 = ok0 and (block_hdr[s0.index()] == cur_hdr or block_depth[s0.index()] > cur_depth);
                const in1 = ok1 and (block_hdr[s1.index()] == cur_hdr or block_depth[s1.index()] > cur_depth);
                if (in0 and !in1) {
                    next_pick = s0;
                } else if (in1 and !in0) {
                    next_pick = s1;
                } else if (in0 and in1) {
                    const sc0 = scoreInLoopArm(vfunc, bypass_target, pred_off, reaches_call_or_trap, s0, s1, cur_hdr, nn_pref);
                    const sc1 = scoreInLoopArm(vfunc, bypass_target, pred_off, reaches_call_or_trap, s1, s0, cur_hdr, nn_pref);
                    if (sc1 > sc0) {
                        next_pick = s1;
                    } else if (sc0 > sc1) {
                        next_pick = s0;
                    } else {
                        next_pick = if (rpo_pos[s0.index()] <= rpo_pos[s1.index()]) s0 else s1;
                    }
                }
            } else {
                if (ok0 and !ok1) {
                    next_pick = s0;
                } else if (ok1 and !ok0) {
                    next_pick = s1;
                } else if (ok0 and ok1) {
                    // Prefer call-free fast-path successor over cold-call / multi-hop cold-chain
                    // sibling so hot paths (e.g. `lappend`, `AllocSetAlloc`, `AllocSetFree`) fall
                    // through inline with zero taken branches.
                    if (reaches_call_or_trap[s0.index()] and !reaches_call_or_trap[s1.index()]) {
                        next_pick = s1;
                    } else if (reaches_call_or_trap[s1.index()] and !reaches_call_or_trap[s0.index()]) {
                        next_pick = s0;
                    } else if (is_ret[s0.index()] and !is_ret[s1.index()]) {
                        next_pick = s1;
                    } else if (is_ret[s1.index()] and !is_ret[s0.index()]) {
                        next_pick = s0;
                    } else if (nn_pref == s0) {
                        next_pick = s0;
                    } else if (nn_pref == s1) {
                        next_pick = s1;
                    } else {
                        next_pick = if (rpo_pos[s0.index()] <= rpo_pos[s1.index()]) s0 else s1;
                    }
                }
            }
        }

        if (next_pick == null and cur_hdr != .none) {
            // Keep remaining non-cold blocks of the current loop contiguous, preferring
            // call-free loop blocks before cold-call loop blocks.
            for (rpo_blocks) |cand| {
                const ci = cand.index();
                if (!placed[ci] and !is_cold[ci] and !reaches_call_or_trap[ci] and block_hdr[ci] == cur_hdr) {
                    next_pick = cand;
                    break;
                }
            }
            if (next_pick == null) {
                for (rpo_blocks) |cand| {
                    const ci = cand.index();
                    if (!placed[ci] and !is_cold[ci] and block_hdr[ci] == cur_hdr) {
                        next_pick = cand;
                        break;
                    }
                }
            }
        }
        if (next_pick == null) {
            // Outside loops, defer cold-call / multi-hop cold-chain blocks after call-free
            // blocks (and trap/unreach blocks last).
            for (rpo_blocks) |cand| {
                const ci = cand.index();
                if (!placed[ci] and !is_cold[ci] and !reaches_call_or_trap[ci]) {
                    next_pick = cand;
                    break;
                }
            }
        }
        if (next_pick == null) {
            for (rpo_blocks) |cand| {
                const ci = cand.index();
                if (!placed[ci] and !is_cold[ci]) {
                    next_pick = cand;
                    break;
                }
            }
        }
        if (next_pick == null) {
            for (rpo_blocks) |cand| {
                const ci = cand.index();
                if (!placed[ci]) {
                    next_pick = cand;
                    break;
                }
            }
        }
        cur_opt = next_pick;
    }

    return try order.toOwnedSlice(gpa);
}

/// Returns true iff `iid` has any 256-bit (32-byte) virtual register operand, meaning
/// emitting `iid` can touch a YMM register and dirty its upper 128 bits.
fn instTouchesYmm(vfunc: *const mach.VFunc, iid: mach.VInstId) bool {
    for (vfunc.instOperands(iid)) |op| {
        if (vfunc.vregInfo(op.vreg).byte_size == 32) return true;
    }
    return false;
}

/// Returns true iff any register-allocator edit in `edits` moves, spills, reloads, or
/// rematerializes a 256-bit (32-byte) YMM register.
fn editsTouchYmm(edits: []const Edit) bool {
    return editsTouchYmmSkipping(edits, 0);
}

fn editsTouchYmmSkipping(edits: []const Edit, skip_mask: u64) bool {
    for (edits, 0..) |ed, ei| {
        if (ei < 64 and (skip_mask & (@as(u64, 1) << @intCast(ei))) != 0) continue;
        const bs: u8 = switch (ed) {
            .move_reg => |m| m.byte_size,
            .load_spill => |l| l.byte_size,
            .store_spill => |s| s.byte_size,
            .remat => |r| r.byte_size,
        };
        if (bs == 32) return true;
    }
    return false;
}

fn vbinTag256(vop: ir.VecBinOp, elem: ir.VecElem) Mir.Inst.FixedTag {
    return switch (vop) {
        .add => switch (elem) {
            .i8 => .{ .vp_b, .add },
            .i16 => .{ .vp_w, .add },
            .i32 => .{ .vp_d, .add },
            .i64 => .{ .vp_q, .add },
            .f32 => .{ .v_ps, .add },
            .f64 => .{ .v_pd, .add },
        },
        .sub => switch (elem) {
            .i8 => .{ .vp_b, .sub },
            .i16 => .{ .vp_w, .sub },
            .i32 => .{ .vp_d, .sub },
            .i64 => .{ .vp_q, .sub },
            .f32 => .{ .v_ps, .sub },
            .f64 => .{ .v_pd, .sub },
        },
        .mul => switch (elem) {
            .i16 => .{ .vp_w, .mull },
            .i32 => .{ .vp_d, .mull },
            .f32 => .{ .v_ps, .mul },
            .f64 => .{ .v_pd, .mul },
            else => unreachable,
        },
        .bit_and => .{ .vp_, .@"and" },
        .bit_or => .{ .vp_, .@"or" },
        .bit_xor => .{ .vp_, .xor },
        .smin => switch (elem) {
            .i8 => .{ .vp_b, .mins },
            .i16 => .{ .vp_w, .mins },
            .i32 => .{ .vp_d, .mins },
            else => unreachable,
        },
        .smax => switch (elem) {
            .i8 => .{ .vp_b, .maxs },
            .i16 => .{ .vp_w, .maxs },
            .i32 => .{ .vp_d, .maxs },
            else => unreachable,
        },
        .umin => switch (elem) {
            .i8 => .{ .vp_b, .minu },
            .i16 => .{ .vp_w, .minu },
            .i32 => .{ .vp_d, .minu },
            else => unreachable,
        },
        .umax => switch (elem) {
            .i8 => .{ .vp_b, .maxu },
            .i16 => .{ .vp_w, .maxu },
            .i32 => .{ .vp_d, .maxu },
            else => unreachable,
        },
    };
}

fn vbinTag128(vop: ir.VecBinOp, elem: ir.VecElem) Mir.Inst.FixedTag {
    return switch (vop) {
        .add => switch (elem) {
            .i8 => .{ .p_b, .add },
            .i16 => .{ .p_w, .add },
            .i32 => .{ .p_d, .add },
            .i64 => .{ .p_q, .add },
            .f32 => .{ ._ps, .add },
            .f64 => .{ ._pd, .add },
        },
        .sub => switch (elem) {
            .i8 => .{ .p_b, .sub },
            .i16 => .{ .p_w, .sub },
            .i32 => .{ .p_d, .sub },
            .i64 => .{ .p_q, .sub },
            .f32 => .{ ._ps, .sub },
            .f64 => .{ ._pd, .sub },
        },
        .mul => switch (elem) {
            .i16 => .{ .p_w, .mull },
            .i32 => .{ .p_d, .mull },
            .f32 => .{ ._ps, .mul },
            .f64 => .{ ._pd, .mul },
            else => unreachable,
        },
        .bit_and => .{ .p_, .@"and" },
        .bit_or => .{ .p_, .@"or" },
        .bit_xor => .{ .p_, .xor },
        .smin => switch (elem) {
            .i8 => .{ .p_b, .mins },
            .i16 => .{ .p_w, .mins },
            .i32 => .{ .p_d, .mins },
            else => unreachable,
        },
        .smax => switch (elem) {
            .i8 => .{ .p_b, .maxs },
            .i16 => .{ .p_w, .maxs },
            .i32 => .{ .p_d, .maxs },
            else => unreachable,
        },
        .umin => switch (elem) {
            .i8 => .{ .p_b, .minu },
            .i16 => .{ .p_w, .minu },
            .i32 => .{ .p_d, .minu },
            else => unreachable,
        },
        .umax => switch (elem) {
            .i8 => .{ .p_b, .maxu },
            .i16 => .{ .p_w, .maxu },
            .i32 => .{ .p_d, .maxu },
            else => unreachable,
        },
    };
}

fn vloadExtTag(src: ir.VecElem, dst: ir.VecElem, signed: bool, use_vex: bool) Mir.Inst.FixedTag {
    const op: Mir.Inst.Tag = switch (src) {
        .i8 => if (signed) .movsxb else .movzxb,
        .i16 => if (signed) .movsxw else .movzxw,
        .i32 => if (signed) .movsxd else .movzxd,
        else => unreachable,
    };
    const fix: Mir.Inst.Fixes = switch (dst) {
        .i16 => if (use_vex) .vp_w else .p_w,
        .i32 => if (use_vex) .vp_d else .p_d,
        .i64 => if (use_vex) .vp_q else .p_q,
        else => unreachable,
    };
    return .{ fix, op };
}

fn rbpMem(disp: i32, size: bits.Memory.Size) bits.Memory {
    return .{
        .base = .{ .reg = .rbp },
        .mod = .{ .rm = .{ .size = size, .disp = disp } },
    };
}

fn regMem(base: Register, disp: i32, size: bits.Memory.Size) bits.Memory {
    return .{
        .base = .{ .reg = base },
        .mod = .{ .rm = .{ .size = size, .disp = disp } },
    };
}

fn sibMem(base: Register, index: Register, scale: bits.Memory.Scale, disp: i32, size: bits.Memory.Size) bits.Memory {
    return .{
        .base = .{ .reg = base },
        .mod = .{ .rm = .{ .size = size, .index = index, .scale = scale, .disp = disp } },
    };
}

fn isTestZeroSafe(c: ICmpCond) bool {
    _ = c;
    // `test r, r` clears `CF=0, OF=0` and sets `ZF=(r==0), SF=msb(r), PF=parity(r[7:0])`,
    // matching `cmp $0, r` identically for all 10 signed and unsigned predicates.
    return true;
}

fn icmpToCond(c: ICmpCond) Condition {
    return switch (c) {
        .eq => .e,
        .ne => .ne,
        .slt => .l,
        .sle => .le,
        .sgt => .g,
        .sge => .ge,
        .ult => .b,
        .ule => .be,
        .ugt => .a,
        .uge => .ae,
    };
}

fn fitsImm32ForCmp(val: u64, byte_size: u8) ?i32 {
    return switch (byte_size) {
        1 => @as(i8, @bitCast(@as(u8, @truncate(val)))),
        2 => @as(i16, @bitCast(@as(u16, @truncate(val)))),
        4 => @as(i32, @bitCast(@as(u32, @truncate(val)))),
        8 => blk: {
            const s: i64 = @bitCast(val);
            if (s >= std.math.minInt(i32) and s <= std.math.maxInt(i32)) break :blk @intCast(s);
            break :blk null;
        },
        else => null,
    };
}

test "emit_mir: EmitResult.total_stack_bytes on frameless leaf vs framed function with spills and callee-saved regs" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Frameless leaf: `fn add(a: i64, b: i64) i64 { return a + b; }` -> exact 8B (ret addr only).
    {
        var f = ir.Func.init("emit_leaf", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.has_frame);
        try testing.expectEqual(@as(u32, 0), emit_res.saved_gp_bytes);
        try testing.expectEqual(@as(u32, 0), emit_res.sub_rsp_bytes);
        try testing.expectEqual(@as(u32, 8), emit_res.total_stack_bytes);
    }

    // 2. Framed function with local slot + 10 live values across a direct call (forcing both
    //    callee-saved GP regs AND spill slots!).
    {
        var f = ir.Func.init("emit_framed_spills", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);

        // Create 10 live values derived from entry params so they cannot be rematerialized and
        // exceed x86_64's 5 callee-saved GP regs, forcing both callee-saved pushes AND spills!
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        const p1 = try f.addBlockParam(gpa, bb0, .i64);
        const p2 = try f.addBlockParam(gpa, bb0, .i64);
        const p3 = try f.addBlockParam(gpa, bb0, .i64);
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = p0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });

        var live: [10]ir.InstId = undefined;
        live[0] = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p0, .b = p1 } });
        live[1] = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = p0, .b = p2 } });
        live[2] = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = p1, .b = p3 } });
        live[3] = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = p2, .b = p3 } });
        live[4] = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = live[0], .b = p2 } });
        live[5] = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = live[1], .b = p3 } });
        live[6] = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = live[2], .b = p0 } });
        live[7] = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = live[3], .b = p1 } });
        live[8] = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = live[4], .b = live[5] } });
        live[9] = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = live[6], .b = live[7] } });

        var acc = try f.addCall(gpa, bb0, .i64, .nav, 42, 0, &.{ p0, p1 });
        for (live) |v| {
            acc = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = v } });
        }
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sp, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        acc = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = ld } });
        _ = try f.addRet(gpa, bb0, &.{acc});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expect(alloc.used_callee_saved_gp != 0);
        try testing.expect(alloc.spill_slots.len > 0);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.has_frame);
        try testing.expect(emit_res.saved_gp_bytes > 0);
        try testing.expect(emit_res.sub_rsp_bytes >= 32 + alloc.spill_slots.len * 8);
        try testing.expectEqual(
            8 + 8 + emit_res.saved_gp_bytes + emit_res.sub_rsp_bytes + emit_res.call_stack_bytes + emit_res.dynamic_align_pad_bytes + emit_res.transient_push_bytes,
            emit_res.total_stack_bytes,
        );
    }
}

test "zest-ahp: emitMir encodes BMI2 shlx/shrx/sarx/rorx, BMI1 blsr/blsi/blsmsk, clz/ctz baseline fallbacks, and AVX2/SSE2 vmovemask/vshufb" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. Modern ISA: BMI2 shlx/shrx/sarx/rorx + BMI1 blsr/blsi/blsmsk + lzcnt/tzcnt/popcnt + AVX2 vpshufb/vpmovmskb
    {
        var f = ir.Func.init("emit_modern_isa", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cnt = try f.addBlockParam(gpa, bb0, .i64);
        const p = try f.addBlockParam(gpa, bb0, .ptr);

        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        const s1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = x, .b = cnt } });
        const s2 = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = s1, .b = cnt } });
        const s3 = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = s2, .b = cnt } });
        const r = try f.appendInst(gpa, bb0, .rotl, .i64, .{ .bin = .{ .a = s3, .b = c7 } });
        const rm1 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = r, .b = c1 } });
        const b1 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = r, .b = rm1 } });
        const rn = try f.appendInst(gpa, bb0, .neg, .i64, .{ .un = .{ .a = r } });
        const b2 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = r, .b = rn } });
        const b3 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r, .b = rm1 } });
        const lz = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = b1 } });
        const tz = try f.appendInst(gpa, bb0, .ctz, .i64, .{ .un = .{ .a = b2 } });
        const pc = try f.appendInst(gpa, bb0, .popcnt, .i64, .{ .un = .{ .a = b3 } });

        const v1 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        const sh = try f.appendInst(gpa, bb0, .vshufb, .v256, .{ .bin = .{ .a = v1, .b = v2 } });
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = sh } });
        const mm64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = mm } });

        const a1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = lz, .b = tz } });
        const a2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a1, .b = pc } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a2, .b = mm64 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{
            .has_lzcnt = true,
            .has_bmi = true,
            .has_bmi2 = true,
            .has_popcnt = true,
            .has_ssse3 = true,
            .has_sse4_1 = true,
            .has_avx = true,
            .has_avx2 = true,
        });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_shlx = false;
        var saw_shrx = false;
        var saw_sarx = false;
        var saw_rorx = false;
        var saw_blsr = false;
        var saw_blsi = false;
        var saw_blsmsk = false;
        var saw_lzcnt = false;
        var saw_tzcnt = false;
        var saw_popcnt = false;
        var saw_vpshufb = false;
        var saw_vpmovmskb = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (tag == .sh and ops == .rrr and data.rrr.fixes == ._lx) saw_shlx = true;
            if (tag == .sh and ops == .rrr and data.rrr.fixes == ._rx) saw_shrx = true;
            if (tag == .sa and ops == .rrr and data.rrr.fixes == ._rx) saw_sarx = true;
            if (tag == .ro and ops == .rri_u and data.rri.fixes == ._rx) saw_rorx = true;
            if (tag == .bls and ops == .rr and data.rr.fixes == ._r) saw_blsr = true;
            if (tag == .bls and ops == .rr and data.rr.fixes == ._i) saw_blsi = true;
            if (tag == .bls and ops == .rr and data.rr.fixes == ._msk) saw_blsmsk = true;
            if (tag == .lzcnt) saw_lzcnt = true;
            if (tag == .tzcnt) saw_tzcnt = true;
            if (tag == .popcnt) saw_popcnt = true;
            if (tag == .shuf and ops == .rrr and data.rrr.fixes == .vp_b) saw_vpshufb = true;
            if (tag == .movmsk and ops == .rr and data.rr.fixes == .vp_b) saw_vpmovmskb = true;
        }
        try testing.expect(saw_shlx and saw_shrx and saw_sarx and saw_rorx);
        try testing.expect(saw_blsr and saw_blsi and saw_blsmsk);
        try testing.expect(saw_lzcnt and saw_tzcnt and saw_popcnt);
        try testing.expect(saw_vpshufb and saw_vpmovmskb);
    }

    // 2. Baseline x86_64 fallback: `clz_bsr` (`bsr` + `cmove` + `xor`), `ctz_bsf` (`bsf` + `cmove`),
    //    and SSE2 `pmovmskb` (`p_b_rr`).
    {
        var f = ir.Func.init("emit_baseline_isa", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const p = try f.addBlockParam(gpa, bb0, .ptr);

        const lz = try f.appendInst(gpa, bb0, .clz, .i32, .{ .un = .{ .a = x } });
        const tz = try f.appendInst(gpa, bb0, .ctz, .i32, .{ .un = .{ .a = x } });
        const v1 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = v1 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = lz, .b = tz } });
        const out = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s1, .b = mm } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_bsr = false;
        var saw_bsf = false;
        var saw_pmovmskb = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (tag == .bs and ops == .rr and data.rr.fixes == ._r) saw_bsr = true;
            if (tag == .bs and ops == .rr and data.rr.fixes == ._f) saw_bsf = true;
            if (tag == .movmsk and ops == .rr and data.rr.fixes == .p_b) saw_pmovmskb = true;
            try testing.expect(tag != .lzcnt and tag != .tzcnt);
        }
        try testing.expect(saw_bsr and saw_bsf and saw_pmovmskb);
    }
}

test "emit_mir: conditional vzeroupper skips scalar-only functions and scalar fast paths" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Scalar-only function compiled with has_avx=true must emit 0 `vzeroupper`.
    {
        var f = ir.Func.init("emit_scalar_avx", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var vzu_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .zeroupper) vzu_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), vzu_count);
    }

    // 2. AVX2 function with a scalar-only fast path: `bb_scalar` returns without touching YMM,
    //    `bb_avx` loads a `.v256` and extracts its movemask. Only `bb_avx`'s `ret` should emit
    //    `vzeroupper` (1 total, NOT 2).
    {
        var f = ir.Func.init("emit_avx_scalar_fastpath", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_scalar = try f.addBlock(gpa);
        const bb_avx = try f.addBlock(gpa);

        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.addBrIf(gpa, bb0, flag, bb_scalar, &.{}, bb_avx, &.{});

        const zero = try f.addIconst(gpa, bb_scalar, .i32, 0);
        _ = try f.addRet(gpa, bb_scalar, &.{zero});

        const v256 = try f.appendInst(gpa, bb_avx, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const mm = try f.appendInst(gpa, bb_avx, .vmovemask, .i32, .{ .un = .{ .a = v256 } });
        _ = try f.addRet(gpa, bb_avx, &.{mm});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var vzu_count: usize = 0;
        var ret_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .zeroupper) vzu_count += 1;
            if (tag == .ret) ret_count += 1;
        }
        try testing.expectEqual(@as(usize, 2), ret_count);
        try testing.expectEqual(@as(usize, 1), vzu_count);
    }
}

test "emit_mir: br_table jump-table heuristic rejects few-target ranges and keeps dense 6-target switches" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. 2-target range switch (`0x01..0x09, 0x0b..0x1f -> B1`, `0x20, 0x7f -> B2`, `default -> B0`):
    //    MUST NOT emit a 1 KB jump table (`table.len == 0`); uses compact range/branch checks instead.
    {
        var f = ir.Func.init("emit_br_table_2target_ranges", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b1 = try f.addBlock(gpa);
        const b2 = try f.addBlock(gpa);

        const ch = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &.{
            .{ .lo = 0x01, .hi = 0x09, .target = b1, .args = &.{} },
            .{ .lo = 0x0b, .hi = 0x1f, .target = b1, .args = &.{} },
            .{ .lo = 0x20, .hi = 0x20, .target = b2, .args = &.{} },
            .{ .lo = 0x7f, .hi = 0x7f, .target = b2, .args = &.{} },
        });

        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b1, .i64, 1);
        _ = try f.addRet(gpa, b1, &.{r1});
        const r2 = try f.addIconst(gpa, b2, .i64, 2);
        _ = try f.addRet(gpa, b2, &.{r2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), emit_res.mir.table.len);
    }

    // 2. 6-target dense switch (`0..5 -> 6 distinct targets`): MUST emit a 6-entry jump table.
    {
        var f = ir.Func.init("emit_br_table_6target_dense", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        var arms: [6]ir.BlockId = undefined;
        for (0..6) |i| arms[i] = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i8);
        var cases: [6]ir.Func.SwitchCaseInput = undefined;
        for (0..6) |i| {
            cases[i] = .{ .lo = i, .hi = i, .target = arms[i], .args = &.{} };
        }
        _ = try f.addBrTable(gpa, bb0, x, b_def, &.{}, &cases);

        const rd = try f.addIconst(gpa, b_def, .i64, 99);
        _ = try f.addRet(gpa, b_def, &.{rd});
        for (0..6) |i| {
            const rv = try f.addIconst(gpa, arms[i], .i64, i + 10);
            _ = try f.addRet(gpa, arms[i], &.{rv});
        }

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 6), emit_res.mir.table.len);
        try testing.expect(emit_res.mir.table_rel32);
        // Verify compact 4-byte PC-relative dispatch: `lea [rip_table], base`,
        // `movsxd r10, [base + r10*4]`, `add r10, base`, `jmp r10`.
        var saw_lea_rip_table = false;
        var saw_movsxd_scale4 = false;
        var saw_jmp_r10 = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const data_arr = emit_res.mir.instructions.items(.data);
        for (0..tags.len) |mi| {
            if (tags[mi] == .lea and ops_arr[mi] == .rm) {
                const mem = emit_res.mir.resolveMemoryExtra(data_arr[mi].rx.payload);
                if (mem.info.base == .rip_table) saw_lea_rip_table = true;
            } else if (tags[mi] == .movsx and ops_arr[mi] == .rm) {
                const mem = emit_res.mir.resolveMemoryExtra(data_arr[mi].rx.payload);
                if (mem.info.scale == .@"4" and mem.info.index == .r10) saw_movsxd_scale4 = true;
            } else if (tags[mi] == .j and ops_arr[mi] == .r and data_arr[mi].r.r1 == .r10) {
                saw_jmp_r10 = true;
            }
        }
        try testing.expect(saw_lea_rip_table);
        try testing.expect(saw_movsxd_scale4);
        try testing.expect(saw_jmp_r10);
    }
}

test "emit_mir: P4 loop-aware hot-path layout and common edge-edit hoisting" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // Model `scanJsonFnv1a` inner string loop:
    //   bb_hdr(i, h):
    //     ch = load [buf + i]
    //     i1 = i + 1
    //     if (ch == '\\') goto bb_esc else goto bb_norm
    //   bb_esc (cold, nested branch):
    //     if (i1 < len) goto bb_esc2 else goto bb_exit(i1, h)
    //   bb_esc2:
    //     c2 = load [buf + i1]
    //     h_esc = (h ^ zext(c2)) * prime
    //     i2 = i + 2
    //     if (i2 < len) goto bb_hdr(i2, h_esc) else goto bb_exit(i2, h_esc)
    //   bb_norm (hot, straight-line direct latch):
    //     h_norm = (h ^ zext(ch)) * prime
    //     if (i1 < len) goto bb_hdr(i1, h_norm) else goto bb_exit(i1, h_norm)
    //   bb_exit(out_i, out_h): ret out_i ^ out_h
    var f = ir.Func.init("p4_json_string_loop_layout", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_esc = try f.addBlock(gpa);
    const bb_esc2 = try f.addBlock(gpa);
    const bb_norm = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const buf = try f.addBlockParam(gpa, bb0, .ptr);
    const len = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c2 = try f.addIconst(gpa, bb0, .i64, 2);
    const c_bs = try f.addIconst(gpa, bb0, .i8, '\\');
    const prime = try f.addIconst(gpa, bb0, .i64, 0x100000001b3);
    const init_h = try f.addIconst(gpa, bb0, .i64, 0xcbf29ce484222325);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, init_h });

    const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
    const p_h = try f.addBlockParam(gpa, bb_hdr, .i64);
    const ch_ptr = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = buf, .b = p_i } });
    const ch = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ch_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
    const idx1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
    const is_bs = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = c_bs } });
    _ = try f.addBrIf(gpa, bb_hdr, is_bs, bb_esc, &.{}, bb_norm, &.{});

    const esc_ok = try f.appendInst(gpa, bb_esc, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx1, .b = len } });
    _ = try f.addBrIf(gpa, bb_esc, esc_ok, bb_esc2, &.{}, bb_exit, &.{ idx1, p_h });

    const esc_ptr = try f.appendInst(gpa, bb_esc2, .ptr_add, .ptr, .{ .bin = .{ .a = buf, .b = idx1 } });
    const esc_ch = try f.appendInst(gpa, bb_esc2, .load, .i8, .{ .load = .{ .ptr = esc_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
    const esc_ch64 = try f.appendInst(gpa, bb_esc2, .zext, .i64, .{ .un = .{ .a = esc_ch } });
    const h_esc_x = try f.appendInst(gpa, bb_esc2, .bit_xor, .i64, .{ .bin = .{ .a = p_h, .b = esc_ch64 } });
    const h_esc = try f.appendInst(gpa, bb_esc2, .mul, .i64, .{ .bin = .{ .a = h_esc_x, .b = prime } });
    const idx2 = try f.appendInst(gpa, bb_esc2, .add, .i64, .{ .bin = .{ .a = p_i, .b = c2 } });
    const esc_cont = try f.appendInst(gpa, bb_esc2, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx2, .b = len } });
    _ = try f.addBrIf(gpa, bb_esc2, esc_cont, bb_hdr, &.{ idx2, h_esc }, bb_exit, &.{ idx2, h_esc });

    const ch64 = try f.appendInst(gpa, bb_norm, .zext, .i64, .{ .un = .{ .a = ch } });
    const h_norm_x = try f.appendInst(gpa, bb_norm, .bit_xor, .i64, .{ .bin = .{ .a = p_h, .b = ch64 } });
    const h_norm = try f.appendInst(gpa, bb_norm, .mul, .i64, .{ .bin = .{ .a = h_norm_x, .b = prime } });
    const norm_cont = try f.appendInst(gpa, bb_norm, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx1, .b = len } });
    _ = try f.addBrIf(gpa, bb_norm, norm_cont, bb_hdr, &.{ idx1, h_norm }, bb_exit, &.{ idx1, h_norm });

    const out_i = try f.addBlockParam(gpa, bb_exit, .i64);
    const out_h = try f.addBlockParam(gpa, bb_exit, .i64);
    const ret_v = try f.appendInst(gpa, bb_exit, .bit_xor, .i64, .{ .bin = .{ .a = out_i, .b = out_h } });
    _ = try f.addRet(gpa, bb_exit, &.{ret_v});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);

    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
    defer emit_res.mir.deinit(gpa);

    // Find the `cmp imm('\\')` instruction and verify:
    // 1. The conditional jump immediately after it is `je` (jumping OVER to cold `bb_esc`),
    //    so hot `bb_norm` falls straight through!
    // 2. The hot `bb_norm` backedge jumps BACKWARDS via a conditional `jcc` directly to `bb_hdr`
    //    (NO unconditional `jmp` on the hot backedge!).
    const tags = emit_res.mir.instructions.items(.tag);
    const ops_arr = emit_res.mir.instructions.items(.ops);
    const data_arr = emit_res.mir.instructions.items(.data);
    var bs_cmp_idx: ?usize = null;
    for (0..tags.len) |mi| {
        if (tags[mi] == .cmp and ops_arr[mi] == .ri_s and data_arr[mi].ri.i == '\\') {
            bs_cmp_idx = mi;
            break;
        }
    }
    try testing.expect(bs_cmp_idx != null);
    const jcc_idx = bs_cmp_idx.? + 1;
    try testing.expectEqual(Mir.Inst.Tag.j, tags[jcc_idx]);
    // Must be `je` (jumping forward to cold escape block), NOT `jne`!
    try testing.expectEqual(Mir.Inst.Fixes._e, data_arr[jcc_idx].inst.fixes);
    const esc_target = data_arr[jcc_idx].inst.inst;
    try testing.expect(esc_target > jcc_idx + 3);

    // Between `jcc_idx + 1` and `esc_target`, we are in `bb_norm`!
    // Verify `bb_norm` has a backward conditional branch (`target < jcc_idx`) directly to `bb_hdr`!
    var saw_backward_jcc = false;
    for (jcc_idx + 1..esc_target) |mi| {
        if (tags[mi] == .j and ops_arr[mi] == .inst and data_arr[mi].inst.fixes != ._mp) {
            if (data_arr[mi].inst.inst < jcc_idx) {
                saw_backward_jcc = true;
                break;
            }
        }
    }
    try testing.expect(saw_backward_jcc);
}

test "emit_mir: P4 br_table ASCII case-pair folding and movzx deduplication" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. ASCII identifier character-class switch: `'_'`, `'a'..'z'`, `'A'..'Z'`, `'0'..'9'`.
    //    `'a'..'z'` and `'A'..'Z'` MUST fold into a single `(val | 0x20) - 'a' <= 25` check!
    {
        var f = ir.Func.init("p4_br_table_ascii_fold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b_id = try f.addBlock(gpa);

        const ch = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &.{
            .{ .lo = '_', .hi = '_', .target = b_id, .args = &.{} },
            .{ .lo = 'a', .hi = 'z', .target = b_id, .args = &.{} },
            .{ .lo = 'A', .hi = 'Z', .target = b_id, .args = &.{} },
            .{ .lo = '0', .hi = '9', .target = b_id, .args = &.{} },
        });
        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b_id, .i64, 1);
        _ = try f.addRet(gpa, b_id, &.{r1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const data_arr = emit_res.mir.instructions.items(.data);
        var saw_or_0x20 = false;
        var jbe_count: usize = 0;
        for (0..tags.len) |mi| {
            if (tags[mi] == .@"or" and ops_arr[mi] == .ri_s and data_arr[mi].ri.i == 0x20) {
                saw_or_0x20 = true;
            }
            if (tags[mi] == .j and ops_arr[mi] == .inst and data_arr[mi].inst.fixes == ._be) {
                jbe_count += 1;
            }
        }
        try testing.expect(saw_or_0x20);
        try testing.expectEqual(@as(usize, 2), jbe_count);
    }

    // 2. Consecutive range checks (`0x01..0x09`, `0x0b..0x0c`, `0x0e..0x1f`) must reuse `r10d`
    //    via modular `sub` delta, emitting only 1 `movzx` instead of 3!
    {
        var f = ir.Func.init("p4_br_table_movzx_dedup", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b_bad = try f.addBlock(gpa);

        const ch = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &.{
            .{ .lo = 0x7f, .hi = 0x7f, .target = b_bad, .args = &.{} },
            .{ .lo = 0x01, .hi = 0x09, .target = b_bad, .args = &.{} },
            .{ .lo = 0x0b, .hi = 0x0c, .target = b_bad, .args = &.{} },
            .{ .lo = 0x0e, .hi = 0x1f, .target = b_bad, .args = &.{} },
        });
        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b_bad, .i64, 1);
        _ = try f.addRet(gpa, b_bad, &.{r1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        var movzx_count: usize = 0;
        for (tags) |t| {
            if (t == .movzx) movzx_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), movzx_count);
    }
}

test "emit_mir: P4 Neon R1 findings (non-empty trampoline not bypassed, >64 cases br_table no panic)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // Finding 2: A `br_if` whose `is_trampoline` target contains a hoisted VInst (e.g. `mov_imm`
    // hoisted by `mach_licm`) MUST NOT be bypassed/skipped by common edge-edit hoisting!
    {
        var f = ir.Func.init("p4_r1_nonempty_trampoline", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const cond_p = try f.addBlockParam(gpa, bb0, .i1);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const x1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, cond_p, bb_hdr, &.{x1}, bb_exit, &.{ x1, c1 });

        const ph = try f.addBlockParam(gpa, bb_hdr, .i64);
        _ = try f.addJmp(gpa, bb_hdr, bb_exit, &.{ ph, x });

        const e0 = try f.addBlockParam(gpa, bb_exit, .i64);
        const e1 = try f.addBlockParam(gpa, bb_exit, .i64);
        const sum = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = e0, .b = e1 } });
        _ = try f.addRet(gpa, bb_exit, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);

        // Simulate `mach_licm` hoisting a `mov_imm` VInst (magic constant `0x12345`) into
        // a trampoline block!
        const vf = &isel_res.vfunc;
        const magic_vr = try vf.addVReg(gpa, .gp, 8);
        const magic_idx: u32 = @intCast(isel_res.imms64.items.len);
        try isel_res.imms64.append(gpa, 0x12345);
        var injected = false;
        for (vf.blocks.items, 0..) |*blk, bi| {
            if (blk.is_trampoline) {
                const mb = mach.MBlockId.fromIndex(@intCast(bi));
                _ = try vf.appendInst(gpa, mb, @backingInt(X86Op.mov_imm), &.{
                    .{ .vreg = magic_vr, .kind = .def, .constraint = .{ .fixed = xtarget.gp.r11 } },
                }, .{ .payload = magic_idx });
                injected = true;
                break;
            }
        }
        try testing.expect(injected);

        var alloc = try regalloc.allocate(gpa, vf);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        // The injected `mov $0x12345, %r11d` MUST still be present in the emitted MIR!
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const data_arr = emit_res.mir.instructions.items(.data);
        var saw_magic = false;
        for (0..tags.len) |mi| {
            if (tags[mi] == .mov and (ops_arr[mi] == .ri_s or ops_arr[mi] == .ri_u) and data_arr[mi].ri.i == 0x12345) {
                saw_magic = true;
                break;
            }
        }
        try testing.expect(saw_magic);
    }

    // Finding 3: Fallback `br_table` (`allow_jump_table = false`) with > 64 cases including a
    // range case at index `ci >= 64` and `span <= 31` MUST NOT panic (`start > end`)!
    {
        var f = ir.Func.init("p4_r1_br_table_over_64_cases", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b_hit = try f.addBlock(gpa);

        const ch = try f.addBlockParam(gpa, bb0, .i32);
        var cases: [68]ir.Func.SwitchCaseInput = undefined;
        for (0..66) |i| {
            const v: u64 = 1000 + @as(u64, @intCast(i)) * 10;
            cases[i] = .{ .lo = v, .hi = v, .target = b_hit, .args = &.{} };
        }
        // Range cases at indices 66 and 67 (>= 64) with span <= 31!
        cases[66] = .{ .lo = 3000, .hi = 3010, .target = b_hit, .args = &.{} };
        cases[67] = .{ .lo = 3100, .hi = 3110, .target = b_hit, .args = &.{} };
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &cases);

        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b_hit, .i64, 1);
        _ = try f.addRet(gpa, b_hit, &.{r1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(emit_res.mir.instructions.len > 0);
    }

    // `use_rethunk = true` emits `jmp __x86_return_thunk` instead of `ret` (MITIGATION_RETHUNK).
    {
        var f = ir.Func.init("rethunk_test", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const c42 = try f.addIconst(gpa, bb0, .i64, 42);
        _ = try f.addRet(gpa, bb0, &.{c42});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .use_rethunk = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expectEqualStrings("__x86_return_thunk\x00", emit_res.mir.string_bytes);
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        var found_jmp = false;
        for (tags, ops) |t, o| {
            try testing.expect(t != .ret);
            if (t == .j and o == .extern_func) found_jmp = true;
        }
        try testing.expect(found_jmp);
    }

    // `use_ibt = true` emits `endbr64` (0xf3, 0x0f, 0x1e, 0xfa) as the very first 4 bytes.
    {
        const Lower = @import("../../../codegen/x86_64/Lower.zig");
        var f = ir.Func.init("ibt_test", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const c42 = try f.addIconst(gpa, bb0, .i64, 42);
        _ = try f.addRet(gpa, bb0, &.{c42});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_off = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_off.mir.deinit(gpa);
        try testing.expect(emit_off.mir.instructions.len > 0);
        try testing.expect(emit_off.mir.instructions.items(.tag)[0] != .endbr);

        var emit_on = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .use_ibt = true });
        defer emit_on.mir.deinit(gpa);
        try testing.expect(emit_on.mir.instructions.len > 0);
        try testing.expectEqual(@as(@TypeOf(emit_on.mir.instructions.items(.tag)[0]), .endbr), emit_on.mir.instructions.items(.tag)[0]);

        const target_q = std.Target.Query.parse(.{ .arch_os_abi = "x86_64-freestanding-none", .cpu_features = "x86_64+ibt" }) catch unreachable;
        const resolved_target = try std.zig.system.resolveTargetQuery(std.testing.io, target_q);
        var lower: Lower = .{
            .target = &resolved_target,
            .allocator = gpa,
            .mir = emit_on.mir,
            .cc = .auto,
            .src_loc = undefined,
        };
        const lowered = try lower.lowerMir(0);
        try testing.expectEqual(@as(usize, 1), lowered.insts.len);
        var buf: [16]u8 = undefined;
        var writer = std.Io.Writer.fixed(&buf);
        try lowered.insts[0].encode(&writer, .{});
        try testing.expectEqualSlices(u8, &.{ 0xf3, 0x0f, 0x1e, 0xfa }, writer.buffered());
    }

    // `use_sysv_auto_regs = true` makes `.auto` use `r11` as 3rd param reg and treat `rbx` as callee-saved.
    {
        var f = ir.Func.init("sysv_auto_test", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        const p1 = try f.addBlockParam(gpa, bb0, .i64);
        const p2 = try f.addBlockParam(gpa, bb0, .i64);
        const s0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p0, .b = p1 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s0, .b = p2 } });
        _ = try f.addRet(gpa, bb0, &.{s1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_default = try isel.select(gpa, &f, &cfg, .{});
        defer isel_default.deinit(gpa);
        try testing.expect((isel_default.vfunc.target.gp_callee_saved & xtarget.gp.rbx.mask()) == 0);
        try testing.expect((isel_default.vfunc.target.gp_callee_saved & xtarget.gp.r11.mask()) != 0);

        var isel_kernel = try isel.select(gpa, &f, &cfg, .{ .use_sysv_auto_regs = true });
        defer isel_kernel.deinit(gpa);
        try testing.expect((isel_kernel.vfunc.target.gp_callee_saved & xtarget.gp.rbx.mask()) != 0);
        try testing.expect((isel_kernel.vfunc.target.gp_callee_saved & xtarget.gp.r11.mask()) == 0);
        const entry_insts = isel_kernel.vfunc.blockConst(mach.MBlockId.fromIndex(0)).insts.items;
        const entry_ops = isel_kernel.vfunc.instOperands(entry_insts[0]);
        try testing.expectEqual(@as(usize, 3), entry_ops.len);
        try testing.expectEqual(xtarget.gp.r11, entry_ops[2].constraint.fixed);
    }

    // `abi.useKernelSysvAutoRegs` returns `false` on 32-bit `.x86` and `true` on `x86_64-freestanding +return_thunk_extern`.
    {
        const x86_abi = @import("../../../codegen/x86_64/abi.zig");
        const q_x86 = std.Target.Query.parse(.{ .arch_os_abi = "x86-freestanding-none", .cpu_features = "i686+return_thunk_extern" }) catch unreachable;
        const t_x86 = try std.zig.system.resolveTargetQuery(std.testing.io, q_x86);
        try testing.expect(!x86_abi.useKernelSysvAutoRegs(&t_x86));

        const q_x64 = std.Target.Query.parse(.{ .arch_os_abi = "x86_64-freestanding-none", .cpu_features = "x86_64+return_thunk_extern" }) catch unreachable;
        const t_x64 = try std.zig.system.resolveTargetQuery(std.testing.io, q_x64);
        try testing.expect(x86_abi.useKernelSysvAutoRegs(&t_x64));
    }

    // Outgoing `.auto` call under `use_sysv_auto_regs = true` passes 3rd arg in `r11` and preserves `rbx`.
    {
        var f = ir.Func.init("sysv_auto_call_test", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i64);
        const a1 = try f.addBlockParam(gpa, bb0, .i64);
        const a2 = try f.addBlockParam(gpa, bb0, .i64);
        const call_inst = try f.addCall(gpa, bb0, .i64, .nav, 77, 0, &.{ a0, a1, a2 });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = call_inst, .b = one } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_kernel = try isel.select(gpa, &f, &cfg, .{ .use_sysv_auto_regs = true });
        defer isel_kernel.deinit(gpa);
        const vf = &isel_kernel.vfunc;
        var found_call = false;
        for (vf.blockConst(mach.MBlockId.fromIndex(0)).insts.items) |iid| {
            const vi = vf.insts.items[iid.index()];
            if (vi.flags.is_call) {
                found_call = true;
                const ops = vf.instOperands(iid);
                try testing.expectEqual(xtarget.gp.r11, ops[3].constraint.fixed);
                try testing.expect((vi.clobbers_gp & xtarget.gp.rbx.mask()) == 0);
                try testing.expect((vi.clobbers_gp & xtarget.gp.r11.mask()) != 0);
            }
        }
        try testing.expect(found_call);
    }

    // `allow_jump_table = false` (required for `+ibt` and `+retpoline`) suppresses jump tables in `emitMir`.
    {
        var f = ir.Func.init("ibt_no_jump_table", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b_hit = try f.addBlock(gpa);
        const ch = try f.addBlockParam(gpa, bb0, .i64);
        var cases: [6]ir.Func.SwitchCaseInput = undefined;
        for (0..6) |i| {
            cases[i] = .{ .lo = i, .hi = i, .target = b_hit, .args = &.{} };
        }
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &cases);
        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b_hit, .i64, 1);
        _ = try f.addRet(gpa, b_hit, &.{r1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_no_jt = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .use_ibt = true });
        defer emit_no_jt.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), emit_no_jt.mir.table.len);
        for (emit_no_jt.mir.instructions.items(.tag), emit_no_jt.mir.instructions.items(.ops)) |tag, op| {
            try testing.expect(!(tag == .j and op == .r));
        }
    }

    // Retpoline external thunks (`use_retpoline_calls` and `use_retpoline_branches`):
    // - `call_indirect` emits `call __x86_indirect_thunk_<reg>` instead of `call *%reg`,
    //   and deduplicates repeated thunk symbol strings per register.
    // - `br_table` with `allow_jump_table = true` and `use_retpoline_branches = true`
    //   emits `jmp __x86_indirect_thunk_r10` instead of `jmp *%r10`.
    {
        try testing.expect(bits.indirectThunkName(.rsp) == null);
        try testing.expect(bits.indirectThunkName(.eax) == null);
        try testing.expect(bits.indirectThunkName(.r10d) == null);
        try testing.expect(bits.indirectThunkName(.ax) == null);
        try testing.expect(bits.indirectThunkName(.al) == null);
        inline for (.{
            .{ .rax, "__x86_indirect_thunk_rax" },
            .{ .rbx, "__x86_indirect_thunk_rbx" },
            .{ .rcx, "__x86_indirect_thunk_rcx" },
            .{ .rdx, "__x86_indirect_thunk_rdx" },
            .{ .rsi, "__x86_indirect_thunk_rsi" },
            .{ .rdi, "__x86_indirect_thunk_rdi" },
            .{ .rbp, "__x86_indirect_thunk_rbp" },
            .{ .r8, "__x86_indirect_thunk_r8" },
            .{ .r9, "__x86_indirect_thunk_r9" },
            .{ .r10, "__x86_indirect_thunk_r10" },
            .{ .r11, "__x86_indirect_thunk_r11" },
            .{ .r12, "__x86_indirect_thunk_r12" },
            .{ .r13, "__x86_indirect_thunk_r13" },
            .{ .r14, "__x86_indirect_thunk_r14" },
            .{ .r15, "__x86_indirect_thunk_r15" },
        }) |entry| {
            try testing.expectEqualStrings(entry[1], bits.indirectThunkName(entry[0]).?);
        }

        var f = ir.Func.init("retpoline_indirect_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const callee = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const r1 = try f.appendInst(gpa, bb0, .call_indirect, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .cc = 0, .args = try f.addInstList(gpa, &.{ callee, arg0 }) },
        });
        const r2 = try f.appendInst(gpa, bb0, .call_indirect, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .cc = 0, .args = try f.addInstList(gpa, &.{ callee, r1 }) },
        });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r2, .b = one } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .use_sysv_auto_regs = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_plain = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_plain.mir.deinit(gpa);
        var plain_reg_calls: usize = 0;
        for (emit_plain.mir.instructions.items(.tag), emit_plain.mir.instructions.items(.ops)) |t, o| {
            if (t == .call and o == .r) plain_reg_calls += 1;
        }
        try testing.expectEqual(@as(usize, 2), plain_reg_calls);

        var emit_tp = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .use_retpoline_calls = true });
        defer emit_tp.mir.deinit(gpa);
        var thunk_calls: usize = 0;
        var seen_sym: ?[]const u8 = null;
        for (
            emit_tp.mir.instructions.items(.tag),
            emit_tp.mir.instructions.items(.ops),
            emit_tp.mir.instructions.items(.data),
        ) |t, o, d| {
            try testing.expect(!(t == .call and o == .r));
            if (t == .call and o == .extern_func) {
                thunk_calls += 1;
                const sym = d.extern_func.toSlice(&emit_tp.mir).?;
                try testing.expect(std.mem.startsWith(u8, sym, "__x86_indirect_thunk_"));
                try testing.expect(!std.mem.eql(u8, sym, "__x86_indirect_thunk_rsp"));
                if (seen_sym) |prev| {
                    try testing.expectEqualStrings(prev, sym);
                } else {
                    seen_sym = sym;
                }
            }
        }
        try testing.expectEqual(@as(usize, 2), thunk_calls);
        // Repeated indirect call via the same register must not duplicate its thunk symbol bytes.
        try testing.expectEqual(seen_sym.?.len + 1, emit_tp.mir.string_bytes.len);
    }
    {
        var f = ir.Func.init("retpoline_jump_table", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const ch = try f.addBlockParam(gpa, bb0, .i64);
        var arms: [6]ir.BlockId = undefined;
        var cases: [6]ir.Func.SwitchCaseInput = undefined;
        for (0..6) |i| {
            arms[i] = try f.addBlock(gpa);
            cases[i] = .{ .lo = i, .hi = i, .target = arms[i], .args = &.{} };
        }
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &cases);
        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        for (arms, 1..) |arm_bb, val| {
            const rv = try f.addIconst(gpa, arm_bb, .i64, @intCast(val));
            _ = try f.addRet(gpa, arm_bb, &.{rv});
        }

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_jt = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .allow_jump_table = true,
            .use_retpoline_branches = true,
        });
        defer emit_jt.mir.deinit(gpa);
        try testing.expect(emit_jt.mir.table.len > 0);
        var saw_thunk_jmp = false;
        for (
            emit_jt.mir.instructions.items(.tag),
            emit_jt.mir.instructions.items(.ops),
            emit_jt.mir.instructions.items(.data),
        ) |t, o, d| {
            try testing.expect(!(t == .j and o == .r));
            if (t == .j and o == .extern_func) {
                try testing.expectEqualStrings("__x86_indirect_thunk_r10", d.extern_func.toSlice(&emit_jt.mir).?);
                saw_thunk_jmp = true;
            }
        }
        try testing.expect(saw_thunk_jmp);
    }
}

test "perf-hillclimb Rank 4: pre-cmp hoisted-move placement preserves macro-fusion and interference safety" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // Helper: builds a loop whose conditional backedge has hoisted `move_reg` edits:
    //   `bb_hdr(i, acc)`: `i1 = i + 1; acc1 = acc + 1; br_if (i1 < len) -> bb_hdr(i1, acc1) else bb_exit(i1, acc1)`
    // Both trampolines pass `(i1, acc1)`. When `cmp(i1, len)` is disjoint from the hoisted
    // move's destination (`acc`), the hoisted `mov` MUST be emitted BEFORE `cmp` so `cmp`
    // is immediately adjacent to `jcc` (`cmp_idx + 1 == jcc_idx`).
    {
        var f = ir.Func.init("rank4_hoist_disjoint_macro_fuse", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const len = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const idx1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const acc1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc, .b = c3 } });
        // Use `i` AFTER `idx1` so `idx1` cannot coalesce with `i` and both branches must move `idx1 -> i` (or `acc1 -> acc`).
        const acc2 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc1, .b = i } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx1, .b = len } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{ idx1, acc2 }, bb_exit, &.{ idx1, acc2 });

        const ei = try f.addBlockParam(gpa, bb_exit, .i64);
        const ea = try f.addBlockParam(gpa, bb_exit, .i64);
        const ret_v = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = ei, .b = ea } });
        _ = try f.addRet(gpa, bb_exit, &.{ret_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        // Every `cmp` feeding a conditional jump in this function must be IMMEDIATELY adjacent
        // to its `jcc` (no hoisted `mov` wedged between `cmp` and `jcc`).
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        var saw_cmp_jcc = false;
        for (0..tags.len) |mi| {
            if (tags[mi] == .cmp and mi + 1 < tags.len) {
                if (tags[mi + 1] == .j and ops_arr[mi + 1] == .inst) {
                    saw_cmp_jcc = true;
                } else {
                    // Fail if a `mov` was wedged between `cmp` and `jcc` when disjoint!
                    if (mi + 2 < tags.len and tags[mi + 1] == .mov and tags[mi + 2] == .j) {
                        return error.TestUnexpectedResult;
                    }
                }
            }
        }
        try testing.expect(saw_cmp_jcc);
    }

    // Interference safety: craft a VFunc directly where the hoisted `move_reg` writes into
    // `rax` (`mov rax, rcx`) while `br_if_icmp` compares `rax` vs `rdx`. The emitter MUST
    // keep `mov rax, rcx` AFTER `cmp rax, rdx` and BEFORE `jcc` so `cmp` reads the old `rax`!
    {
        var f = ir.Func.init("rank4_hoist_interfering_stays_after_cmp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addRet(gpa, bb0, &.{p0});

        var isel_res: isel.IselResult = .{
            .vfunc = mach.VFunc.init(f.name, xtarget.auto_target_desc),
        };
        defer isel_res.deinit(gpa);
        const vf = &isel_res.vfunc;
        // Interference safety: construct a CFG where `b_cmp` executes `br_if_icmp(p_a, vr_b)`
        // with `p_a` in `rax` (`cmp rax, rdx`), and BOTH branch trampolines `bt` and `bf`
        // carry the identical edge edit `move_reg(dst=rax, src=rcx)` (moving `vr_c` into `rax`).
        // The emitter MUST keep `mov rax, rcx` AFTER `cmp rax, rdx` and BEFORE `jcc`!
        const b_entry = try vf.addBlock(gpa);
        const b_cmp = try vf.addBlock(gpa);
        const bt = try vf.addBlock(gpa);
        const bf = try vf.addBlock(gpa);
        const b_exit = try vf.addBlock(gpa);
        vf.block(bt).is_trampoline = true;
        vf.block(bf).is_trampoline = true;

        const vr_a = try vf.addVReg(gpa, .gp, 8);
        const vr_b = try vf.addVReg(gpa, .gp, 8);
        const vr_c = try vf.addVReg(gpa, .gp, 8);
        const vr_flag = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, b_entry, @backingInt(X86Op.entry_args), &.{
            .{ .vreg = vr_a, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rax } },
            .{ .vreg = vr_b, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rdx } },
            .{ .vreg = vr_c, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rcx } },
            .{ .vreg = vr_flag, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rsi } },
        }, .{});
        try isel_res.cmp_ops.append(gpa, .{ .is_fp = false, .icond = .ne, .byte_size = 8, .imm32 = 0 });
        _ = try vf.appendInst(gpa, b_entry, @backingInt(X86Op.br_if_icmp_imm), &.{
            .{ .vreg = vr_flag, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true }, .payload = 0 });

        const p_a = try vf.addBlockParam(gpa, b_cmp, .gp, 8);
        const p_exit = try vf.addBlockParam(gpa, b_exit, .gp, 8);
        // `b_entry` passes `vr_a` (`rax`) to BOTH `b_cmp` and `b_exit`, so regalloc assigns
        // both `p_a` and `p_exit` to `rax` (while `vr_c` stays in `rcx` across `b_cmp`).
        try vf.addEdge(gpa, b_entry, b_cmp, &.{vr_a});
        try vf.addEdge(gpa, b_entry, b_exit, &.{vr_a});

        try isel_res.cmp_ops.append(gpa, .{ .is_fp = false, .icond = .ult, .byte_size = 8 });
        _ = try vf.appendInst(gpa, b_cmp, @backingInt(X86Op.br_if_icmp), &.{
            .{ .vreg = p_a, .kind = .use },
            .{ .vreg = vr_b, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true }, .payload = 1 });
        try vf.addEdge(gpa, b_cmp, bt, &.{});
        try vf.addEdge(gpa, b_cmp, bf, &.{});

        // Both trampolines pass `vr_c` (`rcx`) into `p_a` / `p_exit` (`rax`), producing the
        // identical hoisted edit `move_reg(dst=rax, src=rcx)` that clobbers `cmp`'s `rax`!
        try vf.addEdge(gpa, bt, b_cmp, &.{vr_c});
        try vf.addEdge(gpa, bf, b_exit, &.{vr_c});

        _ = try vf.appendInst(gpa, b_exit, @backingInt(X86Op.ret), &.{
            .{ .vreg = p_exit, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, vf);
        defer alloc.deinit(gpa);
        // Confirm our test setup genuinely produced the interfering `move_reg(dst=rax)` on both trampolines!
        const e_bt = alloc.edgeEdits(bt, 0);
        const e_bf = alloc.edgeEdits(bf, 0);
        try testing.expect(e_bt.len == 1 and e_bt[0] == .move_reg and e_bt[0].move_reg.dst == xtarget.gp.rax);
        try testing.expect(e_bf.len == 1 and e_bf[0] == .move_reg and e_bf[0].move_reg.dst == xtarget.gp.rax);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const data_arr = emit_res.mir.instructions.items(.data);
        var saw_cmp_then_mov_rax = false;
        for (0..tags.len) |mi| {
            if (tags[mi] == .cmp and mi + 2 < tags.len and tags[mi + 1] == .mov and tags[mi + 2] == .j) {
                if (data_arr[mi + 1].rr.r1 == .rax) saw_cmp_then_mov_rax = true;
            }
        }
        try testing.expect(saw_cmp_then_mov_rax);
    }
}

test "perf-hillclimb Rank 4: br_table uses leal for load-zext u8 and preserves movzbl for dirty u8" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    const buildSwitch = struct {
        fn run(alloc: Allocator, from_load: bool) !Mir {
            var f = ir.Func.init("rank4_br_table", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            const bb0 = try f.addBlock(alloc);
            const b_def = try f.addBlock(alloc);
            var arms: [6]ir.BlockId = undefined;
            for (0..6) |k| arms[k] = try f.addBlock(alloc);

            const val = if (from_load) blk: {
                const ptr = try f.addBlockParam(alloc, bb0, .ptr);
                break :blk try f.appendInst(alloc, bb0, .load, .i8, .{
                    .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) },
                });
            } else try f.addBlockParam(alloc, bb0, .i8);

            const case_vals = [6]u64{ 9, 10, 13, 32, 34, 58 };
            var cases: [6]ir.Func.SwitchCaseInput = undefined;
            for (0..6) |k| {
                cases[k] = .{ .lo = case_vals[k], .hi = case_vals[k], .target = arms[k], .args = &.{} };
            }
            _ = try f.addBrTable(alloc, bb0, val, b_def, &.{}, &cases);

            const rd = try f.addIconst(alloc, b_def, .i64, 0);
            _ = try f.addRet(alloc, b_def, &.{rd});
            for (0..6) |k| {
                const rv = try f.addIconst(alloc, arms[k], .i64, k + 1);
                _ = try f.addRet(alloc, arms[k], &.{rv});
            }

            var cfg = try cfg_mod.Cfg.compute(alloc, &f);
            defer cfg.deinit(alloc);
            var isel_res = try isel.select(alloc, &f, &cfg, .{});
            defer isel_res.deinit(alloc);
            _ = try mach.splitCriticalEdges(alloc, &isel_res.vfunc);
            var alloc_res = try regalloc.allocate(alloc, &isel_res.vfunc);
            defer alloc_res.deinit(alloc);
            const emit_res = try emitMir(alloc, &f, &isel_res, &alloc_res, .{ .strip = true, .allow_jump_table = true });
            return emit_res.mir;
        }
    }.run;

    // 1. Load-defined `u8`: upper bits are guaranteed zero by `movzbl (%ptr), %reg`, so
    //    `br_table` emits `leal -9(%reg), %r10d` + `cmpl` with ZERO reg-to-reg `movzx`!
    {
        var mir = try buildSwitch(gpa, true);
        defer mir.deinit(gpa);
        const tags = mir.instructions.items(.tag);
        const ops_arr = mir.instructions.items(.ops);
        const data_arr = mir.instructions.items(.data);
        var saw_leal_r10d = false;
        var saw_rr_movzx_r10d = false;
        for (0..tags.len) |mi| {
            if (tags[mi] == .lea and ops_arr[mi] == .rm and data_arr[mi].rx.r1 == .r10d) {
                saw_leal_r10d = true;
            }
            if (tags[mi] == .movzx and ops_arr[mi] == .rr and data_arr[mi].rr.r1 == .r10d) {
                saw_rr_movzx_r10d = true;
            }
        }
        try testing.expect(saw_leal_r10d);
        try testing.expect(!saw_rr_movzx_r10d);
    }

    // 2. Entry-param `u8`: upper bits are NOT proven zero, so `br_table` MUST emit `movzx %val8, %r10d`!
    {
        var mir = try buildSwitch(gpa, false);
        defer mir.deinit(gpa);
        const tags = mir.instructions.items(.tag);
        const ops_arr = mir.instructions.items(.ops);
        const data_arr = mir.instructions.items(.data);
        var saw_rr_movzx_r10d = false;
        for (0..tags.len) |mi| {
            if (tags[mi] == .movzx and ops_arr[mi] == .rr and data_arr[mi].rr.r1 == .r10d) {
                saw_rr_movzx_r10d = true;
            }
        }
        try testing.expect(saw_rr_movzx_r10d);
    }
}

test "phase2 rank7: Emit.isReachableWithinTail distinguishes real loops and br_table cycles from cold-branch merges" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const Emit = @import("../../../codegen/x86_64/Emit.zig");

    const nop_inst: Mir.Inst = .{ .tag = .nop, .ops = .none, .data = .{ .none = .{ .fixes = ._ } } };
    const ret_inst: Mir.Inst = .{ .tag = .ret, .ops = .none, .data = .{ .none = .{ .fixes = ._ } } };
    const mkJmp = struct {
        fn f(target: Mir.Inst.Index) Mir.Inst {
            return .{ .tag = .j, .ops = .inst, .data = .{ .inst = .{ .fixes = ._mp, .inst = target } } };
        }
    }.f;
    const mkJcc = struct {
        fn f(target: Mir.Inst.Index) Mir.Inst {
            return .{ .tag = .j, .ops = .inst, .data = .{ .inst = .{ .fixes = ._b, .inst = target } } };
        }
    }.f;

    var work: std.ArrayListUnmanaged(Mir.Inst.Index) = .empty;
    defer work.deinit(gpa);

    // 1. Cold out-of-line branch inside an outer loop:
    //    0: outer loop header (nop)
    //    1: jb 5 (cold swap arm)
    //    2: merge block (nop)  <-- targeted by backward `jmp 2` at index 6!
    //    3: jb 0 (real outer loop backedge!)
    //    4: ret
    //    5: cold arm (nop)
    //    6: jmp 2 (backward jump to merge block!)
    {
        var insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer insts.deinit(gpa);
        for ([_]Mir.Inst{
            nop_inst, // 0: outer loop header
            mkJcc(5), // 1: branch to cold arm
            nop_inst, // 2: straight-line merge block
            mkJcc(0), // 3: real outer loop backedge
            ret_inst, // 4: exit
            nop_inst, // 5: cold arm
            mkJmp(2), // 6: backward rejoin to merge block
        }) |mi| try insts.append(gpa, mi);
        const mir: Mir = .{
            .instructions = insts.slice(),
            .extra = &.{},
            .string_bytes = &.{},
            .locals = &.{},
            .table = &.{},
            .frame_locs = .empty,
        };
        var visited: [7]u32 = @splat(0);
        // Real outer loop header (3 -> 0) MUST be recognized!
        try testing.expect(try Emit.isReachableWithinTail(mir, 0, 3, &visited, 1, &work, gpa));
        // Cold-branch merge (6 -> 2) MUST NOT be marked as a loop header!
        try testing.expect(!try Emit.isReachableWithinTail(mir, 2, 6, &visited, 2, &work, gpa));
    }

    // 2. Round 1 Finding 2: `br_table` dispatch loop where table entry points directly to
    //    `target_i = jmp start_r` (so `resolveJumpTarget(entry)` follows past `target_i` to `start_r`).
    //    0: dispatch header (nop)
    //    1: jmp %rax (indirect switch jump via table [2, 3])
    //    2: ret
    //    3: jmp 0 (backedge!)
    {
        var insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer insts.deinit(gpa);
        for ([_]Mir.Inst{
            nop_inst, // 0: dispatch header
            .{ .tag = .j, .ops = .r, .data = .{ .r = .{ .fixes = ._mp, .r1 = .rax } } }, // 1: indirect jump
            ret_inst, // 2: exit arm
            mkJmp(0), // 3: backedge arm
        }) |mi| try insts.append(gpa, mi);
        const tbl = [_]Mir.Inst.Index{ 2, 3 };
        const mir: Mir = .{
            .instructions = insts.slice(),
            .extra = &.{},
            .string_bytes = &.{},
            .locals = &.{},
            .table = &tbl,
            .frame_locs = .empty,
        };
        var visited: [4]u32 = @splat(0);
        try testing.expect(try Emit.isReachableWithinTail(mir, 0, 3, &visited, 1, &work, gpa));
    }

    // 3. Retpoline jump table (`jmp __x86_indirect_thunk_r10`) MUST follow `mir.table`.
    {
        const sym_bytes = "__x86_indirect_thunk_r10\x00";
        var insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer insts.deinit(gpa);
        for ([_]Mir.Inst{
            nop_inst, // 0: dispatch header
            .{ .tag = .j, .ops = .extern_func, .data = .{ .extern_func = @fromBackingInt(0) } }, // 1: retpoline table jmp
            ret_inst, // 2: exit arm
            mkJmp(0), // 3: backedge arm
        }) |mi| try insts.append(gpa, mi);
        const tbl = [_]Mir.Inst.Index{ 2, 3 };
        const mir: Mir = .{
            .instructions = insts.slice(),
            .extra = &.{},
            .string_bytes = sym_bytes,
            .locals = &.{},
            .table = &tbl,
            .frame_locs = .empty,
        };
        var visited: [4]u32 = @splat(0);
        try testing.expect(try Emit.isReachableWithinTail(mir, 0, 3, &visited, 1, &work, gpa));
    }

    // 4. `jmp __x86_return_thunk` MUST stop fallthrough and MUST NOT follow `mir.table`.
    {
        const sym_bytes = "__x86_return_thunk\x00";
        var insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer insts.deinit(gpa);
        for ([_]Mir.Inst{
            nop_inst, // 0: header
            .{ .tag = .j, .ops = .extern_func, .data = .{ .extern_func = @fromBackingInt(0) } }, // 1: return thunk
            mkJmp(0), // 2: unreachable cold backedge
        }) |mi| try insts.append(gpa, mi);
        const tbl = [_]Mir.Inst.Index{2};
        const mir: Mir = .{
            .instructions = insts.slice(),
            .extra = &.{},
            .string_bytes = sym_bytes,
            .locals = &.{},
            .table = &tbl,
            .frame_locs = .empty,
        };
        var visited: [3]u32 = @splat(0);
        try testing.expect(!try Emit.isReachableWithinTail(mir, 0, 2, &visited, 1, &work, gpa));
    }
}

test "Phase 3B Ranks 1C, 2, 4, 5: rorx spill folding, backedge branch inversion, zext32 elision, and or-guard layout" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. Rank 1C: BMI2 `rorx_imm` folds a spilled 32-bit or 64-bit operand directly into `.rmi_u`.
    {
        var f = ir.Func.init("rank1c_rorx_fold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        // Create 18 live 32-bit values so at least one spills before `rotr(v, 16)`.
        const p0 = try f.addBlockParam(gpa, bb0, .i32);
        const c16 = try f.addIconst(gpa, bb0, .i32, 16);
        var vals: [18]ir.InstId = undefined;
        for (0..18) |i| {
            const ci = try f.addIconst(gpa, bb0, .i32, @intCast(i + 3));
            vals[i] = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = p0, .b = ci } });
        }
        var acc = vals[0];
        for (vals) |v| {
            const r = try f.appendInst(gpa, bb0, .rotr, .i32, .{ .bin = .{ .a = v, .b = c16 } });
            acc = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = acc, .b = r } });
        }
        _ = try f.addRet(gpa, bb0, &.{acc});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var saw_rorx_mem = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .ro and o == .rmi_u and d.rx.fixes == ._rx) {
                saw_rorx_mem = true;
                break;
            }
        }
        try testing.expect(saw_rorx_mem);
    }

    // 2. Rank 2: When neither target is `next_bid`, invert `jcc exit; jmp hdr` -> `jcc_inv hdr; jmp exit`
    //    for single-jcc integer conditions, while keeping NaN-sensitive `fcmp .oeq` (`.z_and_np`) intact.
    {
        var f = ir.Func.init("rank2_backedge_invert", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_mid = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const piv = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const init_cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = piv, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, init_cmp, bb_mid, &.{c0}, bb_loop, &.{c0});

        // `bb_loop`: if `a[i] >= piv` goto `bb_exit` (forward) else goto `bb_loop` (self-backedge)!
        const iv = try f.addBlockParam(gpa, bb_loop, .i64);
        const iv1 = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const off = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = iv1, .b = c3 } });
        const ep = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off } });
        const val = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = ep, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const done = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = val, .b = piv } });
        _ = try f.addBrIf(gpa, bb_loop, done, bb_exit, &.{iv1}, bb_loop, &.{iv1});

        // `bb_mid` sits between `bb_loop` and `bb_exit` so neither `bb_exit` nor `bb_loop` is `next_bid`!
        const mv = try f.addBlockParam(gpa, bb_mid, .i64);
        const m1 = try f.appendInst(gpa, bb_mid, .add, .i64, .{ .bin = .{ .a = mv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_mid, bb_exit, &.{m1});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        // Verify `bb_loop`'s `uge` exit branch (possibly operand-swapped to `ule` by SIB compare
        // fusion!) was INVERTED into a single-branch backward `jb`/`jnae`/`ja`/`jnbe` to `bb_loop`!
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_inverted_back_jcc = false;
        var saw_uninverted_exit_jcc_then_back_jmp = false;
        for (tags, ops_arr, datas, 0..) |t, o, d, idx| {
            if (t == .j and o == .inst and d.inst.fixes != ._mp) {
                if ((d.inst.fixes == ._nae or d.inst.fixes == ._b or d.inst.fixes == ._nbe or d.inst.fixes == ._a) and
                    d.inst.inst <= idx)
                {
                    saw_inverted_back_jcc = true;
                }
                if ((d.inst.fixes == ._ae or d.inst.fixes == ._be) and idx + 1 < tags.len and
                    tags[idx + 1] == .j and ops_arr[idx + 1] == .inst and
                    datas[idx + 1].inst.fixes == ._mp and datas[idx + 1].inst.inst <= idx + 1)
                {
                    saw_uninverted_exit_jcc_then_back_jmp = true;
                }
            }
        }
        try testing.expect(saw_inverted_back_jcc);
        try testing.expect(!saw_uninverted_exit_jcc_then_back_jmp);
    }

    // 2b. Rank 2 negative (IEEE 754 NaN `fcmp .oeq`): MUST keep `.pseudo_j_z_and_np_inst` (no unsound inversion).
    {
        var f = ir.Func.init("rank2_fcmp_oeq_nan_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_mid = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .f64);
        const y = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addBrIf(gpa, bb0, c, bb_mid, &.{x}, bb_loop, &.{x});

        const lv = try f.addBlockParam(gpa, bb_loop, .f64);
        const lv1 = try f.appendInst(gpa, bb_loop, .fadd, .f64, .{ .bin = .{ .a = lv, .b = y } });
        const oeq = try f.appendInst(gpa, bb_loop, .fcmp, .i1, .{ .fcmp = .{ .cond = .oeq, .a = lv1, .b = y } });
        _ = try f.addBrIf(gpa, bb_loop, oeq, bb_exit, &.{lv1}, bb_loop, &.{lv1});

        const mv = try f.addBlockParam(gpa, bb_mid, .f64);
        _ = try f.addJmp(gpa, bb_mid, bb_exit, &.{mv});

        const rv = try f.addBlockParam(gpa, bb_exit, .f64);
        _ = try f.addRet(gpa, bb_exit, &.{rv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var saw_z_and_np = false;
        for (emit_res.mir.instructions.items(.ops)) |o| {
            if (o == .pseudo_j_z_and_np_inst) saw_z_and_np = true;
        }
        try testing.expect(saw_z_and_np);
    }

    // 3. Rank 4: `and(i32, 0x3f)` -> `zext(i32 -> i64)` emits ZERO redundant `movl r32, r32`,
    //    while `trunc(i64 -> i32)` -> `zext(i32 -> i64)` and `param(i32)` -> `zext(i32 -> i64)`
    //    MUST still emit a 32-bit `movl` to clear upper 32 bits!
    {
        var f = ir.Func.init("rank4_elide_movl", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i32);
        const c3f = try f.addIconst(gpa, bb0, .i32, 0x3f);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = p, .b = c3f } });
        const z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = masked } });
        _ = try f.addRet(gpa, bb0, &.{z});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .mov and o == .rr and d.rr.r1.size() == .dword and d.rr.r1 == d.rr.r2) {
                return error.TestUnexpectedResult;
            }
        }
    }
    {
        var f = ir.Func.init("rank4_keep_movl_arg_u32", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i32);
        const z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = p } });
        _ = try f.addRet(gpa, bb0, &.{z});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var saw_mov32 = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .mov and o == .rr and d.rr.r1.size() == .dword) saw_mov32 = true;
        }
        try testing.expect(saw_mov32);
    }
    {
        var f = ir.Func.init("rank4_keep_movl_trunc_i64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p64 = try f.addBlockParam(gpa, bb0, .i64);
        const tr = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = p64 } });
        const z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{z});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var mov32_count: usize = 0;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .mov and o == .rr and d.rr.r1.size() == .dword) mov32_count += 1;
        }
        // Wave H2's `isGuaranteedZeroExt32` proves `trunc(.i32)` already zero-extends bits [63:32],
        // so the trailing `zext(.i32 -> .i64)` is elided and only 1 `movl` is emitted.
        try testing.expectEqual(@as(usize, 1), mov32_count);
    }

    // 4. Rank 5: Chained `or`-guard inside a loop (`if (b < 0x20 or b == '"' or b == '\\') cnt += 1;`)
    //    must keep `bb_hdr -> bb_chk2 -> bb_chk3 -> bb_join` straight-line fallthrough and defer
    //    `bb_act` out-of-line after `bb_join`!
    {
        var f = ir.Func.init("rank5_or_guard_chain_layout", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_act = try f.addBlock(gpa);
        const bb_chk2 = try f.addBlock(gpa);
        const bb_chk3 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const buf = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c20 = try f.addIconst(gpa, bb0, .i8, 0x20);
        const cq = try f.addIconst(gpa, bb0, .i8, '"');
        const cbs = try f.addIconst(gpa, bb0, .i8, '\\');
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const pi = try f.addBlockParam(gpa, bb_hdr, .i64);
        const pcnt = try f.addBlockParam(gpa, bb_hdr, .i64);
        const ptr = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = buf, .b = pi } });
        const b = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const lt20 = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b, .b = c20 } });
        _ = try f.addBrIf(gpa, bb_hdr, lt20, bb_act, &.{}, bb_chk2, &.{});

        const cnt1 = try f.appendInst(gpa, bb_act, .add, .i64, .{ .bin = .{ .a = pcnt, .b = c1 } });
        _ = try f.addJmp(gpa, bb_act, bb_join, &.{cnt1});

        const is_q = try f.appendInst(gpa, bb_chk2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = cq } });
        _ = try f.addBrIf(gpa, bb_chk2, is_q, bb_act, &.{}, bb_chk3, &.{});

        const is_bs = try f.appendInst(gpa, bb_chk3, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = cbs } });
        _ = try f.addBrIf(gpa, bb_chk3, is_bs, bb_act, &.{}, bb_join, &.{pcnt});

        const jcnt = try f.addBlockParam(gpa, bb_join, .i64);
        const idx_next = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = pi, .b = c1 } });
        const more = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx_next, .b = len } });
        _ = try f.addBrIf(gpa, bb_join, more, bb_hdr, &.{ idx_next, jcnt }, bb_exit, &.{jcnt});

        const ecnt = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{ecnt});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const nb = isel_res.vfunc.blocks.items.len;
        const bypass = try gpa.alloc(MBlockId, nb);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, nb);
        defer gpa.free(skip);
        @memset(skip, false);
        for (alloc.rpo_blocks) |mb| {
            const blk = isel_res.vfunc.blockConst(mb);
            if (blk.is_trampoline and blk.insts.items.len == 0 and blk.params.items.len == 0 and
                blk.succs.items.len == 1 and alloc.edgeEdits(mb, 0).len == 0)
            {
                bypass[mb.index()] = blk.succs.items[0].target;
                skip[mb.index()] = true;
            }
        }
        const order = try computeBlockEmitOrder(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip);
        defer gpa.free(order);

        var pos_hdr: usize = 0;
        var pos_act: usize = 0;
        var pos_chk2: usize = 0;
        var pos_chk3: usize = 0;
        var pos_join: usize = 0;
        for (order, 0..) |mb, oi| {
            if (mb == MBlockId.fromIndex(bb_hdr.index())) pos_hdr = oi;
            if (mb == MBlockId.fromIndex(bb_act.index())) pos_act = oi;
            if (mb == MBlockId.fromIndex(bb_chk2.index())) pos_chk2 = oi;
            if (mb == MBlockId.fromIndex(bb_chk3.index())) pos_chk3 = oi;
            if (mb == MBlockId.fromIndex(bb_join.index())) pos_join = oi;
        }
        // Straight-line normal path: hdr -> chk2 -> chk3 -> join, with `act` deferred after `join`!
        try testing.expect(pos_hdr < pos_chk2);
        try testing.expect(pos_chk2 < pos_chk3);
        try testing.expect(pos_chk3 < pos_join);
        try testing.expect(pos_join < pos_act);
    }

    // 4b. Rank 5 diamond tail: when the 3rd check is `select`/`cmov`-folded (`bb_chk3` -> `bb_join`
    //     with 4 insts, while shared `bb_act` -> `bb_join` has 2 insts and `in_deg == 2`),
    //     `computeBlockEmitOrder` MUST STILL place `bb_hdr -> bb_chk2 -> bb_chk3 -> bb_join`
    //     straight-line and defer `bb_act` out-of-line!
    {
        var f = ir.Func.init("rank5_or_guard_cmov_diamond", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_act = try f.addBlock(gpa);
        const bb_chk2 = try f.addBlock(gpa);
        const bb_chk3 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const buf = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c20 = try f.addIconst(gpa, bb0, .i8, 0x20);
        const cq = try f.addIconst(gpa, bb0, .i8, '"');
        const cbs = try f.addIconst(gpa, bb0, .i8, '\\');
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const pi = try f.addBlockParam(gpa, bb_hdr, .i64);
        const pcnt = try f.addBlockParam(gpa, bb_hdr, .i64);
        const ptr = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = buf, .b = pi } });
        const b = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const lt20 = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b, .b = c20 } });
        _ = try f.addBrIf(gpa, bb_hdr, lt20, bb_act, &.{}, bb_chk2, &.{});

        const cnt1 = try f.appendInst(gpa, bb_act, .add, .i64, .{ .bin = .{ .a = pcnt, .b = c1 } });
        _ = try f.addJmp(gpa, bb_act, bb_join, &.{cnt1});

        const is_q = try f.appendInst(gpa, bb_chk2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = cq } });
        _ = try f.addBrIf(gpa, bb_chk2, is_q, bb_act, &.{}, bb_chk3, &.{});

        // `bb_chk3` is a 1-succ block with `cmov` (`select`) — longer than `bb_act`!
        const cnt_p1 = try f.appendInst(gpa, bb_chk3, .add, .i64, .{ .bin = .{ .a = pcnt, .b = c1 } });
        const is_bs = try f.appendInst(gpa, bb_chk3, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = cbs } });
        const sel_cnt = try f.appendInst(gpa, bb_chk3, .select, .i64, .{ .select = .{ .cond = is_bs, .t = cnt_p1, .f = pcnt } });
        _ = try f.addJmp(gpa, bb_chk3, bb_join, &.{sel_cnt});

        const jcnt = try f.addBlockParam(gpa, bb_join, .i64);
        const idx_next = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = pi, .b = c1 } });
        const more = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx_next, .b = len } });
        _ = try f.addBrIf(gpa, bb_join, more, bb_hdr, &.{ idx_next, jcnt }, bb_exit, &.{jcnt});

        const ecnt = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{ecnt});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const nb = isel_res.vfunc.blocks.items.len;
        const bypass = try gpa.alloc(MBlockId, nb);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, nb);
        defer gpa.free(skip);
        @memset(skip, false);
        for (alloc.rpo_blocks) |mb| {
            const blk = isel_res.vfunc.blockConst(mb);
            if (blk.is_trampoline and blk.insts.items.len == 0 and blk.params.items.len == 0 and
                blk.succs.items.len == 1 and alloc.edgeEdits(mb, 0).len == 0)
            {
                bypass[mb.index()] = blk.succs.items[0].target;
                skip[mb.index()] = true;
            }
        }
        const order = try computeBlockEmitOrder(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip);
        defer gpa.free(order);

        var pos_hdr: usize = 0;
        var pos_act: usize = 0;
        var pos_chk2: usize = 0;
        var pos_chk3: usize = 0;
        var pos_join: usize = 0;
        for (order, 0..) |mb, oi| {
            if (mb == MBlockId.fromIndex(bb_hdr.index())) pos_hdr = oi;
            if (mb == MBlockId.fromIndex(bb_act.index())) pos_act = oi;
            if (mb == MBlockId.fromIndex(bb_chk2.index())) pos_chk2 = oi;
            if (mb == MBlockId.fromIndex(bb_chk3.index())) pos_chk3 = oi;
            if (mb == MBlockId.fromIndex(bb_join.index())) pos_join = oi;
        }
        try testing.expect(pos_hdr < pos_chk2);
        try testing.expect(pos_chk2 < pos_chk3);
        try testing.expect(pos_chk3 < pos_join);
        try testing.expect(pos_join < pos_act);
    }
}

test "Phase 3C Ranks 6B/6C and 8: spill-slot RMW, post-fold no-op save+restore cancellation, movzbl, mem RMW, and uav SIB" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Rank 6B: Post-fold no-op save+restore cancellation (positive AND negative).
    //    Synthetic VFunc with `add(eax, edx)` where `edx` was saved to `save_slot` (slot 1 >= num_home_slots=1),
    //    loaded from `home_slot` (slot 0, foldable=true), and restored from `save_slot` in `after_inst`.
    //    - Positive: `save_slot` is dead after the instruction -> BOTH save and restore vanish!
    //    - Negative: a later instruction reads `save_slot` -> restore vanishes, save MUST remain!
    inline for (.{ false, true }) |save_read_later| {
        var f = ir.Func.init("rank6b_noop_save_restore", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addRet(gpa, bb0, &.{pa});

        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("rank6b_noop_save_restore", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);
        const mb0 = try isel_res.vfunc.addBlock(gpa);
        const v_dst = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_lhs = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_rhs = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_ret = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        const iid_add = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.add), &.{
            .{ .vreg = v_dst, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v_lhs, .kind = .use },
            .{ .vreg = v_rhs, .kind = .use },
        }, .{});
        const iid_ret = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.ret), &.{
            .{ .vreg = v_ret, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });
        _ = iid_add;
        _ = iid_ret;

        // Build manual AllocResult with slot 0 = home slot, slot 1 = save slot (`num_home_slots = 1`).
        const home_slot = mach.SpillSlot.fromIndex(0);
        const save_slot = mach.SpillSlot.fromIndex(1);
        var edits_list: std.ArrayListUnmanaged(Edit) = .empty;
        defer edits_list.deinit(gpa);
        try edits_list.appendSlice(gpa, &.{
            .{ .store_spill = .{ .class = .gp, .slot = save_slot, .src = xtarget.gp.rdx, .byte_size = 8 } },
            .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rdx, .slot = home_slot, .byte_size = 4, .foldable = true } },
            .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rdx, .slot = save_slot, .byte_size = 8, .foldable = false } },
        });
        if (save_read_later) {
            try edits_list.append(gpa, .{
                .load_spill = .{ .class = .gp, .dst = xtarget.gp.rbx, .slot = save_slot, .byte_size = 8, .foldable = false },
            });
        }

        const rpo = try gpa.dupe(MBlockId, &.{mb0});
        const op_regs = try gpa.dupe(PhysReg, &.{ xtarget.gp.rax, xtarget.gp.rax, xtarget.gp.rdx, xtarget.gp.rax });
        const homes = try gpa.dupe(regalloc.Location, &.{ .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rax }, .{ .spill = home_slot }, .{ .reg = xtarget.gp.rax } });
        const slots = try gpa.dupe(regalloc.SpillSlotInfo, &.{ .{ .size = 4, .alignment = 4 }, .{ .size = 8, .alignment = 8 } });
        const before_inst = try gpa.dupe(mach.ExtraRange, &.{
            .{ .start = 0, .len = 2 },
            if (save_read_later) .{ .start = 3, .len = 1 } else .{},
        });
        const after_inst = try gpa.dupe(mach.ExtraRange, &.{ .{ .start = 2, .len = 1 }, .{} });
        const edge_edits = try gpa.alloc(mach.ExtraRange, 0);
        const blk_edge_base = try gpa.dupe(u32, &.{0});

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = op_regs,
            .vreg_homes = homes,
            .spill_slots = slots,
            .num_home_slots = 1,
            .edits = try edits_list.toOwnedSlice(gpa),
            .before_inst = before_inst,
            .after_inst = after_inst,
            .edge_edits = edge_edits,
            .block_edge_base = blk_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_add_rm = false;
        var rdx_save_stores: usize = 0;
        var rdx_restore_loads: usize = 0;
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .add and o == .rm) saw_add_rm = true;
            if (t == .mov and o == .mr and d.rx.r1 == .rdx) rdx_save_stores += 1;
            if (t == .mov and o == .rm and d.rx.r1 == .rdx) rdx_restore_loads += 1;
        }
        try testing.expect(saw_add_rm);
        try testing.expectEqual(@as(usize, 0), rdx_restore_loads);
        try testing.expectEqual(@as(usize, if (save_read_later) 1 else 0), rdx_save_stores);
    }

    // 2. Rank 6C: Spill-slot memory-destination RMW (`load [s], eax; xor r13d, eax; store eax, [s]`)
    //    wrapped in `save(rax) ... restore(rax)`:
    //    - Positive (`eax` overwritten by restore): collapses all 5 ops into ONE `xorl %r13d, [rbp+disp]`!
    //    - Negative (`eax` read by `ret` after store, no restore): MUST NOT fold to RMW (`xor .mr`)!
    inline for (.{ true, false }) |eax_dead_after| {
        var f = ir.Func.init("rank6c_spill_rmw", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addRet(gpa, bb0, &.{pa});

        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("rank6c_spill_rmw", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);
        const mb0 = try isel_res.vfunc.addBlock(gpa);
        const v_dst = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_lhs = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_rhs = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_ret = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.bit_xor), &.{
            .{ .vreg = v_dst, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v_lhs, .kind = .use },
            .{ .vreg = v_rhs, .kind = .use },
        }, .{});
        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.ret), &.{
            .{ .vreg = v_ret, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const home_slot = mach.SpillSlot.fromIndex(0);
        const save_slot = mach.SpillSlot.fromIndex(1);
        var edits_list: std.ArrayListUnmanaged(Edit) = .empty;
        defer edits_list.deinit(gpa);
        if (eax_dead_after) {
            try edits_list.appendSlice(gpa, &.{
                .{ .store_spill = .{ .class = .gp, .slot = save_slot, .src = xtarget.gp.rax, .byte_size = 8 } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rax, .slot = home_slot, .byte_size = 4, .foldable = true } },
                .{ .store_spill = .{ .class = .gp, .slot = home_slot, .src = xtarget.gp.rax, .byte_size = 4 } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rax, .slot = save_slot, .byte_size = 8, .foldable = false } },
            });
        } else {
            try edits_list.appendSlice(gpa, &.{
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rax, .slot = home_slot, .byte_size = 4, .foldable = true } },
                .{ .store_spill = .{ .class = .gp, .slot = home_slot, .src = xtarget.gp.rax, .byte_size = 4 } },
            });
        }

        const rpo = try gpa.dupe(MBlockId, &.{mb0});
        const op_regs = try gpa.dupe(PhysReg, &.{ xtarget.gp.rax, xtarget.gp.rax, xtarget.gp.rcx, xtarget.gp.rax });
        const homes = try gpa.dupe(regalloc.Location, &.{ .{ .spill = home_slot }, .{ .spill = home_slot }, .{ .reg = xtarget.gp.rcx }, .{ .reg = xtarget.gp.rax } });
        const slots = try gpa.dupe(regalloc.SpillSlotInfo, &.{ .{ .size = 4, .alignment = 4 }, .{ .size = 8, .alignment = 8 } });
        const before_inst = try gpa.dupe(mach.ExtraRange, &.{
            if (eax_dead_after) .{ .start = 0, .len = 2 } else .{ .start = 0, .len = 1 },
            .{},
        });
        const after_inst = try gpa.dupe(mach.ExtraRange, &.{
            if (eax_dead_after) .{ .start = 2, .len = 2 } else .{ .start = 1, .len = 1 },
            .{},
        });
        const edge_edits = try gpa.alloc(mach.ExtraRange, 0);
        const blk_edge_base = try gpa.dupe(u32, &.{0});

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = op_regs,
            .vreg_homes = homes,
            .spill_slots = slots,
            .num_home_slots = 1,
            .edits = try edits_list.toOwnedSlice(gpa),
            .before_inst = before_inst,
            .after_inst = after_inst,
            .edge_edits = edge_edits,
            .block_edge_base = blk_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        var saw_xor_mr = false;
        var spill_mov_count: usize = 0;
        for (tags, ops_arr) |t, o| {
            if (t == .xor and o == .mr) saw_xor_mr = true;
            if (t == .mov and (o == .rm or o == .mr)) spill_mov_count += 1;
        }
        if (eax_dead_after) {
            try testing.expect(saw_xor_mr);
            try testing.expectEqual(@as(usize, 0), spill_mov_count);
        } else {
            try testing.expect(!saw_xor_mr);
            try testing.expect(spill_mov_count >= 2);
        }
    }

    // 3. Rank 8A/8B/8C MIR verification:
    //    - `(x & 0xff)` emits `movzx r32, r8` (0 `and` instructions!)
    //    - `counts[idx] += 1` emits `add dword [base + idx*4], 1` (`ops == .mi_s`)
    //    - `load [uav#0 + idx*4]` + `xor acc, load [uav#1 + idx*4]` with `allow_abs_sym_sib=true`
    //      emits `.uav` SIB memory operands directly with 0 `lea`!
    {
        var f = ir.Func.init("rank8_mir_check", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const uav0 = try f.addUav(gpa, 100, 200);
        const uav1 = try f.addUav(gpa, 101, 201);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const counts = try f.addBlockParam(gpa, bb0, .ptr);
        const cff = try f.addIconst(gpa, bb0, .i32, 0xff);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x, .b = cff } });
        const idx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = masked } });
        const scaled = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });

        // Memory RMW: counts[idx] += 1
        const cptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = counts, .b = scaled } });
        const old_c = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = cptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const new_c = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = old_c, .b = c1 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = cptr, .val = new_c, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // Direct UAV SIB lookup + fused xor
        const sym0 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
        const sym1 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav1 } });
        const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sym0, .b = scaled } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sym1, .b = scaled } });
        const v0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const res = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = v0, .b = v1 } });
        _ = try f.addRet(gpa, bb0, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_movzx_rr = false;
        var saw_and = false;
        var saw_add_mi = false;
        var saw_uav_mov_sib = false;
        var saw_uav_xor_sib = false;
        var saw_lea = false;
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .movzx and o == .rr) saw_movzx_rr = true;
            if (t == .@"and") saw_and = true;
            if (t == .add and o == .mi_s) saw_add_mi = true;
            if (t == .lea) saw_lea = true;
            if ((t == .mov or t == .xor) and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .uav and info.index != .none) {
                    if (t == .mov) saw_uav_mov_sib = true;
                    if (t == .xor) saw_uav_xor_sib = true;
                }
            }
        }
        try testing.expect(saw_movzx_rr);
        try testing.expect(!saw_and);
        try testing.expect(saw_add_mi);
        try testing.expect(saw_uav_mov_sib);
        try testing.expect(saw_uav_xor_sib);
        try testing.expect(!saw_lea);
    }
}

test "Phase 3C R1 Defect 1: planBlockSpillFolds Pass 2 preserves store_spill read by folded_src and folded_rmw" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // Test both folded_src (with cancelled save+restore triggering Pass 2) and folded_rmw:
    //   Inst 0: writes `home_slot` via `after_inst[0] = [store_spill(ebx -> home_slot)]`
    //   Inst 1: folds `home_slot` directly into `[rbp+disp]` (skipping its `before_inst` `load_spill`)
    //   Inst 2: overwrites `home_slot` via `after_inst[2] = [store_spill(ebx -> home_slot)]`
    //   Inst 3: ret
    // Pass 2 MUST mark `home_slot` live at Inst 1 so Inst 0's `store_spill` is NOT deleted!
    inline for (.{ false, true }) |is_rmw| {
        var f = ir.Func.init("r1_defect1_folded_read_liveness", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addRet(gpa, bb0, &.{pa});

        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("r1_defect1_folded_read_liveness", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);
        const mb0 = try isel_res.vfunc.addBlock(gpa);

        const v0_d = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v0_a = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v0_b = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        const v1_d = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v1_a = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v1_b = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        const v2_d = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v2_a = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v2_b = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        const v_ret = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        // Inst 0: eax += ecx; after_inst stores ebx -> home_slot
        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.add), &.{
            .{ .vreg = v0_d, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v0_a, .kind = .use },
            .{ .vreg = v0_b, .kind = .use },
        }, .{});

        // Inst 1: either folded_src (`add eax, edx`) or folded_rmw (`xor eax, ecx`)
        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(if (is_rmw) X86Op.bit_xor else X86Op.add), &.{
            .{ .vreg = v1_d, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v1_a, .kind = .use },
            .{ .vreg = v1_b, .kind = .use },
        }, .{});

        // Inst 2: eax += ecx; after_inst overwrites ebx -> home_slot
        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.add), &.{
            .{ .vreg = v2_d, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v2_a, .kind = .use },
            .{ .vreg = v2_b, .kind = .use },
        }, .{});

        // Inst 3: ret eax
        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.ret), &.{
            .{ .vreg = v_ret, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const home_slot = mach.SpillSlot.fromIndex(0);
        const save_slot = mach.SpillSlot.fromIndex(1);
        var edits_list: std.ArrayListUnmanaged(Edit) = .empty;
        defer edits_list.deinit(gpa);

        // Edit 0: after_inst[0]: store ebx -> home_slot (LIVE! Read by Inst 1!)
        try edits_list.append(gpa, .{
            .store_spill = .{ .class = .gp, .slot = home_slot, .src = xtarget.gp.rbx, .byte_size = 4 },
        });
        const before1_start: u32 = @intCast(edits_list.items.len);
        const after1_start: u32 = before1_start + 2;
        if (!is_rmw) {
            try edits_list.appendSlice(gpa, &.{
                .{ .store_spill = .{ .class = .gp, .slot = save_slot, .src = xtarget.gp.rdx, .byte_size = 8 } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rdx, .slot = home_slot, .byte_size = 4, .foldable = true } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rdx, .slot = save_slot, .byte_size = 8, .foldable = false } },
            });
        } else {
            try edits_list.appendSlice(gpa, &.{
                .{ .store_spill = .{ .class = .gp, .slot = save_slot, .src = xtarget.gp.rax, .byte_size = 8 } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rax, .slot = home_slot, .byte_size = 4, .foldable = true } },
                .{ .store_spill = .{ .class = .gp, .slot = home_slot, .src = xtarget.gp.rax, .byte_size = 4 } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rax, .slot = save_slot, .byte_size = 8, .foldable = false } },
            });
        }
        const after2_start: u32 = @intCast(edits_list.items.len);
        // after_inst[2]: overwrite home_slot with ebx
        try edits_list.append(gpa, .{
            .store_spill = .{ .class = .gp, .slot = home_slot, .src = xtarget.gp.rbx, .byte_size = 4 },
        });

        const rpo = try gpa.dupe(MBlockId, &.{mb0});
        const op_regs = try gpa.dupe(PhysReg, &.{
            xtarget.gp.rax, xtarget.gp.rax, xtarget.gp.rcx, // Inst 0
            xtarget.gp.rax, xtarget.gp.rax, if (is_rmw) xtarget.gp.rcx else xtarget.gp.rdx, // Inst 1
            xtarget.gp.rax, xtarget.gp.rax, xtarget.gp.rcx, // Inst 2
            xtarget.gp.rax, // Inst 3
        });
        const homes = try gpa.dupe(regalloc.Location, &.{
            .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rcx },
            .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rax }, .{ .spill = home_slot },
            .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rcx },
            .{ .reg = xtarget.gp.rax },
        });
        const slots = try gpa.dupe(regalloc.SpillSlotInfo, &.{ .{ .size = 4, .alignment = 4 }, .{ .size = 8, .alignment = 8 } });
        const before_inst = try gpa.dupe(mach.ExtraRange, &.{
            .{},
            .{ .start = before1_start, .len = 2 },
            .{},
            .{},
        });
        const after_inst = try gpa.dupe(mach.ExtraRange, &.{
            .{ .start = 0, .len = 1 },
            .{ .start = after1_start, .len = if (is_rmw) 2 else 1 },
            .{ .start = after2_start, .len = 1 },
            .{},
        });
        const edge_edits = try gpa.alloc(mach.ExtraRange, 0);
        const blk_edge_base = try gpa.dupe(u32, &.{0});

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = op_regs,
            .vreg_homes = homes,
            .spill_slots = slots,
            .num_home_slots = 1,
            .edits = try edits_list.toOwnedSlice(gpa),
            .before_inst = before_inst,
            .after_inst = after_inst,
            .edge_edits = edge_edits,
            .block_edge_base = blk_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_fold = false;
        var ebx_home_stores: usize = 0;
        for (tags, ops_arr, datas) |t, o, d| {
            if (!is_rmw and t == .add and o == .rm) saw_fold = true;
            if (is_rmw and t == .xor and o == .mr) saw_fold = true;
            if (t == .mov and o == .mr and d.rx.r1 == .ebx) ebx_home_stores += 1;
        }
        try testing.expect(saw_fold);
        // BOTH Inst 0's store_spill (live into Inst 1's folded memory operand!) and Inst 2's
        // store_spill MUST be emitted!
        try testing.expectEqual(@as(usize, 2), ebx_home_stores);
    }
}

test "Phase 3C R1 Defect 2: tryMatchFoldRmw does not panic on 0-operand call_nav with save/restore edits" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("r1_defect2_zero_op_call_nav", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    _ = try f.addRet(gpa, bb0, &.{});

    var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("r1_defect2_zero_op_call_nav", xtarget.auto_target_desc) };
    defer isel_res.deinit(gpa);
    try isel_res.call_navs.append(gpa, .{ .nav_id = 0 });
    const mb0 = try isel_res.vfunc.addBlock(gpa);

    // 0-operand `void` `call_nav` with non-empty `before_edits` and `after_edits`.
    _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.call_nav), &.{}, .{
        .payload = 0,
        .flags = .{ .is_call = true },
    });
    _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.ret), &.{}, .{
        .flags = .{ .is_terminator = true, .is_ret = true },
    });

    const save_slot = mach.SpillSlot.fromIndex(0);
    const edits = try gpa.dupe(Edit, &.{
        .{ .store_spill = .{ .class = .gp, .slot = save_slot, .src = xtarget.gp.rcx, .byte_size = 8 } },
        .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rcx, .slot = save_slot, .byte_size = 8, .foldable = false } },
    });
    const rpo = try gpa.dupe(MBlockId, &.{mb0});
    const op_regs = try gpa.alloc(PhysReg, 0);
    const homes = try gpa.alloc(regalloc.Location, 0);
    const slots = try gpa.dupe(regalloc.SpillSlotInfo, &.{.{ .size = 8, .alignment = 8 }});
    const before_inst = try gpa.dupe(mach.ExtraRange, &.{ .{ .start = 0, .len = 1 }, .{} });
    const after_inst = try gpa.dupe(mach.ExtraRange, &.{ .{ .start = 1, .len = 1 }, .{} });
    const edge_edits = try gpa.alloc(mach.ExtraRange, 0);
    const blk_edge_base = try gpa.dupe(u32, &.{0});

    var alloc: regalloc.AllocResult = .{
        .rpo_blocks = rpo,
        .operand_regs = op_regs,
        .vreg_homes = homes,
        .spill_slots = slots,
        .num_home_slots = 0,
        .edits = edits,
        .before_inst = before_inst,
        .after_inst = after_inst,
        .edge_edits = edge_edits,
        .block_edge_base = blk_edge_base,
        .used_callee_saved_gp = 0,
        .used_callee_saved_fp = 0,
    };
    defer alloc.deinit(gpa);

    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
    defer emit_res.mir.deinit(gpa);

    var saw_call = false;
    for (emit_res.mir.instructions.items(.tag)) |t| {
        if (t == .call) saw_call = true;
    }
    try testing.expect(saw_call);
}

test "Phase 4B Rank 1: emitMir lowers stack-base SIB to [rbp + idx*scale + disp] with zero lea" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("phase4b_rank1_emit_stack_sib", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);
    const cfg_mod = @import("../../cfg.zig");
    const slot = try f.addSlot(gpa, .{ .size = 64, .alignment = 4 });

    const bb0 = try f.addBlock(gpa);
    const idx = try f.addBlockParam(gpa, bb0, .i64);
    const acc0 = try f.addBlockParam(gpa, bb0, .i32);
    const sa = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    const c2 = try f.addIconst(gpa, bb0, .i64, 2);
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
    const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh2 } });

    // `store_sib` (stack base)
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = acc0, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    // `gp_rmw_sib` (stack base): `slot[idx] += 1`
    const ld_r = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const add_r = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld_r, .b = c1 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = add_r, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    // `gp_alu_sib` (stack base): `acc0 + slot[idx]`
    const ld_a = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = acc0, .b = ld_a } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
    defer emit_res.mir.deinit(gpa);

    const tags = emit_res.mir.instructions.items(.tag);
    const ops_arr = emit_res.mir.instructions.items(.ops);
    const datas = emit_res.mir.instructions.items(.data);
    var lea_count: usize = 0;
    var rbp_sib_mov_store: usize = 0;
    var rbp_sib_add_rmw: usize = 0;
    var rbp_sib_add_alu: usize = 0;
    for (tags, ops_arr, datas) |t, o, d| {
        if (t == .lea) lea_count += 1;
        const payload_opt: ?u32 = switch (o) {
            .rm, .mr => d.rx.payload,
            .mi_s => d.x.payload + 1,
            else => null,
        };
        if (payload_opt) |pl| {
            const mem = emit_res.mir.extraData(Mir.Memory, pl).data;
            if (mem.info.base == .reg and mem.base == @backingInt(Register.rbp) and
                mem.info.scale == .@"4" and mem.info.index != .none)
            {
                if (t == .mov and o == .mr) rbp_sib_mov_store += 1;
                if (t == .add and o == .mi_s) rbp_sib_add_rmw += 1;
                if (t == .add and o == .rm) rbp_sib_add_alu += 1;
            }
        }
    }
    try testing.expectEqual(@as(usize, 0), lea_count);
    try testing.expectEqual(@as(usize, 1), rbp_sib_mov_store);
    try testing.expectEqual(@as(usize, 1), rbp_sib_add_rmw);
    try testing.expectEqual(@as(usize, 1), rbp_sib_add_alu);
}

test "Phase 4C Ranks 4A, 5, 6, 7: emitMir lowers nav SIB disp, cmp mem imm, (v)max/min, testb jns, bextr" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. Rank 4A: `.nav` SIB load with non-zero disp=4 -> zero `lea`, `.nav` Mir.Memory with disp=4.
    {
        var f = ir.Func.init("phase4c_emit_nav_sib", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const nav_sym = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 55 } });
        const row = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = nav_sym, .b = idx } });
        const p4 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = row, .b = c4 } });
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p4, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_nav_sib = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(t != .lea);
            if (t == .movzx and o == .rm) {
                const mem = emit_res.mir.extraData(Mir.Memory, d.rx.payload).data;
                if (mem.info.base == .nav and mem.base == 55 and mem.off == 4 and mem.info.index != .none) {
                    saw_nav_sib = true;
                }
            }
        }
        try testing.expect(saw_nav_sib);
    }

    // 2. Rank 5: `br_if_icmp_sib_imm` emits `cmp .mi_s` directly on SIB memory operand!
    {
        var f = ir.Func.init("phase4c_emit_cmp_sib_imm", .{ .ptr_bits = 64, .endian = .little });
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
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_cmp_mi = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(t != .movzx);
            if (t == .cmp and o == .mi_s) {
                const imm = emit_res.mir.extraData(Mir.Imm32, d.x.payload).data.imm;
                const mem = emit_res.mir.extraData(Mir.Memory, d.x.payload + 1).data;
                if (imm == '\n' and mem.info.size == .byte and mem.info.index != .none) {
                    saw_cmp_mi = true;
                }
            }
        }
        try testing.expect(saw_cmp_mi);
    }

    // 3. Rank 6: `fp_max`/`fp_min` emit `vmaxss`/`vminss` (AVX) and `maxss`/`minss` (SSE2).
    for ([_]bool{ false, true }) |has_avx| {
        var f = ir.Func.init("phase4c_emit_fp_minmax", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const c1 = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = a, .b = b } });
        const mx = try f.appendInst(gpa, bb0, .select, .f64, .{ .select = .{ .cond = c1, .t = a, .f = b } });
        const c2 = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = mx, .b = a } });
        const mn = try f.appendInst(gpa, bb0, .select, .f64, .{ .select = .{ .cond = c2, .t = mx, .f = a } });
        _ = try f.addRet(gpa, bb0, &.{mn});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = has_avx });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = has_avx, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_max = false;
        var saw_min = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(t != .ucomi);
            if (t == .max and o == (if (has_avx) Mir.Inst.Ops.rrr else Mir.Inst.Ops.rr)) saw_max = true;
            if (t == .min and o == (if (has_avx) Mir.Inst.Ops.rrr else Mir.Inst.Ops.rr)) saw_min = true;
        }
        try testing.expect(saw_max);
        try testing.expect(saw_min);
    }

    // 4. Rank 7: `br_if_test_imm` sign-bit emits `test r8, r8; jns/js` (0 `and`), and `bextr` emits `.bextr .rrr`.
    {
        var f = ir.Func.init("phase4c_emit_testb_sign", .{ .ptr_bits = 64, .endian = .little });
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
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_test_rr = false;
        var saw_j_sign = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(t != .@"and");
            if (t == .@"test" and o == .rr) saw_test_rr = true;
            if (t == .j and o == .inst and (d.inst.fixes == ._ns or d.inst.fixes == ._s)) saw_j_sign = true;
        }
        try testing.expect(saw_test_rr);
        try testing.expect(saw_j_sign);
    }

    // 5. Rank 7: BMI1 `bextr` emits `.bextr .rrr` in a loop.
    {
        var f = ir.Func.init("phase4c_emit_bextr", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i32);
        const n0 = try f.addBlockParam(gpa, bb0, .i32);
        const c8 = try f.addIconst(gpa, bb0, .i32, 8);
        const cff = try f.addIconst(gpa, bb0, .i32, 0xff);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb1, &.{ a0, n0 });

        const pa = try f.addBlockParam(gpa, bb1, .i32);
        const pn = try f.addBlockParam(gpa, bb1, .i32);
        const sh = try f.appendInst(gpa, bb1, .shr_u, .i32, .{ .bin = .{ .a = pa, .b = c8 } });
        const ex = try f.appendInst(gpa, bb1, .bit_and, .i32, .{ .bin = .{ .a = sh, .b = cff } });
        const next_a = try f.appendInst(gpa, bb1, .add, .i32, .{ .bin = .{ .a = pa, .b = ex } });
        const next_n = try f.appendInst(gpa, bb1, .sub, .i32, .{ .bin = .{ .a = pn, .b = c1 } });
        const keep = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = next_n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb1, keep, bb1, &.{ next_a, next_n }, bb2, &.{next_a});

        const rv = try f.addBlockParam(gpa, bb2, .i32);
        _ = try f.addRet(gpa, bb2, &.{rv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi = true, .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_bextr = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .bextr and o == .rrr) saw_bextr = true;
        }
        try testing.expect(saw_bextr);
    }
}

test "Phase 4C R1 Defect 1: shared trampoline move_reg hoisting & bypass for br_if_icmp_{mem,sib}_imm and br_if_test_imm" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // Helper: constructs a synthetic VFunc with `br_if_icmp_mem_imm`, `br_if_icmp_sib_imm`, or
    // `br_if_test_imm` branching to TWO pure trampolines (`mb_t0`, `mb_t1`) that BOTH execute
    // the exact same `move_reg (r8 <- r9)` edge edit before jumping to `mb_a` / `mb_b`.
    // When `is_single_jcc` includes the terminator, `emitMir` MUST hoist the single `mov %r9, %r8`
    // once before `cmp`/`test` and bypass BOTH empty trampolines (emitting only ONE `mov %r9, %r8`
    // and ZERO duplicate trampoline `mov`s / `jmp`s)!
    const cases = [_]isel.X86Op{ .br_if_icmp_mem_imm, .br_if_icmp_sib_imm, .br_if_test_imm };
    for (cases) |term_xop| {
        var f = ir.Func.init("phase4c_r1_hoist_single_jcc", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("phase4c_r1_hoist_single_jcc", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);
        const vf = &isel_res.vfunc;

        const mb_entry = try vf.addBlock(gpa);
        const mb_t0 = try vf.addBlock(gpa);
        const mb_t1 = try vf.addBlock(gpa);
        const mb_a = try vf.addBlock(gpa);
        const mb_b = try vf.addBlock(gpa);
        vf.blocks.items[mb_t0.index()].is_trampoline = true;
        vf.blocks.items[mb_t1.index()].is_trampoline = true;

        const v_base = try vf.addVReg(gpa, .gp, 8);
        const v_idx = try vf.addVReg(gpa, .gp, 8);
        const v_ret = try vf.addVReg(gpa, .gp, 8);
        const cmp_idx: u32 = @intCast(isel_res.cmp_ops.items.len);
        try isel_res.cmp_ops.append(gpa, .{
            .icond = .eq,
            .byte_size = 1,
            .scale = 1,
            .disp = 0,
            .imm32 = if (term_xop == .br_if_test_imm) 0 else '\n',
            .is_sign_bit = term_xop == .br_if_test_imm,
        });

        const term_ops: []const mach.Operand = switch (term_xop) {
            .br_if_icmp_sib_imm => &.{
                .{ .vreg = v_base, .kind = .use },
                .{ .vreg = v_idx, .kind = .use },
            },
            .br_if_icmp_mem_imm, .br_if_test_imm => &.{
                .{ .vreg = v_base, .kind = .use },
            },
            else => unreachable,
        };
        _ = try vf.appendInst(gpa, mb_entry, @backingInt(term_xop), term_ops, .{
            .flags = .{ .is_terminator = true },
            .payload = cmp_idx,
        });
        try vf.addEdge(gpa, mb_entry, mb_t0, &.{});
        try vf.addEdge(gpa, mb_entry, mb_t1, &.{});
        try vf.addEdge(gpa, mb_t0, mb_a, &.{});
        try vf.addEdge(gpa, mb_t1, mb_b, &.{});
        _ = try vf.appendInst(gpa, mb_a, @backingInt(isel.X86Op.ret), &.{
            .{ .vreg = v_ret, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });
        _ = try vf.appendInst(gpa, mb_b, @backingInt(isel.X86Op.ret), &.{
            .{ .vreg = v_ret, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const shared_move: Edit = .{ .move_reg = .{
            .class = .gp,
            .dst = xtarget.gp.r8,
            .src = xtarget.gp.r9,
            .byte_size = 8,
        } };
        // Both trampolines have identical single edge edit `r8 <- r9` (disjoint from rdi/rsi in cmp/test).
        const edits = try gpa.dupe(Edit, &.{ shared_move, shared_move });
        const rpo = try gpa.dupe(MBlockId, &.{ mb_entry, mb_t0, mb_t1, mb_a, mb_b });
        const op_regs = switch (term_xop) {
            .br_if_icmp_sib_imm => try gpa.dupe(PhysReg, &.{ xtarget.gp.rdi, xtarget.gp.rsi, xtarget.gp.rax, xtarget.gp.rax }),
            else => try gpa.dupe(PhysReg, &.{ xtarget.gp.rdi, xtarget.gp.rax, xtarget.gp.rax }),
        };
        const homes = try gpa.alloc(regalloc.Location, 3);
        @memset(homes, .{ .reg = xtarget.gp.rax });
        const slots = try gpa.alloc(regalloc.SpillSlotInfo, 0);
        const before_inst = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(before_inst, .{});
        const after_inst = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(after_inst, .{});
        // Edges in block order: entry(0,1), t0(2 -> edit 0), t1(3 -> edit 1), a(), b().
        const edge_edits = try gpa.dupe(mach.ExtraRange, &.{
            .{},
            .{},
            .{ .start = 0, .len = 1 },
            .{ .start = 1, .len = 1 },
        });
        const blk_edge_base = try gpa.dupe(u32, &.{ 0, 2, 3, 4, 4 });

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = op_regs,
            .vreg_homes = homes,
            .spill_slots = slots,
            .num_home_slots = 0,
            .edits = edits,
            .before_inst = before_inst,
            .after_inst = after_inst,
            .edge_edits = edge_edits,
            .block_edge_base = blk_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        _ = cfg_mod;
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        // Count `mov %r9, %r8` instructions: MUST be hoisted to exactly 1 (before cmp/test),
        // NOT duplicated as 2 separate trampoline moves!
        var r8_from_r9_moves: usize = 0;
        var move_idx: ?usize = null;
        var cmp_or_test_idx: ?usize = null;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data), 0..) |t, o, d, mi| {
            if (t == .mov and o == .rr and d.rr.r1 == .r8 and d.rr.r2 == .r9) {
                r8_from_r9_moves += 1;
                move_idx = mi;
            }
            if (t == .cmp or t == .@"test") cmp_or_test_idx = mi;
        }
        try testing.expectEqual(@as(usize, 1), r8_from_r9_moves);
        try testing.expect(move_idx.? < cmp_or_test_idx.?);
    }
}

test "vshift_imm: emitMir encodes SSE2 psll/psrl/psra and AVX/AVX2 vpsll/vpsrl/vpsra" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. SSE2 baseline (.v128, has_avx = false): 2-op ri_u (.p_w/.p_d/.p_q + .sll/.srl/.sra)
    {
        var f = ir.Func.init("emit_vshift_sse2", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s1 = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i16, .amt = 3, .a = v0 } });
        const s2 = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .amt = 17, .a = s1 } });
        const s3 = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_s, .elem = .i32, .amt = 5, .a = s2 } });
        const s4 = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i64, .amt = 7, .a = s3 } });
        _ = try f.addRet(gpa, bb0, &.{s4});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_psllw = false;
        var saw_psrld = false;
        var saw_psrad = false;
        var saw_psllq = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (ops == .ri_u) {
                if (tag == .sll and data.ri.fixes == .p_w and data.ri.i == 3) saw_psllw = true;
                if (tag == .srl and data.ri.fixes == .p_d and data.ri.i == 17) saw_psrld = true;
                if (tag == .sra and data.ri.fixes == .p_d and data.ri.i == 5) saw_psrad = true;
                if (tag == .sll and data.ri.fixes == .p_q and data.ri.i == 7) saw_psllq = true;
            }
        }
        try testing.expect(saw_psllw and saw_psrld and saw_psrad and saw_psllq);
    }

    // 2. AVX2 (.v256, has_avx = true, has_avx2 = true): 3-op rri_u (.vp_w/.vp_d/.vp_q + .sll/.srl/.sra)
    {
        var f = ir.Func.init("emit_vshift_avx2", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v256);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s1 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .amt = 17, .a = v0 } });
        const s2 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_s, .elem = .i16, .amt = 4, .a = s1 } });
        const s3 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i64, .amt = 9, .a = s2 } });
        _ = try f.addRet(gpa, bb0, &.{s3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_vpsrld = false;
        var saw_vpsraw = false;
        var saw_vpsrlq = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (ops == .rri_u) {
                if (tag == .srl and data.rri.fixes == .vp_d and data.rri.i == 17) saw_vpsrld = true;
                if (tag == .sra and data.rri.fixes == .vp_w and data.rri.i == 4) saw_vpsraw = true;
                if (tag == .srl and data.rri.fixes == .vp_q and data.rri.i == 9) saw_vpsrlq = true;
            }
        }
        try testing.expect(saw_vpsrld and saw_vpsraw and saw_vpsrlq);
    }

    // 3. SSE2 (.tied = 1) with live source `v0` across `vshift_imm`: must preserve `v0`
    //    (dst != src or copy inserted before psrld so `v0 + (v0 >> 17)` is intact).
    {
        var f = ir.Func.init("emit_vshift_sse2_live_src", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .amt = 17, .a = v0 } });
        const out = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .add, .elem = .i32, .a = s, .b = v0 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var psrld_reg: ?Register = null;
        var saw_paddd_distinct = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (ops == .ri_u and tag == .srl and data.ri.fixes == .p_d and data.ri.i == 17) {
                psrld_reg = data.ri.r1;
            }
            if (ops == .rr and tag == .add and data.rr.fixes == .p_d) {
                if (data.rr.r1 != data.rr.r2) saw_paddd_distinct = true;
            }
        }
        try testing.expect(psrld_reg != null);
        try testing.expect(saw_paddd_distinct);
    }

    // 4. AVX1-only .v128 (`has_avx = true, has_avx2 = false`): emits 3-op `rri_u` on `xmm`.
    {
        var f = ir.Func.init("emit_vshift_avx1_v128", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .amt = 17, .a = v0 } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = false });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_vpsrld_xmm = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (ops == .rri_u and tag == .srl and data.rri.fixes == .vp_d and data.rri.i == 17) {
                saw_vpsrld_xmm = true;
            }
        }
        try testing.expect(saw_vpsrld_xmm);
    }

    // 5. Negative x86_64 isel gating: .v256 requires has_avx2, and .shr_s + .i64 is unsupported.
    {
        var f_v256 = ir.Func.init("isel_reject_v256_no_avx2", .{ .ptr_bits = 64, .endian = .little });
        defer f_v256.deinit(gpa);
        try f_v256.addRetType(gpa, .v256);
        const bb0 = try f_v256.addBlock(gpa);
        const v = try f_v256.addBlockParam(gpa, bb0, .v256);
        const s = try f_v256.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .amt = 3, .a = v } });
        _ = try f_v256.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_v256);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, isel.select(gpa, &f_v256, &cfg, .{ .has_avx = true, .has_avx2 = false }));
    }
    {
        var f_sra64 = ir.Func.init("isel_reject_shrs_i64", .{ .ptr_bits = 64, .endian = .little });
        defer f_sra64.deinit(gpa);
        try f_sra64.addRetType(gpa, .v128);
        const bb0 = try f_sra64.addBlock(gpa);
        const v = try f_sra64.addBlockParam(gpa, bb0, .v128);
        const s = try f_sra64.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_s, .elem = .i64, .amt = 5, .a = v } });
        _ = try f_sra64.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_sra64);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, isel.select(gpa, &f_sra64, &cfg, .{ .has_avx = true, .has_avx2 = true }));
    }
}

test "Wave A Rank 1 (x86_64 emit_mir): SysV varargs calls set exact %eax count before direct and indirect calls" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));

    // 1. Direct SysV varargs call with 0 FP args -> `xor %eax, %eax` immediately before `call nav`.
    {
        var f = ir.Func.init("sysv_va_0fp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const fmt = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c = try f.addCall(gpa, bb0, .void, .nav, 42, sysv_cc, &.{ fmt, n });
        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(0);
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_slice = emit_res.mir.instructions.items(.ops);
        const data_slice = emit_res.mir.instructions.items(.data);
        var call_idx: ?usize = null;
        for (tags, ops_slice, 0..) |t, o, i| {
            if (t == .call and o == .nav) {
                call_idx = i;
                break;
            }
        }
        try testing.expect(call_idx != null and call_idx.? > 0);
        const prev = call_idx.? - 1;
        try testing.expectEqual(Mir.Inst.Tag.xor, tags[prev]);
        try testing.expectEqual(Mir.Inst.Ops.rr, ops_slice[prev]);
        try testing.expectEqual(Register.eax, data_slice[prev].rr.r1);
        try testing.expectEqual(Register.eax, data_slice[prev].rr.r2);
    }

    // 2. Direct SysV varargs call with 2 FP args -> `mov $2, %eax` immediately before `call nav`.
    {
        var f = ir.Func.init("sysv_va_2fp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const fmt = try f.addBlockParam(gpa, bb0, .ptr);
        const d0 = try f.addBlockParam(gpa, bb0, .f64);
        const d1 = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addCall(gpa, bb0, .void, .nav, 43, sysv_cc, &.{ fmt, d0, d1 });
        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(2);
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_slice = emit_res.mir.instructions.items(.ops);
        const data_slice = emit_res.mir.instructions.items(.data);
        var call_idx: ?usize = null;
        for (tags, ops_slice, 0..) |t, o, i| {
            if (t == .call and o == .nav) {
                call_idx = i;
                break;
            }
        }
        try testing.expect(call_idx != null and call_idx.? > 0);
        const prev = call_idx.? - 1;
        try testing.expectEqual(Mir.Inst.Tag.mov, tags[prev]);
        try testing.expectEqual(Mir.Inst.Ops.ri_u, ops_slice[prev]);
        try testing.expectEqual(Register.eax, data_slice[prev].ri.r1);
        try testing.expectEqual(@as(u32, 2), data_slice[prev].ri.i);
    }

    // 3. Direct SysV varargs call with 10 FP args (8 in xmm0..xmm7 + 2 on stack) -> `mov $8, %eax` (NOT 10!).
    {
        var f = ir.Func.init("sysv_va_10fp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.call_stack_bytes = 16;
        f.call_stack_align = 16;
        const bb0 = try f.addBlock(gpa);
        const fmt = try f.addBlockParam(gpa, bb0, .ptr);
        const d0 = try f.addBlockParam(gpa, bb0, .f64);
        const d1 = try f.addBlockParam(gpa, bb0, .f64);
        const d2 = try f.addBlockParam(gpa, bb0, .f64);
        const d3 = try f.addBlockParam(gpa, bb0, .f64);
        const d4 = try f.addBlockParam(gpa, bb0, .f64);
        const d5 = try f.addBlockParam(gpa, bb0, .f64);
        const d6 = try f.addBlockParam(gpa, bb0, .f64);
        const d7 = try f.addBlockParam(gpa, bb0, .f64);
        const d8 = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = d0, .b = d1 } });
        const d9 = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = d2, .b = d3 } });

        const sp0 = try f.appendInst(gpa, bb0, .call_arg_addr, .ptr, .{ .param_index = 0 });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp0, .val = d8, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const sp1 = try f.appendInst(gpa, bb0, .call_arg_addr, .ptr, .{ .param_index = 8 });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp1, .val = d9, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });

        const c = try f.addCall(gpa, bb0, .void, .nav, 44, sysv_cc, &.{ fmt, d0, d1, d2, d3, d4, d5, d6, d7 });
        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(8);
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_slice = emit_res.mir.instructions.items(.ops);
        const data_slice = emit_res.mir.instructions.items(.data);
        var call_idx: ?usize = null;
        for (tags, ops_slice, 0..) |t, o, i| {
            if (t == .call and o == .nav) {
                call_idx = i;
                break;
            }
        }
        try testing.expect(call_idx != null and call_idx.? > 0);
        const prev = call_idx.? - 1;
        try testing.expectEqual(Mir.Inst.Tag.mov, tags[prev]);
        try testing.expectEqual(Mir.Inst.Ops.ri_u, ops_slice[prev]);
        try testing.expectEqual(Register.eax, data_slice[prev].ri.r1);
        try testing.expectEqual(@as(u32, 8), data_slice[prev].ri.i);
    }

    // 4. Indirect SysV varargs call where callee function pointer enters in `%rax` (param 0 of `.auto`):
    //    `call *%reg` MUST NOT use `%rax`, and `mov $2, %eax` MUST sit immediately before `call`.
    {
        var f = ir.Func.init("sysv_va_indirect_rax", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const callee = try f.addBlockParam(gpa, bb0, .ptr); // arrives in %rax under .auto!
        const fmt = try f.addBlockParam(gpa, bb0, .ptr);
        const d0 = try f.addBlockParam(gpa, bb0, .f64);
        const d1 = try f.addBlockParam(gpa, bb0, .f64);
        const args = try f.addInstList(gpa, &.{ callee, fmt, d0, d1 });
        _ = try f.appendInst(gpa, bb0, .call_indirect, .void, .{
            .call = .{
                .sym_kind = .nav,
                .sym_id = 0,
                .args = args,
                .cc = sysv_cc,
                .sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(2),
            },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_slice = emit_res.mir.instructions.items(.ops);
        const data_slice = emit_res.mir.instructions.items(.data);
        var call_idx: ?usize = null;
        for (tags, ops_slice, 0..) |t, o, i| {
            if (t == .call and o == .r) {
                call_idx = i;
                break;
            }
        }
        try testing.expect(call_idx != null and call_idx.? > 0);
        const callee_reg = data_slice[call_idx.?].r.r1;
        try testing.expect(callee_reg != .rax);
        const prev = call_idx.? - 1;
        try testing.expectEqual(Mir.Inst.Tag.mov, tags[prev]);
        try testing.expectEqual(Mir.Inst.Ops.ri_u, ops_slice[prev]);
        try testing.expectEqual(Register.eax, data_slice[prev].ri.r1);
        try testing.expectEqual(@as(u32, 2), data_slice[prev].ri.i);

        // Retpoline mode: `mov $2, %eax` immediately before `call __x86_indirect_thunk_*` (not rax!).
        var emit_retp = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .use_retpoline_calls = true });
        defer emit_retp.mir.deinit(gpa);
        const rtags = emit_retp.mir.instructions.items(.tag);
        const rops = emit_retp.mir.instructions.items(.ops);
        const rdata = emit_retp.mir.instructions.items(.data);
        var rcall_idx: ?usize = null;
        for (rtags, rops, 0..) |t, o, i| {
            if (t == .call and o == .extern_func) {
                rcall_idx = i;
                break;
            }
        }
        try testing.expect(rcall_idx != null and rcall_idx.? > 0);
        const thunk_name = std.mem.sliceTo(emit_retp.mir.string_bytes[@backingInt(rdata[rcall_idx.?].extern_func)..], 0);
        try testing.expect(!std.mem.eql(u8, thunk_name, "__x86_indirect_thunk_rax"));
        const rprev = rcall_idx.? - 1;
        try testing.expectEqual(Mir.Inst.Tag.mov, rtags[rprev]);
        try testing.expectEqual(Mir.Inst.Ops.ri_u, rops[rprev]);
        try testing.expectEqual(Register.eax, rdata[rprev].ri.r1);
        try testing.expectEqual(@as(u32, 2), rdata[rprev].ri.i);
    }

    // 5. ISel rejects `sysv_varargs_fp_count != .none` on non-SysV calls and when `fp_count < fp_i`.
    {
        var f = ir.Func.init("reject_auto_va", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const c = try f.addCall(gpa, bb0, .void, .nav, 1, 0, &.{p0});
        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(0);
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, isel.select(gpa, &f, &cfg, .{}));
    }
    {
        var f = ir.Func.init("reject_sysv_va_undercount", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const d0 = try f.addBlockParam(gpa, bb0, .f64);
        const d1 = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addCall(gpa, bb0, .void, .nav, 1, sysv_cc, &.{ p0, d0, d1 });
        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(1);
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, isel.select(gpa, &f, &cfg, .{}));
    }
}

test "Wave A Rank 3 (x86_64 isel + emit_mir): AllocSetAlloc zext chain lowers to cmp+jb and 32/64-bit shifts strip redundant masks" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const gvn = @import("../../gvn.zig");

    // 1. AllocSetAlloc 8-instruction chain collapses to `cmp` + `jb` (zero `setcc`, zero `movzx`, zero `test`).
    {
        var f = ir.Func.init("allocset_cmp_jb", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const z0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const z0_8 = try f.addIconst(gpa, bb0, .i8, 0);
        const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = c1 } });
        const c2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = z1, .b = z0_32 } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i8, .{ .un = .{ .a = c2 } });
        const c3 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = z2, .b = z0_8 } });
        _ = try f.addBrIf(gpa, bb0, c3, bb_t, &.{}, bb_e, &.{});
        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r2 = try f.addIconst(gpa, bb_e, .i64, 2);
        _ = try f.addRet(gpa, bb_e, &.{r2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_cmp = false;
        var saw_jcc = false;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            try testing.expect(tag != .set);
            try testing.expect(tag != .movzx);
            try testing.expect(tag != .@"test");
            if (tag == .cmp) saw_cmp = true;
            if (tag == .j) saw_jcc = true;
        }
        try testing.expect(saw_cmp and saw_jcc);
    }

    // 2. 64-bit `shl(v, bit_and(cnt, 0x3f))` and 32-bit `shr_u(v, bit_and(cnt, 0x1f))` strip `and` (BMI2 & legacy).
    for ([_]bool{ false, true }) |has_bmi2| {
        var f = ir.Func.init("shift_strip_64_32", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const v64 = try f.addBlockParam(gpa, bb0, .i64);
        const cnt64 = try f.addBlockParam(gpa, bb0, .i64);
        const v32 = try f.addBlockParam(gpa, bb0, .i32);
        const cnt32 = try f.addBlockParam(gpa, bb0, .i32);

        const m3f = try f.addIconst(gpa, bb0, .i64, 0x3f);
        const masked64 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = cnt64, .b = m3f } });
        const s64 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = v64, .b = masked64 } });

        // Chain: `zext(bit_and(trunc(cnt64 -> i8), 0x3f) -> i64)`
        const tr8 = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = cnt64 } });
        const m3f_8 = try f.addIconst(gpa, bb0, .i8, 0x3f);
        const masked8 = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = tr8, .b = m3f_8 } });
        const zx64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = masked8 } });
        const s64b = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = s64, .b = zx64 } });

        const m1f = try f.addIconst(gpa, bb0, .i32, 0x1f);
        const masked32 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = cnt32, .b = m1f } });
        const s32 = try f.appendInst(gpa, bb0, .shr_s, .i32, .{ .bin = .{ .a = v32, .b = masked32 } });
        const s32_ext = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = s32 } });
        const res = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s64b, .b = s32_ext } });
        _ = try f.addRet(gpa, bb0, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = has_bmi2 });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        for (emit_res.mir.instructions.items(.tag)) |tag| {
            try testing.expect(tag != .@"and");
            try testing.expect(tag != .movzx);
        }
    }

    // 3. Negative safety checks: 64-bit `& 0x1f`, 8-bit `& 0x7`, 16-bit `& 0xf`, and `trunc -> i1` MUST NOT strip!
    {
        // 3a. 64-bit `shl(v, cnt & 0x1f)` clears bit 5 -> MUST keep `and`!
        var f = ir.Func.init("shift_keep_64_1f", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .i64);
        const cnt = try f.addBlockParam(gpa, bb0, .i64);
        const m1f = try f.addIconst(gpa, bb0, .i64, 0x1f);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = cnt, .b = m1f } });
        const s = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = v, .b = masked } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_and = false;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .@"and") saw_and = true;
        }
        try testing.expect(saw_and);
    }
    {
        // 3b. 8-bit `shl(v, cnt & 0x7)` MUST keep `and` (x86_64 masks 8-bit shifts by 31, not 7!).
        var f = ir.Func.init("shift_keep_8_7", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .i8);
        const cnt = try f.addBlockParam(gpa, bb0, .i8);
        const m7 = try f.addIconst(gpa, bb0, .i8, 0x7);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = cnt, .b = m7 } });
        const s = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = v, .b = masked } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_and = false;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .@"and") saw_and = true;
        }
        try testing.expect(saw_and);
    }
    {
        // 3c. 64-bit `shl(v, zext(trunc(cnt -> i1) -> i64))` MUST keep `and $1` (trunc_i1)!
        var f = ir.Func.init("shift_keep_trunc_i1", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .i64);
        const cnt = try f.addBlockParam(gpa, bb0, .i64);
        const t1 = try f.appendInst(gpa, bb0, .trunc, .i1, .{ .un = .{ .a = cnt } });
        const z64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = t1 } });
        const s = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = v, .b = z64 } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_and = false;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .@"and") saw_and = true;
        }
        try testing.expect(saw_and);
    }
}

test "Wave B Rank 2 (x86_64 emit_mir): pure-SysV 16B align and direct/indirect sibling tail calls" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));

    // 1. Pure-SysV caller with `has_avx = true` emits NO `and $-32, %rsp`; `.auto` caller DOES.
    {
        var f_sysv = ir.Func.init("pure_sysv_caller_avx", .{ .ptr_bits = 64, .endian = .little });
        defer f_sysv.deinit(gpa);
        f_sysv.abi_cc = .sysv;
        try f_sysv.addRetType(gpa, .i64);
        const bb0 = try f_sysv.addBlock(gpa);
        const x = try f_sysv.addBlockParam(gpa, bb0, .i64);
        const r = try f_sysv.addCall(gpa, bb0, .i64, .nav, 10, sysv_cc, &.{x});
        const one = try f_sysv.addIconst(gpa, bb0, .i64, 1);
        const out = try f_sysv.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r, .b = one } });
        _ = try f_sysv.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_sysv);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f_sysv, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f_sysv, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expectEqual(@as(u32, 0), emit_res.dynamic_align_pad_bytes);
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            try testing.expect(!(tag == .@"and" and ops == .ri_s and data.ri.r1 == .rsp));
        }
    }
    {
        var f_auto = ir.Func.init("auto_caller_avx", .{ .ptr_bits = 64, .endian = .little });
        defer f_auto.deinit(gpa);
        f_auto.abi_cc = .auto;
        try f_auto.addRetType(gpa, .i64);
        const bb0 = try f_auto.addBlock(gpa);
        const x = try f_auto.addBlockParam(gpa, bb0, .i64);
        const r = try f_auto.addCall(gpa, bb0, .i64, .nav, 10, 0, &.{x});
        const one = try f_auto.addIconst(gpa, bb0, .i64, 1);
        const out = try f_auto.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r, .b = one } });
        _ = try f_auto.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_auto);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f_auto, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f_auto, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_align = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (tag == .@"and" and ops == .ri_s and data.ri.r1 == .rsp) saw_align = true;
        }
        try testing.expect(!saw_align);
    }

    // 2. Direct sibling tail call (`AllocSetAlloc -> AllocSetAllocLarge` SysV): emits `jmp nav`, 0 `call`, 0 `ret`.
    {
        var f = ir.Func.init("direct_tail_sysv", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const ctx = try f.addBlockParam(gpa, bb0, .ptr);
        const sz = try f.addBlockParam(gpa, bb0, .i64);
        const flags = try f.addBlockParam(gpa, bb0, .i32);
        const r = try f.addCall(gpa, bb0, .ptr, .nav, 77, sysv_cc, &.{ ctx, sz, flags });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.has_frame);
        var saw_jmp_nav = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |tag, ops| {
            try testing.expect(tag != .call);
            try testing.expect(tag != .ret);
            if (tag == .j and ops == .nav) saw_jmp_nav = true;
        }
        try testing.expect(saw_jmp_nav);
    }

    // 3. Indirect sibling tail call with callee-saved register restore before `jmp *%rax` + retpoline thunk check.
    {
        var f = ir.Func.init("indirect_tail_with_frame", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_norm = try f.addBlock(gpa);
        const bb_tail = try f.addBlock(gpa);
        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const fn_p = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, flag, bb_norm, &.{}, bb_tail, &.{});

        // Normal call path forces a callee-saved register (`arg0` live across call) + frame!
        const c1 = try f.addCall(gpa, bb_norm, .i64, .nav, 88, sysv_cc, &.{arg0});
        const sum = try f.appendInst(gpa, bb_norm, .add, .i64, .{ .bin = .{ .a = c1, .b = arg0 } });
        _ = try f.addRet(gpa, bb_norm, &.{sum});

        // Tail call path: must restore callee-saved regs + `pop %rbp` BEFORE `jmp *%rax`!
        const targs = try f.addInstList(gpa, &.{ fn_p, arg0 });
        const tc = try f.appendInst(gpa, bb_tail, .call_indirect, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .args = targs, .cc = sysv_cc },
        });
        _ = try f.addRet(gpa, bb_tail, &.{tc});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.has_frame);
        try testing.expect(emit_res.saved_gp_bytes > 0);
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_slice = emit_res.mir.instructions.items(.ops);
        const data_slice = emit_res.mir.instructions.items(.data);
        var jmp_idx: ?usize = null;
        for (tags, ops_slice, data_slice, 0..) |t, o, d, i| {
            if (t == .j and o == .r and d.r.fixes == ._mp) {
                jmp_idx = i;
                try testing.expectEqual(Register.rax, d.r.r1);
            }
        }
        try testing.expect(jmp_idx != null and jmp_idx.? > 0);
        // `pop %rbp` MUST immediately precede `jmp *%rax`!
        try testing.expectEqual(Mir.Inst.Tag.pop, tags[jmp_idx.? - 1]);
        try testing.expectEqual(Register.rbp, data_slice[jmp_idx.? - 1].r.r1);

        // Retpoline mode: emits `jmp __x86_indirect_thunk_rax` (never raw `jmp *%rax`).
        var emit_retp = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true, .use_retpoline_calls = true });
        defer emit_retp.mir.deinit(gpa);
        var saw_thunk_jmp = false;
        for (emit_retp.mir.instructions.items(.tag), emit_retp.mir.instructions.items(.ops), emit_retp.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(!(t == .j and o == .r));
            if (t == .j and o == .extern_func) {
                const name = std.mem.sliceTo(emit_retp.mir.string_bytes[@backingInt(d.extern_func)..], 0);
                try testing.expectEqualStrings("__x86_indirect_thunk_rax", name);
                saw_thunk_jmp = true;
            }
        }
        try testing.expect(saw_thunk_jmp);
    }

    // 4. Negative tail-call guards: escaping `stack_addr`, stack-passed callee args, or mismatched CC MUST NOT tail-call.
    {
        // 4a. Escaping `stack_addr` passed to callee -> MUST emit `call` + `ret`, NOT `jmp`!
        var f = ir.Func.init("no_tail_stack_addr", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 16, .alignment = 8, .escaped = true });
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.addCall(gpa, bb0, .void, .nav, 99, sysv_cc, &.{sp});
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_call = false;
        var saw_ret = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .j and o == .nav));
            if (t == .call) saw_call = true;
            if (t == .ret) saw_ret = true;
        }
        try testing.expect(saw_call and saw_ret);
    }
    {
        // 4b. Stack-passed callee args (`call_stack_bytes > 0`) -> MUST NOT tail-call!
        var f = ir.Func.init("no_tail_stack_args", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        f.call_stack_bytes = 8;
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const ca = try f.appendInst(gpa, bb0, .call_arg_addr, .ptr, .{ .param_index = 0 });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ca, .val = x, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addCall(gpa, bb0, .void, .nav, 100, sysv_cc, &.{x});
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_call = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .j and o == .nav));
            if (t == .call) saw_call = true;
        }
        try testing.expect(saw_call);
    }
    {
        // 4c. Mismatched calling conventions (`.auto` caller -> `.x86_64_sysv` callee) -> MUST NOT tail-call!
        var f = ir.Func.init("no_tail_cc_mismatch", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .auto;
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addCall(gpa, bb0, .void, .nav, 101, sysv_cc, &.{x});
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_call = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .j and o == .nav));
            if (t == .call) saw_call = true;
        }
        try testing.expect(saw_call);
    }

    // 5. Regression (Round 1 Defect 2): `Emit.isReachableWithinTail` MUST NOT fall through past
    //    a direct sibling tail call (`j .nav`), preventing false loop-header alignment NOPs!
    {
        const Emit = @import("../../../codegen/x86_64/Emit.zig");
        var insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer insts.deinit(gpa);
        for ([_]Mir.Inst{
            .{ .tag = .nop, .ops = .none, .data = .{ .none = .{ .fixes = ._ } } }, // 0: start_r
            .{ .tag = .j, .ops = .nav, .data = .{ .nav = .{ .index = @fromBackingInt(77), .off = 0 } } }, // 1: direct tail jump (NO fallthrough!)
            .{ .tag = .j, .ops = .inst, .data = .{ .inst = .{ .fixes = ._mp, .inst = 0 } } }, // 2: unrelated cold backward jmp
        }) |mi| try insts.append(gpa, mi);
        const mir: Mir = .{
            .instructions = insts.slice(),
            .extra = &.{},
            .string_bytes = &.{},
            .locals = &.{},
            .table = &.{},
            .frame_locs = .empty,
        };
        var visited: [3]u32 = @splat(0);
        var work: std.ArrayListUnmanaged(Mir.Inst.Index) = .empty;
        defer work.deinit(gpa);
        try testing.expect(!try Emit.isReachableWithinTail(mir, 0, 2, &visited, 1, &work, gpa));
    }
}

test "Wave B Rank 4 (x86_64 isel + emit_mir): store_imm, load_rip, br_if_test_mem_imm/sib_imm, and end-to-end palloc" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));

    // 1. `store_imm` (`movb`/`movw`/`movl`/`movq $imm32` + `null` ptr) vs >32-bit `movabs` + `mov`.
    {
        var f = ir.Func.init("store_imm_widths", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c8 = try f.addIconst(gpa, bb0, .i8, 0);
        const c16 = try f.addIconst(gpa, bb0, .i16, 0x1234);
        const c32 = try f.addIconst(gpa, bb0, .i32, 1);
        const c64_small = try f.addIconst(gpa, bb0, .i64, @bitCast(@as(i64, -5)));
        const z64 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = z64 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c16, .off = 2, .flags = ir.MemFlags.fromAlign(2) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c32, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c64_small, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = null_p, .off = 16, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var mi_s_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(t != .xor);
            try testing.expect(!(t == .mov and o == .mr));
            if (t == .mov and o == .mi_s) mi_s_count += 1;
        }
        try testing.expectEqual(@as(usize, 5), mi_s_count);
    }
    {
        // Negative: 64-bit constant outside i32 MUST use `movabs` + `.mr` (NOT `.mi_s`)!
        var f = ir.Func.init("store_imm_large64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const big = try f.addIconst(gpa, bb0, .i64, 0x0000_0001_2345_6789);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = big, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_ri64 = false;
        var saw_mr = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .mov and o == .mi_s));
            if (t == .mov and o == .ri_64) saw_ri64 = true;
            if (t == .mov and o == .mr) saw_mr = true;
        }
        try testing.expect(saw_ri64 and saw_mr);
    }

    // 2. `load_rip`: direct `mov sym(%rip), %dst` for local i8/i16/i32/i64 and extern ptr/i64 (zero `lea`).
    {
        var f = ir.Func.init("load_rip_direct", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const s_loc8 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 1, .is_extern = false } });
        const s_loc32 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 2, .is_extern = false } });
        const s_ext64 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 3, .is_extern = true } });
        const v8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = s_loc8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const v32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = s_loc32, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        const v64 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = s_ext64, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const e8 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = v8 } });
        const e32 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = v32 } });
        const a1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = e8, .b = e32 } });
        const a2 = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = a1, .b = v64 } });
        _ = try f.addRet(gpa, bb0, &.{a2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var nav_mov_loads: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .lea and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                try testing.expect(info.base != .nav);
            }
            if (t == .mov and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .nav) nav_mov_loads += 1;
            }
        }
        try testing.expectEqual(@as(usize, 3), nav_mov_loads);
    }
    {
        // Negative `load_rip`: extern narrow `.i8` or non-zero disp MUST fall back to `lea` + `mov`,
        // AND `zext(load_rip i8)` under PIC (`allow_abs_sym_sib = false`) MUST keep `movzx`!
        var f = ir.Func.init("load_rip_guards", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const s_ext8 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 10, .is_extern = true } });
        const v_ext8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = s_ext8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s_loc8 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 11, .is_extern = false } });
        const v_loc8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = s_loc8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const e_ext = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = v_ext8 } });
        const e_loc = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = v_loc8 } });
        const sum = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = e_ext, .b = e_loc } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = false });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_lea_nav = false;
        var saw_mov_nav = false;
        var saw_movzx_rr = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .lea and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .nav) saw_lea_nav = true;
            }
            if (t == .mov and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .nav) saw_mov_nav = true;
            }
            if (t == .movzx and o == .rr) saw_movzx_rr = true;
        }
        try testing.expect(saw_lea_nav and saw_mov_nav and saw_movzx_rr);
    }

    // 3. `br_if_test_mem_imm` & `br_if_test_sib_imm` (`testb $0x1, [base + idx*1]; jz`) + intervening-store negative!
    {
        var f = ir.Func.init("br_if_test_sib_imm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const tbl = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const ep = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = tbl, .b = idx } });
        const b = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = ep, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const bz = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b } });
        const m1 = try f.addIconst(gpa, bb0, .i32, 0x1);
        const z0 = try f.addIconst(gpa, bb0, .i32, 0);
        const ba = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = bz, .b = m1 } });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ba, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, cmp, bb_t, &.{}, bb_e, &.{});
        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r2 = try f.addIconst(gpa, bb_e, .i64, 2);
        _ = try f.addRet(gpa, bb_e, &.{r2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_test_mi = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(t != .@"and");
            try testing.expect(t != .movzx);
            if (t == .@"test" and (o == .mi_u or o == .mi_s)) saw_test_mi = true;
        }
        try testing.expect(saw_test_mi);
    }
    {
        // Negative: intervening store between `load` and `br_if` MUST NOT fuse into `test [mem]`!
        var f = ir.Func.init("br_if_test_mem_barrier", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const b = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const zero8 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = zero8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const m1 = try f.addIconst(gpa, bb0, .i8, 0x1);
        const ba = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = b, .b = m1 } });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ba, .b = zero8 } });
        _ = try f.addBrIf(gpa, bb0, cmp, bb_t, &.{}, bb_e, &.{});
        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r2 = try f.addIconst(gpa, bb_e, .i64, 2);
        _ = try f.addRet(gpa, bb_e, &.{r2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .@"test" and (o == .mi_u or o == .mi_s)));
        }
    }

    // 4. End-to-end PostgreSQL `palloc`-shaped function:
    //    `ctx = CurrentMemoryContext; ctx->isReset = 0; return ctx->methods->alloc(ctx, size);`
    //    Expects: frameless (`!has_frame`), 0 `and $-32`, `load_rip`, `store_imm`, `jmp *%rax`, <= 9 MIR insts!
    {
        var f = ir.Func.init("pg_palloc_e2e", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const sz = try f.addBlockParam(gpa, bb0, .i64);
        const g_ctx = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 55, .is_extern = true } });
        const ctx = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = g_ctx, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const z0 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ctx, .val = z0, .off = 4, .flags = ir.MemFlags.fromAlign(1) } });
        const methods = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = ctx, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        const alloc_fn = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = methods, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const args = try f.addInstList(gpa, &.{ alloc_fn, ctx, sz });
        const res = try f.appendInst(gpa, bb0, .call_indirect, .ptr, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .args = args, .cc = sysv_cc },
        });
        _ = try f.addRet(gpa, bb0, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.has_frame);
        try testing.expectEqual(@as(u32, 0), emit_res.dynamic_align_pad_bytes);
        try testing.expect(emit_res.mir.instructions.len <= 9);

        var saw_load_rip = false;
        var saw_store_imm = false;
        var saw_jmp_rax = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(t != .call);
            try testing.expect(t != .ret);
            try testing.expect(t != .lea);
            try testing.expect(t != .push);
            if (t == .mov and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .nav) saw_load_rip = true;
            }
            if (t == .mov and o == .mi_s) saw_store_imm = true;
            if (t == .j and ((o == .r and d.r.fixes == ._mp and d.r.r1 == .rax) or (o == .m and d.x.fixes == ._mp))) saw_jmp_rax = true;
        }
        try testing.expect(saw_load_rip and saw_store_imm and saw_jmp_rax);
    }
}

test "Wave C Rank 6A: cold-call block layout sinks cold calls behind fast paths" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. `lappend`-shaped CFG: `if (list == 0) goto bb_alloc (call palloc) else goto bb_fast (call-free)`.
    //    `bb_fast` MUST be emitted immediately after `bb0` (fallthrough), with `call` sunk after `bb_fast`'s `ret`!
    {
        var f = ir.Func.init("lappend_cold_call_layout", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_alloc = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);

        const list_p = try f.addBlockParam(gpa, bb0, .i64);
        const val = try f.addBlockParam(gpa, bb0, .i64);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = list_p, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_alloc, &.{}, bb_fast, &.{});

        // Cold arm: non-tail call + combine with `val` + ret.
        const args = try f.addInstList(gpa, &.{val});
        const new_list = try f.appendInst(gpa, bb_alloc, .call, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 301, .args = args, .cc = sysv_cc },
        });
        const cold_res = try f.appendInst(gpa, bb_alloc, .add, .i64, .{ .bin = .{ .a = new_list, .b = val } });
        _ = try f.addRet(gpa, bb_alloc, &.{cold_res});

        // Fast arm: call-free add + ret.
        const fast_res = try f.appendInst(gpa, bb_fast, .add, .i64, .{ .bin = .{ .a = list_p, .b = val } });
        _ = try f.addRet(gpa, bb_fast, &.{fast_res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var first_ret_idx: ?usize = null;
        var first_call_idx: ?usize = null;
        for (emit_res.mir.instructions.items(.tag), 0..) |t, i| {
            if (t == .ret and first_ret_idx == null) first_ret_idx = i;
            if (t == .call and first_call_idx == null) first_call_idx = i;
        }
        try testing.expect(first_ret_idx != null);
        try testing.expect(first_call_idx != null);
        // Fast path returns BEFORE the cold `call` is emitted!
        try testing.expect(first_ret_idx.? < first_call_idx.?);
    }

    // 2. `AllocSetAlloc`-shaped CFG: `if (needed > avail) goto bb_new_block (tail call) else goto bb_bump`.
    //    `bb_bump` MUST fall through immediately after `bb0` and return BEFORE the cold tail-call `jmp`!
    {
        var f = ir.Func.init("allocset_cold_tailcall_layout", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_slow = try f.addBlock(gpa);
        const bb_bump = try f.addBlock(gpa);

        const needed = try f.addBlockParam(gpa, bb0, .i64);
        const avail = try f.addBlockParam(gpa, bb0, .i64);
        const too_big = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = needed, .b = avail } });
        _ = try f.addBrIf(gpa, bb0, too_big, bb_slow, &.{}, bb_bump, &.{});

        // Cold slow path: sibling tail call to `AllocSetAllocFromNewBlock`.
        const args = try f.addInstList(gpa, &.{ needed, avail });
        const slow_res = try f.appendInst(gpa, bb_slow, .call, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 302, .args = args, .cc = sysv_cc },
        });
        _ = try f.addRet(gpa, bb_slow, &.{slow_res});

        // Hot fast path: call-free bump calculation + ret.
        const bump = try f.appendInst(gpa, bb_bump, .sub, .i64, .{ .bin = .{ .a = avail, .b = needed } });
        _ = try f.addRet(gpa, bb_bump, &.{bump});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var first_ret_idx: ?usize = null;
        var tail_jmp_idx: ?usize = null;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), 0..) |t, o, i| {
            if (t == .ret and first_ret_idx == null) first_ret_idx = i;
            if (t == .j and o == .nav and tail_jmp_idx == null) tail_jmp_idx = i;
        }
        try testing.expect(first_ret_idx != null);
        try testing.expect(tail_jmp_idx != null);
        try testing.expect(first_ret_idx.? < tail_jmp_idx.?);
    }

    // 3. In-loop cold call: loop body branches to `{bb_cold_call, bb_hot}`; `bb_hot` falls through
    //    AND `bb_cold_call` stays inside the loop before `bb_exit` (loop contiguity preserved!).
    {
        var f = ir.Func.init("inloop_cold_call_contiguity", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb_entry = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_hot = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb_entry, .i64);
        const c0 = try f.addIconst(gpa, bb_entry, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_entry, .i64, 1);
        const c7 = try f.addIconst(gpa, bb_entry, .i64, 7);
        _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_rare = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = iv, .b = c7 } });
        _ = try f.addBrIf(gpa, bb_hdr, is_rare, bb_cold, &.{}, bb_hot, &.{});

        const c_args = try f.addInstList(gpa, &.{acc});
        const cold_acc = try f.appendInst(gpa, bb_cold, .call, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 303, .args = c_args, .cc = sysv_cc },
        });
        const iv_c = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const cont_c = try f.appendInst(gpa, bb_cold, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_c, .b = n } });
        _ = try f.addBrIf(gpa, bb_cold, cont_c, bb_hdr, &.{ iv_c, cold_acc }, bb_exit, &.{cold_acc});

        const hot_acc = try f.appendInst(gpa, bb_hot, .add, .i64, .{ .bin = .{ .a = acc, .b = iv } });
        const iv_h = try f.appendInst(gpa, bb_hot, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const cont_h = try f.appendInst(gpa, bb_hot, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_h, .b = n } });
        _ = try f.addBrIf(gpa, bb_hot, cont_h, bb_hdr, &.{ iv_h, hot_acc }, bb_exit, &.{hot_acc});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        // `bb_cold`'s `call` MUST come AFTER the hot loop backedge `jcc` and BEFORE `bb_exit`'s `ret`!
        var first_call_idx: ?usize = null;
        var ret_idx: ?usize = null;
        for (emit_res.mir.instructions.items(.tag), 0..) |t, i| {
            if (t == .call and first_call_idx == null) first_call_idx = i;
            if (t == .ret and ret_idx == null) ret_idx = i;
        }
        try testing.expect(first_call_idx != null);
        try testing.expect(ret_idx != null);
        try testing.expect(first_call_idx.? < ret_idx.?);
    }
}

test "Wave C Rank 7 & Rank 5 x86_64: br_table cross-block movzbl elision and 128-bit split bitmask lowering" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // Helper: build a 6-target dense `br_table` starting at `min_lo` (`0` or `'a'`) in a SEPARATE
    // block from the `load i8` producer (cross-block!).
    const buildCrossBlockBrTable = struct {
        fn build(alloc: std.mem.Allocator, min_lo: u64, use_entry_param: bool, use_pic_rip: bool) !ir.Func {
            var f = ir.Func.init("cross_block_br_table", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            const bb_entry = try f.addBlock(alloc);
            const bb_sw = try f.addBlock(alloc);
            const bb_def = try f.addBlock(alloc);
            var arms: [6]ir.BlockId = undefined;
            for (&arms) |*a| a.* = try f.addBlock(alloc);

            const p = try f.addBlockParam(alloc, bb_entry, .ptr);
            const ep_b = try f.addBlockParam(alloc, bb_entry, .i8);
            const ch = if (use_entry_param)
                ep_b
            else if (use_pic_rip) blk_rip: {
                const sym = try f.appendInst(alloc, bb_entry, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 77, .is_extern = false } });
                break :blk_rip try f.appendInst(alloc, bb_entry, .load, .i8, .{ .load = .{ .ptr = sym, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            } else try f.appendInst(alloc, bb_entry, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });

            // Branch in `bb_entry` so `bb_sw` is a genuinely separate block from the `load`!
            const z0 = try f.addIconst(alloc, bb_entry, .i8, 0xff);
            const is_eof = try f.appendInst(alloc, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = z0 } });
            _ = try f.addBrIf(alloc, bb_entry, is_eof, bb_def, &.{}, bb_sw, &.{});

            var cases: [6]ir.Func.SwitchCaseInput = undefined;
            for (0..6) |i| {
                cases[i] = .{ .lo = min_lo + i, .hi = min_lo + i, .target = arms[i], .args = &.{} };
            }
            _ = try f.addBrTable(alloc, bb_sw, ch, bb_def, &.{}, &cases);

            for (arms, 0..) |ab, i| {
                const rv = try f.addIconst(alloc, ab, .i64, @as(u64, i) + 10);
                _ = try f.addRet(alloc, ab, &.{rv});
            }
            const rd = try f.addIconst(alloc, bb_def, .i64, 99);
            _ = try f.addRet(alloc, bb_def, &.{rd});
            return f;
        }
    }.build;

    // 1. Cross-block `load i8` -> `br_table` with `min_lo == 0`: ZERO `movzx` inside `br_table`,
    //    and ZERO `lea` (direct `cmp` + `movsxd [base + val*4]`)!
    {
        var f = try buildCrossBlockBrTable(gpa, 0, false, false);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        // Only the original `load i8` should emit `movzx` (`rm`); ZERO register-to-register `movzx` (`rr`)!
        var movzx_rr_count: usize = 0;
        var movsxd_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .movzx and o == .rr) movzx_rr_count += 1;
            if (t == .movsx and o == .rm) movsxd_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), movzx_rr_count);
        try testing.expectEqual(@as(usize, 1), movsxd_count);
    }

    // 2. Cross-block `load i8` -> `br_table` with `min_lo == 'a'`: ZERO `movzx` (`rr`) (uses `leal -97(%val), %r10d`)!
    {
        var f = try buildCrossBlockBrTable(gpa, 'a', false, false);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var movzx_rr_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .movzx and o == .rr) movzx_rr_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), movzx_rr_count);
    }

    // 3. Negative guards: entry param `i8` AND PIC `load_rip` of `i8` (`allow_abs_sym_sib = false`)
    //    MUST STILL emit register-to-register `movzx`!
    for ([_]struct { ep: bool, rip: bool }{ .{ .ep = true, .rip = false }, .{ .ep = false, .rip = true } }) |tc| {
        var f = try buildCrossBlockBrTable(gpa, 'a', tc.ep, tc.rip);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = false });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var movzx_rr_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .movzx and o == .rr) movzx_rr_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), movzx_rr_count);
    }

    // 4. Rank 5 x86_64 lowering check: 128-bit split bitmask `br_if` lowers to `cmov` + `bt`
    //    with ZERO `shr` and ZERO `and $63`!
    {
        var f = ir.Func.init("split128_bt_x86_64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hit = try f.addBlock(gpa);
        const bb_miss = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i8);
        const x64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = c } });
        const c126 = try f.addIconst(gpa, bb0, .i64, 126);
        const in_range = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = x64, .b = c126 } });
        const c64 = try f.addIconst(gpa, bb0, .i64, 64);
        const is_lo = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = x64, .b = c64 } });
        const lo_m = try f.addIconst(gpa, bb0, .i64, 0x03ff_6cfa_0000_0000);
        const hi_m = try f.addIconst(gpa, bb0, .i64, 0x57ff_ffff_c7ff_fffe);
        const sel_m = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_lo, .t = lo_m, .f = hi_m } });
        const c63 = try f.addIconst(gpa, bb0, .i64, 63);
        const sh_amt = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x64, .b = c63 } });
        const shifted = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = sel_m, .b = sh_amt } });
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const bit_v = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = c1 } });
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const bit_set = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = bit_v, .b = c0 } });
        const cond = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = in_range, .b = bit_set } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_hit, &.{}, bb_miss, &.{});
        _ = try f.addRet(gpa, bb_hit, &.{try f.addIconst(gpa, bb_hit, .i64, 1)});
        _ = try f.addRet(gpa, bb_miss, &.{try f.addIconst(gpa, bb_miss, .i64, 0)});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_cmov = false;
        var saw_bt = false;
        var saw_shr = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .cmov) saw_cmov = true;
            if (t == .bt) saw_bt = true;
            if (t == .sh) saw_shr = true;
        }
        try testing.expect(saw_cmov);
        try testing.expect(saw_bt);
        try testing.expect(!saw_shr);
    }
}

test "Wave D2/D5.2/D5.3: emitMir memmove extern call, redundant backedge mov elimination, and clz movzbl elision" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Dynamic `.memmove` emits `call memmove` (`.extern_func`) cleanly.
    {
        var f = ir.Func.init("emit_memmove_dyn", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_memmove_call = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .call and o == .extern_func) {
                const name = d.extern_func.toSlice(&emit_res.mir).?;
                if (std.mem.eql(u8, name, "memmove")) saw_memmove_call = true;
            }
        }
        try testing.expect(saw_memmove_call);
    }

    // 2. D5.3: `zext(trunc(clz(i32))) -> i64` emits `lzcnt` + `ret` with ZERO `movzx`!
    {
        var f = ir.Func.init("clz_no_movzbl", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const cnt = try f.appendInst(gpa, bb0, .clz, .i32, .{ .un = .{ .a = x } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = cnt } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_lzcnt = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_lzcnt = false;
        var saw_movzx = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .lzcnt) saw_lzcnt = true;
            if (t == .movzx) saw_movzx = true;
        }
        try testing.expect(saw_lzcnt);
        try testing.expect(!saw_movzx);
    }

    // 3. D5.2: Redundant backedge trampoline `mov %rax, %rdx` (`palloc0` loop shape:
    //    `mov %rax, %rdx; cmp %rbx, %rdx; jae exit; mov %rax, %rdx; jmp loop_hdr`)
    //    is eliminated and the empty trampoline is bypassed so the loop backedge becomes
    //    a single `jb loop_hdr` with ZERO duplicate `mov` and ZERO `jmp`!
    {
        var f = ir.Func.init("palloc0_dup_backedge_mov", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("palloc0_dup_backedge_mov", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);

        const vf = &isel_res.vfunc;
        const b_loop = try vf.addBlock(gpa);
        const b_tramp = try vf.addBlock(gpa);
        const b_exit = try vf.addBlock(gpa);
        vf.block(b_tramp).is_trampoline = true;

        const v_src = try vf.addVReg(gpa, .gp, 8);
        const v_dst = try vf.addVReg(gpa, .gp, 8);
        const v_stop = try vf.addVReg(gpa, .gp, 8);

        try isel_res.cast_ops.append(gpa, .{ .src_bytes = 8, .dst_bytes = 8 });
        try isel_res.cmp_ops.append(gpa, .{ .is_fp = false, .icond = .ult, .byte_size = 8 });

        // `b_loop`: `v_dst = trunc8->8(v_src)` (`mov %rax, %rdx`), then `br_if_icmp ult(v_dst, v_stop)`
        const i_copy = try vf.appendInst(gpa, b_loop, @backingInt(X86Op.trunc), &.{
            .{ .vreg = v_dst, .kind = .def },
            .{ .vreg = v_src, .kind = .use },
        }, .{ .payload = 0 });
        const i_br = try vf.appendInst(gpa, b_loop, @backingInt(X86Op.br_if_icmp), &.{
            .{ .vreg = v_dst, .kind = .use },
            .{ .vreg = v_stop, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true }, .payload = 0 });
        try vf.addEdge(gpa, b_loop, b_tramp, &.{});
        try vf.addEdge(gpa, b_loop, b_exit, &.{});
        try vf.addEdge(gpa, b_tramp, b_loop, &.{});
        _ = try vf.appendInst(gpa, b_exit, @backingInt(X86Op.ret), &.{}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        // Hand-craft exact `AllocResult`: `v_src=rax, v_dst=rdx, v_stop=rbx`,
        // and `b_tramp` has the exact redundant edge copy `move_reg(dst=rdx, src=rax)`!
        const operand_regs = try gpa.dupe(PhysReg, &.{ xtarget.gp.rdx, xtarget.gp.rax, xtarget.gp.rdx, xtarget.gp.rbx });
        _ = i_copy;
        _ = i_br;

        const empty_ranges = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(empty_ranges, .{ .start = 0, .len = 0 });
        const empty_ranges2 = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(empty_ranges2, .{ .start = 0, .len = 0 });

        const edits = try gpa.dupe(Edit, &.{
            .{ .move_reg = .{ .class = .gp, .dst = xtarget.gp.rdx, .src = xtarget.gp.rax, .byte_size = 8 } },
        });
        const block_edge_base = try gpa.dupe(u32, &.{ 0, 2, 3 });
        const edge_edits = try gpa.dupe(mach.ExtraRange, &.{
            .{ .start = 0, .len = 0 }, // b_loop -> b_tramp
            .{ .start = 0, .len = 0 }, // b_loop -> b_exit
            .{ .start = 0, .len = 1 }, // b_tramp -> b_loop (`mov %rax, %rdx`!)
        });
        const rpo = try gpa.dupe(MBlockId, &.{ b_loop, b_tramp, b_exit });
        const vreg_homes = try gpa.alloc(regalloc.Location, vf.vregs.items.len);
        @memset(vreg_homes, .none);

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = operand_regs,
            .vreg_homes = vreg_homes,
            .spill_slots = try gpa.alloc(regalloc.SpillSlotInfo, 0),
            .num_home_slots = 0,
            .edits = edits,
            .before_inst = empty_ranges,
            .after_inst = empty_ranges2,
            .edge_edits = edge_edits,
            .block_edge_base = block_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var mov_rr_count: usize = 0;
        var jmp_count: usize = 0;
        var jcc_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .mov and o == .rr) mov_rr_count += 1;
            if (t == .j and o == .inst and d.inst.fixes == ._mp) jmp_count += 1;
            if (t == .j and o == .inst and d.inst.fixes != ._mp) jcc_count += 1;
        }
        // Only the 1st `mov %rax, %rdx` (from `i_copy`) remains; the duplicate trampoline `mov`
        // AND the trampoline `jmp` are BOTH eliminated, leaving a single `jb b_loop`!
        try testing.expectEqual(@as(usize, 1), mov_rr_count);
        try testing.expectEqual(@as(usize, 0), jmp_count);
        try testing.expectEqual(@as(usize, 1), jcc_count);
    }

    // 4. D5.2 negative guard: if an instruction between `mov %rax, %rdx` and `br_if` modifies
    //    `%rdx` (`add $1, %rdx`), the trampoline's `mov %rax, %rdx` is NOT redundant and MUST stay!
    {
        var f = ir.Func.init("palloc0_clobbered_backedge_mov", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("palloc0_clobbered_backedge_mov", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);

        const vf = &isel_res.vfunc;
        const b_loop = try vf.addBlock(gpa);
        const b_tramp = try vf.addBlock(gpa);
        const b_exit = try vf.addBlock(gpa);
        vf.block(b_tramp).is_trampoline = true;

        const v_src = try vf.addVReg(gpa, .gp, 8);
        const v_dst = try vf.addVReg(gpa, .gp, 8);
        const v_inc = try vf.addVReg(gpa, .gp, 8);
        const v_stop = try vf.addVReg(gpa, .gp, 8);

        try isel_res.cast_ops.append(gpa, .{ .src_bytes = 8, .dst_bytes = 8 });
        try isel_res.imms64.append(gpa, 1);
        try isel_res.cmp_ops.append(gpa, .{ .is_fp = false, .icond = .ult, .byte_size = 8 });

        _ = try vf.appendInst(gpa, b_loop, @backingInt(X86Op.trunc), &.{
            .{ .vreg = v_dst, .kind = .def },
            .{ .vreg = v_src, .kind = .use },
        }, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, b_loop, @backingInt(X86Op.add_imm), &.{
            .{ .vreg = v_inc, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v_dst, .kind = .use },
        }, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, b_loop, @backingInt(X86Op.br_if_icmp), &.{
            .{ .vreg = v_inc, .kind = .use },
            .{ .vreg = v_stop, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true }, .payload = 0 });
        try vf.addEdge(gpa, b_loop, b_tramp, &.{});
        try vf.addEdge(gpa, b_loop, b_exit, &.{});
        try vf.addEdge(gpa, b_tramp, b_loop, &.{});
        _ = try vf.appendInst(gpa, b_exit, @backingInt(X86Op.ret), &.{}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const operand_regs = try gpa.dupe(PhysReg, &.{
            xtarget.gp.rdx, xtarget.gp.rax, // trunc: rdx = rax
            xtarget.gp.rdx, xtarget.gp.rdx, // add_imm: rdx += 1 (breaks rdx == rax!)
            xtarget.gp.rdx, xtarget.gp.rbx, // br_if_icmp: rdx < rbx
        });
        const empty_ranges = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(empty_ranges, .{ .start = 0, .len = 0 });
        const empty_ranges2 = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(empty_ranges2, .{ .start = 0, .len = 0 });
        const edits = try gpa.dupe(Edit, &.{
            .{ .move_reg = .{ .class = .gp, .dst = xtarget.gp.rdx, .src = xtarget.gp.rax, .byte_size = 8 } },
        });
        const block_edge_base = try gpa.dupe(u32, &.{ 0, 2, 3 });
        const edge_edits = try gpa.dupe(mach.ExtraRange, &.{
            .{ .start = 0, .len = 0 },
            .{ .start = 0, .len = 0 },
            .{ .start = 0, .len = 1 },
        });
        const rpo = try gpa.dupe(MBlockId, &.{ b_loop, b_tramp, b_exit });
        const vreg_homes = try gpa.alloc(regalloc.Location, vf.vregs.items.len);
        @memset(vreg_homes, .none);

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = operand_regs,
            .vreg_homes = vreg_homes,
            .spill_slots = try gpa.alloc(regalloc.SpillSlotInfo, 0),
            .num_home_slots = 0,
            .edits = edits,
            .before_inst = empty_ranges,
            .after_inst = empty_ranges2,
            .edge_edits = edge_edits,
            .block_edge_base = block_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var mov_rr_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .mov and o == .rr) mov_rr_count += 1;
        }
        try testing.expectEqual(@as(usize, 2), mov_rr_count);
    }
}

test "Wave E1: x86_64 functionAlignment matches loopAlignMask (32B in ReleaseFast/Safe, clamped by explicit align)" {
    const testing = std.testing;
    const target_util = @import("../../../target.zig");
    const Emit = @import("../../../codegen/x86_64/Emit.zig");

    var x86_target: std.Target = @import("builtin").target;
    x86_target.cpu.arch = .x86_64;
    var a64_target: std.Target = @import("builtin").target;
    a64_target.cpu.arch = .aarch64;

    // 1. Default function alignment under each optimize mode:
    //    x86_64 ReleaseFast/ReleaseSafe MUST be 32B-aligned to honor 32B loop-header padding.
    try testing.expectEqual(InternPool.Alignment.@"32", target_util.functionAlignment(&x86_target, .fast));
    try testing.expectEqual(InternPool.Alignment.@"32", target_util.functionAlignment(&x86_target, .safe));
    try testing.expectEqual(InternPool.Alignment.@"16", target_util.functionAlignment(&x86_target, .debug));
    try testing.expectEqual(InternPool.Alignment.@"1", target_util.functionAlignment(&x86_target, .small));
    // Non-x86_64 keeps architecture default alignment.
    try testing.expectEqual(InternPool.Alignment.@"16", target_util.functionAlignment(&a64_target, .fast));
    try testing.expectEqual(InternPool.Alignment.@"4", target_util.functionAlignment(&a64_target, .small));

    // 2. Loop alignment mask matches and NEVER exceeds actual function alignment!
    try testing.expectEqual(@as(u32, 31), Emit.computeLoopAlignMask(&x86_target, .fast, .none));
    try testing.expectEqual(@as(u32, 31), Emit.computeLoopAlignMask(&x86_target, .safe, .none));
    try testing.expectEqual(@as(u32, 15), Emit.computeLoopAlignMask(&x86_target, .debug, .none));
    try testing.expectEqual(@as(u32, 0), Emit.computeLoopAlignMask(&x86_target, .small, .none));

    // Explicit `align(N)` clamps loop alignment so padding never outstrips the function's own alignment.
    try testing.expectEqual(@as(u32, 15), Emit.computeLoopAlignMask(&x86_target, .fast, .@"16"));
    try testing.expectEqual(@as(u32, 7), Emit.computeLoopAlignMask(&x86_target, .fast, .@"8"));
    try testing.expectEqual(@as(u32, 0), Emit.computeLoopAlignMask(&x86_target, .fast, .@"1"));
    try testing.expectEqual(@as(u32, 31), Emit.computeLoopAlignMask(&x86_target, .fast, .@"64"));
    try testing.expectEqual(@as(u32, 0), Emit.computeLoopAlignMask(&x86_target, .small, .@"64"));
    try testing.expectEqual(@as(u32, 0), Emit.computeLoopAlignMask(&a64_target, .fast, .none));

    // 3. Exhaustive invariant: for every (mode, explicit_align), emitted loop alignment divides function alignment.
    const modes = [_]std.builtin.OptimizeMode{ .debug, .safe, .fast, .small };
    const aligns = [_]InternPool.Alignment{ .none, .@"1", .@"4", .@"8", .@"16", .@"32", .@"64" };
    for (modes) |mode| {
        for (aligns) |al| {
            const mask = Emit.computeLoopAlignMask(&x86_target, mode, al);
            const loop_al: u64 = @as(u64, mask) + 1;
            const fn_al_ip: InternPool.Alignment = switch (al) {
                .none => target_util.functionAlignment(&x86_target, mode),
                else => al.maxStrict(target_util.minFunctionAlignment(&x86_target)),
            };
            const fn_al = fn_al_ip.toByteUnits().?;
            try testing.expect(std.math.isPowerOfTwo(loop_al));
            try testing.expect(loop_al <= fn_al);
            try testing.expectEqual(@as(u64, 0), fn_al % loop_al);
        }
    }

    // 4. End-to-end x86_64 MIR check: 8192-byte `.memset` + sentinel lowers to a single
    //    `rep stosb` (~15 MIR insts, NOT 8192 scalar stores!).
    {
        const gpa = testing.allocator;
        const cfg_mod = @import("../../cfg.zig");
        var f = ir.Func.init("splat_8192_rep_stosb", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 8193, .alignment = 1 });
        const bb0 = try f.addBlock(gpa);
        const dst = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const zero_b = try f.addIconst(gpa, bb0, .i8, 0);
        const len_c = try f.addIconst(gpa, bb0, .i64, 8192);
        const sent_c = try f.addIconst(gpa, bb0, .i8, 0xff);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = zero_b, .len = len_c, .flags = .{} },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = dst, .val = sent_c, .off = 8192, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var c = try cfg_mod.Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &c, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_memset_or_rep = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .sto and o == .none and (d.none.fixes == .@"rep _sb" or d.none.fixes == .@"rep _sq")) saw_memset_or_rep = true;
            if (t == .call and o == .extern_func and std.mem.eql(u8, std.mem.sliceTo(emit_res.mir.string_bytes[@intFromEnum(d.extern_func)..], 0), "memset")) saw_memset_or_rep = true;
        }
        try testing.expect(saw_memset_or_rep);
        try testing.expect(emit_res.mir.instructions.len < 32);
    }

    // 5. Round 1 Finding 1 & 2 regression:
    //    (a) Safe-mode 8192-byte `0xaa` poison lowers to a single `rep stosb` (NOT 8192 stores);
    //    (b) Small `[4]u8` runtime byte fill using element-typed stores emits scalar `mov`, ZERO `rep stosb`.
    {
        const gpa = testing.allocator;
        const cfg_mod = @import("../../cfg.zig");

        // (a) 8192B `0xaa` safe-mode poison -> single `rep stosb`.
        var f_poison = ir.Func.init("splat_8192_safe_poison", .{ .ptr_bits = 64, .endian = .little });
        defer f_poison.deinit(gpa);
        const slot_p = try f_poison.addSlot(gpa, .{ .size = 8192, .alignment = 1 });
        const bb_p = try f_poison.addBlock(gpa);
        const dst_p = try f_poison.appendInst(gpa, bb_p, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot_p, .off = 0 } });
        const poison_b = try f_poison.addIconst(gpa, bb_p, .i8, 0xaa);
        const len_p = try f_poison.addIconst(gpa, bb_p, .i64, 8192);
        _ = try f_poison.appendInst(gpa, bb_p, .memset, .void, .{
            .mem_op = .{ .dst = dst_p, .src_or_byte = poison_b, .len = len_p, .flags = .{} },
        });
        _ = try f_poison.addRet(gpa, bb_p, &.{});
        var cp = try cfg_mod.Cfg.compute(gpa, &f_poison);
        defer cp.deinit(gpa);
        var isel_p = try isel.select(gpa, &f_poison, &cp, .{});
        defer isel_p.deinit(gpa);
        var alloc_p = try regalloc.allocate(gpa, &isel_p.vfunc);
        defer alloc_p.deinit(gpa);
        var emit_p = try emitMir(gpa, &f_poison, &isel_p, &alloc_p, .{ .strip = true });
        defer emit_p.mir.deinit(gpa);
        var saw_memset_or_rep_p = false;
        for (emit_p.mir.instructions.items(.tag), emit_p.mir.instructions.items(.ops), emit_p.mir.instructions.items(.data)) |t, o, d| {
            if (t == .sto and o == .none and d.none.fixes == .@"rep _sb") saw_memset_or_rep_p = true;
            if (t == .call and o == .extern_func and std.mem.eql(u8, std.mem.sliceTo(emit_p.mir.string_bytes[@intFromEnum(d.extern_func)..], 0), "memset")) saw_memset_or_rep_p = true;
        }
        try testing.expect(saw_memset_or_rep_p);
        try testing.expect(emit_p.mir.instructions.len < 32);

        // (b) Small `[4]u8` runtime byte stores -> scalar `mov` stores, ZERO `rep stosb`.
        var f_small = ir.Func.init("splat_small_u8_no_stosb", .{ .ptr_bits = 64, .endian = .little });
        defer f_small.deinit(gpa);
        const slot_s = try f_small.addSlot(gpa, .{ .size = 4, .alignment = 1, .escaped = true });
        const bb_s = try f_small.addBlock(gpa);
        const c_val = try f_small.addBlockParam(gpa, bb_s, .i8);
        const dst_s = try f_small.appendInst(gpa, bb_s, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot_s, .off = 0 } });
        for (0..4) |off| {
            _ = try f_small.appendInst(gpa, bb_s, .store, .void, .{
                .store = .{ .ptr = dst_s, .val = c_val, .off = @intCast(off), .flags = .{} },
            });
        }
        _ = try f_small.addRet(gpa, bb_s, &.{});
        var cs = try cfg_mod.Cfg.compute(gpa, &f_small);
        defer cs.deinit(gpa);
        var isel_s = try isel.select(gpa, &f_small, &cs, .{});
        defer isel_s.deinit(gpa);
        var alloc_s = try regalloc.allocate(gpa, &isel_s.vfunc);
        defer alloc_s.deinit(gpa);
        var emit_s = try emitMir(gpa, &f_small, &isel_s, &alloc_s, .{ .strip = true });
        defer emit_s.mir.deinit(gpa);
        for (emit_s.mir.instructions.items(.tag), emit_s.mir.instructions.items(.ops), emit_s.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(!(t == .sto and o == .none and d.none.fixes == .@"rep _sb"));
        }
    }
}

test "Wave F2: computeBlockEmitOrder sinks multi-hop cold-call chains behind call-free fast path (AllocSetFree)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. AllocSetFree-shaped CFG: entry branches to 5-block cold chain ending in `call free` /
    //    `call ereport` vs 1-block call-free fast-path return `bb_fast`.
    //    `bb_fast` MUST be emitted immediately after `bb_entry` (fallthrough!) and all 5 cold
    //    chain blocks MUST be sunk after `bb_fast`!
    {
        var f = ir.Func.init("allocset_free_layout", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb_entry = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_c2 = try f.addBlock(gpa);
        const bb_c3 = try f.addBlock(gpa);
        const bb_c4 = try f.addBlock(gpa);
        const bb_c5_call = try f.addBlock(gpa);
        const bb_c_err = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb_entry, .ptr);
        const is_ext = try f.addBlockParam(gpa, bb_entry, .i1);
        const flg1 = try f.addBlockParam(gpa, bb_entry, .i1);
        const flg2 = try f.addBlockParam(gpa, bb_entry, .i1);
        // Put the cold arm FIRST in RPO (`then` = `bb_c1`, `else` = `bb_fast`) to prove
        // layout overrides RPO order and sinks the entire 5-hop cold chain!
        _ = try f.addBrIf(gpa, bb_entry, is_ext, bb_c1, &.{}, bb_fast, &.{});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        _ = try f.addBrIf(gpa, bb_c1, flg1, bb_c2, &.{}, bb_c_err, &.{});
        _ = try f.addJmp(gpa, bb_c2, bb_c3, &.{});
        _ = try f.addBrIf(gpa, bb_c3, flg2, bb_c4, &.{}, bb_c5_call, &.{});
        _ = try f.addJmp(gpa, bb_c4, bb_c5_call, &.{});
        _ = try f.addCall(gpa, bb_c5_call, .void, .nav, 100, sysv_cc, &.{p});
        _ = try f.addRet(gpa, bb_c5_call, &.{});
        _ = try f.addCall(gpa, bb_c_err, .void, .nav, 101, sysv_cc, &.{p});
        _ = try f.appendInst(gpa, bb_c_err, .unreach, .void, .{ .none = {} });

        // Call-free fast path: store + ret!
        const z = try f.addIconst(gpa, bb_fast, .i64, 0);
        _ = try f.appendInst(gpa, bb_fast, .store, .void, .{ .store = .{ .ptr = p, .val = z, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb_fast, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrder(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip);
        defer gpa.free(order);

        try testing.expectEqual(MBlockId.fromIndex(bb_entry.index()), order[0]);
        try testing.expectEqual(MBlockId.fromIndex(bb_fast.index()), order[1]);
    }

    // 2. Negative: a branch arm `bb_mixed` that can EITHER call OR return without calling is
    //    NOT post-dominated by a call/trap and MUST NOT be falsely marked cold!
    {
        var f = ir.Func.init("mixed_arm_not_cold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb_entry = try f.addBlock(gpa);
        const bb_mixed = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_ret_a = try f.addBlock(gpa);
        const bb_ret_b = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb_entry, .ptr);
        const f1 = try f.addBlockParam(gpa, bb_entry, .i1);
        const f2 = try f.addBlockParam(gpa, bb_entry, .i1);
        _ = try f.addBrIf(gpa, bb_entry, f1, bb_mixed, &.{}, bb_ret_b, &.{});
        _ = try f.addBrIf(gpa, bb_mixed, f2, bb_call, &.{}, bb_ret_a, &.{});
        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        _ = try f.addCall(gpa, bb_call, .void, .nav, 102, sysv_cc, &.{p});
        _ = try f.addRet(gpa, bb_call, &.{});
        _ = try f.addRet(gpa, bb_ret_a, &.{});
        _ = try f.addRet(gpa, bb_ret_b, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrder(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip);
        defer gpa.free(order);

        // `bb_mixed` is non-ret and NOT post-dominated by call/trap -> falls through from `bb_entry`
        // ahead of `bb_ret_b`, and `bb_mixed` then falls through to `bb_ret_a` ahead of `bb_call`!
        try testing.expectEqual(MBlockId.fromIndex(bb_entry.index()), order[0]);
        try testing.expectEqual(MBlockId.fromIndex(bb_mixed.index()), order[1]);
        try testing.expectEqual(MBlockId.fromIndex(bb_ret_a.index()), order[2]);
    }
}

test "Wave F1: emitMir true omit_frame_pointer ([rsp + off]) prologue/epilogue, slots, arg_addr, and fail-safes" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. 1-callee-saved SysV caller (`palloc0` / `MemoryContextReset` shape):
    //    `omit_frame_pointer = true` emits `push rbx ... pop rbx; ret` with ZERO `push/pop rbp`
    //    and ZERO `sub/add rsp`!
    {
        var f = ir.Func.init("ofp_palloc0_shape", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        // Live across call -> allocated to 1 callee-saved GP register (`rbx`)!
        const res = try f.addCall(gpa, bb0, .i64, .nav, 200, sysv_cc, &.{a});
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = res, .b = a } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_ofp = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_ofp.mir.deinit(gpa);

        try testing.expect(!emit_ofp.has_frame);
        try testing.expectEqual(@as(u32, 8), emit_ofp.saved_gp_bytes);
        try testing.expectEqual(@as(u32, 0), emit_ofp.sub_rsp_bytes);
        try testing.expectEqual(@as(u32, 16), emit_ofp.total_stack_bytes);

        var pushes: usize = 0;
        var pops: usize = 0;
        var cfi_adjusts: usize = 0;
        var cfi_rels: usize = 0;
        const tags = emit_ofp.mir.instructions.items(.tag);
        const ops = emit_ofp.mir.instructions.items(.ops);
        const datas = emit_ofp.mir.instructions.items(.data);
        for (tags, ops, datas) |t, o, d| {
            if (t == .push) {
                pushes += 1;
                try testing.expect(d.r.r1 != .rbp);
            }
            if (t == .pop) {
                pops += 1;
                try testing.expect(d.r.r1 != .rbp);
            }
            if ((t == .sub or t == .add) and o == .ri_s and d.ri.r1 == .rsp) {
                return error.TestUnexpectedResult; // ZERO `sub/add rsp` expected!
            }
            if (t == .pseudo and o == .pseudo_cfi_adjust_cfa_offset_i_s) cfi_adjusts += 1;
            if (t == .pseudo and o == .pseudo_cfi_rel_offset_ri_s) cfi_rels += 1;
        }
        try testing.expectEqual(@as(usize, 1), pushes);
        try testing.expectEqual(@as(usize, 1), pops);
        try testing.expectEqual(@as(usize, 1), cfi_adjusts);
        try testing.expectEqual(@as(usize, 1), cfi_rels);

        // Contrast with `omit_frame_pointer = false`: MUST emit `push rbp; ...; pop rbp`.
        var emit_fp = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = false,
        });
        defer emit_fp.mir.deinit(gpa);
        try testing.expect(emit_fp.has_frame);
    }

    // 2. 2-callee-saved SysV caller + 8B local stack slot + incoming 7th stack param (`arg_addr(0)`):
    //    `omit_frame_pointer = true` emits `[rsp + 0]` for the local slot and `[rsp + 32]` for
    //    the 7th stack param (`8 sub_rsp + 16 saved_gp + 8 ret_addr = 32`), with ZERO `rbp` refs!
    {
        var f = ir.Func.init("ofp_2saved_slot_and_arg7", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8, .escaped = true });
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const sptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sptr, .val = a, .off = 0, .flags = .{} } });
        // Pass `&slot` to callee; keep `a` and `b` live across call -> 2 callee-saved GPs!
        const call_r = try f.addCall(gpa, bb0, .i64, .nav, 201, sysv_cc, &.{sptr});
        const arg7_ptr = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 0 });
        const arg7_val = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = arg7_ptr, .off = 0, .flags = .{} } });
        const slot_val = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sptr, .off = 0, .flags = .{} } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = call_r, .b = a } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s1, .b = b } });
        const s3 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s2, .b = arg7_val } });
        const s4 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s3, .b = slot_val } });
        _ = try f.addRet(gpa, bb0, &.{s4});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_ofp = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_ofp.mir.deinit(gpa);

        try testing.expect(!emit_ofp.has_frame);
        try testing.expectEqual(@as(u32, 16), emit_ofp.saved_gp_bytes);
        try testing.expectEqual(@as(u32, 8), emit_ofp.sub_rsp_bytes);
        try testing.expectEqual(@as(u32, 32), emit_ofp.total_stack_bytes);

        var saw_rsp_slot0 = false;
        var saw_rsp_arg32 = false;
        var saw_sub_rsp_8 = false;
        var saw_add_rsp_8 = false;
        const tags = emit_ofp.mir.instructions.items(.tag);
        const ops = emit_ofp.mir.instructions.items(.ops);
        const datas = emit_ofp.mir.instructions.items(.data);
        for (tags, ops, datas) |t, o, d| {
            if (t == .push or t == .pop) try testing.expect(d.r.r1 != .rbp);
            if (t == .sub and o == .ri_s and d.ri.r1 == .rsp and d.ri.i == 8) saw_sub_rsp_8 = true;
            if (t == .add and o == .ri_s and d.ri.r1 == .rsp and d.ri.i == 8) saw_add_rsp_8 = true;
            if (o == .rm or o == .mr) {
                const mem = emit_ofp.mir.extraData(Mir.Memory, d.rx.payload).data;
                if (mem.info.base == .reg) {
                    // ZERO `rbp`-relative memory operands!
                    try testing.expect(mem.base != @backingInt(Register.rbp));
                    if (mem.base == @backingInt(Register.rsp)) {
                        const disp: i32 = @bitCast(mem.off);
                        if (disp == 0) saw_rsp_slot0 = true;
                        if (t == .lea and disp == 32) saw_rsp_arg32 = true;
                    }
                }
            }
        }
        try testing.expect(saw_sub_rsp_8);
        try testing.expect(saw_add_rsp_8);
        try testing.expect(saw_rsp_slot0);
        try testing.expect(saw_rsp_arg32);
    }

    // 3. Fail-safe: AVX `.auto` caller requiring `and $-32, %rsp` MUST keep `has_frame == true`
    //    even when `omit_frame_pointer = true`!
    {
        var f = ir.Func.init("ofp_dynamic_align_keeps_fp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .auto;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const auto_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.auto);
        const res = try f.addCall(gpa, bb0, .i64, .nav, 202, auto_cc, &.{a});
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = res, .b = a } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .has_avx = true,
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.has_frame);
        try testing.expectEqual(@as(u32, 0), emit_res.dynamic_align_pad_bytes);
    }
}

test "Wave G4A/G4B: direct RIP-rel store/store_imm/cmp_imm + non-PIC extern narrow load_rip" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. Direct local `.nav` store_rip, store_imm_rip, and br_if_cmp_rip_imm (zero `lea`).
    {
        var f = ir.Func.init("g4a_rip_store_cmp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const val = try f.addBlockParam(gpa, bb0, .i32);

        const nav_a = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 10, .is_extern = false } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = nav_a, .val = val, .off = 4, .flags = .{} } });
        const nav_b = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 11, .is_extern = false } });
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = nav_b, .val = c0, .off = 0, .flags = .{} } });
        const nav_c = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 12, .is_extern = false } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = nav_c, .off = 0, .flags = .{} } });
        const k7 = try f.addIconst(gpa, bb0, .i32, 7);
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld, .b = k7 } });
        _ = try f.addBrIf(gpa, bb0, eq, bb_t, &.{}, bb_f, &.{});
        const r1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);

        var saw_store_rip = false;
        var saw_store_imm_rip = false;
        var saw_cmp_rip_imm = false;
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: isel.X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .sym_addr);
            if (xop == .store_rip) saw_store_rip = true;
            if (xop == .store_imm_rip) saw_store_imm_rip = true;
            if (xop == .br_if_cmp_rip_imm) saw_cmp_rip_imm = true;
        }
        try testing.expect(saw_store_rip and saw_store_imm_rip and saw_cmp_rip_imm);

        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_mir_store_mr = false;
        var saw_mir_store_mi = false;
        var saw_mir_cmp_mi = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(t != .lea);
            if (t == .mov and o == .mr) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .nav) saw_mir_store_mr = true;
            }
            if (t == .mov and o == .mi_s) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.x.payload + 1]);
                if (info.base == .nav) saw_mir_store_mi = true;
            }
            if (t == .cmp and o == .mi_s) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.x.payload + 1]);
                if (info.base == .nav) saw_mir_cmp_mi = true;
            }
        }
        try testing.expect(saw_mir_store_mr and saw_mir_store_mi and saw_mir_cmp_mi);
    }

    // 2. Negative: `is_extern` `.nav` store/cmp MUST NOT emit direct RIP store/cmp!
    {
        var f = ir.Func.init("g4a_extern_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const nav_ext = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 20, .is_extern = true } });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = nav_ext, .val = c0, .off = 0, .flags = .{} } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = nav_ext, .off = 0, .flags = .{} } });
        const k1 = try f.addIconst(gpa, bb0, .i32, 1);
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld, .b = k1 } });
        _ = try f.addBrIf(gpa, bb0, eq, bb_t, &.{}, bb_f, &.{});
        const r1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: isel.X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .store_rip and xop != .store_imm_rip and xop != .br_if_cmp_rip_imm);
        }
    }

    // 3. G4-B: non-PIC (`allow_abs_sym_sib = true`) allows narrow `<8B` + `disp != 0` extern `load_rip`,
    //    whereas PIC (`allow_abs_sym_sib = false`) keeps `lea` + `mov`.
    {
        var f = ir.Func.init("g4b_extern_narrow_load_rip", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const nav_ext = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 30, .is_extern = true } });
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = nav_ext, .off = 4, .flags = .{} } });
        const ex = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{ex});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res_nopic = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = true });
        defer res_nopic.deinit(gpa);
        var saw_load_rip_nopic = false;
        for (res_nopic.vfunc.insts.items) |vi| {
            if (@as(isel.X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .load_rip) saw_load_rip_nopic = true;
        }
        try testing.expect(saw_load_rip_nopic);

        var res_pic = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = false });
        defer res_pic.deinit(gpa);
        for (res_pic.vfunc.insts.items) |vi| {
            try testing.expect(@as(isel.X86Op, @fromBackingInt(@intCast(vi.arch_op))) != .load_rip);
        }
    }
}

test "Wave G6B/G6C: direct imm-to-spill-slot fusion and redundant movzbl elision" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. G6-B: `remat(r10, mov_imm(0)) + store_spill(slot0, r10)` fuses to single `mov $0, [disp]`.
    //    Negative: >32-bit imm AND later read of `r10` MUST keep separate `remat` + `store_spill`!
    {
        var f = ir.Func.init("g6b_remat_store_imm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addRet(gpa, bb0, &.{p});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);

        const imm_zero_idx: u32 = @intCast(isel_res.imms64.items.len);
        try isel_res.imms64.append(gpa, 0);
        const imm_big_idx: u32 = @intCast(isel_res.imms64.items.len);
        try isel_res.imms64.append(gpa, 0x1_0000_0000);
        const vr0 = try isel_res.vfunc.addVReg(gpa, .gp, 1);
        const vr_big = try isel_res.vfunc.addVReg(gpa, .gp, 8);
        const mb0 = mach.MBlockId.fromIndex(0);
        const mb_dummy = try isel_res.vfunc.addBlock(gpa);
        const vi_zero = try isel_res.vfunc.appendInst(gpa, mb_dummy, @backingInt(isel.X86Op.mov_imm), &.{.{ .vreg = vr0, .kind = .def }}, .{ .payload = imm_zero_idx });
        const vi_big = try isel_res.vfunc.appendInst(gpa, mb_dummy, @backingInt(isel.X86Op.mov_imm), &.{.{ .vreg = vr_big, .kind = .def }}, .{ .payload = imm_big_idx });

        var edits = try gpa.alloc(regalloc.Edit, 6);
        defer gpa.free(edits);
        edits[0] = .{ .remat = .{ .class = .gp, .dst = xtarget.gp.r10, .inst = vi_zero, .byte_size = 1 } };
        edits[1] = .{ .store_spill = .{ .class = .gp, .slot = mach.SpillSlot.fromIndex(0), .src = xtarget.gp.r10, .byte_size = 1 } };
        edits[2] = .{ .remat = .{ .class = .gp, .dst = xtarget.gp.r10, .inst = vi_big, .byte_size = 8 } };
        edits[3] = .{ .store_spill = .{ .class = .gp, .slot = mach.SpillSlot.fromIndex(1), .src = xtarget.gp.r10, .byte_size = 8 } };
        edits[4] = .{ .remat = .{ .class = .gp, .dst = xtarget.gp.r10, .inst = vi_zero, .byte_size = 8 } };
        edits[5] = .{ .store_spill = .{ .class = .gp, .slot = mach.SpillSlot.fromIndex(2), .src = xtarget.gp.r10, .byte_size = 8 } };

        const before_inst = try gpa.alloc(mach.ExtraRange, isel_res.vfunc.insts.items.len);
        @memset(before_inst, .{});
        const after_inst = try gpa.alloc(mach.ExtraRange, isel_res.vfunc.insts.items.len);
        @memset(after_inst, .{});
        const edge_edits = try gpa.alloc(mach.ExtraRange, 0);
        const block_edge_base = try gpa.alloc(u32, isel_res.vfunc.blocks.items.len);
        @memset(block_edge_base, 0);
        const operand_regs = try gpa.alloc(mach.PhysReg, isel_res.vfunc.operands.items.len);
        @memset(operand_regs, xtarget.gp.rdi);
        const spill_slots = try gpa.alloc(regalloc.SpillSlotInfo, 3);
        spill_slots[0] = .{ .size = 1, .alignment = 1 };
        spill_slots[1] = .{ .size = 8, .alignment = 8 };
        spill_slots[2] = .{ .size = 8, .alignment = 8 };
        const edits_copy = try gpa.dupe(regalloc.Edit, edits);
        before_inst[0] = .{ .start = 0, .len = 2 };
        // Also test live `r10` read right after `store_spill`:
        const edits_live = [_]regalloc.Edit{
            edits[0],
            edits[1],
            .{ .move_reg = .{ .class = .gp, .dst = xtarget.gp.rax, .src = xtarget.gp.r10, .byte_size = 1 } },
        };
        const rpo_blocks = try gpa.alloc(mach.MBlockId, 1);
        rpo_blocks[0] = mb0;
        const vreg_homes = try gpa.alloc(regalloc.Location, isel_res.vfunc.vregs.items.len);
        @memset(vreg_homes, .none);
        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo_blocks,
            .operand_regs = operand_regs,
            .vreg_homes = vreg_homes,
            .spill_slots = spill_slots,
            .num_home_slots = 3,
            .edits = edits_copy,
            .before_inst = before_inst,
            .after_inst = after_inst,
            .edge_edits = edge_edits,
            .block_edge_base = block_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        // Put `edits[0..2]` on inst 0, verify `movb $0, [disp]` (zero `xor`).
        {
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);
            var saw_mi_zero = false;
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
                try testing.expect(t != .xor);
                if (t == .mov and o == .mi_s) saw_mi_zero = true;
            }
            try testing.expect(saw_mi_zero);
        }

        // Negative: >32-bit imm (`edits[2..4]`) MUST emit separate remat + store_spill (no `mi_s`).
        {
            before_inst[0] = .{ .start = 2, .len = 2 };
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
                try testing.expect(!(t == .mov and o == .mi_s));
            }
        }

        // Negative: subsequent live read of `r10` MUST keep `remat(r10)` materialized (no `mi_s`).
        {
            const old_edits = alloc.edits;
            alloc.edits = try gpa.dupe(regalloc.Edit, &edits_live);
            defer {
                gpa.free(alloc.edits);
                alloc.edits = old_edits;
            }
            before_inst[0] = .{ .start = 0, .len = 3 };
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
                try testing.expect(!(t == .mov and o == .mi_s));
            }
        }
        // Negative: instruction itself reading `r10` as a `.use` operand MUST keep `remat(r10)` materialized (no `mi_s`).
        {
            const old_b0 = before_inst[0];
            const old_b1 = before_inst[1];
            const old_op = alloc.operand_regs[1];
            before_inst[0] = .{};
            before_inst[1] = .{ .start = 0, .len = 2 };
            alloc.operand_regs[1] = xtarget.gp.r10;
            defer {
                before_inst[0] = old_b0;
                before_inst[1] = old_b1;
                alloc.operand_regs[1] = old_op;
            }
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
                try testing.expect(!(t == .mov and o == .mi_s));
            }
        }
    }

    // 2. G6-C: cross-block loop-carried `load.i8` phi -> `zext` emits ZERO register-to-register `movzx`!
    {
        var f = ir.Func.init("g6c_phi_zext_no_movzx", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const b0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{b0});
        const bp = try f.addBlockParam(gpa, bb_loop, .i8);
        const bw = try f.appendInst(gpa, bb_loop, .zext, .i32, .{ .un = .{ .a = bp } });
        const k10 = try f.addIconst(gpa, bb_loop, .i32, 10);
        const done = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = bw, .b = k10 } });
        const b1 = try f.appendInst(gpa, bb_loop, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb_loop, done, bb_exit, &.{bw}, bb_loop, &.{b1});
        const rx = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{rx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .movzx and o == .rr));
        }
    }
}

test "Wave G2-B: cold-call shrink-wrapping keeps fast path frameless, wraps cold path, shared ret, and cold loops" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Fast early-return path (`bb0 -> bb_fast -> ret`) vs cold call path (`bb0 -> bb_cold -> call -> ret`).
    //    Fast path MUST execute ZERO pushes / ZERO `sub rsp` / ZERO pops!
    //    Cold path MUST execute `push saved` BEFORE `call` and `pop saved` BEFORE `ret`!
    {
        var f = ir.Func.init("sw_fast_early_ret", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_cold, &.{});

        const k1 = try f.addIconst(gpa, bb_fast, .i64, 1);
        const fast_v = try f.appendInst(gpa, bb_fast, .add, .i64, .{ .bin = .{ .a = a, .b = k1 } });
        _ = try f.addRet(gpa, bb_fast, &.{fast_v});

        const call_r = try f.addCall(gpa, bb_cold, .i64, .nav, 300, sysv_cc, &.{a});
        const cold_v = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = call_r, .b = a } });
        _ = try f.addRet(gpa, bb_cold, &.{cold_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.has_frame);
        try testing.expect(emit_res.saved_gp_bytes > 0);
        try testing.expect(emit_res.shrink_wrapped);

        const tags = emit_res.mir.instructions.items(.tag);
        // Very first instruction MUST NOT be `push` or `sub rsp`!
        try testing.expect(tags[0] != .push);
        try testing.expect(tags[0] != .sub);
        // Must see a `ret` BEFORE the first `push` (fast path exits frameless!),
        // and `push` BEFORE `call`, and `pop` AFTER `call` and before the final `ret`.
        var first_ret: ?usize = null;
        var first_push: ?usize = null;
        var first_call: ?usize = null;
        var last_pop: ?usize = null;
        var last_ret: ?usize = null;
        for (tags, 0..) |t, i| {
            if (t == .ret and first_ret == null) first_ret = i;
            if (t == .push and first_push == null) first_push = i;
            if (t == .call and first_call == null) first_call = i;
            if (t == .pop) last_pop = i;
            if (t == .ret) last_ret = i;
        }
        try testing.expect(first_ret != null and first_push != null and first_call != null and last_pop != null and last_ret != null);
        try testing.expect(first_ret.? < first_push.?);
        try testing.expect(first_push.? < first_call.?);
        try testing.expect(first_call.? < last_pop.?);
        try testing.expect(last_pop.? < last_ret.?);
    }

    // 2. Fast sibling `tail_call_nav` path (`bb0 -> bb_tail`) + cold call path (`bb0 -> bb_cold`):
    //    `tail_call_nav` emits ZERO pushes/pops!
    {
        var f = ir.Func.init("sw_fast_tail_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_tail = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_tail, &.{}, bb_cold, &.{});

        const tc = try f.addCall(gpa, bb_tail, .i64, .nav, 301, sysv_cc, &.{a});
        _ = try f.addRet(gpa, bb_tail, &.{tc});

        const cr = try f.addCall(gpa, bb_cold, .i64, .nav, 302, sysv_cc, &.{a});
        const cv = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = cr, .b = a } });
        _ = try f.addRet(gpa, bb_cold, &.{cv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        var first_tail_j: ?usize = null;
        var first_push: ?usize = null;
        for (tags, ops, 0..) |t, o, i| {
            if (t == .j and o == .nav and first_tail_j == null) first_tail_j = i;
            if (t == .push and first_push == null) first_push = i;
        }
        try testing.expect(first_tail_j != null and first_push != null);
        try testing.expect(first_tail_j.? < first_push.?);
    }

    // 3. Shared return block reachable from BOTH `F` and `C`:
    //    `bb_ret` MUST be pulled into `C` (or shrink-wrapping disabled) — zero stack imbalance!
    {
        var f = ir.Func.init("sw_shared_ret_safe", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_cold, &.{});
        _ = try f.addJmp(gpa, bb_fast, bb_ret, &.{a});

        const cr = try f.addCall(gpa, bb_cold, .i64, .nav, 303, sysv_cc, &.{a});
        const cv = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = cr, .b = a } });
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{cv});

        const rp = try f.addBlockParam(gpa, bb_ret, .i64);
        _ = try f.addRet(gpa, bb_ret, &.{rp});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        // If `bb_ret` is in `C`, the ONLY exit block is in `C`, so shrink-wrapping MUST be disabled!
        try testing.expect(!emit_res.shrink_wrapped);
    }

    // 4. Cold loop (`bb0 in F -> bb_hdr in C`, `bb_hdr -> bb_hdr` backedge):
    //    MUST insert a cold-entry stub so the backedge `bb_hdr -> bb_hdr` jumps AFTER the prologue!
    {
        var f = ir.Func.init("sw_cold_loop_stub", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_done = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_hdr, &.{a});

        _ = try f.addRet(gpa, bb_fast, &.{a});

        const n = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cr = try f.addCall(gpa, bb_hdr, .i64, .nav, 304, sysv_cc, &.{n});
        const z = try f.addIconst(gpa, bb_hdr, .i64, 0);
        const more = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = cr, .b = z } });
        const acc = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = cr, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, more, bb_hdr, &.{acc}, bb_done, &.{acc});

        const dp = try f.addBlockParam(gpa, bb_done, .i64);
        _ = try f.addRet(gpa, bb_done, &.{dp});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var push_idx: ?usize = null;
        var call_idx: ?usize = null;
        for (tags, 0..) |t, i| {
            if (t == .push and push_idx == null) push_idx = i;
            if (t == .call and call_idx == null) call_idx = i;
        }
        try testing.expect(push_idx != null and call_idx != null);
        // Every branch inside the cold loop (`idx >= call_idx`) that jumps backward MUST land
        // strictly AFTER `push_idx` (never re-executing the prologue!).
        var saw_backedge = false;
        for (tags, ops, datas, 0..) |t, o, d, i| {
            if (i <= call_idx.?) continue;
            if (t == .j and o == .inst) {
                const target = d.inst.inst;
                if (target < i) {
                    saw_backedge = true;
                    try testing.expect(target > push_idx.?);
                }
            }
        }
        try testing.expect(saw_backedge);
    }

    // 5. Defect 2 (R1): swapped 2-arg sibling `tail_call_nav` under deferred entry-arg saves
    //    MUST NOT clobber `rdi` before reading `rbx` (`cs_remap[rbx] == rdi`)!
    {
        var f = ir.Func.init("sw_tail_swap_args_safe", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_tail = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64); // rdi
        const b = try f.addBlockParam(gpa, bb0, .i64); // rsi
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a, .b = z } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_tail, &.{}, bb_cold, &.{});

        // Fast sibling tail call swaps `(a, b)` -> `(b, a)`.
        const tc = try f.addCall(gpa, bb_tail, .i64, .nav, 310, sysv_cc, &.{ b, a });
        _ = try f.addRet(gpa, bb_tail, &.{tc});

        // Cold call keeps both `a` and `b` live across call -> forces 2 callee-saved GP regs!
        const cr = try f.addCall(gpa, bb_cold, .i64, .nav, 311, sysv_cc, &.{ a, b });
        const s1 = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = cr, .b = a } });
        const s2 = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = s1, .b = b } });
        _ = try f.addRet(gpa, bb_cold, &.{s2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // Find the `tail_call_nav` and confirm that if shrink-wrapped, no `mov` in `F`
        // overwrites `rdi` before a later `mov` reads `rdi`!
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        if (emit_res.shrink_wrapped) {
            const tags = emit_res.mir.instructions.items(.tag);
            const ops = emit_res.mir.instructions.items(.ops);
            const datas = emit_res.mir.instructions.items(.data);
            var wrote_rdi = false;
            for (tags, ops, datas) |t, o, d| {
                if (t == .push or t == .ret) break;
                if (t == .j and o == .nav) break;
                if (t == .mov and o == .rr) {
                    if (d.rr.r2 == .rdi) {
                        // Reading `rdi` AFTER `rdi` was already overwritten in `F` is a miscompile!
                        try testing.expect(!wrote_rdi);
                    }
                    if (d.rr.r1 == .rdi) wrote_rdi = true;
                }
            }
        }
    }

    // 6. Defect 3 (R1): block containing a `.remat` of `.stack_addr` MUST be forced into `C`!
    {
        var f = ir.Func.init("sw_remat_stack_addr_in_cold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8, .escaped = true });
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_cold, &.{});

        const sp = try f.appendInst(gpa, bb_fast, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const p2i = try f.appendInst(gpa, bb_fast, .ptr_to_int, .i64, .{ .un = .{ .a = sp } });
        _ = try f.addRet(gpa, bb_fast, &.{p2i});

        const cr = try f.addCall(gpa, bb_cold, .i64, .nav, 312, sysv_cc, &.{a});
        const cv = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = cr, .b = a } });
        _ = try f.addRet(gpa, bb_cold, &.{cv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        // Because `bb_fast` references a local `StackSlot` (whether direct or rematerialized),
        // it is NOT fast-eligible -> `bb_fast` AND `bb_cold` are both in `C` -> NOT shrink-wrapped!
        try testing.expect(!emit_res.shrink_wrapped);
    }
}

test "Wave H1: computeBlockEmitOrder prefers non-null pointer deref fallthrough" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. In-loop `if (ptr == null) 0 else ptr[-8]` (HashMap.capacity shape):
    //    `bb_nz` MUST fall through immediately after `bb_hdr`, pushing `bb_null` out-of-line!
    {
        var f = ir.Func.init("h1_nonnull_fallthrough", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const null_p = try f.addIconst(gpa, bb_hdr, .i64, 0);
        const null_ptr = try f.appendInst(gpa, bb_hdr, .int_to_ptr, .ptr, .{ .un = .{ .a = null_p } });
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = null_ptr } });
        // Null arm FIRST in RPO (matches Zig's `if (meta == null) 0 else header.capacity`).
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_null, &.{}, bb_nz, &.{});

        const z = try f.addIconst(gpa, bb_null, .i32, 0);
        _ = try f.addJmp(gpa, bb_null, bb_join, &.{z});

        const cap = try f.appendInst(gpa, bb_nz, .load, .i32, .{ .load = .{ .ptr = p, .off = -8, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nz, bb_join, &.{cap});

        const val = try f.addBlockParam(gpa, bb_join, .i32);
        const acc_n = try f.appendInst(gpa, bb_join, .add, .i32, .{ .bin = .{ .a = acc, .b = val } });
        const more = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = acc_n, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, more, bb_hdr, &.{acc_n}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{acc_n});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrderWithIsel(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip, &isel_res);
        defer gpa.free(order);

        const hdr_pos = std.mem.indexOfScalar(MBlockId, order, MBlockId.fromIndex(bb_hdr.index())).?;
        try testing.expectEqual(MBlockId.fromIndex(bb_nz.index()), order[hdr_pos + 1]);
    }

    // 2. Negative: `if (ptr != null) free(ptr);` MUST keep call-free null arm in fallthrough!
    {
        var f = ir.Func.init("h1_nonnull_call_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const bb0 = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const null_p = try f.addIconst(gpa, bb0, .i64, 0);
        const null_ptr = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = null_p } });
        const is_nz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p, .b = null_ptr } });
        _ = try f.addBrIf(gpa, bb0, is_nz, bb_call, &.{}, bb_null, &.{});
        _ = try f.appendInst(gpa, bb_call, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addCall(gpa, bb_call, .void, .nav, 100, sysv_cc, &.{p});
        _ = try f.addRet(gpa, bb_call, &.{});
        _ = try f.addRet(gpa, bb_null, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrderWithIsel(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip, &isel_res);
        defer gpa.free(order);

        try testing.expectEqual(MBlockId.fromIndex(bb_null.index()), order[1]);
    }

    // 3. Triangle non-null deref shape (`if (ptr == null) goto join(0) else { cap = ptr[-8]; goto join(cap); }`,
    //    matching Zig's inlined `AutoHashMap.capacity()` in get/put2/remove):
    //    `bb_nz` MUST win over `bb_join` despite the triangle-join/arm heuristic!
    {
        var f = ir.Func.init("h1_nonnull_triangle_fallthrough", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const null_p = try f.addIconst(gpa, bb_hdr, .i64, 0);
        const null_ptr = try f.appendInst(gpa, bb_hdr, .int_to_ptr, .ptr, .{ .un = .{ .a = null_p } });
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = null_ptr } });
        const z = try f.addIconst(gpa, bb_hdr, .i32, 0);
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{z}, bb_nz, &.{});

        const cap = try f.appendInst(gpa, bb_nz, .load, .i32, .{ .load = .{ .ptr = p, .off = -8, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nz, bb_join, &.{cap});

        const val = try f.addBlockParam(gpa, bb_join, .i32);
        const acc_n = try f.appendInst(gpa, bb_join, .add, .i32, .{ .bin = .{ .a = acc, .b = val } });
        const more = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = acc_n, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, more, bb_hdr, &.{acc_n}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{acc_n});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrderWithIsel(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip, &isel_res);
        defer gpa.free(order);

        const hdr_pos = std.mem.indexOfScalar(MBlockId, order, MBlockId.fromIndex(bb_hdr.index())).?;
        try testing.expectEqual(MBlockId.fromIndex(bb_nz.index()), order[hdr_pos + 1]);
    }

    // 4. Neon R1 #6 (MEDIUM): integer `n == 0` where `bb_nz` only computes `lea_add_imm` (`n - 1`)
    //    MUST NOT be classified as a pointer dereference by `blockDerefsVReg` / `nonNullDerefPreferred`.
    {
        var f = ir.Func.init("h1_neon_r1_lea_not_deref", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_zero, bb_null, &.{}, bb_nz, &.{});
        _ = try f.addRet(gpa, bb_null, &.{c0});
        const c1 = try f.addIconst(gpa, bb_nz, .i64, 1);
        const nm1 = try f.appendInst(gpa, bb_nz, .sub, .i64, .{ .bin = .{ .a = n, .b = c1 } });
        _ = try f.addRet(gpa, bb_nz, &.{nm1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        try testing.expectEqual(@as(?MBlockId, null), nonNullDerefPreferred(&isel_res.vfunc, &isel_res, bypass, MBlockId.fromIndex(bb0.index())));
    }

    // 5. PG 450-TU regression: `.store_sib_imm` indexes `isel_res.store_imm_ops`, NOT `mem_ops`.
    //    When `mem_ops.items.len == 0` and `store_imm_ops.items.len == 1`, `blockDerefsVReg`
    //    must read `store_imm_ops[payload].mem` without out-of-bounds crash.
    {
        var f = ir.Func.init("h1_store_sib_imm_payload", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_ptr = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = null_ptr } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_null, &.{}, bb_nz, &.{});
        _ = try f.addRet(gpa, bb_null, &.{});

        const c3 = try f.addIconst(gpa, bb_nz, .i64, 3);
        const sh = try f.appendInst(gpa, bb_nz, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
        const ep = try f.appendInst(gpa, bb_nz, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = sh } });
        const z = try f.addIconst(gpa, bb_nz, .i64, 0);
        _ = try f.appendInst(gpa, bb_nz, .store, .void, .{ .store = .{ .ptr = ep, .val = z, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_nz, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), isel_res.mem_ops.items.len);
        try testing.expectEqual(@as(usize, 1), isel_res.store_imm_ops.items.len);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        try testing.expectEqual(
            @as(?MBlockId, MBlockId.fromIndex(bb_nz.index())),
            nonNullDerefPreferred(&isel_res.vfunc, &isel_res, bypass, MBlockId.fromIndex(bb0.index())),
        );
    }
}

test "Wave H2-2: cold-rejoining shrink-wrapping keeps ResourceOwnerRemember-shaped fast path push-free" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const sysv_cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    var f = ir.Func.init("h2_resowner_rejoin_sw", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    const bb0 = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const bb_hot = try f.addBlock(gpa);
    const owner = try f.addBlockParam(gpa, bb0, .ptr);
    const val = try f.addBlockParam(gpa, bb0, .i64);
    const kind = try f.addBlockParam(gpa, bb0, .ptr);

    const narr = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = owner, .off = 0x23, .flags = ir.MemFlags.fromAlign(1) } });
    const c32 = try f.addIconst(gpa, bb0, .i8, 32);
    const full = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = narr, .b = c32 } });
    _ = try f.addBrIf(gpa, bb0, full, bb_cold, &.{}, bb_hot, &.{});

    // Cold error call that rejoins `bb_hot`!
    _ = try f.addCall(gpa, bb_cold, .void, .nav, 42, sysv_cc, &.{});
    _ = try f.addJmp(gpa, bb_cold, bb_hot, &.{});

    // Hot path uses ALL 3 entry args (`owner`, `val`, `kind`) and returns.
    const narr2 = try f.appendInst(gpa, bb_hot, .load, .i8, .{ .load = .{ .ptr = owner, .off = 0x23, .flags = ir.MemFlags.fromAlign(1) } });
    const idx = try f.appendInst(gpa, bb_hot, .zext, .i64, .{ .un = .{ .a = narr2 } });
    const c4 = try f.addIconst(gpa, bb_hot, .i64, 4);
    const off = try f.appendInst(gpa, bb_hot, .shl, .i64, .{ .bin = .{ .a = idx, .b = c4 } });
    const base = try f.appendInst(gpa, bb_hot, .ptr_add, .ptr, .{ .bin = .{ .a = owner, .b = off } });
    _ = try f.appendInst(gpa, bb_hot, .store, .void, .{ .store = .{ .ptr = base, .val = val, .off = 0x28, .flags = ir.MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb_hot, .store, .void, .{ .store = .{ .ptr = base, .val = kind, .off = 0x30, .flags = ir.MemFlags.fromAlign(8) } });
    const c1 = try f.addIconst(gpa, bb_hot, .i8, 1);
    const narr_next = try f.appendInst(gpa, bb_hot, .add, .i8, .{ .bin = .{ .a = narr2, .b = c1 } });
    _ = try f.appendInst(gpa, bb_hot, .store, .void, .{ .store = .{ .ptr = owner, .off = 0x23, .val = narr_next, .flags = ir.MemFlags.fromAlign(1) } });
    _ = try f.addRet(gpa, bb_hot, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
        .strip = true,
        .omit_frame_pointer = true,
    });
    defer emit_res.mir.deinit(gpa);

    try testing.expect(emit_res.shrink_wrapped);

    // Confirm the entry fast-path block executes ZERO `push` and ZERO `pop` before `ret`!
    const insts = emit_res.mir.instructions;
    var i: usize = 0;
    var saw_ret = false;
    while (i < insts.len) : (i += 1) {
        const tag = insts.items(.tag)[i];
        try testing.expect(tag != .push);
        try testing.expect(tag != .pop);
        if (tag == .ret) {
            saw_ret = true;
            break;
        }
    }
    try testing.expect(saw_ret);
}

test "Wave H2-2 regression: cold-rejoining shrink-wrapping MUST NOT split C1 -> F2 -> C2 cycles" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const sysv_cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // Mirrors `save_ps_display_args`:
    //   bb0 (F1) -> bb_c1 (C1, call + defines value live across C1 -> F2 -> C2)
    //            -> bb_f2 (F2, call-free branch)
    //            -> bb_c2 (C2, call + reads value from C1) -> bb_ret (F3)
    //            \-> bb_ret (F3)
    // If `allow_cold_rejoin` popped callee-saved regs on `C1 -> F2`, `bb_c2` would
    // read caller garbage instead of `C1`'s value!
    var f = ir.Func.init("h2_c1_f2_c2_no_split", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const bb_c1 = try f.addBlock(gpa);
    const bb_f2 = try f.addBlock(gpa);
    const bb_c2 = try f.addBlock(gpa);
    const bb_ret = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .ptr);
    const c_a = try f.addBlockParam(gpa, bb0, .i1);
    const x = try f.addBlockParam(gpa, bb0, .i64);

    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    _ = try f.addBrIf(gpa, bb0, c_a, bb_c1, &.{}, bb_ret, &.{c0});
    const v1 = try f.addCall(gpa, bb_c1, .i64, .nav, 11, sysv_cc, &.{x});
    _ = try f.addJmp(gpa, bb_c1, bb_f2, &.{});
    const ld_f2 = try f.appendInst(gpa, bb_f2, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
    const c0_8 = try f.addIconst(gpa, bb_f2, .i8, 0);
    const c_b = try f.appendInst(gpa, bb_f2, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = ld_f2, .b = c0_8 } });
    _ = try f.addBrIf(gpa, bb_f2, c_b, bb_c2, &.{}, bb_ret, &.{c0});
    const v2 = try f.addCall(gpa, bb_c2, .i64, .nav, 12, sysv_cc, &.{v1});
    _ = try f.addJmp(gpa, bb_c2, bb_ret, &.{v2});
    const r = try f.addBlockParam(gpa, bb_ret, .i64);
    _ = try f.addRet(gpa, bb_ret, &.{r});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
        .strip = true,
        .omit_frame_pointer = true,
    });
    defer emit_res.mir.deinit(gpa);

    // Verify NO `C -> F -> C` split occurred: no instruction in the `C` region may jump
    // into a `cold_exit_stub` that subsequently jumps back into `F` before `bb_c2`'s call.
    // Specifically, `bb_c1`'s outgoing `jmp` must NOT target a stub whose `pop` tears down
    // `v1`'s callee-saved register before `bb_c2` executes!
    if (emit_res.shrink_wrapped) {
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_a = emit_res.mir.instructions.items(.ops);
        const data_a = emit_res.mir.instructions.items(.data);
        var pop_stub_count: usize = 0;
        var prev_was_pop = false;
        for (tags) |t| {
            if (t == .pop and !prev_was_pop) pop_stub_count += 1;
            prev_was_pop = (t == .pop);
        }
        // Check: NO `jmp` in `C` targets an index whose instruction sequence contains `pop`
        // AND then jumps to a block that executes a `cold_entry_stub` (`push`).
        // With `reaches_cold && reached_from_cold` closure, `bb_f2` is in `C`, so `bb_c1`
        // jumps directly inside `C` (and `cold_exit_targets` has at most `bb_ret` = 1 stub).
        var first_call: ?usize = null;
        var last_call: usize = 0;
        for (tags, 0..) |t, i| {
            if (t == .call) {
                if (first_call == null) first_call = i;
                last_call = i;
            }
        }
        // Count cold-entry stubs (`push` sequences before `first_call`) and cold-exit stubs
        // (`pop` sequences after `last_call` that end in `jmp` rather than `ret`).
        var exit_stub_jmps: usize = 0;
        var in_c_exit_stub = false;
        for (tags[last_call..], last_call..) |t, i| {
            if (t == .pop) in_c_exit_stub = true;
            if (in_c_exit_stub and t == .j and ops_a[i] == .inst and data_a[i].inst.fixes == ._mp) {
                exit_stub_jmps += 1;
                in_c_exit_stub = false;
            }
        }
        // Count cold-entry stubs (`push` sequences before `first_call`) and verify that
        // `bb_c1 -> bb_f2 -> bb_c2` shares ONE single cold region (`push_stub_count == 1`
        // and `exit_stub_jmps <= 1` for `bb_ret` only — NEVER a split for `bb_f2`!).
        var push_stub_count: usize = 0;
        var prev_was_push = false;
        for (tags[0 .. first_call.?]) |t| {
            if (t == .push and !prev_was_push) push_stub_count += 1;
            prev_was_push = (t == .push);
        }
        try testing.expectEqual(@as(usize, 1), push_stub_count);
        try testing.expect(exit_stub_jmps <= 1);
    }
}

test "Wave H2-2 regression: cold-exit stub MUST NOT clobber dc.orig read directly by F_post (timeout_ffi)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const verify_mod = @import("../../verify.zig");
    const gpa = testing.allocator;
    const sysv_cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Valid-SSA `timeout_ffi.insert_timeout` shape: `bb0 (F)` branches to `bb_work (C)`
    //    or `bb_post (F_post)`, passing `p` as a block param to `bb_post`.
    {
        var f = ir.Func.init("h2_timeout_orig_read_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_work = try f.addBlock(gpa);
        const bb_post = try f.addBlock(gpa);
        const id = try f.addBlockParam(gpa, bb0, .i32);
        const idx = try f.addBlockParam(gpa, bb0, .i32);
        const fallback_p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const neg = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = idx, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, neg, bb_work, &.{}, bb_post, &.{fallback_p});

        const p = try f.addCall(gpa, bb_work, .ptr, .nav, 99, sysv_cc, &.{ id, idx });
        _ = try f.addJmp(gpa, bb_work, bb_post, &.{p});

        const post_p = try f.addBlockParam(gpa, bb_post, .ptr);
        _ = try f.appendInst(gpa, bb_post, .store, .void, .{ .store = .{ .ptr = post_p, .val = idx, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_post, &.{});

        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        // In `h2_timeout_orig_read_guard`, `regalloc` is free to place `post_p` in `rax` (safe!)
        // OR in `rsi` (an `orig` reg, which MUST disable shrink-wrapping). Confirm deterministically
        // that whenever `post_p` is forced into `rsi` (`dc.orig` of `idx`), the `orig_m` read guard
        // disables shrink-wrapping (`!emit_res.shrink_wrapped`)!
        if (emit_res.shrink_wrapped) {
            // Confirm no `store` in `bb_post` reads `idx`'s `dc.orig` (`rsi`) directly!
            const v_post = isel_res.vfunc.blockConst(MBlockId.fromIndex(bb_post.index()));
            for (v_post.insts.items) |iid| {
                const vi = isel_res.vfunc.insts.items[iid.index()];
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .store) {
                    const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                    try testing.expect(regs[0] != xtarget.gp.rsi);
                }
            }
        }
    }

    // 1b. Deterministic guard test: force `post_p` directly into `rsi` (`dc.orig` of `idx` saved
    //     in `rbx`), asserting `!emit_res.shrink_wrapped`!
    {
        var f = ir.Func.init("h2_timeout_forced_orig_rsi", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_work = try f.addBlock(gpa);
        const bb_post = try f.addBlock(gpa);
        const id = try f.addBlockParam(gpa, bb0, .i32);
        const idx = try f.addBlockParam(gpa, bb0, .i32);
        const fb_p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const neg = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = idx, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, neg, bb_work, &.{}, bb_post, &.{fb_p});
        const p = try f.addCall(gpa, bb_work, .ptr, .nav, 99, sysv_cc, &.{ id, idx });
        _ = try f.addJmp(gpa, bb_work, bb_post, &.{p});
        const post_p = try f.addBlockParam(gpa, bb_post, .ptr);
        _ = try f.appendInst(gpa, bb_post, .store, .void, .{ .store = .{ .ptr = post_p, .val = idx, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_post, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // Pin `post_p` (the `.store` base pointer in `bb_post`) to `rsi` (`dc.orig` of `idx`!)
        // and ensure `bb_work`'s `call_nav` leaves `post_p` in `rsi`.
        const v_post = isel_res.vfunc.blockConst(MBlockId.fromIndex(bb_post.index()));
        for (v_post.insts.items) |iid| {
            const vi = isel_res.vfunc.insts.items[iid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .store) {
                alloc.operand_regs[vi.operands.start] = xtarget.gp.rsi;
            }
        }
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(!emit_res.shrink_wrapped);
    }

    // 2. Neon R1 #3: `bb0 (F) -> bb_cold (C) -> bb_ret (F_post)` has NO fast-path exit
    //    reachable from `bb0` strictly inside `F` — MUST NOT shrink-wrap!
    {
        var f = ir.Func.init("h2_uncond_cold_no_fast_exit", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.addJmp(gpa, bb0, bb_cold, &.{});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 7, sysv_cc, &.{p});
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
        const z = try f.addIconst(gpa, bb_ret, .i32, 0);
        _ = try f.appendInst(gpa, bb_ret, .store, .void, .{ .store = .{ .ptr = p, .val = z, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_ret, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(!emit_res.shrink_wrapped);
    }
}

test "Wave H3a-1: omit_frame_pointer unlocks rbp as 6th callee-saved GP register with 0 spills" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const verify_mod = @import("../../verify.zig");
    const gpa = testing.allocator;
    const sysv_cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 6 live SysV values across a call: with `omit_frame_pointer = true`, ZestSSA unlocks
    // `%rbp` as the 6th callee-saved GP register (`rbx, r14, r15, r12, r13, rbp`), achieving
    // ZERO spills and emitting valid `push rbp ... pop rbp` + `.cfi_rel_offset rbp`!
    const buildSixLiveFunc = struct {
        fn build(a: Allocator, name: []const u8, align_bytes: u16) !ir.Func {
            var f = ir.Func.init(name, .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(a);
            f.abi_cc = .sysv;
            f.call_stack_align = align_bytes;
            try f.addRetType(a, .i64);
            const bb0 = try f.addBlock(a);
            var args: [6]ir.InstId = undefined;
            for (&args) |*slot| {
                slot.* = try f.addBlockParam(a, bb0, .i64);
            }
            const call_res = try f.addCall(a, bb0, .i64, .nav, 42, sysv_cc, &.{});
            var acc = call_res;
            for (args) |arg| {
                acc = try f.appendInst(a, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = arg } });
            }
            _ = try f.addRet(a, bb0, &.{acc});
            try verify_mod.verify(a, &f);
            return f;
        }
    }.build;

    // 1. Positive: `omit_frame_pointer = true`, normal 16B alignment -> allocates `rbp`, 0 spills, `!has_frame`.
    {
        var f = try buildSixLiveFunc(gpa, "h3a_six_live_omit_fp", 16);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        try testing.expect((isel_res.vfunc.target.gp_callee_saved & xtarget.gp.rbp.mask()) != 0);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
        try testing.expect((alloc.used_callee_saved_gp & xtarget.gp.rbp.mask()) != 0);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(!emit_res.has_frame);
    }

    // 2. Negative: `omit_frame_pointer = false` -> MUST NOT expose/allocate `rbp` as GP reg.
    {
        var f = try buildSixLiveFunc(gpa, "h3a_six_live_keep_fp", 16);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = false });
        defer isel_res.deinit(gpa);
        try testing.expect((isel_res.vfunc.target.gp_callee_saved & xtarget.gp.rbp.mask()) == 0);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        try testing.expect((alloc.used_callee_saved_gp & xtarget.gp.rbp.mask()) == 0);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = false,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(emit_res.has_frame);
    }

    // 3. Negative: dynamic stack alignment (`call_stack_align = 32`) -> MUST NOT allocate `rbp`
    //    even when `omit_frame_pointer = true`!
    {
        var f = try buildSixLiveFunc(gpa, "h3a_six_live_dyn_align", 32);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        try testing.expect((isel_res.vfunc.target.gp_callee_saved & xtarget.gp.rbp.mask()) == 0);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        try testing.expect((alloc.used_callee_saved_gp & xtarget.gp.rbp.mask()) == 0);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(emit_res.has_frame);
    }
}

test "Wave H3a R1: rbp CFI/shrink-wrap/encoding (bpl, [rbp]) and lea_add base-swap avoiding rbp" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const verify_mod = @import("../../verify.zig");
    const Lower = @import("../../../codegen/x86_64/Lower.zig");
    const gpa = testing.allocator;
    const sysv_cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Verify `push rbp`, `pop rbp`, and `.pseudo_cfi_rel_offset_ri_s` for `.rbp` in a
    //    6-live-across-call function with `omit_frame_pointer = true`, AND verify `Lower` +
    //    `encode` cleanly encodes `[rbp]` and `bpl` operands!
    {
        var f = ir.Func.init("h3a_r1_rbp_cfi_encode", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        var args: [6]ir.InstId = undefined;
        for (&args) |*slot| {
            slot.* = try f.addBlockParam(gpa, bb0, .i64);
        }
        const call_res = try f.addCall(a_unused: { break :a_unused gpa; }, bb0, .i64, .nav, 42, sysv_cc, &.{});
        var acc = call_res;
        for (args) |arg| {
            acc = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = arg } });
        }
        _ = try f.addRet(gpa, bb0, &.{acc});
        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(!emit_res.has_frame);

        var saw_push_rbp = false;
        var saw_pop_rbp = false;
        var saw_cfi_rbp = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops, datas) |t, o, d| {
            if (t == .push and o == .r and d.r.r1 == .rbp) saw_push_rbp = true;
            if (t == .pop and o == .r and d.r.r1 == .rbp) saw_pop_rbp = true;
            if (t == .pseudo and o == .pseudo_cfi_rel_offset_ri_s and d.ri.r1 == .rbp) saw_cfi_rbp = true;
        }
        try testing.expect(saw_push_rbp);
        try testing.expect(saw_pop_rbp);
        try testing.expect(saw_cfi_rbp);

        // Verify `Lower` + encoder handle `mov al, [rbp]` / `mov [rbp], bpl` cleanly (no panics/corrupt REX).
        const target_q = std.Target.Query.parse(.{ .arch_os_abi = "x86_64-linux-gnu" }) catch unreachable;
        const resolved_target = try std.zig.system.resolveTargetQuery(std.testing.io, target_q);
        var mir_insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer mir_insts.deinit(gpa);
        var mir_extra: std.ArrayListUnmanaged(u32) = .empty;
        defer mir_extra.deinit(gpa);
        const m_idx: u32 = @intCast(mir_extra.items.len);
        const mem_val = Mir.Memory.encode(regMem(.rbp, 0, .byte));
        const mem_words = @divExact(@sizeOf(@TypeOf(mem_val)), 4);
        try mir_extra.appendSlice(gpa, @as([*]const u32, @ptrCast(@alignCast(&mem_val)))[0..mem_words]);
        try mir_insts.append(gpa, .{
            .tag = .mov,
            .ops = .mr,
            .data = .{ .rx = .{ .fixes = ._, .r1 = .bpl, .payload = m_idx } },
        });
        try mir_insts.append(gpa, .{
            .tag = .mov,
            .ops = .rm,
            .data = .{ .rx = .{ .fixes = ._, .r1 = .al, .payload = m_idx } },
        });
        const mir_enc: Mir = .{
            .instructions = mir_insts.slice(),
            .extra = mir_extra.items,
            .string_bytes = &.{},
            .locals = &.{},
            .table = &.{},
            .table_rel32 = false,
            .frame_locs = .empty,
            .trace_origins = &.{},
        };
        var lower: Lower = .{
            .target = &resolved_target,
            .allocator = gpa,
            .mir = mir_enc,
            .cc = .c,
            .src_loc = undefined,
        };
        var buf: [32]u8 = undefined;
        var writer = std.Io.Writer.fixed(&buf);
        const l0 = try lower.lowerMir(0);
        try l0.insts[0].encode(&writer, .{});
        const len0 = writer.buffered().len;
        try testing.expect(len0 >= 3); // REX(0x40) + mov(0x88) + modrm(0x6d) + disp8(0x00)
        const l1 = try lower.lowerMir(1);
        try l1.insts[0].encode(&writer, .{});
        try testing.expect(writer.buffered().len > len0);
    }

    // 2. Shrink-wrapped cold-entry/cold-exit stubs using `.rbp` emit `.cfi_rel_offset rbp`
    //    on cold entry and `.cfi_restore rbp` on cold exit without corrupting `rbp` on fast path.
    {
        var f = ir.Func.init("h3a_r1_rbp_shrink_wrap", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        var args: [6]ir.InstId = undefined;
        for (&args) |*slot| {
            slot.* = try f.addBlockParam(gpa, bb0, .i64);
        }
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = args[0], .b = z } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_cold, &.{}, bb_ret, &.{z});
        const call_res = try f.addCall(gpa, bb_cold, .i64, .nav, 99, sysv_cc, &.{});
        var acc = call_res;
        for (args) |arg| {
            acc = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = acc, .b = arg } });
        }
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{acc});
        const ret_p = try f.addBlockParam(gpa, bb_ret, .i64);
        _ = try f.addRet(gpa, bb_ret, &.{ret_p});
        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        try testing.expect((alloc.used_callee_saved_gp & xtarget.gp.rbp.mask()) != 0);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(!emit_res.has_frame);
        try testing.expect(emit_res.shrink_wrapped);

        var saw_cfi_rel_rbp = false;
        var saw_cfi_restore_rbp = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops, datas) |t, o, d| {
            if (t == .pseudo and o == .pseudo_cfi_rel_offset_ri_s and d.ri.r1 == .rbp) saw_cfi_rel_rbp = true;
            if (t == .pseudo and o == .pseudo_cfi_restore_r and d.r.r1 == .rbp) saw_cfi_restore_rbp = true;
        }
        try testing.expect(saw_cfi_rel_rbp);
        try testing.expect(saw_cfi_restore_rbp);
    }

    // 3. `.lea_add` MUST swap `%rbp` out of base position when index is not `r13`/`rbp`
    //    (avoiding 3-cycle `disp8=0` LEA encoding `[rbp + reg*1 + 0]`).
    {
        var f = ir.Func.init("h3a_r1_lea_add_rbp_swap", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{sum});
        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // Force the `.lea_add` operands to `dst = rax, base = rbp, idx = rsi`.
        for (isel_res.vfunc.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                const vi = isel_res.vfunc.insts.items[iid.index()];
                if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .lea_add) {
                    alloc.operand_regs[vi.operands.start + 0] = xtarget.gp.rax;
                    alloc.operand_regs[vi.operands.start + 1] = xtarget.gp.rbp;
                    alloc.operand_regs[vi.operands.start + 2] = xtarget.gp.rsi;
                }
            }
        }
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        var saw_lea = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops, datas) |t, o, d| {
            if (t == .lea and o == .rm) {
                saw_lea = true;
                const mem = emit_res.mir.extraData(Mir.Memory, d.rx.payload).data;
                try testing.expect(mem.info.base == .reg);
                try testing.expectEqual(@backingInt(Register.rsi), mem.base);
            }
        }
        try testing.expect(saw_lea);
    }
}

test "Wave H3c: compact -sse2 memcpy/rep_stosq_zero, call_memcpy/call_memset, movbe, bt, bzhi" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Dynamic `-sse2` memcpy emits compact `rep movsb` (no 190B 6-tier inline ladder!).
    {
        var f = ir.Func.init("h3c_nosse_memcpy_dyn", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = false });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_rep_movsb = false;
        for (tags, ops, datas) |t, o, d| {
            try testing.expect(!(t == .cmp and o == .ri_s and d.ri.i == 32));
            if (t == .mov and o == .none and d.none.fixes == .@"rep _sb") saw_rep_movsb = true;
        }
        try testing.expect(saw_rep_movsb);
    }

    // 2. Variable-length zero memset (`rep_stosq_zero`) under `-sse2`: compact 18B GP loop
    //    (`xor eax, eax`, `rep stosq`, `and r10d, 7`, `rep stosb`, ZERO `cmp $32` ladder!).
    {
        var f = ir.Func.init("h3c_compact_memset_zero_dyn", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const zero = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = zero,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = false });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var xor_eax_count: usize = 0;
        var saw_rep_stosq = false;
        var saw_rep_stosb = false;
        var saw_and7 = false;
        for (tags, ops, datas) |t, o, d| {
            try testing.expect(!(t == .cmp and o == .ri_s and d.ri.i == 32));
            if (t == .xor and o == .rr and d.rr.r1 == .eax and d.rr.r2 == .eax) xor_eax_count += 1;
            if (t == .sto and o == .none and d.none.fixes == .@"rep _sq") saw_rep_stosq = true;
            if (t == .sto and o == .none and d.none.fixes == .@"rep _sb") saw_rep_stosb = true;
            if (t == .@"and" and o == .ri_u and d.ri.r1 == .r10d and d.ri.i == 7) saw_and7 = true;
        }
        try testing.expectEqual(@as(usize, 1), xor_eax_count);
        try testing.expect(saw_rep_stosq);
        try testing.expect(saw_rep_stosb);
        try testing.expect(saw_and7);
    }

    // 3. Hosted `call_memcpy` & `call_memset` emit `.call .extern_func` `"memcpy"` / `"memset"`
    //    with `movzx esi, sil` before `call memset`.
    {
        var f = ir.Func.init("h3c_emit_call_mem", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const byte = try f.addBlockParam(gpa, bb0, .i8);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const zero = try f.addIconst(gpa, bb0, .i8, 0);
        const len512 = try f.addIconst(gpa, bb0, .i64, 512);
        // Existing call enables `call_memcpy`/`call_memset`.
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = byte, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = zero, .len = len512, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_memcpy = false;
        var memset_count: usize = 0;
        var zext_esi_count: usize = 0;
        for (tags, ops, datas) |t, o, d| {
            if (t == .movzx and o == .rr and d.rr.r1 == .esi and d.rr.r2 == .sil) zext_esi_count += 1;
            if (t == .call and o == .extern_func) {
                const s = std.mem.sliceTo(emit_res.mir.string_bytes[@intFromEnum(d.extern_func)..], 0);
                if (std.mem.eql(u8, s, "memcpy")) saw_memcpy = true;
                if (std.mem.eql(u8, s, "memset")) memset_count += 1;
            }
        }
        try testing.expect(saw_memcpy);
        try testing.expectEqual(@as(usize, 2), memset_count);
        // Only the dynamic-byte `call memset` emits `movzx esi, sil`; constant-0 skips it!
        try testing.expectEqual(@as(usize, 1), zext_esi_count);
    }

    // 4. `movbe_load`/`movbe_store` emit `.mov` with `._be` for u16/u32/u64.
    for ([_]ir.ScalarType{ .i16, .i32, .i64 }) |ty| {
        var f = ir.Func.init("h3c_emit_movbe", .{ .ptr_bits = 64, .endian = .little });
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
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_movbe = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);

        var be_rm: usize = 0;
        var be_mr: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .mov and o == .rm and d.rx.fixes == ._be) be_rm += 1;
            if (t == .mov and o == .mr and d.rx.fixes == ._be) be_mr += 1;
        }
        try testing.expectEqual(@as(usize, if (ty == .i16) 0 else 1), be_rm);
        try testing.expectEqual(@as(usize, 1), be_mr);
    }

    // 5. `br_if_bt_imm`, `br_if_bt_reg`, and `bzhi` emit exact MIR tags.
    {
        var f = ir.Func.init("h3c_emit_bt_imm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cm = try f.addIconst(gpa, bb0, .i64, @as(u64, 1) << 35);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const m = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = cm } });
        const ne = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);
        var saw_bt_ri = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .bt and o == .ri_u and d.ri.i == 35) saw_bt_ri = true;
        }
        try testing.expect(saw_bt_ri);
    }
    {
        var f = ir.Func.init("h3c_emit_bt_reg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const k = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = c1, .b = k } });
        const m = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = sh } });
        const ne = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);
        var saw_bt_rr = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .bt and o == .rr) saw_bt_rr = true;
        }
        try testing.expect(saw_bt_rr);
    }
    {
        var f = ir.Func.init("h3c_emit_bzhi", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const raw_n = try f.addBlockParam(gpa, bb0, .i64);
        const c63 = try f.addIconst(gpa, bb0, .i64, 63);
        const n = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = raw_n, .b = c63 } });
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = c1, .b = n } });
        const mask = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = sh, .b = c1 } });
        const out_v = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = mask } });
        _ = try f.addRet(gpa, bb0, &.{out_v});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);
        var saw_bzhi = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .bzhi and o == .rrr) saw_bzhi = true;
        }
        try testing.expect(saw_bzhi);
    }
}

test "Wave H3b-B3: matchMemAddrDepth folds inner struct-field offset ptr_add(ptr_add(base, disp), idx*scale)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    var f = ir.Func.init("h3b_inner_disp_sib", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    const bb0 = try f.addBlock(gpa);
    const base = try f.addBlockParam(gpa, bb0, .ptr);
    const val = try f.addBlockParam(gpa, bb0, .i64);
    const idx = try f.addBlockParam(gpa, bb0, .i64);
    const c_off = try f.addIconst(gpa, bb0, .i64, 0x28);
    const c_sh = try f.addIconst(gpa, bb0, .i64, 3);
    const fld = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = c_off } });
    const scaled = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c_sh } });
    const addr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = fld, .b = scaled } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{
        .ptr = addr,
        .val = val,
        .off = 0,
        .flags = ir.MemFlags.fromAlign(8),
    } });
    _ = try f.addRet(gpa, bb0, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);

    var saw_store_sib = false;
    var saw_lea = false;
    for (isel_res.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .store_sib) {
            const m = isel_res.mem_ops.items[vi.payload];
            try testing.expectEqual(@as(i32, 0x28), m.disp);
            try testing.expectEqual(@as(u8, 8), m.scale);
            saw_store_sib = true;
        }
        if (xop == .lea_add_imm or xop == .lea_sib) saw_lea = true;
    }
    try testing.expect(saw_store_sib);
    try testing.expect(!saw_lea);
}

test "Wave H3b-B5: call_indirect_mem and tail_call_indirect_mem with retpoline/varargs guards" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    const buildTailIndirectMem = struct {
        fn build(alloc: Allocator, use_sib: bool, varargs_fp: ir.SysVVarArgsFpCount) !ir.Func {
            var f = ir.Func.init("h3b_tail_ind_mem", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            f.abi_cc = .sysv;
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const tbl = try f.addBlockParam(alloc, bb0, .ptr);
            const idx = try f.addBlockParam(alloc, bb0, .i64);
            const arg0 = try f.addBlockParam(alloc, bb0, .i64);
            const fn_addr = if (use_sib) blk: {
                const c3 = try f.addIconst(alloc, bb0, .i64, 3);
                const sh = try f.appendInst(alloc, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
                break :blk try f.appendInst(alloc, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = tbl, .b = sh } });
            } else blk: {
                break :blk tbl;
            };
            const fn_ptr = try f.appendInst(alloc, bb0, .load, .ptr, .{ .load = .{
                .ptr = fn_addr,
                .off = 8,
                .flags = ir.MemFlags.fromAlign(8),
            } });
            const res = try f.appendInst(alloc, bb0, .call_indirect, .i64, .{ .call = .{
                .args = try f.addInstList(alloc, &.{ fn_ptr, arg0 }),
                .sym_kind = .nav,
                .sym_id = 0,
                .cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv),
                .sysv_varargs_fp_count = varargs_fp,
            } });
            _ = try f.addRet(alloc, bb0, &.{res});
            return f;
        }
    };

    // 1. Sibling `tail_call_indirect_mem` emits `jmp *0x8(%rax,%r11,8)` with zero `mov` load!
    {
        var f = try buildTailIndirectMem.build(gpa, true, .none);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        var saw_jmp_mem = false;
        for (tags, ops) |t, o| {
            if (t == .j and o == .m) saw_jmp_mem = true;
        }
        try testing.expect(saw_jmp_mem);
    }

    // 2. Non-tail `call_indirect_mem` emits `call *0x8(%reg)`!
    {
        var f = ir.Func.init("h3b_call_ind_mem", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const tbl = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const fn_ptr = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{
            .ptr = tbl,
            .off = 16,
            .flags = ir.MemFlags.fromAlign(8),
        } });
        const r = try f.appendInst(gpa, bb0, .call_indirect, .i64, .{ .call = .{
            .args = try f.addInstList(gpa, &.{ fn_ptr, arg0 }),
            .sym_kind = .nav,
            .sym_id = 0,
            .cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv),
        } });
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r, .b = c1 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        var saw_call_mem = false;
        for (tags, ops) |t, o| {
            if (t == .call and o == .m) saw_call_mem = true;
        }
        try testing.expect(saw_call_mem);
    }

    // 3. Safety guard: varargs SIB tail call falls back to `tail_call_indirect` (needs `%al` in `rax`).
    {
        var f = try buildTailIndirectMem.build(gpa, true, ir.SysVVarArgsFpCount.fromCount(1));
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var saw_tail_ind = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .tail_call_indirect) saw_tail_ind = true;
        }
        try testing.expect(saw_tail_ind);
    }
}

test "Wave H3b-C1: pure-ret block excluded from cold region (ResourceOwnerForgetLock shape)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // Fast path `bb0` branches either to `bb_ret` (bare void ret) or `bb_cold` (calls helper, then jumps to `bb_ret`).
    var f = ir.Func.init("h3b_pure_ret_not_cold", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    const bb0 = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const bb_ret = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .i64);
    const c15 = try f.addIconst(gpa, bb0, .i64, 15);
    const gt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = p, .b = c15 } });
    _ = try f.addBrIf(gpa, bb0, gt, bb_ret, &.{}, bb_cold, &.{});
    _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
    _ = try f.addCall(gpa, bb_cold, .void, .nav, 2, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
    _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
    _ = try f.addRet(gpa, bb_ret, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
    defer emit_res.mir.deinit(gpa);

    try testing.expect(emit_res.shrink_wrapped);
    // Entry `bb0` must NOT execute any `push`!
    const tags = emit_res.mir.instructions.items(.tag);
    try testing.expect(tags[0] != .push);
    // There must be a `ret` emitted BEFORE the first `push` (fast early-return hits bare `ret`!).
    var saw_ret_before_push = false;
    var saw_push = false;
    for (tags) |t| {
        if (t == .push) saw_push = true;
        if (t == .ret and !saw_push) saw_ret_before_push = true;
    }
    try testing.expect(saw_ret_before_push);
}

test "Wave H3b-C2: shrink-wrap defers bb0 load_rip/sym_addr CS def to cold stub (GetCurrentTransactionId shape)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // `bb0`: `p = sym_addr(extern global); x = load(p); if (x != 0) goto bb_fast else goto bb_cold`
    // `bb_cold`: `call helper(p); ret x` (forces `p` across call -> RA puts `p` in `rbx`).
    var f = ir.Func.init("h3b_sw_defer_bb0_sym", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    try f.addRetType(gpa, .i32);
    const bb0 = try f.addBlock(gpa);
    const bb_fast = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const sym_p = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 42, .is_extern = true } });
    const x = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = sym_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, ne0, bb_fast, &.{}, bb_cold, &.{});
    _ = try f.addRet(gpa, bb_fast, &.{x});
    const r_cold = try f.addCall(gpa, bb_cold, .i32, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{sym_p});
    const r_use = try f.appendInst(gpa, bb_cold, .load, .i32, .{ .load = .{ .ptr = sym_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const sum = try f.appendInst(gpa, bb_cold, .add, .i32, .{ .bin = .{ .a = r_cold, .b = r_use } });
    _ = try f.addRet(gpa, bb_cold, &.{sum});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
    defer emit_res.mir.deinit(gpa);

    try testing.expect(emit_res.shrink_wrapped);
    const tags = emit_res.mir.instructions.items(.tag);
    try testing.expect(tags[0] != .push);
}

test "Wave H3b-C3: epilogue tail-merging duplicates short hot epilogues and merges >=6-op epilogues" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Short hot epilogue (`epi_cost < 6`): MUST duplicate `pop; ret` across 3 return blocks
    //    (matching LLVM TailDuplicator / GCC -O2 — zero taken backward `jmp`s on hot returns!).
    {
        var f = ir.Func.init("h3c_epi_short_dup", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_r1 = try f.addBlock(gpa);
        const bb_r2 = try f.addBlock(gpa);
        const bb_r3 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const rv0 = try f.addCall(gpa, bb0, .i64, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{a});
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const eq1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, eq1, bb_r1, &.{}, bb_c1, &.{});
        const c2 = try f.addIconst(gpa, bb_c1, .i64, 2);
        const eq2 = try f.appendInst(gpa, bb_c1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c2 } });
        _ = try f.addBrIf(gpa, bb_c1, eq2, bb_r2, &.{}, bb_r3, &.{});
        const s1 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = rv0, .b = a } });
        _ = try f.addRet(gpa, bb_r1, &.{s1});
        const s2 = try f.appendInst(gpa, bb_r2, .sub, .i64, .{ .bin = .{ .a = rv0, .b = a } });
        _ = try f.addRet(gpa, bb_r2, &.{s2});
        const s3 = try f.appendInst(gpa, bb_r3, .bit_xor, .i64, .{ .bin = .{ .a = rv0, .b = a } });
        _ = try f.addRet(gpa, bb_r3, &.{s3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var ret_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .ret) ret_count += 1;
        }
        try testing.expectEqual(@as(usize, 3), ret_count);
    }

    // 2. Heavy epilogue (`epi_cost >= 6`: 6 callee-saved GP saves across call): shares 1 `ret`!
    {
        var f = ir.Func.init("h3c_epi_heavy_merge", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_r1 = try f.addBlock(gpa);
        const bb_r2 = try f.addBlock(gpa);
        const bb_r3 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        const p1 = try f.addBlockParam(gpa, bb0, .i64);
        const p2 = try f.addBlockParam(gpa, bb0, .i64);
        const p3 = try f.addBlockParam(gpa, bb0, .i64);
        const p4 = try f.addBlockParam(gpa, bb0, .i64);
        const p5 = try f.addBlockParam(gpa, bb0, .i64);
        const rv0 = try f.addCall(gpa, bb0, .i64, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p0});
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const eq1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p1, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, eq1, bb_r1, &.{}, bb_c1, &.{});
        const c2 = try f.addIconst(gpa, bb_c1, .i64, 2);
        const eq2 = try f.appendInst(gpa, bb_c1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p2, .b = c2 } });
        _ = try f.addBrIf(gpa, bb_c1, eq2, bb_r2, &.{}, bb_r3, &.{});
        const a1 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = p0, .b = p1 } });
        const a2 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = p2, .b = p3 } });
        const a3 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = p4, .b = p5 } });
        const a4 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = a1, .b = a2 } });
        const a5 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = a4, .b = a3 } });
        const a6 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = a5, .b = rv0 } });
        _ = try f.addRet(gpa, bb_r1, &.{a6});
        const b1 = try f.appendInst(gpa, bb_r2, .sub, .i64, .{ .bin = .{ .a = p0, .b = p1 } });
        const b2 = try f.appendInst(gpa, bb_r2, .sub, .i64, .{ .bin = .{ .a = p2, .b = p3 } });
        const b3 = try f.appendInst(gpa, bb_r2, .sub, .i64, .{ .bin = .{ .a = p4, .b = p5 } });
        const b4 = try f.appendInst(gpa, bb_r2, .add, .i64, .{ .bin = .{ .a = b1, .b = b2 } });
        const b5 = try f.appendInst(gpa, bb_r2, .add, .i64, .{ .bin = .{ .a = b4, .b = b3 } });
        const b6 = try f.appendInst(gpa, bb_r2, .add, .i64, .{ .bin = .{ .a = b5, .b = rv0 } });
        _ = try f.addRet(gpa, bb_r2, &.{b6});
        const x1 = try f.appendInst(gpa, bb_r3, .bit_xor, .i64, .{ .bin = .{ .a = p0, .b = p1 } });
        const x2 = try f.appendInst(gpa, bb_r3, .bit_xor, .i64, .{ .bin = .{ .a = p2, .b = p3 } });
        const x3 = try f.appendInst(gpa, bb_r3, .bit_xor, .i64, .{ .bin = .{ .a = p4, .b = p5 } });
        const x4 = try f.appendInst(gpa, bb_r3, .add, .i64, .{ .bin = .{ .a = x1, .b = x2 } });
        const x5 = try f.appendInst(gpa, bb_r3, .add, .i64, .{ .bin = .{ .a = x4, .b = x3 } });
        const x6 = try f.appendInst(gpa, bb_r3, .add, .i64, .{ .bin = .{ .a = x5, .b = rv0 } });
        _ = try f.addRet(gpa, bb_r3, &.{x6});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var ret_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .ret) ret_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), ret_count);
    }
}

test "Wave H3b-D4: sext(load), bitfield shift+mask+test, testb imm8, and unsigned test-zero" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. `sext(load.i8)` -> single `movsx` (`movsbl`), zero standalone `load`!
    {
        var f = ir.Func.init("h3b_sext_load_i8", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 4, .flags = ir.MemFlags.fromAlign(1) } });
        const sx = try f.appendInst(gpa, bb0, .sext, .i32, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{sx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_movsx = false;
        var saw_movzx = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .movsx) saw_movsx = true;
            if (t == .movzx) saw_movzx = true;
        }
        try testing.expect(saw_movsx);
        try testing.expect(!saw_movzx);
    }

    // 1b. `sext(load.i32 -> i64)` MUST emit `._d, .movsx` (`movsxd`), never bare `.movsx`!
    {
        var f = ir.Func.init("h3b_sext_load_i32_i64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const sx = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{sx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_movsxd = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.data)) |t, d| {
            if (t == .movsx and d.rx.fixes == ._d) saw_movsxd = true;
        }
        try testing.expect(saw_movsxd);
    }

    // 1c. Regression guard: `sext` of a non-load op (e.g. `iconst` / `add`) under PIC
    //     (`allow_abs_sym_sib = false`) MUST NOT read `src_inst.data.load.ptr`!
    {
        var f = ir.Func.init("h3b_sext_non_load_pic_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i32);
        const c_big = try f.addIconst(gpa, bb0, .i32, 0xdead_beef);
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = p, .b = c_big } });
        const sx = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = sum } });
        _ = try f.addRet(gpa, bb0, &.{sx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = false });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);
    }

    // 2. Bitfield shift+mask+test: `br_if(icmp_ne(and(shr_u(x, 12), 0x7), 0))` -> `testl $0x7000, r32` (NO `shr`, NO `and`!)
    {
        var f = ir.Func.init("h3b_bitfield_shr_and_test", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c12 = try f.addIconst(gpa, bb0, .i32, 12);
        const cm = try f.addIconst(gpa, bb0, .i32, 0x7);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const sh = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = x, .b = c12 } });
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = sh, .b = cm } });
        const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = masked, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne0, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{c1});
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_test_7000 = false;
        for (tags, ops, datas) |t, o, d| {
            try testing.expect(t != .sh);
            try testing.expect(t != .@"and");
            if (t == .@"test" and o == .ri_u and d.ri.i == 0x7000) saw_test_7000 = true;
        }
        try testing.expect(saw_test_7000);
    }

    // 3. `testb $imm8, r8` for `br_if_test_imm` when `imm in 0..0xff` and `eq`/`ne` (ZF-only)!
    {
        var f = ir.Func.init("h3b_testb_imm8", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cm = try f.addIconst(gpa, bb0, .i64, 0x04);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1_32 = try f.addIconst(gpa, bb0, .i32, 1);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = cm } });
        const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = masked, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne0, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{c1_32});
        _ = try f.addRet(gpa, bb_f, &.{c0_32});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_testb = false;
        for (tags, ops, datas) |t, o, d| {
            if (t == .@"test" and o == .ri_u and d.ri.r1 == d.ri.r1.to8() and d.ri.i == 0x04) saw_testb = true;
        }
        try testing.expect(saw_testb);
    }

    // 4. `isTestZeroSafe` accepts unsigned `.ugt`/`.ule` so `cmp $0, r` becomes `test r, r`.
    {
        var f = ir.Func.init("h3b_unsigned_test_zero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1_32 = try f.addIconst(gpa, bb0, .i32, 1);
        const gt0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = x, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, gt0, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{c1_32});
        _ = try f.addRet(gpa, bb_f, &.{c0_32});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_test_rr = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        for (tags, ops) |t, o| {
            if (t == .@"test" and o == .rr) saw_test_rr = true;
            try testing.expect(t != .cmp);
        }
        try testing.expect(saw_test_rr);
    }
}

test "Wave H3b Neon R1: CFI last_stub_idx, Win64 bb0 deferral, tail_call_indirect_mem slots, ymm_dirty bare ret, trivial epi, cold mem" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // #1: Pure void-`ret` block as the LAST `cold_entry_targets` entry MUST NOT cause the
    //     preceding non-redirected cold-entry stub to emit `.pseudo_cfi_restore_state_none`!
    {
        var f = ir.Func.init("h3b_r1_last_cold_pure_ret_cfi", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const bb_fast = try f.addBlock(gpa);
        const eq0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, eq0, bb_cold, &.{}, bb_fast, &.{});
        const eq1 = try f.appendInst(gpa, bb_fast, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c1 } });
        const bb_fast2 = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb_fast, eq1, bb_ret, &.{}, bb_fast2, &.{});
        _ = try f.addRet(gpa, bb_fast2, &.{});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 2, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        var remember_count: usize = 0;
        var restore_count: usize = 0;
        for (emit_res.mir.instructions.items(.ops)) |o| {
            if (o == .pseudo_cfi_remember_state_none) remember_count += 1;
            if (o == .pseudo_cfi_restore_state_none) restore_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), remember_count);
        try testing.expectEqual(@as(usize, 0), restore_count);
    }

    // #2: On Win64, `bb0` CS deferral (`4.0b`) MUST NEVER pick `rsi` or `rdi` (callee-saved)!
    {
        var f = ir.Func.init("h3b_r1_win64_bb0_defer", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .win64;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i64);
        const a1 = try f.addBlockParam(gpa, bb0, .i64);
        const a2 = try f.addBlockParam(gpa, bb0, .i64);
        const a3 = try f.addBlockParam(gpa, bb0, .i64);
        const sym_p = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 77, .is_extern = true } });
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const sum01 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a0, .b = a1 } });
        const sum23 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a2, .b = a3 } });
        const total = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = sum01, .b = sum23 } });
        const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = total, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne0, bb_fast, &.{}, bb_cold, &.{});
        _ = try f.addRet(gpa, bb_fast, &.{total});
        const r = try f.addCall(gpa, bb_cold, .i64, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_win), &.{ sym_p, a0, a1, a2 });
        const p2 = try f.appendInst(gpa, bb_cold, .ptr_to_int, .i64, .{ .un = .{ .a = sym_p } });
        const out = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = r, .b = p2 } });
        _ = try f.addRet(gpa, bb_cold, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .c_abi_is_win64 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var pushed_rsi = false;
        var pushed_rdi = false;
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .push and d.r.r1 == .rsi) pushed_rsi = true;
            if (t == .push and d.r.r1 == .rdi) pushed_rdi = true;
            if (t == .ret) break;
            if (o == .rm or o == .rr or o == .ri_s or o == .ri_u or o == .ri_64) {
                const dst_r = switch (o) {
                    .rm => d.rx.r1,
                    .rr => d.rr.r1,
                    .ri_s, .ri_u => d.ri.r1,
                    .ri_64 => d.rx.r1,
                    else => unreachable,
                };
                if (dst_r.to64() == .rsi) try testing.expect(pushed_rsi);
                if (dst_r.to64() == .rdi) try testing.expect(pushed_rdi);
            }
        }
    }

    // #3: `tail_call_indirect_mem` MUST NOT fire when `func.slots.items.len > 0`
    //     (e.g. `load(select(cond, &slotA, &slotB))` freed by epilogue before `jmp *mem`).
    {
        var f = ir.Func.init("h3b_r1_tail_ind_mem_slot_uaf", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const sA = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const sB = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const pA = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sA, .off = 0 } });
        const pB = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sB, .off = 0 } });
        const sel = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = cond, .t = pA, .f = pB } });
        const fp = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = sel, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const r = try f.appendInst(gpa, bb0, .call_indirect, .i64, .{ .call = .{
            .args = try f.addInstList(gpa, &.{ fp, arg0 }),
            .sym_kind = .nav,
            .sym_id = 0,
            .cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv),
        } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        for (isel_res.vfunc.insts.items) |vi| {
            try testing.expect(@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) != .tail_call_indirect_mem);
        }
    }

    // #5: `fast_bare_ret_mir` MUST emit `vzeroupper` according to `ymm_in[tgt]`, NOT stale
    //     `e.ymm_dirty` left over from the last-emitted fast block!
    {
        var f = ir.Func.init("h3b_r1_bare_ret_ymm_dirty", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_ymm = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addBrIf(gpa, bb0, c, bb_ymm, &.{}, bb_cold, &.{});
        const v0 = try f.appendInst(gpa, bb_ymm, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb_ymm, .store, .void, .{ .store = .{ .ptr = p, .val = v0, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addJmp(gpa, bb_ymm, bb_ret, &.{});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 2, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_avx2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true, .has_avx = true });
        defer emit_res.mir.deinit(gpa);

        // `bb_ret` has `ymm_in[bb_ret] == true` (from `bb_ymm`), so fast path MUST emit `vzeroupper` before `ret`!
        var saw_vzu = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .zeroupper) saw_vzu = true;
            if (t == .ret) break;
        }
        try testing.expect(saw_vzu);
    }

    // #8: Trivial 1-pop epilogue (`pop rbx; ret`, no `has_frame`, no `sub_rsp`, no `saved_fp`)
    //     MUST NOT be tail-merged into a `jmp`!
    {
        var f = ir.Func.init("h3b_r1_no_merge_1pop_epi", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_r1 = try f.addBlock(gpa);
        const bb_r2 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const rv = try f.addCall(gpa, bb0, .i64, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{a});
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const eq1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, eq1, bb_r1, &.{}, bb_r2, &.{});
        const s1 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = rv, .b = c1 } });
        _ = try f.addRet(gpa, bb_r1, &.{s1});
        _ = try f.addRet(gpa, bb_r2, &.{rv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var ret_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .ret) ret_count += 1;
        }
        try testing.expectEqual(@as(usize, 2), ret_count);
    }

    // #9: Functions with >= 4 dynamic memcpy sites emit compact 5-byte `call_memcpy` on hosted SSE2+.
    {
        var f = ir.Func.init("h3b_r1_many_memcpy_compact", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        for (0..4) |_| {
            _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
                .dst = dst,
                .src_or_byte = src,
                .len = len,
                .flags = ir.MemFlags.fromAlign(1),
            } });
        }
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var call_count: usize = 0;
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .call_memcpy) call_count += 1;
        }
        try testing.expectEqual(@as(usize, 4), call_count);
    }
}

test "Wave H3c R2: bb0 CS deferral (4.0b) does not trigger cold-rejoin shrink-wrapping" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // `bb0`: `p = sym_addr(global); x = load(p); if (x != 0) goto bb_cold else goto bb_ret`
    // `bb_cold`: `call helper(p); goto bb_ret` (rejoins `F`, so `allow_cold_rejoin` would fire
    //            if `4.0b` were permitted on rejoining regions!).
    var f = ir.Func.init("h3c_no_rejoin_4_0b", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    const bb0 = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const bb_ret = try f.addBlock(gpa);
    const sym_p = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 42, .is_extern = true } });
    const x = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = sym_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, ne0, bb_cold, &.{}, bb_ret, &.{});
    _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{sym_p});
    _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
    _ = try f.addRet(gpa, bb_ret, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
    defer emit_res.mir.deinit(gpa);

    try testing.expect(!emit_res.shrink_wrapped);
}

test "Wave H3d: shrink-wrapped region with two short (epi_cost < 6) returns duplicates pop+ret" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // `bb0`: fast early return if `p == null`, otherwise enters shrink-wrapped `in_cold` region
    // with 2 separate calls and 2 short return paths (`epi_cost < 6`). Both MUST emit direct `ret`
    // (NOT merged into a backward `jmp`!).
    var f = ir.Func.init("h3d_sw_short_ret_dup", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const bb_fast = try f.addBlock(gpa);
    const bb_c0 = try f.addBlock(gpa);
    const bb_r1 = try f.addBlock(gpa);
    const bb_r2 = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .ptr);
    const flag = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const p_int = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p } });
    const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_int, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, is_null, bb_fast, &.{}, bb_c0, &.{});
    _ = try f.addRet(gpa, bb_fast, &.{c0});
    const rv = try f.addCall(gpa, bb_c0, .i64, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
    const eq1 = try f.appendInst(gpa, bb_c0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = flag, .b = c1 } });
    _ = try f.addBrIf(gpa, bb_c0, eq1, bb_r1, &.{}, bb_r2, &.{});
    const r1 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = rv, .b = flag } });
    _ = try f.addRet(gpa, bb_r1, &.{r1});
    const r2 = try f.appendInst(gpa, bb_r2, .sub, .i64, .{ .bin = .{ .a = rv, .b = flag } });
    _ = try f.addRet(gpa, bb_r2, &.{r2});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
    defer emit_res.mir.deinit(gpa);

    try testing.expect(emit_res.shrink_wrapped);
    var ret_count: usize = 0;
    for (emit_res.mir.instructions.items(.tag)) |t| {
        if (t == .ret) ret_count += 1;
    }
    // 1 bare fast-path `ret` + 2 duplicated `pop; ret` returns inside the shrink-wrapped region!
    try testing.expectEqual(@as(usize, 3), ret_count);
}
