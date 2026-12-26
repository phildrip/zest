//! Exact x86_64 stack-frame layout and static stack-byte accounting for ZestSSA.
//!
//! Why: Both `emit_mir.zig` (prologue/epilogue and slot/spill displacements) and
//! `stack_budget.zig` (static call-graph fiber stack budgeting) need the exact same
//! byte-for-byte frame size calculation. Keeping this pure layout pass independent of
//! Zig's `codegen/x86_64/*` modules provides a single source of truth that can be unit-
//! tested directly via `zig test src/zest_ssa/test.zig` as well as in `emit_mir.zig`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const regalloc = @import("../../regalloc.zig");

pub const LayoutError = error{
    Unsupported,
} || Allocator.Error;

/// Calling-convention mix of outgoing non-tail calls made by a function.
///
/// Why: Under AVX, Zig `.auto` callees may allocate 32-byte aligned `@Vector` locals
/// relative to `rbp`, requiring 32-byte aligned `rsp` before outgoing `.auto` calls.
/// Pure x86_64 SysV / Win64 C callees only require 16-byte stack alignment per the
/// SysV AMD64 and Win64 ABIs, so C-ABI-only callers can omit dynamic `and $-32, %rsp`
/// realignment while preserving full 32B alignment for `.auto` callers.
pub const OutgoingCalls = enum(u2) {
    /// No non-tail outgoing calls (leaf function or sibling tail calls only).
    none,
    /// Only C-ABI (`x86_64_sysv` / `x86_64_win`) non-tail calls (16B alignment suffices).
    c_abi_only,
    /// At least one Zig `.auto` non-tail call (requires 32B alignment under AVX).
    includes_auto,
};

/// Architecture-independent inputs extracted from isel/regalloc for x86_64 frame layout.
pub const FrameInputs = struct {
    /// Bitmask of callee-saved GP registers used by the function (`alloc.used_callee_saved_gp`).
    used_callee_saved_gp: u64 = 0,
    /// Bitmask of callee-saved FP/XMM registers saved in the prologue (Win64 `xmm6..xmm15`).
    used_callee_saved_fp: u64 = 0,
    /// RA spill slots (`alloc.spill_slots`).
    spill_slots: []const regalloc.SpillSlotInfo = &.{},
    /// Optional per-IR-slot usage flags (`slot_used[i] == true` forces zero-size slots to
    /// occupy 1 byte; when `null`, all non-zero slots are laid out normally).
    slot_used: ?[]const bool = null,
    /// Legacy boolean indicating outgoing calls (conservatively treated as `.includes_auto`
    /// when `outgoing_calls == .none`). Prefer setting `outgoing_calls` directly.
    has_calls: bool = false,
    /// Exact calling-convention mix of outgoing non-tail calls (`isel_res.outgoing_calls`).
    outgoing_calls: OutgoingCalls = .none,
    /// True iff isel observed any `arg_addr` referencing caller stack arguments via `rbp`.
    has_arg_addr: bool = false,
    /// True iff targeting AVX (Zig `.auto` ABI requires 32-byte aligned `rsp` before `.auto` calls).
    has_avx: bool = false,
    /// True iff targeting Windows (prologue emits stack probes for adjustments > 4 KiB).
    needs_stack_probe: bool = false,
    /// Minimum outgoing call-stack reservation requested by ISel (e.g. 32B Win64 shadow
    /// space for synthesized `call_memmove` in functions without other outgoing stack args).
    min_call_stack_bytes: u32 = 0,
    /// True iff frame-pointer omission (`-fomit-frame-pointer`) is enabled. When true and
    /// neither dynamic stack alignment, stack probing, nor mid-body transient pushes apply,
    /// `compute` omits `push rbp; mov rbp, rsp; ...; pop rbp` and lays out all slots, spills,
    /// XMM saves, and incoming stack parameters at positive `[rsp + disp]` offsets.
    omit_frame_pointer: bool = false,
    /// True iff the function body emits mid-body transient `push`/`pop` instructions
    /// (e.g. `br_table` stashing `rax`), forcing a stable `rbp` frame pointer.
    has_transient_push: bool = false,
};

/// Exact x86_64 SysV / Win64 / Zig `.auto` ABI stack-frame layout computed before MIR emission.
///
/// How: Lays out callee-saved GP pushes, 16-byte aligned callee-saved XMM slots (Win64),
/// IR `StackSlot`s, and RA `SpillSlot`s either at negative `rbp`-relative offsets (`has_frame`)
/// or at non-negative `rsp`-relative offsets (`!has_frame` under `omit_frame_pointer`),
/// enforces 16-byte frame alignment and optional AVX / over-aligned call-stack dynamic alignment,
/// and exposes `totalStackBytes()` giving the exact worst-case stack bytes consumed by the
/// function (including the 8-byte return address pushed by the caller's `call` instruction).
pub const FrameLayout = struct {
    /// Base-register-relative displacement for each IR `StackSlot`:
    /// negative from `rbp` when `has_frame` (`0` sentinel for unused zero-size slots), or
    /// non-negative from `rsp` when `!has_frame` (`-1` sentinel for unused zero-size slots).
    slot_disps: []i32,
    /// Base-register-relative displacement for each RA `SpillSlot` (`< 0` from `rbp` when
    /// `has_frame`, `>= 0` from `rsp` when `!has_frame`).
    spill_disps: []i32,
    /// Number of callee-saved GP registers pushed in the prologue.
    saved_gp_count: u8,
    /// Number of callee-saved XMM registers saved at 16B-aligned slots (Win64 `xmm6..xmm15`).
    saved_fp_count: u8,
    /// Base-register-relative displacement of the first saved XMM slot (`0` when `saved_fp_count == 0`).
    /// When `has_frame`, slot `k` sits at `saved_fp_base_disp - k * 16` (`rbp`-relative);
    /// when `!has_frame`, slot `k` sits at `saved_fp_base_disp + k * 16` (`rsp`-relative).
    saved_fp_base_disp: i32,
    /// Base-register-relative displacement to caller's first stack argument (`arg_addr` payload 0):
    /// `16` (`[rbp + 16]`) when `has_frame`, or `call_stack_aligned + sub_rsp_bytes + saved_bytes + 8`
    /// (`[rsp + ...]`) when `!has_frame`.
    arg_addr_base_disp: i32,
    /// Total bytes pushed for callee-saved GP registers (`saved_gp_count * 8`).
    saved_bytes: u32,
    /// Bytes subtracted from `rsp` for saved XMM slots, local slots, spill slots, and 16-byte alignment padding.
    sub_rsp_bytes: u32,
    /// Bytes subtracted from `rsp` for outgoing stack-passed call arguments (and Win64 32B shadow space).
    call_stack_aligned: u32,
    /// Worst-case bytes subtracted by `and rsp, -stack_align` when dynamic alignment is emitted.
    dynamic_align_pad_bytes: u32,
    /// Required stack alignment before calls (`16`, `32`, or `64`).
    stack_align: u32,
    /// True iff a frame pointer (`push rbp; mov rbp, rsp; ...; pop rbp`) is emitted.
    has_frame: bool,
    /// True iff `and rsp, -stack_align` is emitted in the prologue.
    needs_dynamic_align: bool,

    pub const ret_addr_bytes: u32 = 8;
    pub const saved_rbp_bytes: u32 = 8;

    pub fn deinit(self: *FrameLayout, gpa: Allocator) void {
        gpa.free(self.slot_disps);
        gpa.free(self.spill_disps);
        self.* = undefined;
    }

    /// Returns the exact worst-case stack bytes consumed by this function itself
    /// (excluding transitive callees), adding `transient_push_bytes` for any temporary
    /// scratch pushes emitted in the function body (e.g. `br_table` stashing `rax`).
    pub fn totalStackBytes(self: *const FrameLayout, transient_push_bytes: u32) u32 {
        const frame_ptr_bytes: u32 = if (self.has_frame) saved_rbp_bytes else 0;
        return ret_addr_bytes +|
            frame_ptr_bytes +|
            self.saved_bytes +|
            self.sub_rsp_bytes +|
            self.dynamic_align_pad_bytes +|
            self.call_stack_aligned +|
            transient_push_bytes;
    }
};

/// Returns true iff `func` is guaranteed to omit the x86_64 `rbp` frame pointer under
/// `frame_layout.compute`, allowing pre-RA `isel` to soundly unlock `rbp` as a 6th
/// callee-saved GP register.
///
/// Why: Register allocation runs before `frame_layout.compute`, so `rbp` must only be
/// added to `gp_allocatable` when NO post-RA layout condition can force `has_frame = true`.
/// Conservatively rejects:
/// - `!omit_frame_pointer` or `needs_stack_probe` (Windows >4 KiB probes);
/// - invalid or `> 16` `call_stack_align` (triggers dynamic `and $-stack_align, %rsp`);
/// - any `br_table` terminator (which can emit a mid-body transient `push`/`pop rax` when
///   its discriminant lands in scratch `r10`, forcing a stable `rbp` frame pointer);
/// - any `ret_addr` op (reserved for frame-pointer-based return-address queries).
pub fn canOmitFramePointer(
    func: *const ir.Func,
    omit_frame_pointer: bool,
    needs_stack_probe: bool,
) bool {
    if (!omit_frame_pointer or needs_stack_probe) return false;
    if (func.call_stack_align == 0 or func.call_stack_align > 16 or !std.math.isPowerOfTwo(func.call_stack_align)) {
        return false;
    }
    for (func.blocks.items) |blk| {
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        if (func.instConst(term_id).op == .br_table) return false;
        for (blk.insts.items) |iid| {
            if (func.instConst(iid).op == .ret_addr) return false;
        }
    }
    return true;
}

/// Computes the exact x86_64 stack frame layout for `ssa_func`.
///
/// Mirrors the prologue emitted by `emit_mir.zig`:
/// - Frameless leaf or `omit_frame_pointer` (`!has_frame`): optional callee-saved GP pushes
///   (`saved_bytes`) + optional `sub rsp, sub_rsp_bytes + call_stack_aligned` with all slots,
///   spills, XMM saves, and incoming stack args addressed via `[rsp + disp]`. When an odd
///   number of callee-saved GP registers are pushed and no locals/spills exist (e.g. `palloc0`,
///   `MemoryContextReset`), `ret_addr (8) + push rbx (8) = 16` aligns `rsp` with zero `sub rsp`!
/// - Framed (`has_frame`): `push rbp` (8B) + callee-saved pushes (`saved_bytes`) +
///   `sub rsp, sub_rsp_bytes` (aligned so `saved_bytes + sub_rsp_bytes` is 16B-aligned when
///   locals or calls exist) + optional `and rsp, -stack_align` (at most `stack_align - 16`B) +
///   `sub rsp, call_stack_aligned`.
pub fn compute(
    gpa: Allocator,
    ssa_func: *const ir.Func,
    inputs: FrameInputs,
) LayoutError!FrameLayout {
    const saved_gp_count: u8 = @intCast(@popCount(inputs.used_callee_saved_gp));
    const saved_fp_count: u8 = @intCast(@popCount(inputs.used_callee_saved_fp));
    const saved_bytes: u32 = @as(u32, saved_gp_count) * 8;

    if (ssa_func.call_stack_align == 0 or ssa_func.call_stack_align > 64 or !std.math.isPowerOfTwo(ssa_func.call_stack_align)) {
        return error.Unsupported;
    }
    if (inputs.slot_used) |su| {
        assert(su.len == ssa_func.slots.items.len);
    }

    const slot_disps = try gpa.alloc(i32, ssa_func.slots.items.len);
    errdefer gpa.free(slot_disps);
    const spill_disps = try gpa.alloc(i32, inputs.spill_slots.len);
    errdefer gpa.free(spill_disps);

    // Both POSIX and Windows support up to 256 KiB frames: on Windows (`needs_stack_probe`),
    // `emit_mir.zig` emits page-by-page stack probes whenever `rsp` adjustment exceeds 4 KiB.
    const max_stack_frame: u64 = 262144;

    const effective_calls: OutgoingCalls = if (inputs.outgoing_calls != .none)
        inputs.outgoing_calls
    else if (inputs.has_calls)
        .includes_auto
    else
        .none;
    const effective_has_calls = effective_calls != .none;
    const req_call_stack_bytes: u32 = @max(ssa_func.call_stack_bytes, inputs.min_call_stack_bytes);
    const has_call_stack = req_call_stack_bytes > 0;
    // Both `abi.zigcc.stack_align` (`.@"16"`) and SysV/Win64 require 16B incoming stack
    // alignment; callees needing >16B stack locals self-align, and >16B stack-passed args
    // propagate through `ssa_func.call_stack_align`. Live >16B local slots are rejected by
    // `isel.zig` and `.v256` RA spills use unaligned `vmovdqu`.
    const base_stack_align: u32 = 16;
    const stack_align: u32 = @max(base_stack_align, @as(u32, ssa_func.call_stack_align));
    const call_stack_aligned_u64: u64 = if (has_call_stack)
        std.mem.alignForward(u64, @as(u64, req_call_stack_bytes), stack_align)
    else
        0;
    const needs_dynamic_align = (effective_has_calls or has_call_stack) and stack_align > 16;

    // Omit the frame pointer when requested and `rsp` remains completely fixed throughout the
    // function body (no dynamic `and $-stack_align, %rsp`, no Windows stack probes, and no
    // mid-body transient `push`/`pop`).
    const can_omit_fp = inputs.omit_frame_pointer and !needs_dynamic_align and !inputs.needs_stack_probe and !inputs.has_transient_push;
    if (can_omit_fp) {
        var local_cursor: u64 = 0;
        var saved_fp_base_disp: i32 = 0;
        if (saved_fp_count > 0) {
            local_cursor = std.mem.alignForward(u64, local_cursor, 16);
            if (call_stack_aligned_u64 + local_cursor + @as(u64, saved_fp_count) * 16 > max_stack_frame) {
                return error.Unsupported;
            }
            saved_fp_base_disp = @intCast(call_stack_aligned_u64 + local_cursor);
            local_cursor += @as(u64, saved_fp_count) * 16;
        }

        for (ssa_func.slots.items, 0..) |slot, i| {
            const is_used = if (inputs.slot_used) |su| su[i] else false;
            if (slot.size == 0 and !is_used) {
                slot_disps[i] = -1;
                continue;
            }
            const al: u64 = @min(@max(slot.alignment, 1), 16);
            const sz: u64 = @max(slot.size, 1);
            local_cursor = std.mem.alignForward(u64, local_cursor, al);
            if (call_stack_aligned_u64 + local_cursor + sz > max_stack_frame) return error.Unsupported;
            slot_disps[i] = @intCast(call_stack_aligned_u64 + local_cursor);
            local_cursor += sz;
        }
        for (inputs.spill_slots, 0..) |sp, i| {
            const al: u64 = @min(@max(sp.alignment, 1), 16);
            const sz: u64 = @max(sp.size, 1);
            local_cursor = std.mem.alignForward(u64, local_cursor, al);
            if (call_stack_aligned_u64 + local_cursor + sz > max_stack_frame) return error.Unsupported;
            spill_disps[i] = @intCast(call_stack_aligned_u64 + local_cursor);
            local_cursor += sz;
        }

        // At entry `rsp % 16 == 8` (8B return address). After pushing `saved_gp_count` registers,
        // `pushed_bytes = 8 + 8 * saved_gp_count`. Align `(pushed_bytes + sub_rsp_bytes)` to 16B
        // whenever locals/spills/XMM saves OR outgoing calls exist so `rsp` is 16B-aligned both
        // for aligned local/XMM slots (`[rsp + call_stack_aligned + off]`) and at call sites.
        const pushed_bytes: u64 = FrameLayout.ret_addr_bytes + saved_bytes;
        const need_16b_align = (local_cursor > 0) or effective_has_calls or has_call_stack;
        const sub_rsp_bytes_u64: u64 = if (need_16b_align)
            std.mem.alignForward(u64, pushed_bytes + local_cursor, 16) - pushed_bytes
        else
            0;
        if (sub_rsp_bytes_u64 + call_stack_aligned_u64 > max_stack_frame) return error.Unsupported;

        const arg_addr_base_disp: i32 = @intCast(call_stack_aligned_u64 + sub_rsp_bytes_u64 + pushed_bytes);
        return .{
            .slot_disps = slot_disps,
            .spill_disps = spill_disps,
            .saved_gp_count = saved_gp_count,
            .saved_fp_count = saved_fp_count,
            .saved_fp_base_disp = saved_fp_base_disp,
            .arg_addr_base_disp = arg_addr_base_disp,
            .saved_bytes = saved_bytes,
            .sub_rsp_bytes = @intCast(sub_rsp_bytes_u64),
            .call_stack_aligned = @intCast(call_stack_aligned_u64),
            .dynamic_align_pad_bytes = 0,
            .stack_align = stack_align,
            .has_frame = false,
            .needs_dynamic_align = false,
        };
    }

    // Track cursor in u64 so pathological huge slots cleanly return `error.Unsupported`
    // rather than overflowing u32/i32.
    var frame_cursor: u64 = saved_bytes;

    // Reserve 16-byte aligned slots for Win64 callee-saved XMM registers (`xmm6..xmm15`).
    // Because `rbp` is 16-byte aligned at entry (`push rbp; mov rbp, rsp`), any negative
    // multiple of 16 relative to `rbp` is guaranteed 16-byte aligned for `(v)movdqa`.
    var saved_fp_base_disp: i32 = 0;
    if (saved_fp_count > 0) {
        frame_cursor = std.mem.alignForward(u64, frame_cursor, 16);
        saved_fp_base_disp = -@as(i32, @intCast(frame_cursor + 16));
        frame_cursor += @as(u64, saved_fp_count) * 16;
        if (frame_cursor - saved_bytes > max_stack_frame) return error.Unsupported;
    }

    for (ssa_func.slots.items, 0..) |slot, i| {
        const is_used = if (inputs.slot_used) |su| su[i] else false;
        if (slot.size == 0 and !is_used) {
            slot_disps[i] = 0;
            continue;
        }
        const al: u64 = @min(@max(slot.alignment, 1), 16);
        const sz: u64 = @max(slot.size, 1);
        frame_cursor = std.mem.alignForward(u64, frame_cursor + sz, al);
        if (frame_cursor - saved_bytes > max_stack_frame) return error.Unsupported;
        slot_disps[i] = -@as(i32, @intCast(frame_cursor));
    }
    for (inputs.spill_slots, 0..) |sp, i| {
        const al: u64 = @min(@max(sp.alignment, 1), 16);
        const sz: u64 = @max(sp.size, 1);
        frame_cursor = std.mem.alignForward(u64, frame_cursor + sz, al);
        if (frame_cursor - saved_bytes > max_stack_frame) return error.Unsupported;
        spill_disps[i] = -@as(i32, @intCast(frame_cursor));
    }

    const raw_local_bytes: u64 = frame_cursor - saved_bytes;
    const has_frame = (saved_gp_count > 0) or (saved_fp_count > 0) or (raw_local_bytes > 0) or effective_has_calls or inputs.has_arg_addr or has_call_stack;
    // Keep `(saved_bytes + sub_rsp_bytes)` 16-byte aligned whenever we have locals OR calls.
    const need_16b_pad = (raw_local_bytes > 0) or ((effective_has_calls or has_call_stack) and (saved_gp_count % 2 != 0));
    const sub_rsp_bytes_u64: u64 = if (need_16b_pad)
        std.mem.alignForward(u64, frame_cursor, 16) - saved_bytes
    else
        0;
    if (sub_rsp_bytes_u64 + call_stack_aligned_u64 > max_stack_frame) return error.Unsupported;

    // Before `and rsp, -stack_align`, `rsp` is already 16-byte aligned (return address +
    // saved `rbp` + 16B-aligned `saved_bytes + sub_rsp_bytes`), so alignment masks off at
    // most `stack_align - 16` bytes.
    const dynamic_align_pad_bytes: u32 = if (has_frame and needs_dynamic_align) blk: {
        assert(stack_align >= 16);
        break :blk stack_align - 16;
    } else 0;

    return .{
        .slot_disps = slot_disps,
        .spill_disps = spill_disps,
        .saved_gp_count = saved_gp_count,
        .saved_fp_count = saved_fp_count,
        .saved_fp_base_disp = saved_fp_base_disp,
        .arg_addr_base_disp = if (has_frame) 16 else @intCast(FrameLayout.ret_addr_bytes),
        .saved_bytes = saved_bytes,
        .sub_rsp_bytes = @intCast(sub_rsp_bytes_u64),
        .call_stack_aligned = @intCast(call_stack_aligned_u64),
        .dynamic_align_pad_bytes = dynamic_align_pad_bytes,
        .stack_align = stack_align,
        .has_frame = has_frame,
        .needs_dynamic_align = needs_dynamic_align,
    };
}
