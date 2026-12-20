//! Exact AArch64 16-byte aligned stack-frame layout for ZestSSA.
//!
//! Why: Both `emit_mir.zig` (prologue/epilogue and `sp`-relative slot/spill/arg
//! addressing) and unit tests in `src/zest_ssa/test.zig` need a single pure source
//! of truth for AArch64 frame offsets without depending on `codegen/aarch64/*`.
//!
//! How: Uses a positive `sp`-relative frame layout where `sp` is adjusted once in
//! the prologue and restored once in the epilogue (never modified in the body), so
//! every outgoing call arg, local `StackSlot`, RA `SpillSlot`, callee-saved register,
//! frame record `{x29, x30}`, and incoming stack arg sits at a known non-negative
//! offset from `sp` (maximizing single-instruction unsigned-offset `ldr`/`str` reach
//! up to +32 KiB for 64-bit accesses):
//! ```
//!   High addresses (entry_sp, 16-byte aligned):
//!     [sp + total_frame_bytes + arg_off]  : incoming stack arguments (= [fp + 16 + arg_off])
//!     [sp + fp_record_offset + 8]         : saved x30 (lr)
//!     [sp + fp_record_offset + 0]         : saved x29 (fp)   <-- x29 points here
//!     [sp + gp_save_offset ..)            : callee-saved GP regs (x19..x28, 8B each)
//!     [sp + fp_save_offset ..)            : callee-saved FP regs (d8..d15, 8B each)
//!     [sp + spill_offsets[i])             : RA SpillSlots
//!     [sp + slot_offsets[i])              : IR StackSlots
//!     [sp + 0 .. call_stack_aligned)      : outgoing stack-passed call arguments
//!   Low addresses (sp, strictly 16-byte aligned at all times)
//! ```
//! Frameless leaf functions (no calls, no callee-saved regs, no locals/spills, no
//! outgoing call stack) emit `total_frame_bytes = 0` with empty prologue and bare `ret`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const regalloc = @import("../../regalloc.zig");

pub const LayoutError = error{
    Unsupported,
} || Allocator.Error;

/// Inputs extracted from ISel and `regalloc` to compute an AArch64 stack frame.
pub const FrameInputs = struct {
    /// Bitmask of callee-saved GP registers (`x19..x28`) used by the function.
    used_callee_saved_gp: u64 = 0,
    /// Bitmask of callee-saved FP registers (`v8..v15`, saved as 64-bit `d8..d15`).
    used_callee_saved_fp: u64 = 0,
    /// RA spill slots (`alloc.spill_slots`).
    spill_slots: []const regalloc.SpillSlotInfo = &.{},
    /// Optional per-IR-slot usage flags (`slot_used[i] == true` forces zero-size
    /// slots to occupy 1 byte; when `null`, all non-zero slots are laid out).
    slot_used: ?[]const bool = null,
    /// True iff ISel observed any direct or indirect call in this function.
    has_calls: bool = false,
};

/// Exact AArch64 stack-frame layout computed before MIR emission.
///
/// Every offset is non-negative and measured upward from the active function `sp`.
/// `total_frame_bytes` is guaranteed to be a multiple of 16 (hardware AArch64 `sp`
/// alignment invariant). When `stack_align > 16`, the prologue saves `{x29, x30}`
/// at `[entry_sp - 16]`, anchors `x29` there, subtracts `total_frame_bytes`, and
/// masks `sp` down to `stack_align`; incoming stack args are then addressed via
/// `[x29 + 16 + arg_off]` instead of `[sp + total_frame_bytes + arg_off]`.
pub const FrameLayout = struct {
    /// Non-negative `sp`-relative offset for each IR `StackSlot`.
    slot_offsets: []u32,
    /// Non-negative `sp`-relative offset for each RA `SpillSlot`.
    spill_offsets: []u32,
    /// Number of callee-saved GP registers (`x19..x28`) saved in prologue.
    saved_gp_count: u8,
    /// Number of callee-saved FP registers (`d8..d15`) saved in prologue.
    saved_fp_count: u8,
    /// `sp`-relative offset of the callee-saved FP save area (`d8..d15`, 8B each).
    fp_save_offset: u32,
    /// `sp`-relative offset of the callee-saved GP save area (`x19..x28`, 8B each).
    gp_save_offset: u32,
    /// `sp`-relative offset of the `{x29, x30}` frame record (16-byte aligned when
    /// `has_frame and !isRealigned()`). Unused (0) when `isRealigned()` because the
    /// frame record sits at `[x29 + 0]` above the dynamic alignment padding.
    fp_record_offset: u32,
    /// Bytes reserved at `[sp + 0 .. call_stack_aligned)` for outgoing stack arguments.
    call_stack_aligned: u32,
    /// Total `sp`-relative frame size (always a multiple of 16). For realigned
    /// frames this excludes the `{x29, x30}` record and dynamic alignment padding.
    total_frame_bytes: u32,
    /// Required `sp` alignment in bytes (always a power of two >= 16).
    /// Values > 16 trigger dynamic stack realignment in the prologue.
    stack_align: u32 = 16,
    /// True iff a frame (`sub sp, sp, #N` + `{x29, x30}` frame record) is emitted.
    has_frame: bool,

    pub fn isRealigned(self: *const FrameLayout) bool {
        return self.stack_align > 16;
    }

    pub fn deinit(self: *FrameLayout, gpa: Allocator) void {
        gpa.free(self.slot_offsets);
        gpa.free(self.spill_offsets);
        self.* = undefined;
    }

    /// Exact worst-case stack bytes consumed by this function itself (excluding
    /// transitive callees). On AArch64, `bl` writes the return address to `x30`
    /// (`lr`), not the stack. For realigned frames, includes the 16-byte frame
    /// record and up to `stack_align - 16` bytes of dynamic alignment padding.
    pub fn totalStackBytes(self: *const FrameLayout) u32 {
        if (self.isRealigned()) {
            return self.total_frame_bytes + self.stack_align;
        }
        return self.total_frame_bytes;
    }

    /// Returns the `sp`-relative offset of an incoming stack argument at caller offset `arg_off`.
    /// Callers must check `isRealigned()` first and use `incomingArgFpOffset` when true.
    pub fn incomingArgOffset(self: *const FrameLayout, arg_off: u32) LayoutError!u32 {
        assert(!self.isRealigned());
        return std.math.add(u32, self.total_frame_bytes, arg_off) catch return error.Unsupported;
    }

    /// Returns the `x29`-relative offset of an incoming stack argument at caller offset `arg_off`
    /// for realigned frames (where `x29 == entry_sp - 16`).
    pub fn incomingArgFpOffset(self: *const FrameLayout, arg_off: u32) LayoutError!u32 {
        assert(self.isRealigned());
        return std.math.add(u32, 16, arg_off) catch return error.Unsupported;
    }
};

/// Computes the exact 16-byte (or over-aligned power-of-two) AArch64 stack-frame layout.
///
/// Returns `error.Unsupported` if any slot alignment exceeds 32 KiB, is not a power
/// of two, or if the worst-case total frame size exceeds 16 MiB.
pub fn compute(
    gpa: Allocator,
    ssa_func: *const ir.Func,
    inputs: FrameInputs,
) LayoutError!FrameLayout {
    const saved_gp_count: u8 = @intCast(@popCount(inputs.used_callee_saved_gp));
    const saved_fp_count: u8 = @intCast(@popCount(inputs.used_callee_saved_fp));

    if (ssa_func.call_stack_align == 0 or ssa_func.call_stack_align > 16 or !std.math.isPowerOfTwo(ssa_func.call_stack_align)) {
        return error.Unsupported;
    }
    if (inputs.slot_used) |su| {
        assert(su.len == ssa_func.slots.items.len);
    }

    const slot_offsets = try gpa.alloc(u32, ssa_func.slots.items.len);
    errdefer gpa.free(slot_offsets);
    const spill_offsets = try gpa.alloc(u32, inputs.spill_slots.len);
    errdefer gpa.free(spill_offsets);

    const max_stack_frame: u64 = 16 * 1024 * 1024; // 16 MiB ceiling (matches emit_mir.zig large sp-adjust path)
    const has_call_stack = ssa_func.call_stack_bytes > 0;
    const call_stack_aligned_u64: u64 = if (has_call_stack)
        std.mem.alignForward(u64, @as(u64, ssa_func.call_stack_bytes), 16)
    else
        0;
    if (call_stack_aligned_u64 > max_stack_frame) return error.Unsupported;

    var cursor: u64 = call_stack_aligned_u64;
    var has_locals_or_spills = false;
    var max_align: u64 = 16;
    const max_slot_align: u64 = 32768;

    for (ssa_func.slots.items, 0..) |slot, i| {
        const is_used = if (inputs.slot_used) |su| su[i] else false;
        if (slot.size == 0 and !is_used) {
            slot_offsets[i] = 0;
            continue;
        }
        const al: u64 = if (slot.alignment == 0) 1 else slot.alignment;
        if (al > max_slot_align or !std.math.isPowerOfTwo(al)) return error.Unsupported;
        if (al > max_align) max_align = al;
        const sz: u64 = @max(slot.size, 1);
        cursor = std.mem.alignForward(u64, cursor, al);
        if (cursor + sz > max_stack_frame) return error.Unsupported;
        slot_offsets[i] = @intCast(cursor);
        cursor += sz;
        has_locals_or_spills = true;
    }

    for (inputs.spill_slots, 0..) |sp_slot, i| {
        const al: u64 = if (sp_slot.alignment == 0) 1 else sp_slot.alignment;
        if (al > max_slot_align or !std.math.isPowerOfTwo(al)) return error.Unsupported;
        if (al > max_align) max_align = al;
        const sz: u64 = @max(sp_slot.size, 1);
        cursor = std.mem.alignForward(u64, cursor, al);
        if (cursor + sz > max_stack_frame) return error.Unsupported;
        spill_offsets[i] = @intCast(cursor);
        cursor += sz;
        has_locals_or_spills = true;
    }

    const has_frame = (saved_gp_count > 0) or (saved_fp_count > 0) or has_locals_or_spills or inputs.has_calls or has_call_stack;
    if (!has_frame) {
        return .{
            .slot_offsets = slot_offsets,
            .spill_offsets = spill_offsets,
            .saved_gp_count = 0,
            .saved_fp_count = 0,
            .fp_save_offset = 0,
            .gp_save_offset = 0,
            .fp_record_offset = 0,
            .call_stack_aligned = 0,
            .total_frame_bytes = 0,
            .has_frame = false,
        };
    }

    var fp_save_offset: u32 = 0;
    if (saved_fp_count > 0) {
        cursor = std.mem.alignForward(u64, cursor, 8);
        if (cursor + @as(u64, saved_fp_count) * 8 > max_stack_frame) return error.Unsupported;
        fp_save_offset = @intCast(cursor);
        cursor += @as(u64, saved_fp_count) * 8;
    }

    var gp_save_offset: u32 = 0;
    if (saved_gp_count > 0) {
        cursor = std.mem.alignForward(u64, cursor, 8);
        if (cursor + @as(u64, saved_gp_count) * 8 > max_stack_frame) return error.Unsupported;
        gp_save_offset = @intCast(cursor);
        cursor += @as(u64, saved_gp_count) * 8;
    }

    cursor = std.mem.alignForward(u64, cursor, 16);
    if (max_align > 16) {
        // Realigned frame: `{x29, x30}` lives at `[entry_sp - 16]` (anchored by `x29`),
        // and the dynamic alignment padding is at most `max_align - 16` bytes, so the
        // worst-case total stack footprint is `cursor + 16 + (max_align - 16)`.
        if (cursor + max_align > max_stack_frame) return error.Unsupported;
        assert(cursor % 16 == 0);
        return .{
            .slot_offsets = slot_offsets,
            .spill_offsets = spill_offsets,
            .saved_gp_count = saved_gp_count,
            .saved_fp_count = saved_fp_count,
            .fp_save_offset = fp_save_offset,
            .gp_save_offset = gp_save_offset,
            .fp_record_offset = 0,
            .call_stack_aligned = @intCast(call_stack_aligned_u64),
            .total_frame_bytes = @intCast(cursor),
            .stack_align = @intCast(max_align),
            .has_frame = true,
        };
    }

    // Frame record `{x29, x30}` sits at the top of the frame, 16-byte aligned,
    // so `[x29 + 16]` points directly to incoming stack arguments at `entry_sp`.
    const fp_record_offset_u64 = cursor;
    const total_frame_u64 = fp_record_offset_u64 + 16;
    if (total_frame_u64 > max_stack_frame) return error.Unsupported;
    assert(total_frame_u64 % 16 == 0);

    return .{
        .slot_offsets = slot_offsets,
        .spill_offsets = spill_offsets,
        .saved_gp_count = saved_gp_count,
        .saved_fp_count = saved_fp_count,
        .fp_save_offset = fp_save_offset,
        .gp_save_offset = gp_save_offset,
        .fp_record_offset = @intCast(fp_record_offset_u64),
        .call_stack_aligned = @intCast(call_stack_aligned_u64),
        .total_frame_bytes = @intCast(total_frame_u64),
        .stack_align = 16,
        .has_frame = true,
    };
}
