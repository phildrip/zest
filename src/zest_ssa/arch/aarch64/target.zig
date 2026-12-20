//! AArch64 `TargetDesc` and AAPCS64 / Zig `.auto` ABI register mapping for ZestSSA.
//!
//! Why: Keeps all AArch64 physical register bank definitions, scratch reservations,
//! platform-register exclusions (`x18` on Darwin/macOS), and calling-convention
//! parameter/return/clobber masks in one standalone module with zero dependency on
//! Zig's `Zcu`/`codegen/aarch64/*` modules so unit tests run in milliseconds.
//!
//! How: Physical register indices (`0..31`) match AArch64 architectural register
//! numbers directly (`x0..x30`, `v0..v31`). `x16` (`ip0`) is reserved exclusively
//! for `regalloc` parallel-copy cycle breaking and spill-to-spill moves; `x17`
//! (`ip1`) is reserved exclusively for `emit_mir` large-immediate / large-offset
//! materialization; `x18` is permanently excluded so Darwin/macOS platform state
//! is never touched; `x29` (`fp`), `x30` (`lr`), and `sp` are managed by the frame.

const std = @import("std");
const mach = @import("../../mach.zig");
const PhysReg = mach.PhysReg;
const TargetDesc = mach.TargetDesc;

/// AArch64 general-purpose physical register indices (`0..28`), matching
/// architectural `x0..x28` numbering directly.
pub const gp = struct {
    // Caller-saved GP registers (`x0..x15`): `x0..x7` are parameter/return regs,
    // `x8` is indirect-result (sret) reg, `x9..x15` are temporary caller-saved regs.
    pub const x0 = PhysReg.fromIndex(0);
    pub const x1 = PhysReg.fromIndex(1);
    pub const x2 = PhysReg.fromIndex(2);
    pub const x3 = PhysReg.fromIndex(3);
    pub const x4 = PhysReg.fromIndex(4);
    pub const x5 = PhysReg.fromIndex(5);
    pub const x6 = PhysReg.fromIndex(6);
    pub const x7 = PhysReg.fromIndex(7);
    pub const x8 = PhysReg.fromIndex(8);
    pub const x9 = PhysReg.fromIndex(9);
    pub const x10 = PhysReg.fromIndex(10);
    pub const x11 = PhysReg.fromIndex(11);
    pub const x12 = PhysReg.fromIndex(12);
    pub const x13 = PhysReg.fromIndex(13);
    pub const x14 = PhysReg.fromIndex(14);
    pub const x15 = PhysReg.fromIndex(15);

    /// Reserved RA scratch register (`ip0`, NOT in `gp_allocatable`).
    pub const x16 = PhysReg.fromIndex(16);
    /// Reserved emitter scratch register (`ip1`, NOT in `gp_allocatable`).
    pub const x17 = PhysReg.fromIndex(17);
    /// Platform register (reserved on Darwin/macOS and Windows — NEVER allocated or clobbered).
    pub const x18 = PhysReg.fromIndex(18);

    // Callee-saved GP registers (`x19..x28`).
    pub const x19 = PhysReg.fromIndex(19);
    pub const x20 = PhysReg.fromIndex(20);
    pub const x21 = PhysReg.fromIndex(21);
    pub const x22 = PhysReg.fromIndex(22);
    pub const x23 = PhysReg.fromIndex(23);
    pub const x24 = PhysReg.fromIndex(24);
    pub const x25 = PhysReg.fromIndex(25);
    pub const x26 = PhysReg.fromIndex(26);
    pub const x27 = PhysReg.fromIndex(27);
    pub const x28 = PhysReg.fromIndex(28);
};

/// AArch64 SIMD/FP physical register indices (`0..31`), matching architectural
/// `v0..v31` (`s0..s31`, `d0..d31`, `q0..q31`) numbering directly.
pub const fp = struct {
    // Caller-saved parameter/return FP registers (`v0..v7`).
    pub const v0 = PhysReg.fromIndex(0);
    pub const v1 = PhysReg.fromIndex(1);
    pub const v2 = PhysReg.fromIndex(2);
    pub const v3 = PhysReg.fromIndex(3);
    pub const v4 = PhysReg.fromIndex(4);
    pub const v5 = PhysReg.fromIndex(5);
    pub const v6 = PhysReg.fromIndex(6);
    pub const v7 = PhysReg.fromIndex(7);

    // Callee-saved FP registers (`v8..v15`, lower 64 bits `d8..d15` preserved by AAPCS64).
    pub const v8 = PhysReg.fromIndex(8);
    pub const v9 = PhysReg.fromIndex(9);
    pub const v10 = PhysReg.fromIndex(10);
    pub const v11 = PhysReg.fromIndex(11);
    pub const v12 = PhysReg.fromIndex(12);
    pub const v13 = PhysReg.fromIndex(13);
    pub const v14 = PhysReg.fromIndex(14);
    pub const v15 = PhysReg.fromIndex(15);

    // Caller-saved temporary FP registers (`v16..v29`).
    pub const v16 = PhysReg.fromIndex(16);
    pub const v17 = PhysReg.fromIndex(17);
    pub const v18 = PhysReg.fromIndex(18);
    pub const v19 = PhysReg.fromIndex(19);
    pub const v20 = PhysReg.fromIndex(20);
    pub const v21 = PhysReg.fromIndex(21);
    pub const v22 = PhysReg.fromIndex(22);
    pub const v23 = PhysReg.fromIndex(23);
    pub const v24 = PhysReg.fromIndex(24);
    pub const v25 = PhysReg.fromIndex(25);
    pub const v26 = PhysReg.fromIndex(26);
    pub const v27 = PhysReg.fromIndex(27);
    pub const v28 = PhysReg.fromIndex(28);
    pub const v29 = PhysReg.fromIndex(29);

    /// Reserved emitter FP scratch register (NOT in `fp_allocatable`).
    pub const v30 = PhysReg.fromIndex(30);
    /// Reserved RA FP scratch register (NOT in `fp_allocatable`).
    pub const v31 = PhysReg.fromIndex(31);
};

/// Emitter-private scratch GP register (`x17` / `ip1`), disjoint from `gp_allocatable`
/// and `scratch_gp` (`x16`), so `emit_mir` can materialize large stack offsets even
/// while lowering `regalloc` spill/copy edits that use `x16`.
pub const emitter_scratch_gp: PhysReg = gp.x17;

/// Emitter-private scratch FP register (`v30`), disjoint from `fp_allocatable` and
/// `scratch_fp` (`v31`), used for scalar `popcnt` (`fmov`/`cnt`/`addv`/`umov`) and
/// FP constant materialization.
pub const emitter_scratch_fp: PhysReg = fp.v30;

/// AAPCS64 / Zig `.auto` / Darwin ARM64 `TargetDesc`.
///
/// Register partitioning:
/// - Allocatable GP (26 regs): `x0..x15` (caller-saved) + `x19..x28` (callee-saved).
/// - Excluded GP: `x16` (RA scratch), `x17` (emitter scratch), `x18` (Darwin platform),
///   `x29` (`fp`), `x30` (`lr`), `sp`.
/// - Allocatable FP (30 regs): `v0..v7, v16..v29` (caller-saved) + `v8..v15` (callee-saved `d8..d15`).
/// - Excluded FP: `v30` (emitter scratch), `v31` (RA scratch).
pub const aapcs64_target_desc: TargetDesc = .{
    .gp_allocatable = 0x0000_0000_1ff8_ffff, // bits 0..15 and 19..28
    .fp_allocatable = 0x0000_0000_3fff_ffff, // bits 0..29
    .gp_caller_saved = 0x0000_0000_0000_ffff, // x0..x15
    .gp_callee_saved = 0x0000_0000_1ff8_0000, // x19..x28
    .fp_caller_saved = 0x0000_0000_3fff_00ff, // v0..v7, v16..v29
    .fp_callee_saved = 0x0000_0000_0000_ff00, // v8..v15 (d8..d15)
    // AAPCS64 callees preserve only d8..d15 (bits 0..63), so wide v128 values
    // (`byte_size > 8`) cannot survive a call in v8..v15 without spilling.
    .fp_call_clobbers_wide = 0x0000_0000_0000_ff00, // v8..v15
    .scratch_gp = gp.x16,
    .scratch_fp = fp.v31,
};

/// Full GP clobber mask for an AAPCS64 / `.auto` call (`x0..x15` + `x16` + `x17`).
/// Explicitly excludes `x18` (platform register) and `x19..x28` (callee-saved).
pub const call_clobbers_gp: u64 = aapcs64_target_desc.gp_caller_saved | gp.x16.mask() | gp.x17.mask();

/// Full FP clobber mask for an AAPCS64 / `.auto` call (`v0..v7, v16..v31`).
/// Preserves callee-saved `d8..d15` (`v8..v15`).
pub const call_clobbers_fp: u64 = aapcs64_target_desc.fp_caller_saved | fp.v30.mask() | fp.v31.mask();

/// AAPCS64 / Zig `.auto` integer parameter registers (`x0..x7`).
pub const int_param_regs = [8]PhysReg{
    gp.x0, gp.x1, gp.x2, gp.x3, gp.x4, gp.x5, gp.x6, gp.x7,
};

/// AAPCS64 / Zig `.auto` floating-point parameter registers (`v0..v7`).
pub const fp_param_regs = [8]PhysReg{
    fp.v0, fp.v1, fp.v2, fp.v3, fp.v4, fp.v5, fp.v6, fp.v7,
};

/// AAPCS64 / Zig `.auto` integer return registers (`x0, x1`).
pub const int_return_regs = [2]PhysReg{
    gp.x0, gp.x1,
};

/// AAPCS64 / Zig `.auto` floating-point return registers (`v0, v1`).
pub const fp_return_regs = [2]PhysReg{
    fp.v0, fp.v1,
};

/// Fundamental base type of an AArch64 Homogeneous Floating-Point / Short-Vector
/// Aggregate (HFA/HVA), mirroring `src/codegen/aarch64/Select.zig`'s
/// `CallAbiIterator.FundamentalDataType`.
pub const HfaBase = enum {
    half,
    single,
    double,
    quad,
    vector64,
    vector128,

    pub fn log2Size(b: HfaBase) u3 {
        return switch (b) {
            .half => 1,
            .single => 2,
            .double, .vector64 => 3,
            .quad, .vector128 => 4,
        };
    }
};

/// Folds one runtime field's `HfaBase` into the running aggregate classification.
///
/// Mirrors `src/codegen/aarch64/Select.zig:12413-12424` (`homogeneousStructBaseType` /
/// `homogeneousTupleBaseType`) verbatim: when `common.*` is still `null`, a `null`
/// (non-float/non-vector) leading field leaves `common.*` as `null` rather than bailing
/// out, so a subsequent float/vector field sets `common.*` and causes upstream `Select.zig`
/// to treat `{ non_float..., float }` as an HFA in `v0..v3`. Matching that exact rule
/// ensures ZestSSA defers those structs/tuples to `Select.zig` so cross-boundary calls
/// never disagree on GP vs FP registers.
pub fn mergeHfaField(common: *?HfaBase, fdt: ?HfaBase) bool {
    if (common.* == null) {
        common.* = fdt;
        return true;
    }
    return fdt == common.*;
}

/// Returns true if an aggregate of byte size `size` with folded base type `fdt` is
/// classified as an HFA/HVA (`<= 4` elements, `<= 64` bytes) under `Select.zig`.
/// Non-multiple sizes conservatively return `true` to defer to `Select.zig`.
pub fn isHfaFromBase(size: u64, fdt: ?HfaBase) bool {
    if (size == 0 or size > 16 * 4) return false;
    const base = fdt orelse return false;
    const unit_sz = @as(u64, 1) << base.log2Size();
    if (size % unit_sz != 0) return true;
    return (size / unit_sz) <= 4;
}

comptime {
    aapcs64_target_desc.validate() catch unreachable;
    // Guarantee `x18` (Darwin/macOS platform register) is NEVER allocatable or clobbered.
    std.debug.assert((aapcs64_target_desc.gp_allocatable & gp.x18.mask()) == 0);
    std.debug.assert((call_clobbers_gp & gp.x18.mask()) == 0);
    // Guarantee `x17` (emitter scratch) and `v30` (emitter FP scratch) are excluded from RA.
    std.debug.assert((aapcs64_target_desc.gp_allocatable & gp.x17.mask()) == 0);
    std.debug.assert((aapcs64_target_desc.fp_allocatable & fp.v30.mask()) == 0);
    std.debug.assert(aapcs64_target_desc.fp_call_clobbers_wide == aapcs64_target_desc.fp_callee_saved);
}
