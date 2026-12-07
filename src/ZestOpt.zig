//! ZestOpt: Isolated AIR-level optimization pass for self-hosted backends.
//!
//! Runs after `Air.legalize` and before `Air.Liveness.analyze` when targeting
//! a non-LLVM backend with `optimize_mode != .debug`.
//!
//! Passes:
//! 1. Non-escaped `.alloc` store-to-load forwarding, load-to-load CSE,
//!    intra-block dead-store elimination, and write-only `.alloc` elimination.
//! 2. Algebraic identities & trivial constant folding.
//! 3. Pure, non-trapping Loop-Invariant Code Motion (LICM) across `.loop`.
//! 4. Debug-info spill stripping (`dbg_var_val`, `dbg_var_ptr`, `dbg_arg_inline`,
//!    `dbg_empty_stmt`) in `.fast`/`.small` modes (prevents x86_64 from spilling
//!    every `const` local to the stack for DWARF).

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Type = @import("Type.zig");
const Value = @import("Value.zig");
const Zcu = @import("Zcu.zig");

const ZestOpt = @This();

pt: Zcu.PerThread,
gpa: Allocator,
air: *Air,
air_instructions: std.MultiArrayList(Air.Inst),
strip_dbg_locals: bool,
is_zest: bool,

/// For each `Air.Inst.Index`, if not `.none`, all uses of this instruction
/// are rewritten to this replacement `Air.Inst.Ref`.
repl: []Air.Inst.Ref,
/// Instructions marked dead will be removed from all bodies during compaction.
dead: std.DynamicBitSetUnmanaged,
/// `.alloc` instructions that are eligible for mem2reg/forwarding/DSE (never escape).
promotable: std.DynamicBitSetUnmanaged,
/// Non-escaped local struct `.alloc`s whose fields are tracked independently.
field_promotable: std.DynamicBitSetUnmanaged,
/// Maps a read-only `ptr_cast(*const T, alloc)` instruction to its underlying `.alloc`.
const_alias_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
/// Maps a read-only `ptr_slice_len_ptr(alias_or_alloc)` instruction to its underlying `.alloc`.
slice_len_ptr_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
/// Zest `noalias` `.arg` pointers (only populated when `is_zest`): maps arg inst -> `is_const`.
zest_param_ptrs: std.AutoHashMapUnmanaged(Air.Inst.Index, bool),
/// Maps a read-only `ptr_cast(*const T, param_arg)` to its underlying Zest `.arg`.
zest_param_alias_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
/// Maps `struct_field_ptr*` (on a tracked base) to its `(base, field_index)`.
field_ptr_of: std.AutoHashMapUnmanaged(Air.Inst.Index, FieldKey),
/// Number of remaining live `.load`s per `.alloc` after forwarding.
remaining_loads: []u32,
/// For each `.loop`, `.block`, `.dbg_inline_block`, `.loop_switch_br`,
/// the list of promotable `.alloc`s modified inside it.
modified_in_scope: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(Air.Inst.Index)),
/// For each `.loop`, `.block`, `.dbg_inline_block`, `.loop_switch_br`,
/// the tracked pointer/field writes and unknown-write flag inside it.
field_mods_in_scope: std.AutoHashMapUnmanaged(Air.Inst.Index, ScopeFieldMods),
/// For each `.loop`, instructions hoisted out of it to be placed immediately before `.loop`.
hoisted_for_loop: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(Air.Inst.Index)),
/// Instructions that have been hoisted out of a loop (skipped at their original site).
hoisted_set: std.DynamicBitSetUnmanaged,
/// Single-exit `.block` instructions flattened inline into their parent body.
flattened_blocks: std.DynamicBitSetUnmanaged,
/// `cond_br` / `switch_br` instructions with constant conditions folded to their taken branch.
folded_branches: std.AutoHashMapUnmanaged(Air.Inst.Index, FoldedBranch),
/// Newly synthesized instructions to emit immediately before a target instruction during compaction.
prepend_before: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(Air.Inst.Index)),
/// Tracks whether any instruction was marked dead or hoisted (to skip compaction if nothing changed).
any_structural_change: bool,

const FoldedBranch = union(enum) {
    cond_then,
    cond_else,
    switch_case: u32,
    switch_else,
};

pub fn optimize(pt: Zcu.PerThread, func_index: InternPool.Index, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const nav = zcu.funcInfo(func_index).owner_nav;
    const owner_file = zcu.fileByIndex(zcu.navFileScopeIndex(nav));
    const mod = owner_file.mod orelse return;
    const opt_mode = mod.optimize_mode;
    if (opt_mode == .debug) return;
    const is_zest = owner_file.isZest();

    // Pass 0 (before dataflow/forwarding/DSE/LICM): 4x counted-loop unrolling in `.fast` mode.
    if (opt_mode == .fast and air.instructions.len > 0) {
        try unrollCountedLoops(pt, air);
    }

    // Run up to 3 dataflow passes: if pass 1 eliminates a promotable pointer `.alloc`
    // or folds constant array indices (e.g. after full loop unrolling of `MultiArrayList.slice`),
    // subsequent passes can promote the now-non-escaped local struct `.alloc`'s fields!
    var pass: u32 = 0;
    while (pass < 3) : (pass += 1) {
        const eliminated_alloc = try runDataflowPass(pt, air, opt_mode, is_zest, pass > 0);
        if (!eliminated_alloc) break;
    }
}

fn runDataflowPass(
    pt: Zcu.PerThread,
    air: *Air,
    opt_mode: std.builtin.OptimizeMode,
    is_zest: bool,
    is_second_pass: bool,
) Allocator.Error!bool {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;

    const inst_count = air.instructions.len;
    if (inst_count == 0) return false;

    const repl = try gpa.alloc(Air.Inst.Ref, inst_count);
    defer gpa.free(repl);
    @memset(repl, .none);

    var dead = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer dead.deinit(gpa);

    var promotable = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer promotable.deinit(gpa);

    var field_promotable = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer field_promotable.deinit(gpa);

    const remaining_loads = try gpa.alloc(u32, inst_count);
    defer gpa.free(remaining_loads);
    @memset(remaining_loads, 0);

    var hoisted_set = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer hoisted_set.deinit(gpa);

    var flattened_blocks = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer flattened_blocks.deinit(gpa);

    var opt: ZestOpt = .{
        .pt = pt,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .strip_dbg_locals = (opt_mode == .fast or opt_mode == .small),
        .is_zest = is_zest,
        .repl = repl,
        .dead = dead,
        .promotable = promotable,
        .field_promotable = field_promotable,
        .const_alias_of = .empty,
        .slice_len_ptr_of = .empty,
        .zest_param_ptrs = .empty,
        .zest_param_alias_of = .empty,
        .field_ptr_of = .empty,
        .remaining_loads = remaining_loads,
        .modified_in_scope = .empty,
        .field_mods_in_scope = .empty,
        .hoisted_for_loop = .empty,
        .hoisted_set = hoisted_set,
        .flattened_blocks = flattened_blocks,
        .folded_branches = .empty,
        .prepend_before = .empty,
        .any_structural_change = false,
    };
    defer {
        air.instructions = opt.air_instructions.slice();
        var it1 = opt.modified_in_scope.valueIterator();
        while (it1.next()) |list| list.deinit(gpa);
        opt.modified_in_scope.deinit(gpa);

        var it_fm = opt.field_mods_in_scope.valueIterator();
        while (it_fm.next()) |fm| fm.deinit(gpa);
        opt.field_mods_in_scope.deinit(gpa);

        var it2 = opt.hoisted_for_loop.valueIterator();
        while (it2.next()) |list| list.deinit(gpa);
        opt.hoisted_for_loop.deinit(gpa);

        opt.const_alias_of.deinit(gpa);
        opt.slice_len_ptr_of.deinit(gpa);
        opt.zest_param_ptrs.deinit(gpa);
        opt.zest_param_alias_of.deinit(gpa);
        opt.field_ptr_of.deinit(gpa);
        opt.folded_branches.deinit(gpa);
        var it_prep = opt.prepend_before.valueIterator();
        while (it_prep.next()) |list| list.deinit(gpa);
        opt.prepend_before.deinit(gpa);
    }

    // Step 1: Identify candidate non-escaped `.alloc`s, local struct `.alloc`s,
    // and (when `is_zest`) `noalias` pointer parameters.
    try opt.findPromotableAllocs();

    // Step 2: Compute which promotable `.alloc`s and tracked pointer fields are
    // modified inside each structured scope (`.block`, `.dbg_inline_block`, `.loop`, `.loop_switch_br`).
    {
        var root_mods: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer root_mods.deinit(gpa);
        var root_field_mods: ScopeFieldMods = .{};
        defer root_field_mods.deinit(gpa);
        try opt.collectScopeMods(air.getMainBody(), &root_mods, &root_field_mods);
    }

    // Step 3: Forward dataflow pass:
    //   - rewrite operands via `repl`
    //   - store-to-load forwarding & load-to-load CSE for promotable `.alloc`s
    //   - store-to-load forwarding & load-to-load CSE for Zest `noalias` ptr params
    //     and non-escaped local struct `.alloc` fields
    //   - intra-block dead-store elimination for promotable `.alloc`s & local struct fields
    //   - algebraic identities & trivial constant folding
    //   - strip `dbg_empty_stmt` / `dbg_var_*` in `.fast`/`.small`
    {
        var known: KnownMap = .empty;
        defer known.deinit(gpa);
        var last_store: LastStoreMap = .empty;
        defer last_store.deinit(gpa);
        var field_known: FieldKnownMap = .empty;
        defer field_known.deinit(gpa);
        var field_last_store: FieldLastStoreMap = .empty;
        defer field_last_store.deinit(gpa);
        try opt.forwardBody(air.getMainBody(), &known, &last_store, &field_known, &field_last_store);
    }

    // Step 4: Write-only `.alloc` elimination:
    // Any promotable `.alloc` with 0 remaining live loads has all its stores
    // (and `dbg_var_ptr`s and the `.alloc` itself) eliminated!
    var eliminated_any_alloc = false;
    opt.eliminateWriteOnlyAllocs(air.getMainBody(), &eliminated_any_alloc);

    // Step 4b: Lower slice `.load`s that are only used for element indexing (`slice_elem_val` /
    // `slice_elem_ptr`) into `ptr_slice_ptr_ptr` + `load([*]T)` + `ptr_elem_val`/`ptr_elem_ptr`,
    // eliminating 16-byte `vmovdqu` slice loads and stack spills on every `self.slice[i]` access!
    try opt.lowerSliceLoads();

    // Step 4c: Lower 128-bit integer right-shifts by constant 64..127 (and fuse `trunc(u64/i64, x >> k)`)
    // to straight-line 64-bit `[2]u64`/`[2]i64` bitcast/extract operations, eliminating slow multi-word
    // `shrd` shift loops (e.g. in `Wyhash.hash`).
    try opt.lowerU128Ops();

    // Step 5: Top-down Loop-Invariant Code Motion (LICM) for pure, always-safe ops.
    if (!is_second_pass) {
        try opt.licmBody(air.getMainBody());
    }

    // Step 6: Compact all bodies in `air.extra` (removing dead & hoisted instructions,
    // and inserting hoisted instructions right before their `.loop`).
    if (opt.any_structural_change) {
        try opt.compactMainBody();
    }

    return eliminated_any_alloc or opt.folded_branches.count() > 0;
}

const KnownMap = std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Ref);
const LastStoreMap = std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index);

const FieldKey = struct {
    base: Air.Inst.Index,
    /// `null` means whole object (`*T`); non-null means `struct_field_ptr*` field index.
    field: ?u32,
    /// `null` means the field (or whole object) itself; non-null means a constant element index
    /// into an array field via `ptr_elem_ptr` / `ptr_elem_val` (e.g. `MultiArrayList.Slice.ptrs[0]`).
    elem: ?u32 = null,
};
const FieldKnownMap = std.AutoHashMapUnmanaged(FieldKey, Air.Inst.Ref);
const FieldLastStoreMap = std.AutoHashMapUnmanaged(FieldKey, Air.Inst.Index);

const ScopeFieldMods = struct {
    keys: std.ArrayListUnmanaged(FieldKey) = .empty,
    has_unknown_write: bool = false,

    fn deinit(self: *ScopeFieldMods, gpa: Allocator) void {
        self.keys.deinit(gpa);
    }
};

const TrackedField = struct {
    key: FieldKey,
    is_local_alloc: bool,
    is_const: bool,
};

fn resolve(opt: *const ZestOpt, ref: Air.Inst.Ref) Air.Inst.Ref {
    var cur = ref;
    var depth: u32 = 0;
    while (depth < 64) : (depth += 1) {
        const idx = cur.toIndexAllowNone() orelse return cur;
        const next = opt.repl[@backingInt(idx)];
        if (next == .none) return cur;
        cur = next;
    }
    return cur;
}

// ============================================================================
// Step 1: Escape Analysis for `.alloc`
// ============================================================================

fn findPromotableAllocs(opt: *ZestOpt) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    // Initially mark every non-volatile `.alloc` with non-zero-bit child as promotable,
    // and every non-packed struct `.alloc` as `field_promotable`.
    // When `is_zest`, also record all single-item non-volatile pointer `.arg` parameters.
    for (tags, 0..) |tag, i| {
        if (tag == .alloc) {
            const ptr_ty = datas[i].ty;
            if (ptr_ty.zigTypeTag(zcu) == .pointer and
                ptr_ty.ptrSize(zcu) == .one and
                !ptr_ty.isVolatilePtr(zcu))
            {
                const child_ty = ptr_ty.childType(zcu);
                if (child_ty.hasRuntimeBits(zcu)) {
                    opt.promotable.set(i);
                    if (child_ty.zigTypeTag(zcu) == .@"struct" and
                        child_ty.containerLayout(zcu) != .@"packed")
                    {
                        opt.field_promotable.set(i);
                    }
                }
            }
        } else if (tag == .arg and opt.is_zest) {
            const ptr_ty = datas[i].arg.ty;
            if (ptr_ty.zigTypeTag(zcu) == .pointer and
                ptr_ty.ptrSize(zcu) == .one and
                !ptr_ty.isVolatilePtr(zcu) and
                ptr_ty.childType(zcu).hasRuntimeBits(zcu))
            {
                try opt.zest_param_ptrs.put(
                    opt.gpa,
                    @fromBackingInt(@as(u32, @intCast(i))),
                    ptr_ty.isConstPtr(zcu),
                );
            }
        }
    }

    // Walk all reachable instructions and clear `promotable` / `field_promotable` on any `.alloc`
    // used in any escaping way, while recording read-only `ptr_cast` aliases, `ptr_slice_len_ptr`,
    // and `struct_field_ptr*` derived pointers.
    try opt.scanEscapesBody(opt.air.getMainBody());
}

fn markEscaped(opt: *ZestOpt, ref: Air.Inst.Ref) void {
    const idx = ref.toIndexAllowNone() orelse return;
    opt.promotable.unset(@backingInt(idx));
    opt.field_promotable.unset(@backingInt(idx));
    if (opt.const_alias_of.get(idx)) |alloc_idx| {
        opt.promotable.unset(@backingInt(alloc_idx));
        opt.field_promotable.unset(@backingInt(alloc_idx));
    }
    if (opt.slice_len_ptr_of.get(idx)) |alloc_idx| {
        opt.promotable.unset(@backingInt(alloc_idx));
        opt.field_promotable.unset(@backingInt(alloc_idx));
    }
    if (opt.field_ptr_of.get(idx)) |fk| {
        opt.promotable.unset(@backingInt(fk.base));
        opt.field_promotable.unset(@backingInt(fk.base));
    }
}

fn scanEscapesBody(opt: *ZestOpt, body: []const Air.Inst.Index) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        const tag = tags[@backingInt(inst)];
        switch (tag) {
            .store, .store_safe => {
                // `lhs` is the pointer target (non-escaping only for direct `.alloc` or `field_ptr_of`);
                // `rhs` is the value stored (escapes!).
                const bin = datas[@backingInt(inst)].bin_op;
                opt.markEscaped(bin.rhs);
                if (bin.lhs.toIndexAllowNone()) |lhs_idx| {
                    if (opt.const_alias_of.get(lhs_idx)) |alloc_idx| {
                        opt.promotable.unset(@backingInt(alloc_idx));
                        opt.field_promotable.unset(@backingInt(alloc_idx));
                    }
                    if (opt.slice_len_ptr_of.get(lhs_idx)) |alloc_idx| {
                        opt.promotable.unset(@backingInt(alloc_idx));
                        opt.field_promotable.unset(@backingInt(alloc_idx));
                    }
                }
                // Note: in `.safe` mode, don't promote allocs touched by `store_safe`
                // so safety undefined-byte writes are preserved.
                if (tag == .store_safe and !opt.strip_dbg_locals) {
                    opt.markEscaped(bin.lhs);
                }
            },
            .load => {
                // `operand` is the pointer being loaded (non-escaping).
            },
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .struct_field_ptr,
            => {
                const base_ref: Air.Inst.Ref, const field_idx: u32, const res_ty: Type = switch (tag) {
                    .struct_field_ptr_index_0 => .{ datas[@backingInt(inst)].ty_op.operand, 0, datas[@backingInt(inst)].ty_op.ty },
                    .struct_field_ptr_index_1 => .{ datas[@backingInt(inst)].ty_op.operand, 1, datas[@backingInt(inst)].ty_op.ty },
                    .struct_field_ptr_index_2 => .{ datas[@backingInt(inst)].ty_op.operand, 2, datas[@backingInt(inst)].ty_op.ty },
                    .struct_field_ptr_index_3 => .{ datas[@backingInt(inst)].ty_op.operand, 3, datas[@backingInt(inst)].ty_op.ty },
                    .struct_field_ptr => blk: {
                        const ty_pl = datas[@backingInt(inst)].ty_pl;
                        const extra = opt.air.extraData(Air.StructField, ty_pl.payload).data;
                        break :blk .{ extra.struct_operand, extra.field_index, ty_pl.ty };
                    },
                    else => unreachable,
                };
                if (base_ref.toIndexAllowNone()) |op_idx| {
                    // Taking a field pointer disables whole-alloc `promotable`,
                    // while keeping `field_promotable` (for local structs) or Zest `.arg` tracking!
                    opt.promotable.unset(@backingInt(op_idx));
                    if (opt.const_alias_of.get(op_idx)) |a| opt.promotable.unset(@backingInt(a));

                    if (res_ty.zigTypeTag(zcu) == .pointer and
                        res_ty.ptrSize(zcu) == .one and
                        !res_ty.isVolatilePtr(zcu) and
                        res_ty.childType(zcu).hasRuntimeBits(zcu))
                    {
                        const tracked_base: ?Air.Inst.Index = blk: {
                            if (opt.field_promotable.isSet(@backingInt(op_idx))) break :blk op_idx;
                            if (opt.const_alias_of.get(op_idx)) |a| {
                                if (opt.field_promotable.isSet(@backingInt(a))) break :blk a;
                            }
                            if (opt.zest_param_ptrs.contains(op_idx)) {
                                const pt_child = datas[@backingInt(op_idx)].arg.ty.childType(zcu);
                                if (pt_child.zigTypeTag(zcu) == .@"struct" and pt_child.containerLayout(zcu) != .@"packed") {
                                    break :blk op_idx;
                                }
                            }
                            if (opt.zest_param_alias_of.get(op_idx)) |a| {
                                const pt_child = datas[@backingInt(a)].arg.ty.childType(zcu);
                                if (pt_child.zigTypeTag(zcu) == .@"struct" and pt_child.containerLayout(zcu) != .@"packed") {
                                    break :blk a;
                                }
                            }
                            break :blk null;
                        };
                        if (tracked_base) |base_idx| {
                            try opt.field_ptr_of.put(opt.gpa, inst, .{ .base = base_idx, .field = field_idx });
                            continue;
                        }
                    }
                }
                opt.markEscaped(base_ref);
            },
            .ptr_elem_ptr => {
                const ty_pl = datas[@backingInt(inst)].ty_pl;
                const extra = opt.air.extraData(Air.Bin, ty_pl.payload).data;
                if (extra.lhs.toIndexAllowNone()) |op_idx| {
                    if (opt.field_ptr_of.get(op_idx)) |fk| {
                        if (fk.field != null and fk.elem == null) {
                            if (getConstU64(zcu, extra.rhs)) |elem_idx| {
                                if (elem_idx <= std.math.maxInt(u32) and
                                    ty_pl.ty.zigTypeTag(zcu) == .pointer and
                                    ty_pl.ty.ptrSize(zcu) == .one and
                                    !ty_pl.ty.isVolatilePtr(zcu) and
                                    ty_pl.ty.childType(zcu).hasRuntimeBits(zcu))
                                {
                                    try opt.field_ptr_of.put(opt.gpa, inst, .{
                                        .base = fk.base,
                                        .field = fk.field,
                                        .elem = @intCast(elem_idx),
                                    });
                                    continue;
                                }
                            }
                        }
                    }
                }
                opt.markEscaped(extra.lhs);
                opt.markEscaped(extra.rhs);
            },
            .ptr_elem_val => {
                const bin = datas[@backingInt(inst)].bin_op;
                if (bin.lhs.toIndexAllowNone()) |op_idx| {
                    if (opt.field_ptr_of.get(op_idx)) |fk| {
                        if (fk.field != null and fk.elem == null) {
                            opt.markEscaped(bin.rhs);
                            continue;
                        }
                    }
                }
                opt.markEscaped(bin.lhs);
                opt.markEscaped(bin.rhs);
            },
            .ptr_cast => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    const base_alloc: ?Air.Inst.Index = if (opt.promotable.isSet(@backingInt(op_idx)) or opt.field_promotable.isSet(@backingInt(op_idx)))
                        op_idx
                    else
                        opt.const_alias_of.get(op_idx);
                    if (base_alloc) |alloc_idx| {
                        const alloc_ptr_ty = datas[@backingInt(alloc_idx)].ty;
                        if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                            ty_op.ty.ptrSize(zcu) == .one and
                            ty_op.ty.isConstPtr(zcu) and
                            !ty_op.ty.isVolatilePtr(zcu) and
                            ty_op.ty.childType(zcu).toIntern() == alloc_ptr_ty.childType(zcu).toIntern())
                        {
                            try opt.const_alias_of.put(opt.gpa, inst, alloc_idx);
                            continue;
                        }
                    }
                    const base_param: ?Air.Inst.Index = if (opt.zest_param_ptrs.contains(op_idx))
                        op_idx
                    else
                        opt.zest_param_alias_of.get(op_idx);
                    if (base_param) |param_idx| {
                        const param_ptr_ty = datas[@backingInt(param_idx)].arg.ty;
                        if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                            ty_op.ty.ptrSize(zcu) == .one and
                            ty_op.ty.isConstPtr(zcu) and
                            !ty_op.ty.isVolatilePtr(zcu) and
                            ty_op.ty.childType(zcu).toIntern() == param_ptr_ty.childType(zcu).toIntern())
                        {
                            try opt.zest_param_alias_of.put(opt.gpa, inst, param_idx);
                            continue;
                        }
                    }
                    if (opt.field_ptr_of.get(op_idx)) |fk| {
                        const src_ptr_ty = opt.air.typeOfIndex(op_idx, &zcu.intern_pool);
                        if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                            ty_op.ty.ptrSize(zcu) == .one and
                            ty_op.ty.isConstPtr(zcu) and
                            !ty_op.ty.isVolatilePtr(zcu) and
                            ty_op.ty.childType(zcu).toIntern() == src_ptr_ty.childType(zcu).toIntern())
                        {
                            try opt.field_ptr_of.put(opt.gpa, inst, fk);
                            continue;
                        }
                    }
                }
                opt.markEscaped(ty_op.operand);
            },
            .ptr_slice_len_ptr => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    const base_alloc: ?Air.Inst.Index = if (opt.promotable.isSet(@backingInt(op_idx)))
                        op_idx
                    else
                        opt.const_alias_of.get(op_idx);
                    if (base_alloc) |alloc_idx| {
                        if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                            ty_op.ty.ptrSize(zcu) == .one and
                            ty_op.ty.isConstPtr(zcu) and
                            !ty_op.ty.isVolatilePtr(zcu))
                        {
                            try opt.slice_len_ptr_of.put(opt.gpa, inst, alloc_idx);
                            continue;
                        }
                    }
                }
                opt.markEscaped(ty_op.operand);
            },
            .dbg_var_ptr => {
                if (!opt.strip_dbg_locals) {
                    opt.markEscaped(datas[@backingInt(inst)].pl_op.operand);
                }
            },
            .block => try opt.scanEscapesBody(opt.air.unwrapBlock(inst).body),
            .dbg_inline_block => try opt.scanEscapesBody(opt.air.unwrapDbgBlock(inst).body),
            .loop => try opt.scanEscapesBody(opt.air.unwrapBlock(inst).body),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                opt.markEscaped(cb.condition);
                try opt.scanEscapesBody(cb.then_body);
                try opt.scanEscapesBody(cb.else_body);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                opt.markEscaped(sw.operand);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    try opt.scanEscapesBody(case.body);
                }
                const eb = it.elseBody();
                if (eb.len > 0) try opt.scanEscapesBody(eb);
            },
            .@"try", .try_cold => {
                const tr = opt.air.unwrapTry(inst);
                opt.markEscaped(tr.error_union);
                try opt.scanEscapesBody(tr.else_body);
            },
            .try_ptr, .try_ptr_cold => {
                const tr = opt.air.unwrapTryPtr(inst);
                opt.markEscaped(tr.error_union_ptr);
                try opt.scanEscapesBody(tr.else_body);
            },
            else => {
                // Any other instruction referencing an `.alloc` (or alias) escapes it.
                opt.forEachOperand(inst, markEscapedCallback);
            },
        }
    }
}

fn markEscapedCallback(opt: *ZestOpt, ref_ptr: *Air.Inst.Ref) void {
    opt.markEscaped(ref_ptr.*);
}

// ============================================================================
// Step 2: Collect `.alloc`s modified inside each structured scope
// ============================================================================

fn addUnique(gpa: Allocator, list: *std.ArrayListUnmanaged(Air.Inst.Index), item: Air.Inst.Index) Allocator.Error!void {
    for (list.items) |existing| {
        if (existing == item) return;
    }
    try list.append(gpa, item);
}

fn resolveTrackedField(opt: *const ZestOpt, ref: Air.Inst.Ref) ?TrackedField {
    const idx = ref.toIndexAllowNone() orelse return null;
    if (opt.field_ptr_of.get(idx)) |fk| {
        if (opt.field_promotable.isSet(@backingInt(fk.base)) and !opt.promotable.isSet(@backingInt(fk.base))) {
            return .{ .key = fk, .is_local_alloc = true, .is_const = false };
        }
        if (opt.zest_param_ptrs.get(fk.base)) |is_const| {
            return .{ .key = fk, .is_local_alloc = false, .is_const = is_const };
        }
        return null;
    }
    if (opt.field_promotable.isSet(@backingInt(idx)) and !opt.promotable.isSet(@backingInt(idx))) {
        return .{ .key = .{ .base = idx, .field = null }, .is_local_alloc = true, .is_const = false };
    }
    if (opt.const_alias_of.get(idx)) |alloc_idx| {
        if (opt.field_promotable.isSet(@backingInt(alloc_idx)) and !opt.promotable.isSet(@backingInt(alloc_idx))) {
            return .{ .key = .{ .base = alloc_idx, .field = null }, .is_local_alloc = true, .is_const = false };
        }
    }
    if (opt.zest_param_ptrs.get(idx)) |is_const| {
        return .{ .key = .{ .base = idx, .field = null }, .is_local_alloc = false, .is_const = is_const };
    }
    if (opt.zest_param_alias_of.get(idx)) |param_idx| {
        if (opt.zest_param_ptrs.get(param_idx)) |is_const| {
            return .{ .key = .{ .base = param_idx, .field = null }, .is_local_alloc = false, .is_const = is_const };
        }
    }
    return null;
}

fn addUniqueFieldKey(gpa: Allocator, list: *std.ArrayListUnmanaged(FieldKey), item: FieldKey) Allocator.Error!void {
    for (list.items) |existing| {
        if (existing.base == item.base and existing.field == item.field and existing.elem == item.elem) return;
    }
    try list.append(gpa, item);
}

fn collectScopeMods(
    opt: *ZestOpt,
    body: []const Air.Inst.Index,
    out_mods: *std.ArrayListUnmanaged(Air.Inst.Index),
    out_field_mods: *ScopeFieldMods,
) Allocator.Error!void {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .store, .store_safe => {
                const lhs = datas[@backingInt(inst)].bin_op.lhs;
                if (lhs.toIndexAllowNone()) |alloc_idx| {
                    if (opt.promotable.isSet(@backingInt(alloc_idx))) {
                        try addUnique(opt.gpa, out_mods, alloc_idx);
                        continue;
                    }
                }
                if (opt.resolveTrackedField(lhs)) |tf| {
                    try addUniqueFieldKey(opt.gpa, &out_field_mods.keys, tf.key);
                } else {
                    out_field_mods.has_unknown_write = true;
                }
            },
            .call,
            .call_always_tail,
            .call_never_tail,
            .call_never_inline,
            .memcpy,
            .memmove,
            .memset,
            .memset_safe,
            .set_union_tag,
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .atomic_rmw,
            .cmpxchg_strong,
            .cmpxchg_weak,
            .assembly,
            .legalize_compiler_rt_call,
            => {
                out_field_mods.has_unknown_write = true;
            },
            .block, .loop => {
                var child_mods: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer child_mods.deinit(opt.gpa);
                var child_fmods: ScopeFieldMods = .{};
                errdefer child_fmods.deinit(opt.gpa);
                try opt.collectScopeMods(opt.air.unwrapBlock(inst).body, &child_mods, &child_fmods);
                for (child_mods.items) |m| try addUnique(opt.gpa, out_mods, m);
                for (child_fmods.keys.items) |fk| try addUniqueFieldKey(opt.gpa, &out_field_mods.keys, fk);
                if (child_fmods.has_unknown_write) out_field_mods.has_unknown_write = true;
                try opt.modified_in_scope.put(opt.gpa, inst, child_mods);
                try opt.field_mods_in_scope.put(opt.gpa, inst, child_fmods);
            },
            .dbg_inline_block => {
                var child_mods: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer child_mods.deinit(opt.gpa);
                var child_fmods: ScopeFieldMods = .{};
                errdefer child_fmods.deinit(opt.gpa);
                try opt.collectScopeMods(opt.air.unwrapDbgBlock(inst).body, &child_mods, &child_fmods);
                for (child_mods.items) |m| try addUnique(opt.gpa, out_mods, m);
                for (child_fmods.keys.items) |fk| try addUniqueFieldKey(opt.gpa, &out_field_mods.keys, fk);
                if (child_fmods.has_unknown_write) out_field_mods.has_unknown_write = true;
                try opt.modified_in_scope.put(opt.gpa, inst, child_mods);
                try opt.field_mods_in_scope.put(opt.gpa, inst, child_fmods);
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                try opt.collectScopeMods(cb.then_body, out_mods, out_field_mods);
                try opt.collectScopeMods(cb.else_body, out_mods, out_field_mods);
            },
            .switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    try opt.collectScopeMods(case.body, out_mods, out_field_mods);
                }
                const eb = it.elseBody();
                if (eb.len > 0) try opt.collectScopeMods(eb, out_mods, out_field_mods);
            },
            .loop_switch_br => {
                var child_mods: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer child_mods.deinit(opt.gpa);
                var child_fmods: ScopeFieldMods = .{};
                errdefer child_fmods.deinit(opt.gpa);
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    try opt.collectScopeMods(case.body, &child_mods, &child_fmods);
                }
                const eb = it.elseBody();
                if (eb.len > 0) try opt.collectScopeMods(eb, &child_mods, &child_fmods);
                for (child_mods.items) |m| try addUnique(opt.gpa, out_mods, m);
                for (child_fmods.keys.items) |fk| try addUniqueFieldKey(opt.gpa, &out_field_mods.keys, fk);
                if (child_fmods.has_unknown_write) out_field_mods.has_unknown_write = true;
                try opt.modified_in_scope.put(opt.gpa, inst, child_mods);
                try opt.field_mods_in_scope.put(opt.gpa, inst, child_fmods);
            },
            .@"try", .try_cold => {
                try opt.collectScopeMods(opt.air.unwrapTry(inst).else_body, out_mods, out_field_mods);
            },
            .try_ptr, .try_ptr_cold => {
                try opt.collectScopeMods(opt.air.unwrapTryPtr(inst).else_body, out_mods, out_field_mods);
            },
            else => {},
        }
    }
}

// ============================================================================
// Step 3: Forward Dataflow Pass (mem2reg / forwarding / CSE / DSE / algebra)
// ============================================================================

fn rewriteOperandCallback(opt: *ZestOpt, ref_ptr: *Air.Inst.Ref) void {
    const resolved = opt.resolve(ref_ptr.*);
    if (resolved != ref_ptr.*) {
        ref_ptr.* = resolved;
    }
}

fn markDead(opt: *ZestOpt, inst: Air.Inst.Index) void {
    if (!opt.dead.isSet(@backingInt(inst))) {
        opt.dead.set(@backingInt(inst));
        opt.any_structural_change = true;
    }
}

fn removeBaseFromFieldMap(
    gpa: Allocator,
    map: anytype,
    base: Air.Inst.Index,
) Allocator.Error!void {
    if (map.count() == 0) return;
    var to_remove: std.ArrayListUnmanaged(FieldKey) = .empty;
    defer to_remove.deinit(gpa);
    var it = map.keyIterator();
    while (it.next()) |k| {
        if (k.base == base) try to_remove.append(gpa, k.*);
    }
    for (to_remove.items) |k| _ = map.remove(k);
}

fn invalidateNonConstZestParams(opt: *const ZestOpt, field_known: *FieldKnownMap) Allocator.Error!void {
    if (field_known.count() == 0 or opt.zest_param_ptrs.count() == 0) return;
    var to_remove: std.ArrayListUnmanaged(FieldKey) = .empty;
    defer to_remove.deinit(opt.gpa);
    var it = field_known.keyIterator();
    while (it.next()) |k| {
        if (opt.zest_param_ptrs.get(k.base)) |is_const| {
            if (!is_const) try to_remove.append(opt.gpa, k.*);
        }
    }
    for (to_remove.items) |k| _ = field_known.remove(k);
}

fn removeFieldFromFieldMap(
    gpa: Allocator,
    map: anytype,
    base: Air.Inst.Index,
    field: u32,
) Allocator.Error!void {
    if (map.count() == 0) return;
    var to_remove: std.ArrayListUnmanaged(FieldKey) = .empty;
    defer to_remove.deinit(gpa);
    var it = map.keyIterator();
    while (it.next()) |k| {
        if (k.base == base and k.field == field) try to_remove.append(gpa, k.*);
    }
    for (to_remove.items) |k| _ = map.remove(k);
}

fn applyScopeFieldMods(
    opt: *const ZestOpt,
    scope_inst: Air.Inst.Index,
    field_known: *FieldKnownMap,
) Allocator.Error!void {
    const fmods = opt.field_mods_in_scope.get(scope_inst) orelse return;
    if (fmods.has_unknown_write) {
        try opt.invalidateNonConstZestParams(field_known);
    }
    for (fmods.keys.items) |fk| {
        if (fk.field == null) {
            try removeBaseFromFieldMap(opt.gpa, field_known, fk.base);
        } else if (fk.elem == null) {
            try removeFieldFromFieldMap(opt.gpa, field_known, fk.base, fk.field.?);
            _ = field_known.remove(.{ .base = fk.base, .field = null });
        } else {
            _ = field_known.remove(fk);
            _ = field_known.remove(.{ .base = fk.base, .field = fk.field, .elem = null });
            _ = field_known.remove(.{ .base = fk.base, .field = null });
        }
    }
}

fn populateStructFieldsFromStore(
    opt: *const ZestOpt,
    base: Air.Inst.Index,
    rhs: Air.Inst.Ref,
    field_known: *FieldKnownMap,
) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;

    if (rhs.toInterned()) |val_ip| {
        const key = ip.indexToKey(val_ip);
        if (key == .aggregate and ip.indexToKey(key.aggregate.ty) == .struct_type) {
            const struct_ty = Type.fromInterned(key.aggregate.ty);
            if (struct_ty.containerLayout(zcu) == .@"packed") return;
            switch (key.aggregate.storage) {
                .elems => |elems| {
                    for (elems, 0..) |elem_ip, fi| {
                        if (ip.isUndef(elem_ip)) continue;
                        try field_known.put(opt.gpa, .{ .base = base, .field = @intCast(fi) }, Air.internedToRef(elem_ip));
                    }
                },
                .repeated_elem => |elem_ip| {
                    if (ip.isUndef(elem_ip)) return;
                    const count = struct_ty.structFieldCount(zcu);
                    for (0..count) |fi| {
                        try field_known.put(opt.gpa, .{ .base = base, .field = @intCast(fi) }, Air.internedToRef(elem_ip));
                    }
                },
                .bytes => {},
            }
        }
    } else if (rhs.toIndexAllowNone()) |rhs_idx| {
        if (opt.air.instructions.items(.tag)[@backingInt(rhs_idx)] == .aggregate_init) {
            const ty_pl = opt.air.instructions.items(.data)[@backingInt(rhs_idx)].ty_pl;
            if (ty_pl.ty.zigTypeTag(zcu) == .@"struct" and ty_pl.ty.containerLayout(zcu) != .@"packed") {
                const len = ty_pl.ty.structFieldCount(zcu);
                const elems: []const Air.Inst.Ref = @ptrCast(opt.air.extra.items[ty_pl.payload..][0..len]);
                for (elems, 0..) |elem_ref, fi| {
                    if (elem_ref == .none) continue;
                    try field_known.put(opt.gpa, .{ .base = base, .field = @intCast(fi) }, elem_ref);
                }
            }
        }
    }
}

fn forwardBody(
    opt: *ZestOpt,
    body: []const Air.Inst.Index,
    known: *KnownMap,
    last_store: *LastStoreMap,
    field_known: *FieldKnownMap,
    field_last_store: *FieldLastStoreMap,
) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        const tag = tags[@backingInt(inst)];

        // First, rewrite all operands of `inst` through `repl`.
        opt.forEachOperand(inst, rewriteOperandCallback);

        switch (tag) {
            .dbg_empty_stmt => {
                if (opt.strip_dbg_locals) {
                    opt.markDead(inst);
                }
            },
            .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {
                if (opt.strip_dbg_locals) {
                    opt.markDead(inst);
                }
            },
            .store, .store_safe => {
                const bin = datas[@backingInt(inst)].bin_op;
                if (bin.lhs.toIndexAllowNone()) |alloc_idx| {
                    if (opt.promotable.isSet(@backingInt(alloc_idx))) {
                        // Intra-block Dead-Store Elimination: if we previously stored
                        // to this same non-escaped alloc in this straight-line segment
                        // with no intervening control flow, the previous store is dead!
                        if (last_store.get(alloc_idx)) |prev_store| {
                            opt.markDead(prev_store);
                        }
                        try known.put(opt.gpa, alloc_idx, bin.rhs);
                        try last_store.put(opt.gpa, alloc_idx, inst);
                        continue;
                    }
                }
                if (opt.resolveTrackedField(bin.lhs)) |tf| {
                    if (tf.key.field == null) {
                        // Whole-object store: invalidate all cached fields of `base`,
                        // record whole-object value, and decompose constant/init struct fields.
                        try removeBaseFromFieldMap(opt.gpa, field_known, tf.key.base);
                        if (tf.is_local_alloc) {
                            try removeBaseFromFieldMap(opt.gpa, field_last_store, tf.key.base);
                        }
                        try field_known.put(opt.gpa, tf.key, bin.rhs);
                        try opt.populateStructFieldsFromStore(tf.key.base, bin.rhs, field_known);
                    } else if (tf.key.elem == null) {
                        // Whole-field store: invalidate whole-object cache and any element sub-keys of this field.
                        _ = field_known.remove(.{ .base = tf.key.base, .field = null });
                        try removeFieldFromFieldMap(opt.gpa, field_known, tf.key.base, tf.key.field.?);
                        if (tf.is_local_alloc) {
                            _ = field_last_store.remove(.{ .base = tf.key.base, .field = null });
                            if (field_last_store.get(tf.key)) |prev_store| {
                                opt.markDead(prev_store);
                            }
                            try removeFieldFromFieldMap(opt.gpa, field_last_store, tf.key.base, tf.key.field.?);
                            try field_last_store.put(opt.gpa, tf.key, inst);
                        }
                        try field_known.put(opt.gpa, tf.key, bin.rhs);
                    } else {
                        // Specific array-element store inside a field: invalidate whole-object and whole-field caches.
                        _ = field_known.remove(.{ .base = tf.key.base, .field = null });
                        _ = field_known.remove(.{ .base = tf.key.base, .field = tf.key.field, .elem = null });
                        if (tf.is_local_alloc) {
                            _ = field_last_store.remove(.{ .base = tf.key.base, .field = null });
                            _ = field_last_store.remove(.{ .base = tf.key.base, .field = tf.key.field, .elem = null });
                            if (field_last_store.get(tf.key)) |prev_store| {
                                opt.markDead(prev_store);
                            }
                            try field_last_store.put(opt.gpa, tf.key, inst);
                        }
                        try field_known.put(opt.gpa, tf.key, bin.rhs);
                    }
                } else {
                    // Store to an unknown pointer: conservatively invalidate mutable Zest `.arg` caches.
                    // (`*const T` Zest params and non-escaped local struct `.alloc`s remain valid!)
                    try opt.invalidateNonConstZestParams(field_known);
                }
            },
            .load => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    // Case A: direct load from promotable `.alloc` or its read-only `ptr_cast(*const T, alloc)`.
                    const direct_alloc: ?Air.Inst.Index = if (opt.promotable.isSet(@backingInt(op_idx)))
                        op_idx
                    else if (opt.const_alias_of.get(op_idx)) |a|
                        (if (opt.promotable.isSet(@backingInt(a))) a else null)
                    else
                        null;

                    if (direct_alloc) |alloc_idx| {
                        if (known.get(alloc_idx)) |val| {
                            // Verify exact type match before forwarding.
                            if (opt.air.typeOf(val, ip).toIntern() == ty_op.ty.toIntern()) {
                                opt.repl[@backingInt(inst)] = val;
                                opt.markDead(inst);
                                continue;
                            }
                        }
                        // Load-to-load CSE: remember this loaded value for subsequent loads
                        // in the same block!
                        try known.put(opt.gpa, alloc_idx, inst.toRef());
                        opt.remaining_loads[@backingInt(alloc_idx)] += 1;
                        // This load reads from `alloc_idx`, so the preceding store is live
                        // and must NOT be dead-store eliminated by a later store or `ret`.
                        _ = last_store.remove(alloc_idx);
                        continue;
                    }

                    // Case B: load from `ptr_slice_len_ptr` of a promotable slice `.alloc`!
                    if (opt.slice_len_ptr_of.get(op_idx)) |alloc_idx| {
                        if (opt.promotable.isSet(@backingInt(alloc_idx))) {
                            if (known.get(alloc_idx)) |val| {
                                if (val.toIndexAllowNone()) |val_idx| {
                                    if (tags[@backingInt(val_idx)] == .slice) {
                                        const extra = opt.air.extraData(Air.Bin, datas[@backingInt(val_idx)].ty_pl.payload).data;
                                        if (opt.air.typeOf(extra.rhs, ip).toIntern() == ty_op.ty.toIntern()) {
                                            opt.repl[@backingInt(inst)] = extra.rhs;
                                            opt.markDead(inst);
                                            continue;
                                        }
                                    }
                                }
                            }
                            opt.remaining_loads[@backingInt(alloc_idx)] += 1;
                            // This load reads the slice length from `alloc_idx`, so the preceding
                            // store is live and must NOT be dead-store eliminated by a later store or `ret`.
                            _ = last_store.remove(alloc_idx);
                            continue;
                        }
                    }

                    // Case C: load from Zest `noalias` ptr param or non-escaped local struct `.alloc` (whole or field).
                    if (opt.resolveTrackedField(ty_op.operand)) |tf| {
                        if (field_known.get(tf.key)) |val| {
                            if (opt.air.typeOf(val, ip).toIntern() == ty_op.ty.toIntern()) {
                                opt.repl[@backingInt(inst)] = val;
                                opt.markDead(inst);
                                continue;
                            }
                        }
                        // Load-to-load CSE: cache this loaded value.
                        try field_known.put(opt.gpa, tf.key, inst.toRef());
                        if (tf.is_local_alloc) {
                            opt.remaining_loads[@backingInt(tf.key.base)] += 1;
                            if (tf.key.field == null) {
                                try removeBaseFromFieldMap(opt.gpa, field_last_store, tf.key.base);
                            } else if (tf.key.elem == null) {
                                try removeFieldFromFieldMap(opt.gpa, field_last_store, tf.key.base, tf.key.field.?);
                                _ = field_last_store.remove(.{ .base = tf.key.base, .field = null });
                            } else {
                                _ = field_last_store.remove(tf.key);
                                _ = field_last_store.remove(.{ .base = tf.key.base, .field = tf.key.field, .elem = null });
                                _ = field_last_store.remove(.{ .base = tf.key.base, .field = null });
                            }
                        }
                        continue;
                    }
                }
                // Case D: load from a constant array pointer (`load(ptr_elem_ptr(const_arr_ptr, const_idx))`).
                if (try opt.tryFoldAlgebraic(inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                }
            },
            .ptr_elem_val => {
                const bin = datas[@backingInt(inst)].bin_op;
                if (opt.resolveTrackedField(bin.lhs)) |tf| {
                    if (tf.key.field != null and tf.key.elem == null) {
                        if (getConstU64(zcu, bin.rhs)) |elem_idx| {
                            if (elem_idx <= std.math.maxInt(u32)) {
                                const elem_key: FieldKey = .{
                                    .base = tf.key.base,
                                    .field = tf.key.field,
                                    .elem = @intCast(elem_idx),
                                };
                                if (field_known.get(elem_key)) |val| {
                                    if (opt.air.typeOf(val, ip).toIntern() == opt.air.typeOfIndex(inst, ip).toIntern()) {
                                        opt.repl[@backingInt(inst)] = val;
                                        opt.markDead(inst);
                                        continue;
                                    }
                                }
                                try field_known.put(opt.gpa, elem_key, inst.toRef());
                                if (tf.is_local_alloc) {
                                    opt.remaining_loads[@backingInt(tf.key.base)] += 1;
                                    _ = field_last_store.remove(elem_key);
                                    _ = field_last_store.remove(.{ .base = tf.key.base, .field = tf.key.field, .elem = null });
                                    _ = field_last_store.remove(.{ .base = tf.key.base, .field = null });
                                }
                                continue;
                            }
                        }
                        // Dynamic index read on a tracked array field: keep alloc live and preserve stores to this field.
                        if (tf.is_local_alloc) {
                            opt.remaining_loads[@backingInt(tf.key.base)] += 1;
                            try removeFieldFromFieldMap(opt.gpa, field_last_store, tf.key.base, tf.key.field.?);
                            _ = field_last_store.remove(.{ .base = tf.key.base, .field = null });
                        }
                        continue;
                    }
                }
                if (try opt.tryFoldAlgebraic(inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                }
            },
            .call,
            .call_always_tail,
            .call_never_tail,
            .call_never_inline,
            .memcpy,
            .memmove,
            .memset,
            .memset_safe,
            .set_union_tag,
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .atomic_rmw,
            .cmpxchg_strong,
            .cmpxchg_weak,
            .assembly,
            .legalize_compiler_rt_call,
            => {
                try opt.invalidateNonConstZestParams(field_known);
            },
            .block => {
                const blk_body = opt.air.unwrapBlock(inst).body;
                if (opt.canFlattenSingleExitBlock(inst, blk_body)) {
                    const last = blk_body[blk_body.len - 1];
                    opt.flattened_blocks.set(@backingInt(inst));
                    opt.markDead(last);
                    try opt.forwardBody(blk_body[0 .. blk_body.len - 1], known, last_store, field_known, field_last_store);
                    // Rewrite the trailing `.br` operand through `repl` and bind `inst -> br_val`.
                    const br_val = opt.resolve(datas[@backingInt(last)].br.operand);
                    opt.repl[@backingInt(inst)] = br_val;
                    continue;
                }
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                var child_known = try known.clone(opt.gpa);
                defer child_known.deinit(opt.gpa);
                var child_last: LastStoreMap = .empty;
                defer child_last.deinit(opt.gpa);
                var child_fknown = try field_known.clone(opt.gpa);
                defer child_fknown.deinit(opt.gpa);
                var child_flast: FieldLastStoreMap = .empty;
                defer child_flast.deinit(opt.gpa);
                try opt.forwardBody(blk_body, &child_known, &child_last, &child_fknown, &child_flast);
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| _ = known.remove(m);
                }
                try opt.applyScopeFieldMods(inst, field_known);
            },
            .dbg_inline_block => {
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                var child_known = try known.clone(opt.gpa);
                defer child_known.deinit(opt.gpa);
                var child_last: LastStoreMap = .empty;
                defer child_last.deinit(opt.gpa);
                var child_fknown = try field_known.clone(opt.gpa);
                defer child_fknown.deinit(opt.gpa);
                var child_flast: FieldLastStoreMap = .empty;
                defer child_flast.deinit(opt.gpa);
                try opt.forwardBody(opt.air.unwrapDbgBlock(inst).body, &child_known, &child_last, &child_fknown, &child_flast);
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| _ = known.remove(m);
                }
                try opt.applyScopeFieldMods(inst, field_known);
            },
            .loop => {
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                // Invalidate any alloc or tracked field modified inside the loop before entering!
                // Loop-invariant allocs & fields (e.g. `kf.q`, `kf.r`) KEEP their known values!
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| _ = known.remove(m);
                }
                try opt.applyScopeFieldMods(inst, field_known);
                var child_known = try known.clone(opt.gpa);
                defer child_known.deinit(opt.gpa);
                var child_last: LastStoreMap = .empty;
                defer child_last.deinit(opt.gpa);
                var child_fknown = try field_known.clone(opt.gpa);
                defer child_fknown.deinit(opt.gpa);
                var child_flast: FieldLastStoreMap = .empty;
                defer child_flast.deinit(opt.gpa);
                try opt.forwardBody(opt.air.unwrapBlock(inst).body, &child_known, &child_last, &child_fknown, &child_flast);
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                if (cb.condition == .bool_true or cb.condition == .bool_false) {
                    const take_then = (cb.condition == .bool_true);
                    const taken_body = if (take_then) cb.then_body else cb.else_body;
                    const dead_body = if (take_then) cb.else_body else cb.then_body;
                    if (taken_body.len > 0 and try opt.canSafelyDropDeadBranches(taken_body, &.{dead_body})) {
                        try opt.folded_branches.put(opt.gpa, inst, if (take_then) .cond_then else .cond_else);
                        opt.any_structural_change = true;
                        try opt.forwardBody(taken_body, known, last_store, field_known, field_last_store);
                        continue;
                    }
                }
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                {
                    var then_known = try known.clone(opt.gpa);
                    defer then_known.deinit(opt.gpa);
                    var then_last: LastStoreMap = .empty;
                    defer then_last.deinit(opt.gpa);
                    var then_fknown = try field_known.clone(opt.gpa);
                    defer then_fknown.deinit(opt.gpa);
                    var then_flast: FieldLastStoreMap = .empty;
                    defer then_flast.deinit(opt.gpa);
                    try opt.forwardBody(cb.then_body, &then_known, &then_last, &then_fknown, &then_flast);
                }
                {
                    var else_known = try known.clone(opt.gpa);
                    defer else_known.deinit(opt.gpa);
                    var else_last: LastStoreMap = .empty;
                    defer else_last.deinit(opt.gpa);
                    var else_fknown = try field_known.clone(opt.gpa);
                    defer else_fknown.deinit(opt.gpa);
                    var else_flast: FieldLastStoreMap = .empty;
                    defer else_flast.deinit(opt.gpa);
                    try opt.forwardBody(cb.else_body, &else_known, &else_last, &else_fknown, &else_flast);
                }
            },
            .switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                if (try opt.tryMatchConstSwitch(sw)) |matched| {
                    const taken_body = opt.getFoldedBranchBody(inst, matched);
                    if (taken_body.len > 0) {
                        var dead_bodies: std.ArrayListUnmanaged([]const Air.Inst.Index) = .empty;
                        defer dead_bodies.deinit(opt.gpa);
                        var dit = sw.iterateCases();
                        while (dit.next()) |case| {
                            if (matched != .switch_case or matched.switch_case != case.idx) {
                                try dead_bodies.append(opt.gpa, case.body);
                            }
                        }
                        const eb = dit.elseBody();
                        if (eb.len > 0 and matched != .switch_else) {
                            try dead_bodies.append(opt.gpa, eb);
                        }
                        if (try opt.canSafelyDropDeadBranches(taken_body, dead_bodies.items)) {
                            try opt.folded_branches.put(opt.gpa, inst, matched);
                            opt.any_structural_change = true;
                            try opt.forwardBody(taken_body, known, last_store, field_known, field_last_store);
                            continue;
                        }
                    }
                }
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    var case_known = try known.clone(opt.gpa);
                    defer case_known.deinit(opt.gpa);
                    var case_last: LastStoreMap = .empty;
                    defer case_last.deinit(opt.gpa);
                    var case_fknown = try field_known.clone(opt.gpa);
                    defer case_fknown.deinit(opt.gpa);
                    var case_flast: FieldLastStoreMap = .empty;
                    defer case_flast.deinit(opt.gpa);
                    try opt.forwardBody(case.body, &case_known, &case_last, &case_fknown, &case_flast);
                }
                const eb = it.elseBody();
                if (eb.len > 0) {
                    var else_known = try known.clone(opt.gpa);
                    defer else_known.deinit(opt.gpa);
                    var else_last: LastStoreMap = .empty;
                    defer else_last.deinit(opt.gpa);
                    var else_fknown = try field_known.clone(opt.gpa);
                    defer else_fknown.deinit(opt.gpa);
                    var else_flast: FieldLastStoreMap = .empty;
                    defer else_flast.deinit(opt.gpa);
                    try opt.forwardBody(eb, &else_known, &else_last, &else_fknown, &else_flast);
                }
            },
            .loop_switch_br => {
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| _ = known.remove(m);
                }
                try opt.applyScopeFieldMods(inst, field_known);
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    var case_known = try known.clone(opt.gpa);
                    defer case_known.deinit(opt.gpa);
                    var case_last: LastStoreMap = .empty;
                    defer case_last.deinit(opt.gpa);
                    var case_fknown = try field_known.clone(opt.gpa);
                    defer case_fknown.deinit(opt.gpa);
                    var case_flast: FieldLastStoreMap = .empty;
                    defer case_flast.deinit(opt.gpa);
                    try opt.forwardBody(case.body, &case_known, &case_last, &case_fknown, &case_flast);
                }
                const eb = it.elseBody();
                if (eb.len > 0) {
                    var else_known = try known.clone(opt.gpa);
                    defer else_known.deinit(opt.gpa);
                    var else_last: LastStoreMap = .empty;
                    defer else_last.deinit(opt.gpa);
                    var else_fknown = try field_known.clone(opt.gpa);
                    defer else_fknown.deinit(opt.gpa);
                    var else_flast: FieldLastStoreMap = .empty;
                    defer else_flast.deinit(opt.gpa);
                    try opt.forwardBody(eb, &else_known, &else_last, &else_fknown, &else_flast);
                }
            },
            .@"try", .try_cold => {
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                var else_known = try known.clone(opt.gpa);
                defer else_known.deinit(opt.gpa);
                var else_last: LastStoreMap = .empty;
                defer else_last.deinit(opt.gpa);
                var else_fknown = try field_known.clone(opt.gpa);
                defer else_fknown.deinit(opt.gpa);
                var else_flast: FieldLastStoreMap = .empty;
                defer else_flast.deinit(opt.gpa);
                try opt.forwardBody(opt.air.unwrapTry(inst).else_body, &else_known, &else_last, &else_fknown, &else_flast);
                // Fallthrough after `try` keeps `known` / `field_known` intact (else_body never breaks out).
            },
            .try_ptr, .try_ptr_cold => {
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                var else_known = try known.clone(opt.gpa);
                defer else_known.deinit(opt.gpa);
                var else_last: LastStoreMap = .empty;
                defer else_last.deinit(opt.gpa);
                var else_fknown = try field_known.clone(opt.gpa);
                defer else_fknown.deinit(opt.gpa);
                var else_flast: FieldLastStoreMap = .empty;
                defer else_flast.deinit(opt.gpa);
                try opt.forwardBody(opt.air.unwrapTryPtr(inst).else_body, &else_known, &else_last, &else_fknown, &else_flast);
            },
            .ret, .ret_safe, .ret_load, .trap, .unreach => {
                // Any store to a non-escaped local `.alloc` (or local struct `.alloc` field)
                // in this block right before function exit is dead!
                var it = last_store.valueIterator();
                while (it.next()) |store_inst| {
                    opt.markDead(store_inst.*);
                }
                last_store.clearRetainingCapacity();
                var fit = field_last_store.valueIterator();
                while (fit.next()) |store_inst| {
                    opt.markDead(store_inst.*);
                }
                field_last_store.clearRetainingCapacity();
            },
            else => {
                // Algebraic identities on pure instructions.
                if (try opt.tryFoldAlgebraic(inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                }
            },
        }
    }
}

fn isConcreteIntKey(ip: *const InternPool, idx: InternPool.Index) bool {
    return ip.indexToKey(idx) == .int;
}

fn isConcreteComparableIntOrEnum(ip: *const InternPool, idx: InternPool.Index) bool {
    if (idx == .undef or idx == .unreachable_value or ip.isUndef(idx)) return false;
    return switch (ip.indexToKey(idx)) {
        .int => true,
        .enum_tag => |et| isConcreteIntKey(ip, et.int),
        else => false,
    };
}

fn getFoldedBranchBody(opt: *const ZestOpt, inst: Air.Inst.Index, fb: FoldedBranch) []const Air.Inst.Index {
    return switch (fb) {
        .cond_then => opt.air.unwrapCondBr(inst).then_body,
        .cond_else => opt.air.unwrapCondBr(inst).else_body,
        .switch_case => |case_idx| blk: {
            const sw = opt.air.unwrapSwitch(inst);
            var it = sw.iterateCases();
            while (it.next()) |case| {
                if (case.idx == case_idx) break :blk case.body;
            }
            unreachable;
        },
        .switch_else => blk: {
            const sw = opt.air.unwrapSwitch(inst);
            var it = sw.iterateCases();
            while (it.next()) |_| {}
            break :blk it.elseBody();
        },
    };
}

fn tryMatchConstSwitch(opt: *const ZestOpt, sw: Air.UnwrappedSwitch) Allocator.Error!?FoldedBranch {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const op_ip = sw.operand.toInterned() orelse return null;
    if (op_ip == .undef or op_ip == .unreachable_value or ip.isUndef(op_ip)) return null;

    const is_exact_only = (op_ip == .bool_true or op_ip == .bool_false or ip.indexToKey(op_ip) == .err);
    if (!is_exact_only and !isConcreteComparableIntOrEnum(ip, op_ip)) return null;

    const op_val = Value.fromInterned(op_ip);
    var it = sw.iterateCases();
    while (it.next()) |case| {
        for (case.items) |item_ref| {
            const item_ip = item_ref.toInterned() orelse return null;
            if (is_exact_only) {
                if (item_ip == op_ip) return .{ .switch_case = case.idx };
            } else {
                if (!isConcreteComparableIntOrEnum(ip, item_ip)) return null;
                if (op_val.order(Value.fromInterned(item_ip), zcu) == .eq) {
                    return .{ .switch_case = case.idx };
                }
            }
        }
        for (case.ranges) |range| {
            if (is_exact_only) return null;
            const lo_ip = range[0].toInterned() orelse return null;
            const hi_ip = range[1].toInterned() orelse return null;
            if (!isConcreteComparableIntOrEnum(ip, lo_ip) or !isConcreteComparableIntOrEnum(ip, hi_ip)) return null;
            const lo_val = Value.fromInterned(lo_ip);
            const hi_val = Value.fromInterned(hi_ip);
            if (op_val.order(lo_val, zcu) != .lt and op_val.order(hi_val, zcu) != .gt) {
                return .{ .switch_case = case.idx };
            }
        }
    }
    if (it.elseBody().len > 0) return .switch_else;
    return null;
}

fn collectBranchTargets(
    opt: *const ZestOpt,
    body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .br, .switch_dispatch => try addUnique(opt.gpa, out, datas[@backingInt(inst)].br.block_inst),
            .repeat => try addUnique(opt.gpa, out, datas[@backingInt(inst)].repeat.loop_inst),
            .block, .loop => try opt.collectBranchTargets(opt.air.unwrapBlock(inst).body, out),
            .dbg_inline_block => try opt.collectBranchTargets(opt.air.unwrapDbgBlock(inst).body, out),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                try opt.collectBranchTargets(cb.then_body, out);
                try opt.collectBranchTargets(cb.else_body, out);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try opt.collectBranchTargets(case.body, out);
                const eb = it.elseBody();
                if (eb.len > 0) try opt.collectBranchTargets(eb, out);
            },
            .@"try", .try_cold => try opt.collectBranchTargets(opt.air.unwrapTry(inst).else_body, out),
            .try_ptr, .try_ptr_cold => try opt.collectBranchTargets(opt.air.unwrapTryPtr(inst).else_body, out),
            else => {},
        }
    }
}

fn containsInst(slice: []const Air.Inst.Index, target: Air.Inst.Index) bool {
    for (slice) |item| {
        if (item == target) return true;
    }
    return false;
}

fn deadBranchHasUncoveredOuterTarget(
    opt: *const ZestOpt,
    body: []const Air.Inst.Index,
    local_scopes: *std.ArrayListUnmanaged(Air.Inst.Index),
    taken_targets: []const Air.Inst.Index,
) Allocator.Error!bool {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .br, .switch_dispatch => {
                const target = datas[@backingInt(inst)].br.block_inst;
                if (!containsInst(local_scopes.items, target) and !containsInst(taken_targets, target)) {
                    return true;
                }
            },
            .repeat => {
                const target = datas[@backingInt(inst)].repeat.loop_inst;
                if (!containsInst(local_scopes.items, target) and !containsInst(taken_targets, target)) {
                    return true;
                }
            },
            .block, .loop => {
                try local_scopes.append(opt.gpa, inst);
                defer _ = local_scopes.pop();
                if (try opt.deadBranchHasUncoveredOuterTarget(opt.air.unwrapBlock(inst).body, local_scopes, taken_targets)) return true;
            },
            .dbg_inline_block => {
                try local_scopes.append(opt.gpa, inst);
                defer _ = local_scopes.pop();
                if (try opt.deadBranchHasUncoveredOuterTarget(opt.air.unwrapDbgBlock(inst).body, local_scopes, taken_targets)) return true;
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                if (try opt.deadBranchHasUncoveredOuterTarget(cb.then_body, local_scopes, taken_targets)) return true;
                if (try opt.deadBranchHasUncoveredOuterTarget(cb.else_body, local_scopes, taken_targets)) return true;
            },
            .switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (try opt.deadBranchHasUncoveredOuterTarget(case.body, local_scopes, taken_targets)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and try opt.deadBranchHasUncoveredOuterTarget(eb, local_scopes, taken_targets)) return true;
            },
            .loop_switch_br => {
                try local_scopes.append(opt.gpa, inst);
                defer _ = local_scopes.pop();
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (try opt.deadBranchHasUncoveredOuterTarget(case.body, local_scopes, taken_targets)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and try opt.deadBranchHasUncoveredOuterTarget(eb, local_scopes, taken_targets)) return true;
            },
            .@"try", .try_cold => {
                if (try opt.deadBranchHasUncoveredOuterTarget(opt.air.unwrapTry(inst).else_body, local_scopes, taken_targets)) return true;
            },
            .try_ptr, .try_ptr_cold => {
                if (try opt.deadBranchHasUncoveredOuterTarget(opt.air.unwrapTryPtr(inst).else_body, local_scopes, taken_targets)) return true;
            },
            else => {},
        }
    }
    return false;
}

/// Returns true iff dropping `dead_bodies` in favor of `taken_body` preserves all
/// `Air.Liveness` invariants (every enclosing `.block`/`.loop`/`.loop_switch_br`
/// targeted by any dead branch is also targeted by `taken_body`).
fn canSafelyDropDeadBranches(
    opt: *const ZestOpt,
    taken_body: []const Air.Inst.Index,
    dead_bodies: []const []const Air.Inst.Index,
) Allocator.Error!bool {
    var taken_targets: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer taken_targets.deinit(opt.gpa);
    try opt.collectBranchTargets(taken_body, &taken_targets);

    var local_scopes: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer local_scopes.deinit(opt.gpa);

    for (dead_bodies) |db| {
        if (try opt.deadBranchHasUncoveredOuterTarget(db, &local_scopes, taken_targets.items)) {
            return false;
        }
    }
    return true;
}

fn getConstU64(zcu: *const Zcu, ref: Air.Inst.Ref) ?u64 {
    const ip = &zcu.intern_pool;
    const ip_idx = ref.toInterned() orelse return null;
    return switch (ip.indexToKey(ip_idx)) {
        .int => |int| switch (int.storage) {
            .u64 => |v| v,
            .i64 => |v| if (v >= 0) @as(u64, @intCast(v)) else null,
            else => null,
        },
        else => null,
    };
}

fn isConstInt(opt: *const ZestOpt, ref: Air.Inst.Ref, expected: u64) bool {
    const v = getConstU64(opt.pt.zcu, ref) orelse return false;
    return v == expected;
}

fn isZeroInt(opt: *const ZestOpt, ref: Air.Inst.Ref) bool {
    return opt.isConstInt(ref, 0);
}

fn isOneInt(opt: *const ZestOpt, ref: Air.Inst.Ref) bool {
    return opt.isConstInt(ref, 1);
}

fn foldIntBitOp(pt: Zcu.PerThread, gpa: Allocator, tag: Air.Inst.Tag, val: Value, ty: Type) Allocator.Error!Value {
    const zcu = pt.zcu;
    const info = ty.intInfo(zcu);
    var val_space: Value.BigIntSpace = undefined;
    const val_bigint = val.toBigInt(&val_space, zcu);
    const limbs = try gpa.alloc(
        std.math.big.Limb,
        std.math.big.int.calcTwosCompLimbCount(info.bits),
    );
    defer gpa.free(limbs);
    var result_bigint: std.math.big.int.Mutable = .{ .limbs = limbs, .positive = undefined, .len = undefined };
    switch (tag) {
        .bit_reverse => result_bigint.bitReverse(val_bigint, info.signedness, info.bits),
        .byte_swap => result_bigint.byteSwap(val_bigint, info.signedness, @divExact(info.bits, 8)),
        else => unreachable,
    }
    return pt.intValue_big(ty, result_bigint.toConst());
}

fn tryFoldAlgebraic(opt: *const ZestOpt, inst: Air.Inst.Index) Allocator.Error!?Air.Inst.Ref {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const tag = opt.air.instructions.items(.tag)[@backingInt(inst)];
    const data = opt.air.instructions.items(.data)[@backingInt(inst)];

    switch (tag) {
        .splat => {
            // Sema always folds `@splat` of a comptime-known scalar into a constant aggregate,
            // so x86_64 codegen does not expect a constant immediate operand on `.splat`.
            // When inlining + block flattening exposes a constant operand, fold `.splat` to
            // a constant aggregate as well.
            const ty_op = data.ty_op;
            if (ty_op.operand.toInterned()) |scalar_ip| {
                const dest_ty = ty_op.ty;
                const scalar_val = Value.fromInterned(scalar_ip);
                switch (dest_ty.zigTypeTag(zcu)) {
                    .vector => {
                        return Air.Inst.Ref.fromValue(try opt.pt.aggregateSplatValue(dest_ty, scalar_val));
                    },
                    .array => {
                        const len = dest_ty.arrayLen(zcu);
                        if (len == 0) {
                            return Air.Inst.Ref.fromValue(try opt.pt.aggregateValue(dest_ty, &.{}));
                        }
                        if (dest_ty.sentinel(zcu)) |sentinel| {
                            if (sentinel.toIntern() != scalar_ip) {
                                const elems = try opt.gpa.alloc(InternPool.Index, @intCast(len + 1));
                                defer opt.gpa.free(elems);
                                @memset(elems[0..@intCast(len)], scalar_ip);
                                elems[@intCast(len)] = sentinel.toIntern();
                                return Air.Inst.Ref.fromValue(try opt.pt.aggregateValue(dest_ty, elems));
                            }
                        }
                        return Air.Inst.Ref.fromValue(try opt.pt.aggregateSplatValue(dest_ty, scalar_val));
                    },
                    else => {},
                }
            }
        },
        .clz, .ctz, .popcount => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toInterned()) |op_ip| {
                const op_val = Value.fromInterned(op_ip);
                const op_ty = opt.air.typeOf(ty_op.operand, ip);
                const res_ty = ty_op.ty;
                if (op_val.isUndef(zcu)) return try opt.pt.undefRef(res_ty);
                switch (op_ty.zigTypeTag(zcu)) {
                    .int => {
                        const count: u64 = switch (tag) {
                            .clz => op_val.clz(op_ty, zcu),
                            .ctz => op_val.ctz(op_ty, zcu),
                            .popcount => op_val.popCount(op_ty, zcu),
                            else => unreachable,
                        };
                        return try opt.pt.intRef(res_ty, count);
                    },
                    .vector => {
                        const vec_len = op_ty.vectorLen(zcu);
                        const scalar_ty = op_ty.scalarType(zcu);
                        const res_scalar_ty = res_ty.scalarType(zcu);
                        const elems = try opt.gpa.alloc(InternPool.Index, vec_len);
                        defer opt.gpa.free(elems);
                        for (elems, 0..) |*elem, i| {
                            const elem_val = try op_val.elemValue(opt.pt, i);
                            if (elem_val.isUndef(zcu)) {
                                elem.* = (try opt.pt.undefValue(res_scalar_ty)).toIntern();
                            } else {
                                const count: u64 = switch (tag) {
                                    .clz => elem_val.clz(scalar_ty, zcu),
                                    .ctz => elem_val.ctz(scalar_ty, zcu),
                                    .popcount => elem_val.popCount(scalar_ty, zcu),
                                    else => unreachable,
                                };
                                elem.* = (try opt.pt.intValue(res_scalar_ty, count)).toIntern();
                            }
                        }
                        return Air.Inst.Ref.fromValue(try opt.pt.aggregateValue(res_ty, elems));
                    },
                    else => {},
                }
            }
        },
        .bit_reverse, .byte_swap => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toInterned()) |op_ip| {
                const op_val = Value.fromInterned(op_ip);
                const res_ty = ty_op.ty;
                if (op_val.isUndef(zcu)) return try opt.pt.undefRef(res_ty);
                switch (res_ty.zigTypeTag(zcu)) {
                    .int => {
                        return Air.Inst.Ref.fromValue(try foldIntBitOp(opt.pt, opt.gpa, tag, op_val, res_ty));
                    },
                    .vector => {
                        const vec_len = res_ty.vectorLen(zcu);
                        const elem_ty = res_ty.childType(zcu);
                        const elems = try opt.gpa.alloc(InternPool.Index, vec_len);
                        defer opt.gpa.free(elems);
                        for (elems, 0..) |*elem, i| {
                            const elem_val = try op_val.elemValue(opt.pt, i);
                            elem.* = if (elem_val.isUndef(zcu))
                                elem_val.toIntern()
                            else
                                (try foldIntBitOp(opt.pt, opt.gpa, tag, elem_val, elem_ty)).toIntern();
                        }
                        return Air.Inst.Ref.fromValue(try opt.pt.aggregateValue(res_ty, elems));
                    },
                    else => {},
                }
            }
        },
        .add, .add_wrap, .add_sat, .bit_or, .xor => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            const zig_tag = lhs_ty.zigTypeTag(zcu);
            if (zig_tag == .int) {
                if (opt.isZeroInt(bin.rhs)) return bin.lhs;
                if (opt.isZeroInt(bin.lhs)) return bin.rhs;
                if (bin.lhs == bin.rhs) {
                    if (tag == .bit_or) return bin.lhs;
                }
                const info = lhs_ty.intInfo(zcu);
                if (info.signedness == .unsigned and info.bits <= 64) {
                    if (getConstU64(zcu, bin.lhs)) |a| {
                        if (getConstU64(zcu, bin.rhs)) |b| {
                            const mask: u64 = if (info.bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(info.bits)) - 1;
                            switch (tag) {
                                .bit_or => return try opt.pt.intRef(lhs_ty, (a | b) & mask),
                                .xor => return try opt.pt.intRef(lhs_ty, (a ^ b) & mask),
                                .add_wrap => return try opt.pt.intRef(lhs_ty, (a +% b) & mask),
                                .add => {
                                    const sum = @addWithOverflow(a, b);
                                    if (sum[1] == 0 and sum[0] <= mask) return try opt.pt.intRef(lhs_ty, sum[0]);
                                },
                                else => {},
                            }
                        }
                    }
                }
            } else if (zig_tag == .bool) {
                if (tag == .bit_or) {
                    if (bin.lhs == .bool_true or bin.rhs == .bool_true) return .bool_true;
                    if (bin.lhs == .bool_false) return bin.rhs;
                    if (bin.rhs == .bool_false) return bin.lhs;
                    if (bin.lhs == bin.rhs) return bin.lhs;
                } else if (tag == .xor) {
                    if (bin.lhs == .bool_false) return bin.rhs;
                    if (bin.rhs == .bool_false) return bin.lhs;
                    if (bin.lhs == bin.rhs) return .bool_false;
                }
            }
        },
        .sub, .sub_wrap, .sub_sat => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            if (lhs_ty.zigTypeTag(zcu) == .int) {
                if (opt.isZeroInt(bin.rhs)) return bin.lhs;
                const info = lhs_ty.intInfo(zcu);
                if (info.signedness == .unsigned and info.bits <= 64) {
                    if (getConstU64(zcu, bin.lhs)) |a| {
                        if (getConstU64(zcu, bin.rhs)) |b| {
                            const mask: u64 = if (info.bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(info.bits)) - 1;
                            if (tag == .sub_wrap) {
                                return try opt.pt.intRef(lhs_ty, (a -% b) & mask);
                            } else if (tag == .sub and a >= b) {
                                return try opt.pt.intRef(lhs_ty, a - b);
                            }
                        }
                    }
                }
            }
        },
        .mul, .mul_wrap, .mul_sat => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            if (lhs_ty.zigTypeTag(zcu) == .int) {
                if (opt.isOneInt(bin.rhs)) return bin.lhs;
                if (opt.isOneInt(bin.lhs)) return bin.rhs;
                if (opt.isZeroInt(bin.rhs)) return bin.rhs;
                if (opt.isZeroInt(bin.lhs)) return bin.lhs;

                // Strength-reduce `mul` / `mul_wrap` by a power of 2 to `shl` in-place.
                if (tag == .mul or tag == .mul_wrap) {
                    const bits = lhs_ty.intInfo(zcu).bits;
                    if (bits == 8 or bits == 16 or bits == 32 or bits == 64) {
                        const rhs_c = getConstU64(zcu, bin.rhs);
                        const lhs_c = if (rhs_c == null) getConstU64(zcu, bin.lhs) else null;
                        const pow2_val = rhs_c orelse lhs_c;
                        const other_op = if (rhs_c != null) bin.lhs else bin.rhs;
                        if (pow2_val) |v| {
                            if (v >= 2 and (v & (v - 1)) == 0) {
                                const shift_amt: u64 = @ctz(v);
                                if (shift_amt < bits) {
                                    const shift_ty = try opt.pt.intType(.unsigned, std.math.log2_int(u16, bits));
                                    const shift_ref = try opt.pt.intRef(shift_ty, shift_amt);
                                    opt.air.instructions.items(.tag)[@backingInt(inst)] = .shl;
                                    opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                                        .bin_op = .{ .lhs = other_op, .rhs = shift_ref },
                                    };
                                    return null;
                                }
                            }
                        }
                    }
                }
            }
        },
        .bit_and => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            const zig_tag = lhs_ty.zigTypeTag(zcu);
            if (zig_tag == .int) {
                if (opt.isZeroInt(bin.rhs)) return bin.rhs;
                if (opt.isZeroInt(bin.lhs)) return bin.lhs;
                if (bin.lhs == bin.rhs) return bin.lhs;
                const info = lhs_ty.intInfo(zcu);
                if (info.signedness == .unsigned and info.bits <= 64) {
                    if (getConstU64(zcu, bin.lhs)) |a| {
                        if (getConstU64(zcu, bin.rhs)) |b| {
                            return try opt.pt.intRef(lhs_ty, a & b);
                        }
                    }
                }
            } else if (zig_tag == .bool) {
                if (bin.lhs == .bool_false or bin.rhs == .bool_false) return .bool_false;
                if (bin.lhs == .bool_true) return bin.rhs;
                if (bin.rhs == .bool_true) return bin.lhs;
                if (bin.lhs == bin.rhs) return bin.lhs;
            }
        },
        .not => {
            const ty_op = data.ty_op;
            if (ty_op.ty.toIntern() == .bool_type) {
                if (ty_op.operand == .bool_true) return .bool_false;
                if (ty_op.operand == .bool_false) return .bool_true;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .not) {
                        const inner = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_op;
                        if (inner.ty.toIntern() == .bool_type) {
                            return opt.resolve(inner.operand);
                        }
                    }
                }
            }
        },
        .cmp_eq,
        .cmp_eq_optimized,
        .cmp_neq,
        .cmp_neq_optimized,
        .cmp_lt,
        .cmp_lt_optimized,
        .cmp_lte,
        .cmp_lte_optimized,
        .cmp_gt,
        .cmp_gt_optimized,
        .cmp_gte,
        .cmp_gte_optimized,
        => {
            const bin = data.bin_op;
            const op_ty = opt.air.typeOf(bin.lhs, ip);
            const zig_tag = op_ty.zigTypeTag(zcu);
            const cmp_op: std.math.CompareOperator = switch (tag) {
                .cmp_eq, .cmp_eq_optimized => .eq,
                .cmp_neq, .cmp_neq_optimized => .neq,
                .cmp_lt, .cmp_lt_optimized => .lt,
                .cmp_lte, .cmp_lte_optimized => .lte,
                .cmp_gt, .cmp_gt_optimized => .gt,
                .cmp_gte, .cmp_gte_optimized => .gte,
                else => unreachable,
            };
            if (bin.lhs == bin.rhs) {
                if (zig_tag == .int or zig_tag == .bool or zig_tag == .@"enum" or zig_tag == .error_set) {
                    const res = switch (cmp_op) {
                        .eq, .lte, .gte => true,
                        .neq, .lt, .gt => false,
                    };
                    return if (res) .bool_true else .bool_false;
                }
            }
            if (bin.lhs.toInterned()) |lhs_ip| {
                if (bin.rhs.toInterned()) |rhs_ip| {
                    if (zig_tag == .bool) {
                        if ((lhs_ip == .bool_true or lhs_ip == .bool_false) and
                            (rhs_ip == .bool_true or rhs_ip == .bool_false))
                        {
                            const res = switch (cmp_op) {
                                .eq => lhs_ip == rhs_ip,
                                .neq => lhs_ip != rhs_ip,
                                else => return null,
                            };
                            return if (res) .bool_true else .bool_false;
                        }
                    } else if (zig_tag == .error_set) {
                        if (ip.indexToKey(lhs_ip) == .err and ip.indexToKey(rhs_ip) == .err) {
                            const res = switch (cmp_op) {
                                .eq => lhs_ip == rhs_ip,
                                .neq => lhs_ip != rhs_ip,
                                else => return null,
                            };
                            return if (res) .bool_true else .bool_false;
                        }
                    } else if (zig_tag == .int or zig_tag == .@"enum") {
                        if (isConcreteComparableIntOrEnum(ip, lhs_ip) and isConcreteComparableIntOrEnum(ip, rhs_ip)) {
                            const ord = Value.fromInterned(lhs_ip).order(Value.fromInterned(rhs_ip), zcu);
                            return if (ord.compare(cmp_op)) .bool_true else .bool_false;
                        }
                    }
                }
            }
        },
        .is_null, .is_non_null => {
            const operand = data.un_op;
            const want_null = (tag == .is_null);
            if (operand.toInterned()) |op_ip| {
                if (op_ip != .undef and op_ip != .unreachable_value and !ip.isUndef(op_ip)) {
                    const is_null_val: ?bool = if (op_ip == .null_value)
                        true
                    else switch (ip.indexToKey(op_ip)) {
                        .opt => |o| o.val == .none,
                        else => null,
                    };
                    if (is_null_val) |n| {
                        const res = if (want_null) n else !n;
                        return if (res) .bool_true else .bool_false;
                    }
                }
            } else if (operand.toIndexAllowNone()) |op_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .wrap_optional) {
                    return if (want_null) .bool_false else .bool_true;
                }
            }
        },
        .is_err, .is_non_err => {
            const operand = data.un_op;
            const want_err = (tag == .is_err);
            if (operand.toInterned()) |op_ip| {
                if (op_ip != .undef and op_ip != .unreachable_value and !ip.isUndef(op_ip)) {
                    switch (ip.indexToKey(op_ip)) {
                        .error_union => |eu| {
                            const is_err_val = (eu.val == .err_name);
                            const res = if (want_err) is_err_val else !is_err_val;
                            return if (res) .bool_true else .bool_false;
                        },
                        else => {},
                    }
                }
            } else if (operand.toIndexAllowNone()) |op_idx| {
                switch (opt.air.instructions.items(.tag)[@backingInt(op_idx)]) {
                    .wrap_errunion_payload => return if (want_err) .bool_false else .bool_true,
                    .wrap_errunion_err => return if (want_err) .bool_true else .bool_false,
                    else => {},
                }
            }
        },
        .shl, .shl_exact, .shl_sat, .shr, .shr_exact => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            if (lhs_ty.zigTypeTag(zcu) == .int) {
                if (opt.isZeroInt(bin.rhs)) return bin.lhs;
                const info = lhs_ty.intInfo(zcu);
                if (info.signedness == .unsigned and info.bits <= 64) {
                    if (getConstU64(zcu, bin.lhs)) |a| {
                        if (getConstU64(zcu, bin.rhs)) |b| {
                            if (b < info.bits) {
                                const shift: u6 = @intCast(b);
                                const mask: u64 = if (info.bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(info.bits)) - 1;
                                switch (tag) {
                                    .shl, .shl_exact => return try opt.pt.intRef(lhs_ty, (a << shift) & mask),
                                    .shr, .shr_exact => return try opt.pt.intRef(lhs_ty, a >> shift),
                                    else => {},
                                }
                            }
                        }
                    }
                }
            }
        },
        .bit_cast => {
            const ty_op = data.ty_op;
            if (opt.air.typeOf(ty_op.operand, ip).toIntern() == ty_op.ty.toIntern()) {
                return ty_op.operand;
            }
        },
        .int_cast => {
            const ty_op = data.ty_op;
            const src_ty = opt.air.typeOf(ty_op.operand, ip);
            if (ty_op.ty.toIntern() == src_ty.toIntern()) {
                return ty_op.operand;
            }
            if (ty_op.ty.zigTypeTag(zcu) == .int and src_ty.zigTypeTag(zcu) == .int) {
                const dst_info = ty_op.ty.intInfo(zcu);
                const src_info = src_ty.intInfo(zcu);
                if (dst_info.signedness == .unsigned and src_info.signedness == .unsigned and
                    src_info.bits <= 64 and dst_info.bits >= src_info.bits)
                {
                    if (getConstU64(zcu, ty_op.operand)) |val| {
                        return try opt.pt.intRef(ty_op.ty, val);
                    }
                }
            }
        },
        .slice_ptr => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .slice) {
                    const extra = opt.air.extraData(Air.Bin, opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl.payload).data;
                    if (opt.air.typeOf(extra.lhs, ip).toIntern() == ty_op.ty.toIntern()) {
                        return extra.lhs;
                    }
                }
            }
        },
        .slice_len => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                const op_tag = opt.air.instructions.items(.tag)[@backingInt(op_idx)];
                if (op_tag == .slice) {
                    const extra = opt.air.extraData(Air.Bin, opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl.payload).data;
                    if (opt.air.typeOf(extra.rhs, ip).toIntern() == .usize_type) {
                        return extra.rhs;
                    }
                } else if (op_tag == .array_to_slice) {
                    const arr_ptr_ref = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_op.operand;
                    const arr_ptr_ty = opt.air.typeOf(arr_ptr_ref, ip);
                    if (arr_ptr_ty.zigTypeTag(zcu) == .pointer and arr_ptr_ty.ptrSize(zcu) == .one) {
                        const arr_ty = arr_ptr_ty.childType(zcu);
                        if (arr_ty.zigTypeTag(zcu) == .array) {
                            return try opt.pt.intRef(Type.usize, arr_ty.arrayLen(zcu));
                        }
                    }
                }
            }
        },
        .agg_field_val => {
            const ty_pl = data.ty_pl;
            const extra = opt.air.extraData(Air.StructField, ty_pl.payload).data;
            const field_idx = extra.field_index;
            const op = extra.struct_operand;
            if (op.toIndexAllowNone()) |op_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .aggregate_init) {
                    const init_ty_pl = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl;
                    const len: usize = @intCast(init_ty_pl.ty.arrayLenIp(ip));
                    if (field_idx < len) {
                        const elems: []const Air.Inst.Ref = @ptrCast(opt.air.extra.items[init_ty_pl.payload..][0..len]);
                        const elem_ref = opt.resolve(elems[field_idx]);
                        if (elem_ref != .none and opt.air.typeOf(elem_ref, ip).toIntern() == ty_pl.ty.toIntern()) {
                            return elem_ref;
                        }
                    }
                }
            } else if (op.toInterned()) |val_ip| {
                if (val_ip != .undef and val_ip != .unreachable_value and !ip.isUndef(val_ip)) {
                    const key = ip.indexToKey(val_ip);
                    if (key == .aggregate) {
                        switch (key.aggregate.storage) {
                            .elems => |elems| {
                                if (field_idx < elems.len) {
                                    const elem_ref = Air.internedToRef(elems[field_idx]);
                                    if (opt.air.typeOf(elem_ref, ip).toIntern() == ty_pl.ty.toIntern()) {
                                        return elem_ref;
                                    }
                                }
                            },
                            .repeated_elem => |elem_ip| {
                                const elem_ref = Air.internedToRef(elem_ip);
                                if (opt.air.typeOf(elem_ref, ip).toIntern() == ty_pl.ty.toIntern()) {
                                    return elem_ref;
                                }
                            },
                            .bytes => {},
                        }
                    }
                }
            }
        },
        .array_elem_val => {
            const bin = data.bin_op;
            if (getConstU64(zcu, bin.rhs)) |elem_idx| {
                const res_ty = opt.air.typeOfIndex(inst, ip);
                if (try tryFoldConstArrayElem(opt, bin.lhs, elem_idx, res_ty)) |folded| {
                    return folded;
                }
            }
        },
        .ptr_elem_val => {
            const bin = data.bin_op;
            if (getConstU64(zcu, bin.rhs)) |elem_idx| {
                if (resolveConstPtrAggregate(zcu, opt.air, bin.lhs)) |agg_ip| {
                    const res_ty = opt.air.typeOfIndex(inst, ip);
                    if (try tryFoldInternedAggregateElem(opt, agg_ip, elem_idx, res_ty)) |folded| {
                        return folded;
                    }
                }
            }
        },
        .load => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .ptr_elem_ptr) {
                    const extra = opt.air.extraData(Air.Bin, opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl.payload).data;
                    const lhs = opt.resolve(extra.lhs);
                    const rhs = opt.resolve(extra.rhs);
                    if (getConstU64(zcu, rhs)) |elem_idx| {
                        if (resolveConstPtrAggregate(zcu, opt.air, lhs)) |agg_ip| {
                            if (try tryFoldInternedAggregateElem(opt, agg_ip, elem_idx, ty_op.ty)) |folded| {
                                return folded;
                            }
                        }
                    }
                }
            }
        },
        .ptr_add, .ptr_sub => {
            const ty_pl = data.ty_pl;
            const extra = opt.air.extraData(Air.Bin, ty_pl.payload).data;
            if (opt.isZeroInt(extra.rhs) and
                opt.air.typeOf(extra.lhs, ip).toIntern() == ty_pl.ty.toIntern())
            {
                return extra.lhs;
            }
        },
        else => {},
    }
    return null;
}

fn tryFoldInternedAggregateElem(
    opt: *const ZestOpt,
    val_ip: InternPool.Index,
    elem_idx: u64,
    res_ty: Type,
) Allocator.Error!?Air.Inst.Ref {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    if (val_ip == .undef or val_ip == .unreachable_value or ip.isUndef(val_ip)) return null;
    const key = ip.indexToKey(val_ip);
    if (key != .aggregate) return null;
    const agg_ty = Type.fromInterned(key.aggregate.ty);
    switch (key.aggregate.storage) {
        .elems => |elems| {
            if (elem_idx < elems.len) {
                const elem_ref = Air.internedToRef(elems[@intCast(elem_idx)]);
                if (opt.air.typeOf(elem_ref, ip).toIntern() == res_ty.toIntern()) {
                    return elem_ref;
                }
            }
        },
        .repeated_elem => |elem_ip| {
            const max_len: u64 = switch (agg_ty.zigTypeTag(zcu)) {
                .array => agg_ty.arrayLen(zcu),
                .vector => agg_ty.vectorLen(zcu),
                else => return null,
            };
            if (elem_idx < max_len) {
                const elem_ref = Air.internedToRef(elem_ip);
                if (opt.air.typeOf(elem_ref, ip).toIntern() == res_ty.toIntern()) {
                    return elem_ref;
                }
            }
        },
        .bytes => |bytes| {
            const max_len: u64 = switch (agg_ty.zigTypeTag(zcu)) {
                .array => agg_ty.arrayLenIncludingSentinel(zcu),
                .vector => agg_ty.vectorLen(zcu),
                else => return null,
            };
            if (elem_idx < max_len and
                res_ty.zigTypeTag(zcu) == .int and
                res_ty.intInfo(zcu).signedness == .unsigned and
                res_ty.intInfo(zcu).bits == 8)
            {
                return try opt.pt.intRef(res_ty, bytes.at(@intCast(elem_idx), ip));
            }
        },
    }
    return null;
}

fn tryFoldConstArrayElem(
    opt: *const ZestOpt,
    arr_ref: Air.Inst.Ref,
    elem_idx: u64,
    res_ty: Type,
) Allocator.Error!?Air.Inst.Ref {
    const ip = &opt.pt.zcu.intern_pool;
    if (arr_ref.toIndexAllowNone()) |op_idx| {
        if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .aggregate_init) {
            const init_ty_pl = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl;
            const len: u64 = init_ty_pl.ty.arrayLenIp(ip);
            if (elem_idx < len) {
                const elems: []const Air.Inst.Ref = @ptrCast(opt.air.extra.items[init_ty_pl.payload..][0..@intCast(len)]);
                const elem_ref = opt.resolve(elems[@intCast(elem_idx)]);
                if (elem_ref != .none and opt.air.typeOf(elem_ref, ip).toIntern() == res_ty.toIntern()) {
                    return elem_ref;
                }
            }
        }
    } else if (arr_ref.toInterned()) |val_ip| {
        return tryFoldInternedAggregateElem(opt, val_ip, elem_idx, res_ty);
    }
    return null;
}

fn resolveConstPtrAggregate(zcu: *const Zcu, air: *const Air, ptr_ref: Air.Inst.Ref) ?InternPool.Index {
    const ip = &zcu.intern_pool;
    var cur = ptr_ref;
    var depth: u32 = 0;
    while (depth < 8) : (depth += 1) {
        if (cur.toIndexAllowNone()) |idx| {
            const tag = air.instructions.items(.tag)[@backingInt(idx)];
            if (tag == .ptr_cast) {
                const ty_op = air.instructions.items(.data)[@backingInt(idx)].ty_op;
                if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                    ty_op.ty.isConstPtr(zcu) and
                    !ty_op.ty.isVolatilePtr(zcu))
                {
                    cur = ty_op.operand;
                    continue;
                }
            }
            return null;
        }
        const ptr_ip = cur.toInterned() orelse return null;
        const ptr_ty = air.typeOf(cur, ip);
        if (ptr_ty.zigTypeTag(zcu) != .pointer or !ptr_ty.isConstPtr(zcu) or ptr_ty.isVolatilePtr(zcu)) {
            return null;
        }
        return resolveConstPtrIp(ip, ptr_ip, 0);
    }
    return null;
}

fn resolveConstPtrIp(ip: *const InternPool, ptr_ip: InternPool.Index, depth: u32) ?InternPool.Index {
    if (depth >= 8) return null;
    if (ptr_ip == .undef or ptr_ip == .unreachable_value or ip.isUndef(ptr_ip)) return null;
    switch (ip.indexToKey(ptr_ip)) {
        .ptr => |p| {
            if (p.byte_offset != 0) return null;
            switch (p.base_addr) {
                .uav => |uav| return uav.val,
                .field => |f| {
                    const parent_val = resolveConstPtrIp(ip, f.base, depth + 1) orelse return null;
                    const parent_key = ip.indexToKey(parent_val);
                    if (parent_key == .aggregate) {
                        switch (parent_key.aggregate.storage) {
                            .elems => |elems| {
                                if (f.index < elems.len) return elems[@intCast(f.index)];
                            },
                            .repeated_elem => |elem_ip| return elem_ip,
                            .bytes => {},
                        }
                    }
                    return null;
                },
                else => return null,
            }
        },
        else => return null,
    }
}

// ============================================================================
// Step 4: Write-only `.alloc` elimination
// ============================================================================

fn isWriteOnlyAlloc(opt: *const ZestOpt, alloc_idx: Air.Inst.Index) bool {
    const raw = @backingInt(alloc_idx);
    return (opt.promotable.isSet(raw) or opt.field_promotable.isSet(raw)) and
        opt.remaining_loads[raw] == 0;
}

fn eliminateWriteOnlyAllocs(opt: *ZestOpt, body: []const Air.Inst.Index, eliminated_any: *bool) void {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        if (opt.dead.isSet(@backingInt(inst))) continue;
        switch (tags[@backingInt(inst)]) {
            .alloc => {
                if (opt.isWriteOnlyAlloc(inst)) {
                    opt.markDead(inst);
                    eliminated_any.* = true;
                }
            },
            .store, .store_safe => {
                const lhs = datas[@backingInt(inst)].bin_op.lhs;
                if (lhs.toIndexAllowNone()) |lhs_idx| {
                    if (opt.isWriteOnlyAlloc(lhs_idx)) {
                        opt.markDead(inst);
                    } else if (opt.field_ptr_of.get(lhs_idx)) |fk| {
                        if (opt.isWriteOnlyAlloc(fk.base)) {
                            opt.markDead(inst);
                        }
                    }
                }
            },
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .struct_field_ptr,
            .ptr_elem_ptr,
            => {
                if (opt.field_ptr_of.get(inst)) |fk| {
                    if (opt.isWriteOnlyAlloc(fk.base)) {
                        opt.markDead(inst);
                    }
                }
            },
            .ptr_cast => {
                if (opt.const_alias_of.get(inst)) |alloc_idx| {
                    if (opt.isWriteOnlyAlloc(alloc_idx)) {
                        opt.markDead(inst);
                    }
                } else if (opt.field_ptr_of.get(inst)) |fk| {
                    if (opt.isWriteOnlyAlloc(fk.base)) {
                        opt.markDead(inst);
                    }
                }
            },
            .ptr_slice_len_ptr => {
                if (opt.slice_len_ptr_of.get(inst)) |alloc_idx| {
                    if (opt.isWriteOnlyAlloc(alloc_idx)) {
                        opt.markDead(inst);
                    }
                }
            },
            .block, .loop => opt.eliminateWriteOnlyAllocs(opt.air.unwrapBlock(inst).body, eliminated_any),
            .dbg_inline_block => opt.eliminateWriteOnlyAllocs(opt.air.unwrapDbgBlock(inst).body, eliminated_any),
            .cond_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    opt.eliminateWriteOnlyAllocs(opt.getFoldedBranchBody(inst, fb), eliminated_any);
                    continue;
                }
                const cb = opt.air.unwrapCondBr(inst);
                opt.eliminateWriteOnlyAllocs(cb.then_body, eliminated_any);
                opt.eliminateWriteOnlyAllocs(cb.else_body, eliminated_any);
            },
            .switch_br, .loop_switch_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    opt.eliminateWriteOnlyAllocs(opt.getFoldedBranchBody(inst, fb), eliminated_any);
                    continue;
                }
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| opt.eliminateWriteOnlyAllocs(case.body, eliminated_any);
                const eb = it.elseBody();
                if (eb.len > 0) opt.eliminateWriteOnlyAllocs(eb, eliminated_any);
            },
            .@"try", .try_cold => opt.eliminateWriteOnlyAllocs(opt.air.unwrapTry(inst).else_body, eliminated_any),
            .try_ptr, .try_ptr_cold => opt.eliminateWriteOnlyAllocs(opt.air.unwrapTryPtr(inst).else_body, eliminated_any),
            else => {},
        }
    }
}

// ============================================================================
// Step 4b: Lower slice `.load`s used only for element indexing
// ============================================================================

const SliceLoadUseCtx = struct {
    eligible: *std.DynamicBitSetUnmanaged,
    elem_use_count: []u32,
};

fn markSliceLoadIneligibleCb(ctx: *SliceLoadUseCtx, ref_ptr: *Air.Inst.Ref) void {
    const idx = ref_ptr.*.toIndexAllowNone() orelse return;
    const raw = @backingInt(idx);
    if (raw < ctx.eligible.bit_length) {
        ctx.eligible.unset(raw);
    }
}

fn scanSliceLoadUsesBody(
    opt: *ZestOpt,
    body: []const Air.Inst.Index,
    ctx: *SliceLoadUseCtx,
) void {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and opt.dead.isSet(@backingInt(inst))) continue;
        const tag = tags[@backingInt(inst)];
        switch (tag) {
            .slice_elem_val => {
                const bin = datas[@backingInt(inst)].bin_op;
                if (bin.lhs.toIndexAllowNone()) |lhs_idx| {
                    const raw = @backingInt(lhs_idx);
                    if (raw < ctx.eligible.bit_length and ctx.eligible.isSet(raw)) {
                        ctx.elem_use_count[raw] += 1;
                    }
                }
                var rhs = bin.rhs;
                markSliceLoadIneligibleCb(ctx, &rhs);
            },
            .slice_elem_ptr => {
                const payload = datas[@backingInt(inst)].ty_pl.payload;
                const bin = opt.air.extraData(Air.Bin, payload).data;
                if (bin.lhs.toIndexAllowNone()) |lhs_idx| {
                    const raw = @backingInt(lhs_idx);
                    if (raw < ctx.eligible.bit_length and ctx.eligible.isSet(raw)) {
                        ctx.elem_use_count[raw] += 1;
                    }
                }
                var rhs = bin.rhs;
                markSliceLoadIneligibleCb(ctx, &rhs);
            },
            .block, .loop => opt.scanSliceLoadUsesBody(opt.air.unwrapBlock(inst).body, ctx),
            .dbg_inline_block => opt.scanSliceLoadUsesBody(opt.air.unwrapDbgBlock(inst).body, ctx),
            .cond_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    opt.scanSliceLoadUsesBody(opt.getFoldedBranchBody(inst, fb), ctx);
                    continue;
                }
                const cb = opt.air.unwrapCondBr(inst);
                var cond = cb.condition;
                markSliceLoadIneligibleCb(ctx, &cond);
                opt.scanSliceLoadUsesBody(cb.then_body, ctx);
                opt.scanSliceLoadUsesBody(cb.else_body, ctx);
            },
            .switch_br, .loop_switch_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    opt.scanSliceLoadUsesBody(opt.getFoldedBranchBody(inst, fb), ctx);
                    continue;
                }
                const sw = opt.air.unwrapSwitch(inst);
                var operand = sw.operand;
                markSliceLoadIneligibleCb(ctx, &operand);
                var it = sw.iterateCases();
                while (it.next()) |case| opt.scanSliceLoadUsesBody(case.body, ctx);
                const eb = it.elseBody();
                if (eb.len > 0) opt.scanSliceLoadUsesBody(eb, ctx);
            },
            .@"try", .try_cold => {
                const tr = opt.air.unwrapTry(inst);
                var eu = tr.error_union;
                markSliceLoadIneligibleCb(ctx, &eu);
                opt.scanSliceLoadUsesBody(tr.else_body, ctx);
            },
            .try_ptr, .try_ptr_cold => {
                const tr = opt.air.unwrapTryPtr(inst);
                var eup = tr.error_union_ptr;
                markSliceLoadIneligibleCb(ctx, &eup);
                opt.scanSliceLoadUsesBody(tr.else_body, ctx);
            },
            else => {
                forEachOperandAir(opt.pt.zcu, opt.air, inst, ctx, markSliceLoadIneligibleCb);
            },
        }
    }
}

fn rewriteSliceLoadUsersBody(
    opt: *ZestOpt,
    body: []const Air.Inst.Index,
    lowered: *const std.DynamicBitSetUnmanaged,
) void {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and opt.dead.isSet(@backingInt(inst))) continue;
        switch (tags[@backingInt(inst)]) {
            .slice_elem_val => {
                const bin = datas[@backingInt(inst)].bin_op;
                if (bin.lhs.toIndexAllowNone()) |lhs_idx| {
                    const raw = @backingInt(lhs_idx);
                    if (raw < lowered.bit_length and lowered.isSet(raw)) {
                        tags[@backingInt(inst)] = .ptr_elem_val;
                    }
                }
            },
            .slice_elem_ptr => {
                const payload = datas[@backingInt(inst)].ty_pl.payload;
                const bin = opt.air.extraData(Air.Bin, payload).data;
                if (bin.lhs.toIndexAllowNone()) |lhs_idx| {
                    const raw = @backingInt(lhs_idx);
                    if (raw < lowered.bit_length and lowered.isSet(raw)) {
                        tags[@backingInt(inst)] = .ptr_elem_ptr;
                    }
                }
            },
            .block, .loop => opt.rewriteSliceLoadUsersBody(opt.air.unwrapBlock(inst).body, lowered),
            .dbg_inline_block => opt.rewriteSliceLoadUsersBody(opt.air.unwrapDbgBlock(inst).body, lowered),
            .cond_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    opt.rewriteSliceLoadUsersBody(opt.getFoldedBranchBody(inst, fb), lowered);
                    continue;
                }
                const cb = opt.air.unwrapCondBr(inst);
                opt.rewriteSliceLoadUsersBody(cb.then_body, lowered);
                opt.rewriteSliceLoadUsersBody(cb.else_body, lowered);
            },
            .switch_br, .loop_switch_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    opt.rewriteSliceLoadUsersBody(opt.getFoldedBranchBody(inst, fb), lowered);
                    continue;
                }
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| opt.rewriteSliceLoadUsersBody(case.body, lowered);
                const eb = it.elseBody();
                if (eb.len > 0) opt.rewriteSliceLoadUsersBody(eb, lowered);
            },
            .@"try", .try_cold => opt.rewriteSliceLoadUsersBody(opt.air.unwrapTry(inst).else_body, lowered),
            .try_ptr, .try_ptr_cold => opt.rewriteSliceLoadUsersBody(opt.air.unwrapTryPtr(inst).else_body, lowered),
            else => {},
        }
    }
}

fn lowerSliceLoads(opt: *ZestOpt) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    opt.air.instructions = opt.air_instructions.slice();
    const inst_count = opt.air.instructions.len;
    if (inst_count == 0) return;

    var eligible = try std.DynamicBitSetUnmanaged.initEmpty(opt.gpa, inst_count);
    defer eligible.deinit(opt.gpa);

    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    var any_candidate = false;

    for (tags, 0..) |tag, i| {
        if (i < opt.dead.bit_length and opt.dead.isSet(i)) continue;
        if (tag != .load) continue;
        const ty_op = datas[i].ty_op;
        if (!ty_op.ty.isSlice(zcu)) continue;
        if (!ty_op.ty.childType(zcu).hasRuntimeBits(zcu)) continue;
        const src_ptr_ty = opt.air.typeOf(ty_op.operand, ip);
        if (src_ptr_ty.zigTypeTag(zcu) != .pointer or
            src_ptr_ty.ptrSize(zcu) != .one or
            src_ptr_ty.isVolatilePtr(zcu)) continue;
        if (src_ptr_ty.childType(zcu).toIntern() != ty_op.ty.toIntern()) continue;
        eligible.set(i);
        any_candidate = true;
    }
    if (!any_candidate) return;

    const elem_use_count = try opt.gpa.alloc(u32, inst_count);
    defer opt.gpa.free(elem_use_count);
    @memset(elem_use_count, 0);

    var ctx: SliceLoadUseCtx = .{
        .eligible = &eligible,
        .elem_use_count = elem_use_count,
    };
    opt.scanSliceLoadUsesBody(opt.air.getMainBody(), &ctx);

    var lowered = try std.DynamicBitSetUnmanaged.initEmpty(opt.gpa, inst_count);
    defer lowered.deinit(opt.gpa);
    var any_lowered = false;

    var it = eligible.iterator(.{});
    while (it.next()) |raw_idx| {
        if (elem_use_count[raw_idx] == 0) continue;
        opt.air.instructions = opt.air_instructions.slice();
        const load_inst: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(raw_idx)));
        const ty_op = opt.air.instructions.items(.data)[raw_idx].ty_op;
        const src_ptr_ty = opt.air.typeOf(ty_op.operand, ip);
        const ptr_ptr_ty = try src_ptr_ty.fieldPtrType(Value.slice_ptr_index, opt.pt);
        const elem_ptr_ty = ty_op.ty.slicePtrFieldType(zcu);

        const ptr_ptr_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(opt.air_instructions.len)));
        try opt.air_instructions.append(opt.gpa, .{
            .tag = .ptr_slice_ptr_ptr,
            .data = .{ .ty_op = .{ .ty = ptr_ptr_ty, .operand = ty_op.operand } },
        });
        opt.air.instructions = opt.air_instructions.slice();
        opt.air.instructions.items(.data)[raw_idx] = .{
            .ty_op = .{ .ty = elem_ptr_ty, .operand = ptr_ptr_idx.toRef() },
        };
        try opt.appendPrependBefore(load_inst, ptr_ptr_idx);
        lowered.set(raw_idx);
        any_lowered = true;
    }

    if (any_lowered) {
        opt.air.instructions = opt.air_instructions.slice();
        opt.rewriteSliceLoadUsersBody(opt.air.getMainBody(), &lowered);
        opt.any_structural_change = true;
    }
}

fn appendPrependBefore(opt: *ZestOpt, anchor: Air.Inst.Index, inst: Air.Inst.Index) Allocator.Error!void {
    const gop = try opt.prepend_before.getOrPut(opt.gpa, anchor);
    if (!gop.found_existing) gop.value_ptr.* = .empty;
    try gop.value_ptr.append(opt.gpa, inst);
}

fn emitInstBefore(opt: *ZestOpt, anchor: Air.Inst.Index, inst_val: Air.Inst) Allocator.Error!Air.Inst.Index {
    const new_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(opt.air_instructions.len)));
    try opt.air_instructions.append(opt.gpa, inst_val);
    opt.air.instructions = opt.air_instructions.slice();
    try opt.appendPrependBefore(anchor, new_idx);
    return new_idx;
}

const U128UseCtx = struct {
    use_counts: []u32,
};

fn countU128UseCb(ctx: *U128UseCtx, ref_ptr: *Air.Inst.Ref) void {
    if (ref_ptr.*.toIndexAllowNone()) |idx| {
        const raw = @backingInt(idx);
        if (raw < ctx.use_counts.len) {
            ctx.use_counts[raw] += 1;
        }
    }
}

fn scanU128UsesBody(
    opt: *const ZestOpt,
    body: []const Air.Inst.Index,
    ctx: *U128UseCtx,
    live_truncs: *std.ArrayListUnmanaged(Air.Inst.Index),
    shr_candidates: *const std.DynamicBitSetUnmanaged,
) Allocator.Error!void {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) continue;

        const tag = tags[raw];
        if (tag == .trunc) {
            if (datas[raw].ty_op.operand.toIndexAllowNone()) |op_idx| {
                const op_raw = @backingInt(op_idx);
                if (op_raw < shr_candidates.bit_length and shr_candidates.isSet(op_raw)) {
                    try live_truncs.append(opt.gpa, inst);
                }
            }
        }

        forEachOperandAir(opt.pt.zcu, opt.air, inst, ctx, countU128UseCb);

        switch (tag) {
            .block, .loop => try opt.scanU128UsesBody(opt.air.unwrapBlock(inst).body, ctx, live_truncs, shr_candidates),
            .dbg_inline_block => try opt.scanU128UsesBody(opt.air.unwrapDbgBlock(inst).body, ctx, live_truncs, shr_candidates),
            .cond_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    try opt.scanU128UsesBody(opt.getFoldedBranchBody(inst, fb), ctx, live_truncs, shr_candidates);
                } else {
                    const cb = opt.air.unwrapCondBr(inst);
                    try opt.scanU128UsesBody(cb.then_body, ctx, live_truncs, shr_candidates);
                    try opt.scanU128UsesBody(cb.else_body, ctx, live_truncs, shr_candidates);
                }
            },
            .switch_br, .loop_switch_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    try opt.scanU128UsesBody(opt.getFoldedBranchBody(inst, fb), ctx, live_truncs, shr_candidates);
                } else {
                    const sw = opt.air.unwrapSwitch(inst);
                    var it = sw.iterateCases();
                    while (it.next()) |case| try opt.scanU128UsesBody(case.body, ctx, live_truncs, shr_candidates);
                    const eb = it.elseBody();
                    if (eb.len > 0) try opt.scanU128UsesBody(eb, ctx, live_truncs, shr_candidates);
                }
            },
            .@"try", .try_cold => try opt.scanU128UsesBody(opt.air.unwrapTry(inst).else_body, ctx, live_truncs, shr_candidates),
            .try_ptr, .try_ptr_cold => try opt.scanU128UsesBody(opt.air.unwrapTryPtr(inst).else_body, ctx, live_truncs, shr_candidates),
            else => {},
        }
    }
}

fn lowerU128Ops(opt: *ZestOpt) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    opt.air.instructions = opt.air_instructions.slice();
    const inst_count = opt.air.instructions.len;
    if (inst_count == 0) return;

    var shr_candidates = try std.DynamicBitSetUnmanaged.initEmpty(opt.gpa, inst_count);
    defer shr_candidates.deinit(opt.gpa);

    var any_shr = false;

    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (tags, 0..) |tag, i| {
        if (i < opt.dead.bit_length and opt.dead.isSet(i)) continue;
        if (tag == .shr) {
            const bin = datas[i].bin_op;
            if (bin.lhs.toInterned() != null) continue;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            if (lhs_ty.zigTypeTag(zcu) != .int) continue;
            if (lhs_ty.intInfo(zcu).bits != 128) continue;
            const shift_amt = getConstU64(zcu, bin.rhs) orelse continue;
            if (shift_amt >= 64 and shift_amt < 128) {
                shr_candidates.set(i);
                any_shr = true;
            }
        }
    }

    if (!any_shr) return;

    const endian = zcu.getTarget().cpu.arch.endian();
    const hi_idx: u64 = if (endian == .little) 1 else 0;
    const hi_idx_ref = try opt.pt.intRef(Type.usize, hi_idx);
    const u64_arr_ty = try opt.pt.arrayType(.{ .len = 2, .child = .u64_type });
    const zero_u64_ref = try opt.pt.intRef(Type.u64, 0);

    var any_changed = false;

    if (any_shr) {
        const use_counts = try opt.gpa.alloc(u32, inst_count);
        defer opt.gpa.free(use_counts);
        @memset(use_counts, 0);

        var live_truncs: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer live_truncs.deinit(opt.gpa);

        var ctx: U128UseCtx = .{ .use_counts = use_counts };
        try opt.scanU128UsesBody(opt.air.getMainBody(), &ctx, &live_truncs, &shr_candidates);

        const i64_arr_ty = try opt.pt.arrayType(.{ .len = 2, .child = .i64_type });
        const u6_ty = try opt.pt.intType(.unsigned, 6);

        // Case A: Fuse `trunc(u64/i64, shr(u128/i128, x, k))` where `64 <= k < 128`.
        for (live_truncs.items) |trunc_inst| {
            opt.air.instructions = opt.air_instructions.slice();
            const trunc_raw = @backingInt(trunc_inst);
            if (trunc_raw < opt.dead.bit_length and opt.dead.isSet(trunc_raw)) continue;
            const ty_op = opt.air.instructions.items(.data)[trunc_raw].ty_op;
            const dst_ty = ty_op.ty;
            if (dst_ty.zigTypeTag(zcu) != .int) continue;
            const dst_info = dst_ty.intInfo(zcu);
            if (dst_info.bits != 64) continue;

            const shr_inst = ty_op.operand.toIndexAllowNone() orelse continue;
            const shr_raw = @backingInt(shr_inst);
            if (!shr_candidates.isSet(shr_raw)) continue;

            const shr_bin = opt.air.instructions.items(.data)[shr_raw].bin_op;
            const src_x = shr_bin.lhs;
            const src_ty = opt.air.typeOf(src_x, ip);
            const is_signed_src = (src_ty.intInfo(zcu).signedness == .signed);
            const shift_amt = getConstU64(zcu, shr_bin.rhs) orelse continue;

            if (shift_amt == 64) {
                // Shifting right by 64 moves bits 64..127 directly into bits 0..63 regardless of signedness.
                const arr_ty = if (dst_info.signedness == .signed) i64_arr_ty else u64_arr_ty;
                const arr_idx = try opt.emitInstBefore(trunc_inst, .{
                    .tag = .bit_cast,
                    .data = .{ .ty_op = .{ .ty = arr_ty, .operand = src_x } },
                });
                opt.air.instructions.items(.tag)[trunc_raw] = .array_elem_val;
                opt.air.instructions.items(.data)[trunc_raw] = .{
                    .bin_op = .{ .lhs = arr_idx.toRef(), .rhs = hi_idx_ref },
                };
            } else {
                // 65 <= shift_amt <= 127: extract hi word in source signedness, shift by (k - 64).
                const arr_ty = if (is_signed_src) i64_arr_ty else u64_arr_ty;
                const arr_idx = try opt.emitInstBefore(trunc_inst, .{
                    .tag = .bit_cast,
                    .data = .{ .ty_op = .{ .ty = arr_ty, .operand = src_x } },
                });
                const hi_idx_inst = try opt.emitInstBefore(trunc_inst, .{
                    .tag = .array_elem_val,
                    .data = .{ .bin_op = .{ .lhs = arr_idx.toRef(), .rhs = hi_idx_ref } },
                });
                const rem_ref = try opt.pt.intRef(u6_ty, shift_amt - 64);
                if (is_signed_src == (dst_info.signedness == .signed)) {
                    opt.air.instructions.items(.tag)[trunc_raw] = .shr;
                    opt.air.instructions.items(.data)[trunc_raw] = .{
                        .bin_op = .{ .lhs = hi_idx_inst.toRef(), .rhs = rem_ref },
                    };
                } else {
                    const shifted_idx = try opt.emitInstBefore(trunc_inst, .{
                        .tag = .shr,
                        .data = .{ .bin_op = .{ .lhs = hi_idx_inst.toRef(), .rhs = rem_ref } },
                    });
                    opt.air.instructions.items(.tag)[trunc_raw] = .bit_cast;
                    opt.air.instructions.items(.data)[trunc_raw] = .{
                        .ty_op = .{ .ty = dst_ty, .operand = shifted_idx.toRef() },
                    };
                }
            }

            any_changed = true;
            if (use_counts[shr_raw] > 0) {
                use_counts[shr_raw] -= 1;
                if (use_counts[shr_raw] == 0) {
                    opt.markDead(shr_inst);
                }
            }
        }

        // Case B: Lower remaining live `shr(u128/i128, x, k)` (`64 <= k < 128`) to straight-line 64-bit ops.
        var shr_it = shr_candidates.iterator(.{});
        while (shr_it.next()) |shr_raw| {
            if (shr_raw < opt.dead.bit_length and opt.dead.isSet(shr_raw)) continue;
            if (use_counts[shr_raw] == 0) continue;
            opt.air.instructions = opt.air_instructions.slice();
            const shr_inst: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(shr_raw)));
            const shr_bin = opt.air.instructions.items(.data)[shr_raw].bin_op;
            const src_x = shr_bin.lhs;
            const src_ty = opt.air.typeOf(src_x, ip);
            const is_signed = (src_ty.intInfo(zcu).signedness == .signed);
            const shift_amt = getConstU64(zcu, shr_bin.rhs) orelse continue;

            const arr_ty = if (is_signed) i64_arr_ty else u64_arr_ty;
            const arr_idx = try opt.emitInstBefore(shr_inst, .{
                .tag = .bit_cast,
                .data = .{ .ty_op = .{ .ty = arr_ty, .operand = src_x } },
            });
            const hi_inst = try opt.emitInstBefore(shr_inst, .{
                .tag = .array_elem_val,
                .data = .{ .bin_op = .{ .lhs = arr_idx.toRef(), .rhs = hi_idx_ref } },
            });
            const lo_res_ref: Air.Inst.Ref = if (shift_amt == 64)
                hi_inst.toRef()
            else blk: {
                const rem_ref = try opt.pt.intRef(u6_ty, shift_amt - 64);
                const shifted_inst = try opt.emitInstBefore(shr_inst, .{
                    .tag = .shr,
                    .data = .{ .bin_op = .{ .lhs = hi_inst.toRef(), .rhs = rem_ref } },
                });
                break :blk shifted_inst.toRef();
            };
            const hi_res_ref: Air.Inst.Ref = if (is_signed) blk: {
                const s63_ref = try opt.pt.intRef(u6_ty, 63);
                const sign_inst = try opt.emitInstBefore(shr_inst, .{
                    .tag = .shr,
                    .data = .{ .bin_op = .{ .lhs = hi_inst.toRef(), .rhs = s63_ref } },
                });
                break :blk sign_inst.toRef();
            } else zero_u64_ref;

            const extra_payload: u32 = @intCast(opt.air.extra.items.len);
            if (endian == .little) {
                try opt.air.extra.appendSlice(opt.gpa, &.{ @backingInt(lo_res_ref), @backingInt(hi_res_ref) });
            } else {
                try opt.air.extra.appendSlice(opt.gpa, &.{ @backingInt(hi_res_ref), @backingInt(lo_res_ref) });
            }
            const agg_inst = try opt.emitInstBefore(shr_inst, .{
                .tag = .aggregate_init,
                .data = .{ .ty_pl = .{ .ty = arr_ty, .payload = extra_payload } },
            });
            opt.air.instructions.items(.tag)[shr_raw] = .bit_cast;
            opt.air.instructions.items(.data)[shr_raw] = .{
                .ty_op = .{ .ty = src_ty, .operand = agg_inst.toRef() },
            };
            any_changed = true;
        }
    }

    if (any_changed) {
        opt.air.instructions = opt.air_instructions.slice();
        opt.any_structural_change = true;
    }
}

// ============================================================================
// Step 5: Top-down Loop-Invariant Code Motion (LICM) for pure, always-safe ops
// ============================================================================

fn isLicmSafePure(tag: Air.Inst.Tag) bool {
    // Note: intentionally exclude `struct_field_ptr*`, `ptr_slice_ptr_ptr`, and
    // `ptr_slice_len_ptr` from LICM. On x86_64 these fold into `[reg + disp]`
    // addressing modes (zero extra instructions) and hoisting many of them out of
    // a loop bloats register pressure / stack spills and triggers an upstream
    // x86_64 `register_offset` spill bug when the base pointer register is evicted.
    return switch (tag) {
        .slice_ptr,
        .slice_len,
        .agg_field_val,
        .array_to_slice,
        .bit_cast,
        .ptr_cast,
        .trunc,
        .not,
        .add_wrap,
        .sub_wrap,
        .mul_wrap,
        .bit_and,
        .bit_or,
        .xor,
        .slice,
        => true,
        else => false,
    };
}

fn markDefinedInLoop(opt: *const ZestOpt, body: []const Air.Inst.Index, defined: *std.DynamicBitSetUnmanaged) void {
    const tags = opt.air.instructions.items(.tag);
    for (body) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and
            (opt.dead.isSet(@backingInt(inst)) or opt.hoisted_set.isSet(@backingInt(inst)))) continue;
        defined.set(@backingInt(inst));
        if (opt.prepend_before.get(inst)) |prep_list| {
            for (prep_list.items) |prep| {
                defined.set(@backingInt(prep));
            }
        }
        switch (tags[@backingInt(inst)]) {
            .block, .loop => opt.markDefinedInLoop(opt.air.unwrapBlock(inst).body, defined),
            .dbg_inline_block => opt.markDefinedInLoop(opt.air.unwrapDbgBlock(inst).body, defined),
            .cond_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    opt.markDefinedInLoop(opt.getFoldedBranchBody(inst, fb), defined);
                    continue;
                }
                const cb = opt.air.unwrapCondBr(inst);
                opt.markDefinedInLoop(cb.then_body, defined);
                opt.markDefinedInLoop(cb.else_body, defined);
            },
            .switch_br, .loop_switch_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    opt.markDefinedInLoop(opt.getFoldedBranchBody(inst, fb), defined);
                    continue;
                }
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| opt.markDefinedInLoop(case.body, defined);
                const eb = it.elseBody();
                if (eb.len > 0) opt.markDefinedInLoop(eb, defined);
            },
            .@"try", .try_cold => opt.markDefinedInLoop(opt.air.unwrapTry(inst).else_body, defined),
            .try_ptr, .try_ptr_cold => opt.markDefinedInLoop(opt.air.unwrapTryPtr(inst).else_body, defined),
            else => {},
        }
    }
}

const InvariantCheckCtx = struct {
    defined: *const std.DynamicBitSetUnmanaged,
    all_outside: bool,
};

fn licmBody(opt: *ZestOpt, body: []const Air.Inst.Index) Allocator.Error!void {
    for (body) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and
            (opt.dead.isSet(@backingInt(inst)) or opt.hoisted_set.isSet(@backingInt(inst)))) continue;
        switch (opt.air.instructions.items(.tag)[@backingInt(inst)]) {
            .loop => {
                const loop_body = opt.air.unwrapBlock(inst).body;
                // Compute all instructions defined inside this loop.
                var defined = try std.DynamicBitSetUnmanaged.initEmpty(opt.gpa, opt.air.instructions.len);
                defer defined.deinit(opt.gpa);
                opt.markDefinedInLoop(loop_body, &defined);

                var hoisted_list: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer hoisted_list.deinit(opt.gpa);

                var hoisted_slice_ptrs: std.AutoHashMapUnmanaged(Air.Inst.Ref, Air.Inst.Ref) = .empty;
                defer hoisted_slice_ptrs.deinit(opt.gpa);

                try opt.hoistFromLoopBody(loop_body, &defined, &hoisted_list, &hoisted_slice_ptrs);
                if (hoisted_list.items.len > 0) {
                    try opt.hoisted_for_loop.put(opt.gpa, inst, hoisted_list);
                    opt.any_structural_change = true;
                } else {
                    hoisted_list.deinit(opt.gpa);
                }

                // Recurse into nested loops inside this loop.
                try opt.licmBody(loop_body);
            },
            .block => try opt.licmBody(opt.air.unwrapBlock(inst).body),
            .dbg_inline_block => try opt.licmBody(opt.air.unwrapDbgBlock(inst).body),
            .cond_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    try opt.licmBody(opt.getFoldedBranchBody(inst, fb));
                    continue;
                }
                const cb = opt.air.unwrapCondBr(inst);
                try opt.licmBody(cb.then_body);
                try opt.licmBody(cb.else_body);
            },
            .switch_br, .loop_switch_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    try opt.licmBody(opt.getFoldedBranchBody(inst, fb));
                    continue;
                }
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try opt.licmBody(case.body);
                const eb = it.elseBody();
                if (eb.len > 0) try opt.licmBody(eb);
            },
            .@"try", .try_cold => try opt.licmBody(opt.air.unwrapTry(inst).else_body),
            .try_ptr, .try_ptr_cold => try opt.licmBody(opt.air.unwrapTryPtr(inst).else_body),
            else => {},
        }
    }
}

fn isRefOutsideLoop(ref: Air.Inst.Ref, defined: *const std.DynamicBitSetUnmanaged) bool {
    const idx = ref.toIndexAllowNone() orelse return true;
    if (@backingInt(idx) >= defined.bit_length) return true;
    return !defined.isSet(@backingInt(idx));
}

fn getOrHoistSlicePtr(
    opt: *ZestOpt,
    slice_ref: Air.Inst.Ref,
    defined: *const std.DynamicBitSetUnmanaged,
    hoisted_list: *std.ArrayListUnmanaged(Air.Inst.Index),
    hoisted_slice_ptrs: *std.AutoHashMapUnmanaged(Air.Inst.Ref, Air.Inst.Ref),
) Allocator.Error!Air.Inst.Ref {
    if (hoisted_slice_ptrs.get(slice_ref)) |existing| return existing;
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    opt.air.instructions = opt.air_instructions.slice();
    const slice_ty = opt.air.typeOf(slice_ref, ip);
    const ptr_ty = slice_ty.slicePtrFieldType(zcu);

    // If `slice_ref` is directly `.slice(ptr, len)` with `ptr` outside the loop
    // and matching `ptr_ty`, use `ptr` directly without emitting `.slice_ptr`!
    if (slice_ref.toIndexAllowNone()) |slice_idx| {
        if (opt.air.instructions.items(.tag)[@backingInt(slice_idx)] == .slice) {
            const extra = opt.air.extraData(Air.Bin, opt.air.instructions.items(.data)[@backingInt(slice_idx)].ty_pl.payload).data;
            if (isRefOutsideLoop(extra.lhs, defined) and
                opt.air.typeOf(extra.lhs, ip).toIntern() == ptr_ty.toIntern())
            {
                try hoisted_slice_ptrs.put(opt.gpa, slice_ref, extra.lhs);
                return extra.lhs;
            }
        }
    }

    const new_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(opt.air_instructions.len)));
    try opt.air_instructions.append(opt.gpa, .{
        .tag = .slice_ptr,
        .data = .{ .ty_op = .{ .ty = ptr_ty, .operand = slice_ref } },
    });
    opt.air.instructions = opt.air_instructions.slice();
    try hoisted_list.append(opt.gpa, new_idx);
    const ref = new_idx.toRef();
    try hoisted_slice_ptrs.put(opt.gpa, slice_ref, ref);
    return ref;
}

fn hoistFromLoopBody(
    opt: *ZestOpt,
    body: []const Air.Inst.Index,
    defined: *std.DynamicBitSetUnmanaged,
    hoisted_list: *std.ArrayListUnmanaged(Air.Inst.Index),
    hoisted_slice_ptrs: *std.AutoHashMapUnmanaged(Air.Inst.Ref, Air.Inst.Ref),
) Allocator.Error!void {
    for (body) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and
            (opt.dead.isSet(@backingInt(inst)) or opt.hoisted_set.isSet(@backingInt(inst)))) continue;
        const tag = opt.air.instructions.items(.tag)[@backingInt(inst)];

        // Lower slice indexing ops (`slice_elem_val`, `slice_elem_ptr`, `ptr_elem_val`,
        // `ptr_elem_ptr`, `ptr_add`, `ptr_sub`) on a loop-invariant slice to use a hoisted
        // `slice_ptr(s)` (or the underlying pointer of `.slice(p, l)`), eliminating 16-byte
        // `vmovdqu` slice copies on every iteration!
        if (tag == .slice_elem_val or tag == .ptr_elem_val) {
            const bin = opt.air.instructions.items(.data)[@backingInt(inst)].bin_op;
            if (isRefOutsideLoop(bin.lhs, defined)) {
                const zcu = opt.pt.zcu;
                const ip = &zcu.intern_pool;
                opt.air.instructions = opt.air_instructions.slice();
                const lhs_ty = opt.air.typeOf(bin.lhs, ip);
                if (lhs_ty.zigTypeTag(zcu) == .pointer and lhs_ty.ptrSize(zcu) == .slice) {
                    const ptr_ref = try opt.getOrHoistSlicePtr(bin.lhs, defined, hoisted_list, hoisted_slice_ptrs);
                    opt.air.instructions.items(.tag)[@backingInt(inst)] = .ptr_elem_val;
                    opt.air.instructions.items(.data)[@backingInt(inst)].bin_op.lhs = ptr_ref;
                    continue;
                }
            }
        } else if (tag == .slice_elem_ptr or tag == .ptr_elem_ptr or tag == .ptr_add or tag == .ptr_sub) {
            const payload = opt.air.instructions.items(.data)[@backingInt(inst)].ty_pl.payload;
            const lhs: Air.Inst.Ref = @fromBackingInt(@intCast(opt.air.extra.items[payload]));
            if (isRefOutsideLoop(lhs, defined)) {
                const zcu = opt.pt.zcu;
                const ip = &zcu.intern_pool;
                opt.air.instructions = opt.air_instructions.slice();
                const lhs_ty = opt.air.typeOf(lhs, ip);
                if (lhs_ty.zigTypeTag(zcu) == .pointer and lhs_ty.ptrSize(zcu) == .slice) {
                    const ptr_ref = try opt.getOrHoistSlicePtr(lhs, defined, hoisted_list, hoisted_slice_ptrs);
                    if (tag == .slice_elem_ptr) {
                        opt.air.instructions.items(.tag)[@backingInt(inst)] = .ptr_elem_ptr;
                    }
                    opt.air.extra.items[payload] = @backingInt(ptr_ref);
                    continue;
                }
            }
        }

        if (isLicmSafePure(tag) and !opt.prepend_before.contains(inst)) {
            if (opt.allOperandsOutsideLoop(inst, defined)) {
                opt.hoisted_set.set(@backingInt(inst));
                defined.unset(@backingInt(inst));
                try hoisted_list.append(opt.gpa, inst);
                continue;
            }
        }
        switch (tag) {
            .block, .loop => try opt.hoistFromLoopBody(opt.air.unwrapBlock(inst).body, defined, hoisted_list, hoisted_slice_ptrs),
            .dbg_inline_block => try opt.hoistFromLoopBody(opt.air.unwrapDbgBlock(inst).body, defined, hoisted_list, hoisted_slice_ptrs),
            .cond_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    try opt.hoistFromLoopBody(opt.getFoldedBranchBody(inst, fb), defined, hoisted_list, hoisted_slice_ptrs);
                    continue;
                }
                const cb = opt.air.unwrapCondBr(inst);
                try opt.hoistFromLoopBody(cb.then_body, defined, hoisted_list, hoisted_slice_ptrs);
                try opt.hoistFromLoopBody(cb.else_body, defined, hoisted_list, hoisted_slice_ptrs);
            },
            .switch_br, .loop_switch_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    try opt.hoistFromLoopBody(opt.getFoldedBranchBody(inst, fb), defined, hoisted_list, hoisted_slice_ptrs);
                    continue;
                }
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try opt.hoistFromLoopBody(case.body, defined, hoisted_list, hoisted_slice_ptrs);
                const eb = it.elseBody();
                if (eb.len > 0) try opt.hoistFromLoopBody(eb, defined, hoisted_list, hoisted_slice_ptrs);
            },
            // Intentionally do NOT hoist out of cold error paths (`try` / `try_ptr` else_body):
            // hoisting cold-path computations into a hot loop preheader adds dead work and
            // register pressure on the common non-error path.
            .@"try", .try_cold, .try_ptr, .try_ptr_cold => {},
            else => {},
        }
    }
}

fn allOperandsOutsideLoop(
    opt: *ZestOpt,
    inst: Air.Inst.Index,
    defined: *const std.DynamicBitSetUnmanaged,
) bool {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    switch (tags[@backingInt(inst)]) {
        .slice_ptr,
        .slice_len,
        .ptr_slice_ptr_ptr,
        .ptr_slice_len_ptr,
        .struct_field_ptr_index_0,
        .struct_field_ptr_index_1,
        .struct_field_ptr_index_2,
        .struct_field_ptr_index_3,
        .array_to_slice,
        .bit_cast,
        .ptr_cast,
        .trunc,
        .not,
        => {
            const ref = datas[@backingInt(inst)].ty_op.operand;
            return isRefOutsideLoop(ref, defined);
        },
        .struct_field_ptr, .agg_field_val => {
            const extra = opt.air.extraData(Air.StructField, datas[@backingInt(inst)].ty_pl.payload).data;
            return isRefOutsideLoop(extra.struct_operand, defined);
        },
        .add_wrap, .sub_wrap, .mul_wrap, .bit_and, .bit_or, .xor => {
            const bin = datas[@backingInt(inst)].bin_op;
            return isRefOutsideLoop(bin.lhs, defined) and isRefOutsideLoop(bin.rhs, defined);
        },
        .slice => {
            const extra = opt.air.extraData(Air.Bin, datas[@backingInt(inst)].ty_pl.payload).data;
            return isRefOutsideLoop(extra.lhs, defined) and isRefOutsideLoop(extra.rhs, defined);
        },
        else => return false,
    }
}

// ============================================================================
// Step 6: Compact Bodies in `air.extra`
// ============================================================================

fn buildCompactedBody(
    opt: *ZestOpt,
    orig_body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    // Copy original slice indices because recursing into child control-flow
    // instructions may append to `air.extra` and reallocate `air.extra.items`!
    const tmp = try opt.gpa.dupe(Air.Inst.Index, orig_body);
    defer opt.gpa.free(tmp);

    for (tmp) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and
            (opt.dead.isSet(@backingInt(inst)) or opt.hoisted_set.isSet(@backingInt(inst)))) continue;

        // If this is a flattened single-exit `.block`, splice its compacted body directly inline!
        if (@backingInt(inst) < opt.flattened_blocks.bit_length and
            opt.flattened_blocks.isSet(@backingInt(inst)))
        {
            try opt.buildCompactedBody(opt.air.unwrapBlock(inst).body, out);
            continue;
        }

        // If this is a folded constant `cond_br` or `switch_br`, splice its taken branch inline!
        if (opt.folded_branches.get(inst)) |fb| {
            try opt.buildCompactedBody(opt.getFoldedBranchBody(inst, fb), out);
            continue;
        }

        // If this is a `.loop` with hoisted instructions, emit them right before `.loop`!
        if (opt.hoisted_for_loop.get(inst)) |hoisted| {
            try out.appendSlice(opt.gpa, hoisted.items);
        }

        // If newly synthesized instructions must precede `inst`, emit them now!
        if (opt.prepend_before.get(inst)) |prep_list| {
            try out.appendSlice(opt.gpa, prep_list.items);
        }

        // Recursively compact child bodies of control-flow instructions.
        try opt.compactChildBodies(inst);

        try out.append(opt.gpa, inst);
    }
}

fn compactMainBody(opt: *ZestOpt) Allocator.Error!void {
    const main_idx = opt.air.extra.items[@backingInt(Air.ExtraIndex.main_block)];
    const main_extra = opt.air.extraData(Air.Block, main_idx);
    const orig_body: []const Air.Inst.Index = @ptrCast(opt.air.extra.items[main_extra.end..][0..main_extra.data.body_len]);

    var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer new_body.deinit(opt.gpa);
    try opt.buildCompactedBody(orig_body, &new_body);

    const new_payload = try opt.appendBlockExtra(new_body.items);
    opt.air.extra.items[@backingInt(Air.ExtraIndex.main_block)] = new_payload;
}

fn appendBlockExtra(opt: *ZestOpt, body: []const Air.Inst.Index) Allocator.Error!u32 {
    const start: u32 = @intCast(opt.air.extra.items.len);
    try opt.air.extra.ensureUnusedCapacity(opt.gpa, 1 + body.len);
    opt.air.extra.appendAssumeCapacity(@intCast(body.len));
    opt.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
    return start;
}

fn compactChildBodies(opt: *ZestOpt, inst: Air.Inst.Index) Allocator.Error!void {
    const tag = opt.air.instructions.items(.tag)[@backingInt(inst)];
    switch (tag) {
        .block, .loop => {
            const orig_body = opt.air.unwrapBlock(inst).body;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(opt.gpa);
            try opt.buildCompactedBody(orig_body, &new_body);
            const new_payload = try opt.appendBlockExtra(new_body.items);
            opt.air.instructions.items(.data)[@backingInt(inst)].ty_pl.payload = new_payload;
        },
        .dbg_inline_block => {
            const unwrapped = opt.air.unwrapDbgBlock(inst);
            const func = unwrapped.func;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(opt.gpa);
            try opt.buildCompactedBody(unwrapped.body, &new_body);
            const start: u32 = @intCast(opt.air.extra.items.len);
            try opt.air.extra.ensureUnusedCapacity(opt.gpa, 2 + new_body.items.len);
            opt.air.extra.appendAssumeCapacity(@backingInt(func));
            opt.air.extra.appendAssumeCapacity(@intCast(new_body.items.len));
            opt.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body.items));
            opt.air.instructions.items(.data)[@backingInt(inst)].ty_pl.payload = start;
        },
        .@"try", .try_cold => {
            const orig_body = opt.air.unwrapTry(inst).else_body;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(opt.gpa);
            try opt.buildCompactedBody(orig_body, &new_body);
            const new_payload = try opt.appendBlockExtra(new_body.items);
            opt.air.instructions.items(.data)[@backingInt(inst)].pl_op.payload = new_payload;
        },
        .try_ptr, .try_ptr_cold => {
            const unwrapped = opt.air.unwrapTryPtr(inst);
            const ptr = unwrapped.error_union_ptr;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(opt.gpa);
            try opt.buildCompactedBody(unwrapped.else_body, &new_body);
            const start: u32 = @intCast(opt.air.extra.items.len);
            try opt.air.extra.ensureUnusedCapacity(opt.gpa, 2 + new_body.items.len);
            opt.air.extra.appendAssumeCapacity(@backingInt(ptr));
            opt.air.extra.appendAssumeCapacity(@intCast(new_body.items.len));
            opt.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body.items));
            opt.air.instructions.items(.data)[@backingInt(inst)].ty_pl.payload = start;
        },
        .cond_br => {
            const old_payload = opt.air.instructions.items(.data)[@backingInt(inst)].pl_op.payload;
            const header = opt.air.extraData(Air.CondBr, old_payload);
            const hints = header.data.branch_hints;
            const orig_then: []const Air.Inst.Index = @ptrCast(opt.air.extra.items[header.end..][0..header.data.then_body_len]);
            const orig_else: []const Air.Inst.Index = @ptrCast(opt.air.extra.items[header.end + header.data.then_body_len ..][0..header.data.else_body_len]);

            // Copy `orig_else` before compacting `orig_then` (which may reallocate `air.extra`).
            const else_copy = try opt.gpa.dupe(Air.Inst.Index, orig_else);
            defer opt.gpa.free(else_copy);

            var new_then: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_then.deinit(opt.gpa);
            try opt.buildCompactedBody(orig_then, &new_then);

            var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_else.deinit(opt.gpa);
            try opt.buildCompactedBody(else_copy, &new_else);

            const start: u32 = @intCast(opt.air.extra.items.len);
            try opt.air.extra.ensureUnusedCapacity(opt.gpa, 3 + new_then.items.len + new_else.items.len);
            opt.air.extra.appendAssumeCapacity(@intCast(new_then.items.len));
            opt.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
            opt.air.extra.appendAssumeCapacity(@bitCast(hints));
            opt.air.extra.appendSliceAssumeCapacity(@ptrCast(new_then.items));
            opt.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
            opt.air.instructions.items(.data)[@backingInt(inst)].pl_op.payload = start;
        },
        .switch_br, .loop_switch_br => {
            const sw = opt.air.unwrapSwitch(inst);
            const cases_len = sw.cases_len;
            const hint_bag_count = @divCeil(cases_len + 1, 10);

            // Snapshot branch hints, case headers/items/ranges/bodies, and else body
            // before recursing (which may reallocate `air.extra`).
            const hints_copy = try opt.gpa.dupe(u32, opt.air.extra.items[sw.branch_hints_start..][0..hint_bag_count]);
            defer opt.gpa.free(hints_copy);

            const SavedCase = struct {
                items: []Air.Inst.Ref,
                ranges: [][2]Air.Inst.Ref,
                body: []Air.Inst.Index,
            };
            const saved_cases = try opt.gpa.alloc(SavedCase, cases_len);
            var saved_count: usize = 0;
            defer {
                for (saved_cases[0..saved_count]) |sc| {
                    opt.gpa.free(sc.items);
                    opt.gpa.free(sc.ranges);
                    opt.gpa.free(sc.body);
                }
                opt.gpa.free(saved_cases);
            }

            var it = sw.iterateCases();
            while (it.next()) |case| {
                const items_copy = try opt.gpa.dupe(Air.Inst.Ref, case.items);
                errdefer opt.gpa.free(items_copy);
                const ranges_copy = try opt.gpa.dupe([2]Air.Inst.Ref, case.ranges);
                errdefer opt.gpa.free(ranges_copy);
                const body_copy = try opt.gpa.dupe(Air.Inst.Index, case.body);
                saved_cases[saved_count] = .{
                    .items = items_copy,
                    .ranges = ranges_copy,
                    .body = body_copy,
                };
                saved_count += 1;
            }
            const else_copy = try opt.gpa.dupe(Air.Inst.Index, it.elseBody());
            defer opt.gpa.free(else_copy);

            // Compact each case body and else body.
            const new_case_bodies = try opt.gpa.alloc(std.ArrayListUnmanaged(Air.Inst.Index), cases_len);
            var built_count: usize = 0;
            defer {
                for (new_case_bodies[0..built_count]) |*b| b.deinit(opt.gpa);
                opt.gpa.free(new_case_bodies);
            }
            for (saved_cases) |sc| {
                var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer nb.deinit(opt.gpa);
                try opt.buildCompactedBody(sc.body, &nb);
                new_case_bodies[built_count] = nb;
                built_count += 1;
            }

            var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_else.deinit(opt.gpa);
            if (else_copy.len > 0) {
                try opt.buildCompactedBody(else_copy, &new_else);
            }

            // Append new SwitchBr payload to `air.extra`.
            const start: u32 = @intCast(opt.air.extra.items.len);
            try opt.air.extra.append(opt.gpa, cases_len);
            try opt.air.extra.append(opt.gpa, @intCast(new_else.items.len));
            try opt.air.extra.appendSlice(opt.gpa, hints_copy);
            for (saved_cases, new_case_bodies) |sc, nb| {
                try opt.air.extra.append(opt.gpa, @intCast(sc.items.len));
                try opt.air.extra.append(opt.gpa, @intCast(sc.ranges.len));
                try opt.air.extra.append(opt.gpa, @intCast(nb.items.len));
                try opt.air.extra.appendSlice(opt.gpa, @ptrCast(sc.items));
                for (sc.ranges) |r| {
                    try opt.air.extra.append(opt.gpa, @backingInt(r[0]));
                    try opt.air.extra.append(opt.gpa, @backingInt(r[1]));
                }
                try opt.air.extra.appendSlice(opt.gpa, @ptrCast(nb.items));
            }
            try opt.air.extra.appendSlice(opt.gpa, @ptrCast(new_else.items));
            opt.air.instructions.items(.data)[@backingInt(inst)].pl_op.payload = start;
        },
        else => {},
    }
}

// ============================================================================
// Exhaustive Operand Visitor (matches `Air.Liveness.analyzeInst` 1-to-1)
// ============================================================================

fn forEachOperand(
    opt: *ZestOpt,
    inst: Air.Inst.Index,
    comptime cb: fn (*ZestOpt, *Air.Inst.Ref) void,
) void {
    forEachOperandAir(opt.pt.zcu, opt.air, inst, opt, cb);
}

fn forEachOperandAir(
    zcu: *const Zcu,
    air: *Air,
    inst: Air.Inst.Index,
    ctx: anytype,
    comptime cb: fn (@TypeOf(ctx), *Air.Inst.Ref) void,
) void {
    const ip = &zcu.intern_pool;
    const tag = air.instructions.items(.tag)[@backingInt(inst)];
    const data_ptr = &air.instructions.items(.data)[@backingInt(inst)];

    switch (tag) {
        .add,
        .add_safe,
        .add_optimized,
        .add_wrap,
        .add_sat,
        .sub,
        .sub_safe,
        .sub_optimized,
        .sub_wrap,
        .sub_sat,
        .mul,
        .mul_safe,
        .mul_optimized,
        .mul_wrap,
        .mul_sat,
        .div_float,
        .div_float_optimized,
        .div_trunc,
        .div_trunc_optimized,
        .div_floor,
        .div_floor_optimized,
        .div_exact,
        .div_exact_optimized,
        .div_ceil,
        .div_ceil_optimized,
        .rem,
        .rem_optimized,
        .mod,
        .mod_optimized,
        .bit_and,
        .bit_or,
        .xor,
        .cmp_lt,
        .cmp_lt_optimized,
        .cmp_lte,
        .cmp_lte_optimized,
        .cmp_eq,
        .cmp_eq_optimized,
        .cmp_gte,
        .cmp_gte_optimized,
        .cmp_gt,
        .cmp_gt_optimized,
        .cmp_neq,
        .cmp_neq_optimized,
        .store,
        .store_safe,
        .array_elem_val,
        .slice_elem_val,
        .ptr_elem_val,
        .shl,
        .shl_exact,
        .shl_sat,
        .shr,
        .shr_exact,
        .atomic_store_unordered,
        .atomic_store_monotonic,
        .atomic_store_release,
        .atomic_store_seq_cst,
        .set_union_tag,
        .min,
        .max,
        .memset,
        .memset_safe,
        .memcpy,
        .memmove,
        .legalize_vec_elem_val,
        => {
            cb(ctx, &data_ptr.bin_op.lhs);
            cb(ctx, &data_ptr.bin_op.rhs);
        },

        .arg,
        .alloc,
        .ret_ptr,
        .breakpoint,
        .dbg_stmt,
        .dbg_empty_stmt,
        .ret_addr,
        .frame_addr,
        .wasm_memory_size,
        .err_return_trace,
        .save_err_return_trace_index,
        .runtime_nav_ptr,
        .c_va_start,
        .work_item_id,
        .work_group_size,
        .work_group_id,
        .trap,
        .unreach,
        .block,
        .dbg_inline_block,
        .loop,
        .repeat,
        => {},

        .inferred_alloc, .inferred_alloc_comptime => unreachable,

        .not,
        .bit_cast,
        .bit_cast_safe,
        .ptr_cast,
        .ptr_from_int,
        .int_from_ptr,
        .error_cast,
        .error_from_int,
        .int_from_error,
        .union_from_enum,
        .load,
        .fpext,
        .fptrunc,
        .int_cast,
        .int_cast_safe,
        .trunc,
        .optional_payload,
        .optional_payload_ptr,
        .optional_payload_ptr_set,
        .errunion_payload_ptr_set,
        .wrap_optional,
        .unwrap_errunion_payload,
        .unwrap_errunion_err,
        .unwrap_errunion_payload_ptr,
        .unwrap_errunion_err_ptr,
        .wrap_errunion_payload,
        .wrap_errunion_err,
        .slice_ptr,
        .slice_len,
        .ptr_slice_len_ptr,
        .ptr_slice_ptr_ptr,
        .struct_field_ptr_index_0,
        .struct_field_ptr_index_1,
        .struct_field_ptr_index_2,
        .struct_field_ptr_index_3,
        .array_to_slice,
        .array_to_vector,
        .int_from_float,
        .int_from_float_optimized,
        .int_from_float_safe,
        .int_from_float_optimized_safe,
        .float_from_int,
        .get_union_tag,
        .clz,
        .ctz,
        .popcount,
        .byte_swap,
        .bit_reverse,
        .splat,
        .error_set_has_value,
        .addrspace_cast,
        .c_va_arg,
        .c_va_copy,
        .abs,
        => {
            cb(ctx, &data_ptr.ty_op.operand);
        },

        .is_null,
        .is_non_null,
        .is_null_ptr,
        .is_non_null_ptr,
        .is_err,
        .is_non_err,
        .is_err_ptr,
        .is_non_err_ptr,
        .is_named_enum_value,
        .tag_name,
        .error_name,
        .sqrt,
        .sin,
        .cos,
        .tan,
        .exp,
        .exp2,
        .log,
        .log2,
        .log10,
        .floor,
        .ceil,
        .round,
        .trunc_float,
        .neg,
        .neg_optimized,
        .cmp_lte_errors_len,
        .set_err_return_trace,
        .c_va_end,
        .ret,
        .ret_safe,
        .ret_load,
        => {
            cb(ctx, &data_ptr.un_op);
        },

        .add_with_overflow,
        .sub_with_overflow,
        .mul_with_overflow,
        .shl_with_overflow,
        .ptr_add,
        .ptr_sub,
        .ptr_elem_ptr,
        .slice_elem_ptr,
        .slice,
        => {
            const payload = data_ptr.ty_pl.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(air.extra.items[payload..][0..2]);
            cb(ctx, &refs[0]);
            cb(ctx, &refs[1]);
        },

        .dbg_var_ptr,
        .dbg_var_val,
        .dbg_arg_inline,
        .cond_br,
        .switch_br,
        .loop_switch_br,
        .@"try",
        .try_cold,
        .wasm_memory_grow,
        => {
            cb(ctx, &data_ptr.pl_op.operand);
        },

        .try_ptr, .try_ptr_cold => {
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload]);
            cb(ctx, ref_ptr);
        },

        .prefetch => {
            cb(ctx, &data_ptr.prefetch.ptr);
        },

        .call, .call_always_tail, .call_never_tail, .call_never_inline => {
            cb(ctx, &data_ptr.pl_op.operand);
            const payload = data_ptr.pl_op.payload;
            const args_len = air.extra.items[payload];
            const args: []Air.Inst.Ref = @ptrCast(air.extra.items[payload + 1 ..][0..args_len]);
            for (args) |*arg| cb(ctx, arg);
        },

        .select, .mul_add, .legalize_vec_store_elem => {
            cb(ctx, &data_ptr.pl_op.operand);
            const payload = data_ptr.pl_op.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(air.extra.items[payload..][0..2]);
            cb(ctx, &refs[0]);
            cb(ctx, &refs[1]);
        },

        .shuffle_one => {
            const mask_len: u32 = data_ptr.ty_pl.ty.vectorLen(zcu);
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload + mask_len]);
            cb(ctx, ref_ptr);
        },

        .shuffle_two => {
            const mask_len: u32 = data_ptr.ty_pl.ty.vectorLen(zcu);
            const payload = data_ptr.ty_pl.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(air.extra.items[payload + mask_len ..][0..2]);
            cb(ctx, &refs[0]);
            cb(ctx, &refs[1]);
        },

        .reduce, .reduce_optimized => {
            cb(ctx, &data_ptr.reduce.operand);
        },

        .cmp_vector, .cmp_vector_optimized => {
            // Air.VectorCmp = { lhs: Inst.Ref, rhs: Inst.Ref, op: CompareOperator }
            const payload = data_ptr.ty_pl.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(air.extra.items[payload..][0..2]);
            cb(ctx, &refs[0]);
            cb(ctx, &refs[1]);
        },

        .aggregate_init => {
            const ty_pl = data_ptr.ty_pl;
            const len = @as(usize, @intCast(ty_pl.ty.arrayLenIp(ip)));
            const elems: []Air.Inst.Ref = @ptrCast(air.extra.items[ty_pl.payload..][0..len]);
            for (elems) |*e| cb(ctx, e);
        },

        .union_init => {
            // Air.UnionInit = { field_index: u32, init: Inst.Ref }
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload + 1]);
            cb(ctx, ref_ptr);
        },

        .struct_field_ptr, .agg_field_val, .spirv_runtime_array_len => {
            // Air.StructField = { struct_operand: Inst.Ref, field_index: u32 }
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload]);
            cb(ctx, ref_ptr);
        },

        .field_parent_ptr => {
            // Air.FieldParentPtr = { field_ptr: Inst.Ref, field_index: u32 }
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload]);
            cb(ctx, ref_ptr);
        },

        .cmpxchg_strong, .cmpxchg_weak => {
            // Air.Cmpxchg = { ptr: Inst.Ref, expected_value: Inst.Ref, new_value: Inst.Ref, ... }
            const payload = data_ptr.ty_pl.payload;
            const refs: *[3]Air.Inst.Ref = @ptrCast(air.extra.items[payload..][0..3]);
            cb(ctx, &refs[0]);
            cb(ctx, &refs[1]);
            cb(ctx, &refs[2]);
        },

        .atomic_load => {
            cb(ctx, &data_ptr.atomic_load.ptr);
        },

        .atomic_rmw => {
            // pl_op.operand = ptr; extra Air.AtomicRmw = { operand: Inst.Ref, ... }
            cb(ctx, &data_ptr.pl_op.operand);
            const payload = data_ptr.pl_op.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[payload]);
            cb(ctx, ref_ptr);
        },

        .br, .switch_dispatch => {
            cb(ctx, &data_ptr.br.operand);
        },

        .assembly => {
            const unwrapped = air.unwrapAsm(inst);
            // Outputs and inputs are stored in `air.extra.items` right after `Air.Asm` header.
            const payload = data_ptr.ty_pl.payload;
            const extra_hdr = air.extraData(Air.Asm, payload);
            var extra_i = extra_hdr.end;
            for (0..unwrapped.outputs.len) |_| {
                const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[extra_i]);
                if (ref_ptr.* != .none) cb(ctx, ref_ptr);
                extra_i += 1;
            }
            for (0..unwrapped.inputs.len) |_| {
                const ref_ptr: *Air.Inst.Ref = @ptrCast(&air.extra.items[extra_i]);
                cb(ctx, ref_ptr);
                extra_i += 1;
            }
        },

        .legalize_compiler_rt_call => {
            const payload = data_ptr.legalize_compiler_rt_call.payload;
            const args_len = air.extra.items[payload];
            const args: []Air.Inst.Ref = @ptrCast(air.extra.items[payload + 1 ..][0..args_len]);
            for (args) |*arg| cb(ctx, arg);
        },
    }
}


// ============================================================================
// Single-Exit `.block` Flattening Helpers
// ============================================================================

fn canFlattenSingleExitBlock(
    opt: *const ZestOpt,
    blk_inst: Air.Inst.Index,
    blk_body: []const Air.Inst.Index,
) bool {
    if (blk_body.len == 0) return false;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    const last = blk_body[blk_body.len - 1];
    if (tags[@backingInt(last)] != .br) return false;
    if (datas[@backingInt(last)].br.block_inst != blk_inst) return false;
    return !opt.hasBrTargeting(blk_body[0 .. blk_body.len - 1], blk_inst);
}

fn hasBrTargeting(
    opt: *const ZestOpt,
    body: []const Air.Inst.Index,
    target_blk: Air.Inst.Index,
) bool {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .br => {
                if (datas[@backingInt(inst)].br.block_inst == target_blk) return true;
            },
            .block, .loop => {
                if (opt.hasBrTargeting(opt.air.unwrapBlock(inst).body, target_blk)) return true;
            },
            .dbg_inline_block => {
                if (opt.hasBrTargeting(opt.air.unwrapDbgBlock(inst).body, target_blk)) return true;
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                if (opt.hasBrTargeting(cb.then_body, target_blk)) return true;
                if (opt.hasBrTargeting(cb.else_body, target_blk)) return true;
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (opt.hasBrTargeting(case.body, target_blk)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and opt.hasBrTargeting(eb, target_blk)) return true;
            },
            .@"try", .try_cold => {
                if (opt.hasBrTargeting(opt.air.unwrapTry(inst).else_body, target_blk)) return true;
            },
            .try_ptr, .try_ptr_cold => {
                if (opt.hasBrTargeting(opt.air.unwrapTryPtr(inst).else_body, target_blk)) return true;
            },
            else => {},
        }
    }
    return false;
}

// ============================================================================
// AIR-Level Small Function Inlining
// ============================================================================

const MAX_INLINE_INSTS: usize = 96;
const MAX_CONST_ARG_INLINE_INSTS: usize = 256;
const MAX_INLINE_DEPTH: usize = 3;
const MAX_INLINE_GROWTH: usize = 1024;
const MAX_PREPARE_DEPTH: u32 = 4;

threadlocal var prepare_depth: u32 = 0;

pub const CachedAir = struct {
    air: Air,
    /// Number of non-debug AIR instructions in `air` (excludes `dbg_*` which are stripped on inline).
    non_dbg_len: u32,
    /// Number of arguments at a `.call` site (`fn_info.param_types.len`, including OPV params).
    call_arg_count: u32,
    /// For each `.arg` instruction in `air` (non-OPV params in order), its index into `call.args`.
    arg_param_indices: []u32,
    /// Expected type for each `.arg` instruction in `air` (parallel to `arg_param_indices`).
    arg_types: []InternPool.Index,
    ret_ty: InternPool.Index,
    /// If `ret_ty` is a one-possible-value type (e.g. `void`, `struct {}`), that interned value.
    ret_opv: ?InternPool.Index,

    fn deinit(self: *CachedAir, gpa: Allocator) void {
        self.air.deinit(gpa);
        gpa.free(self.arg_param_indices);
        gpa.free(self.arg_types);
        gpa.destroy(self);
    }
};

pub const DeferredCodegen = struct {
    func_index: InternPool.Index,
    air: Air,
};

pub const InlineCache = struct {
    mutex: std.Io.Mutex,
    entries: std.AutoHashMapUnmanaged(InternPool.Index, ?*const CachedAir),
    all_allocs: std.ArrayListUnmanaged(*CachedAir),
    /// Functions analyzed while `zcu.analysis_in_progress` was non-empty (e.g. inferred error set
    /// functions triggered mid-Sema). Their inline-cache preparation & codegen dispatch is deferred
    /// until `analysis_in_progress` returns to 0 on the Sema thread.
    deferred_codegen: std.ArrayListUnmanaged(DeferredCodegen),

    pub const empty: InlineCache = .{
        .mutex = .init,
        .entries = .empty,
        .all_allocs = .empty,
        .deferred_codegen = .empty,
    };

    pub fn deinit(self: *InlineCache, gpa: Allocator) void {
        for (self.all_allocs.items) |entry| {
            entry.deinit(gpa);
        }
        self.all_allocs.deinit(gpa);
        self.entries.deinit(gpa);
        for (self.deferred_codegen.items) |*entry| {
            entry.air.deinit(gpa);
        }
        self.deferred_codegen.deinit(gpa);
    }

    pub fn contains(self: *InlineCache, io: std.Io, func_index: InternPool.Index) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.entries.contains(func_index);
    }

    pub fn get(self: *InlineCache, io: std.Io, func_index: InternPool.Index) ?*const CachedAir {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.entries.get(func_index) orelse null;
    }

    pub fn put(self: *InlineCache, io: std.Io, gpa: Allocator, func_index: InternPool.Index, cached: ?*CachedAir) Allocator.Error!void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (cached) |c| {
            try self.all_allocs.append(gpa, c);
        }
        try self.entries.put(gpa, func_index, cached);
    }
};

/// Caches `func_index`'s AIR in `zcu.zest_inline_cache` if eligible (Step 1 of `prepareInlineCache`).
/// Safe to call even while `zcu.analysis_in_progress` is non-empty.
pub fn cacheFuncAir(pt: Zcu.PerThread, func_index: InternPool.Index, air: *const Air) Zcu.SemaError!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const io = zcu.comp.io;

    const func = zcu.funcInfo(func_index);
    const mod = zcu.fileByIndex(zcu.navFileScopeIndex(func.owner_nav)).mod orelse return;
    if (mod.optimize_mode == .debug) return;

    if (!zcu.zest_inline_cache.contains(io, func_index)) {
        const cached = try maybeCloneCalleeAir(pt, func_index, air);
        try zcu.zest_inline_cache.put(io, gpa, func_index, cached);
    }
}

/// Called on the Sema thread in `Zcu.PerThread.analyzeFuncBody` (or `flushDeferredZestCodegen`)
/// before dispatching codegen.
/// 1. Caches `func_index`'s AIR if it is a small inlineable candidate.
/// 2. Eagerly ensures direct small candidate callees are analyzed so their AIR is in the cache
///    before this caller's codegen worker runs.
pub fn prepareInlineCache(pt: Zcu.PerThread, func_index: InternPool.Index, air: *const Air) Zcu.SemaError!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const io = zcu.comp.io;

    const func = zcu.funcInfo(func_index);
    const mod = zcu.fileByIndex(zcu.navFileScopeIndex(func.owner_nav)).mod orelse return;
    if (mod.optimize_mode == .debug) return;

    // Step 1: Cache `func_index` itself if eligible (or record `null` sentinel so we don't re-check).
    try cacheFuncAir(pt, func_index, air);

    // Step 2: Eagerly analyze direct callees if we are not nested inside an in-progress Sema
    // dependency chain and within the recursion cap.
    if (zcu.analysis_in_progress.count() != 0) return;
    if (prepare_depth >= MAX_PREPARE_DEPTH) return;

    prepare_depth += 1;
    defer prepare_depth -= 1;

    var callees: std.ArrayListUnmanaged(InternPool.Index) = .empty;
    defer callees.deinit(gpa);
    try collectDirectCallTargets(zcu, func_index, air, air.getMainBody(), &callees);

    for (callees.items) |callee_func_index| {
        if (zcu.zest_inline_cache.contains(io, callee_func_index)) continue;
        if (zcu.analysis_in_progress.contains(.wrap(.{ .func = callee_func_index }))) continue;

        pt.ensureFuncBodyUpToDate(callee_func_index, null) catch |err| switch (err) {
            error.AnalysisFail => continue,
            error.OutOfMemory => return error.OutOfMemory,
            error.Canceled => return error.Canceled,
        };
    }
}

fn isCandidateCalleeFunc(zcu: *Zcu, callee_func_index: InternPool.Index) bool {
    const ip = &zcu.intern_pool;
    const key = ip.indexToKey(callee_func_index);
    if (key != .func) return false;
    const f = key.func;
    if (f.ty != f.uncoerced_ty) return false;
    const ty_key = ip.indexToKey(f.ty);
    if (ty_key != .func_type) return false;
    const fn_info = ty_key.func_type;
    if (fn_info.cc != .auto) return false;
    if (fn_info.is_var_args) return false;
    if (fn_info.is_noinline) return false;
    if (fn_info.return_type == .noreturn_type) return false;
    const callee_mod = zcu.fileByIndex(zcu.navFileScopeIndex(f.owner_nav)).mod orelse return false;
    if (callee_mod.optimize_mode == .debug) return false;
    return true;
}

fn collectDirectCallTargets(
    zcu: *Zcu,
    self_func: InternPool.Index,
    air: *const Air,
    body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(InternPool.Index),
) Allocator.Error!void {
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .call => {
                const call = air.unwrapCall(inst);
                if (call.callee.toInterned()) |ip_idx| {
                    if (ip_idx != self_func and isCandidateCalleeFunc(zcu, ip_idx)) {
                        var dup = false;
                        for (out.items) |existing| {
                            if (existing == ip_idx) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) try out.append(zcu.gpa, ip_idx);
                    }
                }
            },
            .block, .loop => try collectDirectCallTargets(zcu, self_func, air, air.unwrapBlock(inst).body, out),
            .dbg_inline_block => try collectDirectCallTargets(zcu, self_func, air, air.unwrapDbgBlock(inst).body, out),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                try collectDirectCallTargets(zcu, self_func, air, cb.then_body, out);
                try collectDirectCallTargets(zcu, self_func, air, cb.else_body, out);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try collectDirectCallTargets(zcu, self_func, air, case.body, out);
                const eb = it.elseBody();
                if (eb.len > 0) try collectDirectCallTargets(zcu, self_func, air, eb, out);
            },
            .@"try", .try_cold => try collectDirectCallTargets(zcu, self_func, air, air.unwrapTry(inst).else_body, out),
            .try_ptr, .try_ptr_cold => try collectDirectCallTargets(zcu, self_func, air, air.unwrapTryPtr(inst).else_body, out),
            else => {},
        }
    }
    _ = ip;
}

fn isTagCloneableForInline(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        // Forbidden / frame-dependent / exotic payloads we skip inlining:
        .err_return_trace,
        .save_err_return_trace_index,
        .set_err_return_trace,
        .ret_addr,
        .frame_addr,
        .c_va_start,
        .c_va_arg,
        .c_va_copy,
        .c_va_end,
        .call_always_tail,
        .assembly,
        .cmpxchg_strong,
        .cmpxchg_weak,
        .atomic_rmw,
        .shuffle_one,
        .shuffle_two,
        .cmp_vector,
        .cmp_vector_optimized,
        .reduce,
        .reduce_optimized,
        .array_to_vector,
        .legalize_compiler_rt_call,
        .inferred_alloc,
        .inferred_alloc_comptime,
        => false,
        else => true,
    };
}

fn checkBodyInlineable(
    air: *const Air,
    body: []const Air.Inst.Index,
    self_func: InternPool.Index,
    arg_count: *usize,
    ret_count: *usize,
) bool {
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        const tag = tags[@backingInt(inst)];
        if (!isTagCloneableForInline(tag)) return false;
        switch (tag) {
            .arg => arg_count.* += 1,
            .ret, .ret_safe, .ret_load => ret_count.* += 1,
            .call, .call_never_tail, .call_never_inline => {
                const call = air.unwrapCall(inst);
                if (call.callee.toInterned()) |ip_idx| {
                    if (ip_idx == self_func) return false; // direct recursion
                }
            },
            .block, .loop => {
                if (!checkBodyInlineable(air, air.unwrapBlock(inst).body, self_func, arg_count, ret_count)) return false;
            },
            .dbg_inline_block => {
                if (!checkBodyInlineable(air, air.unwrapDbgBlock(inst).body, self_func, arg_count, ret_count)) return false;
            },
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                if (!checkBodyInlineable(air, cb.then_body, self_func, arg_count, ret_count)) return false;
                if (!checkBodyInlineable(air, cb.else_body, self_func, arg_count, ret_count)) return false;
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (!checkBodyInlineable(air, case.body, self_func, arg_count, ret_count)) return false;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and !checkBodyInlineable(air, eb, self_func, arg_count, ret_count)) return false;
            },
            .@"try", .try_cold => {
                if (!checkBodyInlineable(air, air.unwrapTry(inst).else_body, self_func, arg_count, ret_count)) return false;
            },
            .try_ptr, .try_ptr_cold => {
                if (!checkBodyInlineable(air, air.unwrapTryPtr(inst).else_body, self_func, arg_count, ret_count)) return false;
            },
            else => {},
        }
    }
    return true;
}

fn maybeCloneCalleeAir(pt: Zcu.PerThread, func_index: InternPool.Index, air: *const Air) Zcu.SemaError!?*CachedAir {
    const zcu = pt.zcu;
    if (!isCandidateCalleeFunc(zcu, func_index)) return null;
    if (air.instructions.len == 0) return null;

    var non_dbg_len: usize = 0;
    for (air.instructions.items(.tag)) |t| {
        switch (t) {
            .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {},
            else => non_dbg_len += 1,
        }
    }
    if (non_dbg_len == 0 or non_dbg_len > MAX_CONST_ARG_INLINE_INSTS) return null;

    var arg_count: usize = 0;
    var ret_count: usize = 0;
    if (!checkBodyInlineable(air, air.getMainBody(), func_index, &arg_count, &ret_count)) return null;
    // A non-noreturn `.block` MUST be targeted by at least one `.br` (from a callee `.ret`/`.ret_safe`/`.ret_load`),
    // otherwise `Air.Liveness` rejects it as an unterminated block. Skip callees whose body never returns
    // (e.g. `std.process.cleanExit` in Release mode, which has return type `void` but ends in `exit(0)`).
    if (ret_count == 0) return null;

    const ip = &zcu.intern_pool;
    const fn_info = ip.indexToKey(ip.indexToKey(func_index).func.ty).func_type;
    const param_types = fn_info.param_types.get(ip);

    // Count non-OPV (non-one-possible-value) parameters. `PerThread.analyzeFuncBody` emits `.arg`
    // instructions only for non-OPV params, whereas `.call` sites pass all `param_types.len` args.
    var non_opv_count: usize = 0;
    for (param_types) |pt_ip| {
        const pty: Type = .fromInterned(pt_ip);
        if (pty.isGenericPoison()) return null;
        if (pty.classify(zcu) != .one_possible_value) {
            non_opv_count += 1;
        }
    }
    if (arg_count != non_opv_count) return null;

    const ret_type: Type = .fromInterned(fn_info.return_type);
    if (ret_type.isGenericPoison()) return null;
    const ret_opv: ?InternPool.Index = if (ret_type.classify(zcu) == .one_possible_value)
        (if (try ret_type.onePossibleValue(pt)) |v| v.toIntern() else return null)
    else
        null;

    const gpa = zcu.gpa;
    const arg_param_indices = try gpa.alloc(u32, arg_count);
    errdefer gpa.free(arg_param_indices);
    const arg_types = try gpa.alloc(InternPool.Index, arg_count);
    errdefer gpa.free(arg_types);

    var mapped_k: usize = 0;
    for (param_types, 0..) |pt_ip, param_i| {
        const pty: Type = .fromInterned(pt_ip);
        if (pty.classify(zcu) != .one_possible_value) {
            arg_param_indices[mapped_k] = @intCast(param_i);
            arg_types[mapped_k] = pt_ip;
            mapped_k += 1;
        }
    }

    // Verify `.arg` instructions in main body match the expected non-OPV parameter types in order.
    var next_arg: usize = 0;
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (air.getMainBody()) |inst| {
        if (tags[@backingInt(inst)] == .arg) {
            if (next_arg >= arg_count or datas[@backingInt(inst)].arg.ty.toIntern() != arg_types[next_arg]) {
                gpa.free(arg_param_indices);
                gpa.free(arg_types);
                return null;
            }
            next_arg += 1;
        }
    }
    if (next_arg != arg_count) {
        gpa.free(arg_param_indices);
        gpa.free(arg_types);
        return null;
    }

    // Clone `air.instructions` and `air.extra`.
    var cloned_insts: std.MultiArrayList(Air.Inst) = .empty;
    errdefer cloned_insts.deinit(gpa);
    try cloned_insts.ensureTotalCapacity(gpa, air.instructions.len);
    for (0..air.instructions.len) |i| {
        cloned_insts.appendAssumeCapacity(.{
            .tag = tags[i],
            .data = datas[i],
        });
    }

    var cloned_extra: std.ArrayList(u32) = .empty;
    errdefer cloned_extra.deinit(gpa);
    try cloned_extra.appendSlice(gpa, air.extra.items);

    const entry = try gpa.create(CachedAir);
    entry.* = .{
        .air = .{
            .instructions = cloned_insts.slice(),
            .extra = cloned_extra,
        },
        .non_dbg_len = @intCast(non_dbg_len),
        .call_arg_count = @intCast(param_types.len),
        .arg_param_indices = arg_param_indices,
        .arg_types = arg_types,
        .ret_ty = fn_info.return_type,
        .ret_opv = ret_opv,
    };
    return entry;
}

/// Runs on the codegen thread before `air.legalize` and `ZestOpt.optimize`.
/// Replaces direct `.call`s to small cached callees with inlined `.block`s.
pub fn inlineSmallCalls(pt: Zcu.PerThread, func_index: InternPool.Index, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;

    var ctx: InlineCtx = .{
        .zcu = zcu,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .remaining_budget = MAX_INLINE_GROWTH,
        .stack = undefined,
    };
    ctx.stack[0] = func_index;
    defer {
        air.instructions = ctx.air_instructions.slice();
    }

    try ctx.inlineBody(air.getMainBody(), 0);
}

const InlineCtx = struct {
    zcu: *Zcu,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    remaining_budget: usize,
    stack: [MAX_INLINE_DEPTH + 1]InternPool.Index,

    fn inStack(ctx: *const InlineCtx, depth: usize, func_index: InternPool.Index) bool {
        for (ctx.stack[0 .. depth + 1]) |f| {
            if (f == func_index) return true;
        }
        return false;
    }

    fn inlineBody(ctx: *InlineCtx, body: []const Air.Inst.Index, depth: usize) Allocator.Error!void {
        // Copy body indices because inlining appends to `air.extra` and may reallocate it.
        const body_copy = try ctx.gpa.dupe(Air.Inst.Index, body);
        defer ctx.gpa.free(body_copy);

        const io = ctx.zcu.comp.io;
        const ip = &ctx.zcu.intern_pool;

        for (body_copy) |inst| {
            ctx.air.instructions = ctx.air_instructions.slice();
            const tag = ctx.air.instructions.items(.tag)[@backingInt(inst)];
            switch (tag) {
                .call => {
                    if (depth >= MAX_INLINE_DEPTH) continue;
                    const call = ctx.air.unwrapCall(inst);
                    const callee_func_index = call.callee.toInterned() orelse continue;
                    if (ctx.inStack(depth, callee_func_index)) continue;

                    const cached = ctx.zcu.zest_inline_cache.get(io, callee_func_index) orelse continue;
                    if (cached.non_dbg_len > ctx.remaining_budget) continue;
                    if (call.args.len != cached.call_arg_count) continue;
                    if (ctx.air.typeOfIndex(inst, ip).toIntern() != cached.ret_ty) continue;

                    // Callees larger than `MAX_INLINE_INSTS` are only inlined when a call site
                    // passes a compile-time constant or fixed-length `array_to_slice` argument
                    // (which unlocks constant-condition dead-branch folding).
                    if (cached.non_dbg_len > MAX_INLINE_INSTS) {
                        var has_const_arg = false;
                        for (cached.arg_param_indices) |param_idx| {
                            const arg_ref = call.args[param_idx];
                            if (arg_ref.toInterned() != null) {
                                has_const_arg = true;
                                break;
                            }
                            if (arg_ref.toIndexAllowNone()) |arg_idx| {
                                if (ctx.air.instructions.items(.tag)[@backingInt(arg_idx)] == .array_to_slice) {
                                    has_const_arg = true;
                                    break;
                                }
                            }
                        }
                        if (!has_const_arg) continue;
                    }

                    var types_ok = true;
                    for (cached.arg_param_indices, cached.arg_types) |param_idx, expected_ty| {
                        if (ctx.air.typeOf(call.args[param_idx], ip).toIntern() != expected_ty) {
                            types_ok = false;
                            break;
                        }
                    }
                    if (!types_ok) continue;

                    const args_copy = try ctx.gpa.dupe(Air.Inst.Ref, call.args);
                    defer ctx.gpa.free(args_copy);

                    try ctx.spliceCallee(inst, args_copy, cached);
                    ctx.remaining_budget -= cached.non_dbg_len;

                    // Recurse into the newly inlined `.block` body for nested inlining (A -> B -> C).
                    ctx.air.instructions = ctx.air_instructions.slice();
                    ctx.stack[depth + 1] = callee_func_index;
                    try ctx.inlineBody(ctx.air.unwrapBlock(inst).body, depth + 1);
                },
                .block, .loop => try ctx.inlineBody(ctx.air.unwrapBlock(inst).body, depth),
                .dbg_inline_block => try ctx.inlineBody(ctx.air.unwrapDbgBlock(inst).body, depth),
                .cond_br => {
                    const cb = ctx.air.unwrapCondBr(inst);
                    const else_copy = try ctx.gpa.dupe(Air.Inst.Index, cb.else_body);
                    defer ctx.gpa.free(else_copy);
                    try ctx.inlineBody(cb.then_body, depth);
                    try ctx.inlineBody(else_copy, depth);
                },
                .switch_br, .loop_switch_br => {
                    const sw = ctx.air.unwrapSwitch(inst);
                    var bodies: std.ArrayListUnmanaged([]Air.Inst.Index) = .empty;
                    defer {
                        for (bodies.items) |b| ctx.gpa.free(b);
                        bodies.deinit(ctx.gpa);
                    }
                    var it = sw.iterateCases();
                    while (it.next()) |case| {
                        try bodies.append(ctx.gpa, try ctx.gpa.dupe(Air.Inst.Index, case.body));
                    }
                    const eb = it.elseBody();
                    if (eb.len > 0) {
                        try bodies.append(ctx.gpa, try ctx.gpa.dupe(Air.Inst.Index, eb));
                    }
                    for (bodies.items) |b| {
                        try ctx.inlineBody(b, depth);
                    }
                },
                .@"try", .try_cold => try ctx.inlineBody(ctx.air.unwrapTry(inst).else_body, depth),
                .try_ptr, .try_ptr_cold => try ctx.inlineBody(ctx.air.unwrapTryPtr(inst).else_body, depth),
                else => {},
            }
        }
    }

    fn spliceCallee(
        ctx: *InlineCtx,
        call_inst: Air.Inst.Index,
        call_args: []const Air.Inst.Ref,
        cached: *const CachedAir,
    ) Allocator.Error!void {
        const inst_map = try ctx.gpa.alloc(Air.Inst.Ref, cached.air.instructions.len);
        defer ctx.gpa.free(inst_map);
        @memset(inst_map, .none);

        // Pass 1: Pre-allocate fresh caller instruction indices for every reachable callee inst.
        var next_arg: usize = 0;
        try ctx.allocForCalleeBody(&cached.air, cached.air.getMainBody(), call_args, cached.arg_param_indices, &next_arg, inst_map);

        // Pass 2: Clone and remap all instructions and control-flow bodies.
        const new_block_payload = try ctx.cloneBodyAsBlock(cached, cached.air.getMainBody(), call_inst, inst_map);

        // Overwrite `call_inst` in-place with `.block`.
        ctx.air_instructions.items(.tag)[@backingInt(call_inst)] = .block;
        ctx.air_instructions.items(.data)[@backingInt(call_inst)] = .{
            .ty_pl = .{
                .ty = Type.fromInterned(cached.ret_ty),
                .payload = new_block_payload,
            },
        };
        ctx.air.instructions = ctx.air_instructions.slice();
    }

    fn allocForCalleeBody(
        ctx: *InlineCtx,
        callee_air: *const Air,
        body: []const Air.Inst.Index,
        call_args: []const Air.Inst.Ref,
        arg_param_indices: []const u32,
        next_arg: *usize,
        inst_map: []Air.Inst.Ref,
    ) Allocator.Error!void {
        const ctags = callee_air.instructions.items(.tag);
        for (body) |cinst| {
            const ci = @backingInt(cinst);
            const ctag = ctags[ci];
            switch (ctag) {
                .arg => {
                    const param_idx = arg_param_indices[next_arg.*];
                    inst_map[ci] = call_args[param_idx];
                    next_arg.* += 1;
                },
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {
                    inst_map[ci] = .none;
                },
                else => {
                    const new_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
                    try ctx.air_instructions.append(ctx.gpa, .{
                        .tag = switch (ctag) {
                            .ret, .ret_safe, .ret_load => .br,
                            .ret_ptr => .alloc,
                            .dbg_inline_block => .block,
                            else => ctag,
                        },
                        .data = undefined,
                    });
                    inst_map[ci] = new_idx.toRef();

                    switch (ctag) {
                        .block, .loop => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapBlock(cinst).body, call_args, arg_param_indices, next_arg, inst_map),
                        .dbg_inline_block => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapDbgBlock(cinst).body, call_args, arg_param_indices, next_arg, inst_map),
                        .cond_br => {
                            const cb = callee_air.unwrapCondBr(cinst);
                            try ctx.allocForCalleeBody(callee_air, cb.then_body, call_args, arg_param_indices, next_arg, inst_map);
                            try ctx.allocForCalleeBody(callee_air, cb.else_body, call_args, arg_param_indices, next_arg, inst_map);
                        },
                        .switch_br, .loop_switch_br => {
                            const sw = callee_air.unwrapSwitch(cinst);
                            var it = sw.iterateCases();
                            while (it.next()) |case| {
                                try ctx.allocForCalleeBody(callee_air, case.body, call_args, arg_param_indices, next_arg, inst_map);
                            }
                            const eb = it.elseBody();
                            if (eb.len > 0) try ctx.allocForCalleeBody(callee_air, eb, call_args, arg_param_indices, next_arg, inst_map);
                        },
                        .@"try", .try_cold => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapTry(cinst).else_body, call_args, arg_param_indices, next_arg, inst_map),
                        .try_ptr, .try_ptr_cold => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapTryPtr(cinst).else_body, call_args, arg_param_indices, next_arg, inst_map),
                        else => {},
                    }
                },
            }
        }
    }

    fn remapRef(inst_map: []const Air.Inst.Ref, ref: Air.Inst.Ref) Air.Inst.Ref {
        const idx = ref.toIndexAllowNone() orelse return ref;
        const mapped = inst_map[@backingInt(idx)];
        assert(mapped != .none);
        return mapped;
    }

    fn remapIdx(inst_map: []const Air.Inst.Ref, idx: Air.Inst.Index) Air.Inst.Index {
        const mapped = inst_map[@backingInt(idx)];
        return mapped.toIndex().?;
    }

    fn appendBlockExtra(ctx: *InlineCtx, body: []const Air.Inst.Index) Allocator.Error!u32 {
        const start: u32 = @intCast(ctx.air.extra.items.len);
        try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + body.len);
        ctx.air.extra.appendAssumeCapacity(@intCast(body.len));
        ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
        return start;
    }

    fn cloneBody(
        ctx: *InlineCtx,
        cached: *const CachedAir,
        body: []const Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
        out: *std.ArrayListUnmanaged(Air.Inst.Index),
    ) Allocator.Error!void {
        const callee_air = &cached.air;
        const ctags = callee_air.instructions.items(.tag);
        const cdatas = callee_air.instructions.items(.data);
        for (body) |cinst| {
            const ci = @backingInt(cinst);
            const ctag = ctags[ci];
            switch (ctag) {
                .arg, .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => continue,
                .ret_load => {
                    const mapped_ptr = remapRef(inst_map, cdatas[ci].un_op);
                    const br_val: Air.Inst.Ref = if (cached.ret_opv) |opv|
                        Air.internedToRef(opv)
                    else blk: {
                        const load_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
                        try ctx.air_instructions.append(ctx.gpa, .{
                            .tag = .load,
                            .data = .{ .ty_op = .{
                                .ty = Type.fromInterned(cached.ret_ty),
                                .operand = mapped_ptr,
                            } },
                        });
                        try out.append(ctx.gpa, load_idx);
                        break :blk load_idx.toRef();
                    };
                    const br_idx = inst_map[ci].toIndex().?;
                    ctx.air_instructions.items(.data)[@backingInt(br_idx)] = .{ .br = .{
                        .block_inst = call_inst,
                        .operand = br_val,
                    } };
                    try out.append(ctx.gpa, br_idx);
                    continue;
                },
                else => {},
            }
            const new_idx = inst_map[ci].toIndex().?;
            const new_data = try ctx.cloneInstData(cached, cinst, call_inst, inst_map);
            ctx.air_instructions.items(.data)[@backingInt(new_idx)] = new_data;
            try out.append(ctx.gpa, new_idx);
        }
    }

    fn cloneBodyAsBlock(
        ctx: *InlineCtx,
        cached: *const CachedAir,
        body: []const Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
    ) Allocator.Error!u32 {
        var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_body.deinit(ctx.gpa);
        try ctx.cloneBody(cached, body, call_inst, inst_map, &new_body);
        return try ctx.appendBlockExtra(new_body.items);
    }

    fn cloneInstData(
        ctx: *InlineCtx,
        cached: *const CachedAir,
        cinst: Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
    ) Allocator.Error!Air.Inst.Data {
        const callee_air = &cached.air;
        const ip = &ctx.zcu.intern_pool;
        const ctag = callee_air.instructions.items(.tag)[@backingInt(cinst)];
        const cdata = callee_air.instructions.items(.data)[@backingInt(cinst)];

        switch (ctag) {
            .ret, .ret_safe => {
                return .{ .br = .{
                    .block_inst = call_inst,
                    .operand = remapRef(inst_map, cdata.un_op),
                } };
            },

            .br, .switch_dispatch => {
                return .{ .br = .{
                    .block_inst = remapIdx(inst_map, cdata.br.block_inst),
                    .operand = remapRef(inst_map, cdata.br.operand),
                } };
            },

            .repeat => {
                return .{ .repeat = .{
                    .loop_inst = remapIdx(inst_map, cdata.repeat.loop_inst),
                } };
            },

            .block, .loop => {
                const payload = try ctx.cloneBodyAsBlock(cached, callee_air.unwrapBlock(cinst).body, call_inst, inst_map);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = payload } };
            },

            .dbg_inline_block => {
                const payload = try ctx.cloneBodyAsBlock(cached, callee_air.unwrapDbgBlock(cinst).body, call_inst, inst_map);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = payload } };
            },

            .@"try", .try_cold => {
                const payload = try ctx.cloneBodyAsBlock(cached, callee_air.unwrapTry(cinst).else_body, call_inst, inst_map);
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = payload,
                } };
            },

            .try_ptr, .try_ptr_cold => {
                const tr = callee_air.unwrapTryPtr(cinst);
                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                try ctx.cloneBody(cached, tr.else_body, call_inst, inst_map, &new_else);

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_else.items.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, tr.error_union_ptr)));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .cond_br => {
                const header = callee_air.extraData(Air.CondBr, cdata.pl_op.payload);
                const cb = callee_air.unwrapCondBr(cinst);
                var new_then: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_then.deinit(ctx.gpa);
                try ctx.cloneBody(cached, cb.then_body, call_inst, inst_map, &new_then);

                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                try ctx.cloneBody(cached, cb.else_body, call_inst, inst_map, &new_else);

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + new_then.items.len + new_else.items.len);
                ctx.air.extra.appendAssumeCapacity(@intCast(new_then.items.len));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
                ctx.air.extra.appendAssumeCapacity(@bitCast(header.data.branch_hints));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_then.items));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .switch_br, .loop_switch_br => {
                const sw = callee_air.unwrapSwitch(cinst);
                const cases_len = sw.cases_len;
                const hint_bag_count = @divCeil(cases_len + 1, 10);
                const hints = callee_air.extra.items[sw.branch_hints_start..][0..hint_bag_count];

                const BuiltCase = struct {
                    items: []const Air.Inst.Ref,
                    ranges: []const [2]Air.Inst.Ref,
                    body: std.ArrayListUnmanaged(Air.Inst.Index),
                };
                const built_cases = try ctx.gpa.alloc(BuiltCase, cases_len);
                var built_count: usize = 0;
                defer {
                    for (built_cases[0..built_count]) |*bc| bc.body.deinit(ctx.gpa);
                    ctx.gpa.free(built_cases);
                }

                var it = sw.iterateCases();
                while (it.next()) |case| {
                    var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                    errdefer nb.deinit(ctx.gpa);
                    try ctx.cloneBody(cached, case.body, call_inst, inst_map, &nb);
                    built_cases[built_count] = .{
                        .items = case.items,
                        .ranges = case.ranges,
                        .body = nb,
                    };
                    built_count += 1;
                }

                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                const eb = it.elseBody();
                if (eb.len > 0) {
                    try ctx.cloneBody(cached, eb, call_inst, inst_map, &new_else);
                }

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.append(ctx.gpa, cases_len);
                try ctx.air.extra.append(ctx.gpa, @intCast(new_else.items.len));
                try ctx.air.extra.appendSlice(ctx.gpa, hints);
                for (built_cases) |bc| {
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.items.len));
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.ranges.len));
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.body.items.len));
                    for (bc.items) |item| {
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, item)));
                    }
                    for (bc.ranges) |r| {
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, r[0])));
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, r[1])));
                    }
                    try ctx.air.extra.appendSlice(ctx.gpa, @ptrCast(bc.body.items));
                }
                try ctx.air.extra.appendSlice(ctx.gpa, @ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .add,
            .add_safe,
            .add_optimized,
            .add_wrap,
            .add_sat,
            .sub,
            .sub_safe,
            .sub_optimized,
            .sub_wrap,
            .sub_sat,
            .mul,
            .mul_safe,
            .mul_optimized,
            .mul_wrap,
            .mul_sat,
            .div_float,
            .div_float_optimized,
            .div_trunc,
            .div_trunc_optimized,
            .div_floor,
            .div_floor_optimized,
            .div_exact,
            .div_exact_optimized,
            .div_ceil,
            .div_ceil_optimized,
            .rem,
            .rem_optimized,
            .mod,
            .mod_optimized,
            .bit_and,
            .bit_or,
            .xor,
            .cmp_lt,
            .cmp_lt_optimized,
            .cmp_lte,
            .cmp_lte_optimized,
            .cmp_eq,
            .cmp_eq_optimized,
            .cmp_gte,
            .cmp_gte_optimized,
            .cmp_gt,
            .cmp_gt_optimized,
            .cmp_neq,
            .cmp_neq_optimized,
            .store,
            .store_safe,
            .array_elem_val,
            .slice_elem_val,
            .ptr_elem_val,
            .shl,
            .shl_exact,
            .shl_sat,
            .shr,
            .shr_exact,
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .set_union_tag,
            .min,
            .max,
            .memset,
            .memset_safe,
            .memcpy,
            .memmove,
            .legalize_vec_elem_val,
            => {
                return .{ .bin_op = .{
                    .lhs = remapRef(inst_map, cdata.bin_op.lhs),
                    .rhs = remapRef(inst_map, cdata.bin_op.rhs),
                } };
            },

            .not,
            .bit_cast,
            .bit_cast_safe,
            .ptr_cast,
            .ptr_from_int,
            .int_from_ptr,
            .error_cast,
            .error_from_int,
            .int_from_error,
            .union_from_enum,
            .load,
            .fpext,
            .fptrunc,
            .int_cast,
            .int_cast_safe,
            .trunc,
            .optional_payload,
            .optional_payload_ptr,
            .optional_payload_ptr_set,
            .errunion_payload_ptr_set,
            .wrap_optional,
            .unwrap_errunion_payload,
            .unwrap_errunion_err,
            .unwrap_errunion_payload_ptr,
            .unwrap_errunion_err_ptr,
            .wrap_errunion_payload,
            .wrap_errunion_err,
            .slice_ptr,
            .slice_len,
            .ptr_slice_len_ptr,
            .ptr_slice_ptr_ptr,
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .array_to_slice,
            .array_to_vector,
            .int_from_float,
            .int_from_float_optimized,
            .int_from_float_safe,
            .int_from_float_optimized_safe,
            .float_from_int,
            .get_union_tag,
            .clz,
            .ctz,
            .popcount,
            .byte_swap,
            .bit_reverse,
            .splat,
            .error_set_has_value,
            .addrspace_cast,
            .abs,
            => {
                return .{ .ty_op = .{
                    .ty = cdata.ty_op.ty,
                    .operand = remapRef(inst_map, cdata.ty_op.operand),
                } };
            },

            .is_null,
            .is_non_null,
            .is_null_ptr,
            .is_non_null_ptr,
            .is_err,
            .is_non_err,
            .is_err_ptr,
            .is_non_err_ptr,
            .is_named_enum_value,
            .tag_name,
            .error_name,
            .sqrt,
            .sin,
            .cos,
            .tan,
            .exp,
            .exp2,
            .log,
            .log2,
            .log10,
            .floor,
            .ceil,
            .round,
            .trunc_float,
            .neg,
            .neg_optimized,
            .cmp_lte_errors_len,
            => {
                return .{ .un_op = remapRef(inst_map, cdata.un_op) };
            },

            .alloc,
            .ret_ptr,
            .breakpoint,
            .wasm_memory_size,
            .runtime_nav_ptr,
            .work_item_id,
            .work_group_size,
            .work_group_id,
            .trap,
            .unreach,
            => return cdata,

            .add_with_overflow,
            .sub_with_overflow,
            .mul_with_overflow,
            .shl_with_overflow,
            .ptr_add,
            .ptr_sub,
            .ptr_elem_ptr,
            .slice_elem_ptr,
            .slice,
            => {
                const bin = callee_air.extraData(Air.Bin, cdata.ty_pl.payload).data;
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.rhs)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .select, .mul_add, .legalize_vec_store_elem => {
                const bin = callee_air.extraData(Air.Bin, cdata.pl_op.payload).data;
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.rhs)));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .call, .call_never_tail, .call_never_inline => {
                const call = callee_air.unwrapCall(cinst);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + call.args.len);
                ctx.air.extra.appendAssumeCapacity(@intCast(call.args.len));
                for (call.args) |arg_ref| {
                    ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, arg_ref)));
                }
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .cmp_vector, .cmp_vector_optimized => {
                const old_p = cdata.ty_pl.payload;
                const lhs: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p]);
                const rhs: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p + 1]);
                const op_raw: u32 = callee_air.extra.items[old_p + 2];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, rhs)));
                ctx.air.extra.appendAssumeCapacity(op_raw);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .aggregate_init => {
                const len = @as(usize, @intCast(cdata.ty_pl.ty.arrayLenIp(ip)));
                const elems: []const Air.Inst.Ref = @ptrCast(callee_air.extra.items[cdata.ty_pl.payload..][0..len]);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, len);
                for (elems) |e| {
                    ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, e)));
                }
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .union_init => {
                const old_p = cdata.ty_pl.payload;
                const field_index = callee_air.extra.items[old_p];
                const init_ref: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p + 1]);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(field_index);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, init_ref)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .struct_field_ptr, .agg_field_val, .spirv_runtime_array_len, .field_parent_ptr => {
                const old_p = cdata.ty_pl.payload;
                const op_ref: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p]);
                const field_index = callee_air.extra.items[old_p + 1];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, op_ref)));
                ctx.air.extra.appendAssumeCapacity(field_index);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .reduce, .reduce_optimized => {
                return .{ .reduce = .{
                    .operand = remapRef(inst_map, cdata.reduce.operand),
                    .operation = cdata.reduce.operation,
                } };
            },

            .prefetch => {
                var pf = cdata.prefetch;
                pf.ptr = remapRef(inst_map, pf.ptr);
                return .{ .prefetch = pf };
            },

            .atomic_load => {
                var al = cdata.atomic_load;
                al.ptr = remapRef(inst_map, al.ptr);
                return .{ .atomic_load = al };
            },

            .wasm_memory_grow => {
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = cdata.pl_op.payload,
                } };
            },

            else => unreachable, // Excluded by `isTagCloneableForInline` or skipped above.
        }
    }
};

// ============================================================================
// Pure-AIR 4x Counted-Loop Unrolling (runs before forwardBody + DSE + LICM)
// ============================================================================

const UNROLL_FACTOR: usize = 4;
const MAX_FULL_UNROLL_TRIPS: u64 = 8;
const MAX_FULL_UNROLL_TOTAL_INSTS: usize = 256;
const MAX_UNROLL_BODY_INSTS: usize = 64;

fn unrollCountedLoops(pt: Zcu.PerThread, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const orig_len = air.instructions.len;
    if (orig_len == 0) return;

    var counter_allocs = try std.DynamicBitSetUnmanaged.initEmpty(gpa, orig_len);
    defer counter_allocs.deinit(gpa);

    var slice_allocs = try std.DynamicBitSetUnmanaged.initEmpty(gpa, orig_len);
    defer slice_allocs.deinit(gpa);

    var uctx: UnrollCtx = .{
        .pt = pt,
        .zcu = zcu,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .counter_allocs = counter_allocs,
        .slice_allocs = slice_allocs,
        .const_alias_of = .empty,
        .slice_len_ptr_of = .empty,
    };
    defer {
        air.instructions = uctx.air_instructions.slice();
        uctx.const_alias_of.deinit(gpa);
        uctx.slice_len_ptr_of.deinit(gpa);
    }

    // Step 1: Identify non-escaped unsigned 32-bit / 64-bit integer `.alloc`s and slice `.alloc`s.
    try uctx.findCounterAllocs();

    // Step 2: Walk the main body and unroll canonical inner counted loops
    // (full unrolling for small constant trip counts 1..8, 4x unrolling otherwise).
    var known_init: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
    defer known_init.deinit(gpa);
    try uctx.visitBody(air.getMainBody(), &known_init);
}

const UnrollCtx = struct {
    pt: Zcu.PerThread,
    zcu: *Zcu,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    counter_allocs: std.DynamicBitSetUnmanaged,
    slice_allocs: std.DynamicBitSetUnmanaged,
    const_alias_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
    slice_len_ptr_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),

    fn findCounterAllocs(uctx: *UnrollCtx) Allocator.Error!void {
        const zcu = uctx.zcu;
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);

        for (tags, 0..) |tag, i| {
            if (tag == .alloc) {
                const ptr_ty = datas[i].ty;
                if (ptr_ty.zigTypeTag(zcu) == .pointer and
                    ptr_ty.ptrSize(zcu) == .one and
                    !ptr_ty.isVolatilePtr(zcu))
                {
                    const child_ty = ptr_ty.childType(zcu);
                    if (child_ty.zigTypeTag(zcu) == .int) {
                        const info = child_ty.intInfo(zcu);
                        if (info.signedness == .unsigned and (info.bits == 32 or info.bits == 64)) {
                            uctx.counter_allocs.set(i);
                        }
                    } else if (child_ty.zigTypeTag(zcu) == .pointer and child_ty.ptrSize(zcu) == .slice) {
                        uctx.slice_allocs.set(i);
                    }
                }
            }
        }
        try uctx.scanCounterEscapes(uctx.air.getMainBody());
    }

    fn markCounterEscaped(uctx: *UnrollCtx, ref: Air.Inst.Ref) void {
        const idx = ref.toIndexAllowNone() orelse return;
        const raw = @backingInt(idx);
        if (raw < uctx.counter_allocs.bit_length) {
            uctx.counter_allocs.unset(raw);
            uctx.slice_allocs.unset(raw);
        }
        if (uctx.const_alias_of.get(idx)) |alloc_idx| {
            if (@backingInt(alloc_idx) < uctx.counter_allocs.bit_length) {
                uctx.counter_allocs.unset(@backingInt(alloc_idx));
                uctx.slice_allocs.unset(@backingInt(alloc_idx));
            }
        }
        if (uctx.slice_len_ptr_of.get(idx)) |alloc_idx| {
            if (@backingInt(alloc_idx) < uctx.slice_allocs.bit_length) {
                uctx.slice_allocs.unset(@backingInt(alloc_idx));
            }
        }
    }

    fn markCounterEscapedCb(uctx: *UnrollCtx, ref_ptr: *Air.Inst.Ref) void {
        uctx.markCounterEscaped(ref_ptr.*);
    }

    fn scanCounterEscapes(uctx: *UnrollCtx, body: []const Air.Inst.Index) Allocator.Error!void {
        const zcu = uctx.zcu;
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);

        for (body) |inst| {
            switch (tags[@backingInt(inst)]) {
                .store, .store_safe => {
                    const bin = datas[@backingInt(inst)].bin_op;
                    uctx.markCounterEscaped(bin.rhs);
                    if (bin.lhs.toIndexAllowNone()) |lhs_idx| {
                        if (uctx.const_alias_of.get(lhs_idx)) |alloc_idx| {
                            uctx.counter_allocs.unset(@backingInt(alloc_idx));
                            uctx.slice_allocs.unset(@backingInt(alloc_idx));
                        }
                        if (uctx.slice_len_ptr_of.get(lhs_idx)) |alloc_idx| {
                            uctx.slice_allocs.unset(@backingInt(alloc_idx));
                        }
                    }
                },
                .load, .dbg_var_ptr => {},
                .ptr_cast => {
                    const ty_op = datas[@backingInt(inst)].ty_op;
                    if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                        const base: ?Air.Inst.Index = if (@backingInt(op_idx) < uctx.counter_allocs.bit_length and
                            (uctx.counter_allocs.isSet(@backingInt(op_idx)) or uctx.slice_allocs.isSet(@backingInt(op_idx))))
                            op_idx
                        else
                            uctx.const_alias_of.get(op_idx);
                        if (base) |alloc_idx| {
                            const alloc_ptr_ty = datas[@backingInt(alloc_idx)].ty;
                            if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                                ty_op.ty.ptrSize(zcu) == .one and
                                ty_op.ty.isConstPtr(zcu) and
                                !ty_op.ty.isVolatilePtr(zcu) and
                                ty_op.ty.childType(zcu).toIntern() == alloc_ptr_ty.childType(zcu).toIntern())
                            {
                                try uctx.const_alias_of.put(uctx.gpa, inst, alloc_idx);
                                continue;
                            }
                        }
                    }
                    uctx.markCounterEscaped(ty_op.operand);
                },
                .ptr_slice_len_ptr => {
                    const ty_op = datas[@backingInt(inst)].ty_op;
                    if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                        const base: ?Air.Inst.Index = if (@backingInt(op_idx) < uctx.slice_allocs.bit_length and uctx.slice_allocs.isSet(@backingInt(op_idx)))
                            op_idx
                        else
                            uctx.const_alias_of.get(op_idx);
                        if (base) |alloc_idx| {
                            if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                                ty_op.ty.ptrSize(zcu) == .one and
                                ty_op.ty.isConstPtr(zcu) and
                                !ty_op.ty.isVolatilePtr(zcu))
                            {
                                try uctx.slice_len_ptr_of.put(uctx.gpa, inst, alloc_idx);
                                continue;
                            }
                        }
                    }
                    uctx.markCounterEscaped(ty_op.operand);
                },
                .block, .loop => try uctx.scanCounterEscapes(uctx.air.unwrapBlock(inst).body),
                .dbg_inline_block => try uctx.scanCounterEscapes(uctx.air.unwrapDbgBlock(inst).body),
                .cond_br => {
                    const cb = uctx.air.unwrapCondBr(inst);
                    uctx.markCounterEscaped(cb.condition);
                    try uctx.scanCounterEscapes(cb.then_body);
                    try uctx.scanCounterEscapes(cb.else_body);
                },
                .switch_br, .loop_switch_br => {
                    const sw = uctx.air.unwrapSwitch(inst);
                    uctx.markCounterEscaped(sw.operand);
                    var it = sw.iterateCases();
                    while (it.next()) |case| try uctx.scanCounterEscapes(case.body);
                    const eb = it.elseBody();
                    if (eb.len > 0) try uctx.scanCounterEscapes(eb);
                },
                .@"try", .try_cold => {
                    const tr = uctx.air.unwrapTry(inst);
                    uctx.markCounterEscaped(tr.error_union);
                    try uctx.scanCounterEscapes(tr.else_body);
                },
                .try_ptr, .try_ptr_cold => {
                    const tr = uctx.air.unwrapTryPtr(inst);
                    uctx.markCounterEscaped(tr.error_union_ptr);
                    try uctx.scanCounterEscapes(tr.else_body);
                },
                else => {
                    forEachOperandAir(zcu, uctx.air, inst, uctx, markCounterEscapedCb);
                },
            }
        }
    }

    fn resolveCounterAlloc(uctx: *const UnrollCtx, ref: Air.Inst.Ref) ?Air.Inst.Index {
        const idx = ref.toIndexAllowNone() orelse return null;
        const raw = @backingInt(idx);
        if (raw < uctx.counter_allocs.bit_length and uctx.counter_allocs.isSet(raw)) return idx;
        if (uctx.const_alias_of.get(idx)) |alloc_idx| {
            if (@backingInt(alloc_idx) < uctx.counter_allocs.bit_length and uctx.counter_allocs.isSet(@backingInt(alloc_idx))) {
                return alloc_idx;
            }
        }
        return null;
    }

    fn visitBody(
        uctx: *UnrollCtx,
        body: []const Air.Inst.Index,
        known_init: *std.AutoHashMapUnmanaged(Air.Inst.Index, u64),
    ) Allocator.Error!void {
        const body_copy = try uctx.gpa.dupe(Air.Inst.Index, body);
        defer uctx.gpa.free(body_copy);

        for (body_copy) |inst| {
            uctx.air.instructions = uctx.air_instructions.slice();
            const tag = uctx.air.instructions.items(.tag)[@backingInt(inst)];
            switch (tag) {
                .store, .store_safe => {
                    const bin = uctx.air.instructions.items(.data)[@backingInt(inst)].bin_op;
                    if (uctx.resolveCounterAlloc(bin.lhs)) |a| {
                        if (getConstU64(uctx.zcu, bin.rhs)) |val| {
                            try known_init.put(uctx.gpa, a, val);
                        } else {
                            _ = known_init.remove(a);
                        }
                    }
                },
                .block => {
                    if (try uctx.tryUnrollBlockLoop(inst, known_init)) {
                        known_init.clearRetainingCapacity();
                        continue;
                    }
                    uctx.air.instructions = uctx.air_instructions.slice();
                    var child_known = try known_init.clone(uctx.gpa);
                    defer child_known.deinit(uctx.gpa);
                    try uctx.visitBody(uctx.air.unwrapBlock(inst).body, &child_known);
                    known_init.clearRetainingCapacity();
                },
                .loop => {
                    var child_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                    defer child_known.deinit(uctx.gpa);
                    try uctx.visitBody(uctx.air.unwrapBlock(inst).body, &child_known);
                    known_init.clearRetainingCapacity();
                },
                .dbg_inline_block => {
                    var child_known = try known_init.clone(uctx.gpa);
                    defer child_known.deinit(uctx.gpa);
                    try uctx.visitBody(uctx.air.unwrapDbgBlock(inst).body, &child_known);
                    known_init.clearRetainingCapacity();
                },
                .cond_br => {
                    const cb = uctx.air.unwrapCondBr(inst);
                    const else_copy = try uctx.gpa.dupe(Air.Inst.Index, cb.else_body);
                    defer uctx.gpa.free(else_copy);
                    var then_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                    defer then_known.deinit(uctx.gpa);
                    try uctx.visitBody(cb.then_body, &then_known);
                    var else_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                    defer else_known.deinit(uctx.gpa);
                    try uctx.visitBody(else_copy, &else_known);
                    known_init.clearRetainingCapacity();
                },
                .switch_br, .loop_switch_br => {
                    const sw = uctx.air.unwrapSwitch(inst);
                    var bodies: std.ArrayListUnmanaged([]Air.Inst.Index) = .empty;
                    defer {
                        for (bodies.items) |b| uctx.gpa.free(b);
                        bodies.deinit(uctx.gpa);
                    }
                    var it = sw.iterateCases();
                    while (it.next()) |case| {
                        try bodies.append(uctx.gpa, try uctx.gpa.dupe(Air.Inst.Index, case.body));
                    }
                    const eb = it.elseBody();
                    if (eb.len > 0) try bodies.append(uctx.gpa, try uctx.gpa.dupe(Air.Inst.Index, eb));
                    for (bodies.items) |b| {
                        var case_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                        defer case_known.deinit(uctx.gpa);
                        try uctx.visitBody(b, &case_known);
                    }
                    known_init.clearRetainingCapacity();
                },
                .@"try", .try_cold => {
                    var else_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                    defer else_known.deinit(uctx.gpa);
                    try uctx.visitBody(uctx.air.unwrapTry(inst).else_body, &else_known);
                    known_init.clearRetainingCapacity();
                },
                .try_ptr, .try_ptr_cold => {
                    var else_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                    defer else_known.deinit(uctx.gpa);
                    try uctx.visitBody(uctx.air.unwrapTryPtr(inst).else_body, &else_known);
                    known_init.clearRetainingCapacity();
                },
                else => {},
            }
        }
    }

    fn isDbgNoop(tag: Air.Inst.Tag) bool {
        return tag == .dbg_stmt or tag == .dbg_empty_stmt;
    }

    fn isPureHeaderOp(tag: Air.Inst.Tag) bool {
        return switch (tag) {
            .slice_len, .agg_field_val, .int_cast, .trunc, .bit_cast, .ptr_cast => true,
            else => false,
        };
    }

    fn sliceContains(slice: []const Air.Inst.Index, target: Air.Inst.Index) bool {
        for (slice) |item| {
            if (item == target) return true;
        }
        return false;
    }

    const ValidateCtx = struct {
        uctx: *UnrollCtx,
        i_alloc: Air.Inst.Index,
        bound_slice_alloc: ?Air.Inst.Index,
        inc_store: Air.Inst.Index,
        header_forbidden: []const Air.Inst.Index,
        internal_blocks: *std.ArrayListUnmanaged(Air.Inst.Index),
        inst_count: usize = 0,
        ok: bool = true,
    };

    fn validateOperandCb(vctx: *ValidateCtx, ref_ptr: *Air.Inst.Ref) void {
        if (!vctx.ok) return;
        const idx = ref_ptr.*.toIndexAllowNone() orelse return;
        if (sliceContains(vctx.header_forbidden, idx)) {
            vctx.ok = false;
        }
    }

    fn validateIterBody(vctx: *ValidateCtx, body: []const Air.Inst.Index) Allocator.Error!void {
        if (!vctx.ok) return;
        const uctx = vctx.uctx;
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);

        for (body) |inst| {
            const tag = tags[@backingInt(inst)];
            if (!isTagCloneableForInline(tag)) {
                vctx.ok = false;
                return;
            }
            if (!isDbgNoop(tag) and tag != .dbg_var_val and tag != .dbg_var_ptr and tag != .dbg_arg_inline) {
                vctx.inst_count += 1;
                if (vctx.inst_count > MAX_UNROLL_BODY_INSTS) {
                    vctx.ok = false;
                    return;
                }
            }
            switch (tag) {
                .loop,
                .loop_switch_br,
                .repeat,
                .call,
                .call_always_tail,
                .call_never_tail,
                .call_never_inline,
                .ret,
                .ret_safe,
                .ret_load,
                .@"try",
                .try_cold,
                .try_ptr,
                .try_ptr_cold,
                => {
                    vctx.ok = false;
                    return;
                },
                .store, .store_safe => {
                    const bin = datas[@backingInt(inst)].bin_op;
                    if (inst != vctx.inc_store) {
                        if (uctx.resolveCounterAlloc(bin.lhs)) |a| {
                            if (a == vctx.i_alloc) {
                                vctx.ok = false;
                                return;
                            }
                        }
                    }
                    if (vctx.bound_slice_alloc) |bsa| {
                        if (bin.lhs == bsa.toRef()) {
                            vctx.ok = false;
                            return;
                        }
                    }
                    forEachOperandAir(uctx.zcu, uctx.air, inst, vctx, validateOperandCb);
                },
                .br => {
                    const br = datas[@backingInt(inst)].br;
                    if (!sliceContains(vctx.internal_blocks.items, br.block_inst)) {
                        vctx.ok = false;
                        return;
                    }
                    forEachOperandAir(uctx.zcu, uctx.air, inst, vctx, validateOperandCb);
                },
                .block => {
                    try vctx.internal_blocks.append(uctx.gpa, inst);
                    try validateIterBody(vctx, uctx.air.unwrapBlock(inst).body);
                },
                .dbg_inline_block => {
                    try vctx.internal_blocks.append(uctx.gpa, inst);
                    try validateIterBody(vctx, uctx.air.unwrapDbgBlock(inst).body);
                },
                .cond_br => {
                    forEachOperandAir(uctx.zcu, uctx.air, inst, vctx, validateOperandCb);
                    const cb = uctx.air.unwrapCondBr(inst);
                    try validateIterBody(vctx, cb.then_body);
                    try validateIterBody(vctx, cb.else_body);
                },
                .switch_br => {
                    forEachOperandAir(uctx.zcu, uctx.air, inst, vctx, validateOperandCb);
                    const sw = uctx.air.unwrapSwitch(inst);
                    var it = sw.iterateCases();
                    while (it.next()) |case| {
                        try validateIterBody(vctx, case.body);
                    }
                    const eb = it.elseBody();
                    if (eb.len > 0) try validateIterBody(vctx, eb);
                },
                else => {
                    forEachOperandAir(uctx.zcu, uctx.air, inst, vctx, validateOperandCb);
                },
            }
            if (!vctx.ok) return;
        }
    }

    fn isSameWidthUnsignedBitCast(zcu: *const Zcu, src_ty: Type, dst_ty: Type) bool {
        if (src_ty.toIntern() == dst_ty.toIntern()) return true;
        if (src_ty.zigTypeTag(zcu) == .int and dst_ty.zigTypeTag(zcu) == .int) {
            const s = src_ty.intInfo(zcu);
            const d = dst_ty.intInfo(zcu);
            return s.signedness == .unsigned and d.signedness == .unsigned and s.bits == d.bits;
        }
        return false;
    }

    fn unwrapIdentityBitCast(uctx: *const UnrollCtx, ref: Air.Inst.Ref) Air.Inst.Ref {
        var cur = ref;
        const ip = &uctx.zcu.intern_pool;
        while (cur.toIndexAllowNone()) |idx| {
            if (uctx.air.instructions.items(.tag)[@backingInt(idx)] == .bit_cast) {
                const ty_op = uctx.air.instructions.items(.data)[@backingInt(idx)].ty_op;
                if (isSameWidthUnsignedBitCast(uctx.zcu, uctx.air.typeOf(ty_op.operand, ip), ty_op.ty)) {
                    cur = ty_op.operand;
                    continue;
                }
            }
            break;
        }
        return cur;
    }

    fn tryUnrollBlockLoop(
        uctx: *UnrollCtx,
        outer_blk: Air.Inst.Index,
        known_init: *const std.AutoHashMapUnmanaged(Air.Inst.Index, u64),
    ) Allocator.Error!bool {
        const zcu = uctx.zcu;
        const ip = &zcu.intern_pool;
        uctx.air.instructions = uctx.air_instructions.slice();
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);

        // `outer_blk` must be `block(void, { [dbg]*, lp })`.
        if (datas[@backingInt(outer_blk)].ty_pl.ty.toIntern() != .void_type) return false;
        const outer_body = uctx.air.unwrapBlock(outer_blk).body;
        var lp_opt: ?Air.Inst.Index = null;
        for (outer_body) |inst| {
            const t = tags[@backingInt(inst)];
            if (isDbgNoop(t)) continue;
            if (lp_opt != null or t != .loop) return false;
            lp_opt = inst;
        }
        const lp = lp_opt orelse return false;

        // Inspect `lp`'s body:
        // - Form 1: `[dbg]*, cond_blk, [dbg]*, repeat(lp)`
        // - Form 2: `header..., cond_br`
        // - Form 3 (canonical Zig `for` loop): `[pre_header...], cond_blk, [post_inc...], repeat(lp)`
        const lp_body = uctx.air.unwrapBlock(lp).body;
        var cond_blk_opt: ?Air.Inst.Index = null;
        var header_insts_buf: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer header_insts_buf.deinit(uctx.gpa);
        var post_inc_insts: []const Air.Inst.Index = &.{};
        var cb_inst: Air.Inst.Index = undefined;

        {
            // Check if `lp_body` ends with `repeat(lp)` and contains a single void `cond_blk`.
            var last_non_dbg_pos: ?usize = null;
            var idx_scan = lp_body.len;
            while (idx_scan > 0) {
                idx_scan -= 1;
                if (!isDbgNoop(tags[@backingInt(lp_body[idx_scan])])) {
                    last_non_dbg_pos = idx_scan;
                    break;
                }
            }
            const ends_with_repeat = if (last_non_dbg_pos) |pos|
                tags[@backingInt(lp_body[pos])] == .repeat and
                    datas[@backingInt(lp_body[pos])].repeat.loop_inst == lp
            else
                false;

            var found_form1_or_3 = false;
            if (ends_with_repeat) {
                const repeat_pos = last_non_dbg_pos.?;
                var blk_pos_opt: ?usize = null;
                var multi_blk = false;
                for (lp_body[0..repeat_pos], 0..) |inst, pos| {
                    if (tags[@backingInt(inst)] == .block and
                        datas[@backingInt(inst)].ty_pl.ty.toIntern() == .void_type)
                    {
                        if (blk_pos_opt != null) {
                            multi_blk = true;
                            break;
                        }
                        blk_pos_opt = pos;
                    }
                }
                if (!multi_blk) {
                    if (blk_pos_opt) |blk_pos| {
                        const cond_blk = lp_body[blk_pos];
                        const cond_body = uctx.air.unwrapBlock(cond_blk).body;
                        if (cond_body.len >= 2 and tags[@backingInt(cond_body[cond_body.len - 1])] == .cond_br) {
                            cond_blk_opt = cond_blk;
                            try header_insts_buf.appendSlice(uctx.gpa, lp_body[0..blk_pos]);
                            try header_insts_buf.appendSlice(uctx.gpa, cond_body[0 .. cond_body.len - 1]);
                            post_inc_insts = lp_body[blk_pos + 1 .. repeat_pos];
                            cb_inst = cond_body[cond_body.len - 1];
                            found_form1_or_3 = true;
                        }
                    }
                }
            }

            if (!found_form1_or_3) {
                if (lp_body.len >= 2 and tags[@backingInt(lp_body[lp_body.len - 1])] == .cond_br) {
                    try header_insts_buf.appendSlice(uctx.gpa, lp_body[0 .. lp_body.len - 1]);
                    cb_inst = lp_body[lp_body.len - 1];
                } else {
                    return false;
                }
            }
        }

        const header_insts = header_insts_buf.items;
        if (header_insts.len == 0 or header_insts.len > 16) return false;
        const cb = uctx.air.unwrapCondBr(cb_inst);

        // Verify `else_body` is `[dbg]*, br(outer_blk, void)`.
        {
            var found_exit = false;
            for (cb.else_body) |inst| {
                const t = tags[@backingInt(inst)];
                if (isDbgNoop(t)) continue;
                if (found_exit or t != .br) return false;
                const br = datas[@backingInt(inst)].br;
                if (br.block_inst != outer_blk or br.operand != .void_value) return false;
                found_exit = true;
            }
            if (!found_exit) return false;
        }

        // Verify `then_body` ends with `br(cond_blk, void)` (Form 1) or `repeat(lp)` (Form 2).
        if (cb.then_body.len < 2) return false;
        const then_last = cb.then_body[cb.then_body.len - 1];
        if (cond_blk_opt) |cond_blk| {
            if (tags[@backingInt(then_last)] != .br) return false;
            const br = datas[@backingInt(then_last)].br;
            if (br.block_inst != cond_blk or br.operand != .void_value) return false;
        } else {
            if (tags[@backingInt(then_last)] != .repeat) return false;
            if (datas[@backingInt(then_last)].repeat.loop_inst != lp) return false;
        }

        // Verify condition is `cmp_lt(load(i_alloc), bound)`.
        const cond_idx = cb.condition.toIndexAllowNone() orelse return false;
        if (!sliceContains(header_insts, cond_idx)) return false;
        const cond_tag = tags[@backingInt(cond_idx)];
        if (cond_tag != .cmp_lt and cond_tag != .cmp_lt_optimized) return false;

        const cmp_bin = datas[@backingInt(cond_idx)].bin_op;
        const i_val_ref = uctx.unwrapIdentityBitCast(cmp_bin.lhs);
        const i_val_idx = i_val_ref.toIndexAllowNone() orelse return false;
        if (!sliceContains(header_insts, i_val_idx)) return false;
        if (tags[@backingInt(i_val_idx)] != .load) return false;

        const i_alloc = uctx.resolveCounterAlloc(datas[@backingInt(i_val_idx)].ty_op.operand) orelse return false;
        const counter_ty = datas[@backingInt(i_alloc)].ty.childType(zcu);
        const bound_ref = cmp_bin.rhs;
        const bound_ty = uctx.air.typeOf(bound_ref, ip);
        if (!isSameWidthUnsignedBitCast(zcu, counter_ty, bound_ty)) return false;

        // Check whether this loop has a small compile-time constant trip count (1..8)
        // with a known constant initial value for `i_alloc` — eligible for full unrolling!
        const const_full_unroll: ?struct { init_val: u64, trip_count: usize } = blk: {
            const bound_val = getConstU64(zcu, bound_ref) orelse break :blk null;
            const init_val = known_init.get(i_alloc) orelse break :blk null;
            if (init_val > bound_val) break :blk null;
            const trips = bound_val - init_val;
            if (trips == 0 or trips > MAX_FULL_UNROLL_TRIPS) break :blk null;
            break :blk .{ .init_val = init_val, .trip_count = @intCast(trips) };
        };

        // Classify `header_insts` into `bound_setup` (pure loop-invariant ops) vs `header_forbidden`
        // (cond_idx, i_alloc ptr_cast, and — for 4x unrolling — i_val + identity bit_casts of i_val).
        // For full constant-trip-count unrolling, `i_val` and its identity bit_casts are substituted
        // with per-iteration compile-time constants (`init_val + k`), so `iter_body` may freely use them!
        var bound_setup: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer bound_setup.deinit(uctx.gpa);
        var header_forbidden: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer header_forbidden.deinit(uctx.gpa);
        var i_val_casts: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer i_val_casts.deinit(uctx.gpa);
        var bound_slice_alloc: ?Air.Inst.Index = null;

        for (header_insts) |h| {
            const ht = tags[@backingInt(h)];
            if (isDbgNoop(ht)) continue;
            if (h == cond_idx) {
                try header_forbidden.append(uctx.gpa, h);
                continue;
            }
            if (h == i_val_idx) {
                if (const_full_unroll == null) try header_forbidden.append(uctx.gpa, h);
                continue;
            }
            if (ht == .bit_cast and uctx.unwrapIdentityBitCast(h.toRef()) == i_val_ref) {
                try i_val_casts.append(uctx.gpa, h);
                if (const_full_unroll == null) try header_forbidden.append(uctx.gpa, h);
                continue;
            }
            if (ht == .ptr_cast) {
                if (uctx.resolveCounterAlloc(h.toRef())) |a| {
                    if (a == i_alloc) {
                        try header_forbidden.append(uctx.gpa, h);
                        continue;
                    }
                }
            }
            if (ht == .ptr_slice_len_ptr) {
                if (uctx.slice_len_ptr_of.get(h)) |s_alloc| {
                    if (@backingInt(s_alloc) < uctx.slice_allocs.bit_length and uctx.slice_allocs.isSet(@backingInt(s_alloc))) {
                        if (bound_slice_alloc != null and bound_slice_alloc.? != s_alloc) return false;
                        bound_slice_alloc = s_alloc;
                        try bound_setup.append(uctx.gpa, h);
                        continue;
                    }
                }
            }
            if (ht == .load) {
                if (datas[@backingInt(h)].ty_op.operand.toIndexAllowNone()) |op_idx| {
                    if (uctx.slice_len_ptr_of.get(op_idx)) |s_alloc| {
                        if (@backingInt(s_alloc) < uctx.slice_allocs.bit_length and uctx.slice_allocs.isSet(@backingInt(s_alloc))) {
                            if (bound_slice_alloc != null and bound_slice_alloc.? != s_alloc) return false;
                            bound_slice_alloc = s_alloc;
                            try bound_setup.append(uctx.gpa, h);
                            continue;
                        }
                    }
                }
            }
            if (isPureHeaderOp(ht)) {
                const op_ref: Air.Inst.Ref = switch (ht) {
                    .agg_field_val => uctx.air.extraData(Air.StructField, datas[@backingInt(h)].ty_pl.payload).data.struct_operand,
                    else => datas[@backingInt(h)].ty_op.operand,
                };
                if (op_ref.toIndexAllowNone()) |op_idx| {
                    if (sliceContains(header_insts, op_idx) and !sliceContains(bound_setup.items, op_idx)) {
                        return false;
                    }
                }
                try bound_setup.append(uctx.gpa, h);
                continue;
            }
            return false;
        }
        if (bound_ref.toIndexAllowNone()) |b_idx| {
            if (sliceContains(header_forbidden.items, b_idx)) return false;
        }

        // Build `iter_body` = `then_body[0 .. len - 1]` ++ `post_inc_insts`, and verify it ends
        // with `store(i_alloc, add/add_wrap(load(i_alloc), 1))`.
        var iter_body_buf: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer iter_body_buf.deinit(uctx.gpa);
        try iter_body_buf.appendSlice(uctx.gpa, cb.then_body[0 .. cb.then_body.len - 1]);
        try iter_body_buf.appendSlice(uctx.gpa, post_inc_insts);
        const iter_body = iter_body_buf.items;
        var inc_store_opt: ?Air.Inst.Index = null;
        var ri = iter_body.len;
        while (ri > 0) {
            ri -= 1;
            const inst = iter_body[ri];
            if (isDbgNoop(tags[@backingInt(inst)])) continue;
            inc_store_opt = inst;
            break;
        }
        const inc_store = inc_store_opt orelse return false;
        const inc_store_tag = tags[@backingInt(inc_store)];
        if (inc_store_tag != .store and inc_store_tag != .store_safe) return false;
        const store_bin = datas[@backingInt(inc_store)].bin_op;
        if (store_bin.lhs != i_alloc.toRef()) return false;

        const inc_add = store_bin.rhs.toIndexAllowNone() orelse return false;
        const inc_add_tag = tags[@backingInt(inc_add)];
        if (inc_add_tag != .add and inc_add_tag != .add_wrap) return false;
        const add_bin = datas[@backingInt(inc_add)].bin_op;
        const i_cur_raw: Air.Inst.Ref = if (getConstU64(zcu, add_bin.rhs) == @as(?u64, 1))
            add_bin.lhs
        else if (getConstU64(zcu, add_bin.lhs) == @as(?u64, 1))
            add_bin.rhs
        else
            return false;
        const i_cur_idx = uctx.unwrapIdentityBitCast(i_cur_raw).toIndexAllowNone() orelse return false;
        if (tags[@backingInt(i_cur_idx)] != .load) return false;
        const i_cur_alloc = uctx.resolveCounterAlloc(datas[@backingInt(i_cur_idx)].ty_op.operand) orelse return false;
        if (i_cur_alloc != i_alloc) return false;

        // Validate the full `iter_body` recursively.
        var internal_blocks: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer internal_blocks.deinit(uctx.gpa);
        var vctx: ValidateCtx = .{
            .uctx = uctx,
            .i_alloc = i_alloc,
            .bound_slice_alloc = bound_slice_alloc,
            .inc_store = inc_store,
            .header_forbidden = header_forbidden.items,
            .internal_blocks = &internal_blocks,
        };
        try validateIterBody(&vctx, iter_body);
        if (!vctx.ok) return false;

        // Snapshot `iter_body` before mutating `air_instructions` / `air.extra`!
        const iter_body_copy = try uctx.gpa.dupe(Air.Inst.Index, iter_body);
        defer uctx.gpa.free(iter_body_copy);

        // ====================================================================
        // Fast path: Full constant-trip-count unrolling (1..8 iterations)
        // Eliminates the `.loop` completely and substitutes `i_val` with `init_val + k`!
        // ====================================================================
        if (const_full_unroll) |full| {
            if (vctx.inst_count * full.trip_count > MAX_FULL_UNROLL_TOTAL_INSTS) return false;

            const orig_inst_len = uctx.air_instructions.len;
            const base_map = try uctx.gpa.alloc(Air.Inst.Ref, orig_inst_len);
            defer uctx.gpa.free(base_map);
            @memset(base_map, .none);

            var new_outer_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_outer_body.deinit(uctx.gpa);

            for (bound_setup.items) |h| {
                const new_h = try uctx.appendInst(uctx.air_instructions.items(.tag)[@backingInt(h)], undefined);
                base_map[@backingInt(h)] = new_h.toRef();
                const new_data = try uctx.cloneInstData(h, base_map);
                uctx.air_instructions.items(.data)[@backingInt(new_h)] = new_data;
                try new_outer_body.append(uctx.gpa, new_h);
            }

            const copy_map = try uctx.gpa.alloc(Air.Inst.Ref, orig_inst_len);
            defer uctx.gpa.free(copy_map);

            for (0..full.trip_count) |iter| {
                @memcpy(copy_map, base_map);
                const iter_val = full.init_val + iter;
                copy_map[@backingInt(i_val_idx)] = try uctx.pt.intRef(counter_ty, iter_val);
                for (i_val_casts.items) |bc_idx| {
                    const bc_ty = uctx.air_instructions.items(.data)[@backingInt(bc_idx)].ty_op.ty;
                    copy_map[@backingInt(bc_idx)] = try uctx.pt.intRef(bc_ty, iter_val);
                }
                try uctx.allocForBody(iter_body_copy, copy_map);
                uctx.air.instructions = uctx.air_instructions.slice();
                try uctx.cloneBody(iter_body_copy, copy_map, &new_outer_body);
            }

            const exit_br = try uctx.appendInst(.br, .{ .br = .{ .block_inst = outer_blk, .operand = .void_value } });
            try new_outer_body.append(uctx.gpa, exit_br);

            const new_outer_payload = try uctx.appendBlockExtra(new_outer_body.items);
            uctx.air_instructions.items(.data)[@backingInt(outer_blk)].ty_pl.payload = new_outer_payload;
            uctx.air.instructions = uctx.air_instructions.slice();
            return true;
        }

        // ====================================================================
        // Emit the 4x Unrolled Main Loop + Guard + Original Scalar Tail Loop!
        // ====================================================================
        const orig_inst_len = uctx.air_instructions.len;
        const base_map = try uctx.gpa.alloc(Air.Inst.Ref, orig_inst_len);
        defer uctx.gpa.free(base_map);
        @memset(base_map, .none);

        var new_outer_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_outer_body.deinit(uctx.gpa);

        // 1. Clone any pure loop-invariant `bound_setup` instructions before `guard_blk`.
        for (bound_setup.items) |h| {
            const new_h = try uctx.appendInst(uctx.air_instructions.items(.tag)[@backingInt(h)], undefined);
            base_map[@backingInt(h)] = new_h.toRef();
            const new_data = try uctx.cloneInstData(h, base_map);
            uctx.air_instructions.items(.data)[@backingInt(new_h)] = new_data;
            try new_outer_body.append(uctx.gpa, new_h);
        }
        const pre_bound_ref = remapRefKeepOuter(base_map, bound_ref);

        // 2. `const_4`, `const_3`, `has_4 = cmp_gte(pre_bound_ref, 4)`.
        const const_4 = try uctx.pt.intRef(bound_ty, @as(u64, UNROLL_FACTOR));
        const const_3 = try uctx.pt.intRef(bound_ty, @as(u64, UNROLL_FACTOR - 1));

        const has_4_idx = try uctx.appendInst(.cmp_gte, .{ .bin_op = .{ .lhs = pre_bound_ref, .rhs = const_4 } });
        try new_outer_body.append(uctx.gpa, has_4_idx);

        // 3. Allocate structural instructions for the guard block & unrolled loop.
        const guard_blk = try uctx.appendInst(.block, .{ .ty_pl = .{ .ty = .void, .payload = undefined } });
        const guard_cb = try uctx.appendInst(.cond_br, undefined);
        const guard_else_br = try uctx.appendInst(.br, .{ .br = .{ .block_inst = guard_blk, .operand = .void_value } });

        const limit_idx = try uctx.appendInst(.sub, .{ .bin_op = .{ .lhs = pre_bound_ref, .rhs = const_3 } });
        const unroll_lp = try uctx.appendInst(.loop, .{ .ty_pl = .{ .ty = .noreturn, .payload = undefined } });
        const unroll_cond_blk = try uctx.appendInst(.block, .{ .ty_pl = .{ .ty = .void, .payload = undefined } });
        const ui_idx = try uctx.appendInst(.load, .{ .ty_op = .{ .ty = counter_ty, .operand = i_alloc.toRef() } });
        const ui_cast_opt: ?Air.Inst.Index = if (counter_ty.toIntern() != bound_ty.toIntern())
            try uctx.appendInst(.bit_cast, .{ .ty_op = .{ .ty = bound_ty, .operand = ui_idx.toRef() } })
        else
            null;
        const ui_cmp_ref = if (ui_cast_opt) |c| c.toRef() else ui_idx.toRef();
        const ucond_idx = try uctx.appendInst(.cmp_lt, .{ .bin_op = .{ .lhs = ui_cmp_ref, .rhs = limit_idx.toRef() } });
        const unroll_cb = try uctx.appendInst(.cond_br, undefined);
        const unroll_cont_br = try uctx.appendInst(.br, .{ .br = .{ .block_inst = unroll_cond_blk, .operand = .void_value } });
        const unroll_exit_br = try uctx.appendInst(.br, .{ .br = .{ .block_inst = guard_blk, .operand = .void_value } });
        const unroll_rep = try uctx.appendInst(.repeat, .{ .repeat = .{ .loop_inst = unroll_lp } });

        // 4. Clone `iter_body_copy` 4 times consecutively into `unroll_then_body`.
        var unroll_then_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer unroll_then_body.deinit(uctx.gpa);

        const copy_map = try uctx.gpa.alloc(Air.Inst.Ref, orig_inst_len);
        defer uctx.gpa.free(copy_map);

        for (0..UNROLL_FACTOR) |_| {
            @memcpy(copy_map, base_map);
            try uctx.allocForBody(iter_body_copy, copy_map);
            uctx.air.instructions = uctx.air_instructions.slice();
            try uctx.cloneBody(iter_body_copy, copy_map, &unroll_then_body);
        }
        try unroll_then_body.append(uctx.gpa, unroll_cont_br);

        // 5. Wire up all extra payloads!
        const unroll_cb_payload = try uctx.appendCondBrExtra(unroll_then_body.items, &.{unroll_exit_br});
        uctx.air_instructions.items(.data)[@backingInt(unroll_cb)] = .{
            .pl_op = .{ .operand = ucond_idx.toRef(), .payload = unroll_cb_payload },
        };

        const unroll_cond_payload = if (ui_cast_opt) |c|
            try uctx.appendBlockExtra(&.{ ui_idx, c, ucond_idx, unroll_cb })
        else
            try uctx.appendBlockExtra(&.{ ui_idx, ucond_idx, unroll_cb });
        uctx.air_instructions.items(.data)[@backingInt(unroll_cond_blk)].ty_pl.payload = unroll_cond_payload;

        const unroll_lp_payload = try uctx.appendBlockExtra(&.{ unroll_cond_blk, unroll_rep });
        uctx.air_instructions.items(.data)[@backingInt(unroll_lp)].ty_pl.payload = unroll_lp_payload;

        const guard_cb_payload = try uctx.appendCondBrExtra(&.{ limit_idx, unroll_lp }, &.{guard_else_br});
        uctx.air_instructions.items(.data)[@backingInt(guard_cb)] = .{
            .pl_op = .{ .operand = has_4_idx.toRef(), .payload = guard_cb_payload },
        };

        const guard_blk_payload = try uctx.appendBlockExtra(&.{guard_cb});
        uctx.air_instructions.items(.data)[@backingInt(guard_blk)].ty_pl.payload = guard_blk_payload;

        try new_outer_body.append(uctx.gpa, guard_blk);
        try new_outer_body.append(uctx.gpa, lp); // Original scalar tail loop!

        const new_outer_payload = try uctx.appendBlockExtra(new_outer_body.items);
        uctx.air_instructions.items(.data)[@backingInt(outer_blk)].ty_pl.payload = new_outer_payload;
        uctx.air.instructions = uctx.air_instructions.slice();
        return true;
    }

    fn appendInst(uctx: *UnrollCtx, tag: Air.Inst.Tag, data: Air.Inst.Data) Allocator.Error!Air.Inst.Index {
        const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(uctx.air_instructions.len)));
        try uctx.air_instructions.append(uctx.gpa, .{ .tag = tag, .data = data });
        return idx;
    }

    fn appendBlockExtra(uctx: *UnrollCtx, body: []const Air.Inst.Index) Allocator.Error!u32 {
        const start: u32 = @intCast(uctx.air.extra.items.len);
        try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 1 + body.len);
        uctx.air.extra.appendAssumeCapacity(@intCast(body.len));
        uctx.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
        return start;
    }

    fn appendCondBrExtra(
        uctx: *UnrollCtx,
        then_body: []const Air.Inst.Index,
        else_body: []const Air.Inst.Index,
    ) Allocator.Error!u32 {
        const start: u32 = @intCast(uctx.air.extra.items.len);
        try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 3 + then_body.len + else_body.len);
        uctx.air.extra.appendAssumeCapacity(@intCast(then_body.len));
        uctx.air.extra.appendAssumeCapacity(@intCast(else_body.len));
        uctx.air.extra.appendAssumeCapacity(@bitCast(Air.CondBr.BranchHints{}));
        uctx.air.extra.appendSliceAssumeCapacity(@ptrCast(then_body));
        uctx.air.extra.appendSliceAssumeCapacity(@ptrCast(else_body));
        return start;
    }

    fn remapRefKeepOuter(inst_map: []const Air.Inst.Ref, ref: Air.Inst.Ref) Air.Inst.Ref {
        const idx = ref.toIndexAllowNone() orelse return ref;
        const raw = @backingInt(idx);
        if (raw >= inst_map.len) return ref;
        const mapped = inst_map[raw];
        return if (mapped == .none) ref else mapped;
    }

    fn remapIdxKeepOuter(inst_map: []const Air.Inst.Ref, idx: Air.Inst.Index) Air.Inst.Index {
        const raw = @backingInt(idx);
        if (raw >= inst_map.len) return idx;
        const mapped = inst_map[raw];
        return if (mapped == .none) idx else mapped.toIndex().?;
    }

    fn allocForBody(
        uctx: *UnrollCtx,
        body: []const Air.Inst.Index,
        inst_map: []Air.Inst.Ref,
    ) Allocator.Error!void {
        for (body) |cinst| {
            const ci = @backingInt(cinst);
            const ctag = uctx.air_instructions.items(.tag)[ci];
            switch (ctag) {
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {
                    inst_map[ci] = .none;
                    continue;
                },
                else => {},
            }
            const new_idx = try uctx.appendInst(if (ctag == .dbg_inline_block) .block else ctag, undefined);
            inst_map[ci] = new_idx.toRef();
            uctx.air.instructions = uctx.air_instructions.slice();
            switch (ctag) {
                .block => try uctx.allocForBody(uctx.air.unwrapBlock(cinst).body, inst_map),
                .dbg_inline_block => try uctx.allocForBody(uctx.air.unwrapDbgBlock(cinst).body, inst_map),
                .cond_br => {
                    const cb = uctx.air.unwrapCondBr(cinst);
                    try uctx.allocForBody(cb.then_body, inst_map);
                    try uctx.allocForBody(cb.else_body, inst_map);
                },
                .switch_br => {
                    const sw = uctx.air.unwrapSwitch(cinst);
                    var it = sw.iterateCases();
                    while (it.next()) |case| try uctx.allocForBody(case.body, inst_map);
                    const eb = it.elseBody();
                    if (eb.len > 0) try uctx.allocForBody(eb, inst_map);
                },
                else => {},
            }
        }
    }

    fn cloneBody(
        uctx: *UnrollCtx,
        body: []const Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
        out: *std.ArrayListUnmanaged(Air.Inst.Index),
    ) Allocator.Error!void {
        const body_copy = try uctx.gpa.dupe(Air.Inst.Index, body);
        defer uctx.gpa.free(body_copy);

        for (body_copy) |cinst| {
            const ci = @backingInt(cinst);
            const ctag = uctx.air_instructions.items(.tag)[ci];
            switch (ctag) {
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => continue,
                else => {},
            }
            const new_idx = inst_map[ci].toIndex().?;
            const new_data = try uctx.cloneInstData(cinst, inst_map);
            uctx.air_instructions.items(.data)[@backingInt(new_idx)] = new_data;
            try out.append(uctx.gpa, new_idx);
        }
    }

    fn cloneInstData(
        uctx: *UnrollCtx,
        cinst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
    ) Allocator.Error!Air.Inst.Data {
        const ip = &uctx.zcu.intern_pool;
        const ctag = uctx.air_instructions.items(.tag)[@backingInt(cinst)];
        const cdata = uctx.air_instructions.items(.data)[@backingInt(cinst)];

        switch (ctag) {
            .br, .switch_dispatch => {
                return .{ .br = .{
                    .block_inst = remapIdxKeepOuter(inst_map, cdata.br.block_inst),
                    .operand = remapRefKeepOuter(inst_map, cdata.br.operand),
                } };
            },
            .block => {
                var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer nb.deinit(uctx.gpa);
                try uctx.cloneBody(uctx.air.unwrapBlock(cinst).body, inst_map, &nb);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = try uctx.appendBlockExtra(nb.items) } };
            },
            .dbg_inline_block => {
                var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer nb.deinit(uctx.gpa);
                try uctx.cloneBody(uctx.air.unwrapDbgBlock(cinst).body, inst_map, &nb);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = try uctx.appendBlockExtra(nb.items) } };
            },
            .cond_br => {
                const header = uctx.air.extraData(Air.CondBr, cdata.pl_op.payload);
                const hints = header.data.branch_hints;
                const cb = uctx.air.unwrapCondBr(cinst);
                const else_copy = try uctx.gpa.dupe(Air.Inst.Index, cb.else_body);
                defer uctx.gpa.free(else_copy);

                var new_then: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_then.deinit(uctx.gpa);
                try uctx.cloneBody(cb.then_body, inst_map, &new_then);

                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(uctx.gpa);
                try uctx.cloneBody(else_copy, inst_map, &new_else);

                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 3 + new_then.items.len + new_else.items.len);
                uctx.air.extra.appendAssumeCapacity(@intCast(new_then.items.len));
                uctx.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
                uctx.air.extra.appendAssumeCapacity(@bitCast(hints));
                uctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_then.items));
                uctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRefKeepOuter(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },
            .switch_br => {
                const sw = uctx.air.unwrapSwitch(cinst);
                const cases_len = sw.cases_len;
                const hint_bag_count = @divCeil(cases_len + 1, 10);
                const hints_copy = try uctx.gpa.dupe(u32, uctx.air.extra.items[sw.branch_hints_start..][0..hint_bag_count]);
                defer uctx.gpa.free(hints_copy);

                const SavedCase = struct {
                    items: []Air.Inst.Ref,
                    ranges: [][2]Air.Inst.Ref,
                    body: []Air.Inst.Index,
                };
                const saved = try uctx.gpa.alloc(SavedCase, cases_len);
                var saved_n: usize = 0;
                defer {
                    for (saved[0..saved_n]) |sc| {
                        uctx.gpa.free(sc.items);
                        uctx.gpa.free(sc.ranges);
                        uctx.gpa.free(sc.body);
                    }
                    uctx.gpa.free(saved);
                }
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    const ic = try uctx.gpa.dupe(Air.Inst.Ref, case.items);
                    errdefer uctx.gpa.free(ic);
                    const rc = try uctx.gpa.dupe([2]Air.Inst.Ref, case.ranges);
                    errdefer uctx.gpa.free(rc);
                    const bc = try uctx.gpa.dupe(Air.Inst.Index, case.body);
                    saved[saved_n] = .{ .items = ic, .ranges = rc, .body = bc };
                    saved_n += 1;
                }
                const else_copy = try uctx.gpa.dupe(Air.Inst.Index, it.elseBody());
                defer uctx.gpa.free(else_copy);

                const built_bodies = try uctx.gpa.alloc(std.ArrayListUnmanaged(Air.Inst.Index), cases_len);
                var built_n: usize = 0;
                defer {
                    for (built_bodies[0..built_n]) |*b| b.deinit(uctx.gpa);
                    uctx.gpa.free(built_bodies);
                }
                for (saved) |sc| {
                    var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                    errdefer nb.deinit(uctx.gpa);
                    try uctx.cloneBody(sc.body, inst_map, &nb);
                    built_bodies[built_n] = nb;
                    built_n += 1;
                }
                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(uctx.gpa);
                if (else_copy.len > 0) try uctx.cloneBody(else_copy, inst_map, &new_else);

                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.append(uctx.gpa, cases_len);
                try uctx.air.extra.append(uctx.gpa, @intCast(new_else.items.len));
                try uctx.air.extra.appendSlice(uctx.gpa, hints_copy);
                for (saved, built_bodies) |sc, nb| {
                    try uctx.air.extra.append(uctx.gpa, @intCast(sc.items.len));
                    try uctx.air.extra.append(uctx.gpa, @intCast(sc.ranges.len));
                    try uctx.air.extra.append(uctx.gpa, @intCast(nb.items.len));
                    for (sc.items) |item| {
                        try uctx.air.extra.append(uctx.gpa, @backingInt(remapRefKeepOuter(inst_map, item)));
                    }
                    for (sc.ranges) |r| {
                        try uctx.air.extra.append(uctx.gpa, @backingInt(remapRefKeepOuter(inst_map, r[0])));
                        try uctx.air.extra.append(uctx.gpa, @backingInt(remapRefKeepOuter(inst_map, r[1])));
                    }
                    try uctx.air.extra.appendSlice(uctx.gpa, @ptrCast(nb.items));
                }
                try uctx.air.extra.appendSlice(uctx.gpa, @ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRefKeepOuter(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .add,
            .add_safe,
            .add_optimized,
            .add_wrap,
            .add_sat,
            .sub,
            .sub_safe,
            .sub_optimized,
            .sub_wrap,
            .sub_sat,
            .mul,
            .mul_safe,
            .mul_optimized,
            .mul_wrap,
            .mul_sat,
            .div_float,
            .div_float_optimized,
            .div_trunc,
            .div_trunc_optimized,
            .div_floor,
            .div_floor_optimized,
            .div_exact,
            .div_exact_optimized,
            .div_ceil,
            .div_ceil_optimized,
            .rem,
            .rem_optimized,
            .mod,
            .mod_optimized,
            .bit_and,
            .bit_or,
            .xor,
            .cmp_lt,
            .cmp_lt_optimized,
            .cmp_lte,
            .cmp_lte_optimized,
            .cmp_eq,
            .cmp_eq_optimized,
            .cmp_gte,
            .cmp_gte_optimized,
            .cmp_gt,
            .cmp_gt_optimized,
            .cmp_neq,
            .cmp_neq_optimized,
            .store,
            .store_safe,
            .array_elem_val,
            .slice_elem_val,
            .ptr_elem_val,
            .shl,
            .shl_exact,
            .shl_sat,
            .shr,
            .shr_exact,
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .set_union_tag,
            .min,
            .max,
            .memset,
            .memset_safe,
            .memcpy,
            .memmove,
            .legalize_vec_elem_val,
            => {
                return .{ .bin_op = .{
                    .lhs = remapRefKeepOuter(inst_map, cdata.bin_op.lhs),
                    .rhs = remapRefKeepOuter(inst_map, cdata.bin_op.rhs),
                } };
            },

            .not,
            .bit_cast,
            .bit_cast_safe,
            .ptr_cast,
            .ptr_from_int,
            .int_from_ptr,
            .error_cast,
            .error_from_int,
            .int_from_error,
            .union_from_enum,
            .load,
            .fpext,
            .fptrunc,
            .int_cast,
            .int_cast_safe,
            .trunc,
            .optional_payload,
            .optional_payload_ptr,
            .optional_payload_ptr_set,
            .errunion_payload_ptr_set,
            .wrap_optional,
            .unwrap_errunion_payload,
            .unwrap_errunion_err,
            .unwrap_errunion_payload_ptr,
            .unwrap_errunion_err_ptr,
            .wrap_errunion_payload,
            .wrap_errunion_err,
            .slice_ptr,
            .slice_len,
            .ptr_slice_len_ptr,
            .ptr_slice_ptr_ptr,
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .array_to_slice,
            .int_from_float,
            .int_from_float_optimized,
            .int_from_float_safe,
            .int_from_float_optimized_safe,
            .float_from_int,
            .get_union_tag,
            .error_set_has_value,
            .addrspace_cast,
            .abs,
            => {
                return .{ .ty_op = .{
                    .ty = cdata.ty_op.ty,
                    .operand = remapRefKeepOuter(inst_map, cdata.ty_op.operand),
                } };
            },

            .is_null,
            .is_non_null,
            .is_null_ptr,
            .is_non_null_ptr,
            .is_err,
            .is_non_err,
            .is_err_ptr,
            .is_non_err_ptr,
            .is_named_enum_value,
            .tag_name,
            .error_name,
            .sqrt,
            .sin,
            .cos,
            .tan,
            .exp,
            .exp2,
            .log,
            .log2,
            .log10,
            .floor,
            .ceil,
            .round,
            .trunc_float,
            .neg,
            .neg_optimized,
            .cmp_lte_errors_len,
            => {
                return .{ .un_op = remapRefKeepOuter(inst_map, cdata.un_op) };
            },

            .alloc,
            .ret_ptr,
            .breakpoint,
            .wasm_memory_size,
            .runtime_nav_ptr,
            .work_item_id,
            .work_group_size,
            .work_group_id,
            .trap,
            .unreach,
            => return cdata,

            .add_with_overflow,
            .sub_with_overflow,
            .mul_with_overflow,
            .shl_with_overflow,
            .ptr_add,
            .ptr_sub,
            .ptr_elem_ptr,
            .slice_elem_ptr,
            .slice,
            => {
                const bin = uctx.air.extraData(Air.Bin, cdata.ty_pl.payload).data;
                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 2);
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, bin.lhs)));
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, bin.rhs)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .select, .mul_add, .legalize_vec_store_elem => {
                const bin = uctx.air.extraData(Air.Bin, cdata.pl_op.payload).data;
                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 2);
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, bin.lhs)));
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, bin.rhs)));
                return .{ .pl_op = .{
                    .operand = remapRefKeepOuter(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .aggregate_init => {
                const len = @as(usize, @intCast(cdata.ty_pl.ty.arrayLenIp(ip)));
                const elems_copy = try uctx.gpa.dupe(Air.Inst.Ref, @ptrCast(uctx.air.extra.items[cdata.ty_pl.payload..][0..len]));
                defer uctx.gpa.free(elems_copy);
                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, len);
                for (elems_copy) |e| {
                    uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, e)));
                }
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .union_init => {
                const old_p = cdata.ty_pl.payload;
                const field_index = uctx.air.extra.items[old_p];
                const init_ref: Air.Inst.Ref = @fromBackingInt(uctx.air.extra.items[old_p + 1]);
                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 2);
                uctx.air.extra.appendAssumeCapacity(field_index);
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, init_ref)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .struct_field_ptr, .agg_field_val, .spirv_runtime_array_len, .field_parent_ptr => {
                const old_p = cdata.ty_pl.payload;
                const op_ref: Air.Inst.Ref = @fromBackingInt(uctx.air.extra.items[old_p]);
                const field_index = uctx.air.extra.items[old_p + 1];
                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 2);
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, op_ref)));
                uctx.air.extra.appendAssumeCapacity(field_index);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .prefetch => {
                var pf = cdata.prefetch;
                pf.ptr = remapRefKeepOuter(inst_map, pf.ptr);
                return .{ .prefetch = pf };
            },

            .atomic_load => {
                var al = cdata.atomic_load;
                al.ptr = remapRefKeepOuter(inst_map, al.ptr);
                return .{ .atomic_load = al };
            },

            .wasm_memory_grow => {
                return .{ .pl_op = .{
                    .operand = remapRefKeepOuter(inst_map, cdata.pl_op.operand),
                    .payload = cdata.pl_op.payload,
                } };
            },

            else => unreachable,
        }
    }
};
