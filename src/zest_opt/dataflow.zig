//! Dataflow optimization pass for ZestOpt:
//! - Escape analysis & non-escaped `.alloc` forwarding / CSE / DSE
//! - Struct-field promotion & Zest `noalias` parameter field forwarding
//! - Dead-branch folding & single-exit `.block` flattening
//! - Write-only `.alloc` elimination
//! - Slice-load lowering & 128-bit shift lowering
//! - Loop-Invariant Code Motion (LICM)
//! - AIR body compaction

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const InternPool = @import("../InternPool.zig");
const Type = @import("../Type.zig");
const Value = @import("../Value.zig");
const Zcu = @import("../Zcu.zig");

const air_walk = @import("air_walk.zig");
const fold = @import("fold.zig");

const DataflowCtx = @This();
const FoldedBranch = fold.FoldedBranch;

pt: Zcu.PerThread,
gpa: Allocator,
air: *Air,
air_instructions: std.MultiArrayList(Air.Inst),
strip_dbg_locals: bool,
flatten_dbg_inline: bool,
preserve_safe_undef: bool,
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
/// Maps a read-only `ptr_slice_ptr_ptr(alias_or_alloc)` instruction to its underlying `.alloc`.
slice_ptr_ptr_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
/// Maps a read-only `ptr_slice_len_ptr(field_ptr)` instruction to its tracked `FieldKey`.
field_slice_len_ptr_of: std.AutoHashMapUnmanaged(Air.Inst.Index, FieldKey),
/// Maps a read-only `ptr_slice_ptr_ptr(field_ptr)` instruction to its tracked `FieldKey`.
field_slice_ptr_ptr_of: std.AutoHashMapUnmanaged(Air.Inst.Index, FieldKey),
/// Zest `noalias` `.arg` pointers (only populated when `is_zest`): maps arg inst -> `is_const`.
zest_param_ptrs: std.AutoHashMapUnmanaged(Air.Inst.Index, bool),
/// Maps a read-only `ptr_cast(*const T, param_arg)` to its underlying Zest `.arg`.
zest_param_alias_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
/// Maps `struct_field_ptr*` (on a tracked base) to its `(base, field_index)`.
field_ptr_of: std.AutoHashMapUnmanaged(Air.Inst.Index, FieldKey),
/// Maps read-only byte-reinterpreted pointer (`ptr_cast`/`bit_cast`/`ptr_add`/`ptr_elem_ptr`/
/// `slice_ptr`/`slice_elem_ptr`) derived from a promotable scalar integer `.alloc` to `(alloc, byte_off)`.
subword_ptr_of: std.AutoHashMapUnmanaged(Air.Inst.Index, SubwordPtr),
/// Maps read-only `slice(subword_ptr, len)` derived from a promotable scalar integer `.alloc`.
subword_slice_of: std.AutoHashMapUnmanaged(Air.Inst.Index, SubwordPtr),
/// Number of remaining live `.load`s per `.alloc` after forwarding.
remaining_loads: []u32,
/// For each `.loop`, `.block`, `.dbg_inline_block`, `.loop_switch_br`,
/// the list of promotable `.alloc`s modified inside it.
modified_in_scope: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(Air.Inst.Index)),
/// For each `.loop`, `.block`, `.dbg_inline_block`, `.loop_switch_br`,
/// the tracked pointer/field writes and unknown-write flag inside it.
field_mods_in_scope: std.AutoHashMapUnmanaged(Air.Inst.Index, ScopeFieldMods),
/// For each `.loop`, true iff an unknown or tracked memory write occurs on a path
/// that can reach `repeat(loop)` (excluding loop-exiting `return`/outer-`br` arms).
loop_backedge_mem_write: std.AutoHashMapUnmanaged(Air.Inst.Index, bool),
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
/// Deferred rewrites of `load(struct_field_ptr(alloc, fi))` -> `agg_field_val(whole_val, fi)`,
/// applied right after `forwardBody` (so `air.extra` appends don't invalidate `body` slices).
pending_agg_field_vals: std.ArrayListUnmanaged(PendingAggFieldVal),
/// Deferred rewrites of sub-word `load`s from read-only byte-reinterpreted pointers of a
/// promotable scalar integer `.alloc` -> `trunc(shr(val, off * 8))` (little-endian).
pending_subword_loads: std.ArrayListUnmanaged(PendingSubwordLoad),
/// Deferred lowering of small constant-length (1/2/4/8-byte) `[]u8` `.memcpy` into
/// unaligned scalar `load` + `store`, exposing `std.mem.asBytes(&local)` sources to
/// `subword_ptr_of` forwarding (e.g. `Wyhash.update` in `std.hash.autoHash`).
pending_small_memcpys: std.ArrayListUnmanaged(PendingSmallMemcpy),
/// Unsigned integer `[min, max]` ranges for SSA instructions (LLVM `ConstantRange` / CVP).
inst_ranges: AllocRangeMap,
/// Active enclosing `.block`/`.dbg_inline_block` exit-state accumulators for range joins.
block_exits: std.AutoHashMapUnmanaged(Air.Inst.Index, *BlockExitState),
/// Stack of trailing sibling bodies after currently-being-flattened single-exit blocks.
/// Any nested no-self-exit / early-exit block flattening truncates all tails from
/// `active_tails_base..` as well as its immediate sibling tail, so they must all be
/// checked for uncovered outer branch/repeat/switch_dispatch targets.
active_tails: std.ArrayListUnmanaged([]const Air.Inst.Index),
active_tails_base: usize,
/// Tracks whether any instruction was marked dead or hoisted (to skip compaction if nothing changed).
any_structural_change: bool,
/// Tracks whether any non-debug semantic transformation occurred (controls whether
/// `zest_opt.optimize` should run another dataflow/SROA/unwrap fixpoint round).
any_semantic_change: bool,
/// Per-instruction count of non-dead `.br` instructions targeting that block,
/// computed once before Step 2 to answer `canFlatten*` / `collectScopeMods` queries in O(1).
br_target_count: []u32,
/// Set whenever a `.br` is marked dead or a branch is folded away, indicating that
/// `br_target_count` is now a conservative upper bound rather than an exact count.
any_br_killed: bool,
/// True iff the live AIR contains at least one `.loop` instruction (used to skip LICM on loop-free functions).
has_any_loop: bool,

pub fn runDataflowPass(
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

    const br_target_count = try gpa.alloc(u32, inst_count);
    defer gpa.free(br_target_count);
    @memset(br_target_count, 0);

    var opt: DataflowCtx = .{
        .pt = pt,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .strip_dbg_locals = (opt_mode != .debug),
        .flatten_dbg_inline = (opt_mode == .fast or opt_mode == .small),
        // Always preserve `store_safe(..., undefined)` `0xaa` poisoning: in `.fast`/`.small`
        // modes Sema only emits `.store_safe` inside explicit `@setRuntimeSafety(true)` scopes.
        .preserve_safe_undef = true,
        .is_zest = is_zest,
        .repl = repl,
        .dead = dead,
        .promotable = promotable,
        .field_promotable = field_promotable,
        .const_alias_of = .empty,
        .slice_len_ptr_of = .empty,
        .slice_ptr_ptr_of = .empty,
        .field_slice_len_ptr_of = .empty,
        .field_slice_ptr_ptr_of = .empty,
        .zest_param_ptrs = .empty,
        .zest_param_alias_of = .empty,
        .field_ptr_of = .empty,
        .subword_ptr_of = .empty,
        .subword_slice_of = .empty,
        .remaining_loads = remaining_loads,
        .modified_in_scope = .empty,
        .field_mods_in_scope = .empty,
        .loop_backedge_mem_write = .empty,
        .hoisted_for_loop = .empty,
        .hoisted_set = hoisted_set,
        .flattened_blocks = flattened_blocks,
        .folded_branches = .empty,
        .prepend_before = .empty,
        .pending_agg_field_vals = .empty,
        .pending_subword_loads = .empty,
        .pending_small_memcpys = .empty,
        .inst_ranges = .empty,
        .block_exits = .empty,
        .active_tails = .empty,
        .active_tails_base = 0,
        .any_structural_change = false,
        .any_semantic_change = false,
        .br_target_count = br_target_count,
        .any_br_killed = false,
        .has_any_loop = false,
    };
    defer {
        air.instructions = opt.air_instructions.slice();
        var it1 = opt.modified_in_scope.valueIterator();
        while (it1.next()) |list| list.deinit(gpa);
        opt.modified_in_scope.deinit(gpa);

        var it_fm = opt.field_mods_in_scope.valueIterator();
        while (it_fm.next()) |fm| fm.deinit(gpa);
        opt.field_mods_in_scope.deinit(gpa);
        opt.loop_backedge_mem_write.deinit(gpa);

        var it2 = opt.hoisted_for_loop.valueIterator();
        while (it2.next()) |list| list.deinit(gpa);
        opt.hoisted_for_loop.deinit(gpa);

        opt.const_alias_of.deinit(gpa);
        opt.slice_len_ptr_of.deinit(gpa);
        opt.slice_ptr_ptr_of.deinit(gpa);
        opt.field_slice_len_ptr_of.deinit(gpa);
        opt.field_slice_ptr_ptr_of.deinit(gpa);
        opt.zest_param_ptrs.deinit(gpa);
        opt.zest_param_alias_of.deinit(gpa);
        opt.field_ptr_of.deinit(gpa);
        opt.subword_ptr_of.deinit(gpa);
        opt.subword_slice_of.deinit(gpa);
        opt.folded_branches.deinit(gpa);
        var it_prep = opt.prepend_before.valueIterator();
        while (it_prep.next()) |list| list.deinit(gpa);
        opt.prepend_before.deinit(gpa);
        opt.pending_agg_field_vals.deinit(gpa);
        opt.pending_subword_loads.deinit(gpa);
        opt.pending_small_memcpys.deinit(gpa);
        opt.inst_ranges.deinit(gpa);
        opt.block_exits.deinit(gpa);
        opt.active_tails.deinit(gpa);
    }

    // Step 0.5: Eliminate read-only local array copies (`for (arr) |x|` copying `[N]T` by value
    // when `arr` is never mutated after the copy and never escapes).
    try opt.eliminateReadOnlyArrayCopies();

    // Step 1: Identify candidate non-escaped `.alloc`s, local struct `.alloc`s,
    // and (when `is_zest`) `noalias` pointer parameters.
    try opt.findPromotableAllocs();

    // Step 1.5: Precompute exact per-block `.br` target counts and loop presence in one O(N)
    // walk so `collectScopeMods` and `forwardBody` block-flattening avoid repeated O(N*D)
    // `hasBrTargeting` subtree walks and loop-free functions skip LICM completely.
    opt.countBrTargetsBody(air.getMainBody());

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
        var agg_field_known: AggFieldKnownMap = .empty;
        defer agg_field_known.deinit(gpa);
        var mem_loads: MemCseState = .{};
        defer mem_loads.deinit(gpa);
        var ranges: RangeState = .{};
        defer ranges.deinit(gpa);
        _ = try opt.forwardBody(air.getMainBody(), &known, &last_store, &field_known, &field_last_store, &agg_field_known, &mem_loads, &ranges);
    }

    // Apply deferred `load(struct_field_ptr(copy_alloc, fi))` -> `agg_field_val(whole_val, fi)` rewrites
    // before Step 4 so `countLiveUsesBody` sees the `agg_field_val` operand and `copy_alloc` has 0 loads!
    if (opt.pending_agg_field_vals.items.len > 0) {
        for (opt.pending_agg_field_vals.items) |p| {
            if (opt.dead.isSet(@backingInt(p.load_inst))) continue;
            const resolved_op = opt.resolve(p.struct_operand);
            switch (p.kind) {
                .agg_field => {
                    const extra_idx: u32 = @intCast(opt.air.extra.items.len);
                    try opt.air.extra.appendSlice(opt.gpa, &.{ @backingInt(resolved_op), p.field_index });
                    opt.air_instructions.items(.tag)[@backingInt(p.load_inst)] = .agg_field_val;
                    opt.air_instructions.items(.data)[@backingInt(p.load_inst)] = .{
                        .ty_pl = .{
                            .ty = p.field_ty,
                            .payload = extra_idx,
                        },
                    };
                },
                .slice_ptr => {
                    opt.air_instructions.items(.tag)[@backingInt(p.load_inst)] = .slice_ptr;
                    opt.air_instructions.items(.data)[@backingInt(p.load_inst)] = .{
                        .ty_op = .{
                            .ty = p.field_ty,
                            .operand = resolved_op,
                        },
                    };
                },
                .slice_len => {
                    opt.air_instructions.items(.tag)[@backingInt(p.load_inst)] = .slice_len;
                    opt.air_instructions.items(.data)[@backingInt(p.load_inst)] = .{
                        .ty_op = .{
                            .ty = .usize,
                            .operand = resolved_op,
                        },
                    };
                },
            }
            opt.markStructuralChange();
        }
        opt.air.instructions = opt.air_instructions.slice();
    }

    // Apply deferred sub-word scalar `.alloc` load forwarding (`asBytes(&key)` -> `trunc(shr(val, off*8))`).
    if (opt.pending_subword_loads.items.len > 0) {
        const ip = &zcu.intern_pool;
        for (opt.pending_subword_loads.items) |p| {
            if (opt.dead.isSet(@backingInt(p.load_inst))) continue;
            opt.air.instructions = opt.air_instructions.slice();
            const src_val = opt.resolve(p.src_val);
            const src_ty = opt.air.typeOf(src_val, ip);
            var is_bool_src = false;
            var is_u1_src = false;
            const src_bits: u16, const need_src_bitcast: bool = switch (src_ty.zigTypeTag(zcu)) {
                .int => blk: {
                    const info = src_ty.intInfo(zcu);
                    if (info.bits == 1 and info.signedness == .unsigned) {
                        is_u1_src = true;
                        break :blk .{ 8, false };
                    }
                    break :blk .{ info.bits, info.signedness == .signed };
                },
                .bool => blk: {
                    is_bool_src = true;
                    break :blk .{ 8, false };
                },
                .@"enum" => blk: {
                    const bits = src_ty.bitSize(zcu);
                    if (bits != 8 and bits != 16 and bits != 32 and bits != 64) continue;
                    if (src_ty.abiSize(zcu) != bits / 8) continue;
                    break :blk .{ @intCast(bits), true };
                },
                .@"struct" => blk: {
                    if (src_ty.containerLayout(zcu) != .@"packed") continue;
                    const bits = src_ty.bitSize(zcu);
                    if (bits != 8 and bits != 16 and bits != 32 and bits != 64) continue;
                    break :blk .{ @intCast(bits), true };
                },
                else => continue,
            };
            const dst_bytes = subwordLoadByteSize(zcu, p.dst_ty) orelse continue;
            const dst_bits: u16 = @intCast(dst_bytes * 8);

            const u_src_ty: Type = switch (src_bits) {
                8 => Type.u8,
                16 => Type.u16,
                32 => Type.u32,
                64 => Type.u64,
                else => continue,
            };
            const u_dst_ty: Type = switch (dst_bits) {
                8 => Type.u8,
                16 => Type.u16,
                32 => Type.u32,
                64 => Type.u64,
                else => continue,
            };

            var cur_ref = src_val;
            if (is_bool_src) {
                const u1_idx = try opt.emitInstBefore(p.load_inst, .{
                    .tag = .bit_cast,
                    .data = .{ .ty_op = .{ .ty = Type.u1, .operand = cur_ref } },
                });
                const u8_idx = try opt.emitInstBefore(p.load_inst, .{
                    .tag = .int_cast,
                    .data = .{ .ty_op = .{ .ty = Type.u8, .operand = u1_idx.toRef() } },
                });
                cur_ref = u8_idx.toRef();
            } else if (is_u1_src) {
                const u8_idx = try opt.emitInstBefore(p.load_inst, .{
                    .tag = .int_cast,
                    .data = .{ .ty_op = .{ .ty = Type.u8, .operand = cur_ref } },
                });
                cur_ref = u8_idx.toRef();
            } else if (need_src_bitcast and (p.byte_off > 0 or dst_bits < src_bits)) {
                const cast_idx = try opt.emitInstBefore(p.load_inst, .{
                    .tag = .bit_cast,
                    .data = .{ .ty_op = .{ .ty = u_src_ty, .operand = cur_ref } },
                });
                cur_ref = cast_idx.toRef();
            }
            if (p.byte_off > 0) {
                const shift_ty = try opt.pt.intType(.unsigned, std.math.log2_int(u16, src_bits));
                const shift_ref = try opt.pt.intRef(shift_ty, @as(u64, p.byte_off) * 8);
                const shr_idx = try opt.emitInstBefore(p.load_inst, .{
                    .tag = .shr,
                    .data = .{ .bin_op = .{ .lhs = cur_ref, .rhs = shift_ref } },
                });
                cur_ref = shr_idx.toRef();
            }
            const load_raw = @backingInt(p.load_inst);
            if (p.dst_ty.toIntern() == u_dst_ty.toIntern()) {
                if (dst_bits < src_bits) {
                    opt.air_instructions.items(.tag)[load_raw] = .trunc;
                    opt.air_instructions.items(.data)[load_raw] = .{ .ty_op = .{ .ty = u_dst_ty, .operand = cur_ref } };
                } else {
                    opt.air_instructions.items(.tag)[load_raw] = .bit_cast;
                    opt.air_instructions.items(.data)[load_raw] = .{ .ty_op = .{ .ty = p.dst_ty, .operand = cur_ref } };
                }
            } else {
                if (dst_bits < src_bits) {
                    const trunc_idx = try opt.emitInstBefore(p.load_inst, .{
                        .tag = .trunc,
                        .data = .{ .ty_op = .{ .ty = u_dst_ty, .operand = cur_ref } },
                    });
                    cur_ref = trunc_idx.toRef();
                }
                opt.air_instructions.items(.tag)[load_raw] = .bit_cast;
                opt.air_instructions.items(.data)[load_raw] = .{ .ty_op = .{ .ty = p.dst_ty, .operand = cur_ref } };
            }
            opt.air.instructions = opt.air_instructions.slice();
            opt.markStructuralChange();
        }
    }

    // Step 4: Write-only `.alloc` elimination:
    // First eliminate any unused non-volatile `.load`s of promotable/field_promotable local
    // `.alloc`s (e.g. a struct-return `.load` whose consumer `.store` was eliminated on the
    // previous pass) so their source `.alloc` can also be eliminated!
    if (opt.hasDeadLoadCandidates()) {
        try opt.eliminateDeadLocalLoads();
    }
    // Any promotable `.alloc` with 0 remaining live loads has all its stores
    // (and `dbg_var_ptr`s and the `.alloc` itself) eliminated!
    var eliminated_any_alloc = false;
    if (opt.hasAnyWriteOnlyAlloc()) {
        _ = opt.eliminateWriteOnlyAllocs(air.getMainBody(), &eliminated_any_alloc);
    }

    // Step 4a: Apply deferred small constant-length (1/2/4/8-byte) `.memcpy` lowering ->
    // `load(uN)` + `store(uN)` (after Step 4 so newly appended indices never touch `inst_count`-sized tables).
    if (opt.pending_small_memcpys.items.len > 0) {
        const ip = &zcu.intern_pool;
        for (opt.pending_small_memcpys.items) |p| {
            if (opt.dead.isSet(@backingInt(p.inst))) continue;
            opt.air.instructions = opt.air_instructions.slice();
            const dst_slice = opt.resolve(p.dst_slice);
            const src_slice = opt.resolve(p.src_slice);
            const dst_ty = opt.air.typeOf(dst_slice, ip);
            const src_ty = opt.air.typeOf(src_slice, ip);
            const u_ty: Type = switch (p.byte_len) {
                1 => Type.u8,
                2 => Type.u16,
                4 => Type.u32,
                8 => Type.u64,
                else => continue,
            };
            var src_ptr_ref = if (p.src_ptr != .none) opt.resolve(p.src_ptr) else Air.Inst.Ref.none;
            if (src_ptr_ref == .none) {
                var many_info = src_ty.ptrInfo(zcu);
                many_info.flags.size = .many;
                const many_ty = try opt.pt.ptrType(many_info);
                const sp_idx = try opt.emitInstBefore(p.inst, .{
                    .tag = .slice_ptr,
                    .data = .{ .ty_op = .{ .ty = many_ty, .operand = src_slice } },
                });
                src_ptr_ref = sp_idx.toRef();
            }
            var dst_ptr_ref = if (p.dst_ptr != .none) opt.resolve(p.dst_ptr) else Air.Inst.Ref.none;
            if (dst_ptr_ref == .none) {
                var many_info = dst_ty.ptrInfo(zcu);
                many_info.flags.size = .many;
                const many_ty = try opt.pt.ptrType(many_info);
                const dp_idx = try opt.emitInstBefore(p.inst, .{
                    .tag = .slice_ptr,
                    .data = .{ .ty_op = .{ .ty = many_ty, .operand = dst_slice } },
                });
                dst_ptr_ref = dp_idx.toRef();
            }

            var src_u_ptr_info = src_ty.ptrInfo(zcu);
            src_u_ptr_info.flags.size = .one;
            src_u_ptr_info.flags.alignment = .@"1";
            src_u_ptr_info.flags.is_const = true;
            src_u_ptr_info.sentinel = .none;
            src_u_ptr_info.packed_offset = .{ .host_size = 0, .bit_offset = 0 };
            src_u_ptr_info.flags.vector_index = .none;
            src_u_ptr_info.child = u_ty.toIntern();
            const src_u_ptr_ty = try opt.pt.ptrType(src_u_ptr_info);

            var dst_u_ptr_info = dst_ty.ptrInfo(zcu);
            dst_u_ptr_info.flags.size = .one;
            dst_u_ptr_info.flags.alignment = .@"1";
            dst_u_ptr_info.flags.is_const = false;
            dst_u_ptr_info.sentinel = .none;
            dst_u_ptr_info.packed_offset = .{ .host_size = 0, .bit_offset = 0 };
            dst_u_ptr_info.flags.vector_index = .none;
            dst_u_ptr_info.child = u_ty.toIntern();
            const dst_u_ptr_ty = try opt.pt.ptrType(dst_u_ptr_info);

            const src_cast_idx = try opt.emitInstBefore(p.inst, .{
                .tag = .ptr_cast,
                .data = .{ .ty_op = .{ .ty = src_u_ptr_ty, .operand = src_ptr_ref } },
            });
            const load_idx = try opt.emitInstBefore(p.inst, .{
                .tag = .load,
                .data = .{ .ty_op = .{ .ty = u_ty, .operand = src_cast_idx.toRef() } },
            });
            const dst_cast_idx = try opt.emitInstBefore(p.inst, .{
                .tag = .ptr_cast,
                .data = .{ .ty_op = .{ .ty = dst_u_ptr_ty, .operand = dst_ptr_ref } },
            });
            const raw = @backingInt(p.inst);
            opt.air_instructions.items(.tag)[raw] = .store;
            opt.air_instructions.items(.data)[raw] = .{
                .bin_op = .{ .lhs = dst_cast_idx.toRef(), .rhs = load_idx.toRef() },
            };
            opt.air.instructions = opt.air_instructions.slice();
            opt.markStructuralChange();
        }
    }

    // Step 4b: Lower slice `.load`s that are only used for element indexing (`slice_elem_val` /
    // `slice_elem_ptr`) into `ptr_slice_ptr_ptr` + `load([*]T)` + `ptr_elem_val`/`ptr_elem_ptr`,
    // eliminating 16-byte `vmovdqu` slice loads and stack spills on every `self.slice[i]` access!
    try opt.lowerSliceLoads();

    // Step 4c: Lower 128-bit integer right-shifts by constant 64..127 (and fuse `trunc(u64/i64, x >> k)`)
    // to straight-line 64-bit `[2]u64`/`[2]i64` bitcast/extract operations, eliminating slow multi-word
    // `shrd` shift loops (e.g. in `Wyhash.hash`).
    try opt.lowerU128Ops();

    // Step 5: Top-down Loop-Invariant Code Motion (LICM) for pure, always-safe ops.
    if (!is_second_pass and opt.has_any_loop) {
        _ = try opt.licmBody(air.getMainBody());
    }

    // Step 6: Compact all bodies in `air.extra` (removing dead & hoisted instructions,
    // and inserting hoisted instructions right before their `.loop`).
    if (opt.any_structural_change) {
        try opt.compactMainBody();
    }

    return eliminated_any_alloc or opt.folded_branches.count() > 0 or opt.any_semantic_change;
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

const AggFieldKey = union(enum) {
    agg_field: struct { val: Air.Inst.Index, field: u32 },
    slice_ptr: Air.Inst.Index,
    slice_len: Air.Inst.Index,
    ptr_elem_ptr: struct { base: Air.Inst.Ref, idx: Air.Inst.Ref, ty: InternPool.Index },
    bit_cast: struct { operand: Air.Inst.Index, ty: InternPool.Index },
    int_cast: struct { operand: Air.Inst.Index, ty: InternPool.Index },
};
const AggFieldKnownMap = std.AutoHashMapUnmanaged(AggFieldKey, Air.Inst.Ref);
const PendingAggFieldVal = struct {
    kind: enum { agg_field, slice_ptr, slice_len } = .agg_field,
    load_inst: Air.Inst.Index,
    struct_operand: Air.Inst.Ref,
    field_index: u32 = 0,
    field_ty: Type,
};

const SubwordPtr = struct {
    alloc: Air.Inst.Index,
    byte_off: u32,
};

const PendingSubwordLoad = struct {
    load_inst: Air.Inst.Index,
    src_val: Air.Inst.Ref,
    byte_off: u32,
    dst_ty: Type,
};
const PendingSmallMemcpy = struct {
    inst: Air.Inst.Index,
    dst_slice: Air.Inst.Ref,
    src_slice: Air.Inst.Ref,
    dst_ptr: Air.Inst.Ref,
    src_ptr: Air.Inst.Ref,
    byte_len: u8,
};

fn isSubwordScalarAlloc(zcu: *const Zcu, alloc_ptr_ty: Type) ?u32 {
    if (zcu.getTarget().cpu.arch.endian() != .little) return null;
    if (alloc_ptr_ty.zigTypeTag(zcu) != .pointer or alloc_ptr_ty.ptrSize(zcu) != .one) return null;
    const child = alloc_ptr_ty.childType(zcu);
    switch (child.zigTypeTag(zcu)) {
        .int => {
            const info = child.intInfo(zcu);
            if (info.bits == 1 and info.signedness == .unsigned) return 1;
            return switch (info.bits) {
                8 => 1,
                16 => 2,
                32 => 4,
                64 => 8,
                else => null,
            };
        },
        .bool => return 1,
        .@"enum" => {
            const bits = child.bitSize(zcu);
            const bytes: u32 = switch (bits) {
                8 => 1,
                16 => 2,
                32 => 4,
                64 => 8,
                else => return null,
            };
            if (child.abiSize(zcu) != bytes) return null;
            return bytes;
        },
        .@"struct" => {
            if (child.containerLayout(zcu) != .@"packed") return null;
            const bits = child.bitSize(zcu);
            const bytes: u32 = switch (bits) {
                8 => 1,
                16 => 2,
                32 => 4,
                64 => 8,
                else => return null,
            };
            if (child.abiSize(zcu) != bytes) return null;
            return bytes;
        },
        else => return null,
    }
}

fn subwordLoadByteSize(zcu: *const Zcu, dst_ty: Type) ?u32 {
    switch (dst_ty.zigTypeTag(zcu)) {
        .int => {
            const bits = dst_ty.intInfo(zcu).bits;
            return switch (bits) {
                8 => 1,
                16 => 2,
                32 => 4,
                64 => 8,
                else => null,
            };
        },
        .array => {
            const child = dst_ty.childType(zcu);
            if (child.toIntern() != .u8_type) return null;
            const len = dst_ty.arrayLen(zcu);
            return switch (len) {
                1, 2, 4, 8 => @intCast(len),
                else => null,
            };
        },
        else => return null,
    }
}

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

pub fn resolve(opt: *const DataflowCtx, ref: Air.Inst.Ref) Air.Inst.Ref {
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
// Step 0.5: Read-Only Local Array Copy Elimination (LLVM MemCpyOpt / SROA)
// ============================================================================

const ArrayCopyUseCtx = struct {
    counts: []u32,
};

fn countInstUseCb(ctx: *ArrayCopyUseCtx, ref_ptr: *Air.Inst.Ref) void {
    if (ref_ptr.toIndexAllowNone()) |idx| {
        const bi = @backingInt(idx);
        if (bi < ctx.counts.len) ctx.counts[bi] += 1;
    }
}

const RefMatchCtx = struct {
    target: Air.Inst.Index,
    count: u32,
};

fn countTargetRefCb(ctx: *RefMatchCtx, ref_ptr: *Air.Inst.Ref) void {
    if (ref_ptr.toIndexAllowNone()) |idx| {
        if (idx == ctx.target) ctx.count += 1;
    }
}

/// Returns `true` for debug variable/argument metadata ops (`dbg_var_ptr`,
/// `dbg_var_val`, `dbg_arg_inline`), all of which use `.pl_op.operand` and are
/// stripped in Step 3 whenever `opt.strip_dbg_locals` is enabled.
inline fn isDbgVarTag(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        .dbg_var_ptr, .dbg_var_val, .dbg_arg_inline => true,
        else => false,
    };
}

/// Counts operand references to `target` in `body` (recursing into child bodies).
/// Intentionally does NOT skip `opt.dead`: Step 0.5 Loop 2 compares this against the
/// pre-Loop-2 `use_counts` table (which includes earlier dead-marked copy loads), so
/// both counts must remain on the same basis. Skips `dbg_var_*`/`dbg_arg_inline`
/// when `opt.strip_dbg_locals` is enabled to match `use_counts`.
fn countRefsInBody(opt: *const DataflowCtx, body: []const Air.Inst.Index, target: Air.Inst.Index) u32 {
    var total: u32 = 0;
    const tags = opt.air.instructions.items(.tag);
    for (body) |inst| {
        const tag = tags[@backingInt(inst)];
        if (opt.strip_dbg_locals and isDbgVarTag(tag)) continue;
        var rctx: RefMatchCtx = .{ .target = target, .count = 0 };
        air_walk.forEachOperandAir(opt.pt.zcu, opt.air, inst, &rctx, countTargetRefCb);
        total += rctx.count;
        switch (tag) {
            .block, .loop => total += opt.countRefsInBody(opt.air.unwrapBlock(inst).body, target),
            .dbg_inline_block => total += opt.countRefsInBody(opt.air.unwrapDbgBlock(inst).body, target),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                total += opt.countRefsInBody(cb.then_body, target);
                total += opt.countRefsInBody(cb.else_body, target);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| total += opt.countRefsInBody(case.body, target);
                const eb = it.elseBody();
                if (eb.len > 0) total += opt.countRefsInBody(eb, target);
            },
            .@"try", .try_cold => total += opt.countRefsInBody(opt.air.unwrapTry(inst).else_body, target),
            .try_ptr, .try_ptr_cold => total += opt.countRefsInBody(opt.air.unwrapTryPtr(inst).else_body, target),
            else => {},
        }
    }
    return total;
}

fn bodyWritesAlloc(
    opt: *const DataflowCtx,
    body: []const Air.Inst.Index,
    src_alloc: Air.Inst.Index,
    root_of: []const Air.Inst.Index,
) bool {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        const bi = @backingInt(inst);
        if (opt.dead.isSet(bi)) continue;
        switch (tags[bi]) {
            .store, .store_safe => {
                if (datas[bi].bin_op.lhs.toIndexAllowNone()) |lhs_idx| {
                    if (lhs_idx == src_alloc or root_of[@backingInt(lhs_idx)] == src_alloc) return true;
                }
            },
            .block, .loop => if (opt.bodyWritesAlloc(opt.air.unwrapBlock(inst).body, src_alloc, root_of)) return true,
            .dbg_inline_block => if (opt.bodyWritesAlloc(opt.air.unwrapDbgBlock(inst).body, src_alloc, root_of)) return true,
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                if (opt.bodyWritesAlloc(cb.then_body, src_alloc, root_of)) return true;
                if (opt.bodyWritesAlloc(cb.else_body, src_alloc, root_of)) return true;
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (opt.bodyWritesAlloc(case.body, src_alloc, root_of)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and opt.bodyWritesAlloc(eb, src_alloc, root_of)) return true;
            },
            .@"try", .try_cold => if (opt.bodyWritesAlloc(opt.air.unwrapTry(inst).else_body, src_alloc, root_of)) return true,
            .try_ptr, .try_ptr_cold => if (opt.bodyWritesAlloc(opt.air.unwrapTryPtr(inst).else_body, src_alloc, root_of)) return true,
            else => {},
        }
    }
    return false;
}

/// Returns the sibling slice after `st_inst` iff `load_inst` precedes `st_inst`
/// in the same body with zero intervening writes to `src_alloc` (or pointers derived from it).
fn findLoadStoreTailBody(
    opt: *const DataflowCtx,
    body: []const Air.Inst.Index,
    load_inst: Air.Inst.Index,
    st_inst: Air.Inst.Index,
    src_alloc: Air.Inst.Index,
    root_of: []const Air.Inst.Index,
) ?[]const Air.Inst.Index {
    const tags = opt.air.instructions.items(.tag);
    var load_pos: ?usize = null;
    for (body, 0..) |inst, i| {
        if (opt.dead.isSet(@backingInt(inst))) continue;
        if (inst == load_inst) load_pos = i;
        if (inst == st_inst) {
            const lp = load_pos orelse return null;
            if (opt.bodyWritesAlloc(body[lp + 1 .. i], src_alloc, root_of)) return null;
            return body[i + 1 ..];
        }
        switch (tags[@backingInt(inst)]) {
            .block, .loop => {
                if (opt.findLoadStoreTailBody(opt.air.unwrapBlock(inst).body, load_inst, st_inst, src_alloc, root_of)) |tail| return tail;
            },
            .dbg_inline_block => {
                if (opt.findLoadStoreTailBody(opt.air.unwrapDbgBlock(inst).body, load_inst, st_inst, src_alloc, root_of)) |tail| return tail;
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                if (opt.findLoadStoreTailBody(cb.then_body, load_inst, st_inst, src_alloc, root_of)) |tail| return tail;
                if (opt.findLoadStoreTailBody(cb.else_body, load_inst, st_inst, src_alloc, root_of)) |tail| return tail;
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (opt.findLoadStoreTailBody(case.body, load_inst, st_inst, src_alloc, root_of)) |tail| return tail;
                }
                const eb = it.elseBody();
                if (eb.len > 0) {
                    if (opt.findLoadStoreTailBody(eb, load_inst, st_inst, src_alloc, root_of)) |tail| return tail;
                }
            },
            .@"try", .try_cold => {
                if (opt.findLoadStoreTailBody(opt.air.unwrapTry(inst).else_body, load_inst, st_inst, src_alloc, root_of)) |tail| return tail;
            },
            .try_ptr, .try_ptr_cold => {
                if (opt.findLoadStoreTailBody(opt.air.unwrapTryPtr(inst).else_body, load_inst, st_inst, src_alloc, root_of)) |tail| return tail;
            },
            else => {},
        }
    }
    return null;
}

fn findStoreTailBody(
    opt: *const DataflowCtx,
    body: []const Air.Inst.Index,
    store_inst: Air.Inst.Index,
) ?[]const Air.Inst.Index {
    const tags = opt.air.instructions.items(.tag);
    for (body, 0..) |inst, i| {
        if (inst == store_inst) return body[i + 1 ..];
        switch (tags[@backingInt(inst)]) {
            .block, .loop => {
                if (opt.findStoreTailBody(opt.air.unwrapBlock(inst).body, store_inst)) |tail| return tail;
            },
            .dbg_inline_block => {
                if (opt.findStoreTailBody(opt.air.unwrapDbgBlock(inst).body, store_inst)) |tail| return tail;
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                if (opt.findStoreTailBody(cb.then_body, store_inst)) |tail| return tail;
                if (opt.findStoreTailBody(cb.else_body, store_inst)) |tail| return tail;
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (opt.findStoreTailBody(case.body, store_inst)) |tail| return tail;
                }
                const eb = it.elseBody();
                if (eb.len > 0) {
                    if (opt.findStoreTailBody(eb, store_inst)) |tail| return tail;
                }
            },
            .@"try", .try_cold => {
                if (opt.findStoreTailBody(opt.air.unwrapTry(inst).else_body, store_inst)) |tail| return tail;
            },
            .try_ptr, .try_ptr_cold => {
                if (opt.findStoreTailBody(opt.air.unwrapTryPtr(inst).else_body, store_inst)) |tail| return tail;
            },
            else => {},
        }
    }
    return null;
}

fn collectLiveInsts(
    opt: *const DataflowCtx,
    body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const tags = opt.air.instructions.items(.tag);
    for (body) |inst| {
        try out.append(opt.gpa, inst);
        switch (tags[@backingInt(inst)]) {
            .block, .loop => try opt.collectLiveInsts(opt.air.unwrapBlock(inst).body, out),
            .dbg_inline_block => try opt.collectLiveInsts(opt.air.unwrapDbgBlock(inst).body, out),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                try opt.collectLiveInsts(cb.then_body, out);
                try opt.collectLiveInsts(cb.else_body, out);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try opt.collectLiveInsts(case.body, out);
                const eb = it.elseBody();
                if (eb.len > 0) try opt.collectLiveInsts(eb, out);
            },
            .@"try", .try_cold => try opt.collectLiveInsts(opt.air.unwrapTry(inst).else_body, out),
            .try_ptr, .try_ptr_cold => try opt.collectLiveInsts(opt.air.unwrapTryPtr(inst).else_body, out),
            else => {},
        }
    }
}

fn eliminateReadOnlyArrayCopies(opt: *DataflowCtx) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const gpa = opt.gpa;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    const inst_count = tags.len;

    // Fast path: check if any large array `.alloc` exists at all.
    var has_large_array_alloc = false;
    for (tags, 0..) |tag, i| {
        if (tag == .alloc) {
            const ptr_ty = datas[i].ty;
            if (ptr_ty.zigTypeTag(zcu) == .pointer and ptr_ty.ptrSize(zcu) == .one and !ptr_ty.isVolatilePtr(zcu)) {
                const child = ptr_ty.childType(zcu);
                if (child.zigTypeTag(zcu) == .array and child.abiSize(zcu) > 16) {
                    has_large_array_alloc = true;
                    break;
                }
            }
        }
    }
    if (!has_large_array_alloc) return;

    const main_body = opt.air.getMainBody();
    var live_insts: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer live_insts.deinit(gpa);
    try opt.collectLiveInsts(main_body, &live_insts);

    const none_idx: Air.Inst.Index = @fromBackingInt(std.math.maxInt(u32));
    const root_of = try gpa.alloc(Air.Inst.Index, inst_count);
    defer gpa.free(root_of);
    @memset(root_of, none_idx);

    const is_arr_alloc = try gpa.alloc(bool, inst_count);
    defer gpa.free(is_arr_alloc);
    @memset(is_arr_alloc, false);

    for (live_insts.items) |inst| {
        const i = @backingInt(inst);
        if (tags[i] == .alloc) {
            const ptr_ty = datas[i].ty;
            if (ptr_ty.zigTypeTag(zcu) == .pointer and ptr_ty.ptrSize(zcu) == .one and !ptr_ty.isVolatilePtr(zcu)) {
                const child = ptr_ty.childType(zcu);
                if (child.zigTypeTag(zcu) == .array and child.abiSize(zcu) > 16) {
                    is_arr_alloc[i] = true;
                    root_of[i] = inst;
                }
            }
        }
    }

    // Propagate pointer derivations (small fixed-point over live instruction order, 2 passes).
    for (0..2) |_| {
        for (live_insts.items) |inst| {
            const i = @backingInt(inst);
            if (root_of[i] != none_idx) continue;
            const src_ref: ?Air.Inst.Ref = switch (tags[i]) {
                .ptr_cast, .array_to_slice, .slice_ptr => datas[i].ty_op.operand,
                .ptr_elem_ptr => opt.air.extraData(Air.Bin, datas[i].ty_pl.payload).data.lhs,
                else => null,
            };
            if (src_ref) |sr| {
                if (sr.toIndexAllowNone()) |sidx| {
                    const sbi = @backingInt(sidx);
                    if (sbi < inst_count) {
                        const r = root_of[sbi];
                        if (r != none_idx) root_of[i] = r;
                    }
                }
            }
        }
    }

    const use_counts = try gpa.alloc(u32, inst_count);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);

    const store_counts = try gpa.alloc(u32, inst_count);
    defer gpa.free(store_counts);
    @memset(store_counts, 0);

    const init_store = try gpa.alloc(Air.Inst.Index, inst_count);
    defer gpa.free(init_store);
    @memset(init_store, none_idx);

    const has_elem_write = try gpa.alloc(bool, inst_count);
    defer gpa.free(has_elem_write);
    @memset(has_elem_write, false);

    const escaped = try gpa.alloc(bool, inst_count);
    defer gpa.free(escaped);
    @memset(escaped, false);

    var uctx: ArrayCopyUseCtx = .{ .counts = use_counts };
    for (live_insts.items) |inst| {
        const i = @backingInt(inst);
        const tag = tags[i];
        // When `strip_dbg_locals` is enabled, debug variable/inline-arg ops will be
        // stripped in Step 3 and must not inflate `use_counts` or mark array allocs
        // escaped on Pass 0 (since `markDeadDbg` does not force a second pass).
        if (opt.strip_dbg_locals and isDbgVarTag(tag)) continue;
        air_walk.forEachOperandAir(zcu, opt.air, inst, &uctx, countInstUseCb);

        switch (tag) {
            .store, .store_safe => {
                const bin = datas[i].bin_op;
                if (bin.lhs.toIndexAllowNone()) |lhs_idx| {
                    const lbi = @backingInt(lhs_idx);
                    if (lbi < inst_count) {
                        if (is_arr_alloc[lbi]) {
                            if (store_counts[lbi] == 0) init_store[lbi] = inst;
                            store_counts[lbi] += 1;
                        } else if (root_of[lbi] != none_idx) {
                            has_elem_write[@backingInt(root_of[lbi])] = true;
                        }
                    }
                }
                if (bin.rhs.toIndexAllowNone()) |rhs_idx| {
                    const rbi = @backingInt(rhs_idx);
                    if (rbi < inst_count) {
                        const r = root_of[rbi];
                        if (r != none_idx) escaped[@backingInt(r)] = true;
                    }
                }
            },
            .load, .ptr_cast, .array_to_slice, .slice_ptr, .slice_len, .dbg_var_ptr, .dbg_var_val, .dbg_arg_inline => {},
            .ptr_elem_val, .slice_elem_val => {
                if (datas[i].bin_op.rhs.toIndexAllowNone()) |rhs_idx| {
                    const rbi = @backingInt(rhs_idx);
                    if (rbi < inst_count) {
                        const r = root_of[rbi];
                        if (r != none_idx) escaped[@backingInt(r)] = true;
                    }
                }
            },
            .ptr_elem_ptr => {
                const extra = opt.air.extraData(Air.Bin, datas[i].ty_pl.payload).data;
                if (extra.rhs.toIndexAllowNone()) |rhs_idx| {
                    const rbi = @backingInt(rhs_idx);
                    if (rbi < inst_count) {
                        const r = root_of[rbi];
                        if (r != none_idx) escaped[@backingInt(r)] = true;
                    }
                }
            },
            else => {
                const EscapeMarkCtx = struct {
                    root_of: []const Air.Inst.Index,
                    escaped: []bool,
                    none_idx: Air.Inst.Index,
                    fn cb(c: *@This(), ref_ptr: *Air.Inst.Ref) void {
                        if (ref_ptr.toIndexAllowNone()) |oidx| {
                            const obi = @backingInt(oidx);
                            if (obi < c.root_of.len) {
                                const r = c.root_of[obi];
                                if (r != c.none_idx) c.escaped[@backingInt(r)] = true;
                            }
                        }
                    }
                };
                var ectx: EscapeMarkCtx = .{ .root_of = root_of, .escaped = escaped, .none_idx = none_idx };
                air_walk.forEachOperandAir(zcu, opt.air, inst, &ectx, EscapeMarkCtx.cb);
            },
        }
    }

    // Rewrite read-only by-value array loads (`for (arr) |x|` emitting `val = load([N]T, src); array_elem_val(val, i)`)
    // directly into in-place `ptr_elem_val(src, i)` when `src` never escapes and has zero writes in `tail`!
    // Note: instructions marked dead here or below stay in `air` bodies until Step 6 compaction,
    // so Steps 1-5 must skip `opt.dead.isSet(...)` before inspecting or rewriting instructions.
    for (live_insts.items) |inst| {
        const lbi = @backingInt(inst);
        if (opt.dead.isSet(lbi) or tags[lbi] != .load) continue;
        const src_alloc = datas[lbi].ty_op.operand.toIndexAllowNone() orelse continue;
        const sbi = @backingInt(src_alloc);
        if (sbi >= inst_count or !is_arr_alloc[sbi] or escaped[sbi]) continue;
        if (use_counts[lbi] == 0) continue;

        // Verify every non-debug use of `load_inst` is `.array_elem_val(load_inst, idx)` (as `lhs`).
        var elem_uses: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer elem_uses.deinit(gpa);
        var dbg_uses: u32 = 0;
        var has_dbg_ref = false;
        var all_elem_val = true;
        for (live_insts.items) |uinst| {
            const ubi = @backingInt(uinst);
            switch (tags[ubi]) {
                .array_elem_val => {
                    const bin = datas[ubi].bin_op;
                    if (bin.lhs == inst.toRef()) {
                        try elem_uses.append(gpa, uinst);
                    }
                    if (bin.rhs == inst.toRef()) {
                        all_elem_val = false;
                        break;
                    }
                },
                .dbg_var_val, .dbg_arg_inline, .dbg_var_ptr => {
                    if (datas[ubi].pl_op.operand == inst.toRef()) {
                        has_dbg_ref = true;
                        if (!opt.strip_dbg_locals) dbg_uses += 1;
                    }
                },
                else => {},
            }
        }
        if (!all_elem_val or elem_uses.items.len == 0) continue;
        if (elem_uses.items.len + dbg_uses != use_counts[lbi]) continue;

        const tail = opt.findStoreTailBody(main_body, inst) orelse continue;
        const tail_uses = opt.countRefsInBody(tail, inst);
        if (tail_uses != use_counts[lbi]) continue;
        if (opt.bodyWritesAlloc(tail, src_alloc, root_of)) continue;

        const src_ptr_ty = datas[sbi].ty;
        const src_ptr_info = src_ptr_ty.ptrInfo(zcu);
        var many_ptr_info = src_ptr_info;
        many_ptr_info.flags.size = .many;
        many_ptr_info.child = src_ptr_ty.childType(zcu).childType(zcu).toIntern();
        const many_ptr_ty = try opt.pt.ptrType(many_ptr_info);

        // Reuse `load_inst` in place as `ptr_cast([*]T, src_alloc)` so every `ptr_elem_val`
        // gets a valid `.many` pointer with element type `T` and zero extra stack copy!
        opt.air_instructions.items(.tag)[lbi] = .ptr_cast;
        opt.air_instructions.items(.data)[lbi] = .{ .ty_op = .{
            .ty = many_ptr_ty,
            .operand = src_alloc.toRef(),
        } };
        for (elem_uses.items) |uinst| {
            const ubi = @backingInt(uinst);
            opt.air_instructions.items(.tag)[ubi] = .ptr_elem_val;
            opt.air_instructions.items(.data)[ubi].bin_op.lhs = inst.toRef();
        }
        // Mark any debug var/inline-arg op referencing the old array load dead
        // (its type changed from `[N]T` to `[*]T`, so Steps 1-2 must not see it).
        if (has_dbg_ref) {
            for (live_insts.items) |uinst| {
                const ubi = @backingInt(uinst);
                if (isDbgVarTag(tags[ubi]) and datas[ubi].pl_op.operand == inst.toRef()) {
                    if (opt.strip_dbg_locals) {
                        opt.markDeadDbg(uinst);
                    } else {
                        opt.markDead(uinst);
                    }
                }
            }
        }
        opt.markStructuralChange();
        opt.air.instructions = opt.air_instructions.slice();
    }

    var any_replaced = false;
    for (0..inst_count) |i| {
        if (!is_arr_alloc[i] or opt.dead.isSet(i)) continue;
        if (store_counts[i] != 1 or has_elem_write[i] or escaped[i]) continue;
        const dst_alloc: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(i)));
        const st_inst = init_store[i];
        if (opt.dead.isSet(@backingInt(st_inst))) continue;
        const st_rhs = datas[@backingInt(st_inst)].bin_op.rhs;
        const load_inst = st_rhs.toIndexAllowNone() orelse continue;
        const lbi = @backingInt(load_inst);
        if (lbi >= inst_count or opt.dead.isSet(lbi) or tags[lbi] != .load or use_counts[lbi] != 1) continue;
        const raw_src = datas[lbi].ty_op.operand.toIndexAllowNone() orelse continue;
        // If `raw_src` was itself eliminated earlier in this loop, resolve to the canonical
        // live array alloc so `bodyWritesAlloc` checks writes to the real target and `repl` stays direct.
        const src_alloc = opt.resolve(raw_src.toRef()).toIndexAllowNone() orelse continue;
        const sbi = @backingInt(src_alloc);
        if (sbi >= inst_count or opt.dead.isSet(sbi) or src_alloc == dst_alloc or !is_arr_alloc[sbi] or escaped[sbi]) continue;
        if (datas[i].ty.toIntern() != datas[sbi].ty.toIntern()) continue;

        const tail = opt.findLoadStoreTailBody(main_body, load_inst, st_inst, src_alloc, root_of) orelse continue;
        // All uses of `dst_alloc` (except `st_inst` itself) must lie in `tail`,
        // and `src_alloc` must have zero writes anywhere in `tail`.
        if (use_counts[i] < 1) continue;
        const tail_uses = opt.countRefsInBody(tail, dst_alloc);
        if (tail_uses + 1 != use_counts[i]) continue;
        if (opt.bodyWritesAlloc(tail, src_alloc, root_of)) continue;

        opt.repl[i] = src_alloc.toRef();
        opt.markDead(dst_alloc);
        opt.markDead(st_inst);
        opt.markDead(load_inst);
        any_replaced = true;
    }

    if (any_replaced) {
        for (live_insts.items) |inst| {
            const bi = @backingInt(inst);
            if (opt.dead.isSet(bi)) continue;
            // Strip any debug var/inline-arg op that still references a dead copy
            // load or eliminated array alloc before Steps 1-2 inspect live AIR.
            if (opt.strip_dbg_locals and isDbgVarTag(tags[bi])) {
                if (datas[bi].pl_op.operand.toIndexAllowNone()) |op_idx| {
                    const obi = @backingInt(op_idx);
                    if (obi < opt.dead.bit_length and opt.dead.isSet(obi)) {
                        opt.markDeadDbg(inst);
                        continue;
                    }
                }
            }
            air_walk.forEachOperand(opt, inst, rewriteOperandCallback);
        }
    }
}

// ============================================================================
// Step 1: Escape Analysis for `.alloc`
// ============================================================================

fn findPromotableAllocs(opt: *DataflowCtx) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    // Initially mark every live non-volatile `.alloc` with non-zero-bit child as promotable,
    // and every non-packed struct `.alloc` as `field_promotable`.
    // When `is_zest`, also record all single-item non-volatile pointer `.arg` parameters.
    // Skip instructions already marked dead by Step 0.5 (compaction happens in Step 6).
    for (tags, 0..) |tag, i| {
        if (opt.dead.isSet(i)) continue;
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

fn markEscaped(opt: *DataflowCtx, ref: Air.Inst.Ref) void {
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
    if (opt.slice_ptr_ptr_of.get(idx)) |alloc_idx| {
        opt.promotable.unset(@backingInt(alloc_idx));
        opt.field_promotable.unset(@backingInt(alloc_idx));
    }
    if (opt.field_slice_len_ptr_of.get(idx)) |fk| {
        opt.promotable.unset(@backingInt(fk.base));
        opt.field_promotable.unset(@backingInt(fk.base));
    }
    if (opt.field_slice_ptr_ptr_of.get(idx)) |fk| {
        opt.promotable.unset(@backingInt(fk.base));
        opt.field_promotable.unset(@backingInt(fk.base));
    }
    if (opt.field_ptr_of.get(idx)) |fk| {
        opt.promotable.unset(@backingInt(fk.base));
        opt.field_promotable.unset(@backingInt(fk.base));
    }
    if (opt.subword_ptr_of.get(idx)) |sp| {
        opt.promotable.unset(@backingInt(sp.alloc));
        opt.field_promotable.unset(@backingInt(sp.alloc));
    }
    if (opt.subword_slice_of.get(idx)) |sp| {
        opt.promotable.unset(@backingInt(sp.alloc));
        opt.field_promotable.unset(@backingInt(sp.alloc));
    }
}

fn internedMayContainUndef(ip: *const InternPool, idx: InternPool.Index, depth: u8) bool {
    if (ip.isUndef(idx)) return true;
    if (depth == 0) return true;
    return switch (ip.indexToKey(idx)) {
        .undef => true,
        .opt => |o| if (o.val == .none) true else internedMayContainUndef(ip, o.val, depth - 1),
        .error_union => |eu| switch (eu.val) {
            .err_name => true,
            .payload => |p| internedMayContainUndef(ip, p, depth - 1),
        },
        .un => |u| internedMayContainUndef(ip, u.val, depth - 1),
        .aggregate => |agg| switch (agg.storage) {
            .bytes => false,
            .elems => |elems| blk: {
                for (elems) |e| {
                    if (internedMayContainUndef(ip, e, depth - 1)) break :blk true;
                }
                break :blk false;
            },
            .repeated_elem => |e| internedMayContainUndef(ip, e, depth - 1),
        },
        else => false,
    };
}

fn refMayContainUndef(zcu: *const Zcu, air: *const Air, ref: Air.Inst.Ref) bool {
    const ip = &zcu.intern_pool;
    if (ref.toInterned()) |rip| return internedMayContainUndef(ip, rip, 4);
    if (ref.toIndexAllowNone()) |idx| {
        const bi = @backingInt(idx);
        const tag = air.instructions.items(.tag)[bi];
        if (tag == .aggregate_init) {
            const ty_pl = air.instructions.items(.data)[bi].ty_pl;
            const elem_count: usize = switch (ty_pl.ty.zigTypeTag(zcu)) {
                .@"struct" => ty_pl.ty.structFieldCount(zcu),
                .array => @intCast(ty_pl.ty.arrayLen(zcu)),
                .vector => @intCast(ty_pl.ty.vectorLen(zcu)),
                else => return true,
            };
            const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[ty_pl.payload..][0..elem_count]);
            for (elems) |e| {
                if (e.toInterned()) |eip| {
                    if (internedMayContainUndef(ip, eip, 4)) return true;
                }
            }
        }
    }
    return false;
}

fn scanEscapesBody(opt: *DataflowCtx, body: []const Air.Inst.Index) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        // Step 0.5 marks eliminated instructions dead before compaction; skip them so
        // deleted stores/dbg ops never escape live allocs or populate pointer maps.
        if (opt.dead.isSet(@backingInt(inst))) continue;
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
                    if (opt.slice_ptr_ptr_of.get(lhs_idx)) |alloc_idx| {
                        opt.promotable.unset(@backingInt(alloc_idx));
                        opt.field_promotable.unset(@backingInt(alloc_idx));
                    }
                    if (opt.field_slice_len_ptr_of.get(lhs_idx)) |fk| {
                        opt.promotable.unset(@backingInt(fk.base));
                        opt.field_promotable.unset(@backingInt(fk.base));
                    }
                    if (opt.field_slice_ptr_ptr_of.get(lhs_idx)) |fk| {
                        opt.promotable.unset(@backingInt(fk.base));
                        opt.field_promotable.unset(@backingInt(fk.base));
                    }
                    if (opt.subword_ptr_of.get(lhs_idx)) |sp| {
                        opt.promotable.unset(@backingInt(sp.alloc));
                        opt.field_promotable.unset(@backingInt(sp.alloc));
                    }
                }
                // Note: in `.safe` mode, preserve `store_safe(..., undefined)` (including
                // partial-undef aggregates/optionals/error-unions/unions) so safety `0xaa`
                // poison-byte writes are never dropped. Non-undef `store_safe` has identical
                // semantics to `store` (see `Air.zig`).
                if (tag == .store_safe and (opt.preserve_safe_undef or !opt.strip_dbg_locals)) {
                    if (!opt.strip_dbg_locals or refMayContainUndef(zcu, opt.air, bin.rhs)) {
                        opt.markEscaped(bin.lhs);
                    }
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
                    // Packed-struct field pointer on a promotable 1/2/4/8-byte packed struct `.alloc`
                    // (or nested inside a `subword_ptr_of` derived from one): keep `promotable` intact
                    // and track as `subword_ptr_of` with exact byte offset so read-only packed field
                    // loads (e.g. `HashMap.Metadata.used`) stay in GPRs with zero stack spill!
                    if (res_ty.zigTypeTag(zcu) == .pointer and
                        res_ty.ptrSize(zcu) == .one and
                        !res_ty.isVolatilePtr(zcu) and
                        res_ty.ptrInfo(zcu).flags.vector_index == .none and
                        res_ty.childType(zcu).hasRuntimeBits(zcu))
                    {
                        const base_ptr_ty = opt.air.typeOf(base_ref, &zcu.intern_pool);
                        if (base_ptr_ty.zigTypeTag(zcu) == .pointer and
                            base_ptr_ty.ptrSize(zcu) == .one and
                            base_ptr_ty.ptrInfo(zcu).flags.vector_index == .none)
                        {
                            const base_agg_ty = base_ptr_ty.childType(zcu);
                            if (base_agg_ty.zigTypeTag(zcu) == .@"struct" and
                                base_agg_ty.containerLayout(zcu) == .@"packed")
                            {
                                const packed_sp: ?SubwordPtr = blk: {
                                    if (opt.subword_ptr_of.get(op_idx)) |sp| break :blk sp;
                                    const alloc_idx: ?Air.Inst.Index = if (opt.promotable.isSet(@backingInt(op_idx)))
                                        op_idx
                                    else
                                        opt.const_alias_of.get(op_idx);
                                    if (alloc_idx) |ai| {
                                        if (opt.promotable.isSet(@backingInt(ai)) and
                                            isSubwordScalarAlloc(zcu, datas[@backingInt(ai)].ty) != null)
                                        {
                                            break :blk .{ .alloc = ai, .byte_off = 0 };
                                        }
                                    }
                                    break :blk null;
                                };
                                if (packed_sp) |sp| {
                                    const base_bit_off: u64 = base_ptr_ty.ptrInfo(zcu).packed_offset.bit_offset;
                                    const field_bit_off: u64 = if (zcu.typeToPackedStruct(base_agg_ty)) |loaded_struct|
                                        zcu.structPackedFieldBitOffset(loaded_struct, field_idx)
                                    else
                                        0;
                                    const res_bit_off: u64 = res_ty.ptrInfo(zcu).packed_offset.bit_offset;
                                    const total_bits = base_bit_off + field_bit_off;
                                    if (total_bits >= res_bit_off and (total_bits - res_bit_off) % 8 == 0) {
                                        const byte_delta = (total_bits - res_bit_off) / 8;
                                        if (std.math.add(u64, sp.byte_off, byte_delta)) |new_off| {
                                            if (new_off <= 8) {
                                                try opt.subword_ptr_of.put(opt.gpa, inst, .{
                                                    .alloc = sp.alloc,
                                                    .byte_off = @intCast(new_off),
                                                });
                                                continue;
                                            }
                                        } else |_| {}
                                    }
                                }
                            }
                        }
                    }

                    // Taking a field pointer disables whole-alloc `promotable`,
                    // while keeping `field_promotable` (for local structs) or Zest `.arg` tracking!
                    opt.promotable.unset(@backingInt(op_idx));
                    if (opt.const_alias_of.get(op_idx)) |a| opt.promotable.unset(@backingInt(a));

                    if (fold.isPlainPtr(zcu, res_ty) and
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
                            if (fold.getConstU64(zcu, extra.rhs)) |elem_idx| {
                                if (elem_idx <= std.math.maxInt(u32) and
                                    fold.isPlainPtr(zcu, ty_pl.ty) and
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
                    if (opt.subword_ptr_of.get(op_idx)) |sp| {
                        if (fold.getConstU64(zcu, extra.rhs)) |elem_idx| {
                            if (ty_pl.ty.zigTypeTag(zcu) == .pointer and
                                !ty_pl.ty.isVolatilePtr(zcu) and
                                ty_pl.ty.childType(zcu).hasRuntimeBits(zcu))
                            {
                                const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                                if (std.math.mul(u64, elem_idx, elem_size)) |delta| {
                                    if (std.math.add(u64, sp.byte_off, delta)) |new_off| {
                                        if (new_off <= 8) {
                                            try opt.subword_ptr_of.put(opt.gpa, inst, .{
                                                .alloc = sp.alloc,
                                                .byte_off = @intCast(new_off),
                                            });
                                            continue;
                                        }
                                    } else |_| {}
                                } else |_| {}
                            }
                        }
                    }
                }
                opt.markEscaped(extra.lhs);
                opt.markEscaped(extra.rhs);
            },
            .ptr_add => {
                const ty_pl = datas[@backingInt(inst)].ty_pl;
                const extra = opt.air.extraData(Air.Bin, ty_pl.payload).data;
                if (extra.lhs.toIndexAllowNone()) |op_idx| {
                    const maybe_sp: ?SubwordPtr = opt.subword_ptr_of.get(op_idx) orelse opt.subword_slice_of.get(op_idx);
                    if (maybe_sp) |sp| {
                        if (fold.getConstU64(zcu, extra.rhs)) |elem_idx| {
                            if (ty_pl.ty.zigTypeTag(zcu) == .pointer and
                                !ty_pl.ty.isVolatilePtr(zcu) and
                                ty_pl.ty.childType(zcu).hasRuntimeBits(zcu))
                            {
                                const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                                if (std.math.mul(u64, elem_idx, elem_size)) |delta| {
                                    if (std.math.add(u64, sp.byte_off, delta)) |new_off| {
                                        if (new_off <= 8) {
                                            const new_sp: SubwordPtr = .{
                                                .alloc = sp.alloc,
                                                .byte_off = @intCast(new_off),
                                            };
                                            if (ty_pl.ty.ptrSize(zcu) == .slice) {
                                                try opt.subword_slice_of.put(opt.gpa, inst, new_sp);
                                            } else {
                                                try opt.subword_ptr_of.put(opt.gpa, inst, new_sp);
                                            }
                                            continue;
                                        }
                                    } else |_| {}
                                } else |_| {}
                            }
                        }
                    }
                }
                opt.markEscaped(extra.lhs);
                opt.markEscaped(extra.rhs);
            },
            .array_to_slice => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    if (opt.subword_ptr_of.get(op_idx)) |sp| {
                        if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                            ty_op.ty.ptrSize(zcu) == .slice and
                            !ty_op.ty.isVolatilePtr(zcu))
                        {
                            try opt.subword_slice_of.put(opt.gpa, inst, sp);
                            continue;
                        }
                    }
                }
                opt.markEscaped(ty_op.operand);
            },
            .slice => {
                const ty_pl = datas[@backingInt(inst)].ty_pl;
                const extra = opt.air.extraData(Air.Bin, ty_pl.payload).data;
                if (extra.lhs.toIndexAllowNone()) |op_idx| {
                    if (opt.subword_ptr_of.get(op_idx)) |sp| {
                        if (ty_pl.ty.zigTypeTag(zcu) == .pointer and
                            ty_pl.ty.ptrSize(zcu) == .slice and
                            !ty_pl.ty.isVolatilePtr(zcu))
                        {
                            try opt.subword_slice_of.put(opt.gpa, inst, sp);
                            opt.markEscaped(extra.rhs);
                            continue;
                        }
                    }
                }
                opt.markEscaped(extra.lhs);
                opt.markEscaped(extra.rhs);
            },
            .slice_ptr => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    if (opt.subword_slice_of.get(op_idx)) |sp| {
                        if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                            !ty_op.ty.isVolatilePtr(zcu))
                        {
                            try opt.subword_ptr_of.put(opt.gpa, inst, sp);
                            continue;
                        }
                    }
                }
                opt.markEscaped(ty_op.operand);
            },
            .slice_len => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    if (opt.subword_slice_of.contains(op_idx)) continue;
                }
                opt.markEscaped(ty_op.operand);
            },
            .slice_elem_ptr => {
                const ty_pl = datas[@backingInt(inst)].ty_pl;
                const extra = opt.air.extraData(Air.Bin, ty_pl.payload).data;
                if (extra.lhs.toIndexAllowNone()) |op_idx| {
                    if (opt.subword_slice_of.get(op_idx)) |sp| {
                        if (fold.getConstU64(zcu, extra.rhs)) |elem_idx| {
                            if (ty_pl.ty.zigTypeTag(zcu) == .pointer and
                                !ty_pl.ty.isVolatilePtr(zcu) and
                                ty_pl.ty.childType(zcu).hasRuntimeBits(zcu))
                            {
                                const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                                if (std.math.mul(u64, elem_idx, elem_size)) |delta| {
                                    if (std.math.add(u64, sp.byte_off, delta)) |new_off| {
                                        if (new_off <= 8) {
                                            try opt.subword_ptr_of.put(opt.gpa, inst, .{
                                                .alloc = sp.alloc,
                                                .byte_off = @intCast(new_off),
                                            });
                                            continue;
                                        }
                                    } else |_| {}
                                } else |_| {}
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
                // Only plain (non-packed, non-vector-indexed) pointers may alias an `.alloc`,
                // Zest param, struct field, or sub-word view at byte offset 0. Packed/vector-indexed
                // `ptr_cast`s encode a bit offset or lane index in the pointer type itself.
                if (fold.isPlainPtr(zcu, ty_op.ty)) {
                    if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                        const base_alloc: ?Air.Inst.Index = if (opt.promotable.isSet(@backingInt(op_idx)) or opt.field_promotable.isSet(@backingInt(op_idx)))
                            op_idx
                        else
                            opt.const_alias_of.get(op_idx);
                        if (base_alloc) |alloc_idx| {
                            const alloc_ptr_ty = datas[@backingInt(alloc_idx)].ty;
                            if (ty_op.ty.ptrSize(zcu) == .one and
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
                            if (fold.isPlainPtr(zcu, param_ptr_ty) and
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
                            if (fold.isPlainPtr(zcu, src_ptr_ty) and
                                ty_op.ty.ptrSize(zcu) == .one and
                                ty_op.ty.isConstPtr(zcu) and
                                !ty_op.ty.isVolatilePtr(zcu) and
                                ty_op.ty.childType(zcu).toIntern() == src_ptr_ty.childType(zcu).toIntern())
                            {
                                try opt.field_ptr_of.put(opt.gpa, inst, fk);
                                continue;
                            }
                        }
                        // Byte-reinterpretation of a promotable scalar integer `.alloc`
                        // (e.g. `std.mem.asBytes(&key)` -> `*[8]u8` / `*const [8]u8` / `[*]const u8` / `*align(1) const [4]u8`).
                        // Any write or escaping use through the derived pointer unsets `promotable[alloc]`.
                        if (ty_op.ty.ptrSize(zcu) != .slice and
                            !ty_op.ty.isVolatilePtr(zcu))
                        {
                            if (opt.subword_ptr_of.get(op_idx)) |sp| {
                                try opt.subword_ptr_of.put(opt.gpa, inst, sp);
                                continue;
                            }
                            if (base_alloc) |alloc_idx| {
                                if (opt.promotable.isSet(@backingInt(alloc_idx)) and
                                    isSubwordScalarAlloc(zcu, datas[@backingInt(alloc_idx)].ty) != null)
                                {
                                    try opt.subword_ptr_of.put(opt.gpa, inst, .{ .alloc = alloc_idx, .byte_off = 0 });
                                    continue;
                                }
                            }
                        }
                    }
                }
                opt.markEscaped(ty_op.operand);
            },
            .bit_cast => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    if (fold.isPlainPtr(zcu, ty_op.ty) and
                        ty_op.ty.ptrSize(zcu) != .slice and
                        !ty_op.ty.isVolatilePtr(zcu))
                    {
                        if (opt.subword_ptr_of.get(op_idx)) |sp| {
                            try opt.subword_ptr_of.put(opt.gpa, inst, sp);
                            continue;
                        }
                        const base_alloc: ?Air.Inst.Index = if (opt.promotable.isSet(@backingInt(op_idx)))
                            op_idx
                        else
                            opt.const_alias_of.get(op_idx);
                        if (base_alloc) |alloc_idx| {
                            if (opt.promotable.isSet(@backingInt(alloc_idx)) and
                                isSubwordScalarAlloc(zcu, datas[@backingInt(alloc_idx)].ty) != null)
                            {
                                try opt.subword_ptr_of.put(opt.gpa, inst, .{ .alloc = alloc_idx, .byte_off = 0 });
                                continue;
                            }
                        }
                    }
                }
                opt.markEscaped(ty_op.operand);
            },
            .ptr_slice_len_ptr, .ptr_slice_ptr_ptr => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    if (fold.isPlainPtr(zcu, ty_op.ty) and
                        ty_op.ty.ptrSize(zcu) == .one and
                        !ty_op.ty.isVolatilePtr(zcu))
                    {
                        const base_alloc: ?Air.Inst.Index = if (opt.promotable.isSet(@backingInt(op_idx)))
                            op_idx
                        else
                            opt.const_alias_of.get(op_idx);
                        if (base_alloc) |alloc_idx| {
                            if (tag == .ptr_slice_len_ptr) {
                                try opt.slice_len_ptr_of.put(opt.gpa, inst, alloc_idx);
                            } else {
                                try opt.slice_ptr_ptr_of.put(opt.gpa, inst, alloc_idx);
                            }
                            continue;
                        }
                        if (opt.field_ptr_of.get(op_idx)) |fk| {
                            if (tag == .ptr_slice_len_ptr) {
                                try opt.field_slice_len_ptr_of.put(opt.gpa, inst, fk);
                            } else {
                                try opt.field_slice_ptr_ptr_of.put(opt.gpa, inst, fk);
                            }
                            continue;
                        }
                    }
                }
                opt.markEscaped(ty_op.operand);
            },
            .dbg_var_ptr, .dbg_var_val, .dbg_arg_inline => {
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
                air_walk.forEachOperand(opt, inst, markEscapedCallback);
            },
        }
    }
}

fn markEscapedCallback(opt: *DataflowCtx, ref_ptr: *Air.Inst.Ref) void {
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

fn resolveTrackedField(opt: *const DataflowCtx, ref: Air.Inst.Ref) ?TrackedField {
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

fn armCanStayInLoop(
    opt: *const DataflowCtx,
    body: []const Air.Inst.Index,
    loop_inst: Air.Inst.Index,
    inner_blocks: []const Air.Inst.Index,
) bool {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        if (opt.dead.isSet(@backingInt(inst))) continue;
        switch (tags[@backingInt(inst)]) {
            .repeat => {
                if (datas[@backingInt(inst)].repeat.loop_inst == loop_inst) return true;
            },
            .br => {
                if (containsInst(inner_blocks, datas[@backingInt(inst)].br.block_inst)) return true;
            },
            .block, .loop => {
                if (opt.armCanStayInLoop(opt.air.unwrapBlock(inst).body, loop_inst, inner_blocks)) return true;
            },
            .dbg_inline_block => {
                if (opt.armCanStayInLoop(opt.air.unwrapDbgBlock(inst).body, loop_inst, inner_blocks)) return true;
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                if (opt.armCanStayInLoop(cb.then_body, loop_inst, inner_blocks)) return true;
                if (opt.armCanStayInLoop(cb.else_body, loop_inst, inner_blocks)) return true;
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (opt.armCanStayInLoop(case.body, loop_inst, inner_blocks)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and opt.armCanStayInLoop(eb, loop_inst, inner_blocks)) return true;
            },
            .@"try", .try_cold => {
                if (opt.armCanStayInLoop(opt.air.unwrapTry(inst).else_body, loop_inst, inner_blocks)) return true;
            },
            .try_ptr, .try_ptr_cold => {
                if (opt.armCanStayInLoop(opt.air.unwrapTryPtr(inst).else_body, loop_inst, inner_blocks)) return true;
            },
            else => {},
        }
    }
    return false;
}

/// Returns true iff `body` contains any non-promotable memory write on a path
/// that can still reach `repeat(loop_inst)` (ignoring loop-exiting arms such as
/// `if (slot.isEmpty()) { ... write ... return; }` in hash-table probe loops).
fn bodyHasBackedgeMemWrite(
    opt: *const DataflowCtx,
    body: []const Air.Inst.Index,
    loop_inst: Air.Inst.Index,
    inner_blocks: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!bool {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        if (opt.dead.isSet(@backingInt(inst))) continue;
        switch (tags[@backingInt(inst)]) {
            .store, .store_safe => {
                const lhs = datas[@backingInt(inst)].bin_op.lhs;
                if (lhs.toIndexAllowNone()) |alloc_idx| {
                    if (opt.promotable.isSet(@backingInt(alloc_idx))) continue;
                }
                return true;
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
            .optional_payload_ptr_set,
            .errunion_payload_ptr_set,
            .legalize_vec_store_elem,
            .atomic_load,
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .atomic_rmw,
            .cmpxchg_strong,
            .cmpxchg_weak,
            .assembly,
            .legalize_compiler_rt_call,
            .c_va_start,
            .c_va_arg,
            .c_va_copy,
            .c_va_end,
            .set_err_return_trace,
            .save_err_return_trace_index,
            => return true,
            .block => {
                try inner_blocks.append(opt.gpa, inst);
                defer _ = inner_blocks.pop();
                if (try opt.bodyHasBackedgeMemWrite(opt.air.unwrapBlock(inst).body, loop_inst, inner_blocks)) return true;
            },
            .dbg_inline_block => {
                try inner_blocks.append(opt.gpa, inst);
                defer _ = inner_blocks.pop();
                if (try opt.bodyHasBackedgeMemWrite(opt.air.unwrapDbgBlock(inst).body, loop_inst, inner_blocks)) return true;
            },
            .loop => {
                // Nested loop: if the nested loop itself can stay in the outer loop, check its body conservatively.
                if (opt.field_mods_in_scope.get(inst)) |fm| {
                    if (fm.has_unknown_write or fm.keys.items.len > 0) return true;
                } else return true;
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                if (opt.armCanStayInLoop(cb.then_body, loop_inst, inner_blocks.items)) {
                    if (try opt.bodyHasBackedgeMemWrite(cb.then_body, loop_inst, inner_blocks)) return true;
                }
                if (opt.armCanStayInLoop(cb.else_body, loop_inst, inner_blocks.items)) {
                    if (try opt.bodyHasBackedgeMemWrite(cb.else_body, loop_inst, inner_blocks)) return true;
                }
            },
            .switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (opt.armCanStayInLoop(case.body, loop_inst, inner_blocks.items)) {
                        if (try opt.bodyHasBackedgeMemWrite(case.body, loop_inst, inner_blocks)) return true;
                    }
                }
                const eb = it.elseBody();
                if (eb.len > 0 and opt.armCanStayInLoop(eb, loop_inst, inner_blocks.items)) {
                    if (try opt.bodyHasBackedgeMemWrite(eb, loop_inst, inner_blocks)) return true;
                }
            },
            .loop_switch_br => {
                if (opt.field_mods_in_scope.get(inst)) |fm| {
                    if (fm.has_unknown_write or fm.keys.items.len > 0) return true;
                } else return true;
            },
            .@"try", .try_cold => {
                const eb = opt.air.unwrapTry(inst).else_body;
                if (opt.armCanStayInLoop(eb, loop_inst, inner_blocks.items)) {
                    if (try opt.bodyHasBackedgeMemWrite(eb, loop_inst, inner_blocks)) return true;
                }
            },
            .try_ptr, .try_ptr_cold => {
                const eb = opt.air.unwrapTryPtr(inst).else_body;
                if (opt.armCanStayInLoop(eb, loop_inst, inner_blocks.items)) {
                    if (try opt.bodyHasBackedgeMemWrite(eb, loop_inst, inner_blocks)) return true;
                }
            },
            else => {},
        }
    }
    return false;
}

fn collectScopeMods(
    opt: *DataflowCtx,
    body: []const Air.Inst.Index,
    out_mods: *std.ArrayListUnmanaged(Air.Inst.Index),
    out_field_mods: *ScopeFieldMods,
) Allocator.Error!void {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        // Dead stores from Step 0.5 target unpromoted dead allocs; skipping them
        // prevents recording bogus allocs or poisoning `has_unknown_write`.
        if (opt.dead.isSet(@backingInt(inst))) continue;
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
            .optional_payload_ptr_set,
            .errunion_payload_ptr_set,
            .legalize_vec_store_elem,
            .atomic_load,
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .atomic_rmw,
            .cmpxchg_strong,
            .cmpxchg_weak,
            .assembly,
            .legalize_compiler_rt_call,
            .c_va_start,
            .c_va_arg,
            .c_va_copy,
            .c_va_end,
            .set_err_return_trace,
            .save_err_return_trace_index,
            => {
                out_field_mods.has_unknown_write = true;
            },
            .block => {
                const blk_body = opt.air.unwrapBlock(inst).body;
                var child_mods: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer child_mods.deinit(opt.gpa);
                var child_fmods: ScopeFieldMods = .{};
                errdefer child_fmods.deinit(opt.gpa);
                const blk_raw = @backingInt(inst);
                const blk_has_br = blk_raw >= opt.br_target_count.len or opt.br_target_count[blk_raw] > 0;
                const split_cb: ?Air.Inst.Index = if (blk_body.len > 0 and
                    tags[@backingInt(blk_body[blk_body.len - 1])] == .cond_br and
                    (!blk_has_br or !opt.hasBrTargeting(blk_body[0 .. blk_body.len - 1], inst)))
                    blk_body[blk_body.len - 1]
                else
                    null;
                if (split_cb) |cb_inst| {
                    try opt.collectScopeMods(blk_body[0 .. blk_body.len - 1], &child_mods, &child_fmods);
                    const cb = opt.air.unwrapCondBr(cb_inst);
                    if (blk_has_br and opt.hasBrTargeting(cb.then_body, inst)) {
                        try opt.collectScopeMods(cb.then_body, &child_mods, &child_fmods);
                    } else {
                        try opt.collectScopeMods(cb.then_body, out_mods, out_field_mods);
                    }
                    if (blk_has_br and opt.hasBrTargeting(cb.else_body, inst)) {
                        try opt.collectScopeMods(cb.else_body, &child_mods, &child_fmods);
                    } else {
                        try opt.collectScopeMods(cb.else_body, out_mods, out_field_mods);
                    }
                } else {
                    try opt.collectScopeMods(blk_body, &child_mods, &child_fmods);
                }
                for (child_mods.items) |m| try addUnique(opt.gpa, out_mods, m);
                for (child_fmods.keys.items) |fk| try addUniqueFieldKey(opt.gpa, &out_field_mods.keys, fk);
                if (child_fmods.has_unknown_write) out_field_mods.has_unknown_write = true;
                try opt.modified_in_scope.put(opt.gpa, inst, child_mods);
                try opt.field_mods_in_scope.put(opt.gpa, inst, child_fmods);
            },
            .loop => {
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
                if (child_fmods.has_unknown_write or child_fmods.keys.items.len > 0) {
                    var inner_blocks: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                    defer inner_blocks.deinit(opt.gpa);
                    const be_write = try opt.bodyHasBackedgeMemWrite(opt.air.unwrapBlock(inst).body, inst, &inner_blocks);
                    try opt.loop_backedge_mem_write.put(opt.gpa, inst, be_write);
                } else {
                    try opt.loop_backedge_mem_write.put(opt.gpa, inst, false);
                }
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

fn rewriteOperandCallback(opt: *DataflowCtx, ref_ptr: *Air.Inst.Ref) void {
    const resolved = opt.resolve(ref_ptr.*);
    if (resolved != ref_ptr.*) {
        ref_ptr.* = resolved;
    }
}

/// Marks a semantic instruction dead so compaction removes it, another fixpoint
/// round is scheduled, and `any_br_killed` is updated if a `.br` is deleted.
fn markDead(opt: *DataflowCtx, inst: Air.Inst.Index) void {
    const raw = @backingInt(inst);
    if (!opt.dead.isSet(raw)) {
        opt.dead.set(raw);
        if (raw < opt.air.instructions.len and opt.air.instructions.items(.tag)[raw] == .br) {
            opt.any_br_killed = true;
        }
        opt.any_structural_change = true;
        opt.any_semantic_change = true;
    }
}

/// Marks a debug-only metadata instruction (`dbg_empty_stmt`, `dbg_var_*`,
/// `dbg_arg_inline`) dead so Step 6 compaction strips it without forcing a
/// redundant second `runDataflowPass` when no semantic IR change occurred.
fn markDeadDbg(opt: *DataflowCtx, inst: Air.Inst.Index) void {
    const raw = @backingInt(inst);
    if (!opt.dead.isSet(raw)) {
        opt.dead.set(raw);
        opt.any_structural_change = true;
    }
}

/// Records a semantic structural IR change requiring compaction and another fixpoint round.
inline fn markStructuralChange(opt: *DataflowCtx) void {
    opt.any_structural_change = true;
    opt.any_semantic_change = true;
}

/// Records a folded constant branch (`cond_br`, `switch_br`, `try`, `try_cold`),
/// invalidating exact `br_target_count` assumptions because dead arms may contain `.br`s.
fn recordFoldedBranch(opt: *DataflowCtx, inst: Air.Inst.Index, fb: FoldedBranch) Allocator.Error!void {
    try opt.folded_branches.put(opt.gpa, inst, fb);
    opt.any_br_killed = true;
    opt.any_structural_change = true;
    opt.any_semantic_change = true;
}

/// Fast-path lookup into `folded_branches`: only the four foldable branch tags can
/// ever be inserted, avoiding Wyhash probes on 98%+ of instructions during body walks.
inline fn getFoldedBranch(opt: *const DataflowCtx, inst: Air.Inst.Index, tag: Air.Inst.Tag) ?FoldedBranch {
    if (opt.folded_branches.count() == 0) return null;
    return switch (tag) {
        .cond_br, .switch_br, .@"try", .try_cold => opt.folded_branches.get(inst),
        else => null,
    };
}

/// Returns `true` iff `sub_body` contains only leaf error-return / panic / debug
/// instructions that never consult `known`, `field_known`, `agg_field_known`,
/// `mem_loads`, or `ranges`. Allows `forwardBody` to skip O(N) HashMap cloning
/// on every sequential `try` or ReleaseSafe panic arm (preventing O(N^2) blowup
/// in giant straight-line functions like `test/behavior/x86_64/*.zig`).
fn isTrivialExitBody(opt: *const DataflowCtx, sub_body: []const Air.Inst.Index) bool {
    const tags = opt.air.instructions.items(.tag);
    for (sub_body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) continue;
        switch (tags[raw]) {
            .dbg_stmt,
            .dbg_empty_stmt,
            .dbg_var_val,
            .dbg_var_ptr,
            .dbg_arg_inline,
            .unwrap_errunion_err,
            .unwrap_errunion_err_ptr,
            .wrap_errunion_err,
            .error_cast,
            .set_err_return_trace,
            .ret,
            .ret_safe,
            .unreach,
            .trap,
            .call,
            .call_always_tail,
            .call_never_tail,
            .call_never_inline,
            => {},
            else => return false,
        }
    }
    return true;
}

/// Runs `forwardBody` on a verified trivial exit body with empty dataflow maps
/// (zero HashMap allocations/copies) while still rewriting operands via `opt.repl`
/// and stripping debug-local metadata identically to the full cloned path.
fn forwardTrivialBody(opt: *DataflowCtx, sub_body: []const Air.Inst.Index) Allocator.Error!void {
    var empty_known: KnownMap = .empty;
    defer empty_known.deinit(opt.gpa);
    var empty_last: LastStoreMap = .empty;
    defer empty_last.deinit(opt.gpa);
    var empty_fknown: FieldKnownMap = .empty;
    defer empty_fknown.deinit(opt.gpa);
    var empty_flast: FieldLastStoreMap = .empty;
    defer empty_flast.deinit(opt.gpa);
    var empty_afknown: AggFieldKnownMap = .empty;
    defer empty_afknown.deinit(opt.gpa);
    var empty_ml: MemCseState = .{};
    defer empty_ml.deinit(opt.gpa);
    var empty_ranges: RangeState = .{};
    defer empty_ranges.deinit(opt.gpa);
    _ = try opt.forwardBody(sub_body, &empty_known, &empty_last, &empty_fknown, &empty_flast, &empty_afknown, &empty_ml, &empty_ranges);
}

/// Single O(N) pre-scan over all non-dead AIR bodies to populate `br_target_count`
/// and `has_any_loop` before Steps 2-5.
fn countBrTargetsBody(opt: *DataflowCtx, body: []const Air.Inst.Index) void {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) continue;
        switch (tags[raw]) {
            .br => {
                const target_raw = @backingInt(datas[raw].br.block_inst);
                if (target_raw < opt.br_target_count.len) {
                    opt.br_target_count[target_raw] += 1;
                }
            },
            .block => opt.countBrTargetsBody(opt.air.unwrapBlock(inst).body),
            .loop => {
                opt.has_any_loop = true;
                opt.countBrTargetsBody(opt.air.unwrapBlock(inst).body);
            },
            .dbg_inline_block => opt.countBrTargetsBody(opt.air.unwrapDbgBlock(inst).body),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                opt.countBrTargetsBody(cb.then_body);
                opt.countBrTargetsBody(cb.else_body);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| opt.countBrTargetsBody(case.body);
                const eb = it.elseBody();
                if (eb.len > 0) opt.countBrTargetsBody(eb);
            },
            .@"try", .try_cold => opt.countBrTargetsBody(opt.air.unwrapTry(inst).else_body),
            .try_ptr, .try_ptr_cold => opt.countBrTargetsBody(opt.air.unwrapTryPtr(inst).else_body),
            else => {},
        }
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

fn invalidateNonConstZestParams(opt: *const DataflowCtx, field_known: anytype) Allocator.Error!void {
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
    opt: *const DataflowCtx,
    scope_inst: Air.Inst.Index,
    field_known: anytype,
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
    opt: *const DataflowCtx,
    base: Air.Inst.Index,
    rhs: Air.Inst.Ref,
    field_known: *FieldKnownMap,
) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;

    if (rhs.toInterned()) |val_ip| {
        const key = ip.indexToKey(val_ip);
        if (key == .aggregate and (ip.indexToKey(key.aggregate.ty) == .struct_type or ip.indexToKey(key.aggregate.ty) == .tuple_type)) {
            const struct_ty = Type.fromInterned(key.aggregate.ty);
            if (struct_ty.containerLayout(zcu) == .@"packed") return;
            switch (key.aggregate.storage) {
                .elems => |elems| {
                    for (elems, 0..) |elem_ip, fi| {
                        // Comptime fields have no runtime storage and report `structFieldOffset == 0`.
                        if (struct_ty.structFieldIsComptime(fi, zcu)) continue;
                        if (ip.isUndef(elem_ip)) continue;
                        try field_known.put(opt.gpa, .{ .base = base, .field = @intCast(fi) }, Air.internedToRef(elem_ip));
                    }
                },
                .repeated_elem => |elem_ip| {
                    if (ip.isUndef(elem_ip)) return;
                    const count = struct_ty.structFieldCount(zcu);
                    for (0..count) |fi| {
                        if (struct_ty.structFieldIsComptime(fi, zcu)) continue;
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
                    if (ty_pl.ty.structFieldIsComptime(fi, zcu)) continue;
                    if (elem_ref == .none) continue;
                    try field_known.put(opt.gpa, .{ .base = base, .field = @intCast(fi) }, elem_ref);
                }
            }
        } else if (opt.air.instructions.items(.tag)[@backingInt(rhs_idx)] == .load) {
            // Whole-struct copy `dst = load(src)` from an unmodified tracked struct `.alloc`:
            // propagate all known field/element values of `src` to `dst`!
            const load_op = opt.air.instructions.items(.data)[@backingInt(rhs_idx)].ty_op.operand;
            if (opt.resolveTrackedField(load_op)) |src_tf| {
                if (src_tf.is_local_alloc and src_tf.key.field == null and src_tf.key.base != base) {
                    if (field_known.get(.{ .base = src_tf.key.base, .field = null })) |cur_whole| {
                        if (cur_whole == rhs) {
                            const CopyEntry = struct { key: FieldKey, val: Air.Inst.Ref };
                            var copies: std.ArrayListUnmanaged(CopyEntry) = .empty;
                            defer copies.deinit(opt.gpa);
                            var it = field_known.iterator();
                            while (it.next()) |kv| {
                                if (kv.key_ptr.base == src_tf.key.base and kv.key_ptr.field != null) {
                                    try copies.append(opt.gpa, .{
                                        .key = .{ .base = base, .field = kv.key_ptr.field, .elem = kv.key_ptr.elem },
                                        .val = kv.value_ptr.*,
                                    });
                                }
                            }
                            for (copies.items) |c| {
                                try field_known.put(opt.gpa, c.key, c.val);
                            }
                        }
                    }
                }
            }
        }
    }
}

const MemLoadKey = struct {
    base: Air.Inst.Ref,
    elem: ?Air.Inst.Ref,
    field: ?u32,
    ty: InternPool.Index,
};
const MemLoadMap = std.AutoHashMapUnmanaged(MemLoadKey, Air.Inst.Ref);

const AddrLoadKey = struct {
    base: Air.Inst.Ref,
    elem: ?Air.Inst.Ref,
    size: u8, // 1, 2, 4, or 8 bytes
};
const AddrLoadMap = std.AutoHashMapUnmanaged(AddrLoadKey, Air.Inst.Ref);

const CondLoadKind = enum { is_null, is_zero };
const CondLoadKey = struct {
    cond_kind: CondLoadKind,
    cond_op: Air.Inst.Ref,
    const_val: InternPool.Index,
    const_on_then: bool,
    load_base: Air.Inst.Ref,
    load_byte_off: i64,
    val_ty: InternPool.Index,
};
const CondLoadMap = std.AutoHashMapUnmanaged(CondLoadKey, Air.Inst.Ref);

const LastMemStore = struct {
    key: AddrLoadKey,
    inst: Air.Inst.Index,
};

const MemCseState = struct {
    loads: MemLoadMap = .empty,
    addr_loads: AddrLoadMap = .empty,
    cond_loads: CondLoadMap = .empty,
    last_mem_store: ?LastMemStore = null,

    fn clone(self: *const MemCseState, gpa: Allocator) Allocator.Error!MemCseState {
        var loads = try self.loads.clone(gpa);
        errdefer loads.deinit(gpa);
        var addr_loads = try self.addr_loads.clone(gpa);
        errdefer addr_loads.deinit(gpa);
        const cond_loads = try self.cond_loads.clone(gpa);
        return .{ .loads = loads, .addr_loads = addr_loads, .cond_loads = cond_loads, .last_mem_store = null };
    }

    fn clearRetainingCapacity(self: *MemCseState) void {
        self.loads.clearRetainingCapacity();
        self.addr_loads.clearRetainingCapacity();
        self.cond_loads.clearRetainingCapacity();
        self.last_mem_store = null;
    }

    fn deinit(self: *MemCseState, gpa: Allocator) void {
        self.loads.deinit(gpa);
        self.addr_loads.deinit(gpa);
        self.cond_loads.deinit(gpa);
    }
};

fn bitcastableScalarByteSize(zcu: *const Zcu, ty: Type) ?u8 {
    switch (ty.zigTypeTag(zcu)) {
        .int, .@"enum", .float => {},
        .@"struct" => if (ty.containerLayout(zcu) != .@"packed") return null,
        else => return null,
    }
    const bits = ty.bitSize(zcu);
    const bytes: u8 = switch (bits) {
        8 => 1,
        16 => 2,
        32 => 4,
        64 => 8,
        else => return null,
    };
    if (ty.abiSize(zcu) != bytes) return null;
    return bytes;
}

/// Computes an exact `(base, elem, size)` key for same-address type-punned load CSE
/// (e.g. `Legalize`'s `load(u8, ptr_cast(*u8, struct_field_ptr_index_0(p)))` after `load(Metadata, p)`).
/// Rejects packed/vector-indexed pointers (except the exact `Legalize` `ptr_cast(*uN, struct_field_ptr(p))`
/// pattern over a same-sized packed struct) so distinct vector lanes or bit-offset subfields never collide.
fn getAddrLoadKey(opt: *const DataflowCtx, op_ref: Air.Inst.Ref, val_ty: Type) ?AddrLoadKey {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const sz = bitcastableScalarByteSize(zcu, val_ty) orelse return null;
    if (!fold.isPlainPtr(zcu, opt.air.typeOf(op_ref, ip))) return null;

    var cur = opt.resolve(op_ref);
    var elem: ?Air.Inst.Ref = null;
    var hops: u32 = 0;
    while (hops < 6) : (hops += 1) {
        const op_idx = cur.toIndexAllowNone() orelse break;
        const bi = @backingInt(op_idx);
        const tag = opt.air.instructions.items(.tag)[bi];
        const data = opt.air.instructions.items(.data)[bi];
        switch (tag) {
            .ptr_cast => {
                if (!fold.isPlainPtr(zcu, data.ty_op.ty)) return null;
                const next = opt.resolve(data.ty_op.operand);
                const src_ty = opt.air.typeOf(next, ip);
                if (src_ty.zigTypeTag(zcu) != .pointer) return null;
                if (!fold.isPlainPtr(zcu, src_ty)) {
                    // Only allow stripping `Legalize`'s `ptr_cast(*uN, struct_field_ptr*(packed_struct_ptr))`
                    // when the operand is a non-vector-indexed packed struct field pointer validated below.
                    if (src_ty.ptrInfo(zcu).flags.vector_index != .none) return null;
                    const next_idx = next.toIndexAllowNone() orelse return null;
                    switch (opt.air.instructions.items(.tag)[@backingInt(next_idx)]) {
                        .struct_field_ptr_index_0,
                        .struct_field_ptr_index_1,
                        .struct_field_ptr_index_2,
                        .struct_field_ptr_index_3,
                        .struct_field_ptr,
                        => {},
                        else => return null,
                    }
                }
                cur = next;
            },
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .struct_field_ptr,
            => {
                // Only strip packed-struct field pointers whose host size matches `sz`
                // (Legalize `packedLoadBlockPayload` casts these back to `*u(8*host_size)` at the same address).
                const field_ptr_ty = opt.air.typeOfIndex(op_idx, ip);
                if (field_ptr_ty.zigTypeTag(zcu) != .pointer) return null;
                const field_ptr_info = field_ptr_ty.ptrInfo(zcu);
                if (field_ptr_info.flags.vector_index != .none) return null;
                if (field_ptr_info.packed_offset.host_size != sz) return null;
                const struct_ptr_ref: Air.Inst.Ref = if (tag == .struct_field_ptr)
                    opt.air.extraData(Air.StructField, data.ty_pl.payload).data.struct_operand
                else
                    data.ty_op.operand;
                const sptr_ty = opt.air.typeOf(struct_ptr_ref, ip);
                if (!fold.isPlainPtr(zcu, sptr_ty)) return null;
                const st = sptr_ty.childType(zcu);
                if (st.zigTypeTag(zcu) != .@"struct" or st.containerLayout(zcu) != .@"packed") return null;
                if (st.abiSize(zcu) != sz) return null;
                cur = opt.resolve(struct_ptr_ref);
            },
            .ptr_elem_ptr => {
                if (elem != null) return null;
                const extra = opt.air.extraData(Air.Bin, data.ty_pl.payload).data;
                cur = opt.resolve(extra.lhs);
                elem = opt.normalizeMemElem(extra.rhs);
            },
            else => break,
        }
    }
    return .{ .base = cur, .elem = elem, .size = sz };
}

fn isInstInSlice(inst: Air.Inst.Index, body: []const Air.Inst.Index) bool {
    for (body) |b| {
        if (b == inst) return true;
    }
    return false;
}

fn isPureCondLoadPrefixInst(opt: *const DataflowCtx, inst: Air.Inst.Index) bool {
    if (opt.dead.isSet(@backingInt(inst))) return true;
    return switch (opt.air.instructions.items(.tag)[@backingInt(inst)]) {
        .dbg_stmt,
        .dbg_empty_stmt,
        .dbg_var_val,
        .dbg_var_ptr,
        .dbg_arg_inline,
        .is_null,
        .is_non_null,
        .cmp_eq,
        .cmp_neq,
        .not,
        => true,
        else => false,
    };
}

fn matchPureConstBranch(
    opt: *const DataflowCtx,
    blk_inst: Air.Inst.Index,
    branch_body: []const Air.Inst.Index,
) ?InternPool.Index {
    if (branch_body.len == 0) return null;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    const last = branch_body[branch_body.len - 1];
    if (tags[@backingInt(last)] != .br) return null;
    const br = datas[@backingInt(last)].br;
    if (br.block_inst != blk_inst) return null;
    const val_ref = opt.resolve(br.operand);
    const val_ip = val_ref.toInterned() orelse return null;
    if (val_ip == .undef or val_ip == .unreachable_value or opt.pt.zcu.intern_pool.isUndef(val_ip)) return null;
    for (branch_body[0 .. branch_body.len - 1]) |bi_inst| {
        if (opt.dead.isSet(@backingInt(bi_inst))) continue;
        switch (tags[@backingInt(bi_inst)]) {
            .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {},
            else => return null,
        }
    }
    return val_ip;
}

const PureLoadBranchMatch = struct {
    load_inst: Air.Inst.Index,
    base: Air.Inst.Ref,
    byte_off: i64,
};

fn isPureLoadBranchInst(opt: *const DataflowCtx, inst: Air.Inst.Index, load_inst: Air.Inst.Index) bool {
    if (inst == load_inst or opt.dead.isSet(@backingInt(inst))) return true;
    const tag = opt.air.instructions.items(.tag)[@backingInt(inst)];
    if ((tag == .block or tag == .dbg_inline_block) and opt.flattened_blocks.isSet(@backingInt(inst))) {
        const inner = if (tag == .block) opt.air.unwrapBlock(inst).body else opt.air.unwrapDbgBlock(inst).body;
        for (inner) |sub| {
            if (!opt.isPureLoadBranchInst(sub, load_inst)) return false;
        }
        return true;
    }
    return switch (tag) {
        .dbg_stmt,
        .dbg_empty_stmt,
        .dbg_var_val,
        .dbg_var_ptr,
        .dbg_arg_inline,
        .optional_payload,
        .ptr_cast,
        .bit_cast,
        .ptr_add,
        .ptr_sub,
        .ptr_elem_ptr,
        .struct_field_ptr,
        .struct_field_ptr_index_0,
        .struct_field_ptr_index_1,
        .struct_field_ptr_index_2,
        .struct_field_ptr_index_3,
        .int_cast,
        .br,
        => true,
        else => false,
    };
}

fn containsInstRecursive(opt: *const DataflowCtx, target: Air.Inst.Index, body: []const Air.Inst.Index) bool {
    const tags = opt.air.instructions.items(.tag);
    for (body) |inst| {
        if (inst == target) return true;
        const tag = tags[@backingInt(inst)];
        if ((tag == .block or tag == .dbg_inline_block) and opt.flattened_blocks.isSet(@backingInt(inst))) {
            const inner = if (tag == .block) opt.air.unwrapBlock(inst).body else opt.air.unwrapDbgBlock(inst).body;
            if (opt.containsInstRecursive(target, inner)) return true;
        }
    }
    return false;
}

fn matchPureLoadBranch(
    opt: *const DataflowCtx,
    blk_inst: Air.Inst.Index,
    blk_body: []const Air.Inst.Index,
    branch_body: []const Air.Inst.Index,
    expected_ty: InternPool.Index,
) ?PureLoadBranchMatch {
    if (branch_body.len == 0) return null;
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    const last = branch_body[branch_body.len - 1];
    if (tags[@backingInt(last)] != .br) return null;
    const br = datas[@backingInt(last)].br;
    if (br.block_inst != blk_inst) return null;

    const val_ref = opt.resolve(br.operand);
    const load_inst = val_ref.toIndexAllowNone() orelse return null;
    if (tags[@backingInt(load_inst)] != .load) return null;
    const ty_op = datas[@backingInt(load_inst)].ty_op;
    if (ty_op.ty.toIntern() != expected_ty) return null;
    const ptr_ty = opt.air.typeOf(ty_op.operand, ip);
    if (!fold.isPlainPtr(zcu, ptr_ty) or ptr_ty.isVolatilePtr(zcu)) return null;

    for (branch_body[0 .. branch_body.len - 1]) |bi_inst| {
        if (!opt.isPureLoadBranchInst(bi_inst, load_inst)) return null;
    }

    var cur = opt.resolve(ty_op.operand);
    var byte_off: i64 = 0;
    var hops: u32 = 0;
    while (hops < 16) : (hops += 1) {
        const cur_idx = cur.toIndexAllowNone() orelse break;
        if (!opt.containsInstRecursive(cur_idx, branch_body) and !isInstInSlice(cur_idx, blk_body)) {
            break;
        }
        const cbi = @backingInt(cur_idx);
        const ctag = tags[cbi];
        const cdata = datas[cbi];
        switch (ctag) {
            .optional_payload => {
                cur = opt.resolve(cdata.ty_op.operand);
            },
            .ptr_cast, .bit_cast => {
                const next = opt.resolve(cdata.ty_op.operand);
                if (!fold.isPlainPtr(zcu, cdata.ty_op.ty) or !fold.isPlainPtr(zcu, opt.air.typeOf(next, ip))) {
                    return null;
                }
                cur = next;
            },
            .ptr_add, .ptr_sub, .ptr_elem_ptr => {
                const extra = opt.air.extraData(Air.Bin, cdata.ty_pl.payload).data;
                const k = fold.getConstU64(zcu, opt.resolve(extra.rhs)) orelse return null;
                const base_ptr_ty = opt.air.typeOf(extra.lhs, ip);
                if (base_ptr_ty.zigTypeTag(zcu) != .pointer) return null;
                const elem_sz = base_ptr_ty.childType(zcu).abiSize(zcu);
                const prod = std.math.mul(u64, k, elem_sz) catch return null;
                const delta = std.math.cast(i64, prod) orelse return null;
                if (ctag == .ptr_sub) {
                    byte_off = std.math.sub(i64, byte_off, delta) catch return null;
                } else {
                    byte_off = std.math.add(i64, byte_off, delta) catch return null;
                }
                cur = opt.resolve(extra.lhs);
            },
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            => {
                const fi: u32 = switch (ctag) {
                    .struct_field_ptr_index_0 => 0,
                    .struct_field_ptr_index_1 => 1,
                    .struct_field_ptr_index_2 => 2,
                    .struct_field_ptr_index_3 => 3,
                    else => unreachable,
                };
                const base_ptr_ty = opt.air.typeOf(cdata.ty_op.operand, ip);
                if (base_ptr_ty.zigTypeTag(zcu) != .pointer) return null;
                const st = base_ptr_ty.childType(zcu);
                if (st.zigTypeTag(zcu) != .@"struct" or st.containerLayout(zcu) == .@"packed") return null;
                // Comptime fields carry no runtime storage and report `structFieldOffset == 0`,
                // so never alias them onto byte offset 0.
                if (st.structFieldIsComptime(fi, zcu)) return null;
                const off = std.math.cast(i64, st.structFieldOffset(fi, zcu)) orelse return null;
                byte_off = std.math.add(i64, byte_off, off) catch return null;
                cur = opt.resolve(cdata.ty_op.operand);
            },
            .struct_field_ptr => {
                const extra = opt.air.extraData(Air.StructField, cdata.ty_pl.payload).data;
                const base_ptr_ty = opt.air.typeOf(extra.struct_operand, ip);
                if (base_ptr_ty.zigTypeTag(zcu) != .pointer) return null;
                const st = base_ptr_ty.childType(zcu);
                if (st.zigTypeTag(zcu) != .@"struct" or st.containerLayout(zcu) == .@"packed") return null;
                if (st.structFieldIsComptime(extra.field_index, zcu)) return null;
                const off = std.math.cast(i64, st.structFieldOffset(extra.field_index, zcu)) orelse return null;
                byte_off = std.math.add(i64, byte_off, off) catch return null;
                cur = opt.resolve(extra.struct_operand);
            },
            else => return null,
        }
    }
    if (cur.toIndexAllowNone()) |base_idx| {
        if (opt.containsInstRecursive(base_idx, branch_body) or isInstInSlice(base_idx, blk_body)) return null;
        if (opt.promotable.isSet(@backingInt(base_idx))) return null;
    }
    return .{ .load_inst = load_inst, .base = cur, .byte_off = byte_off };
}

const PureCondLoadMatch = struct {
    key: CondLoadKey,
    load_inst: Air.Inst.Index,
};

fn isTrivialVoidBr(
    opt: *const DataflowCtx,
    target_blk: Air.Inst.Index,
    branch_body: []const Air.Inst.Index,
) bool {
    if (branch_body.len == 0) return false;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    const last = branch_body[branch_body.len - 1];
    if (tags[@backingInt(last)] != .br) return false;
    if (datas[@backingInt(last)].br.block_inst != target_blk) return false;
    for (branch_body[0 .. branch_body.len - 1]) |bi_inst| {
        if (opt.dead.isSet(@backingInt(bi_inst))) continue;
        switch (tags[@backingInt(bi_inst)]) {
            .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {},
            else => return false,
        }
    }
    return true;
}

fn matchPureCondLoadBlock(
    opt: *const DataflowCtx,
    blk_inst: Air.Inst.Index,
    blk_body: []const Air.Inst.Index,
) ?PureCondLoadMatch {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const blk_ty = opt.air.typeOfIndex(blk_inst, ip);
    if (!blk_ty.hasRuntimeBits(zcu)) return null;

    if (blk_body.len == 0) return null;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    // Support both Form 1 (trailing `cond_br`) and Form 2 (early-return `if` block followed by tail).
    var cb_inst: Air.Inst.Index = undefined;
    var then_body: []const Air.Inst.Index = undefined;
    var else_body: []const Air.Inst.Index = undefined;
    var cond_prefix_body: []const Air.Inst.Index = &.{};

    const last_inst = blk_body[blk_body.len - 1];
    if (tags[@backingInt(last_inst)] == .cond_br) {
        for (blk_body[0 .. blk_body.len - 1]) |bi_inst| {
            if (!opt.isPureCondLoadPrefixInst(bi_inst)) return null;
        }
        cb_inst = last_inst;
        const cb = opt.air.unwrapCondBr(cb_inst);
        then_body = cb.then_body;
        else_body = cb.else_body;
    } else {
        // Form 2: `[pure/dead prefix...], inner_if_blk = block/dbg_inline_block { [pure...], cond_br(...) }, [tail..., br(blk_inst, ...)]`
        var if_pos: ?usize = null;
        for (blk_body, 0..) |bi_inst, idx| {
            if (opt.dead.isSet(@backingInt(bi_inst))) continue;
            const btag = tags[@backingInt(bi_inst)];
            if ((btag == .block or btag == .dbg_inline_block) and !opt.flattened_blocks.isSet(@backingInt(bi_inst))) {
                if_pos = idx;
                break;
            }
            if (!opt.isPureCondLoadPrefixInst(bi_inst)) return null;
        }
        const pos = if_pos orelse return null;
        if (pos + 1 >= blk_body.len) return null;
        const inner_blk = blk_body[pos];
        const inner_body = if (tags[@backingInt(inner_blk)] == .block)
            opt.air.unwrapBlock(inner_blk).body
        else
            opt.air.unwrapDbgBlock(inner_blk).body;
        if (inner_body.len == 0) return null;
        const inner_last = inner_body[inner_body.len - 1];
        if (tags[@backingInt(inner_last)] != .cond_br) return null;
        for (inner_body[0 .. inner_body.len - 1]) |bi_inst| {
            if (!opt.isPureCondLoadPrefixInst(bi_inst)) return null;
        }
        cb_inst = inner_last;
        cond_prefix_body = inner_body;
        const cb = opt.air.unwrapCondBr(cb_inst);
        const tail_body = blk_body[pos + 1 ..];
        if (opt.isTrivialVoidBr(inner_blk, cb.else_body)) {
            then_body = cb.then_body;
            else_body = tail_body;
        } else if (opt.isTrivialVoidBr(inner_blk, cb.then_body)) {
            then_body = tail_body;
            else_body = cb.else_body;
        } else return null;
    }

    if (opt.folded_branches.contains(cb_inst)) return null;

    const cb = opt.air.unwrapCondBr(cb_inst);
    const cond_idx = opt.resolve(cb.condition).toIndexAllowNone() orelse return null;
    const cond_tag = tags[@backingInt(cond_idx)];
    const cond_data = datas[@backingInt(cond_idx)];
    var cond_kind: CondLoadKind = undefined;
    var cond_op: Air.Inst.Ref = undefined;
    var flip: bool = false;
    switch (cond_tag) {
        .is_null => {
            cond_kind = .is_null;
            cond_op = opt.resolve(cond_data.un_op);
        },
        .is_non_null => {
            cond_kind = .is_null;
            cond_op = opt.resolve(cond_data.un_op);
            flip = true;
        },
        .cmp_eq, .cmp_neq => {
            cond_kind = .is_zero;
            if (fold.getConstU64(zcu, opt.resolve(cond_data.bin_op.rhs))) |c| {
                if (c != 0) return null;
                cond_op = opt.resolve(cond_data.bin_op.lhs);
            } else if (fold.getConstU64(zcu, opt.resolve(cond_data.bin_op.lhs))) |c| {
                if (c != 0) return null;
                cond_op = opt.resolve(cond_data.bin_op.rhs);
            } else return null;
            flip = (cond_tag == .cmp_neq);
        },
        else => return null,
    }
    if (cond_op.toIndexAllowNone()) |op_idx| {
        if (opt.containsInstRecursive(op_idx, blk_body)) return null;
        if (cond_prefix_body.len > 0 and opt.containsInstRecursive(op_idx, cond_prefix_body)) return null;
    }

    const expected_ty = blk_ty.toIntern();
    if (opt.matchPureConstBranch(blk_inst, then_body)) |c_ip| {
        const lm = opt.matchPureLoadBranch(blk_inst, blk_body, else_body, expected_ty) orelse return null;
        return .{
            .load_inst = lm.load_inst,
            .key = .{
                .cond_kind = cond_kind,
                .cond_op = cond_op,
                .const_val = c_ip,
                .const_on_then = !flip,
                .load_base = lm.base,
                .load_byte_off = lm.byte_off,
                .val_ty = expected_ty,
            },
        };
    }
    if (opt.matchPureConstBranch(blk_inst, else_body)) |c_ip| {
        const lm = opt.matchPureLoadBranch(blk_inst, blk_body, then_body, expected_ty) orelse return null;
        return .{
            .load_inst = lm.load_inst,
            .key = .{
                .cond_kind = cond_kind,
                .cond_op = cond_op,
                .const_val = c_ip,
                .const_on_then = flip,
                .load_base = lm.base,
                .load_byte_off = lm.byte_off,
                .val_ty = expected_ty,
            },
        };
    }
    return null;
}

fn normalizeMemElem(opt: *const DataflowCtx, idx_ref: Air.Inst.Ref) ?Air.Inst.Ref {
    const resolved = opt.resolve(idx_ref);
    if (fold.getConstU64(opt.pt.zcu, resolved)) |c| {
        if (c == 0) return null;
    }
    return resolved;
}

fn getMemLoadKey(opt: *const DataflowCtx, op_ref: Air.Inst.Ref, val_ty: Type) MemLoadKey {
    var cur = opt.resolve(op_ref);
    var field: ?u32 = null;
    var elem: ?Air.Inst.Ref = null;

    if (cur.toIndexAllowNone()) |op_idx| {
        const bi = @backingInt(op_idx);
        const tag = opt.air.instructions.items(.tag)[bi];
        const data = opt.air.instructions.items(.data)[bi];
        switch (tag) {
            .struct_field_ptr_index_0 => {
                field = 0;
                cur = opt.resolve(data.ty_op.operand);
            },
            .struct_field_ptr_index_1 => {
                field = 1;
                cur = opt.resolve(data.ty_op.operand);
            },
            .struct_field_ptr_index_2 => {
                field = 2;
                cur = opt.resolve(data.ty_op.operand);
            },
            .struct_field_ptr_index_3 => {
                field = 3;
                cur = opt.resolve(data.ty_op.operand);
            },
            .struct_field_ptr => {
                const extra = opt.air.extraData(Air.StructField, data.ty_pl.payload).data;
                field = extra.field_index;
                cur = opt.resolve(extra.struct_operand);
            },
            else => {},
        }
    }

    if (cur.toIndexAllowNone()) |op_idx| {
        const bi = @backingInt(op_idx);
        const tag = opt.air.instructions.items(.tag)[bi];
        const data = opt.air.instructions.items(.data)[bi];
        if (tag == .ptr_elem_ptr) {
            const extra = opt.air.extraData(Air.Bin, data.ty_pl.payload).data;
            cur = opt.resolve(extra.lhs);
            elem = opt.normalizeMemElem(extra.rhs);
        }
    }

    return .{ .base = cur, .elem = elem, .field = field, .ty = val_ty.toIntern() };
}

const IntRange = struct {
    min: u64,
    max: u64,

    fn point(v: u64) IntRange {
        return .{ .min = v, .max = v };
    }

    fn join(a: IntRange, b: IntRange) IntRange {
        return .{ .min = @min(a.min, b.min), .max = @max(a.max, b.max) };
    }
};

const AllocRangeMap = std.AutoHashMapUnmanaged(Air.Inst.Index, IntRange);
const FieldRangeMap = std.AutoHashMapUnmanaged(FieldKey, IntRange);

const RangeState = struct {
    allocs: AllocRangeMap = .empty,
    fields: FieldRangeMap = .empty,

    fn clone(self: *const RangeState, gpa: Allocator) Allocator.Error!RangeState {
        var allocs = try self.allocs.clone(gpa);
        errdefer allocs.deinit(gpa);
        const fields = try self.fields.clone(gpa);
        return .{ .allocs = allocs, .fields = fields };
    }

    fn deinit(self: *RangeState, gpa: Allocator) void {
        self.allocs.deinit(gpa);
        self.fields.deinit(gpa);
    }
};

const BlockExitState = struct {
    has_exit: bool = false,
    br_val_range: ?IntRange = null,
    br_val_top: bool = false,
    alloc_ranges: AllocRangeMap = .empty,
    field_ranges: FieldRangeMap = .empty,

    fn deinit(self: *BlockExitState, gpa: Allocator) void {
        self.alloc_ranges.deinit(gpa);
        self.field_ranges.deinit(gpa);
    }
};

fn unsignedIntMax(zcu: *const Zcu, ty: Type) ?u64 {
    if (ty.zigTypeTag(zcu) != .int) return null;
    const info = ty.intInfo(zcu);
    if (info.signedness != .unsigned or info.bits == 0 or info.bits > 64) return null;
    if (info.bits == 64) return std.math.maxInt(u64);
    return (@as(u64, 1) << @intCast(info.bits)) - 1;
}

fn getUnsignedIntRange(opt: *const DataflowCtx, ref: Air.Inst.Ref) ?IntRange {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const resolved = opt.resolve(ref);
    const ty = opt.air.typeOf(resolved, ip);
    if (unsignedIntMax(zcu, ty) == null) return null;
    if (fold.getConstU64(zcu, resolved)) |c| return IntRange.point(c);
    if (resolved.toIndexAllowNone()) |idx| {
        return opt.inst_ranges.get(idx);
    }
    return null;
}

fn recordBlockExit(
    opt: *DataflowCtx,
    target_blk: Air.Inst.Index,
    br_operand: Air.Inst.Ref,
    known: *const KnownMap,
    field_known: *const FieldKnownMap,
    ranges: *const RangeState,
) Allocator.Error!void {
    const exit = opt.block_exits.get(target_blk) orelse return;

    if (!exit.br_val_top) {
        if (opt.getUnsignedIntRange(br_operand)) |r| {
            exit.br_val_range = if (exit.br_val_range) |cur| cur.join(r) else r;
        } else {
            exit.br_val_range = null;
            exit.br_val_top = true;
        }
    }

    if (opt.modified_in_scope.get(target_blk)) |mods| {
        if (!exit.has_exit) {
            for (mods.items) |m| {
                const cur_r: ?IntRange = if (known.get(m)) |v|
                    opt.getUnsignedIntRange(v) orelse ranges.allocs.get(m)
                else
                    ranges.allocs.get(m);
                if (cur_r) |r| try exit.alloc_ranges.put(opt.gpa, m, r);
            }
        } else {
            for (mods.items) |m| {
                if (exit.alloc_ranges.getPtr(m)) |acc| {
                    const cur_r: ?IntRange = if (known.get(m)) |v|
                        opt.getUnsignedIntRange(v) orelse ranges.allocs.get(m)
                    else
                        ranges.allocs.get(m);
                    if (cur_r) |r| {
                        acc.* = acc.join(r);
                    } else {
                        _ = exit.alloc_ranges.remove(m);
                    }
                }
            }
        }
    }

    if (opt.field_mods_in_scope.get(target_blk)) |fmods| {
        if (!exit.has_exit) {
            for (fmods.keys.items) |fk| {
                if (fk.field == null) continue;
                if (fmods.has_unknown_write and !opt.field_promotable.isSet(@backingInt(fk.base))) continue;
                const cur_r: ?IntRange = if (field_known.get(fk)) |v|
                    opt.getUnsignedIntRange(v) orelse ranges.fields.get(fk)
                else
                    ranges.fields.get(fk);
                if (cur_r) |r| try exit.field_ranges.put(opt.gpa, fk, r);
            }
        } else {
            for (fmods.keys.items) |fk| {
                if (fk.field == null) continue;
                if (exit.field_ranges.getPtr(fk)) |acc| {
                    const cur_r: ?IntRange = if (field_known.get(fk)) |v|
                        opt.getUnsignedIntRange(v) orelse ranges.fields.get(fk)
                    else
                        ranges.fields.get(fk);
                    if (cur_r) |r| {
                        acc.* = acc.join(r);
                    } else {
                        _ = exit.field_ranges.remove(fk);
                    }
                }
            }
        }
    }

    exit.has_exit = true;
}

fn tryFoldCmpWithRange(opt: *const DataflowCtx, inst: Air.Inst.Index) ?Air.Inst.Ref {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const bi = @backingInt(inst);
    const tag = opt.air.instructions.items(.tag)[bi];
    const bin = opt.air.instructions.items(.data)[bi].bin_op;

    const lhs_ty = opt.air.typeOf(bin.lhs, ip);
    const max_val = unsignedIntMax(zcu, lhs_ty) orelse return null;
    const lhs_r = opt.getUnsignedIntRange(bin.lhs);
    const rhs_r = opt.getUnsignedIntRange(bin.rhs);
    if (lhs_r == null and rhs_r == null) return null;
    const a = lhs_r orelse IntRange{ .min = 0, .max = max_val };
    const b = rhs_r orelse IntRange{ .min = 0, .max = max_val };

    return switch (tag) {
        .cmp_lt => if (a.max < b.min) .bool_true else if (a.min >= b.max) .bool_false else null,
        .cmp_lte => if (a.max <= b.min) .bool_true else if (a.min > b.max) .bool_false else null,
        .cmp_gt => if (a.min > b.max) .bool_true else if (a.max <= b.min) .bool_false else null,
        .cmp_gte => if (a.min >= b.max) .bool_true else if (a.max < b.min) .bool_false else null,
        .cmp_eq => if (a.max < b.min or b.max < a.min)
            .bool_false
        else if (a.min == a.max and b.min == b.max and a.min == b.min)
            .bool_true
        else
            null,
        .cmp_neq => if (a.max < b.min or b.max < a.min)
            .bool_true
        else if (a.min == a.max and b.min == b.max and a.min == b.min)
            .bool_false
        else
            null,
        else => null,
    };
}

fn computeInstRange(opt: *const DataflowCtx, inst: Air.Inst.Index) ?IntRange {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const bi = @backingInt(inst);
    const tag = opt.air.instructions.items(.tag)[bi];
    const data = opt.air.instructions.items(.data)[bi];

    switch (tag) {
        .add, .add_wrap, .add_safe => {
            const dst_ty = opt.air.typeOfIndex(inst, ip);
            const max_val = unsignedIntMax(zcu, dst_ty) orelse return null;
            const a = opt.getUnsignedIntRange(data.bin_op.lhs) orelse return null;
            const b = opt.getUnsignedIntRange(data.bin_op.rhs) orelse return null;
            if (a.max <= max_val - b.max) {
                return .{ .min = a.min + b.min, .max = a.max + b.max };
            }
            return null;
        },
        .sub, .sub_wrap, .sub_safe => {
            const dst_ty = opt.air.typeOfIndex(inst, ip);
            _ = unsignedIntMax(zcu, dst_ty) orelse return null;
            const a = opt.getUnsignedIntRange(data.bin_op.lhs) orelse return null;
            const b = opt.getUnsignedIntRange(data.bin_op.rhs) orelse return null;
            if (a.min >= b.max) {
                return .{ .min = a.min - b.max, .max = a.max - b.min };
            }
            return null;
        },
        .bit_and => {
            const dst_ty = opt.air.typeOfIndex(inst, ip);
            _ = unsignedIntMax(zcu, dst_ty) orelse return null;
            const a = opt.getUnsignedIntRange(data.bin_op.lhs);
            const b = opt.getUnsignedIntRange(data.bin_op.rhs);
            if (a != null and b != null) return .{ .min = 0, .max = @min(a.?.max, b.?.max) };
            if (a) |ar| return .{ .min = 0, .max = ar.max };
            if (b) |br| return .{ .min = 0, .max = br.max };
            return null;
        },
        .shr, .shr_exact => {
            const dst_ty = opt.air.typeOfIndex(inst, ip);
            _ = unsignedIntMax(zcu, dst_ty) orelse return null;
            const a = opt.getUnsignedIntRange(data.bin_op.lhs) orelse return null;
            const s = fold.getConstU64(zcu, data.bin_op.rhs) orelse return null;
            if (s >= 64) return null;
            const shift: u6 = @intCast(s);
            return .{ .min = a.min >> shift, .max = a.max >> shift };
        },
        .int_cast, .trunc => {
            const dst_ty = data.ty_op.ty;
            const dst_max = unsignedIntMax(zcu, dst_ty) orelse return null;
            const src_r = opt.getUnsignedIntRange(data.ty_op.operand) orelse return null;
            if (src_r.max <= dst_max) return src_r;
            if (tag == .trunc) return .{ .min = 0, .max = dst_max };
            return null;
        },
        else => return null,
    }
}

fn forwardBody(
    opt: *DataflowCtx,
    body: []const Air.Inst.Index,
    known: *KnownMap,
    last_store: *LastStoreMap,
    field_known: *FieldKnownMap,
    field_last_store: *FieldLastStoreMap,
    agg_field_known: *AggFieldKnownMap,
    mem_loads: *MemCseState,
    ranges: *RangeState,
) Allocator.Error!bool {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body, 0..) |inst, bi| {
        // Step 0.5 (and prior in-pass DSE/folding) marks instructions dead while they
        // still occupy `body` slices until Step 6 compaction. Skip them before operand
        // rewriting or dataflow transfer so deleted stores/loads never poison `known`,
        // `last_store`, `field_known`, `mem_loads`, `ranges`, or `remaining_loads`.
        if (opt.dead.isSet(@backingInt(inst))) continue;

        const tag = tags[@backingInt(inst)];

        // First, rewrite all operands of `inst` through `repl`.
        air_walk.forEachOperand(opt, inst, rewriteOperandCallback);

        switch (tag) {
            .dbg_empty_stmt => {
                if (opt.strip_dbg_locals) {
                    opt.markDeadDbg(inst);
                }
            },
            .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {
                if (opt.strip_dbg_locals) {
                    opt.markDeadDbg(inst);
                }
            },
            .store, .store_safe => {
                const bin = datas[@backingInt(inst)].bin_op;
                const safe_undef_poison = tag == .store_safe and opt.preserve_safe_undef and
                    refMayContainUndef(zcu, opt.air, bin.rhs);
                if (bin.lhs.toIndexAllowNone()) |alloc_idx| {
                    if (opt.promotable.isSet(@backingInt(alloc_idx))) {
                        if (safe_undef_poison) {
                            // A non-interned RHS folded to `undefined` mid-pass: keep this
                            // `store_safe` alive so `0xaa` poison bytes are written, and never
                            // forward unpoisoned `.undef` or eliminate this alloc as write-only!
                            _ = known.remove(alloc_idx);
                            _ = last_store.remove(alloc_idx);
                            _ = ranges.allocs.remove(alloc_idx);
                            opt.remaining_loads[@backingInt(alloc_idx)] +|= 1;
                            continue;
                        }
                        // Intra-block Dead-Store Elimination: if we previously stored
                        // to this same non-escaped alloc in this straight-line segment
                        // with no intervening control flow, the previous store is dead!
                        if (last_store.get(alloc_idx)) |prev_store| {
                            opt.markDead(prev_store);
                        }
                        try known.put(opt.gpa, alloc_idx, bin.rhs);
                        try last_store.put(opt.gpa, alloc_idx, inst);
                        if (opt.getUnsignedIntRange(bin.rhs)) |r| {
                            try ranges.allocs.put(opt.gpa, alloc_idx, r);
                        } else {
                            _ = ranges.allocs.remove(alloc_idx);
                        }
                        continue;
                    }
                }
                if (opt.resolveTrackedField(bin.lhs)) |tf| {
                    if (tf.key.field == null) {
                        // Whole-object store: invalidate all cached fields of `base`,
                        // record whole-object value, and decompose constant/init struct fields.
                        try removeBaseFromFieldMap(opt.gpa, field_known, tf.key.base);
                        try removeBaseFromFieldMap(opt.gpa, &ranges.fields, tf.key.base);
                        if (tf.is_local_alloc) {
                            try removeBaseFromFieldMap(opt.gpa, field_last_store, tf.key.base);
                        }
                        if (!safe_undef_poison) {
                            try field_known.put(opt.gpa, tf.key, bin.rhs);
                            try opt.populateStructFieldsFromStore(tf.key.base, bin.rhs, field_known);
                        } else if (tf.is_local_alloc) {
                            opt.remaining_loads[@backingInt(tf.key.base)] +|= 1;
                        }
                    } else if (tf.key.elem == null) {
                        // Whole-field store: invalidate whole-object cache and any element sub-keys of this field.
                        _ = field_known.remove(.{ .base = tf.key.base, .field = null });
                        try removeFieldFromFieldMap(opt.gpa, field_known, tf.key.base, tf.key.field.?);
                        _ = ranges.fields.remove(.{ .base = tf.key.base, .field = null });
                        try removeFieldFromFieldMap(opt.gpa, &ranges.fields, tf.key.base, tf.key.field.?);
                        if (tf.is_local_alloc) {
                            _ = field_last_store.remove(.{ .base = tf.key.base, .field = null });
                            if (!safe_undef_poison) {
                                if (field_last_store.get(tf.key)) |prev_store| {
                                    opt.markDead(prev_store);
                                }
                            }
                            try removeFieldFromFieldMap(opt.gpa, field_last_store, tf.key.base, tf.key.field.?);
                            if (!safe_undef_poison) {
                                try field_last_store.put(opt.gpa, tf.key, inst);
                            } else {
                                opt.remaining_loads[@backingInt(tf.key.base)] +|= 1;
                            }
                        }
                        if (!safe_undef_poison) {
                            try field_known.put(opt.gpa, tf.key, bin.rhs);
                            if (opt.getUnsignedIntRange(bin.rhs)) |r| {
                                try ranges.fields.put(opt.gpa, tf.key, r);
                            }
                        }
                    } else {
                        // Specific array-element store inside a field: invalidate whole-object and whole-field caches.
                        _ = field_known.remove(.{ .base = tf.key.base, .field = null });
                        _ = field_known.remove(.{ .base = tf.key.base, .field = tf.key.field, .elem = null });
                        _ = ranges.fields.remove(.{ .base = tf.key.base, .field = null });
                        _ = ranges.fields.remove(.{ .base = tf.key.base, .field = tf.key.field, .elem = null });
                        if (tf.is_local_alloc) {
                            _ = field_last_store.remove(.{ .base = tf.key.base, .field = null });
                            _ = field_last_store.remove(.{ .base = tf.key.base, .field = tf.key.field, .elem = null });
                            if (!safe_undef_poison) {
                                if (field_last_store.get(tf.key)) |prev_store| {
                                    opt.markDead(prev_store);
                                }
                                try field_last_store.put(opt.gpa, tf.key, inst);
                            } else {
                                _ = field_last_store.remove(tf.key);
                                opt.remaining_loads[@backingInt(tf.key.base)] +|= 1;
                            }
                        }
                        if (!safe_undef_poison) {
                            try field_known.put(opt.gpa, tf.key, bin.rhs);
                            if (opt.getUnsignedIntRange(bin.rhs)) |r| {
                                try ranges.fields.put(opt.gpa, tf.key, r);
                            } else {
                                _ = ranges.fields.remove(tf.key);
                            }
                        } else {
                            _ = field_known.remove(tf.key);
                            _ = ranges.fields.remove(tf.key);
                        }
                    }
                    mem_loads.clearRetainingCapacity();
                } else {
                    // Store to an unknown pointer: conservatively invalidate mutable Zest `.arg` caches.
                    // (`*const T` Zest params and non-escaped local struct `.alloc`s remain valid!)
                    try opt.invalidateNonConstZestParams(field_known);
                    try opt.invalidateNonConstZestParams(&ranges.fields);
                    const prev_store = mem_loads.last_mem_store;
                    mem_loads.clearRetainingCapacity();

                    // General store-to-load forwarding & same-pointer intra-block DSE (LLVM EarlyCSE):
                    // e.g. `Metadata.fill` writing `self.used = 1; self.fingerprint = fp;` back-to-back.
                    const ptr_ty = opt.air.typeOf(bin.lhs, ip);
                    const rhs_ty = opt.air.typeOf(bin.rhs, ip);
                    const rhs_is_undef = if (bin.rhs.toInterned()) |rip|
                        rip == .undef or rip == .unreachable_value or ip.isUndef(rip)
                    else
                        false;
                    if (ptr_ty.zigTypeTag(zcu) == .pointer and !ptr_ty.isVolatilePtr(zcu) and
                        rhs_ty.hasRuntimeBits(zcu) and !rhs_is_undef)
                    {
                        if (fold.isPlainPtr(zcu, ptr_ty)) {
                            const mk = opt.getMemLoadKey(bin.lhs, rhs_ty);
                            const mk_promotable = if (mk.base.toIndexAllowNone()) |b_idx|
                                opt.promotable.isSet(@backingInt(b_idx))
                            else
                                false;
                            if (!mk_promotable) {
                                try mem_loads.loads.put(opt.gpa, mk, bin.rhs);
                            }
                        }
                        if (opt.getAddrLoadKey(bin.lhs, rhs_ty)) |ak| {
                            const ak_promotable = if (ak.base.toIndexAllowNone()) |b_idx|
                                opt.promotable.isSet(@backingInt(b_idx))
                            else
                                false;
                            if (!ak_promotable) {
                                if (prev_store) |ps| {
                                    if (ps.key.base == ak.base and ps.key.elem == ak.elem and ps.key.size == ak.size) {
                                        opt.markDead(ps.inst);
                                    }
                                }
                                mem_loads.last_mem_store = .{ .key = ak, .inst = inst };
                                try mem_loads.addr_loads.put(opt.gpa, ak, bin.rhs);
                                const mk = opt.getMemLoadKey(bin.lhs, rhs_ty);
                                try mem_loads.loads.put(opt.gpa, mk, bin.rhs);
                            }
                        }
                    }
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
                        if (unsignedIntMax(zcu, ty_op.ty) != null) {
                            if (ranges.allocs.get(alloc_idx)) |r| {
                                try opt.inst_ranges.put(opt.gpa, inst, r);
                            }
                        }
                        opt.remaining_loads[@backingInt(alloc_idx)] += 1;
                        // This load reads from `alloc_idx`, so the preceding store is live
                        // and must NOT be dead-store eliminated by a later store or `ret`.
                        _ = last_store.remove(alloc_idx);
                        continue;
                    }

                    // Case B: load from `ptr_slice_len_ptr` or `ptr_slice_ptr_ptr` of a promotable slice `.alloc`!
                    if (opt.slice_len_ptr_of.get(op_idx)) |alloc_idx| {
                        if (opt.promotable.isSet(@backingInt(alloc_idx))) {
                            if (known.get(alloc_idx)) |val| {
                                if (try fold.tryGetSliceLen(opt, val)) |len_ref| {
                                    if (opt.air.typeOf(len_ref, ip).toIntern() == ty_op.ty.toIntern()) {
                                        opt.repl[@backingInt(inst)] = len_ref;
                                        opt.markDead(inst);
                                        continue;
                                    }
                                }
                                if (val.toIndexAllowNone()) |val_idx| {
                                    const val_ty = opt.air.typeOf(val, ip);
                                    if (val_ty.zigTypeTag(zcu) == .pointer and val_ty.ptrSize(zcu) == .slice and
                                        ty_op.ty.toIntern() == .usize_type)
                                    {
                                        const agg_key: AggFieldKey = .{ .slice_len = val_idx };
                                        if (agg_field_known.get(agg_key)) |prev_ref| {
                                            if (opt.air.typeOf(prev_ref, ip).toIntern() == .usize_type) {
                                                opt.repl[@backingInt(inst)] = prev_ref;
                                                opt.markDead(inst);
                                                continue;
                                            }
                                        }
                                        try opt.pending_agg_field_vals.append(opt.gpa, .{
                                            .kind = .slice_len,
                                            .load_inst = inst,
                                            .struct_operand = val,
                                            .field_ty = .usize,
                                        });
                                        try agg_field_known.put(opt.gpa, agg_key, inst.toRef());
                                        continue;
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
                    if (opt.slice_ptr_ptr_of.get(op_idx)) |alloc_idx| {
                        if (opt.promotable.isSet(@backingInt(alloc_idx))) {
                            if (known.get(alloc_idx)) |val| {
                                if (fold.tryGetSlicePtr(opt, val, ty_op.ty)) |ptr_ref| {
                                    opt.repl[@backingInt(inst)] = ptr_ref;
                                    opt.markDead(inst);
                                    continue;
                                }
                                if (val.toIndexAllowNone()) |val_idx| {
                                    const val_ty = opt.air.typeOf(val, ip);
                                    if (val_ty.zigTypeTag(zcu) == .pointer and val_ty.ptrSize(zcu) == .slice and
                                        val_ty.slicePtrFieldType(zcu).toIntern() == ty_op.ty.toIntern())
                                    {
                                        const agg_key: AggFieldKey = .{ .slice_ptr = val_idx };
                                        if (agg_field_known.get(agg_key)) |prev_ref| {
                                            if (opt.air.typeOf(prev_ref, ip).toIntern() == ty_op.ty.toIntern()) {
                                                opt.repl[@backingInt(inst)] = prev_ref;
                                                opt.markDead(inst);
                                                continue;
                                            }
                                        }
                                        try opt.pending_agg_field_vals.append(opt.gpa, .{
                                            .kind = .slice_ptr,
                                            .load_inst = inst,
                                            .struct_operand = val,
                                            .field_ty = ty_op.ty,
                                        });
                                        try agg_field_known.put(opt.gpa, agg_key, inst.toRef());
                                        continue;
                                    }
                                }
                            }
                            opt.remaining_loads[@backingInt(alloc_idx)] += 1;
                            _ = last_store.remove(alloc_idx);
                            continue;
                        }
                    }

                    // Case B3: sub-word load from read-only byte-reinterpreted pointer of a promotable scalar `.alloc`
                    // (e.g. `Wyhash.hash(0, std.mem.asBytes(&key))` or `HashMap.Metadata` packed-struct field read).
                    if (opt.subword_ptr_of.get(op_idx)) |sp| {
                        if (opt.promotable.isSet(@backingInt(sp.alloc))) {
                            if (known.get(sp.alloc)) |val| {
                                const src_ty = opt.air.typeOf(val, ip);
                                const src_bits_opt: ?u16 = switch (src_ty.zigTypeTag(zcu)) {
                                    .int => blk: {
                                        const info = src_ty.intInfo(zcu);
                                        if (info.bits == 1 and info.signedness == .unsigned) break :blk 8;
                                        break :blk if (info.bits == 8 or info.bits == 16 or info.bits == 32 or info.bits == 64) info.bits else null;
                                    },
                                    .bool => 8,
                                    .@"enum" => blk: {
                                        const bits = src_ty.bitSize(zcu);
                                        if ((bits == 8 or bits == 16 or bits == 32 or bits == 64) and src_ty.abiSize(zcu) == bits / 8)
                                            break :blk @intCast(bits);
                                        break :blk null;
                                    },
                                    .@"struct" => blk: {
                                        if (src_ty.containerLayout(zcu) != .@"packed") break :blk null;
                                        const bits = src_ty.bitSize(zcu);
                                        if ((bits == 8 or bits == 16 or bits == 32 or bits == 64) and src_ty.abiSize(zcu) == bits / 8)
                                            break :blk @intCast(bits);
                                        break :blk null;
                                    },
                                    else => null,
                                };
                                if (src_bits_opt) |src_bits| {
                                    const sp_ptr_ty = opt.air.typeOf(ty_op.operand, ip);
                                    if (sp_ptr_ty.zigTypeTag(zcu) == .pointer and
                                        sp_ptr_ty.ptrInfo(zcu).packed_offset.bit_offset == 0 and
                                        sp_ptr_ty.ptrInfo(zcu).flags.vector_index == .none)
                                    {
                                        if (subwordLoadByteSize(zcu, ty_op.ty)) |dst_bytes| {
                                            if (sp.byte_off + dst_bytes <= src_bits / 8) {
                                                try opt.pending_subword_loads.append(opt.gpa, .{
                                                    .load_inst = inst,
                                                    .src_val = val,
                                                    .byte_off = sp.byte_off,
                                                    .dst_ty = ty_op.ty,
                                                });
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                            opt.remaining_loads[@backingInt(sp.alloc)] += 1;
                            _ = last_store.remove(sp.alloc);
                            continue;
                        }
                    }

                    // Case B2: load from `ptr_slice_len_ptr` or `ptr_slice_ptr_ptr` of a tracked struct slice field!
                    if (opt.field_slice_len_ptr_of.get(op_idx)) |fk| {
                        const is_local = opt.field_promotable.isSet(@backingInt(fk.base)) and !opt.promotable.isSet(@backingInt(fk.base));
                        if (is_local or opt.zest_param_ptrs.contains(fk.base)) {
                            if (field_known.get(fk)) |val| {
                                if (try fold.tryGetSliceLen(opt, val)) |len_ref| {
                                    if (opt.air.typeOf(len_ref, ip).toIntern() == ty_op.ty.toIntern()) {
                                        opt.repl[@backingInt(inst)] = len_ref;
                                        opt.markDead(inst);
                                        continue;
                                    }
                                }
                            }
                            if (is_local) {
                                opt.remaining_loads[@backingInt(fk.base)] += 1;
                                if (fk.field) |f| {
                                    try removeFieldFromFieldMap(opt.gpa, field_last_store, fk.base, f);
                                }
                                _ = field_last_store.remove(.{ .base = fk.base, .field = null });
                            }
                            continue;
                        }
                    }
                    if (opt.field_slice_ptr_ptr_of.get(op_idx)) |fk| {
                        const is_local = opt.field_promotable.isSet(@backingInt(fk.base)) and !opt.promotable.isSet(@backingInt(fk.base));
                        if (is_local or opt.zest_param_ptrs.contains(fk.base)) {
                            if (field_known.get(fk)) |val| {
                                if (fold.tryGetSlicePtr(opt, val, ty_op.ty)) |ptr_ref| {
                                    opt.repl[@backingInt(inst)] = ptr_ref;
                                    opt.markDead(inst);
                                    continue;
                                }
                            }
                            if (is_local) {
                                opt.remaining_loads[@backingInt(fk.base)] += 1;
                                if (fk.field) |f| {
                                    try removeFieldFromFieldMap(opt.gpa, field_last_store, fk.base, f);
                                }
                                _ = field_last_store.remove(.{ .base = fk.base, .field = null });
                            }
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
                        // By-value struct copy elimination: if this is a field load from a local struct
                        // `.alloc` whose whole value was stored from an SSA struct value `whole_val` (e.g.
                        // an `.arg` or `.load` passed by value to an inlined helper) and no field of the
                        // copy has been mutated, rewrite `load(struct_field_ptr(alloc, fi))` directly to
                        // `agg_field_val(whole_val, fi)` (with dominance-scoped CSE)!
                        if (tf.is_local_alloc and tf.key.field != null and tf.key.elem == null) {
                            const fi = tf.key.field.?;
                            if (field_known.get(.{ .base = tf.key.base, .field = null })) |whole_val| {
                                if (whole_val.toIndexAllowNone()) |whole_idx| {
                                    const agg_ty = opt.air.typeOf(whole_val, ip);
                                    if (agg_ty.zigTypeTag(zcu) == .@"struct" and
                                        agg_ty.containerLayout(zcu) != .@"packed" and
                                        ty_op.ty.hasRuntimeBits(zcu) and
                                        fi < agg_ty.structFieldCount(zcu) and
                                        !agg_ty.structFieldIsComptime(fi, zcu) and
                                        agg_ty.fieldType(fi, zcu).toIntern() == ty_op.ty.toIntern())
                                    {
                                        const agg_key: AggFieldKey = .{ .agg_field = .{ .val = whole_idx, .field = fi } };
                                        if (agg_field_known.get(agg_key)) |prev_ref| {
                                            if (opt.air.typeOf(prev_ref, ip).toIntern() == ty_op.ty.toIntern()) {
                                                opt.repl[@backingInt(inst)] = prev_ref;
                                                opt.markDead(inst);
                                                continue;
                                            }
                                        }
                                        try opt.pending_agg_field_vals.append(opt.gpa, .{
                                            .load_inst = inst,
                                            .struct_operand = whole_val,
                                            .field_index = fi,
                                            .field_ty = ty_op.ty,
                                        });
                                        try field_known.put(opt.gpa, tf.key, inst.toRef());
                                        try agg_field_known.put(opt.gpa, agg_key, inst.toRef());
                                        continue;
                                    }
                                }
                            }
                        }
                        // Load-to-load CSE: cache this loaded value.
                        try field_known.put(opt.gpa, tf.key, inst.toRef());
                        if (unsignedIntMax(zcu, ty_op.ty) != null) {
                            if (ranges.fields.get(tf.key)) |r| {
                                try opt.inst_ranges.put(opt.gpa, inst, r);
                            }
                        }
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
                if (try fold.tryFoldAlgebraic(opt, inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                    continue;
                }
                // Case E: dominance-scoped load-to-load CSE for non-volatile general pointers
                // between memory-mutating operations (e.g. repeated `map.metadata` / `metadata[idx]` loads).
                const ptr_ty = opt.air.typeOf(ty_op.operand, ip);
                if (ptr_ty.zigTypeTag(zcu) == .pointer and
                    !ptr_ty.isVolatilePtr(zcu) and
                    ptr_ty.ptrInfo(zcu).flags.vector_index == .none and
                    ty_op.ty.hasRuntimeBits(zcu))
                {
                    const mk = opt.getMemLoadKey(ty_op.operand, ty_op.ty);
                    const base_is_promotable = if (mk.base.toIndexAllowNone()) |b_idx|
                        opt.promotable.isSet(@backingInt(b_idx))
                    else
                        false;
                    if (!base_is_promotable) {
                        if (mem_loads.loads.get(mk)) |cached_val| {
                            opt.repl[@backingInt(inst)] = cached_val;
                            opt.markDead(inst);
                            continue;
                        }
                        // Same-address type-punned load CSE (e.g. `Legalize`-expanded packed field load
                        // `load(u8, ptr_cast(*u8, struct_field_ptr_index_0(p)))` after `load(Metadata, p)`):
                        // rewrite directly to `bit_cast(ty_op.ty, cached_val)` with zero memory load!
                        if (opt.getAddrLoadKey(ty_op.operand, ty_op.ty)) |ak| {
                            const ak_promotable = if (ak.base.toIndexAllowNone()) |b_idx|
                                opt.promotable.isSet(@backingInt(b_idx))
                            else
                                false;
                            if (!ak_promotable) {
                                if (mem_loads.addr_loads.get(ak)) |cached_val| {
                                    const cached_ty = opt.air.typeOf(cached_val, ip);
                                    if (cached_ty.toIntern() == ty_op.ty.toIntern()) {
                                        opt.repl[@backingInt(inst)] = cached_val;
                                        opt.markDead(inst);
                                        continue;
                                    } else if (bitcastableScalarByteSize(zcu, cached_ty) == ak.size) {
                                        const raw = @backingInt(inst);
                                        opt.air_instructions.items(.tag)[raw] = .bit_cast;
                                        opt.air_instructions.items(.data)[raw] = .{ .ty_op = .{
                                            .ty = ty_op.ty,
                                            .operand = opt.resolve(cached_val),
                                        } };
                                        opt.air.instructions = opt.air_instructions.slice();
                                        opt.markStructuralChange();
                                        try mem_loads.loads.put(opt.gpa, mk, inst.toRef());
                                        continue;
                                    }
                                }
                                try mem_loads.addr_loads.put(opt.gpa, ak, inst.toRef());
                            }
                        }
                        try mem_loads.loads.put(opt.gpa, mk, inst.toRef());
                    }
                }
                mem_loads.last_mem_store = null;
            },
            .ptr_elem_val => {
                const bin = datas[@backingInt(inst)].bin_op;
                if (opt.resolveTrackedField(bin.lhs)) |tf| {
                    if (tf.key.field != null and tf.key.elem == null) {
                        if (fold.getConstU64(zcu, bin.rhs)) |elem_idx| {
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
                if (try fold.tryFoldAlgebraic(opt, inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                    continue;
                }
                const ptr_ty = opt.air.typeOf(bin.lhs, ip);
                const val_ty = opt.air.typeOfIndex(inst, ip);
                if (ptr_ty.zigTypeTag(zcu) == .pointer and !ptr_ty.isVolatilePtr(zcu) and val_ty.hasRuntimeBits(zcu)) {
                    const base_ref = opt.resolve(bin.lhs);
                    const base_is_promotable = if (base_ref.toIndexAllowNone()) |b_idx|
                        opt.promotable.isSet(@backingInt(b_idx))
                    else
                        false;
                    if (!base_is_promotable) {
                        const mk: MemLoadKey = .{
                            .base = base_ref,
                            .elem = opt.normalizeMemElem(bin.rhs),
                            .field = null,
                            .ty = val_ty.toIntern(),
                        };
                        if (mem_loads.loads.get(mk)) |cached_val| {
                            opt.repl[@backingInt(inst)] = cached_val;
                            opt.markDead(inst);
                            continue;
                        }
                        try mem_loads.loads.put(opt.gpa, mk, inst.toRef());
                        if (bitcastableScalarByteSize(zcu, val_ty)) |sz| {
                            try mem_loads.addr_loads.put(opt.gpa, .{
                                .base = mk.base,
                                .elem = mk.elem,
                                .size = sz,
                            }, inst.toRef());
                        }
                    }
                }
                mem_loads.last_mem_store = null;
            },
            .memcpy => {
                const bin = datas[@backingInt(inst)].bin_op;
                const dst_ty = opt.air.typeOf(bin.lhs, ip);
                const src_ty = opt.air.typeOf(bin.rhs, ip);
                if (dst_ty.zigTypeTag(zcu) == .pointer and src_ty.zigTypeTag(zcu) == .pointer and
                    !dst_ty.isVolatilePtr(zcu) and !src_ty.isVolatilePtr(zcu))
                {
                    const dst_ps = dst_ty.ptrSize(zcu);
                    const src_ps = src_ty.ptrSize(zcu);
                    const dst_is_u8 = switch (dst_ps) {
                        .slice, .many => dst_ty.childType(zcu).toIntern() == .u8_type,
                        .one => dst_ty.childType(zcu).zigTypeTag(zcu) == .array and dst_ty.childType(zcu).childType(zcu).toIntern() == .u8_type,
                        .c => false,
                    };
                    const src_is_u8 = switch (src_ps) {
                        .slice, .many => src_ty.childType(zcu).toIntern() == .u8_type,
                        .one => src_ty.childType(zcu).zigTypeTag(zcu) == .array and src_ty.childType(zcu).childType(zcu).toIntern() == .u8_type,
                        .c => false,
                    };
                    if (dst_is_u8 and src_is_u8) {
                        const byte_len_opt: ?u64 = blk: {
                            if (dst_ps == .one) break :blk dst_ty.childType(zcu).arrayLen(zcu);
                            if (src_ps == .one) break :blk src_ty.childType(zcu).arrayLen(zcu);
                            if (dst_ps == .slice) {
                                if (try fold.tryGetSliceLen(opt, bin.lhs)) |lr| {
                                    if (fold.getConstU64(zcu, lr)) |n| break :blk n;
                                }
                            }
                            if (src_ps == .slice) {
                                if (try fold.tryGetSliceLen(opt, bin.rhs)) |lr| {
                                    if (fold.getConstU64(zcu, lr)) |n| break :blk n;
                                }
                            }
                            break :blk null;
                        };
                        if (byte_len_opt) |byte_len| {
                            if (byte_len == 1 or byte_len == 2 or byte_len == 4 or byte_len == 8) {
                                const dst_ptr: Air.Inst.Ref = if (dst_ps != .slice)
                                    bin.lhs
                                else blk: {
                                    const di = bin.lhs.toIndexAllowNone() orelse break :blk .none;
                                    break :blk switch (tags[@backingInt(di)]) {
                                        .slice => opt.resolve(opt.air.extraData(Air.Bin, datas[@backingInt(di)].ty_pl.payload).data.lhs),
                                        .array_to_slice => opt.resolve(datas[@backingInt(di)].ty_op.operand),
                                        else => .none,
                                    };
                                };
                                const src_ptr: Air.Inst.Ref = if (src_ps != .slice)
                                    bin.rhs
                                else blk: {
                                    const si = bin.rhs.toIndexAllowNone() orelse break :blk .none;
                                    break :blk switch (tags[@backingInt(si)]) {
                                        .slice => opt.resolve(opt.air.extraData(Air.Bin, datas[@backingInt(si)].ty_pl.payload).data.lhs),
                                        .array_to_slice => opt.resolve(datas[@backingInt(si)].ty_op.operand),
                                        else => .none,
                                    };
                                };
                                try opt.pending_small_memcpys.append(opt.gpa, .{
                                    .inst = inst,
                                    .dst_slice = bin.lhs,
                                    .src_slice = bin.rhs,
                                    .dst_ptr = dst_ptr,
                                    .src_ptr = src_ptr,
                                    .byte_len = @intCast(byte_len),
                                });
                            }
                        }
                    }
                }
                try opt.invalidateNonConstZestParams(field_known);
                try opt.invalidateNonConstZestParams(&ranges.fields);
                mem_loads.clearRetainingCapacity();
            },
            .call,
            .call_always_tail,
            .call_never_tail,
            .call_never_inline,
            .memmove,
            .memset,
            .memset_safe,
            .set_union_tag,
            .optional_payload_ptr_set,
            .errunion_payload_ptr_set,
            .legalize_vec_store_elem,
            .atomic_load,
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
                try opt.invalidateNonConstZestParams(&ranges.fields);
                mem_loads.clearRetainingCapacity();
            },
            .block => {
                const blk_body = opt.air.unwrapBlock(inst).body;
                if (opt.canFlattenSingleExitBlock(inst, blk_body)) {
                    const last = blk_body[blk_body.len - 1];
                    opt.flattened_blocks.set(@backingInt(inst));
                    opt.markDead(last);
                    const pushed_tail = bi + 1 < body.len;
                    if (pushed_tail) try opt.active_tails.append(opt.gpa, body[bi + 1 ..]);
                    const terminated = blk_t: {
                        defer if (pushed_tail) {
                            _ = opt.active_tails.pop();
                        };
                        break :blk_t try opt.forwardBody(blk_body[0 .. blk_body.len - 1], known, last_store, field_known, field_last_store, agg_field_known, mem_loads, ranges);
                    };
                    // Rewrite the trailing `.br` operand through `repl` and bind `inst -> br_val`.
                    const br_val = opt.resolve(datas[@backingInt(last)].br.operand);
                    opt.repl[@backingInt(inst)] = br_val;
                    if (terminated) return true;
                    continue;
                }
                if (opt.canFlattenNoSelfExitBlock(inst, blk_body) and
                    try opt.canSafelyDropTails(blk_body, body[bi + 1 ..]))
                {
                    opt.flattened_blocks.set(@backingInt(inst));
                    opt.markStructuralChange();
                    const saved_base = opt.active_tails_base;
                    opt.active_tails_base = opt.active_tails.items.len;
                    defer opt.active_tails_base = saved_base;
                    _ = try opt.forwardBody(blk_body, known, last_store, field_known, field_last_store, agg_field_known, mem_loads, ranges);
                    return true;
                }
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                mem_loads.last_mem_store = null;
                var exit_state: BlockExitState = .{};
                defer {
                    _ = opt.block_exits.remove(inst);
                    exit_state.deinit(opt.gpa);
                }
                try opt.block_exits.put(opt.gpa, inst, &exit_state);
                var child_known = try known.clone(opt.gpa);
                defer child_known.deinit(opt.gpa);
                var child_last: LastStoreMap = .empty;
                defer child_last.deinit(opt.gpa);
                var child_fknown = try field_known.clone(opt.gpa);
                defer child_fknown.deinit(opt.gpa);
                var child_flast: FieldLastStoreMap = .empty;
                defer child_flast.deinit(opt.gpa);
                var child_afknown = try agg_field_known.clone(opt.gpa);
                defer child_afknown.deinit(opt.gpa);
                var child_ml = try mem_loads.clone(opt.gpa);
                defer child_ml.deinit(opt.gpa);
                var child_ranges = try ranges.clone(opt.gpa);
                defer child_ranges.deinit(opt.gpa);
                {
                    const saved_base = opt.active_tails_base;
                    opt.active_tails_base = opt.active_tails.items.len;
                    defer opt.active_tails_base = saved_base;
                    _ = try opt.forwardBody(blk_body, &child_known, &child_last, &child_fknown, &child_flast, &child_afknown, &child_ml, &child_ranges);
                }
                if (try opt.tryFlattenEarlyExitBlock(inst, blk_body, body[bi + 1 ..])) {
                    return true;
                }
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| {
                        _ = known.remove(m);
                        _ = ranges.allocs.remove(m);
                    }
                }
                try opt.applyScopeFieldMods(inst, field_known);
                try opt.applyScopeFieldMods(inst, &ranges.fields);
                if (exit_state.has_exit) {
                    if (exit_state.br_val_range) |r| {
                        try opt.inst_ranges.put(opt.gpa, inst, r);
                    }
                    var ait = exit_state.alloc_ranges.iterator();
                    while (ait.next()) |kv| {
                        try ranges.allocs.put(opt.gpa, kv.key_ptr.*, kv.value_ptr.*);
                    }
                    var fit = exit_state.field_ranges.iterator();
                    while (fit.next()) |kv| {
                        try ranges.fields.put(opt.gpa, kv.key_ptr.*, kv.value_ptr.*);
                    }
                }
                if (opt.field_mods_in_scope.get(inst)) |fmods| {
                    if (fmods.has_unknown_write or fmods.keys.items.len > 0) mem_loads.clearRetainingCapacity();
                }
                if (opt.matchPureCondLoadBlock(inst, blk_body)) |clm| {
                    if (mem_loads.cond_loads.get(clm.key)) |cached_val| {
                        opt.repl[@backingInt(inst)] = cached_val;
                        opt.markDead(inst);
                        opt.markDead(clm.load_inst);
                        continue;
                    }
                    try mem_loads.cond_loads.put(opt.gpa, clm.key, inst.toRef());
                }
            },
            .dbg_inline_block => {
                const blk_body = opt.air.unwrapDbgBlock(inst).body;
                if (opt.flatten_dbg_inline and opt.canFlattenSingleExitBlock(inst, blk_body)) {
                    const last = blk_body[blk_body.len - 1];
                    opt.flattened_blocks.set(@backingInt(inst));
                    opt.markDead(last);
                    const pushed_tail = bi + 1 < body.len;
                    if (pushed_tail) try opt.active_tails.append(opt.gpa, body[bi + 1 ..]);
                    const terminated = blk_t: {
                        defer if (pushed_tail) {
                            _ = opt.active_tails.pop();
                        };
                        break :blk_t try opt.forwardBody(blk_body[0 .. blk_body.len - 1], known, last_store, field_known, field_last_store, agg_field_known, mem_loads, ranges);
                    };
                    const br_val = opt.resolve(datas[@backingInt(last)].br.operand);
                    opt.repl[@backingInt(inst)] = br_val;
                    if (terminated) return true;
                    continue;
                }
                if (opt.flatten_dbg_inline and opt.canFlattenNoSelfExitBlock(inst, blk_body) and
                    try opt.canSafelyDropTails(blk_body, body[bi + 1 ..]))
                {
                    opt.flattened_blocks.set(@backingInt(inst));
                    opt.markStructuralChange();
                    const saved_base = opt.active_tails_base;
                    opt.active_tails_base = opt.active_tails.items.len;
                    defer opt.active_tails_base = saved_base;
                    _ = try opt.forwardBody(blk_body, known, last_store, field_known, field_last_store, agg_field_known, mem_loads, ranges);
                    return true;
                }
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                mem_loads.last_mem_store = null;
                var exit_state: BlockExitState = .{};
                defer {
                    _ = opt.block_exits.remove(inst);
                    exit_state.deinit(opt.gpa);
                }
                try opt.block_exits.put(opt.gpa, inst, &exit_state);
                var child_known = try known.clone(opt.gpa);
                defer child_known.deinit(opt.gpa);
                var child_last: LastStoreMap = .empty;
                defer child_last.deinit(opt.gpa);
                var child_fknown = try field_known.clone(opt.gpa);
                defer child_fknown.deinit(opt.gpa);
                var child_flast: FieldLastStoreMap = .empty;
                defer child_flast.deinit(opt.gpa);
                var child_afknown = try agg_field_known.clone(opt.gpa);
                defer child_afknown.deinit(opt.gpa);
                var child_ml = try mem_loads.clone(opt.gpa);
                defer child_ml.deinit(opt.gpa);
                var child_ranges = try ranges.clone(opt.gpa);
                defer child_ranges.deinit(opt.gpa);
                {
                    const saved_base = opt.active_tails_base;
                    opt.active_tails_base = opt.active_tails.items.len;
                    defer opt.active_tails_base = saved_base;
                    _ = try opt.forwardBody(blk_body, &child_known, &child_last, &child_fknown, &child_flast, &child_afknown, &child_ml, &child_ranges);
                }
                if (opt.flatten_dbg_inline and try opt.tryFlattenEarlyExitBlock(inst, blk_body, body[bi + 1 ..])) {
                    return true;
                }
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| {
                        _ = known.remove(m);
                        _ = ranges.allocs.remove(m);
                    }
                }
                try opt.applyScopeFieldMods(inst, field_known);
                try opt.applyScopeFieldMods(inst, &ranges.fields);
                if (exit_state.has_exit) {
                    if (exit_state.br_val_range) |r| {
                        try opt.inst_ranges.put(opt.gpa, inst, r);
                    }
                    var ait = exit_state.alloc_ranges.iterator();
                    while (ait.next()) |kv| {
                        try ranges.allocs.put(opt.gpa, kv.key_ptr.*, kv.value_ptr.*);
                    }
                    var fit = exit_state.field_ranges.iterator();
                    while (fit.next()) |kv| {
                        try ranges.fields.put(opt.gpa, kv.key_ptr.*, kv.value_ptr.*);
                    }
                }
                if (opt.field_mods_in_scope.get(inst)) |fmods| {
                    if (fmods.has_unknown_write or fmods.keys.items.len > 0) mem_loads.clearRetainingCapacity();
                }
                if (opt.matchPureCondLoadBlock(inst, blk_body)) |clm| {
                    if (mem_loads.cond_loads.get(clm.key)) |cached_val| {
                        opt.repl[@backingInt(inst)] = cached_val;
                        opt.markDead(inst);
                        opt.markDead(clm.load_inst);
                        continue;
                    }
                    try mem_loads.cond_loads.put(opt.gpa, clm.key, inst.toRef());
                }
            },
            .loop => {
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                mem_loads.last_mem_store = null;
                const loop_has_mem_write: bool = opt.loop_backedge_mem_write.get(inst) orelse true;
                if (loop_has_mem_write) {
                    mem_loads.clearRetainingCapacity();
                }
                // Invalidate any alloc or tracked field modified inside the loop before entering!
                // Loop-invariant allocs & fields (e.g. `kf.q`, `kf.r`) KEEP their known values!
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| {
                        _ = known.remove(m);
                        _ = ranges.allocs.remove(m);
                    }
                }
                try opt.applyScopeFieldMods(inst, field_known);
                try opt.applyScopeFieldMods(inst, &ranges.fields);
                var child_known = try known.clone(opt.gpa);
                defer child_known.deinit(opt.gpa);
                var child_last: LastStoreMap = .empty;
                defer child_last.deinit(opt.gpa);
                var child_fknown = try field_known.clone(opt.gpa);
                defer child_fknown.deinit(opt.gpa);
                var child_flast: FieldLastStoreMap = .empty;
                defer child_flast.deinit(opt.gpa);
                var child_afknown = try agg_field_known.clone(opt.gpa);
                defer child_afknown.deinit(opt.gpa);
                var child_ml = if (loop_has_mem_write) MemCseState{} else try mem_loads.clone(opt.gpa);
                defer child_ml.deinit(opt.gpa);
                var child_ranges = try ranges.clone(opt.gpa);
                defer child_ranges.deinit(opt.gpa);
                const saved_base = opt.active_tails_base;
                opt.active_tails_base = opt.active_tails.items.len;
                defer opt.active_tails_base = saved_base;
                _ = try opt.forwardBody(opt.air.unwrapBlock(inst).body, &child_known, &child_last, &child_fknown, &child_flast, &child_afknown, &child_ml, &child_ranges);
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                const folded_take_then: ?bool = if (cb.condition == .bool_true)
                    true
                else if (cb.condition == .bool_false)
                    false
                else if (opt.isPureUnreachBody(cb.then_body))
                    false
                else if (opt.isPureUnreachBody(cb.else_body))
                    true
                else
                    null;
                if (folded_take_then) |take_then| {
                    const taken_body = if (take_then) cb.then_body else cb.else_body;
                    const dead_body = if (take_then) cb.else_body else cb.then_body;
                    if (taken_body.len > 0 and try opt.canSafelyDropDeadBranches(taken_body, &.{dead_body})) {
                        try opt.recordFoldedBranch(inst, if (take_then) .cond_then else .cond_else);
                        const saved_base = opt.active_tails_base;
                        opt.active_tails_base = opt.active_tails.items.len;
                        defer opt.active_tails_base = saved_base;
                        _ = try opt.forwardBody(taken_body, known, last_store, field_known, field_last_store, agg_field_known, mem_loads, ranges);
                        continue;
                    }
                }
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                mem_loads.last_mem_store = null;
                const saved_base = opt.active_tails_base;
                opt.active_tails_base = opt.active_tails.items.len;
                defer opt.active_tails_base = saved_base;
                if (opt.isTrivialExitBody(cb.then_body)) {
                    try opt.forwardTrivialBody(cb.then_body);
                } else {
                    var then_known = try known.clone(opt.gpa);
                    defer then_known.deinit(opt.gpa);
                    var then_last: LastStoreMap = .empty;
                    defer then_last.deinit(opt.gpa);
                    var then_fknown = try field_known.clone(opt.gpa);
                    defer then_fknown.deinit(opt.gpa);
                    var then_flast: FieldLastStoreMap = .empty;
                    defer then_flast.deinit(opt.gpa);
                    var then_afknown = try agg_field_known.clone(opt.gpa);
                    defer then_afknown.deinit(opt.gpa);
                    var then_ml = try mem_loads.clone(opt.gpa);
                    defer then_ml.deinit(opt.gpa);
                    var then_ranges = try ranges.clone(opt.gpa);
                    defer then_ranges.deinit(opt.gpa);
                    _ = try opt.forwardBody(cb.then_body, &then_known, &then_last, &then_fknown, &then_flast, &then_afknown, &then_ml, &then_ranges);
                }
                if (opt.isTrivialExitBody(cb.else_body)) {
                    try opt.forwardTrivialBody(cb.else_body);
                } else {
                    var else_known = try known.clone(opt.gpa);
                    defer else_known.deinit(opt.gpa);
                    var else_last: LastStoreMap = .empty;
                    defer else_last.deinit(opt.gpa);
                    var else_fknown = try field_known.clone(opt.gpa);
                    defer else_fknown.deinit(opt.gpa);
                    var else_flast: FieldLastStoreMap = .empty;
                    defer else_flast.deinit(opt.gpa);
                    var else_afknown = try agg_field_known.clone(opt.gpa);
                    defer else_afknown.deinit(opt.gpa);
                    var else_ml = try mem_loads.clone(opt.gpa);
                    defer else_ml.deinit(opt.gpa);
                    var else_ranges = try ranges.clone(opt.gpa);
                    defer else_ranges.deinit(opt.gpa);
                    _ = try opt.forwardBody(cb.else_body, &else_known, &else_last, &else_fknown, &else_flast, &else_afknown, &else_ml, &else_ranges);
                }
            },
            .switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                if (try fold.tryMatchConstSwitch(opt, sw)) |matched| {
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
                            try opt.recordFoldedBranch(inst, matched);
                            const saved_base = opt.active_tails_base;
                            opt.active_tails_base = opt.active_tails.items.len;
                            defer opt.active_tails_base = saved_base;
                            _ = try opt.forwardBody(taken_body, known, last_store, field_known, field_last_store, agg_field_known, mem_loads, ranges);
                            continue;
                        }
                    }
                }
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                mem_loads.last_mem_store = null;
                const saved_base = opt.active_tails_base;
                opt.active_tails_base = opt.active_tails.items.len;
                defer opt.active_tails_base = saved_base;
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
                    var case_afknown = try agg_field_known.clone(opt.gpa);
                    defer case_afknown.deinit(opt.gpa);
                    var case_ml = try mem_loads.clone(opt.gpa);
                    defer case_ml.deinit(opt.gpa);
                    var case_ranges = try ranges.clone(opt.gpa);
                    defer case_ranges.deinit(opt.gpa);
                    _ = try opt.forwardBody(case.body, &case_known, &case_last, &case_fknown, &case_flast, &case_afknown, &case_ml, &case_ranges);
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
                    var else_afknown = try agg_field_known.clone(opt.gpa);
                    defer else_afknown.deinit(opt.gpa);
                    var else_ml = try mem_loads.clone(opt.gpa);
                    defer else_ml.deinit(opt.gpa);
                    var else_ranges = try ranges.clone(opt.gpa);
                    defer else_ranges.deinit(opt.gpa);
                    _ = try opt.forwardBody(eb, &else_known, &else_last, &else_fknown, &else_flast, &else_afknown, &else_ml, &else_ranges);
                }
            },
            .loop_switch_br => {
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                mem_loads.clearRetainingCapacity();
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| {
                        _ = known.remove(m);
                        _ = ranges.allocs.remove(m);
                    }
                }
                try opt.applyScopeFieldMods(inst, field_known);
                try opt.applyScopeFieldMods(inst, &ranges.fields);
                const saved_base = opt.active_tails_base;
                opt.active_tails_base = opt.active_tails.items.len;
                defer opt.active_tails_base = saved_base;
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
                    var case_afknown = try agg_field_known.clone(opt.gpa);
                    defer case_afknown.deinit(opt.gpa);
                    var case_ml: MemCseState = .{};
                    defer case_ml.deinit(opt.gpa);
                    var case_ranges = try ranges.clone(opt.gpa);
                    defer case_ranges.deinit(opt.gpa);
                    _ = try opt.forwardBody(case.body, &case_known, &case_last, &case_fknown, &case_flast, &case_afknown, &case_ml, &case_ranges);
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
                    var else_afknown = try agg_field_known.clone(opt.gpa);
                    defer else_afknown.deinit(opt.gpa);
                    var else_ml: MemCseState = .{};
                    defer else_ml.deinit(opt.gpa);
                    var else_ranges = try ranges.clone(opt.gpa);
                    defer else_ranges.deinit(opt.gpa);
                    _ = try opt.forwardBody(eb, &else_known, &else_last, &else_fknown, &else_flast, &else_afknown, &else_ml, &else_ranges);
                }
            },
            .@"try", .try_cold => {
                const operand = datas[@backingInt(inst)].pl_op.operand;
                const try_else = opt.air.unwrapTry(inst).else_body;
                // Fold `try` / `try_cold` when operand is a known non-error payload
                // (interned `.error_union` with `.payload`, or `wrap_errunion_payload`).
                // Also avoids passing an interned immediate error-union to x86_64 `isErr`.
                const known_ok_payload: ?Air.Inst.Ref = blk: {
                    if (operand.toInterned()) |op_ip| {
                        if (op_ip != .undef and op_ip != .unreachable_value and !ip.isUndef(op_ip)) {
                            switch (ip.indexToKey(op_ip)) {
                                .error_union => |eu| switch (eu.val) {
                                    .payload => |payload_ip| break :blk Air.internedToRef(payload_ip),
                                    .err_name => {},
                                },
                                else => {},
                            }
                        }
                    } else if (operand.toIndexAllowNone()) |op_idx| {
                        if (tags[@backingInt(op_idx)] == .wrap_errunion_payload) {
                            break :blk datas[@backingInt(op_idx)].ty_op.operand;
                        }
                    }
                    break :blk null;
                };
                if (known_ok_payload) |payload_ref| {
                    if (opt.air.typeOf(payload_ref, ip).toIntern() == opt.air.typeOfIndex(inst, ip).toIntern() and
                        try opt.canSafelyDropDeadBranches(body[bi + 1 ..], &.{try_else}))
                    {
                        opt.repl[@backingInt(inst)] = payload_ref;
                        opt.markDead(inst);
                        continue;
                    }
                }
                // Fold `try` / `try_cold` when operand is a known error (interned `.error_union`
                // with `.err_name`, or `wrap_errunion_err`): splice `try_else` directly and drop
                // the unreachable fallthrough tail when `canSafelyDropTails` preserves all
                // outer-block Air.Liveness branch-target invariants.
                const is_known_err: bool = blk: {
                    if (operand.toInterned()) |op_ip| {
                        if (op_ip != .undef and op_ip != .unreachable_value and !ip.isUndef(op_ip)) {
                            switch (ip.indexToKey(op_ip)) {
                                .error_union => |eu| break :blk (eu.val == .err_name),
                                else => {},
                            }
                        }
                    } else if (operand.toIndexAllowNone()) |op_idx| {
                        if (tags[@backingInt(op_idx)] == .wrap_errunion_err) {
                            break :blk true;
                        }
                    }
                    break :blk false;
                };
                if (is_known_err and try_else.len > 0 and
                    opt.isTerminatorOrNoReturn(try_else[try_else.len - 1]) and
                    try opt.canSafelyDropTails(try_else, body[bi + 1 ..]))
                {
                    try opt.recordFoldedBranch(inst, .try_else);
                    const saved_base = opt.active_tails_base;
                    opt.active_tails_base = opt.active_tails.items.len;
                    defer opt.active_tails_base = saved_base;
                    _ = try opt.forwardBody(try_else, known, last_store, field_known, field_last_store, agg_field_known, mem_loads, ranges);
                    return true;
                }
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                mem_loads.last_mem_store = null;
                const saved_base = opt.active_tails_base;
                opt.active_tails_base = opt.active_tails.items.len;
                defer opt.active_tails_base = saved_base;
                if (opt.isTrivialExitBody(try_else)) {
                    try opt.forwardTrivialBody(try_else);
                } else {
                    var else_known = try known.clone(opt.gpa);
                    defer else_known.deinit(opt.gpa);
                    var else_last: LastStoreMap = .empty;
                    defer else_last.deinit(opt.gpa);
                    var else_fknown = try field_known.clone(opt.gpa);
                    defer else_fknown.deinit(opt.gpa);
                    var else_flast: FieldLastStoreMap = .empty;
                    defer else_flast.deinit(opt.gpa);
                    var else_afknown = try agg_field_known.clone(opt.gpa);
                    defer else_afknown.deinit(opt.gpa);
                    var else_ml = try mem_loads.clone(opt.gpa);
                    defer else_ml.deinit(opt.gpa);
                    var else_ranges = try ranges.clone(opt.gpa);
                    defer else_ranges.deinit(opt.gpa);
                    _ = try opt.forwardBody(try_else, &else_known, &else_last, &else_fknown, &else_flast, &else_afknown, &else_ml, &else_ranges);
                }
                // Fallthrough after `try` keeps `known` / `field_known` intact (else_body never breaks out).
            },
            .try_ptr, .try_ptr_cold => {
                const try_ptr_else = opt.air.unwrapTryPtr(inst).else_body;
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                mem_loads.last_mem_store = null;
                const saved_base = opt.active_tails_base;
                opt.active_tails_base = opt.active_tails.items.len;
                defer opt.active_tails_base = saved_base;
                if (opt.isTrivialExitBody(try_ptr_else)) {
                    try opt.forwardTrivialBody(try_ptr_else);
                } else {
                    var else_known = try known.clone(opt.gpa);
                    defer else_known.deinit(opt.gpa);
                    var else_last: LastStoreMap = .empty;
                    defer else_last.deinit(opt.gpa);
                    var else_fknown = try field_known.clone(opt.gpa);
                    defer else_fknown.deinit(opt.gpa);
                    var else_flast: FieldLastStoreMap = .empty;
                    defer else_flast.deinit(opt.gpa);
                    var else_afknown = try agg_field_known.clone(opt.gpa);
                    defer else_afknown.deinit(opt.gpa);
                    var else_ml = try mem_loads.clone(opt.gpa);
                    defer else_ml.deinit(opt.gpa);
                    var else_ranges = try ranges.clone(opt.gpa);
                    defer else_ranges.deinit(opt.gpa);
                    _ = try opt.forwardBody(try_ptr_else, &else_known, &else_last, &else_fknown, &else_flast, &else_afknown, &else_ml, &else_ranges);
                }
            },
            .br => {
                const br = datas[@backingInt(inst)].br;
                try opt.recordBlockExit(br.block_inst, br.operand, known, field_known, ranges);
            },
            .ret, .ret_safe, .ret_load, .trap, .unreach => {
                mem_loads.last_mem_store = null;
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
            .agg_field_val => {
                if (try fold.tryFoldAlgebraic(opt, inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                    continue;
                }
                const ty_pl = datas[@backingInt(inst)].ty_pl;
                const extra = opt.air.extraData(Air.StructField, ty_pl.payload).data;
                if (extra.struct_operand.toIndexAllowNone()) |whole_idx| {
                    const agg_key: AggFieldKey = .{ .agg_field = .{ .val = whole_idx, .field = extra.field_index } };
                    if (agg_field_known.get(agg_key)) |prev_ref| {
                        if (opt.air.typeOf(prev_ref, ip).toIntern() == ty_pl.ty.toIntern()) {
                            opt.repl[@backingInt(inst)] = prev_ref;
                            opt.markDead(inst);
                            continue;
                        }
                    }
                    try agg_field_known.put(opt.gpa, agg_key, inst.toRef());
                }
            },
            .bit_cast, .int_cast => {
                if (try fold.tryFoldAlgebraic(opt, inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                    continue;
                }
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    const key: AggFieldKey = if (tag == .bit_cast)
                        .{ .bit_cast = .{ .operand = op_idx, .ty = ty_op.ty.toIntern() } }
                    else
                        .{ .int_cast = .{ .operand = op_idx, .ty = ty_op.ty.toIntern() } };
                    if (agg_field_known.get(key)) |prev_ref| {
                        opt.repl[@backingInt(inst)] = prev_ref;
                        opt.markDead(inst);
                        continue;
                    }
                    try agg_field_known.put(opt.gpa, key, inst.toRef());
                }
                if (opt.computeInstRange(inst)) |r| {
                    try opt.inst_ranges.put(opt.gpa, inst, r);
                }
            },
            .slice_ptr, .slice_len => {
                if (try fold.tryFoldAlgebraic(opt, inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                    continue;
                }
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |slice_idx| {
                    const agg_key: AggFieldKey = if (tag == .slice_ptr)
                        .{ .slice_ptr = slice_idx }
                    else
                        .{ .slice_len = slice_idx };
                    if (agg_field_known.get(agg_key)) |prev_ref| {
                        if (opt.air.typeOf(prev_ref, ip).toIntern() == ty_op.ty.toIntern()) {
                            opt.repl[@backingInt(inst)] = prev_ref;
                            opt.markDead(inst);
                            continue;
                        }
                    }
                    try agg_field_known.put(opt.gpa, agg_key, inst.toRef());
                    // `scanEscapesBody` exempts `.slice_len` of a `subword_slice_of` from
                    // escaping the underlying `.alloc`, expecting `tryFoldAlgebraic` to fold
                    // it away. If it remains live, keep `sp.alloc` (and its derived slice
                    // chain) alive so `eliminateWriteOnlyAllocs` cannot delete `slice_idx`.
                    if (tag == .slice_len) {
                        if (opt.subword_slice_of.get(slice_idx)) |sp| {
                            opt.remaining_loads[@backingInt(sp.alloc)] += 1;
                        }
                    }
                }
            },
            .ptr_elem_ptr => {
                if (try fold.tryFoldAlgebraic(opt, inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                    continue;
                }
                if (!opt.field_ptr_of.contains(inst) and !opt.subword_ptr_of.contains(inst)) {
                    const ty_pl = datas[@backingInt(inst)].ty_pl;
                    const extra = opt.air.extraData(Air.Bin, ty_pl.payload).data;
                    const key: AggFieldKey = .{ .ptr_elem_ptr = .{
                        .base = opt.resolve(extra.lhs),
                        .idx = opt.resolve(extra.rhs),
                        .ty = ty_pl.ty.toIntern(),
                    } };
                    if (agg_field_known.get(key)) |prev_ref| {
                        opt.repl[@backingInt(inst)] = prev_ref;
                        opt.markDead(inst);
                        continue;
                    }
                    try agg_field_known.put(opt.gpa, key, inst.toRef());
                }
            },
            .cmp_lt, .cmp_lte, .cmp_gt, .cmp_gte, .cmp_eq, .cmp_neq => {
                if (try fold.tryFoldAlgebraic(opt, inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                } else if (opt.tryFoldCmpWithRange(inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                }
            },
            else => {
                switch (tag) {
                    .slice_elem_val,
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
                    .add_safe,
                    .sub_safe,
                    .mul_safe,
                    .int_cast_safe,
                    .slice_elem_ptr,
                    => mem_loads.last_mem_store = null,
                    else => {},
                }
                // Algebraic identities on pure instructions.
                if (try fold.tryFoldAlgebraic(opt, inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                } else if (opt.computeInstRange(inst)) |r| {
                    if (r.min == r.max) {
                        const dst_ty = opt.air.typeOfIndex(inst, ip);
                        opt.repl[@backingInt(inst)] = try opt.pt.intRef(dst_ty, r.min);
                        opt.markDead(inst);
                    } else {
                        try opt.inst_ranges.put(opt.gpa, inst, r);
                    }
                }
            },
        }
    }
    return false;
}

fn getFoldedBranchBody(opt: *const DataflowCtx, inst: Air.Inst.Index, fb: FoldedBranch) []const Air.Inst.Index {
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
        .try_else => opt.air.unwrapTry(inst).else_body,
    };
}

/// Three-state summary of what `buildCompactedBody` emits for an AIR body,
/// preserving exact structural-induction parity across all post-Step-3 walkers:
///   - `.empty`: 0 live instructions emitted (`out.items.len == prev_len`); splicing
///     this sub-body leaves any preceding instruction's state (e.g. a `noreturn`
///     `.call`) intact.
///   - `.fallthrough`: >=1 live instructions emitted and the last one is NOT
///     `isTerminatorOrNoReturn`.
///   - `.terminated`: >=1 live instructions emitted and the last one satisfies
///     `isTerminatorOrNoReturn`, so splicing this sub-body truncates any following
///     unreachable tail instructions in the enclosing body.
const BodyTermState = enum {
    empty,
    fallthrough,
    terminated,
};

/// Collects every enclosing `.block`/`.loop`/`.loop_switch_br` branch target
/// reachable within `body`, mirroring `buildCompactedBody`'s exact flattening,
/// constant-branch folding, and terminator truncation semantics via `BodyTermState`.
fn collectBranchTargets(
    opt: *const DataflowCtx,
    body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!BodyTermState {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    var term_state: BodyTermState = .empty;
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and (opt.dead.isSet(raw) or opt.hoisted_set.isSet(raw))) {
            continue;
        }
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (tags[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            switch (try opt.collectBranchTargets(blk_body, out)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        const tag = tags[raw];
        if (opt.getFoldedBranch(inst, tag)) |fb| {
            switch (try opt.collectBranchTargets(opt.getFoldedBranchBody(inst, fb), out)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        switch (tag) {
            .br, .switch_dispatch => try addUnique(opt.gpa, out, datas[raw].br.block_inst),
            .repeat => try addUnique(opt.gpa, out, datas[raw].repeat.loop_inst),
            .block, .loop => _ = try opt.collectBranchTargets(opt.air.unwrapBlock(inst).body, out),
            .dbg_inline_block => _ = try opt.collectBranchTargets(opt.air.unwrapDbgBlock(inst).body, out),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                _ = try opt.collectBranchTargets(cb.then_body, out);
                _ = try opt.collectBranchTargets(cb.else_body, out);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| _ = try opt.collectBranchTargets(case.body, out);
                const eb = it.elseBody();
                if (eb.len > 0) _ = try opt.collectBranchTargets(eb, out);
            },
            .@"try", .try_cold => _ = try opt.collectBranchTargets(opt.air.unwrapTry(inst).else_body, out),
            .try_ptr, .try_ptr_cold => _ = try opt.collectBranchTargets(opt.air.unwrapTryPtr(inst).else_body, out),
            else => {},
        }
        switch (opt.classifyTerminator(inst)) {
            .hard => return .terminated,
            .soft_noreturn => term_state = .terminated,
            .none => term_state = .fallthrough,
        }
    }
    return term_state;
}

fn containsInst(slice: []const Air.Inst.Index, target: Air.Inst.Index) bool {
    for (slice) |item| {
        if (item == target) return true;
    }
    return false;
}

fn deadBranchHasUncoveredOuterTarget(
    opt: *const DataflowCtx,
    body: []const Air.Inst.Index,
    local_scopes: *std.ArrayListUnmanaged(Air.Inst.Index),
    taken_targets: []const Air.Inst.Index,
) Allocator.Error!bool {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and (opt.dead.isSet(raw) or opt.hoisted_set.isSet(raw))) {
            continue;
        }
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (tags[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            if (try opt.deadBranchHasUncoveredOuterTarget(blk_body, local_scopes, taken_targets)) return true;
            continue;
        }
        if (opt.getFoldedBranch(inst, tags[raw])) |fb| {
            if (try opt.deadBranchHasUncoveredOuterTarget(opt.getFoldedBranchBody(inst, fb), local_scopes, taken_targets)) return true;
            continue;
        }
        switch (tags[raw]) {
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
fn tryFlattenEarlyExitBlock(
    opt: *DataflowCtx,
    blk_inst: Air.Inst.Index,
    blk_body: []const Air.Inst.Index,
    tail_body: []const Air.Inst.Index,
) Allocator.Error!bool {
    if (blk_body.len == 0) return false;
    const tags = opt.air.instructions.items(.tag);
    const last = blk_body[blk_body.len - 1];
    if (tags[@backingInt(last)] != .cond_br) return false;
    if (opt.folded_branches.contains(last)) return false;
    const cb = opt.air.unwrapCondBr(last);
    if (cb.condition != .bool_true and cb.condition != .bool_false) return false;
    const take_then = (cb.condition == .bool_true);
    const taken_body = if (take_then) cb.then_body else cb.else_body;
    const dead_body = if (take_then) cb.else_body else cb.then_body;
    if (taken_body.len == 0) return false;
    const blk_raw = @backingInt(blk_inst);
    const blk_has_br = blk_raw >= opt.br_target_count.len or opt.br_target_count[blk_raw] > 0;
    if (blk_has_br and opt.hasBrTargeting(blk_body[0 .. blk_body.len - 1], blk_inst)) return false;
    if (blk_has_br and opt.hasBrTargeting(taken_body, blk_inst)) return false;

    var taken_targets: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer taken_targets.deinit(opt.gpa);
    _ = try opt.collectBranchTargets(taken_body, &taken_targets);
    // Allowing `blk_inst` itself in `taken_targets` lets us drop `br(blk_inst)` from `dead_body`
    // because we are simultaneously flattening `blk_inst` away!
    try taken_targets.append(opt.gpa, blk_inst);

    var local_scopes: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer local_scopes.deinit(opt.gpa);
    if (try opt.deadBranchHasUncoveredOuterTarget(dead_body, &local_scopes, taken_targets.items)) {
        return false;
    }
    if (tail_body.len > 0 and try opt.deadBranchHasUncoveredOuterTarget(tail_body, &local_scopes, taken_targets.items)) {
        return false;
    }
    for (opt.active_tails.items[opt.active_tails_base..]) |at| {
        if (at.len > 0 and try opt.deadBranchHasUncoveredOuterTarget(at, &local_scopes, taken_targets.items)) {
            return false;
        }
    }

    try opt.recordFoldedBranch(last, if (take_then) .cond_then else .cond_else);
    opt.flattened_blocks.set(@backingInt(blk_inst));
    return true;
}

fn canSafelyDropTails(
    opt: *const DataflowCtx,
    taken_body: []const Air.Inst.Index,
    tail_body: []const Air.Inst.Index,
) Allocator.Error!bool {
    const extra_tails = opt.active_tails.items[opt.active_tails_base..];
    if (tail_body.len == 0 and extra_tails.len == 0) return true;

    var taken_targets: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer taken_targets.deinit(opt.gpa);
    _ = try opt.collectBranchTargets(taken_body, &taken_targets);

    var local_scopes: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer local_scopes.deinit(opt.gpa);
    if (tail_body.len > 0 and try opt.deadBranchHasUncoveredOuterTarget(tail_body, &local_scopes, taken_targets.items)) {
        return false;
    }
    for (extra_tails) |at| {
        if (at.len > 0 and try opt.deadBranchHasUncoveredOuterTarget(at, &local_scopes, taken_targets.items)) {
            return false;
        }
    }
    return true;
}

fn isPureUnreachBody(opt: *const DataflowCtx, body: []const Air.Inst.Index) bool {
    if (body.len == 0) return false;
    const tags = opt.air.instructions.items(.tag);
    for (body[0 .. body.len - 1]) |inst| {
        if (opt.dead.isSet(@backingInt(inst))) continue;
        switch (tags[@backingInt(inst)]) {
            .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {},
            else => return false,
        }
    }
    return tags[@backingInt(body[body.len - 1])] == .unreach;
}

fn canSafelyDropDeadBranches(
    opt: *const DataflowCtx,
    taken_body: []const Air.Inst.Index,
    dead_bodies: []const []const Air.Inst.Index,
) Allocator.Error!bool {
    var taken_targets: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer taken_targets.deinit(opt.gpa);
    _ = try opt.collectBranchTargets(taken_body, &taken_targets);

    var local_scopes: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer local_scopes.deinit(opt.gpa);

    for (dead_bodies) |db| {
        if (try opt.deadBranchHasUncoveredOuterTarget(db, &local_scopes, taken_targets.items)) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Step 4: Write-only `.alloc` elimination
// ============================================================================

/// Counts live operand uses across `body`, mirroring `buildCompactedBody`'s exact
/// flattening, constant-branch folding, and terminator truncation semantics via
/// `BodyTermState` so spliced empty bodies preserve prior state and terminating
/// sub-bodies stop before entering unreachable, unrewritten dead tails.
fn countLiveUsesBody(opt: *const DataflowCtx, body: []const Air.Inst.Index, use_counts: []u32) BodyTermState {
    const tags = opt.air.instructions.items(.tag);
    var term_state: BodyTermState = .empty;
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) continue;
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (tags[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            switch (opt.countLiveUsesBody(blk_body, use_counts)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        if (opt.getFoldedBranch(inst, tags[raw])) |fb| {
            switch (opt.countLiveUsesBody(opt.getFoldedBranchBody(inst, fb), use_counts)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        var ctx: struct { counts: []u32 } = .{ .counts = use_counts };
        const count_cb = struct {
            fn cb(c: *@TypeOf(ctx), ref_ptr: *Air.Inst.Ref) void {
                if (ref_ptr.*.toIndexAllowNone()) |idx| {
                    if (@backingInt(idx) < c.counts.len) {
                        c.counts[@backingInt(idx)] += 1;
                    }
                }
            }
        }.cb;
        // Count operands of synthesized instructions emitted before `inst` by
        // `buildCompactedBody` (e.g. `pending_subword_loads` shifts/casts referencing
        // `src_val`), so `eliminateDeadLocalLoadsBody` never deletes values still live
        // only in `prepend_before`.
        if (opt.prepend_before.get(inst)) |prep_list| {
            for (prep_list.items) |prep| {
                air_walk.forEachOperandAir(opt.pt.zcu, opt.air, prep, &ctx, count_cb);
            }
        }
        air_walk.forEachOperandAir(opt.pt.zcu, opt.air, inst, &ctx, count_cb);
        switch (tags[raw]) {
            .block, .loop => _ = opt.countLiveUsesBody(opt.air.unwrapBlock(inst).body, use_counts),
            .dbg_inline_block => _ = opt.countLiveUsesBody(opt.air.unwrapDbgBlock(inst).body, use_counts),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                _ = opt.countLiveUsesBody(cb.then_body, use_counts);
                _ = opt.countLiveUsesBody(cb.else_body, use_counts);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| _ = opt.countLiveUsesBody(case.body, use_counts);
                const eb = it.elseBody();
                if (eb.len > 0) _ = opt.countLiveUsesBody(eb, use_counts);
            },
            .@"try", .try_cold => _ = opt.countLiveUsesBody(opt.air.unwrapTry(inst).else_body, use_counts),
            .try_ptr, .try_ptr_cold => _ = opt.countLiveUsesBody(opt.air.unwrapTryPtr(inst).else_body, use_counts),
            else => {},
        }
        switch (opt.classifyTerminator(inst)) {
            .hard => return .terminated,
            .soft_noreturn => term_state = .terminated,
            .none => term_state = .fallthrough,
        }
    }
    return term_state;
}

/// Eliminates unused non-volatile loads of promotable local allocs in live code.
/// Stops at terminating flattened blocks, folded branches, and hard terminators
/// (matching `buildCompactedBody` via `BodyTermState`) so unreachable dead tails
/// never decrement `remaining_loads` or touch unrewritten operands.
fn eliminateDeadLocalLoadsBody(opt: *DataflowCtx, body: []const Air.Inst.Index, use_counts: []const u32) BodyTermState {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    var term_state: BodyTermState = .empty;
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) continue;
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (tags[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            switch (opt.eliminateDeadLocalLoadsBody(blk_body, use_counts)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        if (opt.getFoldedBranch(inst, tags[raw])) |fb| {
            switch (opt.eliminateDeadLocalLoadsBody(opt.getFoldedBranchBody(inst, fb), use_counts)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        switch (tags[raw]) {
            .aggregate_init => {
                if (use_counts[raw] == 0) opt.markDead(inst);
            },
            .load => {
                if (use_counts[raw] == 0) {
                    const op_ref = datas[raw].ty_op.operand;
                    if (op_ref.toIndexAllowNone()) |op_idx| {
                        const base_alloc: ?Air.Inst.Index = blk: {
                            if (opt.promotable.isSet(@backingInt(op_idx))) break :blk op_idx;
                            if (opt.const_alias_of.get(op_idx)) |a| {
                                if (opt.promotable.isSet(@backingInt(a))) break :blk a;
                            }
                            if (opt.slice_len_ptr_of.get(op_idx)) |a| {
                                if (opt.promotable.isSet(@backingInt(a))) break :blk a;
                            }
                            if (opt.slice_ptr_ptr_of.get(op_idx)) |a| {
                                if (opt.promotable.isSet(@backingInt(a))) break :blk a;
                            }
                            if (opt.field_slice_len_ptr_of.get(op_idx)) |fk| {
                                if (opt.field_promotable.isSet(@backingInt(fk.base))) break :blk fk.base;
                            }
                            if (opt.field_slice_ptr_ptr_of.get(op_idx)) |fk| {
                                if (opt.field_promotable.isSet(@backingInt(fk.base))) break :blk fk.base;
                            }
                            if (opt.resolveTrackedField(op_ref)) |tf| {
                                if (tf.is_local_alloc) break :blk tf.key.base;
                            }
                            break :blk null;
                        };
                        if (base_alloc) |alloc_idx| {
                            opt.markDead(inst);
                            if (opt.remaining_loads[@backingInt(alloc_idx)] > 0) {
                                opt.remaining_loads[@backingInt(alloc_idx)] -= 1;
                            }
                        }
                    }
                }
            },
            .block, .loop => _ = opt.eliminateDeadLocalLoadsBody(opt.air.unwrapBlock(inst).body, use_counts),
            .dbg_inline_block => _ = opt.eliminateDeadLocalLoadsBody(opt.air.unwrapDbgBlock(inst).body, use_counts),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                _ = opt.eliminateDeadLocalLoadsBody(cb.then_body, use_counts);
                _ = opt.eliminateDeadLocalLoadsBody(cb.else_body, use_counts);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| _ = opt.eliminateDeadLocalLoadsBody(case.body, use_counts);
                const eb = it.elseBody();
                if (eb.len > 0) _ = opt.eliminateDeadLocalLoadsBody(eb, use_counts);
            },
            .@"try", .try_cold => _ = opt.eliminateDeadLocalLoadsBody(opt.air.unwrapTry(inst).else_body, use_counts),
            .try_ptr, .try_ptr_cold => _ = opt.eliminateDeadLocalLoadsBody(opt.air.unwrapTryPtr(inst).else_body, use_counts),
            else => {},
        }
        if (raw >= opt.dead.bit_length or !opt.dead.isSet(raw)) {
            switch (opt.classifyTerminator(inst)) {
                .hard => return .terminated,
                .soft_noreturn => term_state = .terminated,
                .none => term_state = .fallthrough,
            }
        }
    }
    return term_state;
}

/// Returns `true` iff Step 4 dead-load / dead-`aggregate_init` elimination has any
/// potential candidate, avoiding two full AIR tree walks on functions with no
/// promotable local allocs and no live `aggregate_init` instructions.
fn hasDeadLoadCandidates(opt: *const DataflowCtx) bool {
    if (opt.promotable.findFirstSet() != null or opt.field_promotable.findFirstSet() != null) {
        return true;
    }
    const tags = opt.air.instructions.items(.tag);
    for (tags, 0..) |tag, i| {
        if (tag == .aggregate_init and (i >= opt.dead.bit_length or !opt.dead.isSet(i))) {
            return true;
        }
    }
    return false;
}

/// Returns `true` iff at least one `promotable` or `field_promotable` `.alloc` has
/// zero remaining live loads, skipping the `eliminateWriteOnlyAllocs` walk otherwise.
fn hasAnyWriteOnlyAlloc(opt: *const DataflowCtx) bool {
    var it = opt.promotable.iterator(.{});
    while (it.next()) |i| {
        if (i < opt.remaining_loads.len and opt.remaining_loads[i] == 0) return true;
    }
    var fit = opt.field_promotable.iterator(.{});
    while (fit.next()) |i| {
        if (i < opt.remaining_loads.len and opt.remaining_loads[i] == 0) return true;
    }
    return false;
}

fn eliminateDeadLocalLoads(opt: *DataflowCtx) Allocator.Error!void {
    const inst_count = opt.air.instructions.len;
    if (inst_count == 0) return;

    const use_counts = try opt.gpa.alloc(u32, inst_count);
    defer opt.gpa.free(use_counts);
    @memset(use_counts, 0);

    _ = opt.countLiveUsesBody(opt.air.getMainBody(), use_counts);
    _ = opt.eliminateDeadLocalLoadsBody(opt.air.getMainBody(), use_counts);
}

fn isWriteOnlyAlloc(opt: *const DataflowCtx, alloc_idx: Air.Inst.Index) bool {
    const raw = @backingInt(alloc_idx);
    if (raw >= opt.remaining_loads.len) return false;
    return (opt.promotable.isSet(raw) or opt.field_promotable.isSet(raw)) and
        opt.remaining_loads[raw] == 0;
}

/// Eliminates promotable `.alloc`s (and all of their stores and derived address ops)
/// whose `remaining_loads` count dropped to zero. Follows `buildCompactedBody`'s
/// flattening, constant-branch folding, and terminator rules via `BodyTermState`.
fn eliminateWriteOnlyAllocs(opt: *DataflowCtx, body: []const Air.Inst.Index, eliminated_any: *bool) BodyTermState {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    var term_state: BodyTermState = .empty;

    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) continue;
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (tags[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            switch (opt.eliminateWriteOnlyAllocs(blk_body, eliminated_any)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        if (opt.getFoldedBranch(inst, tags[raw])) |fb| {
            switch (opt.eliminateWriteOnlyAllocs(opt.getFoldedBranchBody(inst, fb), eliminated_any)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        switch (tags[raw]) {
            .alloc => {
                if (opt.isWriteOnlyAlloc(inst)) {
                    opt.markDead(inst);
                    eliminated_any.* = true;
                }
            },
            .store, .store_safe => {
                const lhs = datas[raw].bin_op.lhs;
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
                } else if (opt.subword_ptr_of.get(inst)) |sp| {
                    if (opt.isWriteOnlyAlloc(sp.alloc)) {
                        opt.markDead(inst);
                    }
                }
            },
            .ptr_add => {
                if (opt.subword_ptr_of.get(inst)) |sp| {
                    if (opt.isWriteOnlyAlloc(sp.alloc)) {
                        opt.markDead(inst);
                    }
                } else if (opt.subword_slice_of.get(inst)) |sp| {
                    if (opt.isWriteOnlyAlloc(sp.alloc)) {
                        opt.markDead(inst);
                    }
                }
            },
            .slice_ptr, .slice_elem_ptr, .bit_cast => {
                if (opt.subword_ptr_of.get(inst)) |sp| {
                    if (opt.isWriteOnlyAlloc(sp.alloc)) {
                        opt.markDead(inst);
                    }
                }
            },
            .slice, .array_to_slice => {
                if (opt.subword_slice_of.get(inst)) |sp| {
                    if (opt.isWriteOnlyAlloc(sp.alloc)) {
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
                } else if (opt.subword_ptr_of.get(inst)) |sp| {
                    if (opt.isWriteOnlyAlloc(sp.alloc)) {
                        opt.markDead(inst);
                    }
                }
            },
            .ptr_slice_len_ptr => {
                if (opt.slice_len_ptr_of.get(inst)) |alloc_idx| {
                    if (opt.isWriteOnlyAlloc(alloc_idx)) {
                        opt.markDead(inst);
                    }
                } else if (opt.field_slice_len_ptr_of.get(inst)) |fk| {
                    if (opt.isWriteOnlyAlloc(fk.base)) {
                        opt.markDead(inst);
                    }
                }
            },
            .ptr_slice_ptr_ptr => {
                if (opt.slice_ptr_ptr_of.get(inst)) |alloc_idx| {
                    if (opt.isWriteOnlyAlloc(alloc_idx)) {
                        opt.markDead(inst);
                    }
                } else if (opt.field_slice_ptr_ptr_of.get(inst)) |fk| {
                    if (opt.isWriteOnlyAlloc(fk.base)) {
                        opt.markDead(inst);
                    }
                }
            },
            .block, .loop => _ = opt.eliminateWriteOnlyAllocs(opt.air.unwrapBlock(inst).body, eliminated_any),
            .dbg_inline_block => _ = opt.eliminateWriteOnlyAllocs(opt.air.unwrapDbgBlock(inst).body, eliminated_any),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                _ = opt.eliminateWriteOnlyAllocs(cb.then_body, eliminated_any);
                _ = opt.eliminateWriteOnlyAllocs(cb.else_body, eliminated_any);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| _ = opt.eliminateWriteOnlyAllocs(case.body, eliminated_any);
                const eb = it.elseBody();
                if (eb.len > 0) _ = opt.eliminateWriteOnlyAllocs(eb, eliminated_any);
            },
            .@"try", .try_cold => _ = opt.eliminateWriteOnlyAllocs(opt.air.unwrapTry(inst).else_body, eliminated_any),
            .try_ptr, .try_ptr_cold => _ = opt.eliminateWriteOnlyAllocs(opt.air.unwrapTryPtr(inst).else_body, eliminated_any),
            else => {},
        }
        if (raw >= opt.dead.bit_length or !opt.dead.isSet(raw)) {
            switch (opt.classifyTerminator(inst)) {
                .hard => return .terminated,
                .soft_noreturn => term_state = .terminated,
                .none => term_state = .fallthrough,
            }
        }
    }
    return term_state;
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

/// Scans live instructions for uses of candidate slice `.load`s, counting element
/// accesses (`slice_elem_val`/`slice_elem_ptr`) and disqualifying any slice load
/// with non-element uses. Mirrors `buildCompactedBody`'s flattening, constant-branch
/// folding, and termination rules via `BodyTermState` so dead tails cannot skew eligibility.
fn scanSliceLoadUsesBody(
    opt: *DataflowCtx,
    body: []const Air.Inst.Index,
    ctx: *SliceLoadUseCtx,
) BodyTermState {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    var term_state: BodyTermState = .empty;

    for (body) |inst| {
        const inst_raw = @backingInt(inst);
        if (inst_raw < opt.dead.bit_length and opt.dead.isSet(inst_raw)) continue;
        if (inst_raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(inst_raw)) {
            const blk_body = if (tags[inst_raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            switch (opt.scanSliceLoadUsesBody(blk_body, ctx)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        const tag = tags[inst_raw];
        if (opt.getFoldedBranch(inst, tag)) |fb| {
            switch (opt.scanSliceLoadUsesBody(opt.getFoldedBranchBody(inst, fb), ctx)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        // Any slice referenced inside `prepend_before` (e.g. `pending_small_memcpys`
        // emitting `.slice_ptr(src_slice)`) is a non-element use that disqualifies
        // rewriting `load([]T)` into `load([*]T)`.
        if (opt.prepend_before.get(inst)) |prep_list| {
            for (prep_list.items) |prep| {
                air_walk.forEachOperandAir(opt.pt.zcu, opt.air, prep, ctx, markSliceLoadIneligibleCb);
            }
        }
        switch (tag) {
            .slice_elem_val => {
                const bin = datas[inst_raw].bin_op;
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
                const payload = datas[inst_raw].ty_pl.payload;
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
            .block, .loop => _ = opt.scanSliceLoadUsesBody(opt.air.unwrapBlock(inst).body, ctx),
            .dbg_inline_block => _ = opt.scanSliceLoadUsesBody(opt.air.unwrapDbgBlock(inst).body, ctx),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                var cond = cb.condition;
                markSliceLoadIneligibleCb(ctx, &cond);
                _ = opt.scanSliceLoadUsesBody(cb.then_body, ctx);
                _ = opt.scanSliceLoadUsesBody(cb.else_body, ctx);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var operand = sw.operand;
                markSliceLoadIneligibleCb(ctx, &operand);
                var it = sw.iterateCases();
                while (it.next()) |case| _ = opt.scanSliceLoadUsesBody(case.body, ctx);
                const eb = it.elseBody();
                if (eb.len > 0) _ = opt.scanSliceLoadUsesBody(eb, ctx);
            },
            .@"try", .try_cold => {
                const tr = opt.air.unwrapTry(inst);
                var eu = tr.error_union;
                markSliceLoadIneligibleCb(ctx, &eu);
                _ = opt.scanSliceLoadUsesBody(tr.else_body, ctx);
            },
            .try_ptr, .try_ptr_cold => {
                const tr = opt.air.unwrapTryPtr(inst);
                var eup = tr.error_union_ptr;
                markSliceLoadIneligibleCb(ctx, &eup);
                _ = opt.scanSliceLoadUsesBody(tr.else_body, ctx);
            },
            else => {
                air_walk.forEachOperandAir(opt.pt.zcu, opt.air, inst, ctx, markSliceLoadIneligibleCb);
            },
        }
        switch (opt.classifyTerminator(inst)) {
            .hard => return .terminated,
            .soft_noreturn => term_state = .terminated,
            .none => term_state = .fallthrough,
        }
    }
    return term_state;
}

/// Rewrites live `slice_elem_val`/`slice_elem_ptr` users of lowered slice loads
/// to `ptr_elem_val`/`ptr_elem_ptr`, following `buildCompactedBody`'s exact
/// flattening, folding, and terminator truncation rules via `BodyTermState`.
fn rewriteSliceLoadUsersBody(
    opt: *DataflowCtx,
    body: []const Air.Inst.Index,
    lowered: *const std.DynamicBitSetUnmanaged,
) BodyTermState {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    var term_state: BodyTermState = .empty;

    for (body) |inst| {
        const inst_raw = @backingInt(inst);
        if (inst_raw < opt.dead.bit_length and opt.dead.isSet(inst_raw)) continue;
        if (inst_raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(inst_raw)) {
            const blk_body = if (tags[inst_raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            switch (opt.rewriteSliceLoadUsersBody(blk_body, lowered)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        if (opt.getFoldedBranch(inst, tags[inst_raw])) |fb| {
            switch (opt.rewriteSliceLoadUsersBody(opt.getFoldedBranchBody(inst, fb), lowered)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        switch (tags[inst_raw]) {
            .slice_elem_val => {
                const bin = datas[inst_raw].bin_op;
                if (bin.lhs.toIndexAllowNone()) |lhs_idx| {
                    const raw = @backingInt(lhs_idx);
                    if (raw < lowered.bit_length and lowered.isSet(raw)) {
                        tags[inst_raw] = .ptr_elem_val;
                    }
                }
            },
            .slice_elem_ptr => {
                const payload = datas[inst_raw].ty_pl.payload;
                const bin = opt.air.extraData(Air.Bin, payload).data;
                if (bin.lhs.toIndexAllowNone()) |lhs_idx| {
                    const raw = @backingInt(lhs_idx);
                    if (raw < lowered.bit_length and lowered.isSet(raw)) {
                        tags[inst_raw] = .ptr_elem_ptr;
                    }
                }
            },
            .block, .loop => _ = opt.rewriteSliceLoadUsersBody(opt.air.unwrapBlock(inst).body, lowered),
            .dbg_inline_block => _ = opt.rewriteSliceLoadUsersBody(opt.air.unwrapDbgBlock(inst).body, lowered),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                _ = opt.rewriteSliceLoadUsersBody(cb.then_body, lowered);
                _ = opt.rewriteSliceLoadUsersBody(cb.else_body, lowered);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| _ = opt.rewriteSliceLoadUsersBody(case.body, lowered);
                const eb = it.elseBody();
                if (eb.len > 0) _ = opt.rewriteSliceLoadUsersBody(eb, lowered);
            },
            .@"try", .try_cold => _ = opt.rewriteSliceLoadUsersBody(opt.air.unwrapTry(inst).else_body, lowered),
            .try_ptr, .try_ptr_cold => _ = opt.rewriteSliceLoadUsersBody(opt.air.unwrapTryPtr(inst).else_body, lowered),
            else => {},
        }
        switch (opt.classifyTerminator(inst)) {
            .hard => return .terminated,
            .soft_noreturn => term_state = .terminated,
            .none => term_state = .fallthrough,
        }
    }
    return term_state;
}

fn lowerSliceLoads(opt: *DataflowCtx) Allocator.Error!void {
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
        const elem_ty = ty_op.ty.childType(zcu);
        switch (ip.indexToKey(elem_ty.toIntern())) {
            .struct_type => {
                const st = ip.loadStructType(elem_ty.toIntern());
                if (st.layout != .@"packed" and !st.want_layout) continue;
            },
            .union_type => {
                const un = ip.loadUnionType(elem_ty.toIntern());
                if (un.layout != .@"packed" and !un.want_layout) continue;
            },
            .enum_type => {
                if (!ip.loadEnumType(elem_ty.toIntern()).want_layout) continue;
            },
            else => {},
        }
        if (!elem_ty.hasRuntimeBits(zcu)) continue;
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
    _ = opt.scanSliceLoadUsesBody(opt.air.getMainBody(), &ctx);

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
        _ = opt.rewriteSliceLoadUsersBody(opt.air.getMainBody(), &lowered);
        opt.markStructuralChange();
    }
}

fn appendPrependBefore(opt: *DataflowCtx, anchor: Air.Inst.Index, inst: Air.Inst.Index) Allocator.Error!void {
    const gop = try opt.prepend_before.getOrPut(opt.gpa, anchor);
    if (!gop.found_existing) gop.value_ptr.* = .empty;
    try gop.value_ptr.append(opt.gpa, inst);
}

fn emitInstBefore(opt: *DataflowCtx, anchor: Air.Inst.Index, inst_val: Air.Inst) Allocator.Error!Air.Inst.Index {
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

/// Scans live instructions for uses of candidate 128-bit right shifts and collects
/// live `trunc` consumers for fusion. Mirrors `buildCompactedBody`'s flattening,
/// constant-branch folding, and terminator truncation semantics via `BodyTermState`.
fn scanU128UsesBody(
    opt: *const DataflowCtx,
    body: []const Air.Inst.Index,
    ctx: *U128UseCtx,
    live_truncs: *std.ArrayListUnmanaged(Air.Inst.Index),
    shr_candidates: *const std.DynamicBitSetUnmanaged,
) Allocator.Error!BodyTermState {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    var term_state: BodyTermState = .empty;
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) continue;
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (tags[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            switch (try opt.scanU128UsesBody(blk_body, ctx, live_truncs, shr_candidates)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        const tag = tags[raw];
        if (opt.getFoldedBranch(inst, tag)) |fb| {
            switch (try opt.scanU128UsesBody(opt.getFoldedBranchBody(inst, fb), ctx, live_truncs, shr_candidates)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }

        if (tag == .trunc) {
            if (datas[raw].ty_op.operand.toIndexAllowNone()) |op_idx| {
                const op_raw = @backingInt(op_idx);
                if (op_raw < shr_candidates.bit_length and shr_candidates.isSet(op_raw)) {
                    try live_truncs.append(opt.gpa, inst);
                }
            }
        }

        if (opt.prepend_before.get(inst)) |prep_list| {
            for (prep_list.items) |prep| {
                air_walk.forEachOperandAir(opt.pt.zcu, opt.air, prep, ctx, countU128UseCb);
            }
        }
        air_walk.forEachOperandAir(opt.pt.zcu, opt.air, inst, ctx, countU128UseCb);

        switch (tag) {
            .block, .loop => _ = try opt.scanU128UsesBody(opt.air.unwrapBlock(inst).body, ctx, live_truncs, shr_candidates),
            .dbg_inline_block => _ = try opt.scanU128UsesBody(opt.air.unwrapDbgBlock(inst).body, ctx, live_truncs, shr_candidates),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                _ = try opt.scanU128UsesBody(cb.then_body, ctx, live_truncs, shr_candidates);
                _ = try opt.scanU128UsesBody(cb.else_body, ctx, live_truncs, shr_candidates);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| _ = try opt.scanU128UsesBody(case.body, ctx, live_truncs, shr_candidates);
                const eb = it.elseBody();
                if (eb.len > 0) _ = try opt.scanU128UsesBody(eb, ctx, live_truncs, shr_candidates);
            },
            .@"try", .try_cold => _ = try opt.scanU128UsesBody(opt.air.unwrapTry(inst).else_body, ctx, live_truncs, shr_candidates),
            .try_ptr, .try_ptr_cold => _ = try opt.scanU128UsesBody(opt.air.unwrapTryPtr(inst).else_body, ctx, live_truncs, shr_candidates),
            else => {},
        }
        switch (opt.classifyTerminator(inst)) {
            .hard => return .terminated,
            .soft_noreturn => term_state = .terminated,
            .none => term_state = .fallthrough,
        }
    }
    return term_state;
}

fn lowerU128Ops(opt: *DataflowCtx) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    opt.air.instructions = opt.air_instructions.slice();
    const inst_count = opt.air.instructions.len;
    if (inst_count == 0) return;

    var shr_candidates = try std.DynamicBitSetUnmanaged.initEmpty(opt.gpa, inst_count);
    defer shr_candidates.deinit(opt.gpa);

    var zext_u128_candidates: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer zext_u128_candidates.deinit(opt.gpa);

    var any_shr = false;

    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    const is_x86_64 = (zcu.getTarget().cpu.arch == .x86_64);

    for (tags, 0..) |tag, i| {
        if (i < opt.dead.bit_length and opt.dead.isSet(i)) continue;
        if (tag == .shr) {
            const bin = datas[i].bin_op;
            if (bin.lhs.toInterned() != null) continue;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            if (lhs_ty.zigTypeTag(zcu) != .int) continue;
            const lhs_info = lhs_ty.intInfo(zcu);
            if (lhs_info.bits != 128) continue;
            const shift_amt = fold.getConstU64(zcu, bin.rhs) orelse continue;
            // On x86_64, `u128 >> 64` is lowered directly in register pairs by CodeGen.zig
            // without spilling through `[2]u64` stack temporaries.
            if (is_x86_64 and lhs_info.signedness == .unsigned and shift_amt == 64) continue;
            if (shift_amt >= 64 and shift_amt < 128) {
                shr_candidates.set(i);
                any_shr = true;
            }
        } else if (tag == .int_cast and !is_x86_64) {
            const ty_op = datas[i].ty_op;
            if (ty_op.operand.toInterned() != null) continue;
            if (ty_op.ty.zigTypeTag(zcu) != .int) continue;
            const dst_info = ty_op.ty.intInfo(zcu);
            if (dst_info.bits != 128 or dst_info.signedness != .unsigned) continue;
            const src_ty = opt.air.typeOf(ty_op.operand, ip);
            if (src_ty.toIntern() == .u64_type) {
                try zext_u128_candidates.append(opt.gpa, @fromBackingInt(@as(u32, @intCast(i))));
            }
        }
    }

    if (!any_shr and zext_u128_candidates.items.len == 0) return;

    const endian = zcu.getTarget().cpu.arch.endian();
    const hi_idx: u64 = if (endian == .little) 1 else 0;
    const hi_idx_ref = try opt.pt.intRef(Type.usize, hi_idx);
    const u64_arr_ty = try opt.pt.arrayType(.{ .len = 2, .child = .u64_type });
    const zero_u64_ref = try opt.pt.intRef(Type.u64, 0);

    var any_changed = false;

    // Case 0: Lower `int_cast(u128, x: u64)` to `bit_cast(u128, aggregate_init([2]u64, .{ x, 0 }))`,
    // avoiding slow x86_64 `stosq` + `rep stosq` zero-extension microcode stalls (e.g. in `Wyhash.mum`).
    for (zext_u128_candidates.items) |cast_inst| {
        opt.air.instructions = opt.air_instructions.slice();
        const cast_raw = @backingInt(cast_inst);
        if (cast_raw < opt.dead.bit_length and opt.dead.isSet(cast_raw)) continue;
        const ty_op = opt.air.instructions.items(.data)[cast_raw].ty_op;
        const lo_ref = ty_op.operand;
        const dst_ty = ty_op.ty;

        const extra_payload: u32 = @intCast(opt.air.extra.items.len);
        if (endian == .little) {
            try opt.air.extra.appendSlice(opt.gpa, &.{ @backingInt(lo_ref), @backingInt(zero_u64_ref) });
        } else {
            try opt.air.extra.appendSlice(opt.gpa, &.{ @backingInt(zero_u64_ref), @backingInt(lo_ref) });
        }
        const agg_inst = try opt.emitInstBefore(cast_inst, .{
            .tag = .aggregate_init,
            .data = .{ .ty_pl = .{ .ty = u64_arr_ty, .payload = extra_payload } },
        });
        opt.air.instructions.items(.tag)[cast_raw] = .bit_cast;
        opt.air.instructions.items(.data)[cast_raw] = .{
            .ty_op = .{ .ty = dst_ty, .operand = agg_inst.toRef() },
        };
        any_changed = true;
    }

    if (any_shr) {
        const use_counts = try opt.gpa.alloc(u32, inst_count);
        defer opt.gpa.free(use_counts);
        @memset(use_counts, 0);

        var live_truncs: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer live_truncs.deinit(opt.gpa);

        var ctx: U128UseCtx = .{ .use_counts = use_counts };
        _ = try opt.scanU128UsesBody(opt.air.getMainBody(), &ctx, &live_truncs, &shr_candidates);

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
            const shift_amt = fold.getConstU64(zcu, shr_bin.rhs) orelse continue;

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
            const shift_amt = fold.getConstU64(zcu, shr_bin.rhs) orelse continue;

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
        opt.markStructuralChange();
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
        .int_cast,
        .not,
        .add,
        .add_optimized,
        .sub,
        .sub_optimized,
        .mul,
        .mul_optimized,
        .add_wrap,
        .sub_wrap,
        .mul_wrap,
        .shl,
        .shr,
        .ptr_add,
        .ptr_sub,
        .bit_and,
        .bit_or,
        .xor,
        .slice,
        => true,
        else => false,
    };
}

/// Marks every live instruction defined inside a loop's reachable body (excluding
/// dead/hoisted instructions, dead branch arms, and unreachable dead tails after
/// terminating flattened blocks / folded branches). Returns `BodyTermState` to
/// match `buildCompactedBody`'s exact empty/fallthrough/terminated semantics.
fn markDefinedInLoop(opt: *const DataflowCtx, body: []const Air.Inst.Index, defined: *std.DynamicBitSetUnmanaged) BodyTermState {
    const tags = opt.air.instructions.items(.tag);
    var term_state: BodyTermState = .empty;
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and
            (opt.dead.isSet(raw) or opt.hoisted_set.isSet(raw))) continue;
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (tags[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            switch (opt.markDefinedInLoop(blk_body, defined)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        if (opt.getFoldedBranch(inst, tags[raw])) |fb| {
            switch (opt.markDefinedInLoop(opt.getFoldedBranchBody(inst, fb), defined)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        defined.set(raw);
        if (opt.prepend_before.get(inst)) |prep_list| {
            for (prep_list.items) |prep| {
                defined.set(@backingInt(prep));
            }
        }
        switch (tags[raw]) {
            .block, .loop => _ = opt.markDefinedInLoop(opt.air.unwrapBlock(inst).body, defined),
            .dbg_inline_block => _ = opt.markDefinedInLoop(opt.air.unwrapDbgBlock(inst).body, defined),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                _ = opt.markDefinedInLoop(cb.then_body, defined);
                _ = opt.markDefinedInLoop(cb.else_body, defined);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| _ = opt.markDefinedInLoop(case.body, defined);
                const eb = it.elseBody();
                if (eb.len > 0) _ = opt.markDefinedInLoop(eb, defined);
            },
            .@"try", .try_cold => _ = opt.markDefinedInLoop(opt.air.unwrapTry(inst).else_body, defined),
            .try_ptr, .try_ptr_cold => _ = opt.markDefinedInLoop(opt.air.unwrapTryPtr(inst).else_body, defined),
            else => {},
        }
        switch (opt.classifyTerminator(inst)) {
            .hard => return .terminated,
            .soft_noreturn => term_state = .terminated,
            .none => term_state = .fallthrough,
        }
    }
    return term_state;
}

const InvariantCheckCtx = struct {
    defined: *const std.DynamicBitSetUnmanaged,
    all_outside: bool,
};

const LoopReadOnlyInfo = struct {
    is_readonly: bool,
    full_readonly: bool,
    has_zest_param_write: bool,
    mods: ?[]const Air.Inst.Index,
    fmods: ?[]const FieldKey,
};

fn isPureAddrOp(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        .struct_field_ptr_index_0,
        .struct_field_ptr_index_1,
        .struct_field_ptr_index_2,
        .struct_field_ptr_index_3,
        .struct_field_ptr,
        .ptr_slice_ptr_ptr,
        .ptr_slice_len_ptr,
        .ptr_cast,
        => true,
        else => false,
    };
}

fn getPureAddrOperand(air: *const Air, inst: Air.Inst.Index) Air.Inst.Ref {
    const tag = air.instructions.items(.tag)[@backingInt(inst)];
    const data = air.instructions.items(.data)[@backingInt(inst)];
    return switch (tag) {
        .struct_field_ptr => air.extraData(Air.StructField, data.ty_pl.payload).data.struct_operand,
        else => data.ty_op.operand,
    };
}

fn fieldKeyConflicts(a: FieldKey, b: FieldKey) bool {
    if (a.base != b.base) return false;
    if (a.field == null or b.field == null) return true;
    if (a.field.? != b.field.?) return false;
    if (a.elem == null or b.elem == null) return true;
    return a.elem.? == b.elem.?;
}

fn isModifiedInLoopMods(alloc_idx: Air.Inst.Index, mods: ?[]const Air.Inst.Index) bool {
    const list = mods orelse return false;
    for (list) |m| {
        if (m == alloc_idx) return true;
    }
    return false;
}

fn isFieldModifiedInLoop(fk: FieldKey, fmods: ?[]const FieldKey) bool {
    const list = fmods orelse return false;
    for (list) |mk| {
        if (fieldKeyConflicts(fk, mk)) return true;
    }
    return false;
}

fn canHoistReadOnlyLoad(
    opt: *const DataflowCtx,
    load_inst: Air.Inst.Index,
    defined: *const std.DynamicBitSetUnmanaged,
    ro: LoopReadOnlyInfo,
) ?usize {
    if (!ro.is_readonly) return null;
    if (@backingInt(load_inst) >= opt.hoisted_set.bit_length) return null;
    if (opt.prepend_before.contains(load_inst)) return null;

    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const ty_op = opt.air.instructions.items(.data)[@backingInt(load_inst)].ty_op;
    if (!ty_op.ty.hasRuntimeBits(zcu)) return null;
    if (ty_op.ty.abiSize(zcu) > 16) return null;

    const ptr_ty = opt.air.typeOf(ty_op.operand, ip);
    if (ptr_ty.zigTypeTag(zcu) != .pointer or ptr_ty.isVolatilePtr(zcu)) return null;

    // Walk up to 4 pure address-computation instructions inside the loop to reach a loop-invariant root.
    var cur = ty_op.operand;
    var depth: usize = 0;
    while (!opt.isRefOutsideLoop(cur, defined)) {
        if (depth >= 4) return null;
        const idx = cur.toIndexAllowNone() orelse return null;
        const raw = @backingInt(idx);
        if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) return null;
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) return null;
        if (opt.prepend_before.contains(idx)) return null;
        const tag = opt.air.instructions.items(.tag)[raw];
        if (!isPureAddrOp(tag)) return null;
        cur = getPureAddrOperand(opt.air, idx);
        depth += 1;
    }

    // Verify the loaded memory location is not modified by any store inside this loop.
    const op_ref = ty_op.operand;
    var tracked = false;
    if (op_ref.toIndexAllowNone()) |op_idx| {
        const direct_alloc: ?Air.Inst.Index = if (@backingInt(op_idx) < opt.promotable.bit_length and opt.promotable.isSet(@backingInt(op_idx)))
            op_idx
        else if (opt.const_alias_of.get(op_idx)) |a|
            (if (opt.promotable.isSet(@backingInt(a))) a else null)
        else if (opt.slice_len_ptr_of.get(op_idx)) |a|
            (if (opt.promotable.isSet(@backingInt(a))) a else null)
        else if (opt.slice_ptr_ptr_of.get(op_idx)) |a|
            (if (opt.promotable.isSet(@backingInt(a))) a else null)
        else
            null;
        if (direct_alloc) |a| {
            tracked = true;
            if (isModifiedInLoopMods(a, ro.mods)) return null;
        } else if (opt.field_slice_len_ptr_of.get(op_idx)) |fk| {
            tracked = true;
            if (isFieldModifiedInLoop(fk, ro.fmods)) return null;
        } else if (opt.field_slice_ptr_ptr_of.get(op_idx)) |fk| {
            tracked = true;
            if (isFieldModifiedInLoop(fk, ro.fmods)) return null;
        }
    }
    if (!tracked) {
        if (opt.resolveTrackedField(op_ref)) |tf| {
            tracked = true;
            if (isFieldModifiedInLoop(tf.key, ro.fmods)) return null;
        }
    }
    if (!tracked) {
        // External / untracked pointer: check that the root is not a modified local alloc,
        // and that no Zest param is written inside the loop.
        if (cur.toIndexAllowNone()) |root_idx| {
            if (isModifiedInLoopMods(root_idx, ro.mods)) return null;
            if (ro.fmods) |fmods| {
                for (fmods) |mk| {
                    if (mk.base == root_idx) return null;
                }
            }
        }
        if (ro.has_zest_param_write) return null;
    }

    return depth;
}

fn cloneAddrChainToPreheader(
    opt: *DataflowCtx,
    leaf_ref: Air.Inst.Ref,
    depth: usize,
    hoisted_list: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!Air.Inst.Ref {
    if (depth == 0) return leaf_ref;
    var chain: [4]Air.Inst.Index = undefined;
    var cur = leaf_ref;
    for (0..depth) |k| {
        const idx = cur.toIndexAllowNone().?;
        chain[k] = idx;
        cur = getPureAddrOperand(opt.air, idx);
    }
    // `cur` is now the loop-invariant root outside the loop.
    // Clone from outermost (chain[depth - 1]) down to innermost (chain[0]).
    var prev_ref = cur;
    var k: usize = depth;
    while (k > 0) {
        k -= 1;
        opt.air.instructions = opt.air_instructions.slice();
        const orig_idx = chain[k];
        const orig_tag = opt.air.instructions.items(.tag)[@backingInt(orig_idx)];
        const orig_data = opt.air.instructions.items(.data)[@backingInt(orig_idx)];
        const new_data: Air.Inst.Data = switch (orig_tag) {
            .struct_field_ptr => blk: {
                const extra = opt.air.extraData(Air.StructField, orig_data.ty_pl.payload).data;
                const new_payload: u32 = @intCast(opt.air.extra.items.len);
                try opt.air.extra.appendSlice(opt.gpa, &.{ @backingInt(prev_ref), extra.field_index });
                break :blk .{ .ty_pl = .{ .ty = orig_data.ty_pl.ty, .payload = new_payload } };
            },
            else => .{ .ty_op = .{ .ty = orig_data.ty_op.ty, .operand = prev_ref } },
        };
        const new_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(opt.air_instructions.len)));
        try opt.air_instructions.append(opt.gpa, .{ .tag = orig_tag, .data = new_data });
        opt.air.instructions = opt.air_instructions.slice();
        try hoisted_list.append(opt.gpa, new_idx);
        prev_ref = new_idx.toRef();
    }
    return prev_ref;
}

/// Walks reachable AIR bodies top-down to run LICM on every live `.loop`.
/// Mirrors `buildCompactedBody`'s flattening, constant-branch folding, and
/// terminator truncation rules via `BodyTermState` so dead tails after
/// terminating flattened blocks or folded branches are never visited.
fn licmBody(opt: *DataflowCtx, body: []const Air.Inst.Index) Allocator.Error!BodyTermState {
    const body_copy = try opt.gpa.dupe(Air.Inst.Index, body);
    defer opt.gpa.free(body_copy);
    var term_state: BodyTermState = .empty;
    for (body_copy) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and
            (opt.dead.isSet(raw) or opt.hoisted_set.isSet(raw))) continue;
        opt.air.instructions = opt.air_instructions.slice();
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (opt.air.instructions.items(.tag)[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            switch (try opt.licmBody(blk_body)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        const inst_tag = opt.air.instructions.items(.tag)[raw];
        if (opt.getFoldedBranch(inst, inst_tag)) |fb| {
            switch (try opt.licmBody(opt.getFoldedBranchBody(inst, fb))) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        switch (inst_tag) {
            .loop => {
                const loop_body = opt.air.unwrapBlock(inst).body;
                // Compute all instructions defined inside this loop.
                var defined = try std.DynamicBitSetUnmanaged.initEmpty(opt.gpa, opt.air.instructions.len);
                defer defined.deinit(opt.gpa);
                _ = opt.markDefinedInLoop(loop_body, &defined);

                var hoisted_list: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer hoisted_list.deinit(opt.gpa);

                var hoisted_slice_ptrs: std.AutoHashMapUnmanaged(Air.Inst.Ref, Air.Inst.Ref) = .empty;
                defer hoisted_slice_ptrs.deinit(opt.gpa);

                const loop_fmods = opt.field_mods_in_scope.get(inst);
                const loop_mods = opt.modified_in_scope.get(inst);
                var has_zest_param_write = false;
                if (opt.is_zest) {
                    if (loop_fmods) |fm| {
                        for (fm.keys.items) |fk| {
                            if (opt.zest_param_ptrs.contains(fk.base)) {
                                has_zest_param_write = true;
                                break;
                            }
                        }
                    }
                }
                const full_readonly = if (loop_fmods) |fm| !fm.has_unknown_write else true;
                const backedge_readonly = !(opt.loop_backedge_mem_write.get(inst) orelse true);
                const ro_info: LoopReadOnlyInfo = .{
                    .is_readonly = full_readonly or backedge_readonly,
                    .full_readonly = full_readonly,
                    .has_zest_param_write = has_zest_param_write,
                    .mods = if (loop_mods) |m| m.items else null,
                    .fmods = if (loop_fmods) |fm| fm.keys.items else null,
                };
                var always_executes = true;

                _ = try opt.hoistFromLoopBody(loop_body, null, &defined, &hoisted_list, &hoisted_slice_ptrs, ro_info, &always_executes, false);
                if (hoisted_list.items.len > 0) {
                    try opt.hoisted_for_loop.put(opt.gpa, inst, hoisted_list);
                    opt.markStructuralChange();
                } else {
                    hoisted_list.deinit(opt.gpa);
                }

                // Recurse into nested loops inside this loop (re-fetch body in case `air.extra` reallocated).
                _ = try opt.licmBody(opt.air.unwrapBlock(inst).body);
            },
            .block => _ = try opt.licmBody(opt.air.unwrapBlock(inst).body),
            .dbg_inline_block => _ = try opt.licmBody(opt.air.unwrapDbgBlock(inst).body),
            .cond_br => {
                _ = try opt.licmBody(opt.air.unwrapCondBr(inst).then_body);
                _ = try opt.licmBody(opt.air.unwrapCondBr(inst).else_body);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var bodies: std.ArrayListUnmanaged([]Air.Inst.Index) = .empty;
                defer {
                    for (bodies.items) |b| opt.gpa.free(b);
                    bodies.deinit(opt.gpa);
                }
                var it = sw.iterateCases();
                while (it.next()) |case| try bodies.append(opt.gpa, try opt.gpa.dupe(Air.Inst.Index, case.body));
                const eb = it.elseBody();
                if (eb.len > 0) try bodies.append(opt.gpa, try opt.gpa.dupe(Air.Inst.Index, eb));
                for (bodies.items) |b| _ = try opt.licmBody(b);
            },
            .@"try", .try_cold => _ = try opt.licmBody(opt.air.unwrapTry(inst).else_body),
            .try_ptr, .try_ptr_cold => _ = try opt.licmBody(opt.air.unwrapTryPtr(inst).else_body),
            else => {},
        }
        opt.air.instructions = opt.air_instructions.slice();
        switch (opt.classifyTerminator(inst)) {
            .hard => return .terminated,
            .soft_noreturn => term_state = .terminated,
            .none => term_state = .fallthrough,
        }
    }
    return term_state;
}

/// Returns `true` iff `ref` is an interned constant/param or a live instruction
/// defined outside the current loop. Explicitly rejects dead instructions and
/// flattened blocks (whose defining instruction is omitted by `buildCompactedBody`):
/// `markDefinedInLoop` skips dead instructions, so without this guard a stale
/// unrewritten reference to a deleted instruction would appear loop-invariant.
fn isRefOutsideLoop(opt: *const DataflowCtx, ref: Air.Inst.Ref, defined: *const std.DynamicBitSetUnmanaged) bool {
    const idx = ref.toIndexAllowNone() orelse return true;
    const raw = @backingInt(idx);
    if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) return false;
    if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) return false;
    if (raw >= defined.bit_length) return true;
    return !defined.isSet(raw);
}

fn getOrHoistSlicePtr(
    opt: *DataflowCtx,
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
            if (opt.isRefOutsideLoop(extra.lhs, defined) and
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

fn isDereferenceableStackAllocLoad(
    opt: *const DataflowCtx,
    load_inst: Air.Inst.Index,
    defined: *const std.DynamicBitSetUnmanaged,
    ro: LoopReadOnlyInfo,
) bool {
    if (!ro.full_readonly) return false;
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    const ty_op = datas[@backingInt(load_inst)].ty_op;
    const load_sz = ty_op.ty.abiSize(zcu);

    var cur = ty_op.operand;
    var hops: u32 = 0;
    while (hops < 6) : (hops += 1) {
        const idx = cur.toIndexAllowNone() orelse return false;
        const bi = @backingInt(idx);
        if (bi < opt.dead.bit_length and opt.dead.isSet(bi)) return false;
        if (bi < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(bi)) return false;
        const tag = tags[bi];
        if (tag == .alloc) {
            if (!opt.isRefOutsideLoop(cur, defined)) return false;
            const alloc_ptr_ty = datas[bi].ty;
            if (alloc_ptr_ty.zigTypeTag(zcu) != .pointer or alloc_ptr_ty.isVolatilePtr(zcu)) return false;
            if (alloc_ptr_ty.childType(zcu).abiSize(zcu) < load_sz) return false;
            if (isModifiedInLoopMods(idx, ro.mods)) return false;
            if (ro.fmods) |fmods| {
                for (fmods) |mk| {
                    if (mk.base == idx) return false;
                }
            }
            return true;
        }
        switch (tag) {
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .ptr_slice_ptr_ptr,
            .ptr_slice_len_ptr,
            => cur = datas[bi].ty_op.operand,
            .struct_field_ptr => cur = opt.air.extraData(Air.StructField, datas[bi].ty_pl.payload).data.struct_operand,
            .ptr_cast => {
                const dst_ty = datas[bi].ty_op.ty;
                const src_ty = opt.air.typeOf(datas[bi].ty_op.operand, ip);
                if (!fold.isPlainPtr(zcu, dst_ty) or !fold.isPlainPtr(zcu, src_ty)) return false;
                if (src_ty.ptrSize(zcu) != .one) return false;
                if (dst_ty.childType(zcu).abiSize(zcu) > src_ty.childType(zcu).abiSize(zcu)) return false;
                cur = datas[bi].ty_op.operand;
            },
            else => return false,
        }
    }
    return false;
}

const PureBlockCheckCtx = struct {
    opt: *const DataflowCtx,
    defined: *const std.DynamicBitSetUnmanaged,
    inner_defs: []const Air.Inst.Index,
    ok: bool,
};

const PureBlockCheckResult = struct {
    ok: bool,
    term_state: BodyTermState,
};

fn checkPureBlockOperand(ctx: *PureBlockCheckCtx, ref_ptr: *Air.Inst.Ref) void {
    if (!ctx.ok) return;
    const ref = ref_ptr.*;
    if (ctx.opt.isRefOutsideLoop(ref, ctx.defined)) return;
    const idx = ref.toIndexAllowNone() orelse return;
    if (!containsInst(ctx.inner_defs, idx)) {
        ctx.ok = false;
    }
}

/// Verifies that every live instruction inside a candidate pure block only
/// references loop-invariant values or earlier definitions inside the same block,
/// only branches to local blocks inside the candidate, and contains no unsafe ops.
/// Mirrors `buildCompactedBody`'s exact flattening, constant-branch folding, and
/// terminator truncation rules via `BodyTermState` so dead tails are ignored and
/// flattened inner blocks cannot be mistaken for local branch targets.
fn checkPureBlockBody(
    opt: *const DataflowCtx,
    body: []const Air.Inst.Index,
    defined: *const std.DynamicBitSetUnmanaged,
    local_blocks: *std.ArrayListUnmanaged(Air.Inst.Index),
    inner_defs: *std.ArrayListUnmanaged(Air.Inst.Index),
    ro_info: LoopReadOnlyInfo,
    allow_ro_loads: bool,
    depth: u32,
) Allocator.Error!PureBlockCheckResult {
    if (depth > 8) return .{ .ok = false, .term_state = .empty };
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    var term_state: BodyTermState = .empty;
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and (opt.dead.isSet(raw) or opt.hoisted_set.isSet(raw))) continue;
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (tags[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            const res = try opt.checkPureBlockBody(blk_body, defined, local_blocks, inner_defs, ro_info, allow_ro_loads, depth + 1);
            if (!res.ok) return .{ .ok = false, .term_state = .empty };
            switch (res.term_state) {
                .terminated => return .{ .ok = true, .term_state = .terminated },
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        const tag = tags[raw];
        if (opt.getFoldedBranch(inst, tag)) |fb| {
            const res = try opt.checkPureBlockBody(opt.getFoldedBranchBody(inst, fb), defined, local_blocks, inner_defs, ro_info, allow_ro_loads, depth + 1);
            if (!res.ok) return .{ .ok = false, .term_state = .empty };
            switch (res.term_state) {
                .terminated => return .{ .ok = true, .term_state = .terminated },
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        if (opt.prepend_before.contains(inst)) return .{ .ok = false, .term_state = .empty };
        if (inner_defs.items.len >= 48) return .{ .ok = false, .term_state = .empty };

        // Check operands against outer-of-loop or already-seen inner_defs.
        var octx: PureBlockCheckCtx = .{
            .opt = opt,
            .defined = defined,
            .inner_defs = inner_defs.items,
            .ok = true,
        };
        air_walk.forEachOperandAir(zcu, opt.air, inst, &octx, checkPureBlockOperand);
        if (!octx.ok) return .{ .ok = false, .term_state = .empty };

        try inner_defs.append(opt.gpa, inst);

        switch (tag) {
            .block => {
                try local_blocks.append(opt.gpa, inst);
                defer _ = local_blocks.pop();
                const saved_defs = inner_defs.items.len;
                defer inner_defs.shrinkRetainingCapacity(saved_defs);
                const res = try opt.checkPureBlockBody(opt.air.unwrapBlock(inst).body, defined, local_blocks, inner_defs, ro_info, allow_ro_loads, depth + 1);
                if (!res.ok) return .{ .ok = false, .term_state = .empty };
            },
            .dbg_inline_block => {
                try local_blocks.append(opt.gpa, inst);
                defer _ = local_blocks.pop();
                const saved_defs = inner_defs.items.len;
                defer inner_defs.shrinkRetainingCapacity(saved_defs);
                const res = try opt.checkPureBlockBody(opt.air.unwrapDbgBlock(inst).body, defined, local_blocks, inner_defs, ro_info, allow_ro_loads, depth + 1);
                if (!res.ok) return .{ .ok = false, .term_state = .empty };
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                const saved_defs = inner_defs.items.len;
                const then_res = try opt.checkPureBlockBody(cb.then_body, defined, local_blocks, inner_defs, ro_info, allow_ro_loads, depth + 1);
                inner_defs.shrinkRetainingCapacity(saved_defs);
                if (!then_res.ok) return .{ .ok = false, .term_state = .empty };
                const else_res = try opt.checkPureBlockBody(cb.else_body, defined, local_blocks, inner_defs, ro_info, allow_ro_loads, depth + 1);
                inner_defs.shrinkRetainingCapacity(saved_defs);
                if (!else_res.ok) return .{ .ok = false, .term_state = .empty };
            },
            .switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                const saved_defs = inner_defs.items.len;
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    const case_res = try opt.checkPureBlockBody(case.body, defined, local_blocks, inner_defs, ro_info, allow_ro_loads, depth + 1);
                    inner_defs.shrinkRetainingCapacity(saved_defs);
                    if (!case_res.ok) return .{ .ok = false, .term_state = .empty };
                }
                const eb = it.elseBody();
                if (eb.len > 0) {
                    const else_res = try opt.checkPureBlockBody(eb, defined, local_blocks, inner_defs, ro_info, allow_ro_loads, depth + 1);
                    inner_defs.shrinkRetainingCapacity(saved_defs);
                    if (!else_res.ok) return .{ .ok = false, .term_state = .empty };
                }
            },
            .br => {
                if (!containsInst(local_blocks.items, datas[raw].br.block_inst)) return .{ .ok = false, .term_state = .empty };
            },
            .load => {
                if (!allow_ro_loads or !ro_info.is_readonly) return .{ .ok = false, .term_state = .empty };
                const ty_op = datas[raw].ty_op;
                const ptr_ty = opt.air.typeOf(ty_op.operand, ip);
                if (ptr_ty.zigTypeTag(zcu) != .pointer or ptr_ty.isVolatilePtr(zcu)) return .{ .ok = false, .term_state = .empty };
                // Walk back to the root pointer and verify it cannot be modified in the loop.
                var cur = ty_op.operand;
                var hops: u32 = 0;
                while (hops < 8) : (hops += 1) {
                    const c_idx = cur.toIndexAllowNone() orelse break;
                    const c_bi = @backingInt(c_idx);
                    if (c_bi < opt.dead.bit_length and opt.dead.isSet(c_bi)) return .{ .ok = false, .term_state = .empty };
                    if (c_bi < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(c_bi)) return .{ .ok = false, .term_state = .empty };
                    switch (tags[c_bi]) {
                        .ptr_cast,
                        .optional_payload,
                        .struct_field_ptr_index_0,
                        .struct_field_ptr_index_1,
                        .struct_field_ptr_index_2,
                        .struct_field_ptr_index_3,
                        .ptr_slice_ptr_ptr,
                        .ptr_slice_len_ptr,
                        => cur = datas[c_bi].ty_op.operand,
                        .struct_field_ptr => cur = opt.air.extraData(Air.StructField, datas[c_bi].ty_pl.payload).data.struct_operand,
                        .ptr_add, .ptr_sub, .ptr_elem_ptr => cur = opt.air.extraData(Air.Bin, datas[c_bi].ty_pl.payload).data.lhs,
                        else => break,
                    }
                }
                if (cur.toIndexAllowNone()) |root_idx| {
                    if (ro_info.mods) |mods| {
                        for (mods) |m| if (m == root_idx) return .{ .ok = false, .term_state = .empty };
                    }
                    if (ro_info.fmods) |fmods| {
                        for (fmods) |fk| if (fk.base == root_idx) return .{ .ok = false, .term_state = .empty };
                    }
                }
            },
            .optional_payload => {
                if (!allow_ro_loads) return .{ .ok = false, .term_state = .empty };
            },
            .slice,
            .aggregate_init,
            .cmp_eq,
            .cmp_neq,
            .cmp_lt,
            .cmp_lte,
            .cmp_gt,
            .cmp_gte,
            .is_null,
            .is_non_null,
            .struct_field_ptr,
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .ptr_slice_ptr_ptr,
            .ptr_slice_len_ptr,
            .dbg_stmt,
            .dbg_empty_stmt,
            .dbg_var_val,
            .dbg_var_ptr,
            .dbg_arg_inline,
            => {},
            else => {
                if (!isLicmSafePure(tag)) return .{ .ok = false, .term_state = .empty };
            },
        }
        switch (opt.classifyTerminator(inst)) {
            .hard => return .{ .ok = true, .term_state = .terminated },
            .soft_noreturn => term_state = .terminated,
            .none => term_state = .fallthrough,
        }
    }
    return .{ .ok = true, .term_state = term_state };
}

fn canHoistPureBlock(
    opt: *const DataflowCtx,
    blk_inst: Air.Inst.Index,
    defined: *const std.DynamicBitSetUnmanaged,
    ro_info: LoopReadOnlyInfo,
    allow_ro_loads: bool,
) Allocator.Error!bool {
    const raw = @backingInt(blk_inst);
    if (raw >= opt.hoisted_set.bit_length) return false;
    if (opt.dead.isSet(raw)) return false;
    if (opt.prepend_before.contains(blk_inst)) return false;
    if (opt.flattened_blocks.isSet(raw)) return false;
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    if (!opt.air.typeOfIndex(blk_inst, ip).hasRuntimeBits(zcu)) return false;

    const tag = opt.air.instructions.items(.tag)[raw];
    const blk_body = if (tag == .block) opt.air.unwrapBlock(blk_inst).body else opt.air.unwrapDbgBlock(blk_inst).body;
    if (blk_body.len == 0) return false;

    var local_blocks: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer local_blocks.deinit(opt.gpa);
    try local_blocks.append(opt.gpa, blk_inst);

    var inner_defs: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer inner_defs.deinit(opt.gpa);

    return (try opt.checkPureBlockBody(blk_body, defined, &local_blocks, &inner_defs, ro_info, allow_ro_loads, 0)).ok;
}

/// Hoists loop-invariant pure ops, pure blocks, and read-only loads from `body`
/// into the enclosing loop's preheader (`hoisted_list`).
/// Mirrors `buildCompactedBody`'s exact flattening, constant-branch folding, and
/// terminator truncation rules via `BodyTermState`: flattened blocks are recursed
/// into inline (never hoisted whole via `canHoistPureBlock`), empty spliced bodies
/// preserve prior termination state, and any terminating flattened block, folded
/// branch, or hard terminator stops traversal immediately so unreachable,
/// unrewritten dead tails skipped by `forwardBody` can never have zombie
/// instructions hoisted into live code.
fn hoistFromLoopBody(
    opt: *DataflowCtx,
    body: []const Air.Inst.Index,
    enclosing_block: ?Air.Inst.Index,
    defined: *std.DynamicBitSetUnmanaged,
    hoisted_list: *std.ArrayListUnmanaged(Air.Inst.Index),
    hoisted_slice_ptrs: *std.AutoHashMapUnmanaged(Air.Inst.Ref, Air.Inst.Ref),
    ro_info: LoopReadOnlyInfo,
    always_executes: *bool,
    in_switch: bool,
) Allocator.Error!BodyTermState {
    // Copy `body` because `cloneAddrChainToPreheader` may append to `air.extra` and reallocate it.
    const body_copy = try opt.gpa.dupe(Air.Inst.Index, body);
    defer opt.gpa.free(body_copy);
    var term_state: BodyTermState = .empty;
    for (body_copy) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and
            (opt.dead.isSet(raw) or opt.hoisted_set.isSet(raw))) continue;
        opt.air.instructions = opt.air_instructions.slice();
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (opt.air.instructions.items(.tag)[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            switch (try opt.hoistFromLoopBody(blk_body, enclosing_block, defined, hoisted_list, hoisted_slice_ptrs, ro_info, always_executes, in_switch)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }
        const tag = opt.air.instructions.items(.tag)[raw];
        if (opt.getFoldedBranch(inst, tag)) |fb| {
            switch (try opt.hoistFromLoopBody(opt.getFoldedBranchBody(inst, fb), enclosing_block, defined, hoisted_list, hoisted_slice_ptrs, ro_info, always_executes, in_switch)) {
                .terminated => return .terminated,
                .fallthrough => term_state = .fallthrough,
                .empty => {},
            }
            continue;
        }

        // Read-only loop pointer-load LICM: hoist non-volatile `.load`s that unconditionally
        // execute on loop entry — OR read from a dereferenceable loop-invariant local stack `.alloc`
        // (LLVM `LICM.cpp:isSafeToExecuteUnconditionally`) — when no store inside the loop can alias.
        if (tag == .load and !in_switch and (always_executes.* or opt.isDereferenceableStackAllocLoad(inst, defined, ro_info))) {
            if (opt.canHoistReadOnlyLoad(inst, defined, ro_info)) |addr_depth| {
                const orig_op = opt.air.instructions.items(.data)[raw].ty_op.operand;
                const hoisted_ptr = try opt.cloneAddrChainToPreheader(orig_op, addr_depth, hoisted_list);
                opt.air.instructions = opt.air_instructions.slice();
                opt.air.instructions.items(.data)[raw].ty_op.operand = hoisted_ptr;
                opt.hoisted_set.set(raw);
                defined.unset(raw);
                try hoisted_list.append(opt.gpa, inst);
                continue;
            }
        }

        // Lower slice indexing ops (`slice_elem_val`, `slice_elem_ptr`, `ptr_elem_val`,
        // `ptr_elem_ptr`, `ptr_add`, `ptr_sub`) on a loop-invariant slice to use a hoisted
        // `slice_ptr(s)` (or the underlying pointer of `.slice(p, l)`), eliminating 16-byte
        // `vmovdqu` slice copies on every iteration!
        if (tag == .slice_elem_val or tag == .ptr_elem_val) {
            always_executes.* = false;
            const bin = opt.air.instructions.items(.data)[raw].bin_op;
            if (opt.isRefOutsideLoop(bin.lhs, defined)) {
                const zcu = opt.pt.zcu;
                const ip = &zcu.intern_pool;
                opt.air.instructions = opt.air_instructions.slice();
                const lhs_ty = opt.air.typeOf(bin.lhs, ip);
                if (lhs_ty.zigTypeTag(zcu) == .pointer and lhs_ty.ptrSize(zcu) == .slice) {
                    const ptr_ref = try opt.getOrHoistSlicePtr(bin.lhs, defined, hoisted_list, hoisted_slice_ptrs);
                    opt.air.instructions.items(.tag)[raw] = .ptr_elem_val;
                    opt.air.instructions.items(.data)[raw].bin_op.lhs = ptr_ref;
                    term_state = .fallthrough;
                    continue;
                }
            }
        } else if (tag == .slice_elem_ptr or tag == .ptr_elem_ptr or tag == .ptr_add or tag == .ptr_sub) {
            if (tag == .slice_elem_ptr or tag == .ptr_elem_ptr) {
                always_executes.* = false;
            }
            const payload = opt.air.instructions.items(.data)[raw].ty_pl.payload;
            const lhs: Air.Inst.Ref = @fromBackingInt(@intCast(opt.air.extra.items[payload]));
            if (opt.isRefOutsideLoop(lhs, defined)) {
                const zcu = opt.pt.zcu;
                const ip = &zcu.intern_pool;
                opt.air.instructions = opt.air_instructions.slice();
                const lhs_ty = opt.air.typeOf(lhs, ip);
                if (lhs_ty.zigTypeTag(zcu) == .pointer and lhs_ty.ptrSize(zcu) == .slice) {
                    const ptr_ref = try opt.getOrHoistSlicePtr(lhs, defined, hoisted_list, hoisted_slice_ptrs);
                    if (tag == .slice_elem_ptr) {
                        opt.air.instructions.items(.tag)[raw] = .ptr_elem_ptr;
                    }
                    opt.air.extra.items[payload] = @backingInt(ptr_ref);
                    term_state = .fallthrough;
                    continue;
                }
            }
        }

        if (!in_switch and isLicmSafePure(tag) and !opt.prepend_before.contains(inst) and raw < opt.hoisted_set.bit_length) {
            if (opt.allOperandsOutsideLoop(inst, defined)) {
                opt.hoisted_set.set(raw);
                defined.unset(raw);
                try hoisted_list.append(opt.gpa, inst);
                continue;
            }
        }
        switch (tag) {
            .block => {
                if (!in_switch and try opt.canHoistPureBlock(inst, defined, ro_info, always_executes.*)) {
                    opt.hoisted_set.set(raw);
                    defined.unset(raw);
                    try hoisted_list.append(opt.gpa, inst);
                    continue;
                }
                _ = try opt.hoistFromLoopBody(opt.air.unwrapBlock(inst).body, inst, defined, hoisted_list, hoisted_slice_ptrs, ro_info, always_executes, in_switch);
            },
            .dbg_inline_block => {
                if (!in_switch and try opt.canHoistPureBlock(inst, defined, ro_info, always_executes.*)) {
                    opt.hoisted_set.set(raw);
                    defined.unset(raw);
                    try hoisted_list.append(opt.gpa, inst);
                    continue;
                }
                _ = try opt.hoistFromLoopBody(opt.air.unwrapDbgBlock(inst).body, inst, defined, hoisted_list, hoisted_slice_ptrs, ro_info, always_executes, in_switch);
            },
            .loop => {
                always_executes.* = false;
                var nested_exec = false;
                _ = try opt.hoistFromLoopBody(opt.air.unwrapBlock(inst).body, null, defined, hoisted_list, hoisted_slice_ptrs, ro_info, &nested_exec, in_switch);
            },
            .cond_br => {
                always_executes.* = false;
                var then_exec = false;
                var else_exec = false;
                _ = try opt.hoistFromLoopBody(opt.air.unwrapCondBr(inst).then_body, enclosing_block, defined, hoisted_list, hoisted_slice_ptrs, ro_info, &then_exec, in_switch);
                _ = try opt.hoistFromLoopBody(opt.air.unwrapCondBr(inst).else_body, enclosing_block, defined, hoisted_list, hoisted_slice_ptrs, ro_info, &else_exec, in_switch);
            },
            .switch_br, .loop_switch_br => {
                always_executes.* = false;
                const sw = opt.air.unwrapSwitch(inst);
                var bodies: std.ArrayListUnmanaged([]Air.Inst.Index) = .empty;
                defer {
                    for (bodies.items) |b| opt.gpa.free(b);
                    bodies.deinit(opt.gpa);
                }
                var it = sw.iterateCases();
                while (it.next()) |case| try bodies.append(opt.gpa, try opt.gpa.dupe(Air.Inst.Index, case.body));
                const eb = it.elseBody();
                if (eb.len > 0) try bodies.append(opt.gpa, try opt.gpa.dupe(Air.Inst.Index, eb));
                for (bodies.items) |b| {
                    var case_exec = false;
                    _ = try opt.hoistFromLoopBody(b, enclosing_block, defined, hoisted_list, hoisted_slice_ptrs, ro_info, &case_exec, true);
                }
            },
            // Intentionally do NOT hoist out of cold error paths (`try` / `try_ptr` else_body):
            // hoisting cold-path computations into a hot loop preheader adds dead work and
            // register pressure on the common non-error path.
            .@"try", .try_cold, .try_ptr, .try_ptr_cold => {
                always_executes.* = false;
            },
            .br => {
                if (opt.air.instructions.items(.data)[raw].br.block_inst != enclosing_block) {
                    always_executes.* = false;
                }
            },
            .repeat,
            .switch_dispatch,
            .ret,
            .ret_safe,
            .ret_load,
            .trap,
            .unreach,
            .call,
            .call_always_tail,
            .call_never_tail,
            .call_never_inline,
            .assembly,
            .legalize_compiler_rt_call,
            .add_safe,
            .sub_safe,
            .mul_safe,
            .shl_exact,
            .shr_exact,
            .div_trunc,
            .div_trunc_optimized,
            .div_floor,
            .div_floor_optimized,
            .div_exact,
            .div_exact_optimized,
            .rem,
            .rem_optimized,
            .mod,
            .mod_optimized,
            .int_cast_safe,
            .bit_cast_safe,
            .int_from_float_safe,
            .int_from_float_optimized_safe,
            => {
                always_executes.* = false;
            },
            else => {},
        }
        opt.air.instructions = opt.air_instructions.slice();
        switch (opt.classifyTerminator(inst)) {
            .hard => return .terminated,
            .soft_noreturn => term_state = .terminated,
            .none => term_state = .fallthrough,
        }
    }
    return term_state;
}

fn allOperandsOutsideLoop(
    opt: *const DataflowCtx,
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
        .int_cast,
        .not,
        => {
            const ref = datas[@backingInt(inst)].ty_op.operand;
            return opt.isRefOutsideLoop(ref, defined);
        },
        .struct_field_ptr, .agg_field_val => {
            const extra = opt.air.extraData(Air.StructField, datas[@backingInt(inst)].ty_pl.payload).data;
            return opt.isRefOutsideLoop(extra.struct_operand, defined);
        },
        .add,
        .add_optimized,
        .sub,
        .sub_optimized,
        .mul,
        .mul_optimized,
        .add_wrap,
        .sub_wrap,
        .mul_wrap,
        .shl,
        .shr,
        .bit_and,
        .bit_or,
        .xor,
        => {
            const bin = datas[@backingInt(inst)].bin_op;
            return opt.isRefOutsideLoop(bin.lhs, defined) and opt.isRefOutsideLoop(bin.rhs, defined);
        },
        .slice, .ptr_add, .ptr_sub => {
            const extra = opt.air.extraData(Air.Bin, datas[@backingInt(inst)].ty_pl.payload).data;
            return opt.isRefOutsideLoop(extra.lhs, defined) and opt.isRefOutsideLoop(extra.rhs, defined);
        },
        else => return false,
    }
}

// ============================================================================
// Step 6: Compact Bodies in `air.extra`
// ============================================================================

const InstTermKind = enum {
    /// Does not terminate the enclosing body.
    none,
    /// `noreturn` call: terminates `BodyTermState` on spliced sub-bodies (matching
    /// `buildCompactedBody`), but is not a hard terminator because Sema emits trailing
    /// safety checks after `noreturn` calls in Safe/Debug modes.
    soft_noreturn,
    /// Unconditional hard terminator (`br`, `ret*`, `cond_br`, `switch_br`, `loop`,
    /// `repeat`, `unreach`, `trap`, or any non-call instruction with uninhabited type).
    hard,
};

fn isTerminatorTag(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        .br, .ret, .ret_safe, .ret_load, .unreach, .trap, .cond_br, .switch_br, .loop_switch_br, .loop, .repeat, .switch_dispatch => true,
        else => false,
    };
}

fn isCallTag(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        .call, .call_always_tail, .call_never_tail, .call_never_inline => true,
        else => false,
    };
}

/// Returns `true` iff an instruction with `tag` can ever produce a zero-possible-value
/// (`noreturn` / empty enum / uninhabited aggregate) result type. Fast-rejects
/// guaranteed-inhabited ops (`void`, `bool`, pointers, scalars, arithmetic, debug ops)
/// to avoid `Air.typeOfIndex` + `Type.classify` InternPool lookups on ~85% of AIR insts.
fn tagMayHaveNoReturnType(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        .call,
        .call_always_tail,
        .call_never_tail,
        .call_never_inline,
        .block,
        .dbg_inline_block,
        .assembly,
        .try_ptr,
        .try_ptr_cold,
        .@"try",
        .try_cold,
        .arg,
        .load,
        .atomic_load,
        .atomic_rmw,
        .optional_payload,
        .unwrap_errunion_payload,
        .unwrap_errunion_err,
        .wrap_errunion_payload,
        .wrap_errunion_err,
        .agg_field_val,
        .array_elem_val,
        .ptr_elem_val,
        .slice_elem_val,
        .legalize_vec_elem_val,
        .select,
        .aggregate_init,
        .union_init,
        .bit_cast,
        .bit_cast_safe,
        .trunc,
        .int_cast,
        .int_cast_safe,
        .error_cast,
        .error_from_int,
        .union_from_enum,
        .get_union_tag,
        .c_va_arg,
        .c_va_copy,
        .legalize_compiler_rt_call,
        => true,
        else => false,
    };
}

/// Classifies `inst` once into `.hard`, `.soft_noreturn`, or `.none`, avoiding
/// duplicate `Air.typeOfIndex` + `Type.classify` InternPool probes in body walks.
fn classifyTerminator(opt: *const DataflowCtx, inst: Air.Inst.Index) InstTermKind {
    const raw = @backingInt(inst);
    const tag = opt.air.instructions.items(.tag)[raw];
    if (isTerminatorTag(tag)) return .hard;
    if (!tagMayHaveNoReturnType(tag)) return .none;
    if (tag == .block or tag == .dbg_inline_block or tag == .assembly or tag == .try_ptr or tag == .try_ptr_cold) {
        const ty = opt.air.instructions.items(.data)[raw].ty_pl.ty;
        const ip_idx = ty.toIntern();
        if (ip_idx == .void_type or ip_idx == .bool_type) return .none;
        if (ip_idx == .noreturn_type) return .hard;
        return if (ty.isNoReturn(opt.pt.zcu)) .hard else .none;
    }
    if (!opt.air.typeOfIndex(inst, &opt.pt.zcu.intern_pool).isNoReturn(opt.pt.zcu)) return .none;
    return if (isCallTag(tag)) .soft_noreturn else .hard;
}

fn isTerminatorOrNoReturn(opt: *const DataflowCtx, inst: Air.Inst.Index) bool {
    return opt.classifyTerminator(inst) != .none;
}

/// Returns `true` if `inst` unconditionally terminates its enclosing AIR body so
/// no reachable instruction can follow it. `.call*` returning `noreturn` is
/// intentionally excluded because Sema emits trailing safety-check instructions
/// after `noreturn` calls in Safe/Debug modes (matching `Air/Verify.zig`).
fn isHardTerminator(opt: *const DataflowCtx, inst: Air.Inst.Index) bool {
    return opt.classifyTerminator(inst) == .hard;
}

fn buildCompactedBody(
    opt: *DataflowCtx,
    orig_body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    // Copy original slice indices because recursing into child control-flow
    // instructions may append to `air.extra` and reallocate `air.extra.items`!
    const tmp = try opt.gpa.dupe(Air.Inst.Index, orig_body);
    defer opt.gpa.free(tmp);

    for (tmp, 0..) |inst, ti| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and
            (opt.dead.isSet(raw) or opt.hoisted_set.isSet(raw))) continue;

        // If this is a flattened single-exit `.block` / `.dbg_inline_block`, splice its compacted body directly inline!
        if (raw < opt.flattened_blocks.bit_length and
            opt.flattened_blocks.isSet(raw))
        {
            const blk_body = if (opt.air.instructions.items(.tag)[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            const prev_len = out.items.len;
            try opt.buildCompactedBody(blk_body, out);
            if (out.items.len > prev_len and opt.isTerminatorOrNoReturn(out.items[out.items.len - 1])) {
                if (ti + 1 < tmp.len) opt.markStructuralChange();
                break;
            }
            continue;
        }

        // If this is a folded constant `cond_br` or `switch_br`, splice its taken branch inline!
        if (opt.getFoldedBranch(inst, opt.air.instructions.items(.tag)[raw])) |fb| {
            const prev_len = out.items.len;
            try opt.buildCompactedBody(opt.getFoldedBranchBody(inst, fb), out);
            if (out.items.len > prev_len and opt.isTerminatorOrNoReturn(out.items[out.items.len - 1])) {
                if (ti + 1 < tmp.len) opt.markStructuralChange();
                break;
            }
            continue;
        }

        // If this is a `.loop` with hoisted instructions, emit them right before `.loop`!
        if (opt.hoisted_for_loop.get(inst)) |hoisted| {
            for (hoisted.items) |h| {
                try opt.compactChildBodies(h);
                try out.append(opt.gpa, h);
            }
        }

        // If newly synthesized instructions must precede `inst`, emit them now!
        if (opt.prepend_before.get(inst)) |prep_list| {
            try out.appendSlice(opt.gpa, prep_list.items);
        }

        // Recursively compact child bodies of control-flow instructions.
        try opt.compactChildBodies(inst);

        try out.append(opt.gpa, inst);
        if (opt.isHardTerminator(inst)) {
            if (ti + 1 < tmp.len) opt.markStructuralChange();
            break;
        }
    }
}

fn compactMainBody(opt: *DataflowCtx) Allocator.Error!void {
    const main_idx = opt.air.extra.items[@backingInt(Air.ExtraIndex.main_block)];
    const main_extra = opt.air.extraData(Air.Block, main_idx);
    const orig_body: []const Air.Inst.Index = @ptrCast(opt.air.extra.items[main_extra.end..][0..main_extra.data.body_len]);

    var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer new_body.deinit(opt.gpa);
    try opt.buildCompactedBody(orig_body, &new_body);

    const new_payload = try opt.appendBlockExtra(new_body.items);
    opt.air.extra.items[@backingInt(Air.ExtraIndex.main_block)] = new_payload;
}

fn appendBlockExtra(opt: *DataflowCtx, body: []const Air.Inst.Index) Allocator.Error!u32 {
    const start: u32 = @intCast(opt.air.extra.items.len);
    try opt.air.extra.ensureUnusedCapacity(opt.gpa, 1 + body.len);
    opt.air.extra.appendAssumeCapacity(@intCast(body.len));
    opt.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
    return start;
}

fn compactChildBodies(opt: *DataflowCtx, inst: Air.Inst.Index) Allocator.Error!void {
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
// Single-Exit `.block` Flattening Helpers
// ============================================================================

fn canFlattenNoSelfExitBlock(
    opt: *const DataflowCtx,
    blk_inst: Air.Inst.Index,
    blk_body: []const Air.Inst.Index,
) bool {
    if (blk_body.len == 0) return false;
    const tags = opt.air.instructions.items(.tag);
    const last = blk_body[blk_body.len - 1];
    if (!isTerminatorTag(tags[@backingInt(last)])) return false;
    const blk_raw = @backingInt(blk_inst);
    if (blk_raw < opt.br_target_count.len) {
        const cnt = opt.br_target_count[blk_raw];
        if (cnt == 0) return true;
        if (!opt.any_br_killed) return false;
    }
    return !opt.hasBrTargeting(blk_body, blk_inst);
}

fn canFlattenSingleExitBlock(
    opt: *const DataflowCtx,
    blk_inst: Air.Inst.Index,
    blk_body: []const Air.Inst.Index,
) bool {
    if (blk_body.len == 0) return false;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    const last = blk_body[blk_body.len - 1];
    if (tags[@backingInt(last)] != .br) return false;
    if (datas[@backingInt(last)].br.block_inst != blk_inst) return false;
    const blk_raw = @backingInt(blk_inst);
    if (blk_raw < opt.br_target_count.len) {
        const cnt = opt.br_target_count[blk_raw];
        if (cnt == 1) return true;
        if (cnt > 1 and !opt.any_br_killed) return false;
    }
    return !opt.hasBrTargeting(blk_body[0 .. blk_body.len - 1], blk_inst);
}

fn hasBrTargeting(
    opt: *const DataflowCtx,
    body: []const Air.Inst.Index,
    target_blk: Air.Inst.Index,
) bool {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) continue;
        const tag = tags[raw];
        if (opt.getFoldedBranch(inst, tag)) |fb| {
            if (opt.hasBrTargeting(opt.getFoldedBranchBody(inst, fb), target_blk)) return true;
            continue;
        }
        switch (tag) {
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
