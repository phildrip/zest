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
/// Tracks whether any instruction was marked dead or hoisted (to skip compaction if nothing changed).
any_structural_change: bool,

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

    var opt: DataflowCtx = .{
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
        .hoisted_for_loop = .empty,
        .hoisted_set = hoisted_set,
        .flattened_blocks = flattened_blocks,
        .folded_branches = .empty,
        .prepend_before = .empty,
        .pending_agg_field_vals = .empty,
        .pending_subword_loads = .empty,
        .pending_small_memcpys = .empty,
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
        var agg_field_known: AggFieldKnownMap = .empty;
        defer agg_field_known.deinit(gpa);
        var mem_loads: MemLoadMap = .empty;
        defer mem_loads.deinit(gpa);
        try opt.forwardBody(air.getMainBody(), &known, &last_store, &field_known, &field_last_store, &agg_field_known, &mem_loads);
    }

    // Apply deferred `load(struct_field_ptr(copy_alloc, fi))` -> `agg_field_val(whole_val, fi)` rewrites
    // before Step 4 so `countLiveUsesBody` sees the `agg_field_val` operand and `copy_alloc` has 0 loads!
    if (opt.pending_agg_field_vals.items.len > 0) {
        for (opt.pending_agg_field_vals.items) |p| {
            if (opt.dead.isSet(@backingInt(p.load_inst))) continue;
            const resolved_op = opt.resolve(p.struct_operand);
            const extra_idx: u32 = @intCast(opt.air.extra.items.len);
            try opt.air.extra.appendSlice(opt.gpa, &.{ @backingInt(resolved_op), p.field_index });
            opt.air_instructions.items(.tag)[@backingInt(p.load_inst)] = .agg_field_val;
            opt.air_instructions.items(.data)[@backingInt(p.load_inst)] = .{
                .ty_pl = .{
                    .ty = p.field_ty,
                    .payload = extra_idx,
                },
            };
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
            opt.any_structural_change = true;
        }
    }

    // Step 4: Write-only `.alloc` elimination:
    // First eliminate any unused non-volatile `.load`s of promotable/field_promotable local
    // `.alloc`s (e.g. a struct-return `.load` whose consumer `.store` was eliminated on the
    // previous pass) so their source `.alloc` can also be eliminated!
    try opt.eliminateDeadLocalLoads();
    // Any promotable `.alloc` with 0 remaining live loads has all its stores
    // (and `dbg_var_ptr`s and the `.alloc` itself) eliminated!
    var eliminated_any_alloc = false;
    opt.eliminateWriteOnlyAllocs(air.getMainBody(), &eliminated_any_alloc);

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
            src_u_ptr_info.child = u_ty.toIntern();
            const src_u_ptr_ty = try opt.pt.ptrType(src_u_ptr_info);

            var dst_u_ptr_info = dst_ty.ptrInfo(zcu);
            dst_u_ptr_info.flags.size = .one;
            dst_u_ptr_info.flags.alignment = .@"1";
            dst_u_ptr_info.flags.is_const = false;
            dst_u_ptr_info.sentinel = .none;
            dst_u_ptr_info.packed_offset = .{ .host_size = 0, .bit_offset = 0 };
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
            opt.any_structural_change = true;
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
    if (!is_second_pass) {
        try opt.licmBody(air.getMainBody());
    }

    // Step 6: Compact all bodies in `air.extra` (removing dead & hoisted instructions,
    // and inserting hoisted instructions right before their `.loop`).
    if (opt.any_structural_change) {
        try opt.compactMainBody();
    }

    return eliminated_any_alloc or opt.folded_branches.count() > 0 or opt.any_structural_change;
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
};
const AggFieldKnownMap = std.AutoHashMapUnmanaged(AggFieldKey, Air.Inst.Ref);
const PendingAggFieldVal = struct {
    load_inst: Air.Inst.Index,
    struct_operand: Air.Inst.Ref,
    field_index: u32,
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
// Step 1: Escape Analysis for `.alloc`
// ============================================================================

fn findPromotableAllocs(opt: *DataflowCtx) Allocator.Error!void {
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

fn scanEscapesBody(opt: *DataflowCtx, body: []const Air.Inst.Index) Allocator.Error!void {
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
                    // Packed-struct field pointer on a promotable 1/2/4/8-byte packed struct `.alloc`
                    // (or nested inside a `subword_ptr_of` derived from one): keep `promotable` intact
                    // and track as `subword_ptr_of` with exact byte offset so read-only packed field
                    // loads (e.g. `HashMap.Metadata.used`) stay in GPRs with zero stack spill!
                    if (res_ty.zigTypeTag(zcu) == .pointer and
                        res_ty.ptrSize(zcu) == .one and
                        !res_ty.isVolatilePtr(zcu) and
                        res_ty.childType(zcu).hasRuntimeBits(zcu))
                    {
                        const base_ptr_ty = opt.air.typeOf(base_ref, &zcu.intern_pool);
                        if (base_ptr_ty.zigTypeTag(zcu) == .pointer and
                            base_ptr_ty.ptrSize(zcu) == .one)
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
                            if (fold.getConstU64(zcu, extra.rhs)) |elem_idx| {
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
                    // Byte-reinterpretation of a promotable scalar integer `.alloc`
                    // (e.g. `std.mem.asBytes(&key)` -> `*[8]u8` / `*const [8]u8` / `[*]const u8` / `*align(1) const [4]u8`).
                    // Any write or escaping use through the derived pointer unsets `promotable[alloc]`.
                    if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                        ty_op.ty.ptrSize(zcu) != .slice and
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
                opt.markEscaped(ty_op.operand);
            },
            .bit_cast => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    if (ty_op.ty.zigTypeTag(zcu) == .pointer and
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
                    if (ty_op.ty.zigTypeTag(zcu) == .pointer and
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

fn collectScopeMods(
    opt: *DataflowCtx,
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
                const split_cb: ?Air.Inst.Index = if (blk_body.len > 0 and
                    tags[@backingInt(blk_body[blk_body.len - 1])] == .cond_br and
                    !opt.hasBrTargeting(blk_body[0 .. blk_body.len - 1], inst))
                    blk_body[blk_body.len - 1]
                else
                    null;
                if (split_cb) |cb_inst| {
                    try opt.collectScopeMods(blk_body[0 .. blk_body.len - 1], &child_mods, &child_fmods);
                    const cb = opt.air.unwrapCondBr(cb_inst);
                    if (opt.hasBrTargeting(cb.then_body, inst)) {
                        try opt.collectScopeMods(cb.then_body, &child_mods, &child_fmods);
                    } else {
                        try opt.collectScopeMods(cb.then_body, out_mods, out_field_mods);
                    }
                    if (opt.hasBrTargeting(cb.else_body, inst)) {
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

fn markDead(opt: *DataflowCtx, inst: Air.Inst.Index) void {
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

fn invalidateNonConstZestParams(opt: *const DataflowCtx, field_known: *FieldKnownMap) Allocator.Error!void {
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
    opt: *const DataflowCtx,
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

fn forwardBody(
    opt: *DataflowCtx,
    body: []const Air.Inst.Index,
    known: *KnownMap,
    last_store: *LastStoreMap,
    field_known: *FieldKnownMap,
    field_last_store: *FieldLastStoreMap,
    agg_field_known: *AggFieldKnownMap,
    mem_loads: *MemLoadMap,
) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body, 0..) |inst, bi| {
        const tag = tags[@backingInt(inst)];

        // First, rewrite all operands of `inst` through `repl`.
        air_walk.forEachOperand(opt, inst, rewriteOperandCallback);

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
                    mem_loads.clearRetainingCapacity();
                } else {
                    // Store to an unknown pointer: conservatively invalidate mutable Zest `.arg` caches.
                    // (`*const T` Zest params and non-escaped local struct `.alloc`s remain valid!)
                    try opt.invalidateNonConstZestParams(field_known);
                    mem_loads.clearRetainingCapacity();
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
                                    if (sp_ptr_ty.zigTypeTag(zcu) == .pointer and sp_ptr_ty.ptrInfo(zcu).packed_offset.bit_offset == 0) {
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
                if (ptr_ty.zigTypeTag(zcu) == .pointer and !ptr_ty.isVolatilePtr(zcu) and ty_op.ty.hasRuntimeBits(zcu)) {
                    const mk = opt.getMemLoadKey(ty_op.operand, ty_op.ty);
                    if (mem_loads.get(mk)) |cached_val| {
                        opt.repl[@backingInt(inst)] = cached_val;
                        opt.markDead(inst);
                        continue;
                    }
                    try mem_loads.put(opt.gpa, mk, inst.toRef());
                }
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
                    const mk: MemLoadKey = .{
                        .base = opt.resolve(bin.lhs),
                        .elem = opt.normalizeMemElem(bin.rhs),
                        .field = null,
                        .ty = val_ty.toIntern(),
                    };
                    if (mem_loads.get(mk)) |cached_val| {
                        opt.repl[@backingInt(inst)] = cached_val;
                        opt.markDead(inst);
                        continue;
                    }
                    try mem_loads.put(opt.gpa, mk, inst.toRef());
                }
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
                mem_loads.clearRetainingCapacity();
            },
            .block => {
                const blk_body = opt.air.unwrapBlock(inst).body;
                if (opt.canFlattenSingleExitBlock(inst, blk_body)) {
                    const last = blk_body[blk_body.len - 1];
                    opt.flattened_blocks.set(@backingInt(inst));
                    opt.markDead(last);
                    try opt.forwardBody(blk_body[0 .. blk_body.len - 1], known, last_store, field_known, field_last_store, agg_field_known, mem_loads);
                    // Rewrite the trailing `.br` operand through `repl` and bind `inst -> br_val`.
                    const br_val = opt.resolve(datas[@backingInt(last)].br.operand);
                    opt.repl[@backingInt(inst)] = br_val;
                    continue;
                }
                if (opt.canFlattenNoSelfExitBlock(inst, blk_body)) {
                    opt.flattened_blocks.set(@backingInt(inst));
                    opt.any_structural_change = true;
                    try opt.forwardBody(blk_body, known, last_store, field_known, field_last_store, agg_field_known, mem_loads);
                    break;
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
                var child_afknown = try agg_field_known.clone(opt.gpa);
                defer child_afknown.deinit(opt.gpa);
                var child_ml = try mem_loads.clone(opt.gpa);
                defer child_ml.deinit(opt.gpa);
                try opt.forwardBody(blk_body, &child_known, &child_last, &child_fknown, &child_flast, &child_afknown, &child_ml);
                if (try opt.tryFlattenEarlyExitBlock(inst, blk_body)) {
                    break;
                }
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| _ = known.remove(m);
                }
                try opt.applyScopeFieldMods(inst, field_known);
                if (opt.field_mods_in_scope.get(inst)) |fmods| {
                    if (fmods.has_unknown_write or fmods.keys.items.len > 0) mem_loads.clearRetainingCapacity();
                }
            },
            .dbg_inline_block => {
                const blk_body = opt.air.unwrapDbgBlock(inst).body;
                if (opt.strip_dbg_locals and opt.canFlattenSingleExitBlock(inst, blk_body)) {
                    const last = blk_body[blk_body.len - 1];
                    opt.flattened_blocks.set(@backingInt(inst));
                    opt.markDead(last);
                    try opt.forwardBody(blk_body[0 .. blk_body.len - 1], known, last_store, field_known, field_last_store, agg_field_known, mem_loads);
                    const br_val = opt.resolve(datas[@backingInt(last)].br.operand);
                    opt.repl[@backingInt(inst)] = br_val;
                    continue;
                }
                if (opt.strip_dbg_locals and opt.canFlattenNoSelfExitBlock(inst, blk_body)) {
                    opt.flattened_blocks.set(@backingInt(inst));
                    opt.any_structural_change = true;
                    try opt.forwardBody(blk_body, known, last_store, field_known, field_last_store, agg_field_known, mem_loads);
                    break;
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
                var child_afknown = try agg_field_known.clone(opt.gpa);
                defer child_afknown.deinit(opt.gpa);
                var child_ml = try mem_loads.clone(opt.gpa);
                defer child_ml.deinit(opt.gpa);
                try opt.forwardBody(blk_body, &child_known, &child_last, &child_fknown, &child_flast, &child_afknown, &child_ml);
                if (opt.strip_dbg_locals and try opt.tryFlattenEarlyExitBlock(inst, blk_body)) {
                    break;
                }
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| _ = known.remove(m);
                }
                try opt.applyScopeFieldMods(inst, field_known);
                if (opt.field_mods_in_scope.get(inst)) |fmods| {
                    if (fmods.has_unknown_write or fmods.keys.items.len > 0) mem_loads.clearRetainingCapacity();
                }
            },
            .loop => {
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                mem_loads.clearRetainingCapacity();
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
                var child_afknown = try agg_field_known.clone(opt.gpa);
                defer child_afknown.deinit(opt.gpa);
                var child_ml: MemLoadMap = .empty;
                defer child_ml.deinit(opt.gpa);
                try opt.forwardBody(opt.air.unwrapBlock(inst).body, &child_known, &child_last, &child_fknown, &child_flast, &child_afknown, &child_ml);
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
                        try opt.forwardBody(taken_body, known, last_store, field_known, field_last_store, agg_field_known, mem_loads);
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
                    var then_afknown = try agg_field_known.clone(opt.gpa);
                    defer then_afknown.deinit(opt.gpa);
                    var then_ml = try mem_loads.clone(opt.gpa);
                    defer then_ml.deinit(opt.gpa);
                    try opt.forwardBody(cb.then_body, &then_known, &then_last, &then_fknown, &then_flast, &then_afknown, &then_ml);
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
                    var else_afknown = try agg_field_known.clone(opt.gpa);
                    defer else_afknown.deinit(opt.gpa);
                    var else_ml = try mem_loads.clone(opt.gpa);
                    defer else_ml.deinit(opt.gpa);
                    try opt.forwardBody(cb.else_body, &else_known, &else_last, &else_fknown, &else_flast, &else_afknown, &else_ml);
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
                            try opt.folded_branches.put(opt.gpa, inst, matched);
                            opt.any_structural_change = true;
                            try opt.forwardBody(taken_body, known, last_store, field_known, field_last_store, agg_field_known, mem_loads);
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
                    var case_afknown = try agg_field_known.clone(opt.gpa);
                    defer case_afknown.deinit(opt.gpa);
                    var case_ml = try mem_loads.clone(opt.gpa);
                    defer case_ml.deinit(opt.gpa);
                    try opt.forwardBody(case.body, &case_known, &case_last, &case_fknown, &case_flast, &case_afknown, &case_ml);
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
                    try opt.forwardBody(eb, &else_known, &else_last, &else_fknown, &else_flast, &else_afknown, &else_ml);
                }
            },
            .loop_switch_br => {
                last_store.clearRetainingCapacity();
                field_last_store.clearRetainingCapacity();
                mem_loads.clearRetainingCapacity();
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
                    var case_afknown = try agg_field_known.clone(opt.gpa);
                    defer case_afknown.deinit(opt.gpa);
                    var case_ml: MemLoadMap = .empty;
                    defer case_ml.deinit(opt.gpa);
                    try opt.forwardBody(case.body, &case_known, &case_last, &case_fknown, &case_flast, &case_afknown, &case_ml);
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
                    var else_ml: MemLoadMap = .empty;
                    defer else_ml.deinit(opt.gpa);
                    try opt.forwardBody(eb, &else_known, &else_last, &else_fknown, &else_flast, &else_afknown, &else_ml);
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
                        opt.any_structural_change = true;
                        continue;
                    }
                }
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
                var else_afknown = try agg_field_known.clone(opt.gpa);
                defer else_afknown.deinit(opt.gpa);
                var else_ml = try mem_loads.clone(opt.gpa);
                defer else_ml.deinit(opt.gpa);
                try opt.forwardBody(try_else, &else_known, &else_last, &else_fknown, &else_flast, &else_afknown, &else_ml);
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
                var else_afknown = try agg_field_known.clone(opt.gpa);
                defer else_afknown.deinit(opt.gpa);
                var else_ml = try mem_loads.clone(opt.gpa);
                defer else_ml.deinit(opt.gpa);
                try opt.forwardBody(opt.air.unwrapTryPtr(inst).else_body, &else_known, &else_last, &else_fknown, &else_flast, &else_afknown, &else_ml);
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
            else => {
                // Algebraic identities on pure instructions.
                if (try fold.tryFoldAlgebraic(opt, inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                }
            },
        }
    }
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
    };
}

fn collectBranchTargets(
    opt: *const DataflowCtx,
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
    opt: *const DataflowCtx,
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
fn tryFlattenEarlyExitBlock(
    opt: *DataflowCtx,
    blk_inst: Air.Inst.Index,
    blk_body: []const Air.Inst.Index,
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
    if (opt.hasBrTargeting(blk_body[0 .. blk_body.len - 1], blk_inst)) return false;
    if (opt.hasBrTargeting(taken_body, blk_inst)) return false;

    var taken_targets: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer taken_targets.deinit(opt.gpa);
    try opt.collectBranchTargets(taken_body, &taken_targets);
    // Allowing `blk_inst` itself in `taken_targets` lets us drop `br(blk_inst)` from `dead_body`
    // because we are simultaneously flattening `blk_inst` away!
    try taken_targets.append(opt.gpa, blk_inst);

    var local_scopes: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer local_scopes.deinit(opt.gpa);
    if (try opt.deadBranchHasUncoveredOuterTarget(dead_body, &local_scopes, taken_targets.items)) {
        return false;
    }

    try opt.folded_branches.put(opt.gpa, last, if (take_then) .cond_then else .cond_else);
    opt.flattened_blocks.set(@backingInt(blk_inst));
    opt.any_structural_change = true;
    return true;
}

fn canSafelyDropDeadBranches(
    opt: *const DataflowCtx,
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

// ============================================================================
// Step 4: Write-only `.alloc` elimination
// ============================================================================

fn countLiveUsesBody(opt: *const DataflowCtx, body: []const Air.Inst.Index, use_counts: []u32) void {
    const tags = opt.air.instructions.items(.tag);
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) continue;
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (tags[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            opt.countLiveUsesBody(blk_body, use_counts);
            continue;
        }
        if (opt.folded_branches.get(inst)) |fb| {
            opt.countLiveUsesBody(opt.getFoldedBranchBody(inst, fb), use_counts);
            continue;
        }
        var ctx: struct { counts: []u32 } = .{ .counts = use_counts };
        air_walk.forEachOperandAir(opt.pt.zcu, opt.air, inst, &ctx, struct {
            fn cb(c: *@TypeOf(ctx), ref_ptr: *Air.Inst.Ref) void {
                if (ref_ptr.*.toIndexAllowNone()) |idx| {
                    if (@backingInt(idx) < c.counts.len) {
                        c.counts[@backingInt(idx)] += 1;
                    }
                }
            }
        }.cb);
        switch (tags[raw]) {
            .block, .loop => opt.countLiveUsesBody(opt.air.unwrapBlock(inst).body, use_counts),
            .dbg_inline_block => opt.countLiveUsesBody(opt.air.unwrapDbgBlock(inst).body, use_counts),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                opt.countLiveUsesBody(cb.then_body, use_counts);
                opt.countLiveUsesBody(cb.else_body, use_counts);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| opt.countLiveUsesBody(case.body, use_counts);
                const eb = it.elseBody();
                if (eb.len > 0) opt.countLiveUsesBody(eb, use_counts);
            },
            .@"try", .try_cold => opt.countLiveUsesBody(opt.air.unwrapTry(inst).else_body, use_counts),
            .try_ptr, .try_ptr_cold => opt.countLiveUsesBody(opt.air.unwrapTryPtr(inst).else_body, use_counts),
            else => {},
        }
    }
}

fn eliminateDeadLocalLoadsBody(opt: *DataflowCtx, body: []const Air.Inst.Index, use_counts: []const u32) void {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        const raw = @backingInt(inst);
        if (raw < opt.dead.bit_length and opt.dead.isSet(raw)) continue;
        if (raw < opt.flattened_blocks.bit_length and opt.flattened_blocks.isSet(raw)) {
            const blk_body = if (tags[raw] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            opt.eliminateDeadLocalLoadsBody(blk_body, use_counts);
            continue;
        }
        if (opt.folded_branches.get(inst)) |fb| {
            opt.eliminateDeadLocalLoadsBody(opt.getFoldedBranchBody(inst, fb), use_counts);
            continue;
        }
        switch (tags[raw]) {
            .aggregate_init => {
                if (use_counts[raw] == 0) opt.markDead(inst);
            },
            .load => {
                if (use_counts[raw] != 0) continue;
                const op_ref = datas[raw].ty_op.operand;
                const op_idx = op_ref.toIndexAllowNone() orelse continue;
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
            },
            .block, .loop => opt.eliminateDeadLocalLoadsBody(opt.air.unwrapBlock(inst).body, use_counts),
            .dbg_inline_block => opt.eliminateDeadLocalLoadsBody(opt.air.unwrapDbgBlock(inst).body, use_counts),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                opt.eliminateDeadLocalLoadsBody(cb.then_body, use_counts);
                opt.eliminateDeadLocalLoadsBody(cb.else_body, use_counts);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| opt.eliminateDeadLocalLoadsBody(case.body, use_counts);
                const eb = it.elseBody();
                if (eb.len > 0) opt.eliminateDeadLocalLoadsBody(eb, use_counts);
            },
            .@"try", .try_cold => opt.eliminateDeadLocalLoadsBody(opt.air.unwrapTry(inst).else_body, use_counts),
            .try_ptr, .try_ptr_cold => opt.eliminateDeadLocalLoadsBody(opt.air.unwrapTryPtr(inst).else_body, use_counts),
            else => {},
        }
    }
}

fn eliminateDeadLocalLoads(opt: *DataflowCtx) Allocator.Error!void {
    const inst_count = opt.air.instructions.len;
    if (inst_count == 0) return;

    const use_counts = try opt.gpa.alloc(u32, inst_count);
    defer opt.gpa.free(use_counts);
    @memset(use_counts, 0);

    opt.countLiveUsesBody(opt.air.getMainBody(), use_counts);
    opt.eliminateDeadLocalLoadsBody(opt.air.getMainBody(), use_counts);
}

fn isWriteOnlyAlloc(opt: *const DataflowCtx, alloc_idx: Air.Inst.Index) bool {
    const raw = @backingInt(alloc_idx);
    if (raw >= opt.remaining_loads.len) return false;
    return (opt.promotable.isSet(raw) or opt.field_promotable.isSet(raw)) and
        opt.remaining_loads[raw] == 0;
}

fn eliminateWriteOnlyAllocs(opt: *DataflowCtx, body: []const Air.Inst.Index, eliminated_any: *bool) void {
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
                } else if (opt.subword_ptr_of.get(inst)) |sp| {
                    if (opt.isWriteOnlyAlloc(sp.alloc)) {
                        opt.markDead(inst);
                    }
                }
            },
            .ptr_add, .slice_ptr, .slice_elem_ptr, .bit_cast => {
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
    opt: *DataflowCtx,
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
                air_walk.forEachOperandAir(opt.pt.zcu, opt.air, inst, ctx, markSliceLoadIneligibleCb);
            },
        }
    }
}

fn rewriteSliceLoadUsersBody(
    opt: *DataflowCtx,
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

fn scanU128UsesBody(
    opt: *const DataflowCtx,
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

        air_walk.forEachOperandAir(opt.pt.zcu, opt.air, inst, ctx, countU128UseCb);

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

fn markDefinedInLoop(opt: *const DataflowCtx, body: []const Air.Inst.Index, defined: *std.DynamicBitSetUnmanaged) void {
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

const LoopReadOnlyInfo = struct {
    is_readonly: bool,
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
    while (!isRefOutsideLoop(cur, defined)) {
        if (depth >= 4) return null;
        const idx = cur.toIndexAllowNone() orelse return null;
        if (opt.prepend_before.contains(idx)) return null;
        const tag = opt.air.instructions.items(.tag)[@backingInt(idx)];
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

fn licmBody(opt: *DataflowCtx, body: []const Air.Inst.Index) Allocator.Error!void {
    const body_copy = try opt.gpa.dupe(Air.Inst.Index, body);
    defer opt.gpa.free(body_copy);
    for (body_copy) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and
            (opt.dead.isSet(@backingInt(inst)) or opt.hoisted_set.isSet(@backingInt(inst)))) continue;
        opt.air.instructions = opt.air_instructions.slice();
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
                const ro_info: LoopReadOnlyInfo = .{
                    .is_readonly = if (loop_fmods) |fm| !fm.has_unknown_write else true,
                    .has_zest_param_write = has_zest_param_write,
                    .mods = if (loop_mods) |m| m.items else null,
                    .fmods = if (loop_fmods) |fm| fm.keys.items else null,
                };
                var always_executes = true;

                try opt.hoistFromLoopBody(loop_body, null, &defined, &hoisted_list, &hoisted_slice_ptrs, ro_info, &always_executes);
                if (hoisted_list.items.len > 0) {
                    try opt.hoisted_for_loop.put(opt.gpa, inst, hoisted_list);
                    opt.any_structural_change = true;
                } else {
                    hoisted_list.deinit(opt.gpa);
                }

                // Recurse into nested loops inside this loop (re-fetch body in case `air.extra` reallocated).
                try opt.licmBody(opt.air.unwrapBlock(inst).body);
            },
            .block => try opt.licmBody(opt.air.unwrapBlock(inst).body),
            .dbg_inline_block => try opt.licmBody(opt.air.unwrapDbgBlock(inst).body),
            .cond_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    try opt.licmBody(opt.getFoldedBranchBody(inst, fb));
                    continue;
                }
                try opt.licmBody(opt.air.unwrapCondBr(inst).then_body);
                try opt.licmBody(opt.air.unwrapCondBr(inst).else_body);
            },
            .switch_br, .loop_switch_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    try opt.licmBody(opt.getFoldedBranchBody(inst, fb));
                    continue;
                }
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
                for (bodies.items) |b| try opt.licmBody(b);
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
    opt: *DataflowCtx,
    body: []const Air.Inst.Index,
    enclosing_block: ?Air.Inst.Index,
    defined: *std.DynamicBitSetUnmanaged,
    hoisted_list: *std.ArrayListUnmanaged(Air.Inst.Index),
    hoisted_slice_ptrs: *std.AutoHashMapUnmanaged(Air.Inst.Ref, Air.Inst.Ref),
    ro_info: LoopReadOnlyInfo,
    always_executes: *bool,
) Allocator.Error!void {
    // Copy `body` because `cloneAddrChainToPreheader` may append to `air.extra` and reallocate it.
    const body_copy = try opt.gpa.dupe(Air.Inst.Index, body);
    defer opt.gpa.free(body_copy);
    for (body_copy) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and
            (opt.dead.isSet(@backingInt(inst)) or opt.hoisted_set.isSet(@backingInt(inst)))) continue;
        opt.air.instructions = opt.air_instructions.slice();
        const tag = opt.air.instructions.items(.tag)[@backingInt(inst)];

        // Read-only loop pointer-load LICM: hoist non-volatile `.load`s that unconditionally
        // execute on loop entry when no store inside the loop can alias the loaded address.
        if (tag == .load and always_executes.*) {
            if (opt.canHoistReadOnlyLoad(inst, defined, ro_info)) |addr_depth| {
                const orig_op = opt.air.instructions.items(.data)[@backingInt(inst)].ty_op.operand;
                const hoisted_ptr = try opt.cloneAddrChainToPreheader(orig_op, addr_depth, hoisted_list);
                opt.air.instructions = opt.air_instructions.slice();
                opt.air.instructions.items(.data)[@backingInt(inst)].ty_op.operand = hoisted_ptr;
                opt.hoisted_set.set(@backingInt(inst));
                defined.unset(@backingInt(inst));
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
            if (tag == .slice_elem_ptr or tag == .ptr_elem_ptr) {
                always_executes.* = false;
            }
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

        if (isLicmSafePure(tag) and !opt.prepend_before.contains(inst) and @backingInt(inst) < opt.hoisted_set.bit_length) {
            if (opt.allOperandsOutsideLoop(inst, defined)) {
                opt.hoisted_set.set(@backingInt(inst));
                defined.unset(@backingInt(inst));
                try hoisted_list.append(opt.gpa, inst);
                continue;
            }
        }
        switch (tag) {
            .block => try opt.hoistFromLoopBody(opt.air.unwrapBlock(inst).body, inst, defined, hoisted_list, hoisted_slice_ptrs, ro_info, always_executes),
            .dbg_inline_block => try opt.hoistFromLoopBody(opt.air.unwrapDbgBlock(inst).body, inst, defined, hoisted_list, hoisted_slice_ptrs, ro_info, always_executes),
            .loop => {
                always_executes.* = false;
                var nested_exec = false;
                try opt.hoistFromLoopBody(opt.air.unwrapBlock(inst).body, null, defined, hoisted_list, hoisted_slice_ptrs, ro_info, &nested_exec);
            },
            .cond_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    try opt.hoistFromLoopBody(opt.getFoldedBranchBody(inst, fb), enclosing_block, defined, hoisted_list, hoisted_slice_ptrs, ro_info, always_executes);
                    continue;
                }
                always_executes.* = false;
                var then_exec = false;
                var else_exec = false;
                try opt.hoistFromLoopBody(opt.air.unwrapCondBr(inst).then_body, enclosing_block, defined, hoisted_list, hoisted_slice_ptrs, ro_info, &then_exec);
                try opt.hoistFromLoopBody(opt.air.unwrapCondBr(inst).else_body, enclosing_block, defined, hoisted_list, hoisted_slice_ptrs, ro_info, &else_exec);
            },
            .switch_br, .loop_switch_br => {
                if (opt.folded_branches.get(inst)) |fb| {
                    try opt.hoistFromLoopBody(opt.getFoldedBranchBody(inst, fb), enclosing_block, defined, hoisted_list, hoisted_slice_ptrs, ro_info, always_executes);
                    continue;
                }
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
                    try opt.hoistFromLoopBody(b, enclosing_block, defined, hoisted_list, hoisted_slice_ptrs, ro_info, &case_exec);
                }
            },
            // Intentionally do NOT hoist out of cold error paths (`try` / `try_ptr` else_body):
            // hoisting cold-path computations into a hot loop preheader adds dead work and
            // register pressure on the common non-error path.
            .@"try", .try_cold, .try_ptr, .try_ptr_cold => {
                always_executes.* = false;
            },
            .br => {
                if (opt.air.instructions.items(.data)[@backingInt(inst)].br.block_inst != enclosing_block) {
                    always_executes.* = false;
                }
            },
            .repeat,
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
    }
}

fn allOperandsOutsideLoop(
    opt: *DataflowCtx,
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

fn isTerminatorTag(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        .br, .ret, .ret_safe, .ret_load, .unreach, .trap, .cond_br, .switch_br, .loop_switch_br, .loop, .repeat, .switch_dispatch => true,
        else => false,
    };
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
        if (@backingInt(inst) < opt.dead.bit_length and
            (opt.dead.isSet(@backingInt(inst)) or opt.hoisted_set.isSet(@backingInt(inst)))) continue;

        // If this is a flattened single-exit `.block` / `.dbg_inline_block`, splice its compacted body directly inline!
        if (@backingInt(inst) < opt.flattened_blocks.bit_length and
            opt.flattened_blocks.isSet(@backingInt(inst)))
        {
            const blk_body = if (opt.air.instructions.items(.tag)[@backingInt(inst)] == .dbg_inline_block)
                opt.air.unwrapDbgBlock(inst).body
            else
                opt.air.unwrapBlock(inst).body;
            try opt.buildCompactedBody(blk_body, out);
            if (out.items.len > 0 and isTerminatorTag(opt.air.instructions.items(.tag)[@backingInt(out.items[out.items.len - 1])])) {
                if (ti + 1 < tmp.len) opt.any_structural_change = true;
                break;
            }
            continue;
        }

        // If this is a folded constant `cond_br` or `switch_br`, splice its taken branch inline!
        if (opt.folded_branches.get(inst)) |fb| {
            try opt.buildCompactedBody(opt.getFoldedBranchBody(inst, fb), out);
            if (out.items.len > 0 and isTerminatorTag(opt.air.instructions.items(.tag)[@backingInt(out.items[out.items.len - 1])])) {
                if (ti + 1 < tmp.len) opt.any_structural_change = true;
                break;
            }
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
