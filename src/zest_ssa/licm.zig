//! Target-independent Alias Analysis (`BasicAA` + `nocapture`), Local Load-Forwarding/DSE,
//! Loop-Invariant Code Motion (LICM), and SSA-sound Loop Unswitching for ZestSSA (M8).
//!
//! 100% architecture-independent: operates solely on `ir.Func` + `cfg.Cfg`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const simplify_cfg = @import("simplify_cfg.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const SlotId = ir.SlotId;
const Opcode = ir.Opcode;
const ScalarType = ir.ScalarType;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;
const LoopId = cfg_mod.LoopId;
const NaturalLoop = cfg_mod.NaturalLoop;

pub const Stats = struct {
    loads_forwarded: u32 = 0,
    loads_promoted: u32 = 0,
    stores_sunk: u32 = 0,
    dead_stores_removed: u32 = 0,
    insts_hoisted: u32 = 0,
    loads_hoisted: u32 = 0,
    diamonds_hoisted: u32 = 0,
    loops_unswitched: u32 = 0,
    preheaders_created: u32 = 0,

    pub fn changedAny(self: Stats) bool {
        return self.loads_forwarded > 0 or
            self.loads_promoted > 0 or
            self.stores_sunk > 0 or
            self.dead_stores_removed > 0 or
            self.insts_hoisted > 0 or
            self.loads_hoisted > 0 or
            self.diamonds_hoisted > 0 or
            self.loops_unswitched > 0 or
            self.preheaders_created > 0;
    }

    pub fn cfgChanged(self: Stats) bool {
        return self.diamonds_hoisted > 0 or
            self.loops_unswitched > 0 or
            self.preheaders_created > 0 or
            self.stores_sunk > 0;
    }
};

/// Abstract memory base object for SSA pointer origin tracking.
///
/// `param` stores the entry block parameter index (`0..bb0.params.len-1`) directly so Core
/// Zest `param_const_ro_mask` / `param_mut_noalias_mask` lookups take a single O(1) bit test
/// with zero auxiliary lookup tables.
pub const BaseObj = union(enum) {
    slot: SlotId,
    param: u32,
    sym: struct { kind: ir.SymKind, id: u32 },
    arg_area: u32,
    call_area: u32,
    unknown: InstId,

    pub fn eql(a: BaseObj, b: BaseObj) bool {
        return switch (a) {
            .slot => |s| b == .slot and b.slot == s,
            .param => |p| b == .param and b.param == p,
            .sym => |s| b == .sym and b.sym.kind == s.kind and b.sym.id == s.id,
            .arg_area => |x| b == .arg_area and b.arg_area == x,
            .call_area => |x| b == .call_area and b.call_area == x,
            .unknown => |u| b == .unknown and b.unknown == u,
        };
    }
};

pub const PtrOrigin = struct {
    base: BaseObj,
    off: ?i64 = null,
    /// When `off == null` and `has_range == true`, the pointer lies within the proven
    /// non-negative, wrap-free byte interval `[min_off, max_off]` relative to `base`.
    min_off: i64 = 0,
    max_off: i64 = 0,
    has_range: bool = false,
};

const ByteRange = struct {
    lo: i128,
    hi: i128,
};

pub const OffsetRange = struct {
    min: u64,
    max: u64,
};

/// Upper bound on byte offsets allowed in non-negative range disjointness proofs.
/// On 64-bit targets, capping at 2^47 guarantees `base + off` cannot wrap the 64-bit
/// address space across canonical memory; on 32-bit targets, capping at `maxInt(i32)`
/// guarantees no 32-bit address wraparound.
pub inline fn maxNoWrapOffset(ptr_bits: u8) u64 {
    return if (ptr_bits == 32) std.math.maxInt(i32) else (@as(u64, 1) << 47);
}

/// Computes a conservative non-negative, overflow-free byte range `[min, max]` for an
/// integer offset expression (bounded to depth 6, zero heap allocation).
///
/// Matches: non-negative `iconst`, `zext` from `<= 32`-bit integers, `sext` whose input
/// is itself proven non-negative, `bit_and` with a non-negative constant mask, `lshr`,
/// `urem` by a non-zero constant, and checked `shl`/`mul`/`add` over bounded sub-expressions.
pub fn nonNegBoundedRange(func: *const Func, id: InstId, depth: u8) ?OffsetRange {
    if (depth >= 6 or id == .none or id.index() >= func.insts.items.len) return null;
    const cap = maxNoWrapOffset(func.target.ptr_bits);
    const inst = func.instConst(id);
    const bits = inst.ty.bitSize(func.target);
    if (!inst.ty.isInt() or bits == 0 or bits > 64) return null;
    const bit_mask: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    const ty_max: u64 = @min(bit_mask, cap);

    return switch (inst.op) {
        .iconst => blk: {
            const v = inst.data.imm64 & bit_mask;
            if (v > ty_max) break :blk null;
            break :blk .{ .min = v, .max = v };
        },
        .zext => blk: {
            const src_id = inst.data.un.a;
            if (src_id == .none or src_id.index() >= func.insts.items.len) break :blk null;
            const src_bits = func.instConst(src_id).ty.bitSize(func.target);
            if (src_bits == 0 or src_bits > 32) break :blk null;
            if (nonNegBoundedRange(func, src_id, depth + 1)) |sub| {
                if (sub.max <= ty_max) break :blk sub;
            }
            const smax = (@as(u64, 1) << @intCast(src_bits)) - 1;
            if (smax > ty_max) break :blk null;
            break :blk .{ .min = 0, .max = smax };
        },
        .sext => blk: {
            // Only accept `sext` when its input is itself proven non-negative within the
            // source type's signed positive half (so sign extension cannot turn it negative).
            const src_id = inst.data.un.a;
            if (src_id == .none or src_id.index() >= func.insts.items.len) break :blk null;
            const src_bits = func.instConst(src_id).ty.bitSize(func.target);
            if (src_bits == 0 or src_bits > 64) break :blk null;
            const src_signed_max: u64 = (@as(u64, 1) << @intCast(src_bits - 1)) - 1;
            const sub = nonNegBoundedRange(func, src_id, depth + 1) orelse break :blk null;
            if (sub.max > src_signed_max or sub.max > ty_max) break :blk null;
            break :blk sub;
        },
        .shr_u => blk: {
            const sh_i = func.instConst(inst.data.bin.b);
            if (sh_i.op != .iconst) break :blk null;
            const sh = sh_i.data.imm64 & bit_mask;
            if (sh >= bits) break :blk null;
            if (nonNegBoundedRange(func, inst.data.bin.a, depth + 1)) |r| {
                const hi = r.max >> @intCast(sh);
                if (hi <= ty_max) break :blk .{ .min = r.min >> @intCast(sh), .max = hi };
            }
            const hi = bit_mask >> @intCast(sh);
            if (hi > ty_max) break :blk null;
            break :blk .{ .min = 0, .max = hi };
        },
        .rem_u => blk: {
            const mod_i = func.instConst(inst.data.bin.b);
            if (mod_i.op != .iconst) break :blk null;
            const m = mod_i.data.imm64 & bit_mask;
            if (m == 0) break :blk null;
            const hi = m - 1;
            if (hi > ty_max) break :blk null;
            break :blk .{ .min = 0, .max = hi };
        },
        .bit_and => blk: {
            const a = func.instConst(inst.data.bin.a);
            const b = func.instConst(inst.data.bin.b);
            if (b.op == .iconst) {
                const m = b.data.imm64 & bit_mask;
                if (m <= ty_max) break :blk .{ .min = 0, .max = m };
            }
            if (a.op == .iconst) {
                const m = a.data.imm64 & bit_mask;
                if (m <= ty_max) break :blk .{ .min = 0, .max = m };
            }
            break :blk null;
        },
        .shl => blk: {
            const sh_i = func.instConst(inst.data.bin.b);
            if (sh_i.op != .iconst) break :blk null;
            const sh = sh_i.data.imm64 & bit_mask;
            if (sh >= bits or sh > 31) break :blk null;
            const scale: u64 = @as(u64, 1) << @intCast(sh);
            const r = nonNegBoundedRange(func, inst.data.bin.a, depth + 1) orelse break :blk null;
            const hi = std.math.mul(u64, r.max, scale) catch break :blk null;
            if (hi > ty_max) break :blk null;
            const lo = r.min * scale;
            break :blk .{ .min = lo, .max = hi };
        },
        .mul => blk: {
            const a_i = func.instConst(inst.data.bin.a);
            const b_i = func.instConst(inst.data.bin.b);
            var c: u64 = 0;
            var other: InstId = .none;
            if (b_i.op == .iconst) {
                c = b_i.data.imm64 & bit_mask;
                other = inst.data.bin.a;
            } else if (a_i.op == .iconst) {
                c = a_i.data.imm64 & bit_mask;
                other = inst.data.bin.b;
            } else break :blk null;
            if (c == 0 or c > ty_max) break :blk null;
            const r = nonNegBoundedRange(func, other, depth + 1) orelse break :blk null;
            const hi = std.math.mul(u64, r.max, c) catch break :blk null;
            if (hi > ty_max) break :blk null;
            const lo = r.min * c;
            break :blk .{ .min = lo, .max = hi };
        },
        .add => blk: {
            const ra = nonNegBoundedRange(func, inst.data.bin.a, depth + 1) orelse break :blk null;
            const rb = nonNegBoundedRange(func, inst.data.bin.b, depth + 1) orelse break :blk null;
            const hi = std.math.add(u64, ra.max, rb.max) catch break :blk null;
            if (hi > ty_max) break :blk null;
            const lo = ra.min + rb.min;
            break :blk .{ .min = lo, .max = hi };
        },
        else => null,
    };
}

/// Converts a `PtrOrigin` plus `(off, size)` into a wrap-free non-negative byte interval
/// `[lo, hi)` when proven bounded within `[0, maxNoWrapOffset(ptr_bits)]`.
fn originByteRange(o: PtrOrigin, off: i32, size: u32, ptr_bits: u8) ?ByteRange {
    const cap: i128 = @intCast(maxNoWrapOffset(ptr_bits));
    const min_base: i128 = if (o.off) |v|
        @as(i128, v)
    else if (o.has_range)
        @as(i128, o.min_off)
    else
        return null;
    const max_base: i128 = if (o.off) |v|
        @as(i128, v)
    else if (o.has_range)
        @as(i128, o.max_off)
    else
        return null;
    const lo = min_base + @as(i128, off);
    const hi = max_base + @as(i128, off) + @as(i128, size);
    if (lo < 0 or hi < lo or hi > cap) return null;
    return .{ .lo = lo, .hi = hi };
}

/// Function-wide pointer-origin, capture, and Core Zest alias/immutability analysis context.
///
/// Computes flat dense arrays (`origins`, `slot_captured`, `slot_is_arg_area`) in one RPO
/// pass and snapshots `Func`'s Core Zest borrow bitmasks so hot-path alias/clobber queries
/// execute in O(1) with zero pointer chasing.
pub const AliasCtx = struct {
    origins: []PtrOrigin,
    slot_captured: []bool,
    slot_is_arg_area: []bool,
    zest_verified: bool,
    param_const_ro_mask: u64,
    param_mut_noalias_mask: u64,
    ptr_bits: u8 = 64,

    pub fn compute(gpa: Allocator, func: *const Func, cfg: *const Cfg) Allocator.Error!AliasCtx {
        const num_insts = func.insts.items.len;
        const num_slots = func.slots.items.len;

        const origins = try gpa.alloc(PtrOrigin, num_insts);
        errdefer gpa.free(origins);
        for (origins, 0..) |*o, i| {
            o.* = .{ .base = .{ .unknown = InstId.fromIndex(@intCast(i)) }, .off = 0 };
        }

        const slot_captured = try gpa.alloc(bool, num_slots);
        errdefer gpa.free(slot_captured);
        const slot_is_arg_area = try gpa.alloc(bool, num_slots);
        errdefer gpa.free(slot_is_arg_area);
        for (func.slots.items, 0..) |slot, si| {
            slot_captured[si] = slot.escaped or slot.is_arg_area;
            slot_is_arg_area[si] = slot.is_arg_area;
        }

        // Compute pointer origins in RPO order (entry params + instructions).
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| {
                const inst = func.instConst(pid);
                if (inst.ty == .ptr) {
                    if (bid.index() == 0) {
                        origins[pid.index()] = .{ .base = .{ .param = inst.data.param_index }, .off = 0 };
                    } else {
                        origins[pid.index()] = .{ .base = .{ .unknown = pid }, .off = 0 };
                    }
                }
            }
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                if (inst.ty != .ptr) continue;
                origins[iid.index()] = switch (inst.op) {
                    .stack_addr => .{
                        .base = .{ .slot = inst.data.slot_off.slot },
                        .off = @intCast(inst.data.slot_off.off),
                    },
                    .sym_addr => .{
                        .base = .{ .sym = .{ .kind = inst.data.sym.kind, .id = inst.data.sym.id } },
                        .off = 0,
                    },
                    .arg_addr => .{
                        .base = .{ .arg_area = inst.data.param_index },
                        .off = 0,
                    },
                    .call_arg_addr => .{
                        .base = .{ .call_area = inst.data.param_index },
                        .off = 0,
                    },
                    .ptr_add => blk: {
                        const base_orig = origins[inst.data.bin.a.index()];
                        const off_inst = func.instConst(inst.data.bin.b);
                        const new_off: ?i64 = if (base_orig.off != null and off_inst.op == .iconst) off_b: {
                            const delta: i64 = if (func.target.ptr_bits == 32)
                                @as(i32, @bitCast(@as(u32, @truncate(off_inst.data.imm64))))
                            else
                                @bitCast(off_inst.data.imm64);
                            const sum = std.math.add(i64, base_orig.off.?, delta) catch break :off_b null;
                            if (func.target.ptr_bits == 32 and (sum < std.math.minInt(i32) or sum > std.math.maxInt(i32))) {
                                break :off_b null;
                            }
                            break :off_b sum;
                        } else null;
                        if (new_off != null) {
                            break :blk .{ .base = base_orig.base, .off = new_off };
                        }
                        const cap = maxNoWrapOffset(func.target.ptr_bits);
                        const base_min: ?i64 = if (base_orig.off) |v|
                            (if (v >= 0 and @as(u64, @intCast(v)) <= cap) v else null)
                        else if (base_orig.has_range)
                            base_orig.min_off
                        else
                            null;
                        const base_max: ?i64 = if (base_orig.off) |v| v else if (base_orig.has_range) base_orig.max_off else null;
                        if (base_min != null and base_max != null) {
                            if (nonNegBoundedRange(func, inst.data.bin.b, 0)) |off_r| {
                                const min_sum = std.math.add(i64, base_min.?, @intCast(off_r.min)) catch break :blk .{ .base = base_orig.base, .off = null };
                                const max_sum = std.math.add(i64, base_max.?, @intCast(off_r.max)) catch break :blk .{ .base = base_orig.base, .off = null };
                                if (min_sum >= 0 and @as(u64, @intCast(max_sum)) <= cap) {
                                    break :blk .{
                                        .base = base_orig.base,
                                        .off = null,
                                        .min_off = min_sum,
                                        .max_off = max_sum,
                                        .has_range = true,
                                    };
                                }
                            }
                        }
                        break :blk .{ .base = base_orig.base, .off = null };
                    },
                    else => .{ .base = .{ .unknown = iid }, .off = 0 },
                };
            }
        }

        // Compute conservative `slot_captured` across all reachable blocks.
        const CapCtx = struct {
            origins: []const PtrOrigin,
            captured: []bool,

            fn mark(c: *@This(), op_id: InstId) error{}!void {
                if (op_id == .none) return;
                if (c.origins[op_id.index()].base == .slot) {
                    c.captured[c.origins[op_id.index()].base.slot.index()] = true;
                }
            }
        };
        var cap_ctx: CapCtx = .{ .origins = origins, .captured = slot_captured };

        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                switch (inst.op) {
                    .block_param, .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .tls_addr, .arg_addr, .call_arg_addr, .ret_addr, .a64_isb, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_cp_async_ctl, .trap, .unreach => {},
                    .asm_barrier, .a64_xpaclri, .a64_capture_context => try cap_ctx.mark(inst.data.un.a),
                    .ptr_add => {
                        // Base pointer derivation does not capture; offset cannot be a slot ptr.
                        try cap_ctx.mark(inst.data.bin.b);
                    },
                    .load => {},
                    .icmp => {
                        // Only null checks (`p == 0` / `p != 0`) are non-capturing; comparing a pointer
                        // against another pointer or non-zero address leaks its identity and captures it.
                        const a = inst.data.icmp.a;
                        const b = inst.data.icmp.b;
                        const a_zero = func.instConst(a).op == .iconst and func.instConst(a).data.imm64 == 0;
                        const b_zero = func.instConst(b).op == .iconst and func.instConst(b).data.imm64 == 0;
                        const is_null_check = (inst.data.icmp.cond == .eq or inst.data.icmp.cond == .ne) and (a_zero or b_zero);
                        if (!is_null_check) {
                            try cap_ctx.mark(a);
                            try cap_ctx.mark(b);
                        }
                    },
                    .store => {
                        // Destination address does not capture; stored VALUE does!
                        try cap_ctx.mark(inst.data.store.val);
                    },
                    .memcpy, .memmove => {
                        // Copying to/from a slot does not capture its address.
                    },
                    .memset => {},
                    .call => {
                        const args = func.extraInsts(inst.data.call.args);
                        const nc = inst.data.call.nocapture_mask;
                        for (args, 0..) |arg_id, ai| {
                            const is_nc = ai < 32 and ((nc & (@as(u32, 1) << @intCast(ai))) != 0);
                            if (!is_nc) try cap_ctx.mark(arg_id);
                        }
                    },
                    else => {
                        try func.forEachOperand(inst, &cap_ctx, error{}, CapCtx.mark);
                    },
                }
            }
        }

        return .{
            .origins = origins,
            .slot_captured = slot_captured,
            .slot_is_arg_area = slot_is_arg_area,
            .zest_verified = func.zest_verified,
            .param_const_ro_mask = if (func.zest_verified) func.param_const_ro_mask else 0,
            .param_mut_noalias_mask = if (func.zest_verified) func.param_mut_noalias_mask else 0,
            .ptr_bits = func.target.ptr_bits,
        };
    }

    pub fn deinit(self: *AliasCtx, gpa: Allocator) void {
        gpa.free(self.origins);
        gpa.free(self.slot_captured);
        gpa.free(self.slot_is_arg_area);
    }

    /// Returns true iff entry parameter `param_idx` is a deeply interior-immutable
    /// `*const T` / `[]const T` in a Core Zest verified function.
    pub inline fn isConstRoParam(self: *const AliasCtx, param_idx: u32) bool {
        return self.zest_verified and param_idx < 64 and
            ((self.param_const_ro_mask & (@as(u64, 1) << @intCast(param_idx))) != 0);
    }

    /// Returns true iff entry parameter `param_idx` is an exclusive mutable `*T` / `[]T`
    /// or `sret` pointer in a Core Zest verified function.
    pub inline fn isMutNoaliasParam(self: *const AliasCtx, param_idx: u32) bool {
        return self.zest_verified and param_idx < 64 and
            ((self.param_mut_noalias_mask & (@as(u64, 1) << @intCast(param_idx))) != 0);
    }

    /// Returns true iff `ptr` derives from a deeply interior-immutable `*const T` / `[]const T`
    /// Returns `true` if `ptr` provably points into immutable read-only storage:
    /// either a compiler-emitted `.uav` constant (`.rodata`, always immutable even
    /// outside Core Zest) or a deeply interior-immutable `*const T`/`[]const T`
    /// entry parameter of a Core Zest verified function.
    pub fn isConstRoPtr(self: *const AliasCtx, ptr: InstId) bool {
        if (ptr.index() >= self.origins.len) return false;
        const orig = self.origins[ptr.index()];
        if (orig.base == .sym and orig.base.sym.kind == .uav) return true;
        if (!self.zest_verified) return false;
        return orig.base == .param and self.isConstRoParam(orig.base.param);
    }

    /// Returns `true` if memory access `(ptr_a + off_a, size_a)` may alias `(ptr_b + off_b, size_b)`.
    /// Conservative: returns `false` ONLY when mathematically proven disjoint!
    pub fn mayAlias(
        self: *const AliasCtx,
        ptr_a: InstId,
        off_a: i32,
        size_a: u32,
        ptr_b: InstId,
        off_b: i32,
        size_b: u32,
    ) bool {
        if (size_a == 0 or size_b == 0) return false;
        if (ptr_a.index() >= self.origins.len or ptr_b.index() >= self.origins.len) return true;
        const oa = self.origins[ptr_a.index()];
        const ob = self.origins[ptr_b.index()];

        if (oa.base.eql(ob.base)) {
            if (oa.off != null and ob.off != null) {
                const a0: i128 = @as(i128, oa.off.?) + @as(i128, off_a);
                const b0: i128 = @as(i128, ob.off.?) + @as(i128, off_b);
                const a1: i128 = a0 + @as(i128, size_a);
                const b1: i128 = b0 + @as(i128, size_b);
                return a0 < b1 and b0 < a1;
            }
            if (originByteRange(oa, off_a, size_a, self.ptr_bits)) |ra| {
                if (originByteRange(ob, off_b, size_b, self.ptr_bits)) |rb| {
                    return ra.lo < rb.hi and rb.lo < ra.hi;
                }
            }
            return true;
        }

        // Distinct base objects:
        if (oa.base == .slot and ob.base == .slot) return false;
        if (oa.base == .slot and !self.slot_captured[oa.base.slot.index()]) return false;
        if (ob.base == .slot and !self.slot_captured[ob.base.slot.index()]) return false;
        if ((oa.base == .sym and (ob.base == .arg_area or ob.base == .call_area)) or
            (ob.base == .sym and (oa.base == .arg_area or oa.base == .call_area)))
        {
            return false;
        }

        if (self.zest_verified) {
            // 1. Exclusive mutable borrow (`*T`, `[]T`, `sret`) cannot alias any other entry param.
            if (oa.base == .param and ob.base == .param) {
                if (self.isMutNoaliasParam(oa.base.param) or self.isMutNoaliasParam(ob.base.param)) {
                    return false;
                }
            }
            // 2. Entry pointer parameter (`mut_noalias` or `const_ro`) cannot alias a local
            //    callee stack frame slot (`!is_arg_area`), which did not exist in the caller.
            if (oa.base == .param and ob.base == .slot and
                (self.isMutNoaliasParam(oa.base.param) or self.isConstRoParam(oa.base.param)) and
                !self.slot_is_arg_area[ob.base.slot.index()])
            {
                return false;
            }
            if (ob.base == .param and oa.base == .slot and
                (self.isMutNoaliasParam(ob.base.param) or self.isConstRoParam(ob.base.param)) and
                !self.slot_is_arg_area[oa.base.slot.index()])
            {
                return false;
            }
            // 3. Exclusive mutable borrow (`mut_noalias`, which excludes `std.atomic.Value` and
            //    `std.zest.Mutex`) cannot alias any global symbol (`.sym`): Core Zest forbids
            //    mutable globals of all other types and forbids mutating `const` globals.
            if (oa.base == .param and ob.base == .sym and self.isMutNoaliasParam(oa.base.param)) {
                return false;
            }
            if (ob.base == .param and oa.base == .sym and self.isMutNoaliasParam(ob.base.param)) {
                return false;
            }
        }
        return true;
    }

    /// Returns `true` if a non-volatile, non-atomic store to `(store_ptr + store_off, store_size)`
    /// may modify the bytes read by `(load_ptr + load_off, load_size)` with `load_flags`.
    ///
    /// Why separate from symmetric `mayAlias`: two `const_ro` params (or a `const_ro` param and
    /// an unknown read pointer) can legitimately overlap, so `mayAlias` stays `true`, whereas a
    /// non-atomic store in a `zest_verified` function can never mutate a deeply interior-immutable
    /// `*const T` / `[]const T` parameter.
    pub fn mayStoreClobber(
        self: *const AliasCtx,
        store_ptr: InstId,
        store_off: i32,
        store_size: u32,
        load_ptr: InstId,
        load_off: i32,
        load_size: u32,
        load_flags: ir.MemFlags,
    ) bool {
        if (load_flags.is_volatile or load_flags.is_atomic) return true;
        if (self.isConstRoPtr(load_ptr)) return false;
        return self.mayAlias(store_ptr, store_off, store_size, load_ptr, load_off, load_size);
    }

    /// Returns `true` if `call_inst` (`.call` or `.call_indirect`) may modify the bytes read by
    /// `(load_ptr + load_off, load_size)` with `load_flags`.
    ///
    /// Returns `false` when:
    /// - `load_ptr` is a deeply interior-immutable `*const T` / `[]const T` param in a
    ///   `zest_verified` function (and the load is neither volatile nor atomic), OR
    /// - `load_ptr` is an uncaptured local `StackSlot` that is NOT passed as an argument to
    ///   `call_inst`. Inspecting `call_inst`'s own arguments prevents miscompilation when a
    ///   `nocapture` call mutates `&x` directly while still preserving `x` across later unrelated calls.
    pub fn mayCallClobber(
        self: *const AliasCtx,
        func: *const Func,
        call_inst: *const Inst,
        load_ptr: InstId,
        load_off: i32,
        load_size: u32,
        load_flags: ir.MemFlags,
    ) bool {
        _ = load_off;
        _ = load_size;
        if (load_flags.is_volatile or load_flags.is_atomic) return true;
        if (self.isConstRoPtr(load_ptr)) return false;
        if (load_ptr.index() >= self.origins.len) return true;
        const base = self.origins[load_ptr.index()].base;
        if (base == .slot and !self.slot_captured[base.slot.index()]) {
            const args = func.extraInsts(call_inst.data.call.args);
            for (args) |arg_id| {
                if (arg_id.index() >= self.origins.len) return true;
                const ab = self.origins[arg_id.index()].base;
                if (ab == .slot and ab.slot == base.slot) return true;
            }
            return false;
        }
        return true;
    }

    pub fn sameExactLoc(
        self: *const AliasCtx,
        ptr_a: InstId,
        off_a: i32,
        ptr_b: InstId,
        off_b: i32,
    ) bool {
        if (ptr_a == ptr_b and off_a == off_b) return true;
        if (ptr_a.index() >= self.origins.len or ptr_b.index() >= self.origins.len) return false;
        const oa = self.origins[ptr_a.index()];
        const ob = self.origins[ptr_b.index()];
        if (!oa.base.eql(ob.base)) return false;
        if (oa.off == null or ob.off == null) return false;
        const a0: i128 = @as(i128, oa.off.?) + @as(i128, off_a);
        const b0: i128 = @as(i128, ob.off.?) + @as(i128, off_b);
        return a0 == b0;
    }

    pub fn exactByteDelta(
        self: *const AliasCtx,
        base_ptr: InstId,
        base_off: i32,
        sub_ptr: InstId,
        sub_off: i32,
    ) ?i128 {
        if (base_ptr == sub_ptr) {
            return @as(i128, sub_off) - @as(i128, base_off);
        }
        if (base_ptr.index() >= self.origins.len or sub_ptr.index() >= self.origins.len) return null;
        const oa = self.origins[base_ptr.index()];
        const ob = self.origins[sub_ptr.index()];
        if (!oa.base.eql(ob.base)) return null;
        if (oa.off == null or ob.off == null) return null;
        const a0: i128 = @as(i128, oa.off.?) + @as(i128, base_off);
        const b0: i128 = @as(i128, ob.off.?) + @as(i128, sub_off);
        return b0 - a0;
    }
};

/// Runs M8 passes on `func`:
/// 1. Local redundant load forwarding & dead store elimination (BasicAA + nocapture)
/// 2. Innermost-first Loop-Invariant Code Motion (pure ops, expensive consts, alias-free loads)
/// 3. SSA-sound Loop Unswitching on loop-invariant `br_if` conditions
pub fn run(gpa: Allocator, func: *Func, cfg_ptr: *Cfg) Allocator.Error!Stats {
    var stats: Stats = .{};
    if (func.blocks.items.len == 0) return stats;

    // 1. Local redundant load forwarding & dead store elimination.
    {
        var aa = try AliasCtx.compute(gpa, func, cfg_ptr);
        defer aa.deinit(gpa);
        try runLocalMemOpt(gpa, func, cfg_ptr, &aa, &stats);
    }

    // 2. Ensure dedicated preheaders for single-entry natural loops before LICM & scalar
    //    promotion. Per-loop single-entry checks inside `ensureLoopPreheaders` guarantee
    //    soundness even when an unrelated part of the function (e.g. a labeled-switch state
    //    machine like `std.zig.Tokenizer.next`) contains an irreducible cycle.
    if (cfg_ptr.loops.len > 0 and cfg_ptr.loops.len <= 64) {
        if (try ensureLoopPreheaders(gpa, func, cfg_ptr, &stats)) {
            cfg_ptr.deinit(gpa);
            cfg_ptr.* = try Cfg.compute(gpa, func);
        }
    }

    // 3. LICM over single-entry natural loops (innermost-first), fault-safe pure multi-block
    //    diamond hoisting (e.g. `HashMap.capacity()`), and loop-carried scalar promotion
    //    (hoisting header loads and, when alias-free & exit-dominated, sinking stores to exits).
    if (cfg_ptr.loops.len > 0) {
        const prev_hoisted = stats.loads_hoisted;
        const prev_promoted = stats.loads_promoted;
        try runLicm(gpa, func, cfg_ptr, &stats);
        if (!cfg_ptr.is_irreducible and try hoistPureDiamonds(gpa, func, cfg_ptr, &stats)) {
            // Re-run scalar LICM immediately so instructions consuming the hoisted diamond
            // result (e.g. `zext(cap)` / `end = metadata + cap`) move to the new preheader
            // and expose loop-invariant conditions to loop unswitching in the same pass.
            try runLicm(gpa, func, cfg_ptr, &stats);
        }
        var promote_rounds: usize = 0;
        while (promote_rounds < 4) : (promote_rounds += 1) {
            if (!try promoteLoopMemory(gpa, func, cfg_ptr, &stats)) break;
            cfg_ptr.deinit(gpa);
            cfg_ptr.* = try Cfg.compute(gpa, func);
        }
        // Forward newly hoisted/preheader loads against dominating stores in the same preheader block!
        if (stats.loads_hoisted > prev_hoisted or stats.loads_promoted > prev_promoted) {
            var aa = try AliasCtx.compute(gpa, func, cfg_ptr);
            defer aa.deinit(gpa);
            try runLocalMemOpt(gpa, func, cfg_ptr, &aa, &stats);
        }
    }

    // 4. Loop Unswitching on loop-invariant `br_if` conditions (bounded by non-cold block
    //    count so ReleaseSafe cold panic blocks don't block unswitching hot loops).
    if (cfg_ptr.loops.len > 0 and !cfg_ptr.is_irreducible and func.blocks.items.len <= 512) {
        var hot_blocks: usize = 0;
        for (func.blocks.items) |*blk| {
            const is_cold = if (blk.terminator()) |tid| blk_c: {
                const top = func.instConst(tid).op;
                break :blk_c (top == .trap or top == .unreach);
            } else false;
            if (!is_cold) hot_blocks += 1;
        }
        if (hot_blocks <= 180) {
            const unswitched = try runLoopUnswitch(gpa, func, cfg_ptr, &stats);
            if (unswitched) {
                cfg_ptr.deinit(gpa);
                cfg_ptr.* = try Cfg.compute(gpa, func);
            }
        }
    }

    return stats;
}

const MemEntry = struct {
    ptr: InstId,
    off: i32,
    size: u32,
    ty: ScalarType,
    val: InstId,
    /// Non-`.none` if this entry was created by a store that has not yet been read.
    dead_store_candidate: InstId = .none,
};

/// Returns true iff `bid` contains an ordering barrier (volatile or atomic load/store)
/// that blocks all cross-block load forwarding through `bid`. Non-atomic calls, stores,
/// and bulk memory ops are checked per-location in `blockMayClobberLoc` so `const_ro`
/// parameters and uncaptured local slots can forward across intervening calls.
fn blockHasHardBarrier(func: *const Func, bid: BlockId) bool {
    const blk = func.blockConst(bid);
    for (blk.insts.items) |iid| {
        const inst = func.instConst(iid);
        switch (inst.op) {
            .load => if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return true,
            .vload_ext => if (inst.data.vload_ext.flags.is_volatile or inst.data.vload_ext.flags.is_atomic) return true,
            .store => if (inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic) return true,
            .memcpy, .memmove, .memset => if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return true,
            .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => return true,
            else => {},
        }
    }
    return false;
}

/// Returns true iff any instruction in `bid` may clobber a non-volatile, non-atomic load
/// at `(ptr + off, size)` according to `aa`.
fn blockMayClobberLoc(
    func: *const Func,
    aa: *const AliasCtx,
    bid: BlockId,
    ptr: InstId,
    off: i32,
    size: u32,
) bool {
    const blk = func.blockConst(bid);
    for (blk.insts.items) |iid| {
        const inst = func.instConst(iid);
        switch (inst.op) {
            .store => {
                if (inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic) return true;
                const val_size = func.instConst(inst.data.store.val).ty.byteSize(func.target);
                if (aa.mayStoreClobber(inst.data.store.ptr, inst.data.store.off, val_size, ptr, off, size, .{})) {
                    return true;
                }
            },
            .call, .call_indirect => {
                if (aa.mayCallClobber(func, inst, ptr, off, size, .{})) return true;
            },
            .memcpy, .memmove, .memset => {
                if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return true;
                if (!aa.isConstRoPtr(ptr)) return true;
            },
            .load => if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return true,
            .vload_ext => if (inst.data.vload_ext.flags.is_volatile or inst.data.vload_ext.flags.is_atomic) return true,
            .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => return true,
            else => {},
        }
    }
    return false;
}

/// Collects all blocks strictly on paths from `idom` (strictly dominating `bid`) to `bid`
/// (including `bid` itself if `bid` is reachable backward from `preds(bid)` via a loop backedge).
/// Returns `null` if any intervening block has a hard memory barrier (call/memcpy/volatile/atomic)
/// or if the search exceeds the bounded budget.
fn collectInterveningBlocks(
    cfg: *const Cfg,
    block_has_barrier: []const bool,
    bid: BlockId,
    idom: BlockId,
    out_buf: *[32]BlockId,
) ?usize {
    if (bid.index() == 0 or idom == .none or idom == bid) return null;
    const preds = cfg.preds(bid);
    if (preds.len == 0) return null;
    if (preds.len == 1 and preds[0] == idom) return 0;

    var vis_len: usize = 0;
    var queue: [32]BlockId = undefined;
    var q_head: usize = 0;
    var q_tail: usize = 0;

    for (preds) |p| {
        if (p == idom) continue;
        if (p.index() == 0) return null;
        if (block_has_barrier[p.index()]) return null;
        var dup = false;
        for (out_buf[0..vis_len]) |v| {
            if (v == p) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (vis_len >= out_buf.len) return null;
        out_buf[vis_len] = p;
        vis_len += 1;
        queue[q_tail] = p;
        q_tail += 1;
    }

    while (q_head < q_tail) : (q_head += 1) {
        const cur = queue[q_head];
        for (cfg.preds(cur)) |p| {
            if (p == idom) continue;
            if (p.index() == 0) return null;
            if (block_has_barrier[p.index()]) return null;
            var dup = false;
            for (out_buf[0..vis_len]) |v| {
                if (v == p) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            if (vis_len >= out_buf.len) return null;
            out_buf[vis_len] = p;
            vis_len += 1;
            queue[q_tail] = p;
            q_tail += 1;
        }
    }
    return vis_len;
}

fn runLocalMemOpt(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    aa: *const AliasCtx,
    stats: *Stats,
) Allocator.Error!void {
    const num_insts = func.insts.items.len;
    const num_blocks = func.blocks.items.len;
    const replace = try gpa.alloc(InstId, num_insts);
    defer gpa.free(replace);
    @memset(replace, .none);

    const block_has_barrier = try gpa.alloc(bool, num_blocks);
    defer gpa.free(block_has_barrier);
    for (0..num_blocks) |bi| {
        block_has_barrier[bi] = blockHasHardBarrier(func, BlockId.fromIndex(@intCast(bi)));
    }

    // Flat pool of per-block exit entries so dominated children inherit non-clobbered loads!
    var exit_pool: std.ArrayListUnmanaged(MemEntry) = .empty;
    defer exit_pool.deinit(gpa);
    const exit_start = try gpa.alloc(u32, num_blocks);
    defer gpa.free(exit_start);
    const exit_len = try gpa.alloc(u16, num_blocks);
    defer gpa.free(exit_len);
    @memset(exit_start, 0);
    @memset(exit_len, 0);
    const visited_block = try gpa.alloc(bool, num_blocks);
    defer gpa.free(visited_block);
    @memset(visited_block, false);
    const has_unreach_pred = try computeHasUnreachPred(gpa, func, cfg);
    defer if (has_unreach_pred) |u| gpa.free(u);
    var edge_arg_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer edge_arg_buf.deinit(gpa);

    var any_replaced = false;
    var entries: [32]MemEntry = undefined;
    var entry_len: usize = 0;
    var out_insts: std.ArrayListUnmanaged(InstId) = .empty;
    defer out_insts.deinit(gpa);

    for (cfg.rpo) |bid| {
        entry_len = 0;
        if (bid.index() != 0) {
            const idom = cfg.idom[bid.index()];
            if (idom != .none and exit_len[idom.index()] > 0) {
                var inter_buf: [32]BlockId = undefined;
                if (collectInterveningBlocks(cfg, block_has_barrier, bid, idom, &inter_buf)) |inter_len| {
                    const st = exit_start[idom.index()];
                    const ln = exit_len[idom.index()];
                    for (exit_pool.items[st .. st + ln]) |e| {
                        var clobbered = false;
                        for (inter_buf[0..inter_len]) |ib| {
                            if (blockMayClobberLoc(func, aa, ib, e.ptr, e.off, e.size)) {
                                clobbered = true;
                                break;
                            }
                        }
                        if (!clobbered and entry_len < entries.len) {
                            var inh = e;
                            inh.dead_store_candidate = .none; // never cross-block DSE!
                            entries[entry_len] = inh;
                            entry_len += 1;
                        }
                    }
                }
            }
            // Cross-block all-predecessors common-value intersection: when EVERY predecessor of
            // `bid` has already been visited in RPO and agrees on the exact live value for
            // `(ptr, off, size, ty)`, inherit it directly (zero new block params).
            const preds = cfg.preds(bid);
            if (preds.len >= 2 and entry_len < entries.len) {
                var all_vis = true;
                for (preds) |p| {
                    if (!visited_block[p.index()] or exit_len[p.index()] == 0) {
                        all_vis = false;
                        break;
                    }
                }
                if (all_vis) {
                    const p0 = preds[0];
                    const s0 = exit_start[p0.index()];
                    const l0 = exit_len[p0.index()];
                    for (exit_pool.items[s0 .. s0 + l0]) |e0| {
                        if (entry_len >= entries.len) break;
                        const vb = func.instConst(e0.val).block;
                        const pb = func.instConst(e0.ptr).block;
                        if (vb == .none or pb == .none) continue;
                        if (!cfg.dominates(vb, bid) or !cfg.dominates(pb, bid)) continue;
                        var matched_all = true;
                        for (preds[1..]) |pk| {
                            const sk = exit_start[pk.index()];
                            const lk = exit_len[pk.index()];
                            var found = false;
                            for (exit_pool.items[sk .. sk + lk]) |ek| {
                                if (ek.val == e0.val and ek.ty == e0.ty and ek.size == e0.size and
                                    aa.sameExactLoc(ek.ptr, ek.off, e0.ptr, e0.off))
                                {
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                matched_all = false;
                                break;
                            }
                        }
                        if (!matched_all) continue;
                        var dup = false;
                        for (entries[0..entry_len]) |ex| {
                            if (ex.ty == e0.ty and ex.size == e0.size and aa.sameExactLoc(ex.ptr, ex.off, e0.ptr, e0.off)) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            var inh = e0;
                            inh.dead_store_candidate = .none;
                            entries[entry_len] = inh;
                            entry_len += 1;
                        }
                    }
                }
            }
        }
        // Track whether any memory write/call/barrier occurred before the current instruction in `bid`
        // for 2-predecessor differing-value load forwarding.
        var clobbered_before_load = false;
        const can_phi_fwd_2pred: bool = blk_phi: {
            if (bid.index() == 0) break :blk_phi false;
            if (has_unreach_pred) |u| {
                if (u[bid.index()]) break :blk_phi false;
            }
            const preds = cfg.preds(bid);
            if (preds.len != 2) break :blk_phi false;
            const p0 = preds[0];
            const p1 = preds[1];
            if (p0 == p1 or p0 == bid or p1 == bid) break :blk_phi false;
            if (!visited_block[p0.index()] or !visited_block[p1.index()]) break :blk_phi false;
            if (exit_len[p0.index()] == 0 or exit_len[p1.index()] == 0) break :blk_phi false;
            for (preds) |p| {
                const tid = func.blockConst(p).terminator() orelse break :blk_phi false;
                const t = func.instConst(tid);
                switch (t.op) {
                    .jmp => if (t.data.jmp.target != bid) break :blk_phi false,
                    .br_if => {
                        const br = func.getBrIf(t.data.br_if.payload);
                        if ((br.then_bb == bid) == (br.else_bb == bid)) break :blk_phi false;
                    },
                    else => break :blk_phi false,
                }
            }
            break :blk_phi true;
        };
        out_insts.clearRetainingCapacity();
        const orig_insts = try gpa.dupe(InstId, func.blockConst(bid).insts.items);
        defer gpa.free(orig_insts);

        for (orig_insts) |iid| {
            if (any_replaced) {
                simplify_cfg.rewriteOperands(func, iid, replace);
            }
            const inst = func.instConst(iid);

            switch (inst.op) {
                .vload_ext => {
                    if (inst.data.vload_ext.flags.is_volatile or inst.data.vload_ext.flags.is_atomic) {
                        // Volatile/atomic widened load is an observation barrier: drop forwarding & DSE state.
                        entry_len = 0;
                        clobbered_before_load = true;
                    } else {
                        // Widened vector load reads memory that may overlap any pending store: keep forwarding
                        // values intact but prevent dead-store elimination of earlier stores.
                        for (entries[0..entry_len]) |*e| e.dead_store_candidate = .none;
                    }
                    try out_insts.append(gpa, iid);
                    continue;
                },
                .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => {
                    // GPU synchronization, subgroup collectives, and atomics are full ordering barriers.
                    entry_len = 0;
                    clobbered_before_load = true;
                    try out_insts.append(gpa, iid);
                    continue;
                },
                .load => {
                    if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) {
                        // Volatile/atomic load is an observation barrier: do not forward or DSE past it.
                        entry_len = 0;
                        clobbered_before_load = true;
                        try out_insts.append(gpa, iid);
                        continue;
                    }
                    const ptr = inst.data.load.ptr;
                    const off = inst.data.load.off;
                    const size = inst.ty.byteSize(func.target);
                    const load_ty = inst.ty;

                    const FwdKind = union(enum) {
                        none,
                        exact: InstId,
                        cast_op: struct { op: ir.Opcode, src: InstId },
                        subword_le: struct { src: InstId, src_ty: ScalarType, shift_bits: u64 },
                    };
                    var fwd: FwdKind = .none;
                    for (entries[0..entry_len]) |*e| {
                        if (fwd == .none and aa.sameExactLoc(e.ptr, e.off, ptr, off)) {
                            if (e.ty == load_ty) {
                                fwd = .{ .exact = e.val };
                                e.dead_store_candidate = .none;
                                continue;
                            }
                            if (e.size == size and size > 0) {
                                const ptr_int_ty: ScalarType = if (func.target.ptr_bits == 32) .i32 else .i64;
                                if (e.ty == ptr_int_ty and load_ty == .ptr) {
                                    fwd = .{ .cast_op = .{ .op = .int_to_ptr, .src = e.val } };
                                    e.dead_store_candidate = .none;
                                    continue;
                                } else if (e.ty == .ptr and load_ty == ptr_int_ty) {
                                    fwd = .{ .cast_op = .{ .op = .ptr_to_int, .src = e.val } };
                                    e.dead_store_candidate = .none;
                                    continue;
                                } else if ((e.ty == .i64 and load_ty == .f64) or (e.ty == .f64 and load_ty == .i64) or
                                    (e.ty == .i32 and load_ty == .f32) or (e.ty == .f32 and load_ty == .i32))
                                {
                                    fwd = .{ .cast_op = .{ .op = .bitcast, .src = e.val } };
                                    e.dead_store_candidate = .none;
                                    continue;
                                }
                            }
                        }
                        if (fwd == .none and func.target.endian == .little and
                            e.ty.isInt() and e.ty != .i1 and e.ty != .i128 and
                            load_ty.isInt() and load_ty != .i1 and load_ty != .i128 and
                            size > 0 and size < e.size)
                        {
                            if (aa.exactByteDelta(e.ptr, e.off, ptr, off)) |delta| {
                                if (delta >= 0 and delta + @as(i128, size) <= @as(i128, e.size)) {
                                    fwd = .{ .subword_le = .{
                                        .src = e.val,
                                        .src_ty = e.ty,
                                        .shift_bits = @intCast(delta * 8),
                                    } };
                                    e.dead_store_candidate = .none;
                                    continue;
                                }
                            }
                        }
                        if (aa.mayAlias(e.ptr, e.off, e.size, ptr, off, size)) {
                            e.dead_store_candidate = .none;
                        }
                    }

                    switch (fwd) {
                        .exact => |val_id| {
                            replace[iid.index()] = val_id;
                            func.instPtr(iid).block = .none;
                            any_replaced = true;
                            stats.loads_forwarded += 1;
                            continue;
                        },
                        .cast_op => |co| {
                            const p = func.instPtr(iid);
                            p.op = co.op;
                            p.data = .{ .un = .{ .a = co.src } };
                            stats.loads_forwarded += 1;
                            try out_insts.append(gpa, iid);
                            continue;
                        },
                        .subword_le => |sw| {
                            var src_id = sw.src;
                            if (sw.shift_bits > 0) {
                                const sh_c = InstId.fromIndex(@intCast(func.insts.items.len));
                                try func.insts.append(gpa, .{
                                    .op = .iconst,
                                    .ty = sw.src_ty,
                                    .block = bid,
                                    .data = .{ .imm64 = sw.shift_bits },
                                });
                                try out_insts.append(gpa, sh_c);
                                const shifted = InstId.fromIndex(@intCast(func.insts.items.len));
                                try func.insts.append(gpa, .{
                                    .op = .shr_u,
                                    .ty = sw.src_ty,
                                    .block = bid,
                                    .data = .{ .bin = .{ .a = src_id, .b = sh_c } },
                                });
                                try out_insts.append(gpa, shifted);
                                src_id = shifted;
                            }
                            const p = func.instPtr(iid);
                            p.op = .trunc;
                            p.data = .{ .un = .{ .a = src_id } };
                            stats.loads_forwarded += 1;
                            try out_insts.append(gpa, iid);
                            continue;
                        },
                        .none => {},
                    }

                    // 2-predecessor differing-value load forwarding: if both predecessors exit with
                    // a live value of the exact same type at `sameExactLoc`, materialize a block param
                    // on `bid` and forward the load directly (eliminating the reload at merge blocks).
                    if (can_phi_fwd_2pred and !clobbered_before_load and load_ty != .void and iid.index() < replace.len) {
                        const preds = cfg.preds(bid);
                        const p0 = preds[0];
                        const p1 = preds[1];
                        const s0 = exit_start[p0.index()];
                        const l0 = exit_len[p0.index()];
                        const s1 = exit_start[p1.index()];
                        const l1 = exit_len[p1.index()];
                        var v0: InstId = .none;
                        var v1: InstId = .none;
                        for (exit_pool.items[s0 .. s0 + l0]) |e0| {
                            if (e0.ty == load_ty and e0.size == size and aa.sameExactLoc(e0.ptr, e0.off, ptr, off)) {
                                if (func.instConst(e0.val).block != .none) v0 = e0.val;
                                break;
                            }
                        }
                        if (v0 != .none) {
                            for (exit_pool.items[s1 .. s1 + l1]) |e1| {
                                if (e1.ty == load_ty and e1.size == size and aa.sameExactLoc(e1.ptr, e1.off, ptr, off)) {
                                    if (func.instConst(e1.val).block != .none) v1 = e1.val;
                                    break;
                                }
                            }
                        }
                        if (v0 != .none and v1 != .none) {
                            const phi_val = try func.addBlockParam(gpa, bid, load_ty);
                            const pair_preds = [2]BlockId{ p0, p1 };
                            const pair_vals = [2]InstId{ v0, v1 };
                            for (pair_preds, pair_vals) |pb, pv| {
                                const tid = func.blockConst(pb).terminator().?;
                                const t = func.instConst(tid);
                                edge_arg_buf.clearRetainingCapacity();
                                switch (t.op) {
                                    .jmp => {
                                        try edge_arg_buf.appendSlice(gpa, func.extraInsts(t.data.jmp.args));
                                        try edge_arg_buf.append(gpa, pv);
                                        func.instPtr(tid).data.jmp.args = try func.addInstList(gpa, edge_arg_buf.items);
                                    },
                                    .br_if => {
                                        const payload = t.data.br_if.payload;
                                        const br = func.getBrIf(payload);
                                        if (br.then_bb == bid) {
                                            try edge_arg_buf.appendSlice(gpa, func.extraInsts(br.then_args));
                                            try edge_arg_buf.append(gpa, pv);
                                            const nr = try func.addInstList(gpa, edge_arg_buf.items);
                                            func.extra.items[payload + 1] = nr.start;
                                            func.extra.items[payload + 2] = nr.len;
                                        } else {
                                            try edge_arg_buf.appendSlice(gpa, func.extraInsts(br.else_args));
                                            try edge_arg_buf.append(gpa, pv);
                                            const nr = try func.addInstList(gpa, edge_arg_buf.items);
                                            func.extra.items[payload + 4] = nr.start;
                                            func.extra.items[payload + 5] = nr.len;
                                        }
                                    },
                                    else => unreachable,
                                }
                            }
                            replace[iid.index()] = phi_val;
                            func.instPtr(iid).block = .none;
                            any_replaced = true;
                            stats.loads_forwarded += 1;
                            if (entry_len < entries.len) {
                                entries[entry_len] = .{
                                    .ptr = ptr,
                                    .off = off,
                                    .size = size,
                                    .ty = load_ty,
                                    .val = phi_val,
                                    .dead_store_candidate = .none,
                                };
                                entry_len += 1;
                            }
                            continue;
                        }
                    }

                    if (entry_len < entries.len) {
                        entries[entry_len] = .{
                            .ptr = ptr,
                            .off = off,
                            .size = size,
                            .ty = load_ty,
                            .val = iid,
                            .dead_store_candidate = .none,
                        };
                        entry_len += 1;
                    }
                    try out_insts.append(gpa, iid);
                },
                .store => {
                    clobbered_before_load = true;
                    if (inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic) {
                        entry_len = 0;
                        try out_insts.append(gpa, iid);
                        continue;
                    }
                    const ptr = inst.data.store.ptr;
                    const off = inst.data.store.off;
                    const val_id = inst.data.store.val;
                    const val_ty = func.instConst(val_id).ty;
                    const size = val_ty.byteSize(func.target);

                    // Check for overwritten dead store and invalidate aliasing entries.
                    var keep_e: usize = 0;
                    for (entries[0..entry_len]) |e| {
                        if (e.dead_store_candidate != .none and e.size == size and aa.sameExactLoc(e.ptr, e.off, ptr, off)) {
                            const dead_id = e.dead_store_candidate;
                            for (out_insts.items, 0..) |oi, k| {
                                if (oi == dead_id) {
                                    _ = out_insts.orderedRemove(k);
                                    func.instPtr(dead_id).block = .none;
                                    stats.dead_stores_removed += 1;
                                    break;
                                }
                            }
                            continue;
                        }
                        if (aa.mayStoreClobber(ptr, off, size, e.ptr, e.off, e.size, .{})) {
                            continue;
                        }
                        entries[keep_e] = e;
                        keep_e += 1;
                    }
                    entry_len = keep_e;

                    if (entry_len < entries.len) {
                        entries[entry_len] = .{
                            .ptr = ptr,
                            .off = off,
                            .size = size,
                            .ty = val_ty,
                            .val = val_id,
                            .dead_store_candidate = if (aa.isConstRoPtr(ptr)) .none else iid,
                        };
                        entry_len += 1;
                    }
                    try out_insts.append(gpa, iid);
                },
                .call, .call_indirect => {
                    clobbered_before_load = true;
                    // Preserve `const_ro` entries and non-captured local StackSlots not passed to this call!
                    var keep_e: usize = 0;
                    for (entries[0..entry_len]) |e| {
                        if (!aa.mayCallClobber(func, inst, e.ptr, e.off, e.size, .{})) {
                            entries[keep_e] = e;
                            keep_e += 1;
                        }
                    }
                    entry_len = keep_e;
                    try out_insts.append(gpa, iid);
                },
                .memcpy, .memmove, .memset => {
                    clobbered_before_load = true;
                    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) {
                        entry_len = 0;
                    } else {
                        var keep_e: usize = 0;
                        for (entries[0..entry_len]) |e| {
                            if (aa.isConstRoPtr(e.ptr)) {
                                entries[keep_e] = e;
                                keep_e += 1;
                            }
                        }
                        entry_len = keep_e;
                    }
                    try out_insts.append(gpa, iid);
                },
                .ret => {
                    // In `zest_verified` functions, eliminate dead trailing stores to non-captured,
                    // non-arg-area local stack slots: no subsequent load or call in this block reads
                    // them, and the slot dies immediately upon function return.
                    if (aa.zest_verified) {
                        for (entries[0..entry_len]) |e| {
                            if (e.dead_store_candidate == .none) continue;
                            if (e.ptr.index() >= aa.origins.len) continue;
                            const base = aa.origins[e.ptr.index()].base;
                            if (base != .slot) continue;
                            const si = base.slot.index();
                            if (aa.slot_captured[si] or aa.slot_is_arg_area[si]) continue;
                            const dead_id = e.dead_store_candidate;
                            for (out_insts.items, 0..) |oi, k| {
                                if (oi == dead_id) {
                                    _ = out_insts.orderedRemove(k);
                                    func.instPtr(dead_id).block = .none;
                                    stats.dead_stores_removed += 1;
                                    break;
                                }
                            }
                        }
                    }
                    entry_len = 0;
                    try out_insts.append(gpa, iid);
                },
                else => {
                    try out_insts.append(gpa, iid);
                },
            }
        }
        const blk = func.blockPtr(bid);
        blk.insts.clearRetainingCapacity();
        try blk.insts.appendSlice(gpa, out_insts.items);
        if (entry_len > 0) {
            exit_start[bid.index()] = @intCast(exit_pool.items.len);
            exit_len[bid.index()] = @intCast(entry_len);
            try exit_pool.appendSlice(gpa, entries[0..entry_len]);
        }
        visited_block[bid.index()] = true;
    }

    // Propagate replacements into any remaining blocks / backedges!
    if (any_replaced) {
        for (replace, 0..) |r, idx| {
            if (r == .none) continue;
            var cur = r;
            var steps: usize = 0;
            while (cur.index() < replace.len and replace[cur.index()] != .none and steps < replace.len) : (steps += 1) {
                const next = replace[cur.index()];
                if (next == cur) break;
                cur = next;
            }
            replace[idx] = cur;
        }
        for (func.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                simplify_cfg.rewriteOperands(func, iid, replace);
            }
        }
    }
}

fn fitsSignedI32(val: u64) bool {
    const s: i64 = @bitCast(val);
    return s >= std.math.minInt(i32) and s <= std.math.maxInt(i32);
}

fn isHoistablePureOp(inst: *const Inst) bool {
    return switch (inst.op) {
        .fconst => inst.data.imm64 != 0,
        .iconst => !fitsSignedI32(inst.data.imm64),
        // Symbol/UAV addresses (`lea [rip + sym]`) are pure, loop-invariant, and rematerializable;
        // hoisting them at SSA level unlocks GVN deduplication, invariant UAV load hoisting, and
        // loop-invariant base recognition in `vec_loop`.
        .sym_addr,
        .a64_sha256su0,
        .a64_aese,
        .a64_aesd,
        .a64_aesmc,
        .a64_aesimc,
        .a64_pmull,
        .a64_pmull2,
        .a64_tbl,
        .a64_ext12,
        .add,
        .sub,
        .mul,
        .mul_hi_u,
        .mul_hi_s,
        .bit_and,
        .bit_or,
        .bit_xor,
        .shl,
        .shr_u,
        .shr_s,
        .rotl,
        .rotr,
        .clz,
        .ctz,
        .popcnt,
        .bswap,
        .bit_reverse,
        .neg,
        .bit_not,
        .ptr_add,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .a64_sha256su1,
        .a64_sha256h,
        .a64_sha256h2,
        .fma,
        .fneg,
        .fabs,
        .fsqrt,
        .ffloor,
        .fceil,
        .ftrunc,
        .fround,
        .fround_even,
        .fexp,
        .fmin,
        .fmax,
        .icmp,
        .fcmp,
        .select,
        .zext,
        .sext,
        .trunc,
        .bitcast,
        .int_to_float_s,
        .int_to_float_u,
        .float_cast,
        .f16_to_f32,
        .gpu_pack_f16x2,
        .ptr_to_int,
        .int_to_ptr,
        .vsplat,
        .vbin,
        .vreduce,
        .vextract,
        .vinsert,
        .vfma,
        .vcmp,
        .vselect,
        .vmovemask,
        .vshufb,
        .vshift_imm,
        .gpu_builtin,
        .gpu_push_const,
        .gpu_shared_ptr,
        => true,
        else => false,
    };
}

/// Synthesizes a dedicated `.jmp`-terminated preheader block for every single-entry natural
/// loop whose external entry edges do not already funnel through a single `.jmp` predecessor.
///
/// Why: State-machine loops (e.g. `std.zig.Tokenizer.next`) frequently enter a single-entry
/// loop from a `br_if`, a `br_table` arm, or multiple external blocks (`ext_count >= 2`).
/// Funneling all external entry edges through one fresh `pre_bb` (carrying matching block
/// params) gives `runLicm` and `promoteLoopMemory` a unique dominating insertion point
/// without altering any in-loop backedges.
fn ensureLoopPreheaders(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    stats: *Stats,
) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    const in_loop_blk = try gpa.alloc(bool, num_blocks);
    defer gpa.free(in_loop_blk);
    var ext_preds: std.ArrayListUnmanaged(BlockId) = .empty;
    defer ext_preds.deinit(gpa);
    var pre_params: std.ArrayListUnmanaged(InstId) = .empty;
    defer pre_params.deinit(gpa);

    var any_created = false;
    for (cfg.loops, 0..) |*loop, li| {
        const hdr = loop.header;
        if (hdr.index() == 0) continue;
        const lblocks = cfg.loopBlocks(LoopId.fromIndex(@intCast(li)));

        @memset(in_loop_blk, false);
        for (lblocks) |bid| in_loop_blk[bid.index()] = true;

        ext_preds.clearRetainingCapacity();
        for (cfg.preds(hdr)) |p| {
            if (!in_loop_blk[p.index()]) {
                // Deduplicate multi-edge predecessors (e.g. `br_table` with several cases to `hdr`).
                var dup = false;
                for (ext_preds.items) |prev| {
                    if (prev == p) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) try ext_preds.append(gpa, p);
            }
        }
        if (ext_preds.items.len == 0) continue;

        // Verify single-entry (no non-header loop block has an external predecessor).
        var single_entry = true;
        for (lblocks) |bid| {
            if (bid == hdr) continue;
            for (cfg.preds(bid)) |p| {
                if (!in_loop_blk[p.index()]) {
                    single_entry = false;
                    break;
                }
            }
            if (!single_entry) break;
        }
        if (!single_entry) continue;

        // Already has a dedicated `.jmp` preheader if there is a single external `.jmp` pred.
        if (ext_preds.items.len == 1) {
            const term_id = func.blockConst(ext_preds.items[0]).terminator() orelse continue;
            if (func.instConst(term_id).op == .jmp) continue;
        }

        // Verify every external predecessor ends in a rewriteable branch terminator.
        var all_ok = true;
        for (ext_preds.items) |p| {
            const term_id = func.blockConst(p).terminator() orelse {
                all_ok = false;
                break;
            };
            const top = func.instConst(term_id).op;
            if (top != .jmp and top != .br_if and top != .br_table) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) continue;

        // Create `pre_bb` with block parameters matching `hdr`, then jump unconditionally to `hdr`.
        const pre_bb = try func.addBlock(gpa);
        pre_params.clearRetainingCapacity();
        const hdr_param_count = func.blockConst(hdr).params.items.len;
        for (0..hdr_param_count) |pi| {
            const hp = func.blockConst(hdr).params.items[pi];
            const pty = func.instConst(hp).ty;
            const pp = try func.addBlockParam(gpa, pre_bb, pty);
            try pre_params.append(gpa, pp);
        }
        _ = try func.addJmp(gpa, pre_bb, hdr, pre_params.items);

        // Redirect every external edge targeting `hdr` to `pre_bb`, keeping its existing arg list.
        for (ext_preds.items) |p| {
            const term_id = func.blockConst(p).terminator().?;
            const term = func.instConst(term_id);
            switch (term.op) {
                .jmp => {
                    if (term.data.jmp.target == hdr) {
                        func.instPtr(term_id).data.jmp.target = pre_bb;
                    }
                },
                .br_if => {
                    const payload = term.data.br_if.payload;
                    const br = func.getBrIf(payload);
                    if (br.then_bb == hdr) {
                        func.extra.items[payload + 0] = @backingInt(pre_bb);
                    }
                    if (br.else_bb == hdr) {
                        func.extra.items[payload + 3] = @backingInt(pre_bb);
                    }
                },
                .br_table => {
                    const payload = term.data.br_table.payload;
                    const view = func.getBrTable(payload);
                    if (view.default_bb == hdr) {
                        func.extra.items[payload + 0] = @backingInt(pre_bb);
                    }
                    for (0..view.case_count) |ci| {
                        const off = view.cases_base + @as(u32, @intCast(ci)) * 7;
                        const tgt: BlockId = @fromBackingInt(func.extra.items[off + 4]);
                        if (tgt == hdr) {
                            func.extra.items[off + 4] = @backingInt(pre_bb);
                        }
                    }
                },
                else => unreachable,
            }
        }
        stats.preheaders_created += 1;
        any_created = true;
    }
    return any_created;
}

fn findDedicatedPreheader(
    func: *const Func,
    cfg: *const Cfg,
    loop: *const NaturalLoop,
    lblocks: []const BlockId,
    in_loop_blk: []const bool,
) ?BlockId {
    const hdr = loop.header;
    if (hdr.index() == 0) return null;

    var ext_pred: BlockId = .none;
    var ext_count: usize = 0;
    for (cfg.preds(hdr)) |p| {
        if (!in_loop_blk[p.index()]) {
            ext_pred = p;
            ext_count += 1;
        }
    }
    if (ext_count != 1) return null;

    for (lblocks) |bid| {
        if (bid == hdr) continue;
        for (cfg.preds(bid)) |p| {
            if (!in_loop_blk[p.index()]) return null;
        }
    }

    const p_blk = func.blockConst(ext_pred);
    const term_id = p_blk.terminator() orelse return null;
    const term = func.instConst(term_id);
    if (term.op == .jmp and term.data.jmp.target == hdr) {
        return ext_pred;
    }
    return null;
}

fn runLicm(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    stats: *Stats,
) Allocator.Error!void {
    var aa = try AliasCtx.compute(gpa, func, cfg);
    defer aa.deinit(gpa);

    const num_blocks = func.blocks.items.len;
    const num_insts = func.insts.items.len;

    const in_loop_blk = try gpa.alloc(bool, num_blocks);
    defer gpa.free(in_loop_blk);
    const in_loop_def = try gpa.alloc(bool, num_insts);
    defer gpa.free(in_loop_def);

    const StoreInfo = struct { ptr: InstId, off: i32, size: u32 };
    var loop_stores: std.ArrayListUnmanaged(StoreInfo) = .empty;
    defer loop_stores.deinit(gpa);
    var loop_calls: std.ArrayListUnmanaged(InstId) = .empty;
    defer loop_calls.deinit(gpa);

    // Process loops innermost-first (reverse of `cfg.loops` which is outer-to-inner).
    var li: usize = cfg.loops.len;
    while (li > 0) {
        li -= 1;
        const loop = &cfg.loops[li];
        const lblocks = cfg.loopBlocks(LoopId.fromIndex(@intCast(li)));

        @memset(in_loop_blk, false);
        @memset(in_loop_def, false);
        loop_stores.clearRetainingCapacity();
        loop_calls.clearRetainingCapacity();

        var has_any_call = false;
        var has_atomic_or_volatile = false;
        var has_opaque_non_atomic_write = false;

        for (lblocks) |bid| {
            in_loop_blk[bid.index()] = true;
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| in_loop_def[pid.index()] = true;
            for (blk.insts.items) |iid| {
                in_loop_def[iid.index()] = true;
                const inst = func.instConst(iid);
                switch (inst.op) {
                    .load => {
                        if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) {
                            has_atomic_or_volatile = true;
                        }
                    },
                    .vload_ext => {
                        if (inst.data.vload_ext.flags.is_volatile or inst.data.vload_ext.flags.is_atomic) {
                            has_atomic_or_volatile = true;
                        }
                    },
                    .store => {
                        if (inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic) {
                            has_atomic_or_volatile = true;
                        }
                        const vty = func.instConst(inst.data.store.val).ty;
                        try loop_stores.append(gpa, .{
                            .ptr = inst.data.store.ptr,
                            .off = inst.data.store.off,
                            .size = vty.byteSize(func.target),
                        });
                    },
                    .call, .call_indirect => {
                        has_any_call = true;
                        try loop_calls.append(gpa, iid);
                    },
                    .memcpy, .memmove, .memset => {
                        if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) {
                            has_atomic_or_volatile = true;
                        } else {
                            has_opaque_non_atomic_write = true;
                        }
                    },
                    .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => {
                        has_atomic_or_volatile = true;
                    },
                    else => {},
                }
            }
        }

        const pre_bb = findDedicatedPreheader(func, cfg, loop, lblocks, in_loop_blk) orelse continue;
        // Guard: skip if any unreachable block still targets `loop.header` (adding a header
        // block param would leave an unreachable edge with mismatched arg count).
        if (hasUnreachablePredTargeting(func, cfg, loop.header)) continue;

        // Sort loop blocks in RPO order so dominating loop defs are checked first.
        var rpo_lblocks: std.ArrayListUnmanaged(BlockId) = .empty;
        defer rpo_lblocks.deinit(gpa);
        for (cfg.rpo) |bid| {
            if (in_loop_blk[bid.index()]) try rpo_lblocks.append(gpa, bid);
        }

        var hoisted_budget: u32 = 0;
        const max_hoist_per_loop: u32 = if (has_any_call) 4 else 12;

        var round: usize = 0;
        while (round < 6 and hoisted_budget < max_hoist_per_loop) : (round += 1) {
            var changed_round = false;

            for (rpo_lblocks.items) |bid| {
                const is_hdr = (bid == loop.header);
                var hdr_prefix_may_trap = false;
                var idx: usize = 0;
                while (idx < func.blockConst(bid).insts.items.len and hoisted_budget < max_hoist_per_loop) {
                    const iid = func.blockConst(bid).insts.items[idx];
                    const inst = func.instConst(iid);
                    if (inst.op.isTerminator()) {
                        idx += 1;
                        continue;
                    }

                    // Track whether any earlier instruction in `loop.header` may trap/exit/side-effect.
                    const inst_may_trap_or_effect = switch (inst.op) {
                        .call, .call_indirect, .call_ret2, .div_u, .div_s, .rem_u, .rem_s, .float_to_int_s, .float_to_int_u, .trap, .unreach, .store, .memcpy, .memmove, .memset, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => true,
                        .load => inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic,
                        .vload_ext => inst.data.vload_ext.flags.is_volatile or inst.data.vload_ext.flags.is_atomic,
                        else => false,
                    };

                    // Check if every operand is loop-invariant (or an in-loop small `iconst` we can co-hoist).
                    const OpCheck = struct {
                        func: *const Func,
                        in_loop_def: []const bool,
                        all_inv: bool = true,
                        small_consts: [4]InstId = .{ .none, .none, .none, .none },
                        small_len: usize = 0,

                        fn visit(c: *@This(), op_id: InstId) error{}!void {
                            if (op_id == .none or !c.all_inv) return;
                            if (!c.in_loop_def[op_id.index()]) return;
                            const oi = c.func.instConst(op_id);
                            if (oi.op == .iconst and fitsSignedI32(oi.data.imm64) and c.small_len < c.small_consts.len) {
                                for (c.small_consts[0..c.small_len]) |prev| {
                                    if (prev == op_id) return;
                                }
                                c.small_consts[c.small_len] = op_id;
                                c.small_len += 1;
                                return;
                            }
                            c.all_inv = false;
                        }
                    };
                    var oc: OpCheck = .{ .func = func, .in_loop_def = in_loop_def };
                    func.forEachOperand(inst, &oc, error{}, OpCheck.visit) catch unreachable;
                    if (!oc.all_inv) {
                        if (is_hdr and inst_may_trap_or_effect) hdr_prefix_may_trap = true;
                        idx += 1;
                        continue;
                    }

                    var can_hoist = false;
                    var is_load = false;
                    if (isHoistablePureOp(inst)) {
                        // Avoid hoisting cheap 1-inst address/zero ops across calls (prevents spills).
                        const skip_across_call = has_any_call and switch (inst.op) {
                            .stack_addr, .arg_addr, .vzero => true,
                            else => false,
                        };
                        if (!skip_across_call) can_hoist = true;
                    } else if (inst.op == .load and !inst.data.load.flags.is_volatile and !inst.data.load.flags.is_atomic) {
                        const ptr = inst.data.load.ptr;
                        const off = inst.data.load.off;
                        const size = inst.ty.byteSize(func.target);
                        const orig = aa.origins[ptr.index()];

                        // 1. Fault-safety: either in header before any trapping/effectful instruction,
                        //    an in-bounds read from a local StackSlot, an in-bounds alignment-safe read
                        //    from a non-optional Core Zest single-item pointer param, or already
                        //    dereferenced at the exact same location before `pre_bb`.
                        const fault_safe = (is_hdr and !hdr_prefix_may_trap) or blk_fs: {
                            if (orig.base == .slot and orig.off != null) {
                                const slot_sz = func.slots.items[orig.base.slot.index()].size;
                                const lo: i128 = @as(i128, orig.off.?) + @as(i128, off);
                                if (lo >= 0 and lo + @as(i128, size) <= @as(i128, slot_sz)) break :blk_fs true;
                            }
                            if (isProvenDereferenceableParamLoad(func, &aa, inst)) break :blk_fs true;
                            if (isLocationDereferencedBeforePreheader(func, cfg, &aa, pre_bb, loop.header, ptr, off, size, inst.data.load.flags.alignment())) {
                                break :blk_fs true;
                            }
                            break :blk_fs false;
                        };

                        // 2. Alias-safety against every writer/call/barrier in the loop.
                        const alias_safe = fault_safe and blk_as: {
                            if (has_atomic_or_volatile) break :blk_as false;
                            if (has_opaque_non_atomic_write and !aa.isConstRoPtr(ptr)) break :blk_as false;
                            for (loop_calls.items) |call_iid| {
                                if (aa.mayCallClobber(func, func.instConst(call_iid), ptr, off, size, inst.data.load.flags)) {
                                    break :blk_as false;
                                }
                            }
                            for (loop_stores.items) |st| {
                                if (aa.mayStoreClobber(st.ptr, st.off, st.size, ptr, off, size, inst.data.load.flags)) {
                                    break :blk_as false;
                                }
                            }
                            break :blk_as true;
                        };
                        if (alias_safe) {
                            can_hoist = true;
                            is_load = true;
                        }
                    }

                    if (!can_hoist) {
                        if (is_hdr and inst_may_trap_or_effect) hdr_prefix_may_trap = true;
                        idx += 1;
                        continue;
                    }

                    // Co-hoist any small `iconst` operands needed by this instruction first!
                    for (oc.small_consts[0..oc.small_len]) |cid| {
                        const c_blk = func.instConst(cid).block;
                        removeInstFromBlock(func, c_blk, cid);
                        try insertBeforeTerminator(gpa, func, pre_bb, cid);
                        in_loop_def[cid.index()] = false;
                        // Re-sync `idx` if `c_blk == bid` and `cid` was earlier in `bid`.
                        if (c_blk == bid) {
                            var found: usize = 0;
                            for (func.blockConst(bid).insts.items, 0..) |x, xi| {
                                if (x == iid) {
                                    found = xi;
                                    break;
                                }
                            }
                            idx = found;
                        }
                    }

                    // Move `iid` out of `bid` into `pre_bb` right before `pre_bb`'s terminator.
                    _ = func.blockPtr(bid).insts.orderedRemove(idx);
                    try insertBeforeTerminator(gpa, func, pre_bb, iid);
                    in_loop_def[iid.index()] = false;
                    hoisted_budget += 1;
                    stats.insts_hoisted += 1;
                    if (is_load) stats.loads_hoisted += 1;
                    changed_round = true;
                }
            }
            if (!changed_round) break;
        }
    }
}

/// Returns true iff `[ptr + off .. ptr + off + size)` is proven already dereferenced with
/// at least `req_align` alignment and without any intervening call, volatile, or atomic memory
/// operation (which could free/unmap memory or release ownership to another thread) either:
/// - along the unique single-predecessor straight-line chain ending at `pre_bb`, or
/// - in the safe prefix of `loop_hdr` (before the first trapping/effectful op).
fn isLocationDereferencedBeforePreheader(
    func: *const Func,
    cfg: *const Cfg,
    aa: *const AliasCtx,
    pre_bb: BlockId,
    loop_hdr: BlockId,
    ptr: InstId,
    off: i32,
    size: u32,
    req_align: u32,
) bool {
    if (size == 0) return false;
    // 1. Check safe prefix of `loop_hdr` (always executes unconditionally on loop entry).
    //    Stop at any trapping/effectful op or any non-matching load that is not a proven
    //    in-bounds local stack-slot load (which could itself fault before reaching a later load).
    for (func.blockConst(loop_hdr).insts.items) |iid| {
        const inst = func.instConst(iid);
        switch (inst.op) {
            .load => {
                if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) break;
                if (inst.ty.byteSize(func.target) >= size and
                    inst.data.load.flags.alignment() >= req_align and
                    aa.sameExactLoc(inst.data.load.ptr, inst.data.load.off, ptr, off))
                {
                    return true;
                }
                if (!isProvenInBoundsSlotLoad(func, aa, inst)) break;
            },
            .call, .call_indirect, .call_ret2, .div_u, .div_s, .rem_u, .rem_s, .float_to_int_s, .float_to_int_u, .trap, .unreach, .store, .memcpy, .memmove, .memset, .vload_ext, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => break,
            else => {},
        }
    }
    // 2. Walk backwards through `pre_bb` and any unique single-predecessor ancestors,
    //    stopping immediately at any call, volatile/atomic memory op (which might release
    //    ownership or deallocate `ptr`), or multi-pred join.
    var cur = pre_bb;
    var steps: usize = 0;
    while (steps < 16) : (steps += 1) {
        const insts = func.blockConst(cur).insts.items;
        var i: usize = insts.len;
        while (i > 0) {
            i -= 1;
            const inst = func.instConst(insts[i]);
            switch (inst.op) {
                .call, .call_indirect => if (!aa.isConstRoPtr(ptr)) return false,
                .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => return false,
                .vload_ext => {
                    if (inst.data.vload_ext.flags.is_volatile or inst.data.vload_ext.flags.is_atomic) return false;
                },
                .load => {
                    if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return false;
                    if (inst.ty.byteSize(func.target) >= size and
                        inst.data.load.flags.alignment() >= req_align and
                        aa.sameExactLoc(inst.data.load.ptr, inst.data.load.off, ptr, off))
                    {
                        return true;
                    }
                },
                .store => {
                    if (inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic) return false;
                    const st_sz = func.instConst(inst.data.store.val).ty.byteSize(func.target);
                    if (st_sz >= size and
                        inst.data.store.flags.alignment() >= req_align and
                        aa.sameExactLoc(inst.data.store.ptr, inst.data.store.off, ptr, off))
                    {
                        return true;
                    }
                },
                else => {},
            }
        }
        const preds = cfg.preds(cur);
        if (preds.len != 1) break;
        const next = preds[0];
        if (next == cur) break;
        cur = next;
    }
    return false;
}

fn isDiamondPureConst(op: Opcode) bool {
    return switch (op) {
        .iconst, .fconst, .vzero, .undef => true,
        else => false,
    };
}

fn isDiamondPureOp(inst: *const Inst) bool {
    return switch (inst.op) {
        .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .arg_addr => true,
        else => isHoistablePureOp(inst),
    };
}

/// Returns true iff `inst` (a non-volatile, non-atomic `.load`) reads strictly in-bounds
/// and alignment-safely from a Core Zest verified non-optional single-item pointer parameter
/// (`*T` / `*const T` / `sret`). Always returns `false` for slices, optional pointers, and
/// plain Zig functions.
fn isProvenDereferenceableParamLoad(func: *const Func, aa: *const AliasCtx, inst: *const Inst) bool {
    assert(inst.op == .load);
    if (!aa.zest_verified) return false;
    if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return false;
    const ptr = inst.data.load.ptr;
    if (ptr.index() >= aa.origins.len) return false;
    const orig = aa.origins[ptr.index()];
    if (orig.base != .param or orig.off == null) return false;
    const pidx = orig.base.param;
    if (pidx >= func.param_deref.len) return false;
    const dinfo = func.param_deref[pidx];
    if (dinfo.bytes == 0) return false;
    const size = inst.ty.byteSize(func.target);
    if (size == 0) return false;
    const lo: i128 = @as(i128, orig.off.?) + @as(i128, inst.data.load.off);
    if (lo < 0 or lo + @as(i128, size) > @as(i128, dinfo.bytes)) return false;
    if (inst.data.load.flags.align_log2 > dinfo.align_log2) return false;
    const req_align: i128 = @as(i128, 1) << inst.data.load.flags.align_log2;
    return @mod(lo, req_align) == 0;
}

fn isProvenInBoundsSlotLoad(func: *const Func, aa: *const AliasCtx, inst: *const Inst) bool {
    assert(inst.op == .load);
    if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return false;
    const ptr = inst.data.load.ptr;
    if (ptr.index() >= aa.origins.len) return false;
    const orig = aa.origins[ptr.index()];
    if (orig.base != .slot or orig.off == null) return false;
    const size = inst.ty.byteSize(func.target);
    const slot_sz = func.slots.items[orig.base.slot.index()].size;
    const lo: i128 = @as(i128, orig.off.?) + @as(i128, inst.data.load.off);
    return lo >= 0 and lo + @as(i128, size) <= @as(i128, slot_sz);
}

fn instMayTrapOrEffectForDiamond(func: *const Func, aa: *const AliasCtx, inst: *const Inst) bool {
    return switch (inst.op) {
        .call,
        .call_indirect,
        .call_ret2,
        .div_u,
        .div_s,
        .rem_u,
        .rem_s,
        .float_to_int_s,
        .float_to_int_u,
        .trap,
        .unreach,
        .store,
        .memcpy,
        .memmove,
        .memset,
        .gpu_barrier,
        .gpu_subgroup,
        .gpu_mma,
        .gpu_cp_async,
        .gpu_cp_async_ctl,
        .gpu_ldmatrix,
        .gpu_atomic,
        .atomic_rmw,
        .atomic_cmpxchg,
        .asm_barrier,
        .a64_isb,
        .a64_capture_context,
        => true,
        .load => !isProvenInBoundsSlotLoad(func, aa, inst),
        .vload_ext => true,
        else => false,
    };
}

/// Returns true iff every execution entering `loop_hdr` is guaranteed to reach `cond_bb`
/// (and reach `cond_bb`'s terminator) along a finite loop-internal DAG without executing
/// any trap, call, store, volatile/atomic access, potentially-faulting load, or loop exit.
///
/// Why: hoisting a diamond containing a pointer load (e.g. `if (p == null) 0 else p.capacity`)
/// to a loop's dedicated preheader is only fault-safe when entering the loop unconditionally
/// executes the diamond on the first iteration (protecting 0-trip loops where `p` may be
/// non-null but unmapped when `n == 0`).
fn isGuaranteedExecutedBeforeTrapsOrExits(
    func: *const Func,
    cfg: *const Cfg,
    aa: *const AliasCtx,
    loop_hdr: BlockId,
    cond_bb: BlockId,
    in_loop_blk: []const bool,
) bool {
    if (!cfg.dominates(loop_hdr, cond_bb)) return false;

    var queue: [16]BlockId = undefined;
    var visited: [16]BlockId = undefined;
    var q_head: usize = 0;
    var q_tail: usize = 1;
    var vis_len: usize = 1;
    queue[0] = loop_hdr;
    visited[0] = loop_hdr;

    while (q_head < q_tail) : (q_head += 1) {
        const b = queue[q_head];
        const insts = func.blockConst(b).insts.items;
        if (insts.len == 0) return false;

        // Every non-terminator instruction along the entry prefix (including in `cond_bb`
        // itself before its `br_if`) must be non-trapping and effect-free.
        for (insts[0 .. insts.len - 1]) |iid| {
            if (instMayTrapOrEffectForDiamond(func, aa, func.instConst(iid))) return false;
        }
        if (b == cond_bb) continue;

        const term = func.instConst(insts[insts.len - 1]);
        var succs: [2]BlockId = .{ .none, .none };
        var succ_len: usize = 0;
        switch (term.op) {
            .jmp => {
                succs[0] = term.data.jmp.target;
                succ_len = 1;
            },
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                succs[0] = br.then_bb;
                succs[1] = br.else_bb;
                succ_len = 2;
            },
            else => return false,
        }

        const b_rpo = cfg.rpo_index[b.index()];
        for (succs[0..succ_len]) |s| {
            if (!in_loop_blk[s.index()]) return false;
            if (s == loop_hdr) return false;
            if (cfg.rpo_index[s.index()] <= b_rpo) return false;
            var seen = false;
            for (visited[0..vis_len]) |v| {
                if (v == s) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                if (vis_len >= visited.len) return false;
                visited[vis_len] = s;
                vis_len += 1;
                queue[q_tail] = s;
                q_tail += 1;
            }
        }
    }
    return true;
}

fn isSinglePredDiamondArm(
    func: *const Func,
    cfg: *const Cfg,
    arm_bb: BlockId,
    cond_bb: BlockId,
    loop_hdr: BlockId,
    in_loop_blk: []const bool,
) ?BlockId {
    if (arm_bb == loop_hdr or arm_bb == cond_bb) return null;
    if (!in_loop_blk[arm_bb.index()]) return null;
    const preds = cfg.preds(arm_bb);
    if (preds.len != 1 or preds[0] != cond_bb) return null;
    const blk = func.blockConst(arm_bb);
    if (blk.params.items.len != 0) return null;
    const term_id = blk.terminator() orelse return null;
    const term = func.instConst(term_id);
    if (term.op != .jmp) return null;
    const dst = term.data.jmp.target;
    if (dst == arm_bb or dst == cond_bb or dst == loop_hdr) return null;
    if (!in_loop_blk[dst.index()]) return null;
    return dst;
}

fn hasExactTwoPreds(cfg: *const Cfg, bb: BlockId, p0: BlockId, p1: BlockId) bool {
    const preds = cfg.preds(bb);
    if (preds.len != 2) return false;
    return (preds[0] == p0 and preds[1] == p1) or (preds[0] == p1 and preds[1] == p0);
}

/// Hoists small, fault-safe, loop-invariant pure multi-block diamonds and triangles
/// (e.g. `HashMap.capacity()`: `if (metadata == null) 0 else header.capacity`) out of
/// natural loops into their dedicated preheader by splicing the diamond arms directly
/// between `pre_bb` and a newly created join preheader `h_join_bb`.
///
/// Soundness invariants enforced:
/// - `cond_bb` ends with `br_if cond` where `cond` is loop-invariant (`!in_loop_def`).
/// - Shape is a single-entry, single-join diamond (`cond -> arm_t/arm_e -> join`) or
///   triangle (`cond -> join` + `cond -> arm -> join`) whose `join` has ONLY those two
///   predecessors and `1..8` block parameters.
/// - Every instruction in the arms is pure and non-trapping (no divisions, stores, calls,
///   volatile/atomic ops, or traps); non-volatile non-atomic `.load`s are allowed ONLY if
///   they do not alias any write/call in the entire loop AND either are proven dereferenceable
///   before `pre_bb` or `cond_bb` executes unconditionally on loop entry before any trap/exit.
/// - Because `h_join_bb` becomes the new dedicated preheader dominating `loop.header`, moving
///   `join_bb`'s block parameters directly to `h_join_bb` preserves strict SSA dominance across
///   the entire function with zero whole-function operand rewrites and zero dead blocks.
fn hoistPureDiamonds(
    gpa: Allocator,
    func: *Func,
    cfg_ptr: *Cfg,
    stats: *Stats,
) Allocator.Error!bool {
    const MAX_ARM_INSTS: usize = 16;
    const MAX_JOIN_PARAMS: usize = 8;
    const MAX_CONST_CLONES: usize = 16;

    const StoreInfo = struct { ptr: InstId, off: i32, size: u32 };
    var loop_stores: std.ArrayListUnmanaged(StoreInfo) = .empty;
    defer loop_stores.deinit(gpa);
    var loop_calls: std.ArrayListUnmanaged(InstId) = .empty;
    defer loop_calls.deinit(gpa);
    var rpo_lblocks: std.ArrayListUnmanaged(BlockId) = .empty;
    defer rpo_lblocks.deinit(gpa);

    var any_hoisted = false;
    var hoist_round: u32 = 0;
    while (hoist_round < 4) : (hoist_round += 1) {
        const cfg = cfg_ptr;
        if (cfg.loops.len == 0 or cfg.is_irreducible) break;

        var aa = try AliasCtx.compute(gpa, func, cfg);
        defer aa.deinit(gpa);

        const num_blocks = func.blocks.items.len;
        const num_insts = func.insts.items.len;

        const in_loop_blk = try gpa.alloc(bool, num_blocks);
        defer gpa.free(in_loop_blk);
        const in_loop_def = try gpa.alloc(bool, num_insts);
        defer gpa.free(in_loop_def);

        // Count raw incoming successor edges across ALL blocks (including unreachable blocks)
        // because `verify.verify` validates edge-arg counts on unreachable blocks too: clearing
        // `join_bb.params` is only legal when no block outside the two diamond preds targets it.
        const raw_pred_edges = try gpa.alloc(u32, num_blocks);
        defer gpa.free(raw_pred_edges);
        @memset(raw_pred_edges, 0);
        {
            const EdgeCounter = struct {
                counts: []u32,
                fn visit(c: *@This(), target: BlockId, _: ExtraRange) error{}!void {
                    if (target != .none and target.index() < c.counts.len) {
                        c.counts[target.index()] += 1;
                    }
                }
            };
            var ec: EdgeCounter = .{ .counts = raw_pred_edges };
            for (func.blocks.items) |*blk| {
                const tid = blk.terminator() orelse continue;
                func.forEachSuccEdge(func.instConst(tid), &ec, error{}, EdgeCounter.visit) catch unreachable;
            }
        }

        var hoisted_this_round = false;

        // Process loops innermost-first so nested loops hoist out before enclosing loops.
        var li: usize = cfg.loops.len;
        while (li > 0 and !hoisted_this_round) {
            li -= 1;
            const loop = &cfg.loops[li];
            const lblocks = cfg.loopBlocks(LoopId.fromIndex(@intCast(li)));

            @memset(in_loop_blk, false);
            @memset(in_loop_def, false);
            loop_stores.clearRetainingCapacity();
            loop_calls.clearRetainingCapacity();

            var has_atomic_or_volatile = false;
            var has_opaque_non_atomic_write = false;

            for (lblocks) |bid| {
                in_loop_blk[bid.index()] = true;
                const blk = func.blockConst(bid);
                for (blk.params.items) |pid| in_loop_def[pid.index()] = true;
                for (blk.insts.items) |iid| {
                    in_loop_def[iid.index()] = true;
                    const inst = func.instConst(iid);
                    switch (inst.op) {
                        .load => {
                            if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) {
                                has_atomic_or_volatile = true;
                            }
                        },
                        .vload_ext => {
                            if (inst.data.vload_ext.flags.is_volatile or inst.data.vload_ext.flags.is_atomic) {
                                has_atomic_or_volatile = true;
                            }
                        },
                        .store => {
                            if (inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic) {
                                has_atomic_or_volatile = true;
                            }
                            const vty = func.instConst(inst.data.store.val).ty;
                            try loop_stores.append(gpa, .{
                                .ptr = inst.data.store.ptr,
                                .off = inst.data.store.off,
                                .size = vty.byteSize(func.target),
                            });
                        },
                        .call, .call_indirect => {
                            try loop_calls.append(gpa, iid);
                        },
                        .memcpy, .memmove, .memset => {
                            if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) {
                                has_atomic_or_volatile = true;
                            } else {
                                has_opaque_non_atomic_write = true;
                            }
                        },
                        .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => {
                            has_atomic_or_volatile = true;
                        },
                        else => {},
                    }
                }
            }

            const pre_bb = findDedicatedPreheader(func, cfg, loop, lblocks, in_loop_blk) orelse continue;
            // Guard: skip if any unreachable block still targets `loop.header` (adding a header
            // block param would leave an unreachable edge with mismatched arg count).
            if (hasUnreachablePredTargeting(func, cfg, loop.header)) continue;

            rpo_lblocks.clearRetainingCapacity();
            for (cfg.rpo) |bid| {
                if (in_loop_blk[bid.index()]) try rpo_lblocks.append(gpa, bid);
            }

            for (rpo_lblocks.items) |cond_bb| {
                const cond_term_id = func.blockConst(cond_bb).terminator() orelse continue;
                const cond_term = func.instConst(cond_term_id);
                if (cond_term.op != .br_if) continue;

                const cond = cond_term.data.br_if.cond;
                if (cond.index() >= in_loop_def.len or in_loop_def[cond.index()]) continue;
                if (func.instConst(cond).op == .iconst) continue;

                const br = func.getBrIf(cond_term.data.br_if.payload);
                const t_bb = br.then_bb;
                const e_bb = br.else_bb;
                if (t_bb == e_bb) continue;
                if (!in_loop_blk[t_bb.index()] or !in_loop_blk[e_bb.index()]) continue;

                var arm_t: ?BlockId = null;
                var arm_e: ?BlockId = null;
                var join_bb: BlockId = .none;

                const t_dst = isSinglePredDiamondArm(func, cfg, t_bb, cond_bb, loop.header, in_loop_blk);
                const e_dst = isSinglePredDiamondArm(func, cfg, e_bb, cond_bb, loop.header, in_loop_blk);

                if (t_dst != null and e_dst != null and t_dst.? == e_dst.?) {
                    const jb = t_dst.?;
                    if (!hasExactTwoPreds(cfg, jb, t_bb, e_bb)) continue;
                    arm_t = t_bb;
                    arm_e = e_bb;
                    join_bb = jb;
                } else if (t_dst != null and t_dst.? == e_bb and e_bb != loop.header and e_bb != cond_bb) {
                    if (!hasExactTwoPreds(cfg, e_bb, cond_bb, t_bb)) continue;
                    arm_t = t_bb;
                    arm_e = null;
                    join_bb = e_bb;
                } else if (e_dst != null and e_dst.? == t_bb and t_bb != loop.header and t_bb != cond_bb) {
                    if (!hasExactTwoPreds(cfg, t_bb, cond_bb, e_bb)) continue;
                    arm_t = null;
                    arm_e = e_bb;
                    join_bb = t_bb;
                } else {
                    continue;
                }

                if (!cfg.strictlyDominates(cond_bb, join_bb)) continue;
                if (raw_pred_edges[join_bb.index()] != 2) continue;

                const join_params_len = func.blockConst(join_bb).params.items.len;
                if (join_params_len == 0 or join_params_len > MAX_JOIN_PARAMS) continue;

                var total_arm_insts: usize = 0;
                if (arm_t) |at| total_arm_insts += func.blockConst(at).insts.items.len - 1;
                if (arm_e) |ae| total_arm_insts += func.blockConst(ae).insts.items.len - 1;
                if (total_arm_insts > MAX_ARM_INSTS) continue;

                // Validate purity, loop-invariance, alias-safety, and collect any in-loop
                // constant operands (defined outside the arm) that need cloning into `pre_bb`.
                var const_clones: [MAX_CONST_CLONES]InstId = undefined;
                var const_clone_len: usize = 0;
                var needs_uncond_entry = false;
                var diamond_ok = true;

                const ArmOpChecker = struct {
                    func: *const Func,
                    in_loop_def: []const bool,
                    arm_prefix: []const InstId,
                    const_clones: *[MAX_CONST_CLONES]InstId,
                    const_clone_len: *usize,
                    ok: bool = true,

                    fn visit(c: *@This(), op_id: InstId) error{}!void {
                        if (op_id == .none or !c.ok) return;
                        if (op_id.index() >= c.in_loop_def.len or !c.in_loop_def[op_id.index()]) return;
                        for (c.arm_prefix) |prev| {
                            if (prev == op_id) return;
                        }
                        if (isDiamondPureConst(c.func.instConst(op_id).op)) {
                            for (c.const_clones[0..c.const_clone_len.*]) |cc| {
                                if (cc == op_id) return;
                            }
                            if (c.const_clone_len.* >= c.const_clones.len) {
                                c.ok = false;
                                return;
                            }
                            c.const_clones[c.const_clone_len.*] = op_id;
                            c.const_clone_len.* += 1;
                            return;
                        }
                        c.ok = false;
                    }
                };

                const arms = [_]?BlockId{ arm_t, arm_e };
                for (arms) |arm_opt| {
                    const arm_bb = arm_opt orelse continue;
                    const arm_insts = func.blockConst(arm_bb).insts.items;
                    for (arm_insts, 0..) |iid, pos| {
                        const inst = func.instConst(iid);
                        const is_term = (pos + 1 == arm_insts.len);
                        if (!is_term) {
                            if (isDiamondPureOp(inst)) {
                                // Always pure and non-trapping.
                            } else if (inst.op == .load and !inst.data.load.flags.is_volatile and !inst.data.load.flags.is_atomic) {
                                const ptr = inst.data.load.ptr;
                                const off = inst.data.load.off;
                                const size = inst.ty.byteSize(func.target);

                                // Alias-safety against every write/call/barrier in the loop.
                                if (has_atomic_or_volatile) {
                                    diamond_ok = false;
                                    break;
                                }
                                if (has_opaque_non_atomic_write and !aa.isConstRoPtr(ptr)) {
                                    diamond_ok = false;
                                    break;
                                }
                                for (loop_calls.items) |call_iid| {
                                    if (aa.mayCallClobber(func, func.instConst(call_iid), ptr, off, size, inst.data.load.flags)) {
                                        diamond_ok = false;
                                        break;
                                    }
                                }
                                if (!diamond_ok) break;
                                for (loop_stores.items) |st| {
                                    if (aa.mayStoreClobber(st.ptr, st.off, st.size, ptr, off, size, inst.data.load.flags)) {
                                        diamond_ok = false;
                                        break;
                                    }
                                }
                                if (!diamond_ok) break;

                                // Fault-safety: if not proven dereferenceable before `pre_bb`,
                                // require `cond_bb` to execute unconditionally on loop entry.
                                const safe_pre = isProvenInBoundsSlotLoad(func, &aa, inst) or
                                    isProvenDereferenceableParamLoad(func, &aa, inst) or
                                    isLocationDereferencedBeforePreheader(
                                        func,
                                        cfg,
                                        &aa,
                                        pre_bb,
                                        loop.header,
                                        ptr,
                                        off,
                                        size,
                                        inst.data.load.flags.alignment(),
                                    );
                                if (!safe_pre) {
                                    needs_uncond_entry = true;
                                }
                            } else {
                                diamond_ok = false;
                                break;
                            }
                        }

                        var chk: ArmOpChecker = .{
                            .func = func,
                            .in_loop_def = in_loop_def,
                            .arm_prefix = arm_insts[0..pos],
                            .const_clones = &const_clones,
                            .const_clone_len = &const_clone_len,
                        };
                        func.forEachOperand(inst, &chk, error{}, ArmOpChecker.visit) catch unreachable;
                        if (!chk.ok) {
                            diamond_ok = false;
                            break;
                        }
                    }
                    if (!diamond_ok) break;
                }
                if (!diamond_ok) continue;

                // Check direct triangle edge args from `cond_bb` to `join_bb`.
                const direct_args = if (arm_t == null)
                    func.extraInsts(br.then_args)
                else if (arm_e == null)
                    func.extraInsts(br.else_args)
                else
                    &[_]InstId{};
                for (direct_args) |arg_id| {
                    var chk: ArmOpChecker = .{
                        .func = func,
                        .in_loop_def = in_loop_def,
                        .arm_prefix = &.{},
                        .const_clones = &const_clones,
                        .const_clone_len = &const_clone_len,
                    };
                    chk.visit(arg_id) catch unreachable;
                    if (!chk.ok) {
                        diamond_ok = false;
                        break;
                    }
                }
                if (!diamond_ok) continue;

                // Enforce 0-trip fault safety whenever any arm load is not already proven
                // dereferenceable before `pre_bb`.
                if (needs_uncond_entry and !isGuaranteedExecutedBeforeTrapsOrExits(func, cfg, &aa, loop.header, cond_bb, in_loop_blk)) {
                    continue;
                }

                // === Commit diamond hoist into `pre_bb`! ===

                // 1. Clone any referenced in-loop constants into `pre_bb` before its terminator.
                var const_repl: []InstId = &.{};
                defer if (const_repl.len > 0) gpa.free(const_repl);
                if (const_clone_len > 0) {
                    const_repl = try gpa.alloc(InstId, num_insts);
                    @memset(const_repl, .none);
                    for (const_clones[0..const_clone_len]) |cid| {
                        const orig_c = func.instConst(cid).*;
                        const new_cid = InstId.fromIndex(@intCast(func.insts.items.len));
                        try func.insts.append(gpa, .{
                            .op = orig_c.op,
                            .ty = orig_c.ty,
                            .block = pre_bb,
                            .data = orig_c.data,
                        });
                        try insertBeforeTerminator(gpa, func, pre_bb, new_cid);
                        const_repl[cid.index()] = new_cid;
                    }
                }

                // 2. Snapshot `pre_bb`'s edge args to `loop.header` and direct triangle args
                //    before mutating `func.extra`.
                const pre_term_id = func.blockConst(pre_bb).terminator().?;
                const orig_pre_args = try gpa.dupe(InstId, func.extraInsts(func.instConst(pre_term_id).data.jmp.args));
                defer gpa.free(orig_pre_args);

                var mapped_direct_args: [MAX_JOIN_PARAMS]InstId = undefined;
                const mapped_direct_len = direct_args.len;
                for (direct_args, 0..) |arg_id, ai| {
                    mapped_direct_args[ai] = if (const_repl.len > 0 and arg_id.index() < const_repl.len and const_repl[arg_id.index()] != .none)
                        const_repl[arg_id.index()]
                    else
                        arg_id;
                }

                // 3. Create `h_join_bb`, move `join_bb.params` to `h_join_bb.params`, and
                //    terminate `h_join_bb` with `jmp loop.header(orig_pre_args)`.
                const h_join_bb = try func.addBlock(gpa);
                for (func.blockConst(join_bb).params.items) |pid| {
                    try func.blockPtr(h_join_bb).params.append(gpa, pid);
                    func.instPtr(pid).block = h_join_bb;
                }
                func.blockPtr(join_bb).params.clearRetainingCapacity();
                _ = try func.addJmp(gpa, h_join_bb, loop.header, orig_pre_args);

                // 4. Splice arms to target `h_join_bb` and rewrite any cloned constant operands.
                for (arms) |arm_opt| {
                    const arm_bb = arm_opt orelse continue;
                    if (const_repl.len > 0) {
                        for (func.blockConst(arm_bb).insts.items) |iid| {
                            simplify_cfg.rewriteOperands(func, iid, const_repl);
                        }
                    }
                    const arm_term_id = func.blockConst(arm_bb).terminator().?;
                    func.instPtr(arm_term_id).data.jmp.target = h_join_bb;
                }

                // 5. Replace `pre_bb`'s `jmp loop.header` with `br_if cond, new_t, new_e`.
                const new_t_bb = arm_t orelse h_join_bb;
                const new_t_args: []const InstId = if (arm_t == null) mapped_direct_args[0..mapped_direct_len] else &.{};
                const new_e_bb = arm_e orelse h_join_bb;
                const new_e_args: []const InstId = if (arm_e == null) mapped_direct_args[0..mapped_direct_len] else &.{};

                _ = func.blockPtr(pre_bb).insts.pop();
                func.instPtr(pre_term_id).block = .none;
                _ = try func.addBrIf(gpa, pre_bb, cond, new_t_bb, new_t_args, new_e_bb, new_e_args);

                // 6. Collapse the original diamond inside the loop: `cond_bb` jumps straight to `join_bb()`.
                _ = func.blockPtr(cond_bb).insts.pop();
                func.instPtr(cond_term_id).block = .none;
                _ = try func.addJmp(gpa, cond_bb, join_bb, &.{});

                stats.diamonds_hoisted += 1;
                any_hoisted = true;
                hoisted_this_round = true;
                break;
            }
        }

        if (!hoisted_this_round) break;
        cfg_ptr.deinit(gpa);
        cfg_ptr.* = try Cfg.compute(gpa, func);
    }

    return any_hoisted;
}

/// Promotes loop-carried memory loads (e.g. `self.pos` in `while (self.pos < self.src.len) { ... self.pos += 1; }`)
/// into a loop-header SSA block parameter when:
/// - the loop has a dedicated preheader (`jmp loop_hdr`) and contains no calls or opaque writes;
/// - every store in the loop either does not alias `[p + off]` or writes the exact same location and type;
/// Returns `true` iff `inst` (a non-volatile, non-atomic `.load`) is mathematically guaranteed
/// not to fault — either an in-bounds read from a local `StackSlot` or a proven-dereferenceable
/// non-optional Core Zest single-item pointer parameter load.
fn isProvenSafeLoad(func: *const Func, aa: *const AliasCtx, inst: *const Inst) bool {
    const ptr = inst.data.load.ptr;
    const off = inst.data.load.off;
    const size = inst.ty.byteSize(func.target);
    if (size > 0 and ptr.index() < aa.origins.len) {
        const orig = aa.origins[ptr.index()];
        if (orig.base == .slot and orig.off != null) {
            const slot_sz = func.slots.items[orig.base.slot.index()].size;
            const lo: i128 = @as(i128, orig.off.?) + @as(i128, off);
            if (lo >= 0 and lo + @as(i128, size) <= @as(i128, slot_sz)) return true;
        }
    }
    return isProvenDereferenceableParamLoad(func, aa, inst);
}

/// Returns `true` iff any unreachable block in `func` has a terminator edge targeting `target`.
///
/// Why: `Cfg.preds` only indexes reachable predecessors, whereas `verify` checks block-arg
/// arity on every block in `func.blocks`. Adding a new block parameter to `loop.header` while
/// an unreachable block still jumps to `loop.header` would leave a `BlockArgCountMismatch`.
fn hasUnreachablePredTargeting(func: *const Func, cfg: *const Cfg, target: BlockId) bool {
    for (func.blocks.items, 0..) |*blk, bi| {
        const bid = BlockId.fromIndex(@intCast(bi));
        if (bi < cfg.rpo_index.len and cfg.isReachable(bid)) continue;
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => if (term.data.jmp.target == target) return true,
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                if (br.then_bb == target or br.else_bb == target) return true;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                if (view.default_bb == target) return true;
                for (0..view.case_count) |ci| {
                    if (view.caseAt(func, @intCast(ci)).target == target) return true;
                }
            },
            else => {},
        }
    }
    return false;
}

/// Loop-carried memory scalar promotion (`promoteLoopMemory`) for single-entry natural loops.
///
/// Why: Tight scanner/parser/accumulator loops (e.g. `std.zig.Tokenizer.next` updating
/// `self.index`, or local-slot accumulators) repeatedly load, update, and store the same
/// loop-invariant scalar location `[ptr + off]`, incurring a 5-cycle store-to-load forwarding
/// stall on every iteration.
///
/// How: For each single-entry natural loop (innermost-first, including loops with `.br_table`
/// backedges and loops inside functions with unrelated irreducible cycles):
/// 1. Finds a candidate `[ptr + off]` loaded in `loop.header`'s fault-safe prefix and stored
///    at the exact same location/type in the loop, with no aliasing other stores, calls, or
///    memory barriers, and uniform reaching SSA values at all in-loop merges (no inner cycles).
/// 2. Hoists the initial load into the dedicated preheader `pre_bb`, threads a new block param
///    `v_phi` through `loop.header` and all `.jmp`/`.br_if`/`.br_table` backedges, and replaces
///    every exact-location load in the loop with its reaching SSA value.
/// 3. **Full store sinking (register promotion):** When additionally NO other load in the loop
///    may alias `[ptr + off]`, the loop contains no trapping ops, and EVERY loop exit edge is
///    dominated by an exact-location store (`out_stored[u] == true`), deletes all in-loop stores
///    to `[ptr + off]` and sinks the final store onto each loop exit edge (splitting conditional
///    or `br_table` exit edges into dedicated exit-store blocks). Otherwise, leaves the stores
///    in place so aliasing reads and early exits observe exact memory state while still
///    eliminating the store-to-load forwarding reload!
///
/// Returns `true` iff any CFG blocks were added (requiring `Cfg.compute` refresh).
fn promoteLoopMemory(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    stats: *Stats,
) Allocator.Error!bool {
    if (cfg.loops.len == 0) return false;

    const orig_num_blocks = func.blocks.items.len;
    const in_loop_blk = try gpa.alloc(bool, orig_num_blocks);
    defer gpa.free(in_loop_blk);
    const visited = try gpa.alloc(bool, orig_num_blocks);
    defer gpa.free(visited);
    const out_val = try gpa.alloc(InstId, orig_num_blocks);
    defer gpa.free(out_val);
    const out_stored = try gpa.alloc(bool, orig_num_blocks);
    defer gpa.free(out_stored);

    var rpo_lblocks: std.ArrayListUnmanaged(BlockId) = .empty;
    defer rpo_lblocks.deinit(gpa);
    const StoreInfo = struct { ptr: InstId, off: i32, size: u32, val_ty: ScalarType };
    var loop_stores: std.ArrayListUnmanaged(StoreInfo) = .empty;
    defer loop_stores.deinit(gpa);
    const LoadRepl = struct { ld: InstId, val: InstId };
    var repls: std.ArrayListUnmanaged(LoadRepl) = .empty;
    defer repls.deinit(gpa);
    var exact_stores: std.ArrayListUnmanaged(InstId) = .empty;
    defer exact_stores.deinit(gpa);
    var edge_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer edge_buf.deinit(gpa);

    // Sentinel ID representing the soon-to-be-created header block parameter `v_phi`.
    const SENTINEL_PHI = InstId.fromIndex(std.math.maxInt(u32) - 1);

    // Process loops innermost-first. Recompute `AliasCtx` per loop only if we actually mutated IR.
    var aa_opt: ?AliasCtx = null;
    defer if (aa_opt) |*a| a.deinit(gpa);
    var cfg_changed = false;

    var li: usize = cfg.loops.len;
    while (li > 0) {
        li -= 1;
        const loop = &cfg.loops[li];
        const lblocks = cfg.loopBlocks(LoopId.fromIndex(@intCast(li)));

        @memset(in_loop_blk, false);
        for (lblocks) |bid| in_loop_blk[bid.index()] = true;

        const pre_bb = findDedicatedPreheader(func, cfg, loop, lblocks, in_loop_blk) orelse continue;
        // Guard: skip if any unreachable block still targets `loop.header` (adding a header
        // block param would leave an unreachable edge with mismatched arg count).
        if (hasUnreachablePredTargeting(func, cfg, loop.header)) continue;

        // Verify all backedges targeting `loop.header` use `.jmp`, `.br_if`, or `.br_table`.
        var backedges_ok = true;
        var has_backedge = false;
        for (cfg.preds(loop.header)) |p| {
            if (!in_loop_blk[p.index()]) continue;
            has_backedge = true;
            const tid = func.blockConst(p).terminator() orelse {
                backedges_ok = false;
                break;
            };
            const top = func.instConst(tid).op;
            if (top != .jmp and top != .br_if and top != .br_table) {
                backedges_ok = false;
                break;
            }
        }
        if (!backedges_ok or !has_backedge) continue;

        const num_insts = func.insts.items.len;
        const in_loop_def = try gpa.alloc(bool, num_insts);
        defer gpa.free(in_loop_def);
        @memset(in_loop_def, false);

        loop_stores.clearRetainingCapacity();
        var has_blocker = false;
        var has_vload_ext = false;
        var has_trapping_op = false;
        for (lblocks) |bid| {
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| in_loop_def[pid.index()] = true;
            for (blk.insts.items) |iid| {
                in_loop_def[iid.index()] = true;
                const inst = func.instConst(iid);
                switch (inst.op) {
                    .load => {
                        if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) {
                            has_blocker = true;
                        }
                    },
                    .vload_ext => {
                        has_vload_ext = true;
                        if (inst.data.vload_ext.flags.is_volatile or inst.data.vload_ext.flags.is_atomic) {
                            has_blocker = true;
                        }
                    },
                    .store => {
                        if (inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic) {
                            has_blocker = true;
                        }
                        const vty = func.instConst(inst.data.store.val).ty;
                        try loop_stores.append(gpa, .{
                            .ptr = inst.data.store.ptr,
                            .off = inst.data.store.off,
                            .size = vty.byteSize(func.target),
                            .val_ty = vty,
                        });
                    },
                    .call, .call_indirect, .memcpy, .memmove, .memset, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => {
                        has_blocker = true;
                    },
                    .div_u, .div_s, .rem_u, .rem_s, .float_to_int_s, .float_to_int_u, .trap, .unreach => {
                        has_trapping_op = true;
                    },
                    else => {},
                }
            }
        }
        if (has_blocker or loop_stores.items.len == 0) continue;

        if (aa_opt == null) {
            aa_opt = try AliasCtx.compute(gpa, func, cfg);
        }
        const aa = &aa_opt.?;

        rpo_lblocks.clearRetainingCapacity();
        for (cfg.rpo) |bid| {
            if (in_loop_blk[bid.index()]) try rpo_lblocks.append(gpa, bid);
        }
        if (rpo_lblocks.items.len == 0 or rpo_lblocks.items[0] != loop.header) continue;

        // Scan the fault-safe prefix of `loop.header` for a promotable loop-carried load.
        const hdr_insts = func.blockConst(loop.header).insts.items;
        var saw_may_fault_load = false;
        for (hdr_insts) |cand_id| {
            const cand = func.instConst(cand_id);
            const stops_prefix = switch (cand.op) {
                .call, .call_indirect, .call_ret2, .div_u, .div_s, .rem_u, .rem_s, .float_to_int_s, .float_to_int_u, .trap, .unreach, .store, .memcpy, .memmove, .memset, .vload_ext, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => true,
                .load => cand.data.load.flags.is_volatile or cand.data.load.flags.is_atomic,
                else => false,
            };
            if (stops_prefix) break;
            if (cand.op != .load) continue;
            const ptr = cand.data.load.ptr;
            const off = cand.data.load.off;
            const ty = cand.ty;
            const sz = ty.byteSize(func.target);
            const cand_proven_safe = isProvenSafeLoad(func, aa, cand);
            const cand_ok_after_fault_load = !saw_may_fault_load or cand_proven_safe or
                isLocationDereferencedBeforePreheader(func, cfg, aa, pre_bb, loop.header, ptr, off, sz, cand.data.load.flags.alignment());
            if (!cand_proven_safe) saw_may_fault_load = true;
            if (!cand_ok_after_fault_load) continue;
            if (sz == 0 or ptr.index() >= in_loop_def.len or in_loop_def[ptr.index()]) continue;

            // Every store in the loop must either be NoAlias or an exact-location store of type `ty`.
            var has_exact_store = false;
            var alias_ok = true;
            for (loop_stores.items) |st| {
                if (aa.sameExactLoc(ptr, off, st.ptr, st.off)) {
                    if (st.val_ty != ty or st.size != sz) {
                        alias_ok = false;
                        break;
                    }
                    has_exact_store = true;
                } else if (aa.mayStoreClobber(st.ptr, st.off, st.size, ptr, off, sz, cand.data.load.flags)) {
                    alias_ok = false;
                    break;
                }
            }
            if (!alias_ok or !has_exact_store) continue;

            // Forward RPO dataflow over the loop to verify every in-loop merge agrees on one
            // reaching value, collect exact loads/stores, and check store-sinking safety.
            @memset(visited, false);
            @memset(out_val, .none);
            @memset(out_stored, false);
            repls.clearRetainingCapacity();
            exact_stores.clearRetainingCapacity();

            var flow_ok = true;
            var has_other_aliasing_load = has_vload_ext;
            var has_other_may_fault_load = false;
            for (rpo_lblocks.items) |bid| {
                var cur_val: InstId = .none;
                var cur_stored = false;
                if (bid == loop.header) {
                    cur_val = SENTINEL_PHI;
                    cur_stored = false;
                } else {
                    const preds = cfg.preds(bid);
                    if (preds.len == 0) {
                        flow_ok = false;
                        break;
                    }
                    cur_stored = true;
                    for (preds) |p| {
                        if (!in_loop_blk[p.index()] or !visited[p.index()]) {
                            flow_ok = false;
                            break;
                        }
                        const pv = out_val[p.index()];
                        if (cur_val == .none) {
                            cur_val = pv;
                        } else if (cur_val != pv) {
                            flow_ok = false;
                            break;
                        }
                        if (!out_stored[p.index()]) cur_stored = false;
                    }
                    if (!flow_ok) break;
                }

                for (func.blockConst(bid).insts.items) |iid| {
                    const inst = func.instConst(iid);
                    if (inst.op == .load) {
                        if (aa.sameExactLoc(ptr, off, inst.data.load.ptr, inst.data.load.off)) {
                            if (inst.ty == ty) {
                                try repls.append(gpa, .{ .ld = iid, .val = cur_val });
                            } else {
                                // Mixed-width load of same address: cannot sink stores; keep load.
                                has_other_aliasing_load = true;
                            }
                        } else {
                            if (!has_other_aliasing_load) {
                                const lsz = inst.ty.byteSize(func.target);
                                if (aa.mayAlias(inst.data.load.ptr, inst.data.load.off, lsz, ptr, off, sz)) {
                                    has_other_aliasing_load = true;
                                }
                            }
                            if (!has_other_may_fault_load and !isProvenSafeLoad(func, aa, inst)) {
                                has_other_may_fault_load = true;
                            }
                        }
                    } else if (inst.op == .store) {
                        if (aa.sameExactLoc(ptr, off, inst.data.store.ptr, inst.data.store.off)) {
                            cur_val = inst.data.store.val;
                            cur_stored = true;
                            try exact_stores.append(gpa, iid);
                        }
                    }
                }
                visited[bid.index()] = true;
                out_val[bid.index()] = cur_val;
                out_stored[bid.index()] = cur_stored;
            }
            if (!flow_ok or repls.items.len == 0) continue;

            // Verify every backedge pred was visited and has a valid value.
            for (cfg.preds(loop.header)) |p| {
                if (!in_loop_blk[p.index()]) continue;
                if (!visited[p.index()] or out_val[p.index()] == .none) {
                    flow_ok = false;
                    break;
                }
            }
            if (!flow_ok) continue;

            // Determine whether full store-sinking scalar promotion is 100% race/trap/alias-safe:
            // every loop exit path must be dominated by an exact store (`out_stored[u] == true`),
            // and for non-local-slot locations we must not sink a store past a potentially-faulting
            // load of another pointer.
            const is_uncaptured_slot = ptr.index() < aa.origins.len and
                aa.origins[ptr.index()].base == .slot and
                !aa.slot_captured[aa.origins[ptr.index()].base.slot.index()];
            var can_sink_stores = !has_other_aliasing_load and !has_trapping_op and
                (is_uncaptured_slot or !has_other_may_fault_load) and exact_stores.items.len > 0;
            if (can_sink_stores) {
                for (rpo_lblocks.items) |u| {
                    const tid = func.blockConst(u).terminator() orelse {
                        can_sink_stores = false;
                        break;
                    };
                    const term = func.instConst(tid);
                    var has_exit = false;
                    switch (term.op) {
                        .ret => has_exit = true,
                        .jmp => {
                            const t = term.data.jmp.target;
                            if (t.index() >= orig_num_blocks or !in_loop_blk[t.index()]) has_exit = true;
                        },
                        .br_if => {
                            const br = func.getBrIf(term.data.br_if.payload);
                            if (br.then_bb.index() >= orig_num_blocks or !in_loop_blk[br.then_bb.index()]) has_exit = true;
                            if (br.else_bb.index() >= orig_num_blocks or !in_loop_blk[br.else_bb.index()]) has_exit = true;
                        },
                        .br_table => {
                            const view = func.getBrTable(term.data.br_table.payload);
                            if (view.default_bb.index() >= orig_num_blocks or !in_loop_blk[view.default_bb.index()]) {
                                has_exit = true;
                            } else {
                                for (0..view.case_count) |ci| {
                                    const c = view.caseAt(func, @intCast(ci));
                                    if (c.target.index() >= orig_num_blocks or !in_loop_blk[c.target.index()]) {
                                        has_exit = true;
                                        break;
                                    }
                                }
                            }
                        },
                        else => {
                            can_sink_stores = false;
                            break;
                        },
                    }
                    if (has_exit and !out_stored[u.index()]) {
                        can_sink_stores = false;
                        break;
                    }
                }
            }

            // Capture conservative minimum alignment across ALL exact stores before mutating IR.
            var sink_store_flags = if (exact_stores.items.len > 0)
                func.instConst(exact_stores.items[0]).data.store.flags
            else
                cand.data.load.flags;
            if (exact_stores.items.len > 1) {
                for (exact_stores.items[1..]) |st_id| {
                    sink_store_flags.align_log2 = @min(
                        sink_store_flags.align_log2,
                        func.instConst(st_id).data.store.flags.align_log2,
                    );
                }
            }

            // Commit promotion!
            // 1. Insert initial load in `pre_bb` before its `.jmp` terminator.
            const v_init = InstId.fromIndex(@intCast(func.insts.items.len));
            try func.insts.append(gpa, .{
                .op = .load,
                .ty = ty,
                .block = pre_bb,
                .data = .{ .load = .{ .ptr = ptr, .off = off, .flags = cand.data.load.flags } },
            });
            try insertBeforeTerminator(gpa, func, pre_bb, v_init);

            // 2. Add loop-carried block parameter `v_phi` to `loop.header`.
            const v_phi = try func.addBlockParam(gpa, loop.header, ty);

            // 3. Append `v_init` to `pre_bb`'s `.jmp` edge args, and `out_val[latch]` to every backedge.
            const pre_term_id = func.blockConst(pre_bb).terminator().?;
            edge_buf.clearRetainingCapacity();
            try edge_buf.appendSlice(gpa, func.extraInsts(func.instConst(pre_term_id).data.jmp.args));
            try edge_buf.append(gpa, v_init);
            const pre_new_args = try func.addInstList(gpa, edge_buf.items);
            func.instPtr(pre_term_id).data.jmp.args = pre_new_args;

            const hdr_preds = cfg.preds(loop.header);
            for (hdr_preds, 0..) |p, pi| {
                if (!in_loop_blk[p.index()]) continue;
                // Deduplicate multi-edge predecessors (e.g. `br_if`/`br_table` with multiple arms to `loop.header`).
                var dup = false;
                for (hdr_preds[0..pi]) |prev_p| {
                    if (prev_p == p) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                const raw_v = out_val[p.index()];
                const edge_v = if (raw_v == SENTINEL_PHI) v_phi else raw_v;
                const pt_id = func.blockConst(p).terminator().?;
                const pt = func.instConst(pt_id);
                switch (pt.op) {
                    .jmp => {
                        edge_buf.clearRetainingCapacity();
                        try edge_buf.appendSlice(gpa, func.extraInsts(pt.data.jmp.args));
                        try edge_buf.append(gpa, edge_v);
                        const new_range = try func.addInstList(gpa, edge_buf.items);
                        func.instPtr(pt_id).data.jmp.args = new_range;
                    },
                    .br_if => {
                        const payload = pt.data.br_if.payload;
                        const br = func.getBrIf(payload);
                        if (br.then_bb == loop.header) {
                            edge_buf.clearRetainingCapacity();
                            try edge_buf.appendSlice(gpa, func.extraInsts(br.then_args));
                            try edge_buf.append(gpa, edge_v);
                            const new_range = try func.addInstList(gpa, edge_buf.items);
                            func.extra.items[payload + 1] = new_range.start;
                            func.extra.items[payload + 2] = new_range.len;
                        }
                        if (br.else_bb == loop.header) {
                            edge_buf.clearRetainingCapacity();
                            try edge_buf.appendSlice(gpa, func.extraInsts(br.else_args));
                            try edge_buf.append(gpa, edge_v);
                            const new_range = try func.addInstList(gpa, edge_buf.items);
                            func.extra.items[payload + 4] = new_range.start;
                            func.extra.items[payload + 5] = new_range.len;
                        }
                    },
                    .br_table => {
                        const payload = pt.data.br_table.payload;
                        const view = func.getBrTable(payload);
                        if (view.default_bb == loop.header) {
                            edge_buf.clearRetainingCapacity();
                            try edge_buf.appendSlice(gpa, func.extraInsts(view.default_args));
                            try edge_buf.append(gpa, edge_v);
                            const new_range = try func.addInstList(gpa, edge_buf.items);
                            func.extra.items[payload + 1] = new_range.start;
                            func.extra.items[payload + 2] = new_range.len;
                        }
                        for (0..view.case_count) |ci| {
                            const c = view.caseAt(func, @intCast(ci));
                            if (c.target == loop.header) {
                                edge_buf.clearRetainingCapacity();
                                try edge_buf.appendSlice(gpa, func.extraInsts(c.args));
                                try edge_buf.append(gpa, edge_v);
                                const new_range = try func.addInstList(gpa, edge_buf.items);
                                const off_c = view.cases_base + @as(u32, @intCast(ci)) * 7;
                                func.extra.items[off_c + 5] = new_range.start;
                                func.extra.items[off_c + 6] = new_range.len;
                            }
                        }
                    },
                    else => unreachable,
                }
            }

            // 4. Rewrite all uses of every promoted load (resolving any chains) and delete them.
            const repl_map = try gpa.alloc(InstId, func.insts.items.len);
            defer gpa.free(repl_map);
            @memset(repl_map, .none);
            for (repls.items) |r| {
                repl_map[r.ld.index()] = if (r.val == SENTINEL_PHI) v_phi else r.val;
            }
            for (repl_map, 0..) |r, idx| {
                if (r == .none) continue;
                var cur = r;
                var steps: usize = 0;
                while (cur.index() < repl_map.len and repl_map[cur.index()] != .none and steps < repl_map.len) : (steps += 1) {
                    const next = repl_map[cur.index()];
                    if (next == cur) break;
                    cur = next;
                }
                repl_map[idx] = cur;
            }
            for (func.blocks.items) |*blk| {
                for (blk.insts.items) |iid| {
                    simplify_cfg.rewriteOperands(func, iid, repl_map);
                }
            }
            for (repls.items) |r| {
                const blk_id = func.instConst(r.ld).block;
                if (blk_id != .none) {
                    removeInstFromBlock(func, blk_id, r.ld);
                    func.instPtr(r.ld).block = .none;
                    stats.loads_promoted += 1;
                }
            }

            // 5. If full store sinking is safe, delete all in-loop exact stores and emit the
            //    final store on every loop exit edge.
            if (can_sink_stores) {
                for (exact_stores.items) |st_id| {
                    const blk_id = func.instConst(st_id).block;
                    if (blk_id != .none) {
                        removeInstFromBlock(func, blk_id, st_id);
                        func.instPtr(st_id).block = .none;
                        stats.stores_sunk += 1;
                    }
                }

                for (rpo_lblocks.items) |u| {
                    const raw_v = out_val[u.index()];
                    var exit_v = if (raw_v == SENTINEL_PHI) v_phi else raw_v;
                    if (exit_v.index() < repl_map.len and repl_map[exit_v.index()] != .none) {
                        exit_v = repl_map[exit_v.index()];
                    }
                    const tid = func.blockConst(u).terminator().?;
                    const term = func.instConst(tid);
                    switch (term.op) {
                        .ret => {
                            const st_new = InstId.fromIndex(@intCast(func.insts.items.len));
                            try func.insts.append(gpa, .{
                                .op = .store,
                                .ty = .void,
                                .block = u,
                                .data = .{ .store = .{ .ptr = ptr, .val = exit_v, .off = off, .flags = sink_store_flags } },
                            });
                            try insertBeforeTerminator(gpa, func, u, st_new);
                        },
                        .jmp => {
                            const tgt = term.data.jmp.target;
                            if (tgt.index() >= orig_num_blocks or !in_loop_blk[tgt.index()]) {
                                const st_new = InstId.fromIndex(@intCast(func.insts.items.len));
                                try func.insts.append(gpa, .{
                                    .op = .store,
                                    .ty = .void,
                                    .block = u,
                                    .data = .{ .store = .{ .ptr = ptr, .val = exit_v, .off = off, .flags = sink_store_flags } },
                                });
                                try insertBeforeTerminator(gpa, func, u, st_new);
                            }
                        },
                        .br_if => {
                            const payload = term.data.br_if.payload;
                            const br = func.getBrIf(payload);
                            if (br.then_bb.index() >= orig_num_blocks or !in_loop_blk[br.then_bb.index()]) {
                                const orig_args = try gpa.dupe(InstId, func.extraInsts(br.then_args));
                                defer gpa.free(orig_args);
                                const exit_bb = try func.addBlock(gpa);
                                _ = try func.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{
                                    .ptr = ptr,
                                    .val = exit_v,
                                    .off = off,
                                    .flags = sink_store_flags,
                                } });
                                _ = try func.addJmp(gpa, exit_bb, br.then_bb, orig_args);
                                func.extra.items[payload + 0] = @backingInt(exit_bb);
                                func.extra.items[payload + 1] = 0;
                                func.extra.items[payload + 2] = 0;
                                cfg_changed = true;
                            }
                            if (br.else_bb.index() >= orig_num_blocks or !in_loop_blk[br.else_bb.index()]) {
                                const orig_args = try gpa.dupe(InstId, func.extraInsts(br.else_args));
                                defer gpa.free(orig_args);
                                const exit_bb = try func.addBlock(gpa);
                                _ = try func.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{
                                    .ptr = ptr,
                                    .val = exit_v,
                                    .off = off,
                                    .flags = sink_store_flags,
                                } });
                                _ = try func.addJmp(gpa, exit_bb, br.else_bb, orig_args);
                                func.extra.items[payload + 3] = @backingInt(exit_bb);
                                func.extra.items[payload + 4] = 0;
                                func.extra.items[payload + 5] = 0;
                                cfg_changed = true;
                            }
                        },
                        .br_table => {
                            const payload = term.data.br_table.payload;
                            const view = func.getBrTable(payload);
                            if (view.default_bb.index() >= orig_num_blocks or !in_loop_blk[view.default_bb.index()]) {
                                const orig_args = try gpa.dupe(InstId, func.extraInsts(view.default_args));
                                defer gpa.free(orig_args);
                                const exit_bb = try func.addBlock(gpa);
                                _ = try func.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{
                                    .ptr = ptr,
                                    .val = exit_v,
                                    .off = off,
                                    .flags = sink_store_flags,
                                } });
                                _ = try func.addJmp(gpa, exit_bb, view.default_bb, orig_args);
                                func.extra.items[payload + 0] = @backingInt(exit_bb);
                                func.extra.items[payload + 1] = 0;
                                func.extra.items[payload + 2] = 0;
                                cfg_changed = true;
                            }
                            for (0..view.case_count) |ci| {
                                const c = view.caseAt(func, @intCast(ci));
                                if (c.target.index() >= orig_num_blocks or !in_loop_blk[c.target.index()]) {
                                    const orig_args = try gpa.dupe(InstId, func.extraInsts(c.args));
                                    defer gpa.free(orig_args);
                                    const exit_bb = try func.addBlock(gpa);
                                    _ = try func.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{
                                        .ptr = ptr,
                                        .val = exit_v,
                                        .off = off,
                                        .flags = sink_store_flags,
                                    } });
                                    _ = try func.addJmp(gpa, exit_bb, c.target, orig_args);
                                    const off_c = view.cases_base + @as(u32, @intCast(ci)) * 7;
                                    func.extra.items[off_c + 4] = @backingInt(exit_bb);
                                    func.extra.items[off_c + 5] = 0;
                                    func.extra.items[off_c + 6] = 0;
                                    cfg_changed = true;
                                }
                            }
                        },
                        else => unreachable,
                    }
                }
            }

            // Invalidate `aa_opt` because `func.insts.items` grew with `v_init` & `v_phi`.
            if (aa_opt) |*a| {
                a.deinit(gpa);
                aa_opt = null;
            }
            // If exit-edge splitting added CFG blocks, stop immediately so the caller refreshes
            // `Cfg` before processing enclosing outer loops (avoids stale `preds`/`loopBlocks`).
            if (cfg_changed) return true;
            break; // At most 1 promoted location per loop per pass keeps `in_loop_def` exact.
        }
    }
    return cfg_changed;
}

fn removeInstFromBlock(func: *Func, bb: BlockId, iid: InstId) void {
    const blk = func.blockPtr(bb);
    for (blk.insts.items, 0..) |x, i| {
        if (x == iid) {
            _ = blk.insts.orderedRemove(i);
            return;
        }
    }
    unreachable;
}

fn insertBeforeTerminator(gpa: Allocator, func: *Func, bb: BlockId, iid: InstId) Allocator.Error!void {
    const blk = func.blockPtr(bb);
    assert(blk.insts.items.len >= 1);
    try blk.insts.insert(gpa, blk.insts.items.len - 1, iid);
    func.instPtr(iid).block = bb;
}

/// Unswitches loops containing a loop-invariant `br_if` condition (e.g. `map.size == 0`,
/// `map.metadata == null`, `len >= 4`). Strictly verifies that no loop-defined value is used
/// directly outside the loop (LCSSA check), guaranteeing 100% SSA dominance preservation!
fn runLoopUnswitch(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    stats: *Stats,
) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    const num_insts = func.insts.items.len;

    const in_loop_blk = try gpa.alloc(bool, num_blocks);
    defer gpa.free(in_loop_blk);
    const in_loop_def = try gpa.alloc(bool, num_insts);
    defer gpa.free(in_loop_def);

    var any_unswitched = false;
    var unswitch_count: u32 = 0;

    // Scan innermost-first; stop after 1 unswitch per call (caller recomputes CFG if needed)
    // or up to 2 total on independent loops.
    var li: usize = cfg.loops.len;
    while (li > 0 and unswitch_count < 1) {
        li -= 1;
        const loop = &cfg.loops[li];
        const lblocks = cfg.loopBlocks(LoopId.fromIndex(@intCast(li)));
        if (lblocks.len == 0 or lblocks.len > 20) continue;

        var total_insts: usize = 0;
        for (lblocks) |bid| total_insts += func.blockConst(bid).insts.items.len;
        if (total_insts > 200) continue;

        @memset(in_loop_blk, false);
        @memset(in_loop_def, false);
        var has_gpu_sync = false;
        for (lblocks) |bid| {
            in_loop_blk[bid.index()] = true;
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| in_loop_def[pid.index()] = true;
            for (blk.insts.items) |iid| {
                in_loop_def[iid.index()] = true;
                switch (func.instConst(iid).op) {
                    .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => has_gpu_sync = true,
                    else => {},
                }
            }
        }
        // Duplicating GPU barriers, subgroup collectives, or atomics across unswitched
        // loop clones breaks convergence and barrier-site identity on SIMT hardware.
        if (has_gpu_sync) continue;

        // Require dedicated `.jmp` preheader (1 external pred to `loop.header`, no external edges to other loop blocks).
        const hdr = loop.header;
        if (hdr.index() == 0) continue;
        var pre_bb: BlockId = .none;
        var ext_preds: usize = 0;
        for (cfg.preds(hdr)) |p| {
            if (!in_loop_blk[p.index()]) {
                pre_bb = p;
                ext_preds += 1;
            }
        }
        if (ext_preds != 1) continue;
        const pre_term_id = func.blockConst(pre_bb).terminator() orelse continue;
        const pre_term = func.instConst(pre_term_id);
        if (pre_term.op != .jmp or pre_term.data.jmp.target != hdr) continue;

        // Verify single-entry (no non-header loop block has an external predecessor).
        var single_entry = true;
        for (lblocks) |bid| {
            if (bid == hdr) continue;
            for (cfg.preds(bid)) |p| {
                if (!in_loop_blk[p.index()]) {
                    single_entry = false;
                    break;
                }
            }
            if (!single_entry) break;
        }
        if (!single_entry) continue;

        // Check LCSSA: find any in-loop defs used outside the loop.
        // If any escape, we can still insert LCSSA block params on demand when the loop
        // has a single dedicated exit block `exit_bb` (all preds inside the loop, no br_table)
        // that dominates every outside-loop use and whose preds are all dominated by each def.
        var escaped_vals: std.ArrayListUnmanaged(InstId) = .empty;
        defer escaped_vals.deinit(gpa);
        var exit_bb: BlockId = .none;
        var can_lcssa = true;
        {
            const LcssaCollect = struct {
                gpa: Allocator,
                in_loop_def: []const bool,
                escaped: *std.ArrayListUnmanaged(InstId),
                use_bb: BlockId = .none,
                exit_bb: BlockId = .none,
                cfg: *const Cfg,
                ok: bool = true,
                fn visit(c: *@This(), op_id: InstId) Allocator.Error!void {
                    if (!c.ok) return;
                    if (op_id != .none and op_id.index() < c.in_loop_def.len and c.in_loop_def[op_id.index()]) {
                        if (c.exit_bb == .none or !c.cfg.dominates(c.exit_bb, c.use_bb)) {
                            c.ok = false;
                            return;
                        }
                        for (c.escaped.items) |ev| {
                            if (ev == op_id) return;
                        }
                        if (c.escaped.items.len >= 16) {
                            c.ok = false;
                            return;
                        }
                        try c.escaped.append(c.gpa, op_id);
                    }
                }
            };

            // Identify single exit block (if any).
            var exit_count: usize = 0;
            for (cfg.rpo) |s| {
                if (in_loop_blk[s.index()]) continue;
                var has_loop_pred = false;
                for (cfg.preds(s)) |p| {
                    if (in_loop_blk[p.index()]) {
                        has_loop_pred = true;
                        break;
                    }
                }
                if (has_loop_pred) {
                    if (exit_bb == .none) {
                        exit_bb = s;
                        exit_count = 1;
                    } else if (exit_bb != s) {
                        exit_count += 1;
                    }
                }
            }
            if (exit_count != 1 or exit_bb.index() == 0) {
                exit_bb = .none;
            } else {
                // Verify all predecessors of `exit_bb` are inside the loop and none is `.br_table`.
                for (cfg.preds(exit_bb)) |p| {
                    if (!in_loop_blk[p.index()]) {
                        exit_bb = .none;
                        break;
                    }
                    const pt_id = func.blockConst(p).terminator() orelse {
                        exit_bb = .none;
                        break;
                    };
                    const pt_op = func.instConst(pt_id).op;
                    if (pt_op != .jmp and pt_op != .br_if) {
                        exit_bb = .none;
                        break;
                    }
                }
            }

            var lc: LcssaCollect = .{
                .gpa = gpa,
                .in_loop_def = in_loop_def,
                .escaped = &escaped_vals,
                .exit_bb = exit_bb,
                .cfg = cfg,
            };
            for (cfg.rpo) |bid| {
                if (in_loop_blk[bid.index()]) continue;
                lc.use_bb = bid;
                for (func.blockConst(bid).insts.items) |iid| {
                    try func.forEachOperand(func.instConst(iid), &lc, Allocator.Error, LcssaCollect.visit);
                    if (!lc.ok) break;
                }
                if (!lc.ok) break;
            }
            if (!lc.ok) {
                can_lcssa = false;
            } else if (escaped_vals.items.len > 0) {
                // Verify every escaping def dominates every predecessor of `exit_bb`.
                for (escaped_vals.items) |ev| {
                    const def_bb = func.instConst(ev).block;
                    if (def_bb == .none) {
                        can_lcssa = false;
                        break;
                    }
                    for (cfg.preds(exit_bb)) |p| {
                        if (!cfg.dominates(def_bb, p)) {
                            can_lcssa = false;
                            break;
                        }
                    }
                    if (!can_lcssa) break;
                }
            }
        }
        if (!can_lcssa) continue;

        // Find a loop-invariant `br_if` condition inside `loop`!
        var inv_cond: InstId = .none;
        for (lblocks) |bid| {
            const term_id = func.blockConst(bid).terminator() orelse continue;
            const term = func.instConst(term_id);
            if (term.op == .br_if) {
                const br = func.getBrIf(term.data.br_if.payload);
                const c = term.data.br_if.cond;
                if (br.then_bb != br.else_bb and !in_loop_def[c.index()] and func.instConst(c).op != .iconst) {
                    inv_cond = c;
                    break;
                }
            }
        }
        if (inv_cond == .none) continue;

        // Insert on-demand LCSSA block params on `exit_bb` for any escaping in-loop defs!
        if (escaped_vals.items.len > 0) {
            const lcssa_map = try gpa.alloc(InstId, num_insts);
            defer gpa.free(lcssa_map);
            @memset(lcssa_map, .none);

            for (escaped_vals.items) |ev| {
                const p_exit = try func.addBlockParam(gpa, exit_bb, func.instConst(ev).ty);
                lcssa_map[ev.index()] = p_exit;
            }
            for (cfg.rpo) |bid| {
                if (in_loop_blk[bid.index()]) continue;
                for (func.blockConst(bid).insts.items) |iid| {
                    simplify_cfg.rewriteOperands(func, iid, lcssa_map);
                }
            }
            var edge_buf: std.ArrayListUnmanaged(InstId) = .empty;
            defer edge_buf.deinit(gpa);
            const exit_preds = cfg.preds(exit_bb);
            for (exit_preds, 0..) |p, pi| {
                var dup_pred = false;
                for (exit_preds[0..pi]) |prev| {
                    if (prev == p) {
                        dup_pred = true;
                        break;
                    }
                }
                if (dup_pred) continue;
                const pt_id = func.blockConst(p).terminator().?;
                const pt = func.instConst(pt_id);
                switch (pt.op) {
                    .jmp => {
                        edge_buf.clearRetainingCapacity();
                        try edge_buf.appendSlice(gpa, func.extraInsts(pt.data.jmp.args));
                        try edge_buf.appendSlice(gpa, escaped_vals.items);
                        const new_range = try func.addInstList(gpa, edge_buf.items);
                        func.instPtr(pt_id).data.jmp.args = new_range;
                    },
                    .br_if => {
                        const payload = pt.data.br_if.payload;
                        const br = func.getBrIf(payload);
                        if (br.then_bb == exit_bb) {
                            edge_buf.clearRetainingCapacity();
                            try edge_buf.appendSlice(gpa, func.extraInsts(br.then_args));
                            try edge_buf.appendSlice(gpa, escaped_vals.items);
                            const new_range = try func.addInstList(gpa, edge_buf.items);
                            func.extra.items[payload + 1] = new_range.start;
                            func.extra.items[payload + 2] = new_range.len;
                        }
                        if (br.else_bb == exit_bb) {
                            edge_buf.clearRetainingCapacity();
                            try edge_buf.appendSlice(gpa, func.extraInsts(br.else_args));
                            try edge_buf.appendSlice(gpa, escaped_vals.items);
                            const new_range = try func.addInstList(gpa, edge_buf.items);
                            func.extra.items[payload + 4] = new_range.start;
                            func.extra.items[payload + 5] = new_range.len;
                        }
                    },
                    else => unreachable,
                }
            }
        }

        // Clone `loop` into `L_false`; specialize original `loop` for `inv_cond = 1` and clone for `inv_cond = 0`!
        const block_map = try gpa.alloc(BlockId, num_blocks);
        defer gpa.free(block_map);
        @memset(block_map, .none);

        const inst_map = try gpa.alloc(InstId, num_insts);
        defer gpa.free(inst_map);
        @memset(inst_map, .none);

        // 1. Allocate cloned blocks & cloned block params.
        for (lblocks) |old_bb| {
            const new_bb = try func.addBlock(gpa);
            block_map[old_bb.index()] = new_bb;
            const param_count = func.blockConst(old_bb).params.items.len;
            for (0..param_count) |pi| {
                const old_pid = func.blockConst(old_bb).params.items[pi];
                const pty = func.instConst(old_pid).ty;
                const new_pid = try func.addBlockParam(gpa, new_bb, pty);
                inst_map[old_pid.index()] = new_pid;
            }
        }

        // 2. Pre-allocate cloned inst slots for every instruction in `lblocks` so forward/self refs map cleanly.
        const mapInst = struct {
            fn f(im: []const InstId, id: InstId) InstId {
                if (id == .none or id.index() >= im.len) return id;
                return if (im[id.index()] != .none) im[id.index()] else id;
            }
        }.f;
        const mapBlock = struct {
            fn f(bm: []const BlockId, b: BlockId) BlockId {
                if (b == .none or b.index() >= bm.len) return b;
                return if (bm[b.index()] != .none) bm[b.index()] else b;
            }
        }.f;

        for (lblocks) |old_bb| {
            const new_bb = block_map[old_bb.index()];
            const inst_count = func.blockConst(old_bb).insts.items.len;
            for (0..inst_count) |ii| {
                const old_iid = func.blockConst(old_bb).insts.items[ii];
                const old_inst = func.instConst(old_iid).*;
                const new_iid = try func.appendInst(gpa, new_bb, old_inst.op, old_inst.ty, old_inst.data);
                inst_map[old_iid.index()] = new_iid;
            }
        }

        // Create constant 1 (for original loop = true branch) and 0 (for cloned loop = false branch) in `pre_bb`.
        const c_true = try func.appendInst(gpa, pre_bb, .iconst, .i1, .{ .imm64 = 1 });
        _ = func.blockPtr(pre_bb).insts.pop();
        try insertBeforeTerminator(gpa, func, pre_bb, c_true);

        const c_false = try func.appendInst(gpa, pre_bb, .iconst, .i1, .{ .imm64 = 0 });
        _ = func.blockPtr(pre_bb).insts.pop();
        try insertBeforeTerminator(gpa, func, pre_bb, c_false);

        // 3. Rewrite all operands, extra lists, and block targets in the cloned loop,
        //    and replace `inv_cond` -> `c_false` in clone, `inv_cond` -> `c_true` in original!
        var tmp_args: std.ArrayListUnmanaged(InstId) = .empty;
        defer tmp_args.deinit(gpa);

        for (lblocks) |old_bb| {
            const new_bb = block_map[old_bb.index()];
            const inst_count = func.blockConst(old_bb).insts.items.len;
            for (0..inst_count) |ii| {
                const old_iid = func.blockConst(old_bb).insts.items[ii];
                const new_iid = func.blockConst(new_bb).insts.items[ii];

                // Specialize `br_if inv_cond` and `select inv_cond` in original loop to `c_true`.
                const old_op = func.instConst(old_iid).op;
                if (old_op == .br_if and func.instConst(old_iid).data.br_if.cond == inv_cond) {
                    func.instPtr(old_iid).data.br_if.cond = c_true;
                } else if (old_op == .select and func.instConst(old_iid).data.select.cond == inv_cond) {
                    func.instPtr(old_iid).data.select.cond = c_true;
                }

                try remapClonedInst(gpa, func, new_iid, inst_map, block_map, mapInst, mapBlock, inv_cond, c_false, &tmp_args);
            }
        }

        // 4. Replace `pre_bb`'s `jmp hdr(args)` with `br_if inv_cond, hdr(args), new_hdr(args)`!
        const orig_args_copy = try gpa.dupe(InstId, func.extraInsts(func.instConst(pre_term_id).data.jmp.args));
        defer gpa.free(orig_args_copy);
        const new_hdr = block_map[hdr.index()];

        // Pop old `jmp` and append `br_if`.
        _ = func.blockPtr(pre_bb).insts.pop();
        func.instPtr(pre_term_id).block = .none;
        _ = try func.addBrIf(gpa, pre_bb, inv_cond, hdr, orig_args_copy, new_hdr, orig_args_copy);

        stats.loops_unswitched += 1;
        unswitch_count += 1;
        any_unswitched = true;
    }

    return any_unswitched;
}

fn remapClonedInst(
    gpa: Allocator,
    func: *Func,
    new_iid: InstId,
    inst_map: []const InstId,
    block_map: []const BlockId,
    comptime mapInst: fn ([]const InstId, InstId) InstId,
    comptime mapBlock: fn ([]const BlockId, BlockId) BlockId,
    inv_cond: InstId,
    c_false: InstId,
    tmp_args: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!void {
    const op = func.instConst(new_iid).op;
    switch (op) {
        .block_param, .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .tls_addr, .arg_addr, .call_arg_addr, .ret_addr, .a64_isb, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_cp_async_ctl, .trap, .unreach => {},
        .neg,
        .bit_not,
        .asm_barrier,
        .a64_xpaclri,
        .a64_capture_context,
        .clz,
        .ctz,
        .popcnt,
        .bswap,
        .bit_reverse,
        .fneg,
        .fabs,
        .fsqrt,
        .ffloor,
        .fceil,
        .ftrunc,
        .fround,
        .fround_even,
        .fexp,
        .zext,
        .sext,
        .trunc,
        .bitcast,
        .int_to_float_s,
        .int_to_float_u,
        .float_to_int_s,
        .float_to_int_u,
        .float_cast,
        .f16_to_f32,
        .ptr_to_int,
        .int_to_ptr,
        .call_ret2,
        .a64_aesmc,
        .a64_aesimc,
        => {
            func.instPtr(new_iid).data.un.a = mapInst(inst_map, func.instConst(new_iid).data.un.a);
        },
        .a64_sha256su0,
        .a64_aese,
        .a64_aesd,
        .a64_pmull,
        .a64_pmull2,
        .a64_tbl,
        .a64_ext12,
        .add,
        .sub,
        .mul,
        .mul_hi_u,
        .mul_hi_s,
        .div_u,
        .div_s,
        .rem_u,
        .rem_s,
        .bit_and,
        .bit_or,
        .bit_xor,
        .shl,
        .shr_u,
        .shr_s,
        .rotl,
        .rotr,
        .ptr_add,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fmin,
        .fmax,
        .gpu_pack_f16x2,
        => {
            const p = func.instPtr(new_iid);
            p.data.bin.a = mapInst(inst_map, p.data.bin.a);
            p.data.bin.b = mapInst(inst_map, p.data.bin.b);
        },
        .icmp => {
            const p = func.instPtr(new_iid);
            p.data.icmp.a = mapInst(inst_map, p.data.icmp.a);
            p.data.icmp.b = mapInst(inst_map, p.data.icmp.b);
        },
        .fcmp => {
            const p = func.instPtr(new_iid);
            p.data.fcmp.a = mapInst(inst_map, p.data.fcmp.a);
            p.data.fcmp.b = mapInst(inst_map, p.data.fcmp.b);
        },
        .vsplat => {
            const p = func.instPtr(new_iid);
            p.data.vsplat.a = mapInst(inst_map, p.data.vsplat.a);
        },
        .vbin => {
            const p = func.instPtr(new_iid);
            p.data.vbin.a = mapInst(inst_map, p.data.vbin.a);
            p.data.vbin.b = mapInst(inst_map, p.data.vbin.b);
        },
        .vreduce => {
            const p = func.instPtr(new_iid);
            p.data.vred.a = mapInst(inst_map, p.data.vred.a);
        },
        .vextract => {
            const p = func.instPtr(new_iid);
            p.data.vextract.a = mapInst(inst_map, p.data.vextract.a);
        },
        .vinsert => {
            const p = func.instPtr(new_iid);
            p.data.vinsert.vec = mapInst(inst_map, p.data.vinsert.vec);
            p.data.vinsert.val = mapInst(inst_map, p.data.vinsert.val);
        },
        .vload_ext => {
            const p = func.instPtr(new_iid);
            p.data.vload_ext.ptr = mapInst(inst_map, p.data.vload_ext.ptr);
        },
        .vfma => {
            const p = func.instPtr(new_iid);
            p.data.vfma.a = mapInst(inst_map, p.data.vfma.a);
            p.data.vfma.b = mapInst(inst_map, p.data.vfma.b);
            p.data.vfma.c = mapInst(inst_map, p.data.vfma.c);
        },
        .vcmp => {
            const p = func.instPtr(new_iid);
            p.data.vcmp.a = mapInst(inst_map, p.data.vcmp.a);
            p.data.vcmp.b = mapInst(inst_map, p.data.vcmp.b);
        },
        .vselect => {
            const p = func.instPtr(new_iid);
            p.data.vselect.mask = mapInst(inst_map, p.data.vselect.mask);
            p.data.vselect.t = mapInst(inst_map, p.data.vselect.t);
            p.data.vselect.f = mapInst(inst_map, p.data.vselect.f);
        },
        .vmovemask => {
            const p = func.instPtr(new_iid);
            p.data.un.a = mapInst(inst_map, p.data.un.a);
        },
        .vshufb => {
            const p = func.instPtr(new_iid);
            p.data.bin.a = mapInst(inst_map, p.data.bin.a);
            p.data.bin.b = mapInst(inst_map, p.data.bin.b);
        },
        .vshift_imm => {
            const p = func.instPtr(new_iid);
            p.data.vshift_imm.a = mapInst(inst_map, p.data.vshift_imm.a);
        },
        .gpu_subgroup => {
            const p = func.instPtr(new_iid);
            p.data.gpu_subgroup.a = mapInst(inst_map, p.data.gpu_subgroup.a);
        },
        .gpu_mma => {
            const old_range = func.instConst(new_iid).data.gpu_mma.args;
            const new_range = try cloneMappedList(gpa, func, old_range, inst_map, mapInst, tmp_args);
            func.instPtr(new_iid).data.gpu_mma.args = new_range;
        },
        .gpu_mma_extract => {
            const p = func.instPtr(new_iid);
            p.data.gpu_mma_extract.mma = mapInst(inst_map, p.data.gpu_mma_extract.mma);
        },
        .gpu_cp_async => {
            const p = func.instPtr(new_iid);
            p.data.gpu_cp_async.dst_shared = mapInst(inst_map, p.data.gpu_cp_async.dst_shared);
            p.data.gpu_cp_async.src_global = mapInst(inst_map, p.data.gpu_cp_async.src_global);
        },
        .gpu_ldmatrix => {
            const p = func.instPtr(new_iid);
            p.data.gpu_ldmatrix.ptr = mapInst(inst_map, p.data.gpu_ldmatrix.ptr);
        },
        .gpu_ldmatrix_extract => {
            const p = func.instPtr(new_iid);
            p.data.gpu_ldmatrix_extract.tok = mapInst(inst_map, p.data.gpu_ldmatrix_extract.tok);
        },
        .gpu_atomic => {
            const p = func.instPtr(new_iid);
            p.data.gpu_atomic.ptr = mapInst(inst_map, p.data.gpu_atomic.ptr);
            p.data.gpu_atomic.val = mapInst(inst_map, p.data.gpu_atomic.val);
        },
        .atomic_rmw => {
            const p = func.instPtr(new_iid);
            p.data.atomic_rmw.ptr = mapInst(inst_map, p.data.atomic_rmw.ptr);
            p.data.atomic_rmw.val = mapInst(inst_map, p.data.atomic_rmw.val);
        },
        .atomic_cmpxchg => {
            const p = func.instPtr(new_iid);
            p.data.atomic_cmpxchg.ptr = mapInst(inst_map, p.data.atomic_cmpxchg.ptr);
            p.data.atomic_cmpxchg.expected = mapInst(inst_map, p.data.atomic_cmpxchg.expected);
            p.data.atomic_cmpxchg.new_val = mapInst(inst_map, p.data.atomic_cmpxchg.new_val);
        },
        .select => {
            const p = func.instPtr(new_iid);
            p.data.select.cond = if (p.data.select.cond == inv_cond) c_false else mapInst(inst_map, p.data.select.cond);
            p.data.select.t = mapInst(inst_map, p.data.select.t);
            p.data.select.f = mapInst(inst_map, p.data.select.f);
        },
        .fma, .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
            const p = func.instPtr(new_iid);
            p.data.fma.a = mapInst(inst_map, p.data.fma.a);
            p.data.fma.b = mapInst(inst_map, p.data.fma.b);
            p.data.fma.c = mapInst(inst_map, p.data.fma.c);
        },
        .load => {
            const p = func.instPtr(new_iid);
            p.data.load.ptr = mapInst(inst_map, p.data.load.ptr);
        },
        .store => {
            const p = func.instPtr(new_iid);
            p.data.store.ptr = mapInst(inst_map, p.data.store.ptr);
            p.data.store.val = mapInst(inst_map, p.data.store.val);
        },
        .memcpy, .memmove, .memset => {
            const p = func.instPtr(new_iid);
            p.data.mem_op.dst = mapInst(inst_map, p.data.mem_op.dst);
            p.data.mem_op.src_or_byte = mapInst(inst_map, p.data.mem_op.src_or_byte);
            p.data.mem_op.len = mapInst(inst_map, p.data.mem_op.len);
        },
        .call, .call_indirect => {
            const old_range = func.instConst(new_iid).data.call.args;
            const new_range = try cloneMappedList(gpa, func, old_range, inst_map, mapInst, tmp_args);
            func.instPtr(new_iid).data.call.args = new_range;
        },
        .jmp => {
            const old_jmp = func.instConst(new_iid).data.jmp;
            const new_args = try cloneMappedList(gpa, func, old_jmp.args, inst_map, mapInst, tmp_args);
            func.instPtr(new_iid).data.jmp = .{
                .target = mapBlock(block_map, old_jmp.target),
                .args = new_args,
            };
        },
        .br_if => {
            const old_cond = func.instConst(new_iid).data.br_if.cond;
            const old_br = func.getBrIf(func.instConst(new_iid).data.br_if.payload);
            const new_then_args = try cloneMappedList(gpa, func, old_br.then_args, inst_map, mapInst, tmp_args);
            const new_else_args = try cloneMappedList(gpa, func, old_br.else_args, inst_map, mapInst, tmp_args);
            const new_payload: u32 = @intCast(func.extra.items.len);
            try func.extra.appendSlice(gpa, &.{
                @backingInt(mapBlock(block_map, old_br.then_bb)),
                new_then_args.start,
                new_then_args.len,
                @backingInt(mapBlock(block_map, old_br.else_bb)),
                new_else_args.start,
                new_else_args.len,
            });
            func.instPtr(new_iid).data.br_if = .{
                .cond = if (old_cond == inv_cond) c_false else mapInst(inst_map, old_cond),
                .payload = new_payload,
            };
        },
        .br_table => {
            const old_val = func.instConst(new_iid).data.br_table.val;
            const view = func.getBrTable(func.instConst(new_iid).data.br_table.payload);
            const def_args = try cloneMappedList(gpa, func, view.default_args, inst_map, mapInst, tmp_args);
            var cases_out: std.ArrayListUnmanaged(ir.SwitchCase) = .empty;
            defer cases_out.deinit(gpa);
            for (0..view.case_count) |ci| {
                const c = view.caseAt(func, @intCast(ci));
                const c_args = try cloneMappedList(gpa, func, c.args, inst_map, mapInst, tmp_args);
                try cases_out.append(gpa, .{
                    .lo = c.lo,
                    .hi = c.hi,
                    .target = mapBlock(block_map, c.target),
                    .args = c_args,
                });
            }
            const new_payload: u32 = @intCast(func.extra.items.len);
            try func.extra.ensureUnusedCapacity(gpa, 4 + cases_out.items.len * 7);
            func.extra.appendSliceAssumeCapacity(&.{
                @backingInt(mapBlock(block_map, view.default_bb)),
                def_args.start,
                def_args.len,
                @intCast(cases_out.items.len),
            });
            for (cases_out.items) |c| {
                func.extra.appendSliceAssumeCapacity(&.{
                    @truncate(c.lo),
                    @truncate(c.lo >> 32),
                    @truncate(c.hi),
                    @truncate(c.hi >> 32),
                    @backingInt(c.target),
                    c.args.start,
                    c.args.len,
                });
            }
            func.instPtr(new_iid).data.br_table = .{
                .val = mapInst(inst_map, old_val),
                .payload = new_payload,
            };
        },
        .ret => {
            const old_vals = func.instConst(new_iid).data.ret.vals;
            const new_vals = try cloneMappedList(gpa, func, old_vals, inst_map, mapInst, tmp_args);
            func.instPtr(new_iid).data.ret.vals = new_vals;
        },
    }
}

fn cloneMappedList(
    gpa: Allocator,
    func: *Func,
    range: ExtraRange,
    inst_map: []const InstId,
    comptime mapInst: fn ([]const InstId, InstId) InstId,
    tmp: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!ExtraRange {
    if (range.len == 0) return .empty;
    tmp.clearRetainingCapacity();
    try tmp.ensureTotalCapacity(gpa, range.len);
    for (func.extraInsts(range)) |id| {
        tmp.appendAssumeCapacity(mapInst(inst_map, id));
    }
    return func.addInstList(gpa, tmp.items);
}

fn isSinkablePureOp(op: Opcode) bool {
    return switch (op) {
        .a64_sha256su0,
        .a64_aese,
        .a64_aesd,
        .a64_aesmc,
        .a64_aesimc,
        .a64_pmull,
        .a64_pmull2,
        .a64_tbl,
        .a64_ext12,
        .add,
        .sub,
        .mul,
        .mul_hi_u,
        .mul_hi_s,
        .bit_and,
        .bit_or,
        .bit_xor,
        .shl,
        .shr_u,
        .shr_s,
        .rotl,
        .rotr,
        .neg,
        .bit_not,
        .clz,
        .ctz,
        .popcnt,
        .bswap,
        .bit_reverse,
        .zext,
        .sext,
        .trunc,
        .bitcast,
        .ptr_to_int,
        .int_to_ptr,
        .ptr_add,
        .icmp,
        .fcmp,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .a64_sha256su1,
        .a64_sha256h,
        .a64_sha256h2,
        .fma,
        .fneg,
        .fabs,
        .fsqrt,
        .ffloor,
        .fceil,
        .ftrunc,
        .fround,
        .fround_even,
        .fexp,
        .fmin,
        .fmax,
        .int_to_float_s,
        .int_to_float_u,
        .float_cast,
        .f16_to_f32,
        .gpu_pack_f16x2,
        .select,
        => true,
        else => false,
    };
}

fn domLca(cfg: *const Cfg, a_in: BlockId, b_in: BlockId) BlockId {
    if (a_in == .none) return b_in;
    if (b_in == .none) return a_in;
    var a = a_in;
    while (a != .none and !cfg.dominates(a, b_in)) {
        a = cfg.idom[a.index()];
    }
    return a;
}

/// Returns true iff `candidate` is `.none` (outside all loops), equals `descendant`,
/// or is an enclosing ancestor loop of `descendant`. Used by `sinkPureInsts` so pure
/// instructions can sink OUT of inner loops into enclosing/exit blocks (strictly reducing
/// execution frequency) without ever sinking into a deeper or unrelated sibling loop.
fn isSameOrAncestorLoop(cfg: *const Cfg, candidate: cfg_mod.LoopId, descendant: cfg_mod.LoopId) bool {
    if (candidate == .none or candidate == descendant) return true;
    var cur = descendant;
    while (cur != .none) {
        if (cur == candidate) return true;
        cur = cfg.loops[cur.index()].parent;
    }
    return false;
}

/// Target-independent pure-instruction sinking: moves pure, non-trapping
/// computations down to the dominator-tree LCA of all their uses (walking up
/// `idom` if the LCA lies inside a deeper or sibling loop) as long as the
/// destination stays in the same or an enclosing/outer loop (`isSameOrAncestorLoop`).
/// Shortens live ranges across calls/diamonds and sinks loop-exit-only address
/// computations out of inner loops without ever increasing execution count.
pub fn sinkPureInsts(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.rpo.len <= 1 or cfg.is_irreducible) return 0;
    const num_insts = func.insts.items.len;
    const lca = try gpa.alloc(BlockId, num_insts);
    defer gpa.free(lca);

    var total_sunk: u32 = 0;
    var round: usize = 0;
    while (round < 4) : (round += 1) {
        @memset(lca, .none);

        const LcaVisitor = struct {
            cfg: *const Cfg,
            lca: []BlockId,
            cur_bb: BlockId = .none,
            fn visit(v: *@This(), op_id: InstId) error{}!void {
                if (op_id == .none or op_id.index() >= v.lca.len) return;
                v.lca[op_id.index()] = domLca(v.cfg, v.lca[op_id.index()], v.cur_bb);
            }
        };
        var vis: LcaVisitor = .{ .cfg = cfg, .lca = lca };
        for (cfg.rpo) |bid| {
            vis.cur_bb = bid;
            for (func.blockConst(bid).insts.items) |iid| {
                func.forEachOperand(func.instConst(iid), &vis, error{}, LcaVisitor.visit) catch unreachable;
            }
        }

        var round_sunk: u32 = 0;
        var ri: usize = cfg.rpo.len;
        while (ri > 0) {
            ri -= 1;
            const def_bb = cfg.rpo[ri];
            const def_loop = cfg.block_loop[def_bb.index()];
            var ii: usize = func.blockConst(def_bb).insts.items.len;
            while (ii > 0) {
                ii -= 1;
                const iid = func.blockConst(def_bb).insts.items[ii];
                if (!isSinkablePureOp(func.instConst(iid).op)) continue;
                var target_bb = lca[iid.index()];
                if (target_bb == .none or target_bb == def_bb) continue;
                if (!cfg.strictlyDominates(def_bb, target_bb)) continue;
                // Walk up `idom` if `target_bb` lies in a deeper or unrelated sibling loop:
                // this sinks `L1`-defined values used only in sibling `L2` to `L2`'s preheader
                // while never undoing LICM (never sinking into a loop not enclosing `def_bb`).
                while (target_bb != def_bb and !isSameOrAncestorLoop(cfg, cfg.block_loop[target_bb.index()], def_loop)) {
                    target_bb = cfg.idom[target_bb.index()];
                    if (target_bb == .none) break;
                }
                if (target_bb == .none or target_bb == def_bb) continue;
                if (!cfg.strictlyDominates(def_bb, target_bb)) continue;

                _ = func.blockPtr(def_bb).insts.orderedRemove(ii);
                try func.blockPtr(target_bb).insts.insert(gpa, 0, iid);
                func.instPtr(iid).block = target_bb;
                round_sunk += 1;
            }
        }
        total_sunk += round_sunk;
        if (round_sunk == 0) break;
    }
    return total_sunk;
}

/// Returns `true` iff `inst` may write memory, synchronize, trap, or otherwise act as a
/// strict reordering barrier for intra-block load sinking (`sinkLocalLoads`).
///
/// Uses a strict allowlist (matching `schedule.zig`'s `memKind`): only guaranteed pure
/// non-trapping ops and non-volatile/non-atomic loads return `false`. Every store, call,
/// atomic, fence, division/remainder, float-to-int conversion, trap, or volatile op is
/// treated as a hard barrier so sinking can never violate memory aliasing or trap order.
fn isLocalLoadSinkBarrier(inst: *const Inst) bool {
    return switch (inst.op) {
        .iconst,
        .fconst,
        .vzero,
        .vsplat,
        .vbin,
        .vreduce,
        .vextract,
        .vinsert,
        .vfma,
        .vcmp,
        .vselect,
        .vmovemask,
        .vshufb,
        .vshift_imm,
        .undef,
        .stack_addr,
        .sym_addr,
        .arg_addr,
        .call_arg_addr,
        .ret_addr,
        .add,
        .sub,
        .mul,
        .mul_hi_u,
        .mul_hi_s,
        .neg,
        .bit_and,
        .bit_or,
        .bit_xor,
        .bit_not,
        .shl,
        .shr_u,
        .shr_s,
        .rotl,
        .rotr,
        .clz,
        .ctz,
        .popcnt,
        .bswap,
        .bit_reverse,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fma,
        .a64_sha256su0,
        .a64_sha256su1,
        .a64_sha256h,
        .a64_sha256h2,
        .a64_aese,
        .a64_aesd,
        .a64_aesmc,
        .a64_aesimc,
        .a64_pmull,
        .a64_pmull2,
        .a64_tbl,
        .a64_ext12,
        .fmin,
        .fmax,
        .fneg,
        .fabs,
        .fsqrt,
        .ffloor,
        .fceil,
        .ftrunc,
        .fround,
        .fround_even,
        .fexp,
        .icmp,
        .fcmp,
        .select,
        .zext,
        .sext,
        .trunc,
        .bitcast,
        .int_to_float_s,
        .int_to_float_u,
        .float_cast,
        .f16_to_f32,
        .gpu_pack_f16x2,
        .ptr_add,
        .ptr_to_int,
        .int_to_ptr,
        .block_param,
        => false,
        .load => inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic,
        .vload_ext => inst.data.vload_ext.flags.is_volatile or inst.data.vload_ext.flags.is_atomic,
        else => true,
    };
}

/// Returns `true` iff `id` is a zero-register constant or static/frame base address whose
/// live range costs zero GP registers to extend across pure arithmetic.
fn isZeroRegAddrOrConst(func: *const Func, id: InstId) bool {
    return switch (func.instConst(id).op) {
        .iconst, .stack_addr, .sym_addr, .arg_addr, .call_arg_addr => true,
        else => false,
    };
}

/// Returns `true` iff `inst` is a pure single-use address/extension helper whose sinking
/// keeps register pressure `<= 1` (either a unary cast/extension or a binary address/index
/// op with at least one zero-register constant/base operand).
fn isPressureNeutralLoadHelper(func: *const Func, inst: *const Inst) bool {
    return switch (inst.op) {
        .zext, .sext, .trunc, .bitcast, .ptr_to_int, .int_to_ptr => true,
        .ptr_add, .shl, .add, .sub => isZeroRegAddrOrConst(func, inst.data.bin.a) or
            isZeroRegAddrOrConst(func, inst.data.bin.b),
        else => false,
    };
}

/// Intra-block sinking of single-use non-aliasing loads (and their single-use address /
/// extension chains) immediately before their unique consumer in the same block.
///
/// Why: Unrolled crypto/hashing loops (e.g. `blake3Compress` quarter-rounds) pre-load
/// multiple table/message words (`sched[0]`, `sched[1]`, `m[sched[0]]`, `m[sched[1]]`)
/// ahead of long arithmetic chains, keeping loaded indices live across 8+ instructions
/// and forcing stack spills/reloads under high register pressure.
///
/// How: Performs one global use-count pass followed by a single reverse scan per block.
/// Because each link in a single-use chain (`ptr_add -> load -> zext -> shl -> ptr_add -> load`)
/// is visited after its consumer, moving each eligible instruction to `consumer_pos - 1`
/// sinks the entire chain in exact topological order in one pass, while strictly stopping
/// at any memory-writing, synchronizing, volatile, atomic, or potentially trapping barrier.
pub fn sinkLocalLoads(gpa: Allocator, func: *Func) Allocator.Error!u32 {
    const num_insts = func.insts.items.len;
    if (num_insts == 0 or func.blocks.items.len == 0) return 0;

    const use_counts = try gpa.alloc(u32, num_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);

    const CountCtx = struct {
        counts: []u32,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id != .none and id.index() < self.counts.len) {
                self.counts[id.index()] += 1;
            }
        }
    };
    var count_ctx: CountCtx = .{ .counts = use_counts };
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &count_ctx, error{}, CountCtx.visit) catch unreachable;
        }
    }

    const NONE_POS: u32 = std.math.maxInt(u32);
    const local_pos = try gpa.alloc(u32, num_insts);
    defer gpa.free(local_pos);
    @memset(local_pos, NONE_POS);

    const unique_user = try gpa.alloc(InstId, num_insts);
    defer gpa.free(unique_user);
    @memset(unique_user, .none);

    const sunk_in_block = try gpa.alloc(bool, num_insts);
    defer gpa.free(sunk_in_block);
    @memset(sunk_in_block, false);

    const MAX_BLOCK_INSTS: usize = 2048;
    var total_sunk: u32 = 0;

    for (func.blocks.items, 0..) |*blk, bi| {
        const insts = blk.insts.items;
        if (insts.len < 4 or insts.len > MAX_BLOCK_INSTS) continue;
        const n_non_term = insts.len - 1;
        const bid = BlockId.fromIndex(@intCast(bi));

        for (insts, 0..) |iid, idx| {
            local_pos[iid.index()] = @intCast(idx);
        }
        defer {
            for (insts) |iid| {
                local_pos[iid.index()] = NONE_POS;
                unique_user[iid.index()] = .none;
                sunk_in_block[iid.index()] = false;
            }
        }

        const UserCtx = struct {
            counts: []const u32,
            lpos: []const u32,
            uuser: []InstId,
            cur: InstId = .none,
            fn visit(self: *@This(), op_id: InstId) error{}!void {
                if (op_id == .none or op_id.index() >= self.counts.len) return;
                if (self.counts[op_id.index()] == 1 and self.lpos[op_id.index()] != NONE_POS) {
                    self.uuser[op_id.index()] = self.cur;
                }
            }
        };
        var user_ctx: UserCtx = .{ .counts = use_counts, .lpos = local_pos, .uuser = unique_user };
        for (insts) |iid| {
            user_ctx.cur = iid;
            func.forEachOperand(func.instConst(iid), &user_ctx, error{}, UserCtx.visit) catch unreachable;
        }

        var i: usize = n_non_term;
        while (i > 0) {
            i -= 1;
            const iid = insts[i];
            if (use_counts[iid.index()] != 1) continue;
            const user_id = unique_user[iid.index()];
            if (user_id == .none) continue;
            const u_pos = local_pos[user_id.index()];
            if (u_pos == NONE_POS or u_pos <= i + 1) continue;

            const user_inst = func.instConst(user_id);
            // Never insert an instruction between `.call`/`.call_indirect` and `.call_ret2`.
            if (user_inst.op == .call_ret2) continue;

            const inst = func.instConst(iid);
            var scan_start: usize = i + 1;
            const eligible = blk_el: {
                if (inst.op == .load) {
                    break :blk_el !inst.data.load.flags.is_volatile and !inst.data.load.flags.is_atomic;
                }
                if (!isPressureNeutralLoadHelper(func, inst)) break :blk_el false;
                // Case B(i): pressure-neutral address/index/ext helper feeding a load or an already-sunk link.
                if (user_inst.op == .load or sunk_in_block[user_id.index()]) {
                    break :blk_el true;
                }
                // Case B(ii): `zext(load)` / `sext(load)` — sink only if the inner single-use load
                // can ALSO follow without crossing any barrier (preserves `fused_zext_load`).
                if (inst.op == .zext or inst.op == .sext) {
                    const src_id = inst.data.un.a;
                    const src = func.instConst(src_id);
                    if (src.op == .load and src.block == bid and use_counts[src_id.index()] == 1 and
                        !src.data.load.flags.is_volatile and !src.data.load.flags.is_atomic)
                    {
                        const src_pos = local_pos[src_id.index()];
                        if (src_pos != NONE_POS and src_pos < i) {
                            scan_start = src_pos + 1;
                            break :blk_el true;
                        }
                    }
                }
                break :blk_el false;
            };
            if (!eligible) continue;

            var blocked = false;
            for (insts[scan_start..u_pos]) |mid_id| {
                if (isLocalLoadSinkBarrier(func.instConst(mid_id))) {
                    blocked = true;
                    break;
                }
            }
            if (blocked) continue;

            // Rotate `insts[i..u_pos]` left by 1 so `iid` lands at `u_pos - 1` immediately
            // before `user_id`, leaving all indices `< i` untouched for the continuing reverse scan.
            const dst_pos = u_pos - 1;
            std.mem.copyForwards(InstId, insts[i..dst_pos], insts[i + 1 .. u_pos]);
            insts[dst_pos] = iid;
            for (insts[i..u_pos], i..) |moved_id, new_idx| {
                local_pos[moved_id.index()] = @intCast(new_idx);
            }
            sunk_in_block[iid.index()] = true;
            total_sunk += 1;
        }
    }

    return total_sunk;
}

/// Returns true iff `inst` is safe to duplicate from a loop header into both the
/// loop preheader and the loop latch during bottom-tested loop rotation.
/// Pure ops and non-volatile/non-atomic loads are safe because the rotated guard
/// executes on the exact same dynamic paths as the original header test (preheader
/// before iteration 0; latch before iteration k+1), never hoisting a load past a
/// dominating bounds check.
fn isSafeToDuplicateInHeader(inst: *const Inst) bool {
    return switch (inst.op) {
        .iconst,
        .fconst,
        .vzero,
        .undef,
        .stack_addr,
        .sym_addr,
        .arg_addr,
        .neg,
        .bit_not,
        .clz,
        .ctz,
        .popcnt,
        .bswap,
        .bit_reverse,
        .fneg,
        .fabs,
        .fsqrt,
        .ffloor,
        .fceil,
        .ftrunc,
        .fround,
        .fround_even,
        .fexp,
        .zext,
        .sext,
        .trunc,
        .bitcast,
        .int_to_float_s,
        .int_to_float_u,
        .float_to_int_s,
        .float_to_int_u,
        .float_cast,
        .f16_to_f32,
        .gpu_pack_f16x2,
        .ptr_to_int,
        .int_to_ptr,
        .a64_sha256su0,
        .a64_aese,
        .a64_aesd,
        .a64_aesmc,
        .a64_aesimc,
        .a64_pmull,
        .a64_pmull2,
        .a64_tbl,
        .a64_ext12,
        .add,
        .sub,
        .mul,
        .mul_hi_u,
        .mul_hi_s,
        .bit_and,
        .bit_or,
        .bit_xor,
        .shl,
        .shr_u,
        .shr_s,
        .rotl,
        .rotr,
        .ptr_add,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fmin,
        .fmax,
        .icmp,
        .fcmp,
        .select,
        .a64_sha256su1,
        .a64_sha256h,
        .a64_sha256h2,
        .fma,
        => true,
        .load => !inst.data.load.flags.is_volatile and !inst.data.load.flags.is_atomic,
        else => false,
    };
}

fn lookupSmallMap(keys: []const InstId, vals: []const InstId, id: InstId) InstId {
    for (keys, vals) |k, v| {
        if (k == id) return v;
    }
    return id;
}

/// Clones `hdr`'s non-terminator instructions and terminating `br_if` into `dst`
/// (replacing `dst`'s terminating `jmp hdr(edge_args)`).
///
/// Maps `hdr`'s block parameters to `edge_args`, appends cloned instructions to `dst`,
/// and builds the rotated `Body` and `Exit` argument lists (original edge args plus
/// any header-defined values promoted to `Body`/`Exit` block params).
fn cloneHeaderTestInto(
    gpa: Allocator,
    func: *Func,
    dst: BlockId,
    hdr_params: []const InstId,
    hdr_non_term: []const InstId,
    hdr_cond: InstId,
    body_bb: BlockId,
    exit_bb: BlockId,
    body_is_then: bool,
    orig_body_args: []const InstId,
    orig_exit_args: []const InstId,
    edge_args: []const InstId,
    hdr_defs: []const InstId,
    needs_body_param: []const bool,
    needs_exit_param: []const bool,
    tmp_body_args: *std.ArrayListUnmanaged(InstId),
    tmp_exit_args: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!void {
    assert(hdr_params.len == edge_args.len);
    var map_keys: [32]InstId = undefined;
    var map_vals: [32]InstId = undefined;
    var map_len: usize = 0;

    for (hdr_params, edge_args) |pid, arg| {
        map_keys[map_len] = pid;
        map_vals[map_len] = arg;
        map_len += 1;
    }

    // Remove `dst`'s terminating `jmp hdr(...)`.
    const old_jmp_id = func.blockPtr(dst).insts.pop().?;
    func.instPtr(old_jmp_id).block = .none;

    // Clone each header instruction into `dst` with remapped operands.
    for (hdr_non_term) |hid| {
        const orig = func.instConst(hid).*;
        var data = orig.data;
        switch (orig.op) {
            .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .arg_addr => {},
            .neg,
            .bit_not,
            .clz,
            .ctz,
            .popcnt,
            .bswap,
            .bit_reverse,
            .fneg,
            .fabs,
            .fsqrt,
            .ffloor,
            .fceil,
            .ftrunc,
            .fround,
            .fround_even,
            .fexp,
            .zext,
            .sext,
            .trunc,
            .bitcast,
            .int_to_float_s,
            .int_to_float_u,
            .float_to_int_s,
            .float_to_int_u,
            .float_cast,
            .f16_to_f32,
            .ptr_to_int,
            .int_to_ptr,
            .a64_aesmc,
            .a64_aesimc,
            => {
                data.un.a = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.un.a);
            },
            .a64_sha256su0,
            .a64_aese,
            .a64_aesd,
            .a64_pmull,
            .a64_pmull2,
            .a64_tbl,
            .a64_ext12,
            .add,
            .sub,
            .mul,
            .mul_hi_u,
            .mul_hi_s,
            .bit_and,
            .bit_or,
            .bit_xor,
            .shl,
            .shr_u,
            .shr_s,
            .rotl,
            .rotr,
            .ptr_add,
            .fadd,
            .fsub,
            .fmul,
            .fdiv,
            .fmin,
            .fmax,
            .gpu_pack_f16x2,
            => {
                data.bin.a = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.bin.a);
                data.bin.b = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.bin.b);
            },
            .icmp => {
                data.icmp.a = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.icmp.a);
                data.icmp.b = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.icmp.b);
            },
            .fcmp => {
                data.fcmp.a = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.fcmp.a);
                data.fcmp.b = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.fcmp.b);
            },
            .select => {
                data.select.cond = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.select.cond);
                data.select.t = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.select.t);
                data.select.f = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.select.f);
            },
            .fma, .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
                data.fma.a = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.fma.a);
                data.fma.b = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.fma.b);
                data.fma.c = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.fma.c);
            },
            .load => {
                data.load.ptr = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], data.load.ptr);
            },
            else => unreachable,
        }
        const new_id = try func.appendInst(gpa, dst, orig.op, orig.ty, data);
        map_keys[map_len] = hid;
        map_vals[map_len] = new_id;
        map_len += 1;
    }

    tmp_body_args.clearRetainingCapacity();
    for (orig_body_args) |a| {
        try tmp_body_args.append(gpa, lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], a));
    }
    for (hdr_defs, 0..) |def_id, di| {
        if (needs_body_param[di]) {
            try tmp_body_args.append(gpa, lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], def_id));
        }
    }

    tmp_exit_args.clearRetainingCapacity();
    for (orig_exit_args) |a| {
        try tmp_exit_args.append(gpa, lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], a));
    }
    for (hdr_defs, 0..) |def_id, di| {
        if (needs_exit_param[di]) {
            try tmp_exit_args.append(gpa, lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], def_id));
        }
    }

    const mapped_cond = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], hdr_cond);
    if (body_is_then) {
        _ = try func.addBrIf(gpa, dst, mapped_cond, body_bb, tmp_body_args.items, exit_bb, tmp_exit_args.items);
    } else {
        _ = try func.addBrIf(gpa, dst, mapped_cond, exit_bb, tmp_exit_args.items, body_bb, tmp_body_args.items);
    }
}

/// Bottom-tested Loop Rotation pass (run after `licm` and `vec_loop`, before `sinkPureInsts`).
///
/// Transforms top-tested single-latch natural loops (`cmp; jcc exit; body; jmp header`)
/// into bottom-tested loops (`preheader guard -> body; cmp; jcc body`) with a single
/// conditional backedge and zero unconditional `jmp` inside the loop.
///
/// Safety invariants:
/// - Only rotates single-latch natural loops with a dedicated single preheader `P -> H`,
///   a small header (`<= 8` non-terminator insts, total header defs `<= 32`), and a
///   single-predecessor loop body `Body`.
/// - Only duplicates pure ops and non-volatile/non-atomic loads (`isSafeToDuplicateInHeader`).
/// - Preserves strict SSA dominance: header-defined values used inside `L \ {H}` or
///   blocks dominated by `Body` become block parameters of `Body`; values used in blocks
///   dominated by a single-pred `Exit` become block parameters of `Exit`. Any other
///   escaping header use causes the loop to be skipped cleanly.
pub fn rotateLoops(gpa: Allocator, func: *Func, cfg_ptr: *Cfg) Allocator.Error!u32 {
    var total_rotated: u32 = 0;

    var init_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer init_args_buf.deinit(gpa);
    var next_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer next_args_buf.deinit(gpa);
    var orig_body_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_body_args_buf.deinit(gpa);
    var orig_exit_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_exit_args_buf.deinit(gpa);
    var hdr_params_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer hdr_params_buf.deinit(gpa);
    var hdr_insts_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer hdr_insts_buf.deinit(gpa);
    var tmp_body_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer tmp_body_args.deinit(gpa);
    var tmp_exit_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer tmp_exit_args.deinit(gpa);

    const max_rounds: usize = @min(@max(func.blocks.items.len, 8), 64);
    var round: usize = 0;
    while (round < max_rounds) : (round += 1) {
        const cfg = cfg_ptr;
        if (cfg.is_irreducible or cfg.loops.len == 0) break;

        const num_blocks = func.blocks.items.len;
        const touched = try gpa.alloc(bool, num_blocks);
        defer gpa.free(touched);
        @memset(touched, false);

        const in_loop = try gpa.alloc(bool, num_blocks);
        defer gpa.free(in_loop);

        var round_rotated: u32 = 0;
        for (cfg.loops, 0..) |loop, li| {
            const lid = cfg_mod.LoopId.fromIndex(@intCast(li));
            const hdr = loop.header;
            if (hdr.index() == 0) continue;
            if (touched[hdr.index()]) continue;

            // Support single- and multi-latch natural loops (`1 <= latches.len <= 8`),
            // e.g. string/lexer inner loops with separate normal & escape backedges.
            const latches = cfg.loopLatches(lid);
            if (latches.len == 0 or latches.len > 8) continue;

            // Mark blocks belonging to this loop before classifying predecessors.
            @memset(in_loop, false);
            for (cfg.loopBlocks(lid)) |lb| in_loop[lb.index()] = true;

            var latches_ok = true;
            var any_jmp_latch = false;
            var latch_is_br_if: [8]bool = @splat(false);
            for (latches, 0..) |latch, l_idx| {
                if (latch == hdr or touched[latch.index()]) {
                    latches_ok = false;
                    break;
                }
                for (latches[0..l_idx]) |prev_l| {
                    if (prev_l == latch) {
                        latches_ok = false;
                        break;
                    }
                }
                if (!latches_ok) break;
                const l_tid = func.blockConst(latch).terminator() orelse {
                    latches_ok = false;
                    break;
                };
                const l_term = func.instConst(l_tid);
                switch (l_term.op) {
                    .jmp => {
                        if (l_term.data.jmp.target != hdr) {
                            latches_ok = false;
                            break;
                        }
                        any_jmp_latch = true;
                    },
                    .br_if => {
                        const lbr = func.getBrIf(l_term.data.br_if.payload);
                        if ((lbr.then_bb == hdr) == (lbr.else_bb == hdr)) {
                            latches_ok = false;
                            break;
                        }
                        latch_is_br_if[l_idx] = true;
                    },
                    else => {
                        latches_ok = false;
                        break;
                    },
                }
            }
            // Require at least one unconditional `jmp hdr` backedge: rotating a loop
            // whose latches are already all `br_if` cannot eliminate any unconditional
            // jump and would otherwise ping-pong multi-exit loops across rounds.
            if (!latches_ok or !any_jmp_latch) continue;

            // Collect unique outside predecessors (`1..8`). Every predecessor of `hdr` must be
            // either an outside predecessor (ending in `.jmp` or `.br_if`) or one of `latches`,
            // so detaching `hdr` never leaves a dangling edge. When `ext_preds >= 2` (e.g. an
            // `if/else` diamond entering a loop whose empty preheader was forwarded away), we
            // synthesize a dedicated preheader block `synth_pre` below.
            var ext_preds_buf: [8]BlockId = undefined;
            var ext_preds: usize = 0;
            var preds_ok = true;
            for (cfg.preds(hdr)) |p| {
                if (in_loop[p.index()]) {
                    var is_latch = false;
                    for (latches) |latch| {
                        if (latch == p) {
                            is_latch = true;
                            break;
                        }
                    }
                    if (!is_latch) {
                        preds_ok = false;
                        break;
                    }
                    continue;
                }
                if (p == hdr or touched[p.index()]) {
                    preds_ok = false;
                    break;
                }
                var dup = false;
                for (ext_preds_buf[0..ext_preds]) |prev_p| {
                    if (prev_p == p) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    if (ext_preds >= ext_preds_buf.len) {
                        preds_ok = false;
                        break;
                    }
                    ext_preds_buf[ext_preds] = p;
                    ext_preds += 1;
                }
            }
            if (!preds_ok or ext_preds == 0) continue;

            var pre_is_br_if = false;
            const hdr_param_count = func.blockConst(hdr).params.items.len;
            for (ext_preds_buf[0..ext_preds]) |ep| {
                const ep_tid = func.blockConst(ep).terminator() orelse {
                    preds_ok = false;
                    break;
                };
                const ep_term = func.instConst(ep_tid);
                switch (ep_term.op) {
                    .jmp => {
                        if (ep_term.data.jmp.target != hdr or func.extraInsts(ep_term.data.jmp.args).len != hdr_param_count) {
                            preds_ok = false;
                            break;
                        }
                    },
                    .br_if => {
                        const pbr = func.getBrIf(ep_term.data.br_if.payload);
                        if (ext_preds == 1) {
                            if ((pbr.then_bb == hdr) == (pbr.else_bb == hdr)) {
                                preds_ok = false;
                                break;
                            }
                            const pa = func.extraInsts(if (pbr.then_bb == hdr) pbr.then_args else pbr.else_args);
                            if (pa.len != hdr_param_count) {
                                preds_ok = false;
                                break;
                            }
                            pre_is_br_if = true;
                        } else {
                            if (pbr.then_bb != hdr and pbr.else_bb != hdr) {
                                preds_ok = false;
                                break;
                            }
                            if (pbr.then_bb == hdr and func.extraInsts(pbr.then_args).len != hdr_param_count) {
                                preds_ok = false;
                                break;
                            }
                            if (pbr.else_bb == hdr and func.extraInsts(pbr.else_args).len != hdr_param_count) {
                                preds_ok = false;
                                break;
                            }
                        }
                    },
                    else => {
                        preds_ok = false;
                        break;
                    },
                }
            }
            if (!preds_ok) continue;
            const pre_bb: BlockId = ext_preds_buf[0];

            // Inspect header terminator: must be `br_if` with 1 in-loop target (`Body`)
            // and 1 out-of-loop target (`Exit`).
            const hdr_blk = func.blockConst(hdr);
            if (hdr_blk.insts.items.len == 0) continue;
            const n_non_term = hdr_blk.insts.items.len - 1;
            if (n_non_term > 8) continue;
            const total_hdr_defs = hdr_blk.params.items.len + n_non_term;
            if (total_hdr_defs > 32) continue;

            const hdr_tid = hdr_blk.insts.items[n_non_term];
            const hdr_term = func.instConst(hdr_tid);
            if (hdr_term.op != .br_if) continue;

            const br = func.getBrIf(hdr_term.data.br_if.payload);
            const then_in = in_loop[br.then_bb.index()];
            const else_in = in_loop[br.else_bb.index()];
            if (then_in == else_in) continue;

            const body_is_then = then_in;
            const body_bb = if (body_is_then) br.then_bb else br.else_bb;
            const exit_bb = if (body_is_then) br.else_bb else br.then_bb;
            if (body_bb == hdr or exit_bb == hdr or body_bb == exit_bb) continue;
            if (touched[body_bb.index()] or touched[exit_bb.index()]) continue;
            // `Body` becomes the new loop header; require single entry from `H`.
            if (cfg.preds(body_bb).len != 1) continue;

            // Verify every header non-terminator instruction is safe to duplicate.
            var safe_hdr = true;
            for (hdr_blk.insts.items[0..n_non_term]) |hid| {
                if (!isSafeToDuplicateInHeader(func.instConst(hid))) {
                    safe_hdr = false;
                    break;
                }
            }
            if (!safe_hdr) continue;

            // Collect all header-defined SSA values (`params` + `non_term insts`).
            var hdr_defs: [32]InstId = undefined;
            for (hdr_blk.params.items, 0..) |pid, pi| hdr_defs[pi] = pid;
            for (hdr_blk.insts.items[0..n_non_term], 0..) |hid, hi| {
                hdr_defs[hdr_blk.params.items.len + hi] = hid;
            }
            const defs_slice = hdr_defs[0..total_hdr_defs];

            // Classify uses of header-defined values in all reachable blocks `u != hdr`.
            // Allow promoting header defs to `exit_bb` params whenever ALL non-header predecessors
            // of `exit_bb` are strictly dominated by `body_bb` (covering both direct in-loop early
            // `break` edges and intermediate early-exit landing pads `bb_break -> exit_bb` that do
            // not reach a latch and thus are not in `in_loop`). Because `body_bb` dominates every
            // such predecessor `ep`, `body_param_ids[di]` is guaranteed in scope at `ep`.
            var needs_body_param: [32]bool = @splat(false);
            var needs_exit_param: [32]bool = @splat(false);
            var exit_loop_only = exit_bb.index() != 0 and cfg.preds(exit_bb).len >= 1 and cfg.dominates(hdr, exit_bb);
            var exit_has_body_preds = false;
            if (exit_loop_only) {
                for (cfg.preds(exit_bb)) |ep| {
                    if (ep == hdr) continue;
                    exit_has_body_preds = true;
                    if (!cfg.dominates(body_bb, ep)) {
                        exit_loop_only = false;
                        break;
                    }
                    const ep_tid = func.blockConst(ep).terminator() orelse {
                        exit_loop_only = false;
                        break;
                    };
                    const ep_op = func.instConst(ep_tid).op;
                    if (ep_op != .jmp and ep_op != .br_if) {
                        exit_loop_only = false;
                        break;
                    }
                }
            }
            var escape_ok = true;

            const EscapeScanner = struct {
                defs: []const InstId,
                in_body_dom: bool,
                in_exit_dom: bool,
                needs_body: *[32]bool,
                needs_exit: *[32]bool,
                ok: *bool,
                fn visit(s: *@This(), ref: InstId) error{}!void {
                    for (s.defs, 0..) |d, di| {
                        if (ref == d) {
                            if (s.in_body_dom) {
                                s.needs_body[di] = true;
                            } else if (s.in_exit_dom) {
                                s.needs_exit[di] = true;
                            } else {
                                s.ok.* = false;
                            }
                            return;
                        }
                    }
                }
            };

            for (cfg.rpo) |u| {
                if (u == hdr) continue;
                const in_body_dom = in_loop[u.index()] or cfg.dominates(body_bb, u);
                const in_exit_dom = !in_body_dom and exit_loop_only and cfg.dominates(exit_bb, u);
                var scanner: EscapeScanner = .{
                    .defs = defs_slice,
                    .in_body_dom = in_body_dom,
                    .in_exit_dom = in_exit_dom,
                    .needs_body = &needs_body_param,
                    .needs_exit = &needs_exit_param,
                    .ok = &escape_ok,
                };
                for (func.blockConst(u).insts.items) |iid| {
                    func.forEachOperand(func.instConst(iid), &scanner, error{}, EscapeScanner.visit) catch unreachable;
                    if (!escape_ok) break;
                }
                if (!escape_ok) break;
            }
            if (!escape_ok) continue;

            // If `exit_bb` also has early-exit predecessors inside `L \ {hdr}`, any header def
            // promoted to an `exit_bb` parameter must also be forwarded through `body_bb` so
            // those early-exit edges can pass `body_param_ids[di]` into `exit_bb`.
            if (exit_has_body_preds) {
                for (0..total_hdr_defs) |di| {
                    if (needs_exit_param[di]) needs_body_param[di] = true;
                }
            }

            // Sanity-check incoming jump arities on every latch (outside preds already verified).
            var arity_ok = true;
            for (latches, 0..) |latch, l_idx| {
                const l_tid = func.blockConst(latch).terminator().?;
                const l_term = func.instConst(l_tid);
                const l_args = if (latch_is_br_if[l_idx]) blk: {
                    const lbr = func.getBrIf(l_term.data.br_if.payload);
                    break :blk func.extraInsts(if (lbr.then_bb == hdr) lbr.then_args else lbr.else_args);
                } else func.extraInsts(l_term.data.jmp.args);
                if (l_args.len != hdr_blk.params.items.len) {
                    arity_ok = false;
                    break;
                }
            }
            if (!arity_ok) continue;

            // Copy header lists and edge arg slices before mutating `func.insts` / `func.extra`.
            hdr_params_buf.clearRetainingCapacity();
            try hdr_params_buf.appendSlice(gpa, hdr_blk.params.items);
            hdr_insts_buf.clearRetainingCapacity();
            try hdr_insts_buf.appendSlice(gpa, hdr_blk.insts.items[0..n_non_term]);
            init_args_buf.clearRetainingCapacity();
            if (ext_preds == 1) {
                const pre_tid_cur = func.blockConst(pre_bb).terminator().?;
                const pre_term_cur = func.instConst(pre_tid_cur);
                const pre_args = if (pre_is_br_if) blk: {
                    const pbr = func.getBrIf(pre_term_cur.data.br_if.payload);
                    break :blk func.extraInsts(if (pbr.then_bb == hdr) pbr.then_args else pbr.else_args);
                } else func.extraInsts(pre_term_cur.data.jmp.args);
                try init_args_buf.appendSlice(gpa, pre_args);
            }
            orig_body_args_buf.clearRetainingCapacity();
            try orig_body_args_buf.appendSlice(gpa, func.extraInsts(if (body_is_then) br.then_args else br.else_args));
            orig_exit_args_buf.clearRetainingCapacity();
            try orig_exit_args_buf.appendSlice(gpa, func.extraInsts(if (body_is_then) br.else_args else br.then_args));
            const hdr_cond = hdr_term.data.br_if.cond;

            // Add promoted block parameters to `Body` and `Exit` and rewrite dominated uses.
            var body_param_ids: [32]InstId = @splat(.none);
            var exit_param_ids: [32]InstId = @splat(.none);
            var any_body_rewrites = false;
            var any_exit_rewrites = false;
            for (defs_slice, 0..) |def_id, di| {
                const ty = func.instConst(def_id).ty;
                if (needs_body_param[di]) {
                    body_param_ids[di] = try func.addBlockParam(gpa, body_bb, ty);
                    any_body_rewrites = true;
                }
                if (needs_exit_param[di]) {
                    exit_param_ids[di] = try func.addBlockParam(gpa, exit_bb, ty);
                    any_exit_rewrites = true;
                }
            }

            if (any_body_rewrites or any_exit_rewrites) {
                const body_repl = try gpa.alloc(InstId, func.insts.items.len);
                defer gpa.free(body_repl);
                @memset(body_repl, .none);
                const exit_repl = try gpa.alloc(InstId, func.insts.items.len);
                defer gpa.free(exit_repl);
                @memset(exit_repl, .none);
                for (defs_slice, 0..) |def_id, di| {
                    if (body_param_ids[di] != .none) body_repl[def_id.index()] = body_param_ids[di];
                    if (exit_param_ids[di] != .none) exit_repl[def_id.index()] = exit_param_ids[di];
                }
                for (cfg.rpo) |u| {
                    if (u == hdr) continue;
                    const in_body_dom = in_loop[u.index()] or cfg.dominates(body_bb, u);
                    if (in_body_dom and any_body_rewrites) {
                        for (func.blockConst(u).insts.items) |iid| {
                            simplify_cfg.rewriteOperands(func, iid, body_repl);
                        }
                    } else if (!in_body_dom and exit_loop_only and cfg.dominates(exit_bb, u) and any_exit_rewrites) {
                        for (func.blockConst(u).insts.items) |iid| {
                            simplify_cfg.rewriteOperands(func, iid, exit_repl);
                        }
                    }
                }
            }

            // Append promoted `exit_bb` arguments (`body_param_ids[di]`) to every in-loop
            // early-exit predecessor `ep != hdr` targeting `exit_bb` (done AFTER rewriting
            // `L \ {hdr}` so existing edge args already reference `body_bb`'s params).
            if (any_exit_rewrites and exit_has_body_preds) {
                const exit_preds = cfg.preds(exit_bb);
                for (exit_preds, 0..) |ep, epi| {
                    if (ep == hdr) continue;
                    var dup = false;
                    for (exit_preds[0..epi]) |prev| {
                        if (prev == ep) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    const ep_tid = func.blockConst(ep).terminator().?;
                    const ep_op = func.instConst(ep_tid).op;
                    switch (ep_op) {
                        .jmp => {
                            if (func.instConst(ep_tid).data.jmp.target == exit_bb) {
                                tmp_exit_args.clearRetainingCapacity();
                                try tmp_exit_args.appendSlice(gpa, func.extraInsts(func.instConst(ep_tid).data.jmp.args));
                                for (0..total_hdr_defs) |di| {
                                    if (needs_exit_param[di]) try tmp_exit_args.append(gpa, body_param_ids[di]);
                                }
                                const new_range = try func.addInstList(gpa, tmp_exit_args.items);
                                func.instPtr(ep_tid).data.jmp.args = new_range;
                            }
                        },
                        .br_if => {
                            const payload_idx = func.instConst(ep_tid).data.br_if.payload;
                            const ep_br = func.getBrIf(payload_idx);
                            if (ep_br.then_bb == exit_bb) {
                                tmp_exit_args.clearRetainingCapacity();
                                try tmp_exit_args.appendSlice(gpa, func.extraInsts(ep_br.then_args));
                                for (0..total_hdr_defs) |di| {
                                    if (needs_exit_param[di]) try tmp_exit_args.append(gpa, body_param_ids[di]);
                                }
                                const new_range = try func.addInstList(gpa, tmp_exit_args.items);
                                func.extra.items[payload_idx + 1] = new_range.start;
                                func.extra.items[payload_idx + 2] = new_range.len;
                            }
                            if (ep_br.else_bb == exit_bb) {
                                tmp_exit_args.clearRetainingCapacity();
                                try tmp_exit_args.appendSlice(gpa, func.extraInsts(ep_br.else_args));
                                for (0..total_hdr_defs) |di| {
                                    if (needs_exit_param[di]) try tmp_exit_args.append(gpa, body_param_ids[di]);
                                }
                                const new_range = try func.addInstList(gpa, tmp_exit_args.items);
                                func.extra.items[payload_idx + 4] = new_range.start;
                                func.extra.items[payload_idx + 5] = new_range.len;
                            }
                        },
                        else => unreachable,
                    }
                }
            }

            // Determine the entry guard block:
            // - When `ext_preds >= 2`: synthesize a dedicated preheader `synth_pre` with block
            //   params matching `hdr`'s params, redirect every outside predecessor edge to
            //   `synth_pre`, and clone the header guard into `synth_pre`.
            // - When `ext_preds == 1` and `pre_is_br_if`: split the `br_if -> hdr` edge.
            // - Otherwise reuse the unique `.jmp` preheader `pre_bb` directly.
            const entry_guard_bb: BlockId = if (ext_preds > 1) blk_synth: {
                const synth_pre = try func.addBlock(gpa);
                init_args_buf.clearRetainingCapacity();
                for (hdr_params_buf.items) |hp| {
                    const sp = try func.addBlockParam(gpa, synth_pre, func.instConst(hp).ty);
                    try init_args_buf.append(gpa, sp);
                }
                _ = try func.addJmp(gpa, synth_pre, hdr, &.{});
                for (ext_preds_buf[0..ext_preds]) |ep| {
                    const ep_tid = func.blockConst(ep).terminator().?;
                    switch (func.instConst(ep_tid).op) {
                        .jmp => {
                            if (func.instConst(ep_tid).data.jmp.target == hdr) {
                                func.instPtr(ep_tid).data.jmp.target = synth_pre;
                            }
                        },
                        .br_if => {
                            const pl = func.instConst(ep_tid).data.br_if.payload;
                            const pbr = func.getBrIf(pl);
                            if (pbr.then_bb == hdr) func.extra.items[pl + 0] = @backingInt(synth_pre);
                            if (pbr.else_bb == hdr) func.extra.items[pl + 3] = @backingInt(synth_pre);
                        },
                        else => unreachable,
                    }
                }
                break :blk_synth synth_pre;
            } else if (pre_is_br_if) blk: {
                const split_bb = try func.addBlock(gpa);
                _ = try func.addJmp(gpa, split_bb, hdr, &.{});
                const pre_tid_cur = func.blockConst(pre_bb).terminator().?;
                const payload_idx = func.instConst(pre_tid_cur).data.br_if.payload;
                const pbr = func.getBrIf(payload_idx);
                if (pbr.then_bb == hdr) {
                    func.extra.items[payload_idx + 0] = @backingInt(split_bb);
                    func.extra.items[payload_idx + 1] = 0;
                    func.extra.items[payload_idx + 2] = 0;
                } else {
                    func.extra.items[payload_idx + 3] = @backingInt(split_bb);
                    func.extra.items[payload_idx + 4] = 0;
                    func.extra.items[payload_idx + 5] = 0;
                }
                break :blk split_bb;
            } else pre_bb;

            // Clone header test into entry guard block and into EVERY latch (bottom-tested backedges).
            try cloneHeaderTestInto(
                gpa,
                func,
                entry_guard_bb,
                hdr_params_buf.items,
                hdr_insts_buf.items,
                hdr_cond,
                body_bb,
                exit_bb,
                body_is_then,
                orig_body_args_buf.items,
                orig_exit_args_buf.items,
                init_args_buf.items,
                defs_slice,
                needs_body_param[0..total_hdr_defs],
                needs_exit_param[0..total_hdr_defs],
                &tmp_body_args,
                &tmp_exit_args,
            );
            for (latches, 0..) |latch, l_idx| {
                // Read `latch`'s `next_args` AFTER rewriting `L \ {H}` so any header-def
                // forwarded by `latch` now references `Body`'s new block parameter.
                const l_tid = func.blockConst(latch).terminator().?;
                const latch_dst_bb: BlockId = if (latch_is_br_if[l_idx]) blk: {
                    const payload_idx = func.instConst(l_tid).data.br_if.payload;
                    const lbr = func.getBrIf(payload_idx);
                    next_args_buf.clearRetainingCapacity();
                    try next_args_buf.appendSlice(gpa, func.extraInsts(if (lbr.then_bb == hdr) lbr.then_args else lbr.else_args));
                    const split_bb = try func.addBlock(gpa);
                    _ = try func.addJmp(gpa, split_bb, hdr, &.{});
                    if (lbr.then_bb == hdr) {
                        func.extra.items[payload_idx + 0] = @backingInt(split_bb);
                        func.extra.items[payload_idx + 1] = 0;
                        func.extra.items[payload_idx + 2] = 0;
                    } else {
                        func.extra.items[payload_idx + 3] = @backingInt(split_bb);
                        func.extra.items[payload_idx + 4] = 0;
                        func.extra.items[payload_idx + 5] = 0;
                    }
                    break :blk split_bb;
                } else blk: {
                    next_args_buf.clearRetainingCapacity();
                    try next_args_buf.appendSlice(gpa, func.extraInsts(func.instConst(l_tid).data.jmp.args));
                    break :blk latch;
                };

                try cloneHeaderTestInto(
                    gpa,
                    func,
                    latch_dst_bb,
                    hdr_params_buf.items,
                    hdr_insts_buf.items,
                    hdr_cond,
                    body_bb,
                    exit_bb,
                    body_is_then,
                    orig_body_args_buf.items,
                    orig_exit_args_buf.items,
                    next_args_buf.items,
                    defs_slice,
                    needs_body_param[0..total_hdr_defs],
                    needs_exit_param[0..total_hdr_defs],
                    &tmp_body_args,
                    &tmp_exit_args,
                );
            }

            // Detach the now-dead original header `H` (compacted by `simplify_cfg`).
            for (func.blockConst(hdr).insts.items) |iid| func.instPtr(iid).block = .none;
            for (func.blockConst(hdr).params.items) |pid| func.instPtr(pid).block = .none;
            func.blockPtr(hdr).insts.clearRetainingCapacity();
            func.blockPtr(hdr).params.clearRetainingCapacity();

            for (ext_preds_buf[0..ext_preds]) |ep| touched[ep.index()] = true;
            touched[hdr.index()] = true;
            touched[body_bb.index()] = true;
            for (latches) |latch| touched[latch.index()] = true;
            touched[exit_bb.index()] = true;
            round_rotated += 1;
            // Recompute `Cfg` (`cfg.rpo`, dominators, loop nests) immediately before rotating
            // another loop so any newly created `split_bb` is visible to escape analysis and
            // operand rewriting in subsequent nested/outer loop rotations.
            break;
        }

        total_rotated += round_rotated;
        if (round_rotated == 0) break;

        cfg_ptr.deinit(gpa);
        cfg_ptr.* = try Cfg.compute(gpa, func);
    }

    return total_rotated;
}

/// Returns true iff `inst` is safe to clone during counted loop unrolling.
/// Allows pure operations and non-volatile/non-atomic loads and stores; rejects calls,
/// traps, memory intrinsics, fences, and terminators.
fn isSafeToUnrollInst(inst: *const Inst) bool {
    if (isSafeToDuplicateInHeader(inst)) return true;
    return switch (inst.op) {
        .load => !inst.data.load.flags.is_volatile and !inst.data.load.flags.is_atomic,
        .store => !inst.data.store.flags.is_volatile and !inst.data.store.flags.is_atomic,
        .div_u, .div_s, .rem_u, .rem_s => false,
        else => false,
    };
}

/// Helper to remap an `InstId` through `val_map` (identity when unmapped).
inline fn remapUnrollVal(id: InstId, val_map: []const InstId) InstId {
    if (id == .none or id.index() >= val_map.len) return id;
    const m = val_map[id.index()];
    return if (m != .none) m else id;
}

/// Clones `orig_iid` into `dst_bb`, remapping every SSA operand via `val_map`.
fn cloneInstForUnroll(
    gpa: Allocator,
    func: *Func,
    dst_bb: BlockId,
    orig_iid: InstId,
    val_map: []const InstId,
) Allocator.Error!InstId {
    const orig = func.instConst(orig_iid).*;
    var data = orig.data;
    switch (orig.op) {
        .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .arg_addr => {},
        .neg,
        .bit_not,
        .clz,
        .ctz,
        .popcnt,
        .bswap,
        .bit_reverse,
        .fneg,
        .fabs,
        .fsqrt,
        .ffloor,
        .fceil,
        .ftrunc,
        .fround,
        .fround_even,
        .fexp,
        .zext,
        .sext,
        .trunc,
        .bitcast,
        .int_to_float_s,
        .int_to_float_u,
        .float_to_int_s,
        .float_to_int_u,
        .float_cast,
        .f16_to_f32,
        .ptr_to_int,
        .int_to_ptr,
        .a64_aesmc,
        .a64_aesimc,
        => {
            data.un.a = remapUnrollVal(data.un.a, val_map);
        },
        .a64_sha256su0,
        .a64_aese,
        .a64_aesd,
        .a64_pmull,
        .a64_pmull2,
        .a64_tbl,
        .a64_ext12,
        .add,
        .sub,
        .mul,
        .mul_hi_u,
        .mul_hi_s,
        .bit_and,
        .bit_or,
        .bit_xor,
        .shl,
        .shr_u,
        .shr_s,
        .rotl,
        .rotr,
        .ptr_add,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fmin,
        .fmax,
        .gpu_pack_f16x2,
        => {
            data.bin.a = remapUnrollVal(data.bin.a, val_map);
            data.bin.b = remapUnrollVal(data.bin.b, val_map);
        },
        .icmp => {
            data.icmp.a = remapUnrollVal(data.icmp.a, val_map);
            data.icmp.b = remapUnrollVal(data.icmp.b, val_map);
        },
        .fcmp => {
            data.fcmp.a = remapUnrollVal(data.fcmp.a, val_map);
            data.fcmp.b = remapUnrollVal(data.fcmp.b, val_map);
        },
        .select => {
            data.select.cond = remapUnrollVal(data.select.cond, val_map);
            data.select.t = remapUnrollVal(data.select.t, val_map);
            data.select.f = remapUnrollVal(data.select.f, val_map);
        },
        .fma, .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
            data.fma.a = remapUnrollVal(data.fma.a, val_map);
            data.fma.b = remapUnrollVal(data.fma.b, val_map);
            data.fma.c = remapUnrollVal(data.fma.c, val_map);
        },
        .load => {
            data.load.ptr = remapUnrollVal(data.load.ptr, val_map);
        },
        .store => {
            data.store.ptr = remapUnrollVal(data.store.ptr, val_map);
            data.store.val = remapUnrollVal(data.store.val, val_map);
        },
        else => unreachable,
    }
    return try func.appendInst(gpa, dst_bb, orig.op, orig.ty, data);
}

/// General Counted Loop Unrolling pass (run after `rotateLoops` and before cleanup `gvn` + `licm`).
///
/// Matches single-block rotated counted loops `B` with exact constant trip count `N >= 4`
/// and unit stride (`iv_next = iv + 1`), then selects a general unroll factor `U`:
/// - For cyclic shift-register / FIFO loops (where non-IV block params shift into each other
///   on the backedge, e.g. crypto rounds, Fibonacci, FIR filters), prefers `U = K` (the state
///   rotation period, `2 <= K <= 8`) when `N % K == 0` and `body * K <= 512`, eliminating ALL
///   inter-iteration register-rotation copies!
/// - For non-cyclic counted loops (e.g. recurrence / message-schedule loops), prefers `U = 4`
///   when `N % 4 == 0` and `body <= 48`, else `U = 2` when `N % 2 == 0` and `body <= 64`.
///
/// Because `N % U == 0`, the unrolled block has zero intermediate exits; SSA values thread
/// directly across iterations and any dominated external uses in `u != B` receive the final
/// `(U-1)`-th iteration's value.
/// When unreachable blocks exist in `func`, returns a dense slice marking every block
/// targeted by at least one unreachable block's terminator. Returns `null` (zero allocation)
/// when all blocks are reachable in `cfg.rpo`.
fn computeHasUnreachPred(gpa: Allocator, func: *const Func, cfg: *const Cfg) Allocator.Error!?[]bool {
    const num_blocks = func.blocks.items.len;
    if (cfg.rpo.len == num_blocks) return null;
    const reachable = try gpa.alloc(bool, num_blocks);
    defer gpa.free(reachable);
    @memset(reachable, false);
    for (cfg.rpo) |bid| reachable[bid.index()] = true;

    const has_u = try gpa.alloc(bool, num_blocks);
    @memset(has_u, false);
    for (func.blocks.items, 0..) |blk, bi| {
        if (reachable[bi]) continue;
        const tid = blk.terminator() orelse continue;
        const t = func.instConst(tid);
        switch (t.op) {
            .jmp => {
                const ti = t.data.jmp.target.index();
                if (ti < num_blocks) has_u[ti] = true;
            },
            .br_if => {
                const br = func.getBrIf(t.data.br_if.payload);
                if (br.then_bb.index() < num_blocks) has_u[br.then_bb.index()] = true;
                if (br.else_bb.index() < num_blocks) has_u[br.else_bb.index()] = true;
            },
            .br_table => {
                const bt = func.getBrTable(t.data.br_table.payload);
                if (bt.default_bb.index() < num_blocks) has_u[bt.default_bb.index()] = true;
                for (0..bt.case_count) |ci| {
                    const tgt = bt.caseAt(func, @intCast(ci)).target.index();
                    if (tgt < num_blocks) has_u[tgt] = true;
                }
            },
            else => {},
        }
    }
    return has_u;
}

pub fn unrollCountedLoops(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.is_irreducible or cfg.loops.len == 0) return 0;

    var total_unrolled: u32 = 0;
    var owned_cfg: ?Cfg = null;
    defer if (owned_cfg) |*c| c.deinit(gpa);
    var active_cfg: *const Cfg = cfg;

    var orig_params: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_params.deinit(gpa);
    var orig_body: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_body.deinit(gpa);
    var orig_back_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_back_args.deinit(gpa);
    var orig_exit_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_exit_args.deinit(gpa);
    var iter_params: std.ArrayListUnmanaged(InstId) = .empty;
    defer iter_params.deinit(gpa);
    var final_back_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer final_back_args.deinit(gpa);
    var final_exit_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer final_exit_args.deinit(gpa);

    // Phase 1: Fully unroll 2-block early-exit counted loops, recomputing `active_cfg`
    // after each unroll so adjacent/chained loops (`L1.early_bb == L2.header`) always see
    // exact predecessors without re-unrolling any 1-block counted loops.
    var round: usize = 0;
    outer: while (round < 8) : (round += 1) {
        if (active_cfg.is_irreducible or active_cfg.loops.len == 0) break;
        const has_unreach_pred = try computeHasUnreachPred(gpa, func, active_cfg);
        defer if (has_unreach_pred) |u| gpa.free(u);

        for (active_cfg.loops, 0..) |loop, li| {
            const lid = cfg_mod.LoopId.fromIndex(@intCast(li));
            const lblocks = active_cfg.loopBlocks(lid);
            if (lblocks.len != 2) continue;
            if (has_unreach_pred) |u| {
                if (u[lblocks[0].index()] or u[lblocks[1].index()]) continue;
            }
            if (try tryUnrollEarlyExit2BlockLoop(gpa, func, active_cfg, loop.header, lblocks)) {
                total_unrolled += 1;
                const new_cfg = try cfg_mod.Cfg.compute(gpa, func);
                if (owned_cfg) |*old_c| old_c.deinit(gpa);
                owned_cfg = new_cfg;
                active_cfg = &owned_cfg.?;
                continue :outer;
            }
        }
        break;
    }

    // Phase 2: Partially unroll single-block counted loops once against the fresh `active_cfg`.
    if (!active_cfg.is_irreducible and active_cfg.loops.len > 0) {
        const has_unreach_pred = try computeHasUnreachPred(gpa, func, active_cfg);
        defer if (has_unreach_pred) |u| gpa.free(u);

        for (active_cfg.loops, 0..) |loop, li| {
            const lid = cfg_mod.LoopId.fromIndex(@intCast(li));
            const lblocks = active_cfg.loopBlocks(lid);
            if (lblocks.len != 1) continue;
            const bb = loop.header;
            if (bb.index() == 0) continue;
            if (has_unreach_pred) |u| {
                if (u[bb.index()]) continue;
            }

            const blk = func.blockConst(bb);
            if (blk.insts.items.len < 2 or blk.params.items.len == 0) continue;
            const n_non_term = blk.insts.items.len - 1;
            if (n_non_term > 128) continue;

            // Require `bb` to end in `br_if(cond, then_bb, else_bb)` with one self-edge `bb -> bb`
            // and one exit edge `bb -> exit_bb` (`exit_bb != bb`).
            const term_id = blk.insts.items[n_non_term];
            const term = func.instConst(term_id);
            if (term.op != .br_if) continue;
            const br = func.getBrIf(term.data.br_if.payload);
            if ((br.then_bb == bb) == (br.else_bb == bb)) continue;
            const back_is_then = (br.then_bb == bb);
            const exit_bb = if (back_is_then) br.else_bb else br.then_bb;

            // Require exactly 1 external predecessor `pre_bb != bb` (plus the single self-edge).
            var pre_bb: BlockId = .none;
            var ext_preds: usize = 0;
            var self_preds: usize = 0;
            for (active_cfg.preds(bb)) |p| {
            if (p == bb) {
                self_preds += 1;
            } else {
                ext_preds += 1;
                pre_bb = p;
            }
        }
        if (ext_preds != 1 or self_preds != 1 or pre_bb == .none) continue;

        // Extract `init_args` from the unique edge `pre_bb -> bb`.
        const pre_tid = func.blockConst(pre_bb).terminator() orelse continue;
        const pre_term = func.instConst(pre_tid);
        const init_args: []const InstId = switch (pre_term.op) {
            .jmp => blk: {
                if (pre_term.data.jmp.target != bb) continue;
                break :blk func.extraInsts(pre_term.data.jmp.args);
            },
            .br_if => blk: {
                const pbr = func.getBrIf(pre_term.data.br_if.payload);
                if ((pbr.then_bb == bb) == (pbr.else_bb == bb)) continue;
                break :blk func.extraInsts(if (pbr.then_bb == bb) pbr.then_args else pbr.else_args);
            },
            else => continue,
        };
        const back_args = func.extraInsts(if (back_is_then) br.then_args else br.else_args);
        if (init_args.len != blk.params.items.len or back_args.len != blk.params.items.len) continue;

        // Match counted loop condition `icmp_{ult,ne,slt}(iv_next, const_limit)` defined in `bb`.
        const cond_id = term.data.br_if.cond;
        const cond_inst = func.instConst(cond_id);
        if (cond_inst.op != .icmp or cond_inst.block != bb) continue;
        var eff_cond = if (back_is_then) cond_inst.data.icmp.cond else cond_inst.data.icmp.cond.invert();
        var cmp_lhs = cond_inst.data.icmp.a;
        var cmp_rhs = cond_inst.data.icmp.b;
        if (func.instConst(cmp_lhs).op == .iconst and func.instConst(cmp_rhs).op != .iconst) {
            std.mem.swap(InstId, &cmp_lhs, &cmp_rhs);
            eff_cond = eff_cond.swap();
        }
        if (eff_cond != .ult and eff_cond != .ne and eff_cond != .slt) continue;
        const limit_inst = func.instConst(cmp_rhs);
        if (limit_inst.op != .iconst) continue;

        // Match `iv_next = add(p_iv, 1)` where `p_iv` is a block param of `bb` and
        // `back_args[iv_idx] == iv_next`.
        const iv_next_inst = func.instConst(cmp_lhs);
        if (iv_next_inst.op != .add or iv_next_inst.block != bb) continue;
        const iv_ty = iv_next_inst.ty;
        const iv_bits = iv_ty.bitSize(func.target);
        if (iv_bits < 8 or iv_bits > 64) continue;
        const iv_mask: u64 = if (iv_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(iv_bits)) - 1;

        var iv_param: InstId = .none;
        const add_a = func.instConst(iv_next_inst.data.bin.a);
        const add_b = func.instConst(iv_next_inst.data.bin.b);
        if (add_b.op == .iconst and (add_b.data.imm64 & iv_mask) == 1) {
            iv_param = iv_next_inst.data.bin.a;
        } else if (add_a.op == .iconst and (add_a.data.imm64 & iv_mask) == 1) {
            iv_param = iv_next_inst.data.bin.b;
        } else continue;

        var iv_idx: ?usize = null;
        for (blk.params.items, 0..) |pid, pi| {
            if (pid == iv_param) {
                iv_idx = pi;
                break;
            }
        }
        const idx_iv = iv_idx orelse continue;
        if (back_args[idx_iv] != cmp_lhs) continue;

        const init_inst = func.instConst(init_args[idx_iv]);
        if (init_inst.op != .iconst) continue;

        // Compute exact constant trip count `N`.
        const trip_count: u64 = switch (eff_cond) {
            .ult, .ne => blk: {
                const init_u = init_inst.data.imm64 & iv_mask;
                const lim_u = limit_inst.data.imm64 & iv_mask;
                if (init_u >= lim_u) continue;
                break :blk lim_u - init_u;
            },
            .slt => blk: {
                const sh: u6 = @intCast(64 - iv_bits);
                const init_s: i64 = @as(i64, @bitCast(init_inst.data.imm64 << sh)) >> sh;
                const lim_s: i64 = @as(i64, @bitCast(limit_inst.data.imm64 << sh)) >> sh;
                if (init_s >= lim_s) continue;
                const diff: u64 = @as(u64, @bitCast(lim_s)) -% @as(u64, @bitCast(init_s));
                break :blk diff;
            },
            else => unreachable,
        };
        if (trip_count < 4 or trip_count > 1_000_000) continue;

        // Verify all non-terminator instructions in `bb` are safe to clone.
        var all_safe = true;
        for (blk.insts.items[0..n_non_term]) |iid| {
            if (!isSafeToUnrollInst(func.instConst(iid))) {
                all_safe = false;
                break;
            }
        }
        if (!all_safe) continue;

        // Detect cyclic shift-register / FIFO block-param rotation to choose `U`.
        const n_params = blk.params.items.len;
        const total_state = n_params - 1;
        var copy_params: usize = 0;
        var max_chain_len: usize = 0;
        for (0..n_params) |pi| {
            if (pi == idx_iv) continue;
            // Follow pure copy chain `p_cur <- p_src` among non-IV params.
            var cur_idx = pi;
            var chain: usize = 1;
            while (chain <= 8) {
                const src = back_args[cur_idx];
                var found_src: ?usize = null;
                for (blk.params.items, 0..) |cand, ci| {
                    if (ci != idx_iv and ci != cur_idx and cand == src) {
                        found_src = ci;
                        break;
                    }
                }
                if (found_src) |next_ci| {
                    if (chain == 1) copy_params += 1;
                    chain += 1;
                    if (next_ci == pi) break;
                    cur_idx = next_ci;
                } else break;
            }
            if (chain > max_chain_len) max_chain_len = chain;
        }

        const unroll_factor: usize = blk: {
            if (copy_params >= 2 and total_state >= 2 and total_state <= 8 and copy_params * 2 >= total_state) {
                const k = total_state;
                if (trip_count % k == 0 and n_non_term * k <= 512) break :blk k;
                if (k >= 4 and trip_count % 4 == 0 and n_non_term * 4 <= 320) break :blk 4;
                if (trip_count % 2 == 0 and n_non_term * 2 <= 256) break :blk 2;
                continue;
            } else if (max_chain_len >= 2 and max_chain_len <= 8 and copy_params >= 1) {
                const k = max_chain_len;
                if (trip_count % k == 0 and n_non_term * k <= 512) break :blk k;
                if (trip_count % 4 == 0 and n_non_term * 4 <= 320) break :blk 4;
                if (trip_count % 2 == 0 and n_non_term * 2 <= 256) break :blk 2;
                continue;
            } else {
                if (trip_count % 4 == 0 and n_non_term <= 48) break :blk 4;
                if (trip_count % 2 == 0 and n_non_term <= 64) break :blk 2;
                continue;
            }
        };

        // Snapshot original lists before mutating `func.insts` / `func.extra`.
        orig_params.clearRetainingCapacity();
        try orig_params.appendSlice(gpa, blk.params.items);
        orig_body.clearRetainingCapacity();
        try orig_body.appendSlice(gpa, blk.insts.items[0..n_non_term]);
        orig_back_args.clearRetainingCapacity();
        try orig_back_args.appendSlice(gpa, back_args);
        orig_exit_args.clearRetainingCapacity();
        try orig_exit_args.appendSlice(gpa, func.extraInsts(if (back_is_then) br.else_args else br.then_args));

        // Remove old terminator from `bb` (iter 0's body stays in place!).
        _ = func.blockPtr(bb).insts.pop();
        func.instPtr(term_id).block = .none;

        const orig_num_insts = func.insts.items.len;
        const val_map = try gpa.alloc(InstId, orig_num_insts);
        defer gpa.free(val_map);
        @memset(val_map, .none);
        for (orig_params.items) |pid| val_map[pid.index()] = pid;
        for (orig_body.items) |iid| val_map[iid.index()] = iid;

        // Clone iterations `1 .. unroll_factor - 1` into `bb`, threading SSA values directly.
        for (1..unroll_factor) |_| {
            iter_params.clearRetainingCapacity();
            for (orig_back_args.items) |arg| {
                try iter_params.append(gpa, remapUnrollVal(arg, val_map));
            }
            for (orig_params.items, 0..) |pid, pi| {
                val_map[pid.index()] = iter_params.items[pi];
            }
            for (orig_body.items) |orig_iid| {
                const cloned = try cloneInstForUnroll(gpa, func, bb, orig_iid, val_map);
                val_map[orig_iid.index()] = cloned;
            }
        }

        // Emit final `br_if` using the `(unroll_factor - 1)`-th iteration's condition and args.
        final_back_args.clearRetainingCapacity();
        for (orig_back_args.items) |arg| {
            try final_back_args.append(gpa, remapUnrollVal(arg, val_map));
        }
        final_exit_args.clearRetainingCapacity();
        for (orig_exit_args.items) |arg| {
            try final_exit_args.append(gpa, remapUnrollVal(arg, val_map));
        }
        const final_cond = remapUnrollVal(cond_id, val_map);
        if (back_is_then) {
            _ = try func.addBrIf(gpa, bb, final_cond, bb, final_back_args.items, exit_bb, final_exit_args.items);
        } else {
            _ = try func.addBrIf(gpa, bb, final_cond, exit_bb, final_exit_args.items, bb, final_back_args.items);
        }

        // Rewrite any dominated external uses of `bb`'s original defs in blocks `u != bb`
        // to the final `(unroll_factor - 1)`-th iteration's values.
        for (func.blocks.items, 0..) |*ub, ubi| {
            if (ubi == bb.index()) continue;
            for (ub.insts.items) |iid| {
                simplify_cfg.rewriteOperands(func, iid, val_map);
            }
        }

            total_unrolled += 1;
        }
    }

    return total_unrolled;
}

/// Fully unrolls small 2-block early-exit counted loops (`2 <= trip_count <= 18`, total
/// unrolled instruction budget `<= 160`) in either:
/// - **Post-rotated shape** (the exact output of `rotateLoops` on `http1.zest:eqIgnoreCaseLower`):
///   `header(iv) -> br_if(early_cond, early_bb, latch)`
///   `latch()    -> iv_next = iv + 1; br_if(iv_next < const_lim, header(iv_next), normal_bb)`
/// - **Pre-test shape**:
///   `header(iv) -> br_if(iv < const_lim, body, normal_bb)`
///   `body()     -> iv_next = iv + 1; br_if(early_cond, early_bb, header(iv_next))`
///
/// Why: Full unrolling turns `i` into constants `0, 1, ..., len-1`, enabling `gvn.foldConstUavLoads`
/// to fold immutable `.rodata` string literals directly into `cmpb $imm` instructions.
fn tryUnrollEarlyExit2BlockLoop(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    header: BlockId,
    lblocks: []const BlockId,
) Allocator.Error!bool {
    if (header.index() == 0) return false;
    const other: BlockId = if (lblocks[0] == header) lblocks[1] else lblocks[0];
    if (other == header or other.index() == 0) return false;

    const hdr_blk = func.blockConst(header);
    const oth_blk = func.blockConst(other);
    if (hdr_blk.params.items.len == 0 or oth_blk.params.items.len != 0) return false;
    if (hdr_blk.insts.items.len == 0 or oth_blk.insts.items.len == 0) return false;

    // Require `other` to have exactly 1 predecessor (`header`), and `header` to have
    // exactly 1 external predecessor `pre_bb` plus 1 internal predecessor (`other`).
    const oth_preds = cfg.preds(other);
    if (oth_preds.len != 1 or oth_preds[0] != header) return false;
    var pre_bb: BlockId = .none;
    var ext_preds: usize = 0;
    var back_preds: usize = 0;
    for (cfg.preds(header)) |p| {
        if (p == other) {
            back_preds += 1;
        } else {
            ext_preds += 1;
            pre_bb = p;
        }
    }
    if (ext_preds != 1 or back_preds != 1 or pre_bb == .none or pre_bb == header or pre_bb == other) return false;

    // Extract `init_args` from `pre_bb -> header`.
    const pre_tid = func.blockConst(pre_bb).terminator() orelse return false;
    const pre_term = func.instConst(pre_tid);
    const init_args_range: ir.ExtraRange = switch (pre_term.op) {
        .jmp => blk: {
            if (pre_term.data.jmp.target != header) return false;
            break :blk pre_term.data.jmp.args;
        },
        .br_if => blk: {
            const pbr = func.getBrIf(pre_term.data.br_if.payload);
            if ((pbr.then_bb == header) == (pbr.else_bb == header)) return false;
            break :blk if (pbr.then_bb == header) pbr.then_args else pbr.else_args;
        },
        else => return false,
    };
    const init_args = func.extraInsts(init_args_range);
    if (init_args.len != hdr_blk.params.items.len) return false;

    const hdr_n_body = hdr_blk.insts.items.len - 1;
    const oth_n_body = oth_blk.insts.items.len - 1;
    if (hdr_n_body + oth_n_body == 0 or hdr_n_body + oth_n_body > 80) return false;

    const hdr_tid = hdr_blk.insts.items[hdr_n_body];
    const oth_tid = oth_blk.insts.items[oth_n_body];
    const hdr_term = func.instConst(hdr_tid);
    const oth_term = func.instConst(oth_tid);
    if (hdr_term.op != .br_if or oth_term.op != .br_if) return false;
    const hbr = func.getBrIf(hdr_term.data.br_if.payload);
    const obr = func.getBrIf(oth_term.data.br_if.payload);

    // Detect post-rotated vs pre-test shape.
    const Shape = enum { rotated, pretest };
    var shape: Shape = undefined;
    var early_cond: InstId = .none;
    var early_is_then = false;
    var early_bb: BlockId = .none;
    var early_args_range: ir.ExtraRange = .{};
    var loop_cond_id: InstId = .none;
    var loop_cond_block: BlockId = .none;
    var back_is_then = false;
    var normal_bb: BlockId = .none;
    var exit_args_range: ir.ExtraRange = .{};
    var back_args_range: ir.ExtraRange = .{};

    if (!(((hbr.then_bb == other) != (hbr.else_bb == other)) and
        ((obr.then_bb == header) != (obr.else_bb == header))))
    {
        return false;
    }

    // Default to post-rotated shape: `header` checks early exit, `other` (latch) checks loop bound.
    shape = .rotated;
    {
        const cont_is_then = (hbr.then_bb == other);
        if (cont_is_then and hbr.then_args.len != 0) return false;
        if (!cont_is_then and hbr.else_args.len != 0) return false;
        early_is_then = !cont_is_then;
        early_bb = if (early_is_then) hbr.then_bb else hbr.else_bb;
        early_args_range = if (early_is_then) hbr.then_args else hbr.else_args;
        early_cond = hdr_term.data.br_if.cond;

        back_is_then = (obr.then_bb == header);
        normal_bb = if (back_is_then) obr.else_bb else obr.then_bb;
        exit_args_range = if (back_is_then) obr.else_args else obr.then_args;
        back_args_range = if (back_is_then) obr.then_args else obr.else_args;
        loop_cond_id = oth_term.data.br_if.cond;
        loop_cond_block = other;
    }

    // Refine rotated vs pretest by checking where the counted bound `icmp` lives.
    const oth_cond = func.instConst(oth_term.data.br_if.cond);
    const oth_has_const = oth_cond.block == other and oth_cond.op == .icmp and
        (func.instConst(oth_cond.data.icmp.a).op == .iconst or func.instConst(oth_cond.data.icmp.b).op == .iconst);
    if (oth_has_const) {
        shape = .rotated;
    } else if (func.instConst(hdr_term.data.br_if.cond).op == .icmp and
        (func.instConst(func.instConst(hdr_term.data.br_if.cond).data.icmp.a).op == .block_param or
            func.instConst(func.instConst(hdr_term.data.br_if.cond).data.icmp.b).op == .block_param))
    {
        shape = .pretest;
        const body_is_then = (hbr.then_bb == other);
        if (body_is_then and hbr.then_args.len != 0) return false;
        if (!body_is_then and hbr.else_args.len != 0) return false;
        loop_cond_id = hdr_term.data.br_if.cond;
        loop_cond_block = header;
        back_is_then = body_is_then;
        normal_bb = if (body_is_then) hbr.else_bb else hbr.then_bb;
        exit_args_range = if (body_is_then) hbr.else_args else hbr.then_args;

        const cont_is_then = (obr.then_bb == header);
        early_is_then = !cont_is_then;
        early_bb = if (early_is_then) obr.then_bb else obr.else_bb;
        early_args_range = if (early_is_then) obr.then_args else obr.else_args;
        back_args_range = if (cont_is_then) obr.then_args else obr.else_args;
        early_cond = oth_term.data.br_if.cond;
    }

    if (early_bb == header or early_bb == other or normal_bb == header or normal_bb == other) return false;
    const back_args = func.extraInsts(back_args_range);
    if (back_args.len != hdr_blk.params.items.len) return false;

    // Match counted loop bound `icmp` against constant `limit`.
    const cond_inst = func.instConst(loop_cond_id);
    if (cond_inst.op != .icmp) return false;
    var eff_cond = if (back_is_then) cond_inst.data.icmp.cond else cond_inst.data.icmp.cond.invert();
    var cmp_lhs = cond_inst.data.icmp.a;
    var cmp_rhs = cond_inst.data.icmp.b;
    if (func.instConst(cmp_lhs).op == .iconst and func.instConst(cmp_rhs).op != .iconst) {
        std.mem.swap(InstId, &cmp_lhs, &cmp_rhs);
        eff_cond = eff_cond.swap();
    }
    if (eff_cond != .ult and eff_cond != .ne and eff_cond != .slt) return false;
    const limit_inst = func.instConst(cmp_rhs);
    if (limit_inst.op != .iconst) return false;

    var iv_param: InstId = .none;
    var iv_ty: ScalarType = .i64;
    if (shape == .rotated) {
        if (cond_inst.block != loop_cond_block) return false;
        const iv_next_inst = func.instConst(cmp_lhs);
        if (iv_next_inst.op != .add or iv_next_inst.block != other) return false;
        iv_ty = iv_next_inst.ty;
        const iv_bits = iv_ty.bitSize(func.target);
        if (iv_bits < 8 or iv_bits > 64) return false;
        const iv_mask: u64 = if (iv_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(iv_bits)) - 1;
        const add_a = func.instConst(iv_next_inst.data.bin.a);
        const add_b = func.instConst(iv_next_inst.data.bin.b);
        if (add_b.op == .iconst and (add_b.data.imm64 & iv_mask) == 1) {
            iv_param = iv_next_inst.data.bin.a;
        } else if (add_a.op == .iconst and (add_a.data.imm64 & iv_mask) == 1) {
            iv_param = iv_next_inst.data.bin.b;
        } else return false;
        var found_idx: ?usize = null;
        for (hdr_blk.params.items, 0..) |pid, pi| {
            if (pid == iv_param) {
                found_idx = pi;
                break;
            }
        }
        const idx_iv = found_idx orelse return false;
        if (back_args[idx_iv] != cmp_lhs) return false;
    } else {
        // Pre-test shape: `cmp_lhs` is `iv_param` directly; `back_args[idx_iv]` is `add(iv_param, 1)` in `other`.
        iv_param = cmp_lhs;
        var found_idx: ?usize = null;
        for (hdr_blk.params.items, 0..) |pid, pi| {
            if (pid == iv_param) {
                found_idx = pi;
                break;
            }
        }
        const idx_iv = found_idx orelse return false;
        const iv_next_id = back_args[idx_iv];
        const iv_next_inst = func.instConst(iv_next_id);
        if (iv_next_inst.op != .add or iv_next_inst.block != other) return false;
        iv_ty = iv_next_inst.ty;
        const iv_bits = iv_ty.bitSize(func.target);
        if (iv_bits < 8 or iv_bits > 64) return false;
        const iv_mask: u64 = if (iv_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(iv_bits)) - 1;
        const add_a = func.instConst(iv_next_inst.data.bin.a);
        const add_b = func.instConst(iv_next_inst.data.bin.b);
        const ok_step = (add_a.op == .iconst and (add_a.data.imm64 & iv_mask) == 1 and iv_next_inst.data.bin.b == iv_param) or
            (add_b.op == .iconst and (add_b.data.imm64 & iv_mask) == 1 and iv_next_inst.data.bin.a == iv_param);
        if (!ok_step) return false;
    }

    var iv_idx: usize = 0;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pid == iv_param) {
            iv_idx = pi;
            break;
        }
    }
    const init_inst = func.instConst(init_args[iv_idx]);
    if (init_inst.op != .iconst) return false;

    const iv_bits = iv_ty.bitSize(func.target);
    const iv_mask: u64 = if (iv_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(iv_bits)) - 1;
    const trip_count: u64 = switch (eff_cond) {
        .ult, .ne => blk: {
            const init_u = init_inst.data.imm64 & iv_mask;
            const lim_u = limit_inst.data.imm64 & iv_mask;
            if (init_u >= lim_u) return false;
            break :blk lim_u - init_u;
        },
        .slt => blk: {
            const sh: u6 = @intCast(64 - iv_bits);
            const init_s: i64 = @as(i64, @bitCast(init_inst.data.imm64 << sh)) >> sh;
            const lim_s: i64 = @as(i64, @bitCast(limit_inst.data.imm64 << sh)) >> sh;
            if (init_s >= lim_s) return false;
            break :blk @as(u64, @bitCast(lim_s)) -% @as(u64, @bitCast(init_s));
        },
        else => unreachable,
    };
    // Allow up to 18 iterations (covers HTTP/1.1 "transfer-encoding" length 17!)
    // capped strictly by total unrolled instruction count <= 160.
    if (trip_count < 2 or trip_count > 18) return false;
    if ((hdr_n_body + oth_n_body) * trip_count > 160) return false;

    // Verify instruction safety for cloning.
    for (hdr_blk.insts.items[0..hdr_n_body]) |iid| {
        const inst = func.instConst(iid);
        if (shape == .pretest) {
            if (!isSafeToDuplicateInHeader(inst)) return false;
        } else {
            if (!isSafeToUnrollInst(inst)) return false;
        }
    }
    for (oth_blk.insts.items[0..oth_n_body]) |iid| {
        if (!isSafeToUnrollInst(func.instConst(iid))) return false;
    }

    // Soundness guard: NO block outside `{header, other}` may directly reference any block param
    // or instruction defined inside `{header, other}` (only edge args on exit edges are allowed,
    // and they are remapped per iteration!).
    const num_insts_orig = func.insts.items.len;
    const is_loop_def = try gpa.alloc(bool, num_insts_orig);
    defer gpa.free(is_loop_def);
    @memset(is_loop_def, false);
    for (hdr_blk.params.items) |pid| is_loop_def[pid.index()] = true;
    for (hdr_blk.insts.items[0..hdr_n_body]) |iid| is_loop_def[iid.index()] = true;
    for (oth_blk.insts.items[0..oth_n_body]) |iid| is_loop_def[iid.index()] = true;

    const ExtRefCtx = struct {
        defs: []const bool,
        found: bool = false,
        fn check(c: *@This(), op_id: InstId) error{}!void {
            if (op_id != .none and op_id.index() < c.defs.len and c.defs[op_id.index()]) {
                c.found = true;
            }
        }
    };
    var ext_ctx: ExtRefCtx = .{ .defs = is_loop_def };
    for (func.blocks.items, 0..) |ub, ubi| {
        if (ubi == header.index() or ubi == other.index()) continue;
        for (ub.insts.items) |iid| {
            try func.forEachOperand(func.instConst(iid), &ext_ctx, error{}, ExtRefCtx.check);
            if (ext_ctx.found) return false;
        }
    }

    // Snapshot all lists BEFORE mutating `func.insts` / `func.blocks` / `func.extra`.
    const orig_params = try gpa.dupe(InstId, hdr_blk.params.items);
    defer gpa.free(orig_params);
    const orig_hdr_body = try gpa.dupe(InstId, hdr_blk.insts.items[0..hdr_n_body]);
    defer gpa.free(orig_hdr_body);
    const orig_oth_body = try gpa.dupe(InstId, oth_blk.insts.items[0..oth_n_body]);
    defer gpa.free(orig_oth_body);
    const orig_init_args = try gpa.dupe(InstId, init_args);
    defer gpa.free(orig_init_args);
    const orig_back_args = try gpa.dupe(InstId, back_args);
    defer gpa.free(orig_back_args);
    const orig_early_args = try gpa.dupe(InstId, func.extraInsts(early_args_range));
    defer gpa.free(orig_early_args);
    const orig_exit_args = try gpa.dupe(InstId, func.extraInsts(exit_args_range));
    defer gpa.free(orig_exit_args);

    // Clear edge args on `pre_bb -> header` and clear `header`'s params/body and `other`'s body.
    switch (func.instConst(pre_tid).op) {
        .jmp => func.instPtr(pre_tid).data.jmp.args = .empty,
        .br_if => {
            const payload = func.instConst(pre_tid).data.br_if.payload;
            const pbr = func.getBrIf(payload);
            if (pbr.then_bb == header) {
                func.extra.items[payload + 2] = 0;
            } else {
                func.extra.items[payload + 5] = 0;
            }
        },
        else => unreachable,
    }
    func.blockPtr(header).params.clearRetainingCapacity();
    func.blockPtr(header).insts.clearRetainingCapacity();
    func.blockPtr(other).insts.clearRetainingCapacity();

    const val_map = try gpa.alloc(InstId, num_insts_orig);
    defer gpa.free(val_map);
    @memset(val_map, .none);
    for (orig_params, 0..) |pid, pi| val_map[pid.index()] = orig_init_args[pi];

    const iter_params = try gpa.alloc(InstId, orig_params.len);
    defer gpa.free(iter_params);
    var early_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer early_buf.deinit(gpa);
    var exit_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer exit_buf.deinit(gpa);

    var cur_bb = header;
    const trips: usize = @intCast(trip_count);
    for (0..trips) |k| {
        if (shape == .rotated) {
            if (k > 0) {
                for (orig_oth_body) |lid| {
                    val_map[lid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, lid, val_map);
                }
                for (orig_back_args, 0..) |arg, pi| iter_params[pi] = remapUnrollVal(arg, val_map);
                for (orig_params, 0..) |pid, pi| val_map[pid.index()] = iter_params[pi];
            }
            for (orig_hdr_body) |hid| {
                val_map[hid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, hid, val_map);
            }
        } else {
            for (orig_hdr_body) |hid| {
                val_map[hid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, hid, val_map);
            }
            for (orig_oth_body) |lid| {
                val_map[lid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, lid, val_map);
            }
        }

        early_buf.clearRetainingCapacity();
        for (orig_early_args) |arg| try early_buf.append(gpa, remapUnrollVal(arg, val_map));
        const next_bb = try func.addBlock(gpa);
        const cond_k = remapUnrollVal(early_cond, val_map);
        if (early_is_then) {
            _ = try func.addBrIf(gpa, cur_bb, cond_k, early_bb, early_buf.items, next_bb, &.{});
        } else {
            _ = try func.addBrIf(gpa, cur_bb, cond_k, next_bb, &.{}, early_bb, early_buf.items);
        }

        if (shape == .pretest) {
            for (orig_back_args, 0..) |arg, pi| iter_params[pi] = remapUnrollVal(arg, val_map);
            for (orig_params, 0..) |pid, pi| val_map[pid.index()] = iter_params[pi];
        }
        cur_bb = next_bb;
    }

    // Emit final fall-through block entering `normal_bb`.
    if (shape == .rotated) {
        for (orig_oth_body) |lid| {
            val_map[lid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, lid, val_map);
        }
    } else {
        for (orig_hdr_body) |hid| {
            val_map[hid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, hid, val_map);
        }
    }
    exit_buf.clearRetainingCapacity();
    for (orig_exit_args) |arg| try exit_buf.append(gpa, remapUnrollVal(arg, val_map));
    _ = try func.addJmp(gpa, cur_bb, normal_bb, exit_buf.items);

    // Terminate dead detached `other` block cleanly so `verify` sees a valid terminator.
    _ = try func.appendInst(gpa, other, .unreach, .void, .{ .none = {} });

    // Detach old template instructions.
    for (orig_params) |pid| func.instPtr(pid).block = .none;
    for (orig_hdr_body) |hid| func.instPtr(hid).block = .none;
    for (orig_oth_body) |lid| func.instPtr(lid).block = .none;
    func.instPtr(hdr_tid).block = .none;
    func.instPtr(oth_tid).block = .none;

    return true;
}

/// Inserts a new `iconst` into `bb` immediately before `bb`'s terminator so it dominates
/// every successor of `bb` without disturbing block-terminator invariants.
fn insertIconstBeforeTerm(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    ty: ScalarType,
    val: u64,
) Allocator.Error!InstId {
    const id = try func.addIconst(gpa, bb, ty, val);
    const insts = &func.blockPtr(bb).insts;
    const n = insts.items.len;
    assert(n >= 2);
    // Swap the newly appended `iconst` with the terminator immediately preceding it.
    std.mem.swap(InstId, &insts.items[n - 2], &insts.items[n - 1]);
    return id;
}

fn matchConstScaleOfIv(func: *const Func, inst: *const ir.Inst, iv: InstId, iv_ty: ScalarType) ?u64 {
    if (inst.ty != iv_ty) return null;
    if (inst.op == .shl and inst.data.bin.a == iv) {
        const sh_i = func.instConst(inst.data.bin.b);
        if (sh_i.op == .iconst and sh_i.data.imm64 >= 1 and sh_i.data.imm64 <= 16) {
            return @as(u64, 1) << @intCast(sh_i.data.imm64);
        }
    } else if (inst.op == .mul) {
        const c_id: InstId = if (inst.data.bin.a == iv)
            inst.data.bin.b
        else if (inst.data.bin.b == iv)
            inst.data.bin.a
        else
            return null;
        const ci = func.instConst(c_id);
        if (ci.op == .iconst and ci.data.imm64 >= 2 and ci.data.imm64 <= 65536) {
            return ci.data.imm64;
        }
    }
    return null;
}

/// Returns true iff block `bid` belongs to loop `lid` (either directly or inside a
/// nested sub-loop of `lid`).
fn isBlockInLoop(cfg: *const Cfg, bid: BlockId, lid: LoopId) bool {
    return isSameOrAncestorLoop(cfg, lid, cfg.block_loop[bid.index()]);
}

/// Strength-reduces counted induction variables whose ONLY non-latch/non-guard uses are
/// identical constant-scale `shl(iv, k)` or `mul(iv, C)` ops (e.g. BLAKE3's round counter
/// `r = 0..7` used solely via `r << 4` to index `blake3_msg_schedule`).
///
/// Why: Keeping an unscaled `r = 0..7` forces a `shl $4` on every iteration AND splits `r`
/// from `r << 4` into two separate live ranges under high register pressure (causing `r` to
/// spill in BLAKE3!). Scaling the IV directly (`r_off = 0, 16, ..., 112`) eliminates both
/// the shift and the extra live range, raising `r_off`'s spill weight so it stays in a GP reg.
///
/// How: Requires a single outside preheader edge (`init_c`), a single backedge (`iv + step_c`),
/// a dominating upper-bounding loop-exiting `br_if` guard (`stay_cond` in `{ult, ule, eq, ne}`
/// against constant `limit_c`, with exact divisibility & strict `init_c < limit_c` for post-inc
/// `.ne`), zero other uses of `iv`/`iv_next` across the entire function, and a strict
/// checked-arithmetic no-overflow proof `(limit_c + step_c + 1) * scale <= max_val`.
pub fn strengthReduceScaledIvs(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.loops.len == 0 or cfg.is_irreducible) return 0;

    var total_reduced: u32 = 0;
    var scale_insts: std.ArrayListUnmanaged(InstId) = .empty;
    defer scale_insts.deinit(gpa);

    for (cfg.loops, 0..) |lp, li| {
        const lid = LoopId.fromIndex(@intCast(li));
        const header = lp.header;
        if (header.index() == 0) continue;

        // Require exactly 1 outside predecessor (`preheader`) and 1 inside predecessor (`latch`).
        var preheader: BlockId = .none;
        var latch: BlockId = .none;
        var outside_cnt: usize = 0;
        var inside_cnt: usize = 0;
        for (cfg.preds(header)) |p| {
            if (isBlockInLoop(cfg, p, lid)) {
                latch = p;
                inside_cnt += 1;
            } else {
                preheader = p;
                outside_cnt += 1;
            }
        }
        if (outside_cnt != 1 or inside_cnt != 1) continue;
        if (!cfg.dominates(preheader, header)) continue;

        const pre_tid = func.blockConst(preheader).terminator() orelse continue;
        const latch_tid = func.blockConst(latch).terminator() orelse continue;

        // Extract the exact edge-arg slices entering `header` from `preheader` and `latch`.
        const extractEdgeArgs = struct {
            fn get(f: *const Func, tid: InstId, target: BlockId) ?ir.ExtraRange {
                const t = f.instConst(tid);
                return switch (t.op) {
                    .jmp => if (t.data.jmp.target == target) t.data.jmp.args else null,
                    .br_if => blk: {
                        const br = f.getBrIf(t.data.br_if.payload);
                        if (br.then_bb == target and br.else_bb == target) break :blk null;
                        if (br.then_bb == target) break :blk br.then_args;
                        if (br.else_bb == target) break :blk br.else_args;
                        break :blk null;
                    },
                    else => null,
                };
            }
        }.get;

        const pre_args_range = extractEdgeArgs(func, pre_tid, header) orelse continue;
        const latch_args_range = extractEdgeArgs(func, latch_tid, header) orelse continue;

        const hdr_params = func.blockConst(header).params.items;
        if (pre_args_range.len != hdr_params.len or latch_args_range.len != hdr_params.len) continue;

        for (hdr_params, 0..) |iv, pidx| {
            const iv_ty = func.instConst(iv).ty;
            if (iv_ty != .i64 and iv_ty != .i32) continue;
            const max_val: u64 = if (iv_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);

            const init_arg = func.extraInsts(pre_args_range)[pidx];
            const init_inst = func.instConst(init_arg);
            if (init_inst.op != .iconst) continue;
            const init_c = init_inst.data.imm64;

            const iv_next = func.extraInsts(latch_args_range)[pidx];
            const next_inst = func.instConst(iv_next);
            if (next_inst.op != .add or next_inst.ty != iv_ty) continue;
            if (!isBlockInLoop(cfg, next_inst.block, lid)) continue;
            const step_is_b = next_inst.data.bin.a == iv;
            const step_is_a = next_inst.data.bin.b == iv;
            if (!step_is_b and !step_is_a) continue;
            const step_id = if (step_is_b) next_inst.data.bin.b else next_inst.data.bin.a;
            const step_inst = func.instConst(step_id);
            if (step_inst.op != .iconst or step_inst.data.imm64 == 0) continue;
            const step_c = step_inst.data.imm64;

            // Scan ALL uses of `iv` and `iv_next` across the entire function.
            scale_insts.clearRetainingCapacity();
            var scale: u64 = 0;
            var guard_cmp: InstId = .none;
            var guard_uses_next = false;
            var limit_c: u64 = 0;
            var limit_is_b = true;
            var guard_cond: ir.ICmpCond = .ult;
            var valid = true;

            for (func.blocks.items) |*blk| {
                if (!valid) break;
                for (blk.insts.items) |iid| {
                    if (!valid) break;
                    const inst = func.instConst(iid);

                    // Check if `iid` uses `iv` or `iv_next`.
                    const UseScan = struct {
                        target_iv: InstId,
                        target_next: InstId,
                        uses_iv: u32 = 0,
                        uses_next: u32 = 0,
                        fn visit(self: *@This(), op_id: InstId) error{}!void {
                            if (op_id == self.target_iv) self.uses_iv += 1;
                            if (op_id == self.target_next) self.uses_next += 1;
                        }
                    };
                    var us: UseScan = .{ .target_iv = iv, .target_next = iv_next };
                    func.forEachOperand(inst, &us, error{}, UseScan.visit) catch unreachable;

                    if (us.uses_iv > 0) {
                        if (iid == iv_next) {
                            if (us.uses_iv != 1) valid = false;
                        } else if (matchConstScaleOfIv(func, inst, iv, iv_ty)) |sc| {
                            if (scale == 0) {
                                scale = sc;
                            } else if (scale != sc) {
                                valid = false;
                            }
                            try scale_insts.append(gpa, iid);
                        } else if (inst.op == .icmp and guard_cmp == .none and us.uses_iv == 1 and us.uses_next == 0) {
                            const c_is_b = inst.data.icmp.a == iv;
                            const other = if (c_is_b) inst.data.icmp.b else inst.data.icmp.a;
                            const oi = func.instConst(other);
                            if (oi.op == .iconst) {
                                switch (inst.data.icmp.cond) {
                                    .ult, .ule, .ugt, .uge, .ne, .eq => {
                                        guard_cmp = iid;
                                        guard_uses_next = false;
                                        limit_c = oi.data.imm64;
                                        limit_is_b = c_is_b;
                                        guard_cond = inst.data.icmp.cond;
                                    },
                                    else => valid = false,
                                }
                            } else {
                                valid = false;
                            }
                        } else {
                            valid = false;
                        }
                    }

                    if (us.uses_next > 0) {
                        if (iid == latch_tid) {
                            // `iv_next` may ONLY appear in `latch_tid` at `latch_args[pidx]`!
                            if (us.uses_next != 1) valid = false;
                        } else if (inst.op == .icmp and guard_cmp == .none and us.uses_next == 1 and us.uses_iv == 0) {
                            const c_is_b = inst.data.icmp.a == iv_next;
                            const other = if (c_is_b) inst.data.icmp.b else inst.data.icmp.a;
                            const oi = func.instConst(other);
                            if (oi.op == .iconst) {
                                switch (inst.data.icmp.cond) {
                                    .ult, .ule, .ugt, .uge, .ne, .eq => {
                                        guard_cmp = iid;
                                        guard_uses_next = true;
                                        limit_c = oi.data.imm64;
                                        limit_is_b = c_is_b;
                                        guard_cond = inst.data.icmp.cond;
                                    },
                                    else => valid = false,
                                }
                            } else {
                                valid = false;
                            }
                        } else {
                            valid = false;
                        }
                    }
                }
            }

            if (!valid or scale == 0 or scale_insts.items.len == 0 or guard_cmp == .none) continue;

            // Prove `guard_cmp` drives a loop-exiting `br_if` in a block `guard_bb` directly
            // in `lid` that dominates `latch`, and extract the exact `stay_cond` under which
            // execution stays inside `lid`.
            const guard_bb = func.instConst(guard_cmp).block;
            if (cfg.block_loop[guard_bb.index()] != lid) continue;
            if (!cfg.dominates(guard_bb, latch)) continue;
            const guard_tid = func.blockConst(guard_bb).terminator() orelse continue;
            const guard_term = func.instConst(guard_tid);
            if (guard_term.op != .br_if or guard_term.data.br_if.cond != guard_cmp) continue;
            const guard_br = func.getBrIf(guard_term.data.br_if.payload);
            const then_in = isBlockInLoop(cfg, guard_br.then_bb, lid);
            const else_in = isBlockInLoop(cfg, guard_br.else_bb, lid);
            if (then_in == else_in) continue; // Both arms stay (inner branch) or both exit.

            // Normalize to `val <stay_cond> limit_c` for staying inside `lid`.
            var stay_cond = if (limit_is_b) guard_cond else guard_cond.swap();
            if (!then_in) stay_cond = stay_cond.invert();
            switch (stay_cond) {
                .ult, .ule, .eq, .ne => {},
                else => continue, // Reject lower-bounding `.ugt`/`.uge` which can wrap around maxInt!
            }

            // Strict no-overflow proof in unsigned `iv_ty` arithmetic:
            // `(limit_c + step_c + 1) * scale <= max_val`, `init_c <= limit_c`, and for
            // `stay_cond == .ne` exact divisibility + strict `init_c < limit_c` when post-inc
            // so iteration 0 cannot overshoot `limit_c` and wrap around 2^W.
            if (init_c > limit_c) continue;
            if (stay_cond == .ne) {
                if (guard_uses_next and init_c == limit_c) continue;
                if ((limit_c - init_c) % step_c != 0) continue;
            }
            const bound1 = std.math.add(u64, limit_c, step_c) catch continue;
            const bound2 = std.math.add(u64, bound1, 1) catch continue;
            const max_scaled = std.math.mul(u64, bound2, scale) catch continue;
            if (max_scaled > max_val) continue;

            const init_scaled = init_c * scale;
            const step_scaled = step_c * scale;
            const limit_scaled = limit_c * scale;

            // Emit scaled constants into `preheader` before its terminator so they strictly
            // dominate the entire loop.
            const c_init_s = try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, init_scaled);
            const c_step_s = try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, step_scaled);
            const c_lim_s = try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, limit_scaled);

            // Update preheader edge arg, `iv_next` step, and `guard_cmp` limit in place.
            func.extra.items[pre_args_range.start + pidx] = @backingInt(c_init_s);
            if (step_is_b) {
                func.instPtr(iv_next).data.bin.b = c_step_s;
            } else {
                func.instPtr(iv_next).data.bin.a = c_step_s;
            }
            if (limit_is_b) {
                func.instPtr(guard_cmp).data.icmp.b = c_lim_s;
            } else {
                func.instPtr(guard_cmp).data.icmp.a = c_lim_s;
            }

            // Rewrite every use of every `scale_inst` to `iv` directly and delete the dead
            // `scale_inst`s from their blocks.
            const repl = try gpa.alloc(InstId, func.insts.items.len);
            defer gpa.free(repl);
            @memset(repl, .none);
            for (scale_insts.items) |si| {
                repl[si.index()] = iv;
            }
            for (func.blocks.items) |*blk| {
                for (blk.insts.items) |iid| {
                    simplify_cfg.rewriteOperands(func, iid, repl);
                }
                var write_i: usize = 0;
                for (blk.insts.items) |iid| {
                    if (repl[iid.index()] != .none) continue;
                    blk.insts.items[write_i] = iid;
                    write_i += 1;
                }
                blk.insts.items.len = write_i;
            }

            total_reduced += 1;
        }
    }

    return total_reduced;
}

/// Returns `true` iff `inst` is a hard barrier across which `eliminateDeadSameLocLoads`
/// must not assume a pointer stays mapped/readable or side-effect ordering is unaffected.
/// Reuses `isLocalLoadSinkBarrier`'s strict allowlist while additionally allowing
/// non-volatile, non-atomic `.store` instructions.
fn isDeadLoadBarrier(inst: *const Inst) bool {
    if (inst.op == .store) return inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic;
    return isLocalLoadSinkBarrier(inst);
}

/// Eliminates dead (`use_count == 0`) non-volatile, non-atomic `.load` instructions that are
/// provably non-trapping because the exact same `(ptr, off)` with width `>= load_bytes` is:
/// - (A) post-dominated in the same block (with zero intervening calls/traps/volatiles/atomics)
///   by a non-volatile, non-atomic `.load` or `.store`, OR
/// - (B) dominated along a call-free, barrier-free single-predecessor chain in the dominator
///   tree by an earlier non-volatile, non-atomic `.load` or `.store`.
///
/// Why: HashMap/struct updates frequently leave dead metadata loads right before overwriting
/// the same slot (e.g. `movzx edx, [rsi+rax]; mov [rsi+rax], r8b`). Checking zero intervening
/// calls/barriers preserves exact trapping semantics even across `munmap`/`mprotect`.
pub fn eliminateDeadSameLocLoads(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.rpo.len == 0 or func.insts.items.len == 0) return 0;

    var aa = try AliasCtx.compute(gpa, func, cfg);
    defer aa.deinit(gpa);

    const num_insts = func.insts.items.len;
    const use_counts = try gpa.alloc(u32, num_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);

    const CountCtx = struct {
        counts: []u32,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id != .none and id.index() < self.counts.len) self.counts[id.index()] +|= 1;
        }
    };
    var count_ctx: CountCtx = .{ .counts = use_counts };
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &count_ctx, error{}, CountCtx.visit) catch unreachable;
        }
    }

    const AccessLoc = struct {
        ptr: InstId,
        off: i32,
        bytes: u64,
    };

    var removed_flag = try gpa.alloc(bool, num_insts);
    defer gpa.free(removed_flag);
    @memset(removed_flag, false);

    var total_removed: u32 = 0;

    // Pass A: Same-block post-dominating access at exact same location with `>= bytes`.
    for (cfg.rpo) |bid| {
        const insts = func.blockConst(bid).insts.items;
        if (insts.len < 2) continue;
        const n_non_term = insts.len - 1;
        var seen: std.ArrayListUnmanaged(AccessLoc) = .empty;
        defer seen.deinit(gpa);

        var i: usize = n_non_term;
        while (i > 0) {
            i -= 1;
            const iid = insts[i];
            const inst = func.instConst(iid);
            if (isDeadLoadBarrier(inst)) {
                seen.clearRetainingCapacity();
                continue;
            }
            if (inst.op == .store) {
                // Any intervening store to a different address could fault first if the dead
                // load was originally ordered before it, so reset `seen` before recording this store.
                seen.clearRetainingCapacity();
                const st = inst.data.store;
                const sz = func.instConst(st.val).ty.byteSize(func.target);
                if (sz > 0 and seen.items.len < 64) {
                    try seen.append(gpa, .{ .ptr = st.ptr, .off = st.off, .bytes = sz });
                }
            } else if (inst.op == .load) {
                const ld = inst.data.load;
                const sz = inst.ty.byteSize(func.target);
                if (sz == 0) continue;
                var covered = false;
                for (seen.items) |loc| {
                    if (loc.bytes >= sz and aa.sameExactLoc(ld.ptr, ld.off, loc.ptr, loc.off)) {
                        covered = true;
                        break;
                    }
                }
                if (covered and use_counts[iid.index()] == 0) {
                    removed_flag[iid.index()] = true;
                    total_removed += 1;
                } else if (seen.items.len < 64) {
                    try seen.append(gpa, .{ .ptr = ld.ptr, .off = ld.off, .bytes = sz });
                }
            }
        }
    }

    // Pass B: Dominating access along call-free, barrier-free single-predecessor domtree paths.
    if (!cfg.is_irreducible) {
        var dom_locs: std.ArrayListUnmanaged(AccessLoc) = .empty;
        defer dom_locs.deinit(gpa);
        const Frame = struct { bb: BlockId, next_child: usize, undo_mark: usize, saved_parent: ?[]AccessLoc = null };
        var stack: std.ArrayListUnmanaged(Frame) = .empty;
        defer {
            for (stack.items) |fr| {
                if (fr.saved_parent) |sv| gpa.free(sv);
            }
            stack.deinit(gpa);
        }

        const processDomBlock = struct {
            fn run(
                gpa_i: Allocator,
                f: *const Func,
                aa_i: *const AliasCtx,
                uc: []const u32,
                rem: []bool,
                locs: *std.ArrayListUnmanaged(AccessLoc),
                saved_parent: ?*?[]AccessLoc,
                parent_mark: usize,
                bid: BlockId,
                tot: *u32,
            ) Allocator.Error!void {
                const insts = f.blockConst(bid).insts.items;
                const n_non_term = if (insts.len > 0) insts.len - 1 else 0;
                for (insts[0..n_non_term]) |iid| {
                    if (rem[iid.index()]) continue;
                    const inst = f.instConst(iid);
                    if (isDeadLoadBarrier(inst)) {
                        // Snapshot ONLY the parent prefix `[0..parent_mark]` before the first
                        // clear so popping this frame never leaks this block's own pre-barrier
                        // accesses into a sibling subtree.
                        if (saved_parent) |sp| {
                            if (sp.* == null and parent_mark > 0) {
                                assert(locs.items.len >= parent_mark);
                                sp.* = try gpa_i.dupe(AccessLoc, locs.items[0..parent_mark]);
                            }
                        }
                        locs.clearRetainingCapacity();
                        continue;
                    }
                    if (inst.op == .store) {
                        const st = inst.data.store;
                        const sz = f.instConst(st.val).ty.byteSize(f.target);
                        if (sz > 0 and locs.items.len < 64) {
                            try locs.append(gpa_i, .{ .ptr = st.ptr, .off = st.off, .bytes = sz });
                        }
                    } else if (inst.op == .load) {
                        const ld = inst.data.load;
                        const sz = inst.ty.byteSize(f.target);
                        if (sz == 0) continue;
                        var covered = false;
                        for (locs.items) |loc| {
                            if (loc.bytes >= sz and aa_i.sameExactLoc(ld.ptr, ld.off, loc.ptr, loc.off)) {
                                covered = true;
                                break;
                            }
                        }
                        if (covered and uc[iid.index()] == 0) {
                            rem[iid.index()] = true;
                            tot.* += 1;
                        } else if (locs.items.len < 64) {
                            try locs.append(gpa_i, .{ .ptr = ld.ptr, .off = ld.off, .bytes = sz });
                        }
                    }
                }
            }
        }.run;

        const root = BlockId.fromIndex(0);
        try processDomBlock(gpa, func, &aa, use_counts, removed_flag, &dom_locs, null, 0, root, &total_removed);
        try stack.append(gpa, .{ .bb = root, .next_child = 0, .undo_mark = 0 });

        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const children = cfg.domChildren(top.bb);
            if (top.next_child < children.len) {
                const child = children[top.next_child];
                top.next_child += 1;
                const preds = cfg.preds(child);
                const can_inherit = preds.len == 1 and preds[0] == top.bb;
                const mark = dom_locs.items.len;
                var saved: ?[]AccessLoc = null;
                if (!can_inherit) {
                    if (mark > 0) {
                        saved = try gpa.dupe(AccessLoc, dom_locs.items);
                        dom_locs.clearRetainingCapacity();
                    }
                }
                errdefer if (saved) |sv| gpa.free(sv);
                try processDomBlock(gpa, func, &aa, use_counts, removed_flag, &dom_locs, &saved, mark, child, &total_removed);
                try stack.append(gpa, .{ .bb = child, .next_child = 0, .undo_mark = mark, .saved_parent = saved });
            } else {
                const popped = stack.pop().?;
                if (popped.saved_parent) |sv| {
                    dom_locs.clearRetainingCapacity();
                    try dom_locs.appendSlice(gpa, sv);
                    gpa.free(sv);
                } else if (dom_locs.items.len > popped.undo_mark) {
                    dom_locs.items.len = popped.undo_mark;
                }
            }
        }
    }

    if (total_removed > 0) {
        for (cfg.rpo) |bid| {
            const blk = func.blockPtr(bid);
            var write_i: usize = 0;
            for (blk.insts.items) |iid| {
                if (removed_flag[iid.index()]) {
                    func.instPtr(iid).block = .none;
                } else {
                    blk.insts.items[write_i] = iid;
                    write_i += 1;
                }
            }
            blk.insts.items.len = write_i;
        }
    }

    return total_removed;
}

/// Cross-block sinking of non-volatile, non-atomic `.load` instructions from a branching
/// block `B` into a single-predecessor successor `S` when ALL uses of the load are dominated
/// by `S` (and never in `B` or unreachable blocks), with zero memory/trap barriers between
/// the load and `B`'s terminator, and without sinking into a deeper or sibling loop.
///
/// Why: Struct fields like `map.allocator` in `std.AutoHashMap.put` (or cold error-context
/// fields in PostgreSQL) are often loaded in the hot loop body before `if (unlikely_cond)`
/// even though they are only consumed inside the cold successor arm.
pub fn sinkColdLoads(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.rpo.len <= 1 or cfg.is_irreducible) return 0;

    const num_insts = func.insts.items.len;
    const num_blocks = func.blocks.items.len;
    if (num_insts == 0) return 0;

    const reachable = try gpa.alloc(bool, num_blocks);
    defer gpa.free(reachable);
    @memset(reachable, false);
    for (cfg.rpo) |bid| reachable[bid.index()] = true;

    // Build CSR list of user instructions per operand across ALL blocks (including unreachable
    // blocks so `verify.verify` never sees a dominance violation on a dead edge).
    const use_counts = try gpa.alloc(u32, num_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);
    const CountCtx = struct {
        counts: []u32,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id != .none and id.index() < self.counts.len) self.counts[id.index()] +|= 1;
        }
    };
    var count_ctx: CountCtx = .{ .counts = use_counts };
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &count_ctx, error{}, CountCtx.visit) catch unreachable;
        }
    }

    const use_off = try gpa.alloc(u32, num_insts + 1);
    defer gpa.free(use_off);
    use_off[0] = 0;
    for (0..num_insts) |ii| use_off[ii + 1] = use_off[ii] + use_counts[ii];
    const use_buf = try gpa.alloc(InstId, use_off[num_insts]);
    defer gpa.free(use_buf);
    @memset(use_counts, 0);
    const FillCtx = struct {
        off: []const u32,
        counts: []u32,
        buf: []InstId,
        user: InstId = .none,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id == .none or id.index() >= self.counts.len) return;
            const pos = self.off[id.index()] + self.counts[id.index()];
            self.buf[pos] = self.user;
            self.counts[id.index()] += 1;
        }
    };
    var fill_ctx: FillCtx = .{ .off = use_off, .counts = use_counts, .buf = use_buf };
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            fill_ctx.user = iid;
            func.forEachOperand(func.instConst(iid), &fill_ctx, error{}, FillCtx.visit) catch unreachable;
        }
    }

    var total_sunk: u32 = 0;
    var ri: usize = cfg.rpo.len;
    while (ri > 0) {
        ri -= 1;
        const bid = cfg.rpo[ri];
        const blk = func.blockConst(bid);
        if (blk.insts.items.len < 2) continue;
        const tid = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(tid);
        if (term.op != .br_if) continue;
        const br = func.getBrIf(term.data.br_if.payload);
        if (br.then_bb == br.else_bb) continue;

        const b_loop = cfg.block_loop[bid.index()];
        var cands: [2]BlockId = .{ .none, .none };
        var n_cands: usize = 0;
        for ([_]BlockId{ br.then_bb, br.else_bb }) |s| {
            if (s == bid or !reachable[s.index()]) continue;
            if (cfg.preds(s).len != 1 or cfg.preds(s)[0] != bid) continue;
            if (!isSameOrAncestorLoop(cfg, cfg.block_loop[s.index()], b_loop)) continue;
            cands[n_cands] = s;
            n_cands += 1;
        }
        if (n_cands == 0) continue;

        // Scan backwards from the terminator, stopping at the first memory/trap/sync barrier.
        const n_non_term = blk.insts.items.len - 1;
        var i: usize = n_non_term;
        while (i > 0) {
            i -= 1;
            const iid = func.blockConst(bid).insts.items[i];
            const inst = func.instConst(iid);
            if (isLocalLoadSinkBarrier(inst)) break;
            if (inst.op != .load) continue;
            if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) continue;
            const uses = use_buf[use_off[iid.index()]..use_off[iid.index() + 1]];
            if (uses.len == 0) continue;

            var target: BlockId = .none;
            for (cands[0..n_cands]) |s| {
                var all_in_s = true;
                for (uses) |u| {
                    const u_bb = func.instConst(u).block;
                    if (u_bb == .none or u_bb == bid or !reachable[u_bb.index()] or !cfg.dominates(s, u_bb)) {
                        all_in_s = false;
                        break;
                    }
                }
                if (all_in_s) {
                    target = s;
                    break;
                }
            }
            if (target == .none) continue;

            _ = func.blockPtr(bid).insts.orderedRemove(i);
            try func.blockPtr(target).insts.insert(gpa, 0, iid);
            func.instPtr(iid).block = target;
            total_sunk += 1;
        }
    }

    return total_sunk;
}

/// Replaces loop-carried induction-variable multiplications `mul(iv, const_c)` directly
/// inside a loop `L` with strength-reduced wrapping induction variables:
///   `(init + k * step) *% C == (init *% C) +% k *% (step *% C)  (mod 2^W)`
///
/// Unlike `strengthReduceScaledIvs`, this requires NO overflow proof and works even when
/// `iv` has multiple uses (e.g. `k = i *% 2654435761 ^ mix`, `val = i *% 13 +% round`),
/// and works on outer loops containing inner sub-loops (only reducing `mul`s directly in `L`).
/// Strictly capped at `MAX_SR_PER_LOOP = 3` new params per loop to avoid register pressure.
pub fn strengthReduceMulIvs(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.loops.len == 0 or cfg.is_irreducible) return 0;

    const MAX_SR_PER_LOOP: usize = 3;
    const MAX_HDR_PARAMS: usize = 10;

    const reachable = try gpa.alloc(bool, func.blocks.items.len);
    defer gpa.free(reachable);
    @memset(reachable, false);
    for (cfg.rpo) |bid| reachable[bid.index()] = true;

    const extractEdgeArgs = struct {
        fn get(f: *const Func, tid: InstId, target: BlockId) ?ir.ExtraRange {
            const t = f.instConst(tid);
            return switch (t.op) {
                .jmp => if (t.data.jmp.target == target) t.data.jmp.args else null,
                .br_if => blk: {
                    const br = f.getBrIf(t.data.br_if.payload);
                    if (br.then_bb == target and br.else_bb == target) break :blk null;
                    if (br.then_bb == target) break :blk br.then_args;
                    if (br.else_bb == target) break :blk br.else_args;
                    break :blk null;
                },
                else => null,
            };
        }
    }.get;

    const setEdgeArgs = struct {
        fn set(gpa_i: Allocator, f: *Func, tid: InstId, target: BlockId, old_range: ir.ExtraRange, extra_arg: InstId) Allocator.Error!void {
            const new_start: u32 = @intCast(f.extra.items.len);
            try f.extra.ensureUnusedCapacity(gpa_i, old_range.len + 1);
            for (0..old_range.len) |k| {
                f.extra.appendAssumeCapacity(f.extra.items[old_range.start + k]);
            }
            f.extra.appendAssumeCapacity(@backingInt(extra_arg));
            const new_range: ir.ExtraRange = .{ .start = new_start, .len = old_range.len + 1 };
            const t = f.instPtr(tid);
            switch (t.op) {
                .jmp => t.data.jmp.args = new_range,
                .br_if => {
                    const payload = t.data.br_if.payload;
                    const then_bb: BlockId = @fromBackingInt(f.extra.items[payload]);
                    if (then_bb == target) {
                        f.extra.items[payload + 1] = new_range.start;
                        f.extra.items[payload + 2] = new_range.len;
                    } else {
                        f.extra.items[payload + 4] = new_range.start;
                        f.extra.items[payload + 5] = new_range.len;
                    }
                },
                else => unreachable,
            }
        }
    }.set;

    var total_reduced: u32 = 0;

    for (cfg.loops, 0..) |lp, li| {
        const lid = LoopId.fromIndex(@intCast(li));
        const header = lp.header;
        if (header.index() == 0) continue;
        if (func.blockConst(header).params.items.len >= MAX_HDR_PARAMS) continue;

        // Refuse to add loop-carried params to loops containing calls: calls clobber all
        // caller-saved registers, so extra IVSR params compete for the scarce callee-saved pool
        // and can spill the loop counter itself (e.g. `AutoHashMap.put`'s cold `grow` call).
        var loop_has_call = false;
        for (cfg.rpo) |bid| {
            if (!isBlockInLoop(cfg, bid, lid)) continue;
            for (func.blockConst(bid).insts.items) |iid| {
                const op = func.instConst(iid).op;
                if (op == .call or op == .call_indirect) {
                    loop_has_call = true;
                    break;
                }
            }
            if (loop_has_call) break;
        }
        if (loop_has_call) continue;

        // Refuse to add block params if ANY unreachable block targets `header` (would break verify).
        var has_unreach_pred = false;
        for (func.blocks.items, 0..) |*blk, bi| {
            if (reachable[bi]) continue;
            const tid = blk.terminator() orelse continue;
            const t = func.instConst(tid);
            switch (t.op) {
                .jmp => if (t.data.jmp.target == header) {
                    has_unreach_pred = true;
                },
                .br_if => {
                    const br = func.getBrIf(t.data.br_if.payload);
                    if (br.then_bb == header or br.else_bb == header) has_unreach_pred = true;
                },
                .br_table => {
                    const bt = func.getBrTable(t.data.br_table.payload);
                    if (bt.default_bb == header) has_unreach_pred = true;
                    for (0..bt.case_count) |ci| {
                        if (bt.caseAt(func, @intCast(ci)).target == header) {
                            has_unreach_pred = true;
                            break;
                        }
                    }
                },
                else => {},
            }
            if (has_unreach_pred) break;
        }
        if (has_unreach_pred) continue;

        // Require exactly 1 outside predecessor (`preheader`) dominating `header` and 1 latch.
        var preheader: BlockId = .none;
        var latch: BlockId = .none;
        var outside_cnt: usize = 0;
        var inside_cnt: usize = 0;
        for (cfg.preds(header)) |p| {
            if (isBlockInLoop(cfg, p, lid)) {
                latch = p;
                inside_cnt += 1;
            } else {
                preheader = p;
                outside_cnt += 1;
            }
        }
        if (outside_cnt != 1 or inside_cnt != 1) continue;
        if (!cfg.dominates(preheader, header)) continue;

        const pre_tid = func.blockConst(preheader).terminator() orelse continue;
        const latch_tid = func.blockConst(latch).terminator() orelse continue;
        if (extractEdgeArgs(func, pre_tid, header) == null) continue;
        if (extractEdgeArgs(func, latch_tid, header) == null) continue;

        const orig_param_count = func.blockConst(header).params.items.len;
        var added_in_loop: usize = 0;

        for (0..orig_param_count) |pidx| {
            if (added_in_loop >= MAX_SR_PER_LOOP) break;
            if (func.blockConst(header).params.items.len >= MAX_HDR_PARAMS) break;
            const iv = func.blockConst(header).params.items[pidx];
            const iv_ty = func.instConst(iv).ty;
            if (iv_ty != .i64 and iv_ty != .i32) continue;
            const mask: u64 = if (iv_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);

            const pre_args_r = extractEdgeArgs(func, pre_tid, header) orelse break;
            const latch_args_r = extractEdgeArgs(func, latch_tid, header) orelse break;
            if (pre_args_r.len != func.blockConst(header).params.items.len or
                latch_args_r.len != func.blockConst(header).params.items.len) break;

            const init_arg = func.extra.items[pre_args_r.start + pidx];
            const init_inst = func.instConst(@fromBackingInt(init_arg));
            if (init_inst.op != .iconst) continue;
            const init_c = init_inst.data.imm64 & mask;

            const iv_next_id: InstId = @fromBackingInt(func.extra.items[latch_args_r.start + pidx]);
            const next_inst = func.instConst(iv_next_id);
            if (next_inst.op != .add or next_inst.ty != iv_ty) continue;
            if (!isBlockInLoop(cfg, next_inst.block, lid)) continue;
            const step_is_b = next_inst.data.bin.a == iv;
            const step_is_a = next_inst.data.bin.b == iv;
            if (!step_is_b and !step_is_a) continue;
            const step_id = if (step_is_b) next_inst.data.bin.b else next_inst.data.bin.a;
            const step_inst = func.instConst(step_id);
            if (step_inst.op != .iconst) continue;
            const step_c = step_inst.data.imm64 & mask;
            if (step_c == 0) continue;

            // Collect unique non-power-of-two `mul(iv, const_c)` ops directly inside `lid`.
            const Cand = struct { mul_id: InstId, mul_c: u64 };
            var cands: [MAX_SR_PER_LOOP]Cand = undefined;
            var n_cands: usize = 0;

            for (cfg.rpo) |bid| {
                if (cfg.block_loop[bid.index()] != lid) continue;
                for (func.blockConst(bid).insts.items) |iid| {
                    const inst = func.instConst(iid);
                    if (inst.op != .mul or inst.ty != iv_ty) continue;
                    const c_id = if (inst.data.bin.a == iv)
                        inst.data.bin.b
                    else if (inst.data.bin.b == iv)
                        inst.data.bin.a
                    else
                        continue;
                    const ci = func.instConst(c_id);
                    if (ci.op != .iconst) continue;
                    const mc = ci.data.imm64 & mask;
                    if (mc == 0 or mc == 1 or std.math.isPowerOfTwo(mc)) continue;
                    var dup = false;
                    for (cands[0..n_cands]) |prev| {
                        if (prev.mul_c == mc) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    if (added_in_loop + n_cands >= MAX_SR_PER_LOOP) break;
                    if (func.blockConst(header).params.items.len + n_cands >= MAX_HDR_PARAMS) break;
                    cands[n_cands] = .{ .mul_id = iid, .mul_c = mc };
                    n_cands += 1;
                }
            }

            for (cands[0..n_cands]) |cand| {
                const init_sr = (init_c *% cand.mul_c) & mask;
                const step_sr = (step_c *% cand.mul_c) & mask;

                const c_init_sr = try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, init_sr);
                // Place `c_step_sr` in `preheader` so large 64-bit step constants materialize
                // once before the loop instead of `movabs` on every backedge iteration.
                const c_step_sr = try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, step_sr);
                const sr_iv = try func.addBlockParam(gpa, header, iv_ty);

                const latch_blk = func.blockPtr(latch);
                const latch_term_idx = latch_blk.insts.items.len - 1;
                const sr_next = try func.appendInst(gpa, latch, .add, iv_ty, .{ .bin = .{ .a = sr_iv, .b = c_step_sr } });
                // Move `sr_next` immediately before `latch_tid` (which `appendInst` placed after).
                _ = func.blockPtr(latch).insts.pop();
                try func.blockPtr(latch).insts.insert(gpa, latch_term_idx, sr_next);

                const cur_pre_r = extractEdgeArgs(func, pre_tid, header).?;
                try setEdgeArgs(gpa, func, pre_tid, header, cur_pre_r, c_init_sr);
                const cur_latch_r = extractEdgeArgs(func, latch_tid, header).?;
                try setEdgeArgs(gpa, func, latch_tid, header, cur_latch_r, sr_next);

                // Replace ALL matching `mul(iv, cand.mul_c)` directly in `lid` with `sr_iv`
                // and delete them from their blocks in one pass.
                var dup_muls: std.ArrayListUnmanaged(InstId) = .empty;
                defer dup_muls.deinit(gpa);
                for (cfg.rpo) |bid| {
                    if (cfg.block_loop[bid.index()] != lid) continue;
                    for (func.blockConst(bid).insts.items) |iid| {
                        const inst = func.instConst(iid);
                        if (inst.op != .mul or inst.ty != iv_ty) continue;
                        const c_id = if (inst.data.bin.a == iv)
                            inst.data.bin.b
                        else if (inst.data.bin.b == iv)
                            inst.data.bin.a
                        else
                            continue;
                        const ci = func.instConst(c_id);
                        if (ci.op != .iconst) continue;
                        if ((ci.data.imm64 & mask) != cand.mul_c) continue;
                        try dup_muls.append(gpa, iid);
                    }
                }
                const repl = try gpa.alloc(InstId, func.insts.items.len);
                defer gpa.free(repl);
                @memset(repl, .none);
                for (dup_muls.items) |mid| {
                    repl[mid.index()] = sr_iv;
                }
                for (func.blocks.items) |*blk| {
                    for (blk.insts.items) |iid| {
                        simplify_cfg.rewriteOperands(func, iid, repl);
                    }
                }
                for (dup_muls.items) |mid| {
                    const mblk = func.blockPtr(func.instConst(mid).block);
                    for (mblk.insts.items, 0..) |mi, k| {
                        if (mi == mid) {
                            _ = mblk.insts.orderedRemove(k);
                            func.instPtr(mid).block = .none;
                            break;
                        }
                    }
                }

                added_in_loop += 1;
                total_reduced += 1;
            }
        }
    }

    return total_reduced;
}
