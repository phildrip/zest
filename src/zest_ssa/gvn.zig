//! Target-independent Dominator-Tree GVN, Constant Folding, Algebraic
//! InstCombine, Strength Reduction, Rotate Recognition, and Pure DCE.
//!
//! Zero target-arch coupling: operates purely on `ir.Func` and `cfg.Cfg`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const simplify_cfg = @import("simplify_cfg.zig");
const licm = @import("licm.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const Opcode = ir.Opcode;
const ICmpCond = ir.ICmpCond;
const Cfg = cfg_mod.Cfg;

pub const Stats = struct {
    consts_folded: u32 = 0,
    insts_simplified: u32 = 0,
    gvn_hits: u32 = 0,
    dce_removed: u32 = 0,

    pub fn changedAny(self: Stats) bool {
        return self.consts_folded > 0 or
            self.insts_simplified > 0 or
            self.gvn_hits > 0 or
            self.dce_removed > 0;
    }
};

const GvnKey = struct {
    op: Opcode,
    ty: ScalarType,
    extra: u16 = 0,
    a: u64 = 0,
    b: u64 = 0,
    c: u32 = 0,
};

fn isCommutative(op: Opcode) bool {
    return switch (op) {
        .add, .mul, .mul_hi_u, .mul_hi_s, .bit_and, .bit_or, .bit_xor, .fadd, .fmul, .fmin, .fmax => true,
        else => false,
    };
}

fn isPureForGvn(op: Opcode) bool {
    return switch (op) {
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
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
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
        .f16_to_f32,
        .gpu_pack_f16x2,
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
        .float_to_int_s,
        .float_to_int_u,
        .float_cast,
        .ptr_add,
        .ptr_to_int,
        .int_to_ptr,
        .gpu_builtin,
        .gpu_push_const,
        .gpu_shared_ptr,
        => true,
        else => false,
    };
}

fn isPureForDce(op: Opcode) bool {
    return isPureForGvn(op) or op == .undef;
}

fn typeMask(ty: ScalarType, target: ir.TargetConfig) ?u64 {
    const bits = ty.bitSize(target);
    if (bits == 0 or bits > 64) return null;
    return if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
}

fn signExtend(u: u64, bits: u16) i64 {
    if (bits >= 64) return @bitCast(u);
    const shift: u6 = @intCast(64 - bits);
    const s: i64 = @bitCast(u << shift);
    return s >> shift;
}

fn makeGvnKey(inst: *const Inst) ?GvnKey {
    if (!isPureForGvn(inst.op)) return null;
    return switch (inst.op) {
        .iconst, .fconst => .{ .op = inst.op, .ty = inst.ty, .a = inst.data.imm64 },
        .vzero => .{ .op = .vzero, .ty = inst.ty },
        .vsplat => .{
            .op = .vsplat,
            .ty = inst.ty,
            .extra = @backingInt(inst.data.vsplat.elem),
            .a = inst.data.vsplat.a.index(),
        },
        .vbin => blk: {
            var a = inst.data.vbin.a.index();
            var b = inst.data.vbin.b.index();
            const is_comm = switch (inst.data.vbin.op) {
                .add, .mul, .bit_and, .bit_or, .bit_xor, .smin, .smax, .umin, .umax => true,
                .sub => false,
            };
            if (is_comm and a > b) std.mem.swap(u32, &a, &b);
            break :blk .{
                .op = .vbin,
                .ty = inst.ty,
                .extra = (@as(u16, @backingInt(inst.data.vbin.op)) << 8) | @backingInt(inst.data.vbin.elem),
                .a = a,
                .b = b,
            };
        },
        .vreduce => .{
            .op = .vreduce,
            .ty = inst.ty,
            .extra = (@as(u16, @backingInt(inst.data.vred.op)) << 8) | @backingInt(inst.data.vred.elem),
            .a = inst.data.vred.a.index(),
        },
        .vextract => .{
            .op = .vextract,
            .ty = inst.ty,
            .extra = (@as(u16, inst.data.vextract.lane) << 8) | @backingInt(inst.data.vextract.elem),
            .a = inst.data.vextract.a.index(),
        },
        .vinsert => .{
            .op = .vinsert,
            .ty = inst.ty,
            .extra = (@as(u16, inst.data.vinsert.lane) << 8) | @backingInt(inst.data.vinsert.elem),
            .a = inst.data.vinsert.vec.index(),
            .b = inst.data.vinsert.val.index(),
        },
        .vfma => .{
            .op = .vfma,
            .ty = inst.ty,
            .extra = @backingInt(inst.data.vfma.elem),
            .a = inst.data.vfma.a.index(),
            .b = inst.data.vfma.b.index(),
            .c = inst.data.vfma.c.index(),
        },
        .vcmp => .{
            .op = .vcmp,
            .ty = inst.ty,
            .extra = (@as(u16, inst.data.vcmp.cond) << 8) | (@as(u16, @intFromBool(inst.data.vcmp.is_float)) << 7) | @backingInt(inst.data.vcmp.elem),
            .a = inst.data.vcmp.a.index(),
            .b = inst.data.vcmp.b.index(),
        },
        .vselect => .{
            .op = .vselect,
            .ty = inst.ty,
            .extra = @backingInt(inst.data.vselect.elem),
            .a = inst.data.vselect.mask.index(),
            .b = inst.data.vselect.t.index(),
            .c = inst.data.vselect.f.index(),
        },
        .vmovemask => .{
            .op = .vmovemask,
            .ty = inst.ty,
            .a = inst.data.un.a.index(),
        },
        .vshufb => .{
            .op = .vshufb,
            .ty = inst.ty,
            .a = inst.data.bin.a.index(),
            .b = inst.data.bin.b.index(),
        },
        .vshift_imm => .{
            .op = .vshift_imm,
            .ty = inst.ty,
            .extra = (@as(u16, @backingInt(inst.data.vshift_imm.op)) << 12) | (@as(u16, @backingInt(inst.data.vshift_imm.elem)) << 8) | inst.data.vshift_imm.amt,
            .a = inst.data.vshift_imm.a.index(),
        },
        .stack_addr => .{
            .op = .stack_addr,
            .ty = inst.ty,
            .a = inst.data.slot_off.slot.index(),
            .b = inst.data.slot_off.off,
        },
        .sym_addr => .{
            .op = .sym_addr,
            .ty = inst.ty,
            .extra = (@as(u16, @backingInt(inst.data.sym.kind)) << 1) | @intFromBool(inst.data.sym.is_extern),
            .a = inst.data.sym.id,
        },
        .arg_addr, .call_arg_addr => .{
            .op = inst.op,
            .ty = inst.ty,
            .a = inst.data.param_index,
        },
        .ret_addr => .{
            .op = .ret_addr,
            .ty = inst.ty,
        },
        .gpu_builtin => .{
            .op = .gpu_builtin,
            .ty = inst.ty,
            .a = @backingInt(inst.data.gpu_builtin),
        },
        .gpu_push_const => .{
            .op = .gpu_push_const,
            .ty = inst.ty,
            .a = inst.data.gpu_push_const,
        },
        .gpu_shared_ptr => .{
            .op = .gpu_shared_ptr,
            .ty = inst.ty,
            .a = inst.data.slot_off.slot.index(),
            .b = inst.data.slot_off.off,
        },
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
        => .{ .op = inst.op, .ty = inst.ty, .a = inst.data.un.a.index() },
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
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fmin,
        .fmax,
        .gpu_pack_f16x2,
        .ptr_add,
        => blk: {
            var a = inst.data.bin.a.index();
            var b = inst.data.bin.b.index();
            if (isCommutative(inst.op) and a > b) std.mem.swap(u32, &a, &b);
            break :blk .{ .op = inst.op, .ty = inst.ty, .a = a, .b = b };
        },
        .icmp => blk: {
            var cond = inst.data.icmp.cond;
            var a = inst.data.icmp.a.index();
            var b = inst.data.icmp.b.index();
            if ((cond == .eq or cond == .ne) and a > b) {
                std.mem.swap(u32, &a, &b);
            } else if (a > b) {
                std.mem.swap(u32, &a, &b);
                cond = cond.swap();
            }
            break :blk .{ .op = .icmp, .ty = inst.ty, .extra = @backingInt(cond), .a = a, .b = b };
        },
        .fcmp => .{
            .op = .fcmp,
            .ty = inst.ty,
            .extra = @backingInt(inst.data.fcmp.cond),
            .a = inst.data.fcmp.a.index(),
            .b = inst.data.fcmp.b.index(),
        },
        .select => .{
            .op = .select,
            .ty = inst.ty,
            .a = inst.data.select.cond.index(),
            .b = inst.data.select.t.index(),
            .c = inst.data.select.f.index(),
        },
        .fma => .{
            .op = .fma,
            .ty = inst.ty,
            .a = inst.data.fma.a.index(),
            .b = inst.data.fma.b.index(),
            .c = inst.data.fma.c.index(),
        },
        else => null,
    };
}

/// Runs DomTree-scoped GVN, constant folding, algebraic InstCombine, strength
/// reduction, and pure DCE on `func`. Leaves `func` verifier-clean.
pub fn run(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!Stats {
    var stats: Stats = .{};
    if (func.blocks.items.len == 0 or func.insts.items.len == 0) return stats;

    // 0. Replace loop-carried/merge `ptr` block params that are always `ptr_add(inv_base, idx_param)`
    //    on every incoming edge with a single `ptr_add(inv_base, idx_param)` inside the block.
    //    Frees a loop register and lets ISel fold `load [ptr_add(base, idx)]` into SIB addressing!
    try eliminateDerivedPtrParams(gpa, func, cfg, &stats);

    // 0b. Eliminate 2-step pipelined derived-IV pairs `(p0, p1)` on single-latch loop headers
    //     (e.g. rotated `while (i + K <= len)` where `p1 == p0 +% K` on every entry edge,
    //     `p0_back == p1`, and `p1_back == p1 +% K`). Breaks the 2-register backedge swap cycle!
    try eliminatePipelinedDerivedIvParams(gpa, func, cfg, &stats);

    const orig_num_insts = func.insts.items.len;

    var replace: std.ArrayListUnmanaged(InstId) = .empty;
    defer replace.deinit(gpa);
    try replace.appendNTimes(gpa, .none, orig_num_insts);

    var removed: std.ArrayListUnmanaged(bool) = .empty;
    defer removed.deinit(gpa);
    try removed.appendNTimes(gpa, false, orig_num_insts);

    var subsumed_loads: std.ArrayListUnmanaged(bool) = .empty;
    defer subsumed_loads.deinit(gpa);
    try subsumed_loads.appendNTimes(gpa, false, orig_num_insts);

    var gvn_map: std.AutoHashMapUnmanaged(GvnKey, InstId) = .empty;
    defer gvn_map.deinit(gpa);

    var undo_log: std.ArrayListUnmanaged(GvnKey) = .empty;
    defer undo_log.deinit(gpa);

    // Fresh constants synthesized by strength reductions (`mul -> shl`, `rem -> and`)
    // are collected here and prepended to `bb0.insts` so they dominate the whole function.
    var hoisted_consts: std.ArrayListUnmanaged(InstId) = .empty;
    defer hoisted_consts.deinit(gpa);
    var hoisted_const_map: std.AutoHashMapUnmanaged(GvnKey, InstId) = .empty;
    defer hoisted_const_map.deinit(gpa);

    var ctx: GvnCtx = .{
        .gpa = gpa,
        .func = func,
        .replace = &replace,
        .removed = &removed,
        .subsumed_loads = &subsumed_loads,
        .gvn_map = &gvn_map,
        .undo_log = &undo_log,
        .hoisted_consts = &hoisted_consts,
        .hoisted_const_map = &hoisted_const_map,
        .stats = &stats,
    };

    // Iterative Dominator-Tree preorder walk (push/pop scopes via `undo_log`).
    const Frame = struct {
        bb: BlockId,
        next_child: usize,
        undo_mark: usize,
    };
    var stack: std.ArrayListUnmanaged(Frame) = .empty;
    defer stack.deinit(gpa);

    const root = BlockId.fromIndex(0);
    const root_mark = undo_log.items.len;
    try ctx.processBlock(root);
    try stack.append(gpa, .{ .bb = root, .next_child = 0, .undo_mark = root_mark });

    while (stack.items.len > 0) {
        const top = &stack.items[stack.items.len - 1];
        const children = cfg.domChildren(top.bb);
        if (top.next_child < children.len) {
            const child = children[top.next_child];
            top.next_child += 1;
            const mark = undo_log.items.len;
            try ctx.processBlock(child);
            try stack.append(gpa, .{ .bb = child, .next_child = 0, .undo_mark = mark });
        } else {
            const popped = stack.pop().?;
            while (undo_log.items.len > popped.undo_mark) {
                const key = undo_log.pop().?;
                _ = gvn_map.remove(key);
            }
        }
    }

    // Prepend any synthesized dominating constants to `bb0.insts`.
    if (hoisted_consts.items.len > 0) {
        try func.blockPtr(root).insts.insertSlice(gpa, 0, hoisted_consts.items);
    }

    // Compress any replacement chains and rewrite ALL blocks (including loop backedges
    // and unreachable blocks so `verify.verify` sees zero stale InstIds!).
    for (replace.items, 0..) |r, idx| {
        if (r == .none) continue;
        var cur = r;
        while (cur.index() < replace.items.len and replace.items[cur.index()] != .none) {
            cur = replace.items[cur.index()];
        }
        replace.items[idx] = cur;
    }

    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            if (iid.index() < removed.items.len and removed.items[iid.index()]) continue;
            simplify_cfg.rewriteOperands(func, iid, replace.items);
        }
    }

    // Remove replaced instructions from reachable blocks.
    for (cfg.rpo) |bid| {
        const blk = func.blockPtr(bid);
        var write_i: usize = 0;
        for (blk.insts.items) |iid| {
            if (iid.index() < removed.items.len and removed.items[iid.index()]) {
                func.instPtr(iid).block = .none;
            } else {
                blk.insts.items[write_i] = iid;
                write_i += 1;
            }
        }
        blk.insts.items.len = write_i;
    }

    // Invert `br_if(bit_not(c), T, F)` -> `br_if(c, F, T)` so `bit_not` can be DCE'd!
    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);
        if (term.op == .br_if) {
            const cond_inst = func.instConst(term.data.br_if.cond);
            if (cond_inst.op == .bit_not and cond_inst.ty == .i1) {
                const payload = term.data.br_if.payload;
                // Swap (then_bb, then_start, then_len) <-> (else_bb, else_start, else_len)
                for (0..3) |k| {
                    std.mem.swap(u32, &func.extra.items[payload + k], &func.extra.items[payload + 3 + k]);
                }
                func.instPtr(term_id).data.br_if.cond = cond_inst.data.un.a;
                stats.insts_simplified += 1;
            }
        }
    }

    // Targeted cold-merge Load-PRE (e.g. `GetCurrentTransactionId`): hoists a reload in
    // merge block `M` into the cold predecessor when the hot predecessor already has the
    // exact same address live, replacing the merge load with a block param.
    try runColdMergeLoadPre(gpa, func, cfg, &stats);

    // Pure DCE across reachable blocks (counting uses across ALL blocks so unreachable
    // blocks stay verifier-valid!).
    try runPureDce(gpa, func, cfg, subsumed_loads.items, &stats);

    return stats;
}

/// Folds non-volatile, non-atomic scalar integer loads from constant byte offsets inside
/// immutable `.uav` byte arrays (e.g. string literals after early-exit loop unrolling)
/// directly into `iconst` instructions.
///
/// Why: `lower_air.tryFoldImmutableConstLoad` runs before loop unrolling, so `lit[i]` in
/// `eqIgnoreCaseLower` stays a `.rodata` load during initial lowering. Once
/// `licm.unrollCountedLoops` + `gvn.run` expose constant offsets `0, 1, ..., len-1`, this
/// pure target-independent folder converts every literal byte load into an immediate,
/// letting x86_64 ISel emit `cmpb $'c', %al` with zero `.rodata` loads or literal base regs.
pub fn foldConstUavLoads(
    func: *Func,
    cfg: *const Cfg,
    uav_bytes: []const ?[]const u8,
) u32 {
    if (uav_bytes.len == 0) return 0;
    const endian = func.target.endian;
    var folded: u32 = 0;

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.op != .load) continue;
            if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) continue;
            if (inst.data.load.off < 0) continue;
            const load_ty = inst.ty;
            if (!load_ty.isInt() or load_ty == .i1 or load_ty == .i128) continue;
            const byte_size = load_ty.byteSize(func.target);
            if (byte_size == 0 or byte_size > 8) continue;

            // Chase `ptr_add(base, iconst)` chain up to 8 hops to reach `sym_addr(.uav)`.
            var cur = inst.data.load.ptr;
            var total_off: u64 = @intCast(inst.data.load.off);
            var matched_bytes: ?[]const u8 = null;
            var depth: u8 = 0;
            while (depth < 8) : (depth += 1) {
                const p = func.instConst(cur);
                switch (p.op) {
                    .ptr_add => {
                        const off_i = func.instConst(p.data.bin.b);
                        if (off_i.op != .iconst) break;
                        const delta_u: u64 = if (func.target.ptr_bits == 32) blk: {
                            const s: i32 = @bitCast(@as(u32, @truncate(off_i.data.imm64)));
                            if (s < 0) break;
                            break :blk @intCast(s);
                        } else blk: {
                            const s: i64 = @bitCast(off_i.data.imm64);
                            if (s < 0) break;
                            break :blk @intCast(s);
                        };
                        total_off = std.math.add(u64, total_off, delta_u) catch break;
                        cur = p.data.bin.a;
                    },
                    .sym_addr => {
                        if (p.data.sym.kind != .uav) break;
                        if (p.data.sym.id >= uav_bytes.len) break;
                        matched_bytes = uav_bytes[p.data.sym.id];
                        break;
                    },
                    else => break,
                }
            }
            const bytes = matched_bytes orelse continue;
            if (total_off > bytes.len or bytes.len - total_off < byte_size) continue;
            const off_usize: usize = @intCast(total_off);
            const imm: u64 = switch (byte_size) {
                1 => bytes[off_usize],
                2 => std.mem.readInt(u16, bytes[off_usize..][0..2], endian),
                4 => std.mem.readInt(u32, bytes[off_usize..][0..4], endian),
                8 => std.mem.readInt(u64, bytes[off_usize..][0..8], endian),
                else => continue,
            };
            const p = func.instPtr(iid);
            p.op = .iconst;
            p.data = .{ .imm64 = imm };
            folded += 1;
        }
    }
    return folded;
}

/// Canonical decomposed memory address for intra-block store-to-load forwarding and
/// contiguous multi-byte load coalescing (`bswap32(load32)`).
///
/// Represents `base + (idx << scale_shift) + off` (or `stack_slot[base_id] + (idx << scale_shift) + off`).
/// Distributing `shl(add/sub(idx, k), s)` over pointer-width (64-bit) wrapping arithmetic is
/// exact mod 2^64 (`((idx +% k) << s) == (idx << s) +% (k << s)`), allowing `w[i]` and
/// `w[(i + 2) - 2]` after loop unrolling to share identical `(base_id, idx_id, scale_shift, off)`.
const CanonAddr = struct {
    base_id: u32,
    is_slot: bool,
    idx_id: InstId = .none,
    scale_shift: u6 = 0,
    off: i64,
    /// When `has_range == true`, the access base lies within the proven non-negative,
    /// wrap-free byte interval `[range_min, range_max]` relative to `(is_slot, base_id)`.
    range_min: i64 = 0,
    range_max: i64 = 0,
    has_range: bool = false,

    fn sameRootBase(a: CanonAddr, b: CanonAddr) bool {
        return a.is_slot == b.is_slot and a.base_id == b.base_id;
    }

    fn sameBase(a: CanonAddr, b: CanonAddr) bool {
        return a.sameRootBase(b) and
            a.idx_id == b.idx_id and
            a.scale_shift == b.scale_shift;
    }

    fn eql(a: CanonAddr, b: CanonAddr) bool {
        return a.sameBase(b) and a.off == b.off;
    }

    /// Converts this address plus access width `size` into a wrap-free non-negative byte
    /// interval `[lo, hi)` bounded by `cap` (`maxNoWrapOffset`), or `null` if unproven.
    fn byteInterval(self: CanonAddr, size: i64, cap: i128) ?struct { lo: i128, hi: i128 } {
        if (size < 0) return null;
        if (self.idx_id == .none) {
            const lo: i128 = @as(i128, self.off);
            const hi: i128 = lo + @as(i128, size);
            if (lo < 0 or hi < lo or hi > cap) return null;
            return .{ .lo = lo, .hi = hi };
        }
        if (!self.has_range) return null;
        const lo: i128 = @as(i128, self.range_min);
        const hi: i128 = @as(i128, self.range_max) + @as(i128, size);
        if (lo < 0 or hi < lo or hi > cap) return null;
        return .{ .lo = lo, .hi = hi };
    }

    /// Returns true iff `[a.off, a.off + a_size)` and `[b.off, b.off + b_size)` are
    /// proven non-overlapping:
    /// - disjoint stack slots;
    /// - same `(base, idx, scale)` with non-overlapping constant byte offsets (checked at
    ///   target pointer width so 32-bit wraparound cannot produce false disjointness); or
    /// - same root base with wrap-free non-negative byte intervals (e.g. `base + field_off`
    ///   vs `base + arr_off + zext(idx) * elem_size`).
    fn isProvenDisjoint(a: CanonAddr, a_size: i64, b: CanonAddr, b_size: i64, is_ptr32: bool) bool {
        if (a.is_slot and b.is_slot and a.base_id != b.base_id) return true;
        if (a.sameRootBase(b)) {
            if (a.sameBase(b)) {
                const a_end = checkedPtrAdd(a.off, a_size, is_ptr32) orelse return false;
                const b_end = checkedPtrAdd(b.off, b_size, is_ptr32) orelse return false;
                if (a_end <= b.off or b_end <= a.off) return true;
            }
            const cap: i128 = @intCast(licm.maxNoWrapOffset(if (is_ptr32) 32 else 64));
            if (a.byteInterval(a_size, cap)) |ra| {
                if (b.byteInterval(b_size, cap)) |rb| {
                    return ra.hi <= rb.lo or rb.hi <= ra.lo;
                }
            }
        }
        return false;
    }
};

/// Sign-extends a pointer-width constant immediate to `i64` so 32-bit targets
/// (`ptr_bits == 32`) treat `0xffff_ffff` as `-1` rather than `+4294967295`.
inline fn signExtendPtrImm(imm: u64, is_ptr32: bool) i64 {
    return if (is_ptr32)
        @as(i64, @as(i32, @truncate(@as(i64, @bitCast(imm)))))
    else
        @bitCast(imm);
}

/// Checked signed addition at target pointer width (`i32` for 32-bit targets, `i64` for 64-bit).
inline fn checkedPtrAdd(a: i64, b: i64, is_ptr32: bool) ?i64 {
    if (is_ptr32) {
        const a32 = std.math.cast(i32, a) orelse return null;
        const b32 = std.math.cast(i32, b) orelse return null;
        return @as(i64, std.math.add(i32, a32, b32) catch return null);
    }
    return std.math.add(i64, a, b) catch return null;
}

/// Checked signed subtraction at target pointer width (`i32` for 32-bit targets, `i64` for 64-bit).
inline fn checkedPtrSub(a: i64, b: i64, is_ptr32: bool) ?i64 {
    if (is_ptr32) {
        const a32 = std.math.cast(i32, a) orelse return null;
        const b32 = std.math.cast(i32, b) orelse return null;
        return @as(i64, std.math.sub(i32, a32, b32) catch return null);
    }
    return std.math.sub(i64, a, b) catch return null;
}

/// Checked exact left shift at target pointer width (`i32` for 32-bit targets, `i64` for 64-bit).
inline fn checkedPtrShl(a: i64, sh: u6, is_ptr32: bool) ?i64 {
    if (is_ptr32) {
        const a32 = std.math.cast(i32, a) orelse return null;
        return @as(i64, std.math.shlExact(i32, a32, @intCast(sh)) catch return null);
    }
    return std.math.shlExact(i64, a, sh) catch return null;
}

/// Decomposes `(ptr, off)` into a canonical `CanonAddr` by peeling constant `ptr_add`
/// chains, `stack_addr` bases, and scaled pointer-width index offsets `shl(idx + k, s)`.
/// Enforces pointer-width signed overflow checks so 32-bit wraparound can never produce
/// false disjointness.
fn canonicalMemAddr(func: *const Func, ptr_in: InstId, off_in: i32) CanonAddr {
    const is_ptr32 = func.target.ptr_bits == 32;
    var cur = ptr_in;
    var off: i64 = off_in;
    var idx_id: InstId = .none;
    var scale_shift: u6 = 0;
    const cap: i128 = @intCast(licm.maxNoWrapOffset(if (is_ptr32) 32 else 64));
    var r_min: i128 = off_in;
    var r_max: i128 = off_in;
    var r_ok: bool = true;

    var depth: usize = 0;
    while (depth < 8) : (depth += 1) {
        const inst = func.instConst(cur);
        switch (inst.op) {
            .stack_addr => {
                const so = inst.data.slot_off;
                const total = checkedPtrAdd(off, @as(i64, so.off), is_ptr32) orelse break;
                const sr_min = r_min + @as(i128, so.off);
                const sr_max = r_max + @as(i128, so.off);
                const has_rng = r_ok and idx_id != .none and sr_min >= 0 and sr_max <= cap;
                return .{
                    .base_id = so.slot.index(),
                    .is_slot = true,
                    .idx_id = idx_id,
                    .scale_shift = scale_shift,
                    .off = total,
                    .range_min = if (has_rng) @intCast(sr_min) else 0,
                    .range_max = if (has_rng) @intCast(sr_max) else 0,
                    .has_range = has_rng,
                };
            },
            .ptr_add => {
                const rhs = func.instConst(inst.data.bin.b);
                if (rhs.op == .iconst) {
                    const delta = signExtendPtrImm(rhs.data.imm64, is_ptr32);
                    off = checkedPtrAdd(off, delta, is_ptr32) orelse break;
                    r_min += @as(i128, delta);
                    r_max += @as(i128, delta);
                    cur = inst.data.bin.a;
                    continue;
                }
                if (idx_id == .none and rhs.ty == func.target.ptrIntType()) {
                    const raw_rhs = inst.data.bin.b;
                    var idx_expr = raw_rhs;
                    // First peel outer constant byte offsets `add(shl(i, s), k)` / `sub(shl(i, s), k)`
                    // (e.g. `block[i * 4 + 1]` in big-endian word loads!).
                    var outer_off: i64 = 0;
                    var outer_steps: usize = 0;
                    var outer_ok = true;
                    while (outer_steps < 4) : (outer_steps += 1) {
                        const oe = func.instConst(idx_expr);
                        if (oe.ty != func.target.ptrIntType()) break;
                        if (oe.op == .add) {
                            const ob = func.instConst(oe.data.bin.b);
                            if (ob.op == .iconst) {
                                outer_off = checkedPtrAdd(outer_off, signExtendPtrImm(ob.data.imm64, is_ptr32), is_ptr32) orelse {
                                    outer_ok = false;
                                    break;
                                };
                                idx_expr = oe.data.bin.a;
                                continue;
                            }
                        } else if (oe.op == .sub) {
                            const ob = func.instConst(oe.data.bin.b);
                            if (ob.op == .iconst) {
                                outer_off = checkedPtrSub(outer_off, signExtendPtrImm(ob.data.imm64, is_ptr32), is_ptr32) orelse {
                                    outer_ok = false;
                                    break;
                                };
                                idx_expr = oe.data.bin.a;
                                continue;
                            }
                        }
                        break;
                    }
                    if (!outer_ok) break;
                    var sh: u6 = 0;
                    const sh_cand = func.instConst(idx_expr);
                    if (sh_cand.op == .shl) {
                        const sh_i = func.instConst(sh_cand.data.bin.b);
                        if (sh_i.op == .iconst and sh_i.data.imm64 <= 3) {
                            idx_expr = sh_cand.data.bin.a;
                            sh = @intCast(sh_i.data.imm64);
                        }
                    }
                    // Then peel inner constant element offsets `shl(add(idx, k), s)` / `shl(sub(idx, k), s)`.
                    var inner_off: i64 = 0;
                    var peel_steps: usize = 0;
                    var inner_ok = true;
                    while (peel_steps < 4) : (peel_steps += 1) {
                        const ie = func.instConst(idx_expr);
                        if (ie.ty != func.target.ptrIntType()) break;
                        if (ie.op == .add) {
                            const ib = func.instConst(ie.data.bin.b);
                            if (ib.op == .iconst) {
                                inner_off = checkedPtrAdd(inner_off, signExtendPtrImm(ib.data.imm64, is_ptr32), is_ptr32) orelse {
                                    inner_ok = false;
                                    break;
                                };
                                idx_expr = ie.data.bin.a;
                                continue;
                            }
                        } else if (ie.op == .sub) {
                            const ib = func.instConst(ie.data.bin.b);
                            if (ib.op == .iconst) {
                                inner_off = checkedPtrSub(inner_off, signExtendPtrImm(ib.data.imm64, is_ptr32), is_ptr32) orelse {
                                    inner_ok = false;
                                    break;
                                };
                                idx_expr = ie.data.bin.a;
                                continue;
                            }
                        }
                        break;
                    }
                    if (!inner_ok) break;
                    const scaled_off = checkedPtrShl(inner_off, sh, is_ptr32) orelse break;
                    const delta_off = checkedPtrAdd(outer_off, scaled_off, is_ptr32) orelse break;
                    off = checkedPtrAdd(off, delta_off, is_ptr32) orelse break;
                    if (licm.nonNegBoundedRange(func, raw_rhs, 0)) |rng| {
                        r_min += @as(i128, rng.min);
                        r_max += @as(i128, rng.max);
                    } else {
                        r_ok = false;
                    }
                    idx_id = idx_expr;
                    scale_shift = sh;
                    cur = inst.data.bin.a;
                    continue;
                }
                break;
            },
            else => break,
        }
    }

    const has_rng = r_ok and idx_id != .none and r_min >= 0 and r_max <= cap;
    return .{
        .base_id = cur.index(),
        .is_slot = false,
        .idx_id = idx_id,
        .scale_shift = scale_shift,
        .off = off,
        .range_min = if (has_rng) @intCast(r_min) else 0,
        .range_max = if (has_rng) @intCast(r_max) else 0,
        .has_range = has_rng,
    };
}

/// Entry in the per-block local store-to-load / load-to-load forwarding table.
const MemEntry = struct {
    addr: CanonAddr,
    size: i64,
    ty: ScalarType,
    val: InstId,
};

const GvnCtx = struct {
    gpa: Allocator,
    func: *Func,
    replace: *std.ArrayListUnmanaged(InstId),
    removed: *std.ArrayListUnmanaged(bool),
    subsumed_loads: *std.ArrayListUnmanaged(bool),
    gvn_map: *std.AutoHashMapUnmanaged(GvnKey, InstId),
    undo_log: *std.ArrayListUnmanaged(GvnKey),
    hoisted_consts: *std.ArrayListUnmanaged(InstId),
    hoisted_const_map: *std.AutoHashMapUnmanaged(GvnKey, InstId),
    stats: *Stats,

    fn getOrCreateHoistedIconst(self: *GvnCtx, ty: ScalarType, imm64: u64) Allocator.Error!InstId {
        const key: GvnKey = .{ .op = .iconst, .ty = ty, .a = imm64 };
        if (self.gvn_map.get(key)) |existing| return existing;
        if (self.hoisted_const_map.get(key)) |existing| return existing;
        const id = InstId.fromIndex(@intCast(self.func.insts.items.len));
        try self.func.insts.append(self.gpa, .{
            .op = .iconst,
            .ty = ty,
            .block = BlockId.fromIndex(0),
            .data = .{ .imm64 = imm64 },
        });
        try self.replace.append(self.gpa, .none);
        try self.removed.append(self.gpa, false);
        try self.subsumed_loads.append(self.gpa, false);
        try self.hoisted_consts.append(self.gpa, id);
        try self.hoisted_const_map.put(self.gpa, key, id);
        return id;
    }

    fn processBlock(self: *GvnCtx, bb: BlockId) Allocator.Error!void {
        // Per-block local store-to-load and load-to-load forwarding table.
        // Kept small and stack-allocated (zero heap churn) while covering unrolled
        // loops like SHA-256's 4x message schedule (`w[i]` -> `w[(i+2)-2]`).
        var recent_mem: [32]MemEntry = undefined;
        var recent_len: usize = 0;

        var idx: usize = 0;
        while (idx < self.func.blockConst(bb).insts.items.len) : (idx += 1) {
            const iid = self.func.blockConst(bb).insts.items[idx];
            // 1. Rewrite operands using already-found dominating replacements.
            simplify_cfg.rewriteOperands(self.func, iid, self.replace.items);

            // 2. Constant fold & algebraic InstCombine (may insert helper insts before `iid`).
            if (try self.trySimplify(bb, &idx, iid)) |rep_id| {
                self.replace.items[iid.index()] = rep_id;
                self.removed.items[iid.index()] = true;
                self.stats.insts_simplified += 1;
                continue;
            }

            // 3. Local intra-block store-to-load / load-to-load forwarding.
            const inst = self.func.instConst(iid);
            switch (inst.op) {
                .call, .call_indirect, .memcpy, .memmove, .memset, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => {
                    recent_len = 0;
                },
                .vload_ext => {
                    if (inst.data.vload_ext.flags.is_volatile or inst.data.vload_ext.flags.is_atomic) {
                        recent_len = 0;
                    }
                },
                .store => {
                    const st = inst.data.store;
                    // Unsafe non-volatile, non-atomic stores of `.undef` have no observable
                    // effect (safe `.store_safe` already lowered `.undef` to `0xaa` poison).
                    if (!st.flags.is_volatile and !st.flags.is_atomic and self.func.instConst(st.val).op == .undef) {
                        self.removed.items[iid.index()] = true;
                        self.stats.dce_removed += 1;
                        continue;
                    }
                    if (st.flags.is_volatile or st.flags.is_atomic) {
                        recent_len = 0;
                    } else {
                        const val_ty = self.func.instConst(st.val).ty;
                        const st_size: i64 = @intCast(val_ty.byteSize(self.func.target));
                        const st_addr = canonicalMemAddr(self.func, st.ptr, st.off);
                        // Evict any prior entry that may alias this store.
                        const is_ptr32 = self.func.target.ptr_bits == 32;
                        var w: usize = 0;
                        for (recent_mem[0..recent_len]) |entry| {
                            if (CanonAddr.isProvenDisjoint(entry.addr, entry.size, st_addr, st_size, is_ptr32)) {
                                recent_mem[w] = entry;
                                w += 1;
                            }
                        }
                        recent_len = w;
                        if (st_size > 0) {
                            if (recent_len == recent_mem.len) {
                                std.mem.copyForwards(MemEntry, recent_mem[0 .. recent_mem.len - 1], recent_mem[1..recent_mem.len]);
                                recent_len -= 1;
                            }
                            recent_mem[recent_len] = .{
                                .addr = st_addr,
                                .size = st_size,
                                .ty = val_ty,
                                .val = st.val,
                            };
                            recent_len += 1;
                        }
                    }
                },
                .load => {
                    const ld = inst.data.load;
                    if (ld.flags.is_volatile or ld.flags.is_atomic) {
                        recent_len = 0;
                    } else {
                        const ld_size: i64 = @intCast(inst.ty.byteSize(self.func.target));
                        const ld_addr = canonicalMemAddr(self.func, ld.ptr, ld.off);
                        var forwarded: ?InstId = null;
                        var ri: usize = recent_len;
                        while (ri > 0) {
                            ri -= 1;
                            const entry = recent_mem[ri];
                            if (entry.addr.eql(ld_addr) and entry.size == ld_size and entry.ty == inst.ty) {
                                forwarded = entry.val;
                                break;
                            }
                        }
                        if (forwarded) |val_id| {
                            self.replace.items[iid.index()] = val_id;
                            self.removed.items[iid.index()] = true;
                            self.stats.gvn_hits += 1;
                            continue;
                        }
                        if (ld_size > 0) {
                            if (recent_len == recent_mem.len) {
                                std.mem.copyForwards(MemEntry, recent_mem[0 .. recent_mem.len - 1], recent_mem[1..recent_mem.len]);
                                recent_len -= 1;
                            }
                            recent_mem[recent_len] = .{
                                .addr = ld_addr,
                                .size = ld_size,
                                .ty = inst.ty,
                                .val = iid,
                            };
                            recent_len += 1;
                        }
                    }
                },
                else => {},
            }

            // 4. DomTree GVN lookup/insert for pure instructions.
            if (makeGvnKey(inst)) |key| {
                if (self.gvn_map.get(key)) |existing| {
                    self.replace.items[iid.index()] = existing;
                    self.removed.items[iid.index()] = true;
                    self.stats.gvn_hits += 1;
                } else {
                    try self.gvn_map.put(self.gpa, key, iid);
                    try self.undo_log.append(self.gpa, key);
                }
            }
        }
    }

    /// Inserts a new pure instruction into `bb` immediately before `bb.insts[idx.*]`,
    /// keeping `replace`/`removed`/`subsumed_loads` synchronized and advancing `idx.*`
    /// so the loop continues pointing at the same instruction.
    fn insertInstBefore(
        self: *GvnCtx,
        bb: BlockId,
        idx: *usize,
        op: Opcode,
        ty: ScalarType,
        data: ir.InstData,
    ) Allocator.Error!InstId {
        const id = InstId.fromIndex(@intCast(self.func.insts.items.len));
        try self.func.insts.append(self.gpa, .{
            .op = op,
            .ty = ty,
            .block = bb,
            .data = data,
        });
        try self.replace.append(self.gpa, .none);
        try self.removed.append(self.gpa, false);
        try self.subsumed_loads.append(self.gpa, false);
        try self.func.blockPtr(bb).insts.insert(self.gpa, idx.*, id);
        idx.* += 1;
        return id;
    }

    /// Recursively peels arms of a `bit_or` tree that have zero possible 1-bits inside
    /// `demanded`. Synthesizes a smaller `bit_or` only when a nested child actually drops
    /// an unused arm (e.g. `(((b0 << 16) | (b1 << 8)) | b2)` under mask `0x0fc0` -> `(b1 << 8) | b2`).
    fn peelDemandedOr(
        self: *GvnCtx,
        bb: BlockId,
        idx: *usize,
        ty: ScalarType,
        id: InstId,
        demanded: u64,
        target: ir.TargetConfig,
        depth: u8,
    ) Allocator.Error!InstId {
        if (depth == 0) return id;
        const inst = self.func.instConst(id);
        if (inst.op != .bit_or) return id;
        const x_id = inst.data.bin.a;
        const y_id = inst.data.bin.b;
        const x_dead = (knownPossibleOneBits(self.func, x_id, target, 6) & demanded) == 0;
        const y_dead = (knownPossibleOneBits(self.func, y_id, target, 6) & demanded) == 0;
        if (x_dead and !y_dead) return self.peelDemandedOr(bb, idx, ty, y_id, demanded, target, depth - 1);
        if (y_dead and !x_dead) return self.peelDemandedOr(bb, idx, ty, x_id, demanded, target, depth - 1);
        if (x_dead and y_dead) return id;
        const new_x = try self.peelDemandedOr(bb, idx, ty, x_id, demanded, target, depth - 1);
        const new_y = try self.peelDemandedOr(bb, idx, ty, y_id, demanded, target, depth - 1);
        if (new_x == x_id and new_y == y_id) return id;
        return self.insertInstBefore(bb, idx, .bit_or, ty, .{ .bin = .{ .a = new_x, .b = new_y } });
    }

    fn foldToIconst(self: *GvnCtx, iid: InstId, val: u64) void {
        const inst = self.func.instPtr(iid);
        const mask = typeMask(inst.ty, self.func.target) orelse return;
        inst.op = .iconst;
        inst.data = .{ .imm64 = val & mask };
        self.stats.consts_folded += 1;
    }

    /// Returns `InstId` if `iid` simplifies directly to an existing SSA value,
    /// or `null` if `iid` remains (possibly rewritten in-place to a simpler op or `iconst`).
    fn trySimplify(self: *GvnCtx, bb: BlockId, idx: *usize, iid: InstId) Allocator.Error!?InstId {
        const target = self.func.target;
        const inst = self.func.instPtr(iid);

        switch (inst.op) {
            .add, .mul, .bit_and, .bit_or, .bit_xor => {
                // Canonicalize: put `iconst` on RHS for commutative ops.
                const a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                const a_inst = self.func.instConst(a_id);
                const b_inst = self.func.instConst(b_id);
                if (a_inst.op == .iconst and b_inst.op != .iconst) {
                    inst.data.bin.a = b_id;
                    inst.data.bin.b = a_id;
                }
            },
            else => {},
        }

        switch (inst.op) {
            .add => {
                const mask = typeMask(inst.ty, target) orelse return null;
                const a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                const a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (a_i.op == .iconst and b_i.op == .iconst) {
                    self.foldToIconst(iid, (a_i.data.imm64 +% b_i.data.imm64) & mask);
                    return null;
                }
                if (b_i.op == .iconst and b_i.data.imm64 == 0) return a_id;
                // Reassociate constant offsets:
                // - `add(add(x, c1), c2) -> add(x, c1 +% c2)`
                // - `add(sub(x, c1), c2) -> add(x, c2 -% c1)`
                // - `add(sub(c1, x), c2) -> sub(c1 +% c2, x)` (or `neg(x)` when `c1 +% c2 == 0`)
                // Exact in wrapping modular arithmetic for all integer widths; collapses chained
                // IV increments in unrolled loops and `AllocSetFreeIndex`'s `31 - clz(x) + C`.
                // Combine scaled terms of the same base: `add(mul/shl(x, c1), mul/shl(x, c2))`
                // -> `mul(x, c1 +% c2)` (or `0`, `x`, `shl(x, k)`), e.g. `x*8 + x*112 -> x*120`.
                if (matchScaledTerm(self.func, a_id, target)) |ta| {
                    if (matchScaledTerm(self.func, b_id, target)) |tb| {
                        if (ta.base == tb.base and (ta.scaled or tb.scaled)) {
                            const sum_c = (ta.factor +% tb.factor) & mask;
                            const bits = inst.ty.bitSize(target);
                            if (sum_c == 0) {
                                self.foldToIconst(iid, 0);
                                return null;
                            }
                            if (sum_c == 1) return ta.base;
                            if (std.math.isPowerOfTwo(sum_c) and @ctz(sum_c) < bits) {
                                const sh_c = try self.getOrCreateHoistedIconst(inst.ty, @ctz(sum_c));
                                const m = self.func.instPtr(iid);
                                m.op = .shl;
                                m.data = .{ .bin = .{ .a = ta.base, .b = sh_c } };
                                self.stats.insts_simplified += 1;
                                return null;
                            }
                            const f_c = try self.getOrCreateHoistedIconst(inst.ty, sum_c);
                            const m = self.func.instPtr(iid);
                            m.op = .mul;
                            m.data = .{ .bin = .{ .a = ta.base, .b = f_c } };
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                    }
                }
                if (b_i.op == .iconst and (a_i.op == .add or a_i.op == .sub)) {
                    const a_rhs = self.func.instConst(a_i.data.bin.b);
                    if (a_rhs.op == .iconst) {
                        const base = a_i.data.bin.a;
                        const c_sum = if (a_i.op == .add)
                            (a_rhs.data.imm64 +% b_i.data.imm64) & mask
                        else
                            (b_i.data.imm64 -% a_rhs.data.imm64) & mask;
                        if (c_sum == 0) return base;
                        // Preserve `add(p_next, c2)` when `p_next = add(p, c1)` is `p`'s own
                        // loop-backedge increment in `bb`: folding back to `add(p, c1 + c2)`
                        // extends `p`'s live range past `p_next`, preventing in-place `addq $c1, %p`
                        // coalescing and breaking `cmp; jbe` macro-fusion on the hot latch.
                        if (isBlockParamBackedgeStep(self.func, bb, a_id, base)) return null;
                        const sum_c = try self.getOrCreateHoistedIconst(inst.ty, c_sum);
                        const m = self.func.instPtr(iid);
                        m.data = .{ .bin = .{ .a = base, .b = sum_c } };
                        self.stats.insts_simplified += 1;
                        return null;
                    } else if (a_i.op == .sub) {
                        const a_lhs = self.func.instConst(a_i.data.bin.a);
                        if (a_lhs.op == .iconst) {
                            const ty = inst.ty;
                            const x_id = a_i.data.bin.b;
                            const c_new = (a_lhs.data.imm64 +% b_i.data.imm64) & mask;
                            if (c_new == 0) {
                                if (ty == .i1) return x_id;
                                const m = self.func.instPtr(iid);
                                m.op = .neg;
                                m.data = .{ .un = .{ .a = x_id } };
                                self.stats.insts_simplified += 1;
                                return null;
                            }
                            const new_c = try self.getOrCreateHoistedIconst(ty, c_new);
                            const m = self.func.instPtr(iid);
                            m.op = .sub;
                            m.data = .{ .bin = .{ .a = new_c, .b = x_id } };
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                    }
                }
                // Rotate recognition: `add(shl(x, k), shr_u(x, W-k))` -> `rotl(x, k)`
                if (try self.tryFoldRotate(iid, a_id, b_id)) return null;
            },
            .sub => {
                const mask = typeMask(inst.ty, target) orelse return null;
                const a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                if (a_id == b_id) {
                    self.foldToIconst(iid, 0);
                    return null;
                }
                const a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (a_i.op == .iconst and b_i.op == .iconst) {
                    self.foldToIconst(iid, (a_i.data.imm64 -% b_i.data.imm64) & mask);
                    return null;
                }
                if (b_i.op == .iconst and b_i.data.imm64 == 0) return a_id;
                if (a_i.op == .iconst and (a_i.data.imm64 & mask) == 0) {
                    if (try self.trySimplifyDoubleNeg(bb, idx, iid, b_id, mask)) return null;
                }
                // Modular algebraic cancellation: `(x + y) - x -> y` and `(y + x) - x -> y`.
                // Exact for all wrapping integer widths; eliminates redundant empty-slice
                // checks in `haystack[i .. i + nlen]` loops.
                if (a_i.op == .add) {
                    if (a_i.data.bin.a == b_id) return a_i.data.bin.b;
                    if (a_i.data.bin.b == b_id) return a_i.data.bin.a;
                    // Reassociate constant offset: `sub(add(x, c1), c2) -> add(x, c1 -% c2)` (or `x` if equal).
                    if (b_i.op == .iconst) {
                        const a_rhs = self.func.instConst(a_i.data.bin.b);
                        if (a_rhs.op == .iconst) {
                            const base = a_i.data.bin.a;
                            const diff = (a_rhs.data.imm64 -% b_i.data.imm64) & mask;
                            if (diff == 0) return base;
                            const diff_c = try self.getOrCreateHoistedIconst(inst.ty, diff);
                            const m = self.func.instPtr(iid);
                            m.op = .add;
                            m.data = .{ .bin = .{ .a = base, .b = diff_c } };
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                    }
                } else if (a_i.op == .sub and b_i.op == .iconst) {
                    // Reassociate constant offsets in two's-complement modular arithmetic:
                    // - `sub(sub(c1, x), c2) -> sub(c1 -% c2, x)` (collapses `AllocSetFreeIndex`'s
                    //   `31 - lzcnt(size - 1) - 2` directly to `29 - lzcnt(size - 1)`!)
                    // - `sub(sub(x, c1), c2) -> sub(x, c1 +% c2)` (or `x` when `c1 +% c2 == 0`).
                    const ty = inst.ty;
                    const a_lhs = self.func.instConst(a_i.data.bin.a);
                    const a_rhs = self.func.instConst(a_i.data.bin.b);
                    if (a_lhs.op == .iconst) {
                        const x_id = a_i.data.bin.b;
                        const c_new = (a_lhs.data.imm64 -% b_i.data.imm64) & mask;
                        if (c_new == 0) {
                            if (ty == .i1) return x_id;
                            const m = self.func.instPtr(iid);
                            m.op = .neg;
                            m.data = .{ .un = .{ .a = x_id } };
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                        const new_c = try self.getOrCreateHoistedIconst(ty, c_new);
                        const m = self.func.instPtr(iid);
                        m.op = .sub;
                        m.data = .{ .bin = .{ .a = new_c, .b = x_id } };
                        self.stats.insts_simplified += 1;
                        return null;
                    } else if (a_rhs.op == .iconst) {
                        const x_id = a_i.data.bin.a;
                        const c_sum = (a_rhs.data.imm64 +% b_i.data.imm64) & mask;
                        if (c_sum == 0) return x_id;
                        if (isBlockParamBackedgeStep(self.func, bb, a_id, x_id)) return null;
                        const sum_c = try self.getOrCreateHoistedIconst(ty, c_sum);
                        const m = self.func.instPtr(iid);
                        m.data = .{ .bin = .{ .a = x_id, .b = sum_c } };
                        self.stats.insts_simplified += 1;
                        return null;
                    }
                } else if (a_i.op == .iconst and b_i.op == .sub) {
                    // `sub(c2, sub(c1, x)) -> add(x, c2 -% c1)` (or `x` when `c2 == c1`).
                    const b_lhs = self.func.instConst(b_i.data.bin.a);
                    if (b_lhs.op == .iconst) {
                        const ty = inst.ty;
                        const x_id = b_i.data.bin.b;
                        const diff = (a_i.data.imm64 -% b_lhs.data.imm64) & mask;
                        if (diff == 0) return x_id;
                        const diff_c = try self.getOrCreateHoistedIconst(ty, diff);
                        const m = self.func.instPtr(iid);
                        m.op = .add;
                        m.data = .{ .bin = .{ .a = x_id, .b = diff_c } };
                        self.stats.insts_simplified += 1;
                        return null;
                    }
                } else if (a_i.op == .iconst and b_i.op == .add) {
                    // `sub(c2, add(x, c1)) -> sub(c2 -% c1, x)` (or `neg(x)` when `c2 == c1`).
                    const b_rhs = self.func.instConst(b_i.data.bin.b);
                    if (b_rhs.op == .iconst) {
                        const ty = inst.ty;
                        const x_id = b_i.data.bin.a;
                        const diff = (a_i.data.imm64 -% b_rhs.data.imm64) & mask;
                        if (diff == 0) {
                            if (ty == .i1) return x_id;
                            const m = self.func.instPtr(iid);
                            m.op = .neg;
                            m.data = .{ .un = .{ .a = x_id } };
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                        const diff_c = try self.getOrCreateHoistedIconst(ty, diff);
                        const m = self.func.instPtr(iid);
                        m.op = .sub;
                        m.data = .{ .bin = .{ .a = diff_c, .b = x_id } };
                        self.stats.insts_simplified += 1;
                        return null;
                    }
                }
            },
            .mul => {
                const mask = typeMask(inst.ty, target) orelse return null;
                const bits = inst.ty.bitSize(target);
                const a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                const a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (a_i.op == .iconst and b_i.op == .iconst) {
                    self.foldToIconst(iid, (a_i.data.imm64 *% b_i.data.imm64) & mask);
                    return null;
                }
                if (b_i.op == .iconst) {
                    const c = b_i.data.imm64 & mask;
                    if (c == 0) {
                        self.foldToIconst(iid, 0);
                        return null;
                    }
                    if (c == 1) return a_id;
                    if (std.math.isPowerOfTwo(c)) {
                        const shift_amt: u64 = @ctz(c);
                        if (shift_amt < bits) {
                            const ty = inst.ty;
                            const shift_c = try self.getOrCreateHoistedIconst(ty, shift_amt);
                            const m = self.func.instPtr(iid);
                            m.op = .shl;
                            m.data = .{ .bin = .{ .a = a_id, .b = shift_c } };
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                    }
                    // Factor `{3, 5, 9} * 2^k` (`k in 1..3`: 6, 10, 12, 18, 20, 24, 36, 40, 72)
                    // into `shl(mul(x, m), k)` so downstream SIB matching (`matchScaledShift`)
                    // folds `*2`/`*4`/`*8` directly into hardware address scaling (e.g. `pfree`
                    // `id * 72 -> lea (%rax,%rax,8); jmp *0x8(%rdx,%rax,8)`).
                    if ((bits == 32 or bits == 64) and c > 0) {
                        const sh: u6 = @intCast(@ctz(c));
                        if (sh >= 1 and sh <= 3) {
                            const m_fac = c >> sh;
                            if (m_fac == 3 or m_fac == 5 or m_fac == 9) {
                                const ty = inst.ty;
                                const m_c = try self.getOrCreateHoistedIconst(ty, m_fac);
                                const sh_c = try self.getOrCreateHoistedIconst(ty, sh);
                                const inner = try self.insertInstBefore(bb, idx, .mul, ty, .{ .bin = .{ .a = a_id, .b = m_c } });
                                const m = self.func.instPtr(iid);
                                m.op = .shl;
                                m.data = .{ .bin = .{ .a = inner, .b = sh_c } };
                                self.stats.insts_simplified += 1;
                                return null;
                            }
                        }
                    }
                }
            },
            .div_u => {
                const mask = typeMask(inst.ty, target) orelse return null;
                const bits = inst.ty.bitSize(target);
                const a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                const a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (b_i.op == .iconst) {
                    const c = b_i.data.imm64 & mask;
                    if (c == 0) return null;
                    if (a_i.op == .iconst) {
                        self.foldToIconst(iid, (a_i.data.imm64 & mask) / c);
                        return null;
                    }
                    if (c == 1) return a_id;
                    if (std.math.isPowerOfTwo(c)) {
                        const shift_amt: u64 = @ctz(c);
                        if (shift_amt < bits) {
                            const ty = inst.ty;
                            const shift_c = try self.getOrCreateHoistedIconst(ty, shift_amt);
                            const m = self.func.instPtr(iid);
                            m.op = .shr_u;
                            m.data = .{ .bin = .{ .a = a_id, .b = shift_c } };
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                    }
                }
            },
            .div_s => {
                const bits = inst.ty.bitSize(target);
                if (bits == 0 or bits > 64) return null;
                const a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                const a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (b_i.op == .iconst) {
                    const sb = signExtend(b_i.data.imm64, bits);
                    if (sb == 0) return null;
                    if (sb == 1) return a_id;
                    if (a_i.op == .iconst) {
                        const sa = signExtend(a_i.data.imm64, bits);
                        const min_signed: i64 = if (bits == 64) std.math.minInt(i64) else -(@as(i64, 1) << @intCast(bits - 1));
                        if (sa == min_signed and sb == -1) return null;
                        self.foldToIconst(iid, @bitCast(@divTrunc(sa, sb)));
                        return null;
                    }
                    // Strength-reduce signed division by positive power-of-two `2^k` (`1 <= k <= W - 2`):
                    //   k == 1: `shr_s(add(x, shr_u(x, W - 1)), 1)`
                    //   k > 1:  `shr_s(add(x, shr_u(shr_s(x, W - 1), W - k)), k)`
                    // Replaces slow `idiv` (~20-40 cycles) with 3-4 single-cycle shifts/adds.
                    // Overflow-free across the entire signed range including `minInt` because
                    // for `x < 0` and `1 <= k <= W - 2`, `minInt < x + (2^k - 1) <= 2^(W-2) - 2 < maxInt`.
                    if (sb > 1 and std.math.isPowerOfTwo(@as(u64, @intCast(sb)))) {
                        const k: u64 = @ctz(@as(u64, @intCast(sb)));
                        if (k >= 1 and k < bits) {
                            const ty = inst.ty;
                            const wm1_c = try self.getOrCreateHoistedIconst(ty, bits - 1);
                            const k_c = try self.getOrCreateHoistedIconst(ty, k);
                            const bias = if (k == 1)
                                try self.insertInstBefore(bb, idx, .shr_u, ty, .{ .bin = .{ .a = a_id, .b = wm1_c } })
                            else blk_bias: {
                                const sign = try self.insertInstBefore(bb, idx, .shr_s, ty, .{ .bin = .{ .a = a_id, .b = wm1_c } });
                                const wmk_c = try self.getOrCreateHoistedIconst(ty, bits - k);
                                break :blk_bias try self.insertInstBefore(bb, idx, .shr_u, ty, .{ .bin = .{ .a = sign, .b = wmk_c } });
                            };
                            const biased = try self.insertInstBefore(bb, idx, .add, ty, .{ .bin = .{ .a = a_id, .b = bias } });
                            const m = self.func.instPtr(iid);
                            m.op = .shr_s;
                            m.data = .{ .bin = .{ .a = biased, .b = k_c } };
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                    }
                }
            },
            .rem_u => {
                const mask = typeMask(inst.ty, target) orelse return null;
                const a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                const a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (b_i.op == .iconst) {
                    const c = b_i.data.imm64 & mask;
                    if (c == 0) return null;
                    if (a_i.op == .iconst) {
                        self.foldToIconst(iid, (a_i.data.imm64 & mask) % c);
                        return null;
                    }
                    if (c == 1) {
                        self.foldToIconst(iid, 0);
                        return null;
                    }
                    if (std.math.isPowerOfTwo(c)) {
                        const ty = inst.ty;
                        const mask_c = try self.getOrCreateHoistedIconst(ty, c - 1);
                        const m = self.func.instPtr(iid);
                        m.op = .bit_and;
                        m.data = .{ .bin = .{ .a = a_id, .b = mask_c } };
                        self.stats.insts_simplified += 1;
                        return null;
                    }
                }
            },
            .bit_and => {
                // Cache `ty` upfront: `peelDemandedOr` / `insertInstBefore` below may append to
                // `self.func.insts`, reallocating and invalidating the `inst` pointer.
                const ty = inst.ty;
                const mask = typeMask(ty, target) orelse return null;
                var a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                if (a_id == b_id) return a_id;
                var a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (a_i.op == .iconst and b_i.op == .iconst) {
                    self.foldToIconst(iid, a_i.data.imm64 & b_i.data.imm64);
                    return null;
                }
                if (b_i.op == .iconst) {
                    const c = b_i.data.imm64 & mask;
                    if (c == 0) {
                        self.foldToIconst(iid, 0);
                        return null;
                    }
                    if (c == mask) return a_id;
                    // Peel `(x | y) & c` when one arm has zero possible 1-bits inside `c`.
                    var peeled = false;
                    var peel_steps: usize = 0;
                    while (peel_steps < 4 and a_i.op == .bit_or) : (peel_steps += 1) {
                        const x_id = a_i.data.bin.a;
                        const y_id = a_i.data.bin.b;
                        if ((knownPossibleOneBits(self.func, x_id, target, 6) & c) == 0) {
                            a_id = y_id;
                            a_i = self.func.instConst(a_id);
                            peeled = true;
                        } else if ((knownPossibleOneBits(self.func, y_id, target, 6) & c) == 0) {
                            a_id = x_id;
                            a_i = self.func.instConst(a_id);
                            peeled = true;
                        } else break;
                    }
                    if (peeled) {
                        self.func.instPtr(iid).data.bin.a = a_id;
                        self.stats.insts_simplified += 1;
                    }
                    if ((knownPossibleOneBits(self.func, a_id, target, 6) & ~c) == 0) return a_id;
                    // Peel `((x | y) >> sh) & c` when any arm of a nested `bit_or` tree contributes
                    // zero bits to `demanded = c << sh` (distributivity of `shr_u` and `bit_and` over `bit_or`).
                    if (a_i.op == .shr_u) {
                        const sh_c_id = a_i.data.bin.b;
                        const sh_c = self.func.instConst(sh_c_id);
                        const bits = ty.bitSize(target);
                        if (sh_c.op == .iconst and sh_c.data.imm64 > 0 and sh_c.data.imm64 < bits) {
                            const sh6: u6 = @intCast(sh_c.data.imm64);
                            const demanded = (c << sh6) & mask;
                            const orig_src = a_i.data.bin.a;
                            const new_src = try self.peelDemandedOr(bb, idx, ty, orig_src, demanded, target, 4);
                            if (new_src != orig_src) {
                                const new_shr = try self.insertInstBefore(bb, idx, .shr_u, ty, .{ .bin = .{ .a = new_src, .b = sh_c_id } });
                                self.func.instPtr(iid).data.bin.a = new_shr;
                                self.stats.insts_simplified += 1;
                                if ((knownPossibleOneBits(self.func, new_shr, target, 6) & ~c) == 0) return new_shr;
                            }
                        }
                    }
                }
                if (ty == .i1) {
                    if (try self.tryFuseDisjointBitfieldAnd(bb, idx, iid, a_id, b_id)) return null;
                }
            },
            .bit_or => {
                const mask = typeMask(inst.ty, target) orelse return null;
                const a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                if (a_id == b_id) return a_id;
                const a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (a_i.op == .iconst and b_i.op == .iconst) {
                    self.foldToIconst(iid, (a_i.data.imm64 | b_i.data.imm64) & mask);
                    return null;
                }
                if (b_i.op == .iconst) {
                    const c = b_i.data.imm64 & mask;
                    if (c == 0) return a_id;
                    if (c == mask) {
                        self.foldToIconst(iid, mask);
                        return null;
                    }
                }
                if (try self.tryFoldRotate(iid, a_id, b_id)) return null;
                if (try self.tryFoldBeLoad32(bb, idx, iid)) return null;
            },
            .bit_xor => {
                const mask = typeMask(inst.ty, target) orelse return null;
                const a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                if (a_id == b_id) {
                    self.foldToIconst(iid, 0);
                    return null;
                }
                const a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (a_i.op == .iconst and b_i.op == .iconst) {
                    self.foldToIconst(iid, (a_i.data.imm64 ^ b_i.data.imm64) & mask);
                    return null;
                }
                if (b_i.op == .iconst and (b_i.data.imm64 & mask) == 0) return a_id;
                if (try self.tryFoldRotate(iid, a_id, b_id)) return null;
                // Boolean distributive factoring: `(a & b) ^ (a & c)` (any operand order)
                // -> `a & (b ^ c)`. Saves one bitwise instruction and shortens critical path
                // (e.g. SHA-256 `maj = (a & b) ^ (a & c) ^ (b & c)`).
                if (a_i.op == .bit_and and b_i.op == .bit_and) {
                    const a1 = a_i.data.bin.a;
                    const a2 = a_i.data.bin.b;
                    const b1 = b_i.data.bin.a;
                    const b2 = b_i.data.bin.b;
                    const factored: ?struct { common: InstId, x: InstId, y: InstId } =
                        if (a1 == b1)
                            .{ .common = a1, .x = a2, .y = b2 }
                        else if (a1 == b2)
                            .{ .common = a1, .x = a2, .y = b1 }
                        else if (a2 == b1)
                            .{ .common = a2, .x = a1, .y = b2 }
                        else if (a2 == b2)
                            .{ .common = a2, .x = a1, .y = b1 }
                        else
                            null;
                    if (factored) |f| {
                        const xor_xy = try self.insertInstBefore(bb, idx, .bit_xor, inst.ty, .{ .bin = .{ .a = f.x, .b = f.y } });
                        const cur = self.func.instPtr(iid);
                        cur.op = .bit_and;
                        cur.data = .{ .bin = .{ .a = f.common, .b = xor_xy } };
                        self.stats.insts_simplified += 1;
                        return null;
                    }
                }
            },
            .shl, .shr_u, .shr_s => {
                const bits = inst.ty.bitSize(target);
                const mask = typeMask(inst.ty, target) orelse return null;
                var a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                var a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (b_i.op == .iconst) {
                    const sh = b_i.data.imm64;
                    if (sh == 0) return a_id;
                    if (a_i.op == .iconst and sh < bits) {
                        const sh6: u6 = @intCast(sh);
                        const res: u64 = switch (inst.op) {
                            .shl => ((a_i.data.imm64 & mask) << sh6) & mask,
                            .shr_u => (a_i.data.imm64 & mask) >> sh6,
                            .shr_s => @as(u64, @bitCast(signExtend(a_i.data.imm64, bits) >> sh6)) & mask,
                            else => unreachable,
                        };
                        self.foldToIconst(iid, res);
                        return null;
                    }
                    // Demanded-bits simplification for logical right shifts (`shr_u`):
                    // 1) All bits shifted out -> `0`.
                    // 2) `(x | y) >> sh` drops whichever arm has zero bits at positions `>= sh`.
                    // 3) `(x << k) >> sh` folds to `x`, `x >> (sh - k)`, or `x << (k - sh)`
                    //    iff `<< k` shifted out ZERO possible 1-bits of `x`!
                    if (inst.op == .shr_u and sh < bits) {
                        const sh6: u6 = @intCast(sh);
                        if ((knownPossibleOneBits(self.func, a_id, target, 6) >> sh6) == 0) {
                            self.foldToIconst(iid, 0);
                            return null;
                        }
                        var peeled = false;
                        var peel_steps: usize = 0;
                        while (peel_steps < 4 and a_i.op == .bit_or) : (peel_steps += 1) {
                            const x_id = a_i.data.bin.a;
                            const y_id = a_i.data.bin.b;
                            if ((knownPossibleOneBits(self.func, y_id, target, 6) >> sh6) == 0) {
                                a_id = x_id;
                                a_i = self.func.instConst(a_id);
                                peeled = true;
                            } else if ((knownPossibleOneBits(self.func, x_id, target, 6) >> sh6) == 0) {
                                a_id = y_id;
                                a_i = self.func.instConst(a_id);
                                peeled = true;
                            } else break;
                        }
                        if (peeled) {
                            self.func.instPtr(iid).data.bin.a = a_id;
                            self.stats.insts_simplified += 1;
                        }
                        if (a_i.op == .shl) {
                            const k_i = self.func.instConst(a_i.data.bin.b);
                            if (k_i.op == .iconst and k_i.data.imm64 > 0 and k_i.data.imm64 < bits) {
                                const k = k_i.data.imm64;
                                const x_id = a_i.data.bin.a;
                                const x_ones = knownPossibleOneBits(self.func, x_id, target, 6);
                                const top_shift: u6 = @intCast(bits - k);
                                if ((x_ones >> top_shift) == 0) {
                                    if (sh == k) return x_id;
                                    const ty = self.func.instConst(iid).ty;
                                    if (sh > k) {
                                        const diff_c = try self.getOrCreateHoistedIconst(ty, sh - k);
                                        const m = self.func.instPtr(iid);
                                        m.op = .shr_u;
                                        m.data = .{ .bin = .{ .a = x_id, .b = diff_c } };
                                    } else {
                                        const diff_c = try self.getOrCreateHoistedIconst(ty, k - sh);
                                        const m = self.func.instPtr(iid);
                                        m.op = .shl;
                                        m.data = .{ .bin = .{ .a = x_id, .b = diff_c } };
                                    }
                                    self.stats.insts_simplified += 1;
                                    return null;
                                }
                            }
                        }
                    }
                }
            },
            .neg => {
                const mask = typeMask(inst.ty, target) orelse return null;
                const a_id = inst.data.un.a;
                const a_i = self.func.instConst(a_id);
                if (a_i.op == .iconst) {
                    self.foldToIconst(iid, (0 -% a_i.data.imm64) & mask);
                    return null;
                }
                if (a_i.op == .neg) return a_i.data.un.a;
                if (try self.trySimplifyDoubleNeg(bb, idx, iid, a_id, mask)) return null;
            },
            .load => {
                // In address space 0 (`.generic`), dereferencing null is UB, so a non-volatile
                // load from `select(cond, p, null)` or `select(cond, null, p)` must have `p`
                // live and non-null — fold the select away (e.g. `pfree`/`repalloc`).
                const ld = inst.data.load;
                if (!ld.flags.is_volatile and ld.flags.addr_space == .generic) {
                    const ptr_i = self.func.instConst(ld.ptr);
                    if (ptr_i.op == .select) {
                        if (isNullPtrConst(self.func, ptr_i.data.select.f)) {
                            self.func.instPtr(iid).data.load.ptr = ptr_i.data.select.t;
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                        if (isNullPtrConst(self.func, ptr_i.data.select.t)) {
                            self.func.instPtr(iid).data.load.ptr = ptr_i.data.select.f;
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                    }
                }
            },
            .store => {
                const st = inst.data.store;
                if (!st.flags.is_volatile and st.flags.addr_space == .generic) {
                    const ptr_i = self.func.instConst(st.ptr);
                    if (ptr_i.op == .select) {
                        if (isNullPtrConst(self.func, ptr_i.data.select.f)) {
                            self.func.instPtr(iid).data.store.ptr = ptr_i.data.select.t;
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                        if (isNullPtrConst(self.func, ptr_i.data.select.t)) {
                            self.func.instPtr(iid).data.store.ptr = ptr_i.data.select.f;
                            self.stats.insts_simplified += 1;
                            return null;
                        }
                    }
                }
            },
            .bit_not => {
                const mask = typeMask(inst.ty, target) orelse return null;
                const a_id = inst.data.un.a;
                const a_i = self.func.instConst(a_id);
                if (a_i.op == .iconst) {
                    self.foldToIconst(iid, (~a_i.data.imm64) & mask);
                    return null;
                }
                if (a_i.op == .bit_not) return a_i.data.un.a;
                if (inst.ty == .i1 and a_i.op == .icmp) {
                    inst.op = .icmp;
                    inst.data = .{ .icmp = .{
                        .cond = a_i.data.icmp.cond.invert(),
                        .a = a_i.data.icmp.a,
                        .b = a_i.data.icmp.b,
                    } };
                    self.stats.insts_simplified += 1;
                    return null;
                }
            },
            .zext, .sext, .trunc => {
                const a_id = inst.data.un.a;
                const a_i = self.func.instConst(a_id);
                const src_bits = a_i.ty.bitSize(target);
                const dst_mask = typeMask(inst.ty, target) orelse return null;
                if (a_i.op == .iconst and src_bits > 0 and src_bits <= 64) {
                    const res: u64 = switch (inst.op) {
                        .zext => a_i.data.imm64 & dst_mask,
                        .sext => @as(u64, @bitCast(signExtend(a_i.data.imm64, src_bits))) & dst_mask,
                        .trunc => a_i.data.imm64 & dst_mask,
                        else => unreachable,
                    };
                    self.foldToIconst(iid, res);
                    return null;
                }
                if (inst.op == .trunc and (a_i.op == .zext or a_i.op == .sext)) {
                    const orig = a_i.data.un.a;
                    if (self.func.instConst(orig).ty == inst.ty) return orig;
                }
            },
            .ptr_add => {
                const a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                const b_i = self.func.instConst(b_id);
                if (b_i.op == .iconst and b_i.data.imm64 == 0) return a_id;
                // Reassociate `ptr_add(ptr_add(base, c1), c2)` -> `ptr_add(base, c1 +% c2)`!
                const a_i = self.func.instConst(a_id);
                if (a_i.op == .ptr_add and b_i.op == .iconst) {
                    const a_off = self.func.instConst(a_i.data.bin.b);
                    if (a_off.op == .iconst) {
                        const base = a_i.data.bin.a;
                        const pit = target.ptrIntType();
                        const pmask = typeMask(pit, target).?;
                        const sum_off = (a_off.data.imm64 +% b_i.data.imm64) & pmask;
                        if (sum_off == 0) return base;
                        const off_c = try self.getOrCreateHoistedIconst(pit, sum_off);
                        const m = self.func.instPtr(iid);
                        m.data = .{ .bin = .{ .a = base, .b = off_c } };
                        self.stats.insts_simplified += 1;
                        return null;
                    }
                }
            },
            .icmp => {
                const cond = inst.data.icmp.cond;
                const a_id = inst.data.icmp.a;
                const b_id = inst.data.icmp.b;
                const a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (a_id == b_id) {
                    const res: u64 = switch (cond) {
                        .eq, .sle, .sge, .ule, .uge => 1,
                        .ne, .slt, .sgt, .ult, .ugt => 0,
                    };
                    self.foldToIconst(iid, res);
                    return null;
                }
                if (a_i.op == .iconst and b_i.op == .iconst) {
                    if (simplify_cfg.evalICmpConst(cond, a_i.data.imm64, b_i.data.imm64, a_i.ty, target)) |res| {
                        self.foldToIconst(iid, if (res) 1 else 0);
                        return null;
                    }
                }
                // Canonicalize `icmp(cond, iconst, x)` -> `icmp(cond.swap(), x, iconst)`.
                if (a_i.op == .iconst and b_i.op != .iconst) {
                    inst.data.icmp = .{ .cond = cond.swap(), .a = b_id, .b = a_id };
                }
                const cur_a = inst.data.icmp.a;
                const cur_b = inst.data.icmp.b;
                const cur_cond = inst.data.icmp.cond;
                const ca_i = self.func.instConst(cur_a);
                const cb_i = self.func.instConst(cur_b);
                // Fold comparisons against constants where the LHS is either:
                // 1) a boolean `.i1` (possibly wrapped in a chain of `.zext`s, e.g. C/Zig bool->int->bool
                //    round-trips such as `icmp ne (zext(x: i1), 0) -> x`), or
                // 2) a `select(c, C1, C2)` (possibly zero-extended) with constant arms `C1, C2`.
                // Evaluating the exact 2-way truth table `(when_true, when_false)` via `evalICmpConst`
                // handles all 10 signed/unsigned predicates uniformly with zero special-casing.
                if (cb_i.op == .iconst) {
                    var base_id = cur_a;
                    var peel_steps: usize = 0;
                    while (peel_steps < 8) : (peel_steps += 1) {
                        const bi_inst = self.func.instConst(base_id);
                        if (bi_inst.op != .zext) break;
                        base_id = bi_inst.data.un.a;
                    }
                    const base_i = self.func.instConst(base_id);
                    const rhs_k = cb_i.data.imm64;

                    const BoolFold = struct {
                        cond_id: InstId,
                        when_true: bool,
                        when_false: bool,
                    };
                    const maybe_fold: ?BoolFold = if (base_i.ty == .i1) blk_b: {
                        const wf = simplify_cfg.evalICmpConst(cur_cond, 0, rhs_k, ca_i.ty, target) orelse break :blk_b null;
                        const wt = simplify_cfg.evalICmpConst(cur_cond, 1, rhs_k, ca_i.ty, target) orelse break :blk_b null;
                        break :blk_b .{ .cond_id = base_id, .when_true = wt, .when_false = wf };
                    } else if (base_i.op == .select) blk_s: {
                        const t_i = self.func.instConst(base_i.data.select.t);
                        const f_i = self.func.instConst(base_i.data.select.f);
                        if (t_i.op != .iconst or f_i.op != .iconst) break :blk_s null;
                        const base_mask = typeMask(base_i.ty, target) orelse break :blk_s null;
                        const wt = simplify_cfg.evalICmpConst(cur_cond, t_i.data.imm64 & base_mask, rhs_k, ca_i.ty, target) orelse break :blk_s null;
                        const wf = simplify_cfg.evalICmpConst(cur_cond, f_i.data.imm64 & base_mask, rhs_k, ca_i.ty, target) orelse break :blk_s null;
                        break :blk_s .{ .cond_id = base_i.data.select.cond, .when_true = wt, .when_false = wf };
                    } else null;

                    if (maybe_fold) |bf| {
                        if (bf.when_true == bf.when_false) {
                            self.foldToIconst(iid, if (bf.when_true) 1 else 0);
                            return null;
                        }
                        if (bf.when_true) {
                            return bf.cond_id;
                        }
                        inst.op = .bit_not;
                        inst.data = .{ .un = .{ .a = bf.cond_id } };
                        if (try self.trySimplify(bb, idx, iid)) |rep| {
                            return rep;
                        }
                        self.stats.insts_simplified += 1;
                        return null;
                    }
                }
            },
            .fmul => {
                // Exact IEEE-754 strength reduction: `x * 2.0 == x + x` (and `2.0 * x == x + x`)
                // for all IEEE-754 values including +0.0, -0.0, subnormals, infinities, and NaNs.
                // Replaces a 4-cycle `vmulss/sd` + constant register with a 3-cycle `vaddss/sd`.
                const two_bits: u64 = switch (inst.ty) {
                    .f32 => @as(u32, @bitCast(@as(f32, 2.0))),
                    .f64 => @bitCast(@as(f64, 2.0)),
                    else => return null,
                };
                const a_id = inst.data.bin.a;
                const b_id = inst.data.bin.b;
                const a_i = self.func.instConst(a_id);
                const b_i = self.func.instConst(b_id);
                if (b_i.op == .fconst and b_i.data.imm64 == two_bits) {
                    inst.op = .fadd;
                    inst.data = .{ .bin = .{ .a = a_id, .b = a_id } };
                    self.stats.insts_simplified += 1;
                    return null;
                }
                if (a_i.op == .fconst and a_i.data.imm64 == two_bits) {
                    inst.op = .fadd;
                    inst.data = .{ .bin = .{ .a = b_id, .b = b_id } };
                    self.stats.insts_simplified += 1;
                    return null;
                }
            },
            .vinsert => {
                // Inserting exact bit-zero (`0` or `+0.0`, NOT `-0.0` whose sign bit is set)
                // into an all-zero vector `vzero` is an identity operation. Collapses multi-lane
                // zero-accumulator prologues (e.g. `dot_f64` SLP pack) to a single `vzero`.
                const vec_id = inst.data.vinsert.vec;
                const val_id = inst.data.vinsert.val;
                if (self.func.instConst(vec_id).op == .vzero) {
                    const val_i = self.func.instConst(val_id);
                    const is_bit_zero = switch (val_i.op) {
                        .iconst, .fconst => val_i.data.imm64 == 0,
                        else => false,
                    };
                    if (is_bit_zero) return vec_id;
                }
            },
            .select => {
                const c_id = inst.data.select.cond;
                const t_id = inst.data.select.t;
                const f_id = inst.data.select.f;
                if (t_id == f_id) return t_id;
                const c_i = self.func.instConst(c_id);
                if (c_i.op == .iconst) {
                    return if (c_i.data.imm64 != 0) t_id else f_id;
                }
                if (c_i.op == .bit_not and c_i.ty == .i1) {
                    inst.data.select.cond = c_i.data.un.a;
                    inst.data.select.t = f_id;
                    inst.data.select.f = t_id;
                    self.stats.insts_simplified += 1;
                }
                // `select(icmp_ne(x, c), x, c) -> x` and `select(icmp_eq(x, c), c, x) -> x`
                // for all integer and pointer types and any constant `c` (especially `c == 0`
                // from optional-pointer unwrapping), plus chained same-condition selects:
                //   `select(cond, select(cond, a, b), d) -> select(cond, a, d)`
                //   `select(cond, a, select(cond, b, d)) -> select(cond, a, d)`
                {
                    const cur_c_id = inst.data.select.cond;
                    const cur_t = inst.data.select.t;
                    const cur_f = inst.data.select.f;

                    // Chained same-condition select flattening (exact for all types).
                    const ti = self.func.instConst(cur_t);
                    if (ti.op == .select and ti.data.select.cond == cur_c_id) {
                        inst.data.select.t = ti.data.select.t;
                        self.stats.insts_simplified += 1;
                        return try self.trySimplify(bb, idx, iid);
                    }
                    const fi = self.func.instConst(cur_f);
                    if (fi.op == .select and fi.data.select.cond == cur_c_id) {
                        inst.data.select.f = fi.data.select.f;
                        self.stats.insts_simplified += 1;
                        return try self.trySimplify(bb, idx, iid);
                    }

                    if (inst.ty.isInt() or inst.ty == .ptr) {
                        const cur_c = self.func.instConst(cur_c_id);
                        if (cur_c.op == .icmp) {
                            const cc = cur_c.data.icmp.cond;
                            if (cc == .ne or cc == .eq) {
                                const ia = cur_c.data.icmp.a;
                                const ib = cur_c.data.icmp.b;
                                const sel_helpers = struct {
                                    fn widthMask(f: *const Func, ty: ScalarType) u64 {
                                        const bits = if (ty == .ptr) f.target.ptr_bits else ty.bitSize(f.target);
                                        return if (bits >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
                                    }
                                    /// Unwraps exact lossless `ptr_to_int` / `int_to_ptr` casts of pointer width.
                                    fn unwrapPtrInt(f: *const Func, id: InstId) InstId {
                                        var cur = id;
                                        const ptr_bits = f.target.ptr_bits;
                                        var steps: u8 = 0;
                                        while (steps < 4) : (steps += 1) {
                                            const ci = f.instConst(cur);
                                            if (ci.op == .ptr_to_int and ci.ty.bitSize(f.target) == ptr_bits) {
                                                cur = ci.data.un.a;
                                            } else if (ci.op == .int_to_ptr and f.instConst(ci.data.un.a).ty.bitSize(f.target) == ptr_bits) {
                                                cur = ci.data.un.a;
                                            } else break;
                                        }
                                        return cur;
                                    }
                                    fn constBits(f: *const Func, id: InstId, target_ty: ScalarType) ?u64 {
                                        const u = unwrapPtrInt(f, id);
                                        const ci = f.instConst(u);
                                        if (ci.op != .iconst) return null;
                                        const cmp_bits = if (target_ty == .ptr) f.target.ptr_bits else target_ty.bitSize(f.target);
                                        if (ci.ty.bitSize(f.target) != cmp_bits) return null;
                                        return ci.data.imm64 & widthMask(f, target_ty);
                                    }
                                    fn sameBits(f: *const Func, a: InstId, b: InstId, target_ty: ScalarType) bool {
                                        if (a == b) return true;
                                        const ua = unwrapPtrInt(f, a);
                                        const ub = unwrapPtrInt(f, b);
                                        if (ua == ub) return true;
                                        const ca = constBits(f, ua, target_ty) orelse return false;
                                        const cb = constBits(f, ub, target_ty) orelse return false;
                                        return ca == cb;
                                    }
                                    fn sameCmpAndConst(f: *const Func, lhs: InstId, rhs: InstId, val: InstId, const_id: InstId, ty: ScalarType) bool {
                                        const cv = constBits(f, const_id, ty) orelse return false;
                                        if (sameBits(f, lhs, val, ty)) {
                                            if (constBits(f, rhs, ty)) |rv| return rv == cv;
                                        }
                                        if (sameBits(f, rhs, val, ty)) {
                                            if (constBits(f, lhs, ty)) |lv| return lv == cv;
                                        }
                                        return false;
                                    }
                                };
                                if (cc == .ne and sel_helpers.sameCmpAndConst(self.func, ia, ib, cur_t, cur_f, inst.ty)) {
                                    return cur_t;
                                } else if (cc == .eq and sel_helpers.sameCmpAndConst(self.func, ia, ib, cur_f, cur_t, inst.ty)) {
                                    return cur_f;
                                }
                            }
                        }
                    }
                }
                // `select(c1, c2, false)` on `.i1` is `bit_and(c1, c2)`, exposing
                // disjoint bitfield conjunctions to `tryFuseDisjointBitfieldAnd`.
                if (inst.ty == .i1) {
                    const cur_c = inst.data.select.cond;
                    const cur_t = inst.data.select.t;
                    const cur_f = inst.data.select.f;
                    const cf_i = self.func.instConst(cur_f);
                    if (cf_i.op == .iconst and cf_i.data.imm64 == 0) {
                        inst.op = .bit_and;
                        inst.data = .{ .bin = .{ .a = cur_c, .b = cur_t } };
                        self.stats.insts_simplified += 1;
                        return try self.trySimplify(bb, idx, iid);
                    }
                }
            },
            else => {},
        }
        return null;
    }

    /// Recognizes the standard 4-byte big-endian u32 load assembly idiom within a single
    /// basic block on little-endian targets:
    ///   `(zext(load8(p + 0)) << 24) | (zext(load8(p + 1)) << 16) | (zext(load8(p + 2)) << 8) | zext(load8(p + 3))`
    /// (in any associative `|` tree order) with no intervening memory writes/barriers between
    /// the earliest byte load and `iid`, and replaces it with `bswap(load32(p))`.
    /// Marks the 4 replaced byte loads in `subsumed_loads` so pure DCE deletes them if dead
    /// (safe because `load32(p)` unconditionally accesses the exact same 4 bytes `[p..p+4)`).
    fn tryFoldBeLoad32(self: *GvnCtx, bb: BlockId, idx: *usize, iid: InstId) Allocator.Error!bool {
        if (self.func.target.endian != .little) return false;
        const inst = self.func.instConst(iid);
        if (inst.ty != .i32 or inst.op != .bit_or) return false;

        // Collect up to 4 associative `.bit_or` leaves.
        var leaves: [4]InstId = undefined;
        var leaf_count: usize = 0;
        var work: [8]InstId = undefined;
        var work_len: usize = 0;
        work[0] = inst.data.bin.a;
        work[1] = inst.data.bin.b;
        work_len = 2;

        while (work_len > 0) {
            work_len -= 1;
            const cur_id = work[work_len];
            const cur = self.func.instConst(cur_id);
            if (cur.op == .bit_or and cur.ty == .i32 and cur.block == bb) {
                if (work_len + 2 > work.len) return false;
                work[work_len] = cur.data.bin.a;
                work[work_len + 1] = cur.data.bin.b;
                work_len += 2;
            } else {
                if (leaf_count >= 4) return false;
                leaves[leaf_count] = cur_id;
                leaf_count += 1;
            }
        }
        if (leaf_count != 4) return false;

        // Match each leaf to one of the 4 big-endian byte lanes:
        // lane 0 -> shift 24 (p+0), lane 1 -> shift 16 (p+1), lane 2 -> shift 8 (p+2), lane 3 -> shift 0 (p+3).
        var lane_loads: [4]InstId = @splat(.none);
        var lane_addrs: [4]CanonAddr = undefined;
        for (leaves) |leaf_id| {
            const leaf = self.func.instConst(leaf_id);
            var zext_id = leaf_id;
            var shift: u64 = 0;
            if (leaf.op == .shl) {
                const sh_i = self.func.instConst(leaf.data.bin.b);
                if (sh_i.op != .iconst) return false;
                shift = sh_i.data.imm64;
                if (shift != 8 and shift != 16 and shift != 24) return false;
                zext_id = leaf.data.bin.a;
            }
            const zx = self.func.instConst(zext_id);
            if (zx.op != .zext or zx.ty != .i32) return false;
            const ld_id = zx.data.un.a;
            const ld = self.func.instConst(ld_id);
            if (ld.op != .load or ld.ty != .i8 or ld.block != bb) return false;
            if (ld.data.load.flags.is_volatile or ld.data.load.flags.is_atomic) return false;

            const lane: usize = switch (shift) {
                24 => 0,
                16 => 1,
                8 => 2,
                0 => 3,
                else => return false,
            };
            if (lane_loads[lane] != .none) return false;
            lane_loads[lane] = ld_id;
            lane_addrs[lane] = canonicalMemAddr(self.func, ld.data.load.ptr, ld.data.load.off);
        }

        // Verify all 4 addresses are contiguous: `addr[k] == addr[0] + k`.
        const a0 = lane_addrs[0];
        for (1..4) |k| {
            if (!lane_addrs[k].sameBase(a0)) return false;
            const expected_off = std.math.add(i64, a0.off, @as(i64, @intCast(k))) catch return false;
            if (lane_addrs[k].off != expected_off) return false;
        }

        // Find earliest byte load position in `bb` and verify no intervening memory writes/barriers
        // between it and `idx.*`.
        const blk_insts = self.func.blockConst(bb).insts.items;
        var min_pos: usize = idx.*;
        var found_loads: usize = 0;
        for (blk_insts[0..idx.*], 0..) |bi_id, pos| {
            for (lane_loads) |ld_id| {
                if (bi_id == ld_id) {
                    if (pos < min_pos) min_pos = pos;
                    found_loads += 1;
                    break;
                }
            }
        }
        if (found_loads != 4) return false;

        for (blk_insts[min_pos..idx.*]) |mid_id| {
            const mid = self.func.instConst(mid_id);
            switch (mid.op) {
                .store, .call, .call_indirect, .memcpy, .memmove, .memset, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => return false,
                .load => if (mid.data.load.flags.is_volatile or mid.data.load.flags.is_atomic) return false,
                .vload_ext => if (mid.data.vload_ext.flags.is_volatile or mid.data.vload_ext.flags.is_atomic) return false,
                else => {},
            }
        }

        // Emit unaligned 32-bit load at `lane_loads[0]`'s address and rewrite `iid` to `bswap32`,
        // refusing to widen across `.shared` or mixed address spaces.
        const ld0 = self.func.instConst(lane_loads[0]).data.load;
        if (ld0.flags.addr_space == .shared) return false;
        for (1..4) |k| {
            if (self.func.instConst(lane_loads[k]).data.load.flags.addr_space != ld0.flags.addr_space) {
                return false;
            }
        }
        var ld32_flags = ir.MemFlags.fromAlign(1);
        ld32_flags.addr_space = ld0.flags.addr_space;
        const ld32 = try self.insertInstBefore(bb, idx, .load, .i32, .{
            .load = .{
                .ptr = ld0.ptr,
                .off = ld0.off,
                .flags = ld32_flags,
            },
        });
        const cur = self.func.instPtr(iid);
        cur.op = .bswap;
        cur.data = .{ .un = .{ .a = ld32 } };
        for (lane_loads) |ld_id| {
            self.subsumed_loads.items[ld_id.index()] = true;
        }
        self.stats.insts_simplified += 1;
        return true;
    }

    /// Recognizes `(x << k) | (x >> (W - k))` (or `+` / `^`, in either order) for
    /// 8/16/32/64-bit integers and folds to `.rotl(x, k)`.
    fn tryFoldRotate(self: *GvnCtx, iid: InstId, a_id: InstId, b_id: InstId) Allocator.Error!bool {
        const inst = self.func.instConst(iid);
        const bits = inst.ty.bitSize(self.func.target);
        if (bits != 8 and bits != 16 and bits != 32 and bits != 64) return false;
        const a_i = self.func.instConst(a_id);
        const b_i = self.func.instConst(b_id);

        const shl_inst, const shr_inst = if (a_i.op == .shl and b_i.op == .shr_u)
            .{ a_i, b_i }
        else if (a_i.op == .shr_u and b_i.op == .shl)
            .{ b_i, a_i }
        else
            return false;

        if (shl_inst.data.bin.a != shr_inst.data.bin.a) return false;
        const k_left = self.func.instConst(shl_inst.data.bin.b);
        const k_right = self.func.instConst(shr_inst.data.bin.b);
        if (k_left.op != .iconst or k_right.op != .iconst) return false;
        if (k_left.data.imm64 == 0 or k_left.data.imm64 >= bits) return false;
        if (k_right.data.imm64 == 0 or k_right.data.imm64 >= bits) return false;
        if (k_left.data.imm64 + k_right.data.imm64 != bits) return false;

        const x = shl_inst.data.bin.a;
        const rot_amt = shl_inst.data.bin.b;
        const m = self.func.instPtr(iid);
        m.op = .rotl;
        m.data = .{ .bin = .{ .a = x, .b = rot_amt } };
        self.stats.insts_simplified += 1;
        return true;
    }

    /// Fuses `bit_and(c1, c2)` on `.i1` when `c1` and `c2` test disjoint bitfields
    /// of the same integer `x`:
    ///   `((x & m1) == v1) & ((x & m2) == v2)` with `(m1 & m2) == 0`
    ///   -> `(x & (m1 | m2)) == (v1 | v2)` (or `x == (v1 | v2)` when `m1 | m2 == typeMask`).
    /// For `std.hash_map.Metadata`, turns `isUsed() and fingerprint == fp` into a single
    /// byte compare `m == (fp | 0x80)` where `fp | 0x80` is loop-invariant for LICM!
    fn tryFuseDisjointBitfieldAnd(
        self: *GvnCtx,
        bb: BlockId,
        idx: *usize,
        iid: InstId,
        a_id: InstId,
        b_id: InstId,
    ) Allocator.Error!bool {
        const target = self.func.target;
        const bf1 = matchBitfieldEq(self.func, a_id, target) orelse return false;
        const bf2 = matchBitfieldEq(self.func, b_id, target) orelse return false;
        if (bf1.base != bf2.base or bf1.ty != bf2.ty) return false;
        if ((bf1.mask & bf2.mask) != 0) return false;

        const full = typeMask(bf1.ty, target) orelse return false;
        const combined_mask = (bf1.mask | bf2.mask) & full;
        if (combined_mask == 0) return false;

        const rhs_id: InstId = if (bf1.val == .none and bf2.val == .none)
            try self.getOrCreateHoistedIconst(bf1.ty, (bf1.const_val | bf2.const_val) & full)
        else if (bf1.val == .none) blk: {
            const k = bf1.const_val & full;
            if (k == 0) break :blk bf2.val;
            const kc = try self.getOrCreateHoistedIconst(bf1.ty, k);
            break :blk try self.insertInstBefore(bb, idx, .bit_or, bf1.ty, .{ .bin = .{ .a = bf2.val, .b = kc } });
        } else if (bf2.val == .none) blk: {
            const k = bf2.const_val & full;
            if (k == 0) break :blk bf1.val;
            const kc = try self.getOrCreateHoistedIconst(bf1.ty, k);
            break :blk try self.insertInstBefore(bb, idx, .bit_or, bf1.ty, .{ .bin = .{ .a = bf1.val, .b = kc } });
        } else try self.insertInstBefore(bb, idx, .bit_or, bf1.ty, .{ .bin = .{ .a = bf1.val, .b = bf2.val } });

        const lhs_id: InstId = if (combined_mask == full)
            bf1.base
        else blk: {
            const mc = try self.getOrCreateHoistedIconst(bf1.ty, combined_mask);
            break :blk try self.insertInstBefore(bb, idx, .bit_and, bf1.ty, .{ .bin = .{ .a = bf1.base, .b = mc } });
        };

        const m = self.func.instPtr(iid);
        m.op = .icmp;
        m.data = .{ .icmp = .{ .cond = .eq, .a = lhs_id, .b = rhs_id } };
        self.stats.insts_simplified += 1;
        return true;
    }

    /// Cancels double negation across wrapping left-shift and multiply:
    ///   `-( (-x) << k )` -> `x << k`
    ///   `-( (-x) *  c )` -> `x *  c` (or `c * (-x)`)
    ///   `-( ((-x) * m) << k )` -> `(x * m) << k` (post-`{3,5,9}*2^k` split)
    /// Exact modulo `2^W` for all integer widths including `minInt`.
    fn trySimplifyDoubleNeg(
        self: *GvnCtx,
        bb: BlockId,
        idx: *usize,
        iid: InstId,
        operand_id: InstId,
        mask: u64,
    ) Allocator.Error!bool {
        _ = mask;
        const op_i = self.func.instConst(operand_id);
        if (op_i.op == .shl) {
            const sh_lhs = op_i.data.bin.a;
            const sh_amt = op_i.data.bin.b;
            if (matchNegated(self.func, sh_lhs)) |x_id| {
                const m = self.func.instPtr(iid);
                m.op = .shl;
                m.data = .{ .bin = .{ .a = x_id, .b = sh_amt } };
                self.stats.insts_simplified += 1;
                return true;
            }
            const inner = self.func.instConst(sh_lhs);
            if (inner.op == .mul) {
                const ia = inner.data.bin.a;
                const ib = inner.data.bin.b;
                const ty = inner.ty;
                if (matchNegated(self.func, ia)) |x_id| {
                    const new_mul = try self.insertInstBefore(bb, idx, .mul, ty, .{ .bin = .{ .a = x_id, .b = ib } });
                    const m = self.func.instPtr(iid);
                    m.op = .shl;
                    m.data = .{ .bin = .{ .a = new_mul, .b = sh_amt } };
                    self.stats.insts_simplified += 1;
                    return true;
                }
                if (matchNegated(self.func, ib)) |x_id| {
                    const new_mul = try self.insertInstBefore(bb, idx, .mul, ty, .{ .bin = .{ .a = x_id, .b = ia } });
                    const m = self.func.instPtr(iid);
                    m.op = .shl;
                    m.data = .{ .bin = .{ .a = new_mul, .b = sh_amt } };
                    self.stats.insts_simplified += 1;
                    return true;
                }
            }
        } else if (op_i.op == .mul) {
            const a_id = op_i.data.bin.a;
            const b_id = op_i.data.bin.b;
            if (matchNegated(self.func, a_id)) |x_id| {
                const m = self.func.instPtr(iid);
                m.op = .mul;
                m.data = .{ .bin = .{ .a = x_id, .b = b_id } };
                self.stats.insts_simplified += 1;
                return true;
            }
            if (matchNegated(self.func, b_id)) |x_id| {
                const m = self.func.instPtr(iid);
                m.op = .mul;
                m.data = .{ .bin = .{ .a = x_id, .b = a_id } };
                self.stats.insts_simplified += 1;
                return true;
            }
        }
        return false;
    }
};

/// Returns true iff `id` is a compile-time zero/null pointer constant (`iconst 0` or
/// `int_to_ptr(iconst 0)`).
fn isNullPtrConst(func: *const Func, id: InstId) bool {
    const inst = func.instConst(id);
    if (inst.op == .iconst and inst.data.imm64 == 0) return true;
    if (inst.op == .int_to_ptr) {
        const inner = func.instConst(inst.data.un.a);
        return inner.op == .iconst and inner.data.imm64 == 0;
    }
    return false;
}

/// Returns the un-negated base `x` if `id` is `neg(x)` or `sub(iconst 0, x)`.
fn matchNegated(func: *const Func, id: InstId) ?InstId {
    const inst = func.instConst(id);
    if (inst.op == .neg) return inst.data.un.a;
    if (inst.op == .sub) {
        const lhs = func.instConst(inst.data.bin.a);
        const mask = typeMask(inst.ty, func.target) orelse return null;
        if (lhs.op == .iconst and (lhs.data.imm64 & mask) == 0) {
            return inst.data.bin.b;
        }
    }
    return null;
}

const ScaledTerm = struct {
    base: InstId,
    factor: u64,
    scaled: bool,
};

/// Matches `x` (factor 1), `mul(x, c)`, `shl(x, k)`, or `shl(mul(x, m), k)` so `add` can
/// fold matching linear terms (`x*8 + x*112 -> x*120`) even after `{3,5,9}*2^k` splitting.
fn matchScaledTerm(func: *const Func, id: InstId, target: ir.TargetConfig) ?ScaledTerm {
    const inst = func.instConst(id);
    const mask = typeMask(inst.ty, target) orelse return null;
    const bits = inst.ty.bitSize(target);
    if (inst.op == .mul) {
        const rhs = func.instConst(inst.data.bin.b);
        if (rhs.op == .iconst) {
            return .{ .base = inst.data.bin.a, .factor = rhs.data.imm64 & mask, .scaled = true };
        }
    } else if (inst.op == .shl) {
        const rhs = func.instConst(inst.data.bin.b);
        if (rhs.op == .iconst and rhs.data.imm64 < bits) {
            const sh_fac: u64 = (@as(u64, 1) << @intCast(rhs.data.imm64)) & mask;
            const inner = func.instConst(inst.data.bin.a);
            if (inner.op == .mul) {
                const i_rhs = func.instConst(inner.data.bin.b);
                if (i_rhs.op == .iconst) {
                    return .{
                        .base = inner.data.bin.a,
                        .factor = (i_rhs.data.imm64 *% sh_fac) & mask,
                        .scaled = true,
                    };
                }
            }
            return .{ .base = inst.data.bin.a, .factor = sh_fac, .scaled = true };
        }
    }
    return .{ .base = id, .factor = 1, .scaled = false };
}

/// Targeted cold-merge Load-PRE for 2-predecessor diamond merges (`GetCurrentTransactionId`,
/// `HeapTupleSatisfiesUpdate`): when merge block `M` loads a non-volatile address `addr`
/// before any memory barrier/store in `M`, predecessor `P_hot` already has an available value
/// `v_hot` for the exact same `(CanonAddr, size, ty, addr_space)`, and `P_cold` has `M` as
/// its sole successor (`.jmp M`), hoists a reload `v_cold = load addr` to the end of `P_cold`,
/// threads `(v_hot, v_cold)` through a new block parameter on `M`, and replaces `ld` in `M`.
fn runColdMergeLoadPre(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    stats: *Stats,
) Allocator.Error!void {
    if (cfg.rpo.len < 3) return;
    const is_ptr32 = func.target.ptr_bits == 32;
    const num_orig_insts = func.insts.items.len;
    var replace = try gpa.alloc(InstId, num_orig_insts);
    defer gpa.free(replace);
    @memset(replace, .none);
    var removed = try gpa.alloc(bool, num_orig_insts);
    defer gpa.free(removed);
    @memset(removed, false);
    var any_changed = false;

    for (cfg.rpo) |bb| {
        if (bb.index() == 0) continue;
        const preds = cfg.preds(bb);
        if (preds.len != 2 or preds[0] == preds[1] or preds[0] == bb or preds[1] == bb) continue;

        const m_insts = func.blockConst(bb).insts.items;
        for (m_insts) |ld_id| {
            // Never reconsider a newly hoisted `v_cold` load inserted into a later RPO block.
            if (ld_id.index() >= num_orig_insts) continue;
            const ld_inst = func.instConst(ld_id);
            switch (ld_inst.op) {
                .load => {},
                .store,
                .call,
                .call_indirect,
                .call_ret2,
                .tls_addr,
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
                .trap,
                .unreach,
                .div_s,
                .div_u,
                .rem_s,
                .rem_u,
                .float_to_int_s,
                .float_to_int_u,
                .vload_ext,
                => break,
                else => continue,
            }
            const ld = ld_inst.data.load;
            if (ld.flags.is_volatile or ld.flags.is_atomic) break;
            if (ld.flags.addr_space != .generic) break;
            const ld_ty = ld_inst.ty;
            const ld_size: i64 = @intCast(ld_ty.byteSize(func.target));
            if (ld_size <= 0) break;
            const ld_addr = canonicalMemAddr(func, ld.ptr, ld.off);
            const ptr_bb = func.instConst(ld.ptr).block;
            if (ptr_bb == .none or ptr_bb == bb) break;

            // Try both predecessor orderings `(p_hot, p_cold)`.
            var hoisted_this_load = false;
            const orders = [2][2]BlockId{ .{ preds[0], preds[1] }, .{ preds[1], preds[0] } };
            for (orders) |ord| {
                const p_hot = ord[0];
                const p_cold = ord[1];
                const cold_term_id = func.blockConst(p_cold).terminator() orelse continue;
                const cold_term_op = func.instConst(cold_term_id).op;
                if (cold_term_op != .jmp or func.instConst(cold_term_id).data.jmp.target != bb) continue;
                const hot_term_id = func.blockConst(p_hot).terminator() orelse continue;
                const hot_term_op = func.instConst(hot_term_id).op;
                if (hot_term_op != .jmp and hot_term_op != .br_if) continue;
                if (!cfg.dominates(ptr_bb, p_cold) or !cfg.dominates(ptr_bb, p_hot)) continue;

                // Scan `p_hot` backwards for an available load/store of the exact same address.
                var v_hot: InstId = .none;
                const h_insts = func.blockConst(p_hot).insts.items;
                var hi: usize = h_insts.len;
                while (hi > 0) {
                    hi -= 1;
                    const h_id = h_insts[hi];
                    const h_i = func.instConst(h_id);
                    switch (h_i.op) {
                        .load => {
                            const hl = h_i.data.load;
                            if (hl.flags.is_volatile or hl.flags.is_atomic) break;
                            if (hl.flags.addr_space == ld.flags.addr_space and h_i.ty == ld_ty) {
                                const h_addr = canonicalMemAddr(func, hl.ptr, hl.off);
                                if (h_addr.eql(ld_addr)) {
                                    v_hot = if (h_id.index() < replace.len and replace[h_id.index()] != .none)
                                        replace[h_id.index()]
                                    else
                                        h_id;
                                    break;
                                }
                            }
                        },
                        .store => {
                            const hs = h_i.data.store;
                            if (hs.flags.is_volatile or hs.flags.is_atomic) break;
                            const hs_ty = func.instConst(hs.val).ty;
                            const hs_size: i64 = @intCast(hs_ty.byteSize(func.target));
                            const hs_addr = canonicalMemAddr(func, hs.ptr, hs.off);
                            if (hs_addr.eql(ld_addr) and hs_size == ld_size and hs_ty == ld_ty and hs.flags.addr_space == ld.flags.addr_space) {
                                v_hot = if (hs.val.index() < replace.len and replace[hs.val.index()] != .none)
                                    replace[hs.val.index()]
                                else
                                    hs.val;
                                break;
                            }
                            if (!CanonAddr.isProvenDisjoint(ld_addr, ld_size, hs_addr, hs_size, is_ptr32)) break;
                        },
                        .call, .call_indirect, .call_ret2, .tls_addr, .memcpy, .memmove, .memset, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .asm_barrier, .a64_isb, .a64_capture_context => break,
                        else => {},
                    }
                }
                if (v_hot == .none) continue;

                // Sound: hoist `v_cold = load addr` right before `p_cold`'s sole `.jmp bb`,
                // append a block param `phi` to `bb`, and thread `(v_hot, v_cold)`.
                const v_cold = InstId.fromIndex(@intCast(func.insts.items.len));
                try func.insts.append(gpa, .{
                    .op = .load,
                    .ty = ld_ty,
                    .block = p_cold,
                    .data = .{ .load = ld },
                });
                const cold_blk = func.blockPtr(p_cold);
                try cold_blk.insts.insert(gpa, cold_blk.insts.items.len - 1, v_cold);

                const phi = try func.addBlockParam(gpa, bb, ld_ty);

                // Append `v_cold` to `p_cold`'s `.jmp` args.
                {
                    const old_range = func.instConst(cold_term_id).data.jmp.args;
                    const old_args = func.extraInsts(old_range);
                    const new_args = try gpa.alloc(InstId, old_args.len + 1);
                    defer gpa.free(new_args);
                    @memcpy(new_args[0..old_args.len], old_args);
                    new_args[old_args.len] = v_cold;
                    func.instPtr(cold_term_id).data.jmp.args = try func.addInstList(gpa, new_args);
                }

                // Append `v_hot` to every edge from `p_hot` targeting `bb`.
                if (hot_term_op == .jmp) {
                    const old_range = func.instConst(hot_term_id).data.jmp.args;
                    const old_args = func.extraInsts(old_range);
                    const new_args = try gpa.alloc(InstId, old_args.len + 1);
                    defer gpa.free(new_args);
                    @memcpy(new_args[0..old_args.len], old_args);
                    new_args[old_args.len] = v_hot;
                    func.instPtr(hot_term_id).data.jmp.args = try func.addInstList(gpa, new_args);
                } else {
                    const payload = func.instConst(hot_term_id).data.br_if.payload;
                    const br = func.getBrIf(payload);
                    if (br.then_bb == bb) {
                        const old_args = func.extraInsts(br.then_args);
                        const new_args = try gpa.alloc(InstId, old_args.len + 1);
                        defer gpa.free(new_args);
                        @memcpy(new_args[0..old_args.len], old_args);
                        new_args[old_args.len] = v_hot;
                        const nr = try func.addInstList(gpa, new_args);
                        func.extra.items[payload + 1] = nr.start;
                        func.extra.items[payload + 2] = nr.len;
                    }
                    if (br.else_bb == bb) {
                        const old_args = func.extraInsts(br.else_args);
                        const new_args = try gpa.alloc(InstId, old_args.len + 1);
                        defer gpa.free(new_args);
                        @memcpy(new_args[0..old_args.len], old_args);
                        new_args[old_args.len] = v_hot;
                        const nr = try func.addInstList(gpa, new_args);
                        func.extra.items[payload + 4] = nr.start;
                        func.extra.items[payload + 5] = nr.len;
                    }
                }

                if (ld_id.index() < replace.len) {
                    replace[ld_id.index()] = phi;
                    removed[ld_id.index()] = true;
                }
                stats.gvn_hits += 1;
                any_changed = true;
                hoisted_this_load = true;
                break;
            }
            // Stop scanning `bb` after any non-hoisted load so later loads can never be
            // speculatively hoisted past a potentially-faulting earlier dereference.
            if (!hoisted_this_load) break;
        }
    }

    if (!any_changed) return;
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            if (iid.index() < removed.len and removed[iid.index()]) continue;
            simplify_cfg.rewriteOperands(func, iid, replace);
        }
    }
    for (cfg.rpo) |bid| {
        const blk = func.blockPtr(bid);
        var w: usize = 0;
        for (blk.insts.items) |iid| {
            if (iid.index() < removed.len and removed[iid.index()]) {
                func.instPtr(iid).block = .none;
            } else {
                blk.insts.items[w] = iid;
                w += 1;
            }
        }
        blk.insts.items.len = w;
    }
}

/// Canonical description of a bitfield equality test `(base & mask) == expected`.
/// When `val == .none`, `expected` is the constant `const_val` (proven `(const_val & ~mask) == 0`).
/// Otherwise `expected` is the dynamic SSA value `val`, proven to have `(knownPossibleOneBits(val) & ~mask) == 0`.
pub const BitfieldEq = struct {
    base: InstId,
    ty: ScalarType,
    mask: u64,
    val: InstId,
    const_val: u64,
};

/// Matches `.i1` conditions testing a bitfield of an 8..64-bit integer `base`:
/// - `icmp eq (bit_and(x, m), k)` or `icmp eq (bit_and(x, m), v)` (with `v` proven inside `m`)
/// - `icmp ne (bit_and(x, 1<<b), 0)` (single-bit non-zero test)
/// - `icmp slt/sge (x, 0)` and `icmp uge/ult (x, 1<<(W-1))` (MSB sign-bit test)
/// - `icmp eq (shr_u(x, s), k)` and `icmp ne (shr_u(x, W-1), 0)`
/// - `trunc(.i1, shr_u(x, s))`, `trunc(.i1, x)`, and `bit_not` of single-bit tests.
pub fn matchBitfieldEq(func: *const Func, cond_id: InstId, target: ir.TargetConfig) ?BitfieldEq {
    const inst = func.instConst(cond_id);
    if (inst.ty != .i1) return null;

    switch (inst.op) {
        .trunc => {
            const src_id = inst.data.un.a;
            const src = func.instConst(src_id);
            const bits = src.ty.bitSize(target);
            if (bits < 8 or bits > 64) return null;
            if (src.op == .shr_u) {
                const sh_i = func.instConst(src.data.bin.b);
                if (sh_i.op == .iconst and sh_i.data.imm64 < bits) {
                    const bit: u64 = @as(u64, 1) << @intCast(sh_i.data.imm64);
                    return .{ .base = src.data.bin.a, .ty = src.ty, .mask = bit, .val = .none, .const_val = bit };
                }
            }
            return .{ .base = src_id, .ty = src.ty, .mask = 1, .val = .none, .const_val = 1 };
        },
        .bit_not => {
            const inner = matchBitfieldEq(func, inst.data.un.a, target) orelse return null;
            if (inner.val == .none and std.math.isPowerOfTwo(inner.mask)) {
                return .{
                    .base = inner.base,
                    .ty = inner.ty,
                    .mask = inner.mask,
                    .val = .none,
                    .const_val = inner.const_val ^ inner.mask,
                };
            }
            return null;
        },
        .icmp => {
            var cond = inst.data.icmp.cond;
            var a_id = inst.data.icmp.a;
            var b_id = inst.data.icmp.b;
            const ty = func.instConst(a_id).ty;
            const bits = ty.bitSize(target);
            if (bits < 8 or bits > 64) return null;
            const full = typeMask(ty, target) orelse return null;
            const msb: u64 = @as(u64, 1) << @intCast(bits - 1);

            if (func.instConst(a_id).op == .iconst and func.instConst(b_id).op != .iconst) {
                std.mem.swap(InstId, &a_id, &b_id);
                cond = cond.swap();
            }
            const a_i = func.instConst(a_id);
            const b_i = func.instConst(b_id);

            if (b_i.op == .iconst) {
                const k = b_i.data.imm64 & full;
                switch (cond) {
                    .slt => if (k == 0) return .{ .base = a_id, .ty = ty, .mask = msb, .val = .none, .const_val = msb },
                    .sge => if (k == 0) return .{ .base = a_id, .ty = ty, .mask = msb, .val = .none, .const_val = 0 },
                    .uge => if (k == msb) return .{ .base = a_id, .ty = ty, .mask = msb, .val = .none, .const_val = msb },
                    .ult => if (k == msb) return .{ .base = a_id, .ty = ty, .mask = msb, .val = .none, .const_val = 0 },
                    .ne => {
                        if (k == 0) {
                            if (matchAndConst(func, a_id, full)) |ac| {
                                if (std.math.isPowerOfTwo(ac.mask)) {
                                    return .{ .base = ac.base, .ty = ty, .mask = ac.mask, .val = .none, .const_val = ac.mask };
                                }
                            } else if (a_i.op == .shr_u) {
                                const sh_i = func.instConst(a_i.data.bin.b);
                                if (sh_i.op == .iconst and sh_i.data.imm64 == bits - 1) {
                                    return .{ .base = a_i.data.bin.a, .ty = ty, .mask = msb, .val = .none, .const_val = msb };
                                }
                            }
                        }
                    },
                    .eq => {
                        if (matchAndConst(func, a_id, full)) |ac| {
                            if (ac.mask != 0 and (k & ~ac.mask) == 0) {
                                return .{ .base = ac.base, .ty = ty, .mask = ac.mask, .val = .none, .const_val = k };
                            }
                        } else if (a_i.op == .shr_u) {
                            const sh_i = func.instConst(a_i.data.bin.b);
                            if (sh_i.op == .iconst and sh_i.data.imm64 < bits) {
                                const sh: u6 = @intCast(sh_i.data.imm64);
                                const max_k = full >> sh;
                                if (k <= max_k) {
                                    return .{
                                        .base = a_i.data.bin.a,
                                        .ty = ty,
                                        .mask = max_k << sh,
                                        .val = .none,
                                        .const_val = k << sh,
                                    };
                                }
                            }
                        }
                    },
                    else => {},
                }
                return null;
            }

            // Dynamic RHS/LHS: `icmp eq (bit_and(x, m), v)` where `v` is proven to have no 1-bits outside `m`.
            if (cond == .eq) {
                if (matchAndConst(func, a_id, full)) |ac| {
                    if (ac.mask != 0 and (knownPossibleOneBits(func, b_id, target, 4) & ~ac.mask) == 0) {
                        return .{ .base = ac.base, .ty = ty, .mask = ac.mask, .val = b_id, .const_val = 0 };
                    }
                }
                if (matchAndConst(func, b_id, full)) |ac| {
                    if (ac.mask != 0 and (knownPossibleOneBits(func, a_id, target, 4) & ~ac.mask) == 0) {
                        return .{ .base = ac.base, .ty = ty, .mask = ac.mask, .val = a_id, .const_val = 0 };
                    }
                }
            }
            return null;
        },
        else => return null,
    }
}

fn matchAndConst(func: *const Func, id: InstId, full: u64) ?struct { base: InstId, mask: u64 } {
    const inst = func.instConst(id);
    if (inst.op != .bit_and) return null;
    const b_i = func.instConst(inst.data.bin.b);
    if (b_i.op == .iconst) return .{ .base = inst.data.bin.a, .mask = b_i.data.imm64 & full };
    const a_i = func.instConst(inst.data.bin.a);
    if (a_i.op == .iconst) return .{ .base = inst.data.bin.b, .mask = a_i.data.imm64 & full };
    return null;
}

/// Returns a conservative bitmask of bits that MAY be 1 in `id` (0 bits are proven zero).
fn knownPossibleOneBits(func: *const Func, id: InstId, target: ir.TargetConfig, depth: u8) u64 {
    const inst = func.instConst(id);
    const full = typeMask(inst.ty, target) orelse return std.math.maxInt(u64);
    if (depth == 0) return full;
    return switch (inst.op) {
        .iconst => inst.data.imm64 & full,
        .bit_and => knownPossibleOneBits(func, inst.data.bin.a, target, depth - 1) &
            knownPossibleOneBits(func, inst.data.bin.b, target, depth - 1),
        .bit_or, .bit_xor => (knownPossibleOneBits(func, inst.data.bin.a, target, depth - 1) |
            knownPossibleOneBits(func, inst.data.bin.b, target, depth - 1)) & full,
        .select => (knownPossibleOneBits(func, inst.data.select.t, target, depth - 1) |
            knownPossibleOneBits(func, inst.data.select.f, target, depth - 1)) & full,
        .zext => knownPossibleOneBits(func, inst.data.un.a, target, depth - 1) & full,
        .trunc => knownPossibleOneBits(func, inst.data.un.a, target, depth - 1) & full,
        .shl => blk: {
            const b_i = func.instConst(inst.data.bin.b);
            if (b_i.op != .iconst) break :blk full;
            const bits = inst.ty.bitSize(target);
            if (bits == 0 or bits > 64 or b_i.data.imm64 >= bits) break :blk full;
            const sh: u6 = @intCast(b_i.data.imm64);
            break :blk (knownPossibleOneBits(func, inst.data.bin.a, target, depth - 1) << sh) & full;
        },
        .shr_u => blk: {
            const b_i = func.instConst(inst.data.bin.b);
            if (b_i.op != .iconst) break :blk full;
            const bits = inst.ty.bitSize(target);
            if (bits == 0 or bits > 64 or b_i.data.imm64 >= bits) break :blk full;
            const sh: u6 = @intCast(b_i.data.imm64);
            break :blk (knownPossibleOneBits(func, inst.data.bin.a, target, depth - 1) >> sh) & full;
        },
        // `clz`/`ctz`/`popcnt` on an N-bit integer produces a count in `0..=N`.
        // The tightest bitmask covering `0..=N` is `(1 << (64 - @clz(N))) - 1`
        // (e.g. `0x0f` for 8-bit, `0x1f` for 16-bit, `0x3f` for 32-bit, `0x7f` for 64-bit),
        // eliminating redundant post-`lzcnt`/`tzcnt`/`popcnt` masks while preserving bit 6 for i64.
        .clz, .ctz, .popcnt => blk: {
            const bits = inst.ty.bitSize(target);
            if (bits == 0 or bits > 64) break :blk full;
            const width: u6 = @intCast(64 - @clz(@as(u64, bits)));
            break :blk ((@as(u64, 1) << width) - 1) & full;
        },
        else => full,
    };
}

fn runPureDce(gpa: Allocator, func: *Func, cfg: *const Cfg, subsumed_loads: []const bool, stats: *Stats) Allocator.Error!void {
    const use_counts = try gpa.alloc(u32, func.insts.items.len);
    defer gpa.free(use_counts);

    var round: usize = 0;
    while (round < 8) : (round += 1) {
        @memset(use_counts, 0);
        for (func.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                const Counter = struct {
                    c: []u32,
                    fn visit(s: *@This(), ref: InstId) error{}!void {
                        s.c[ref.index()] +|= 1;
                    }
                };
                var c: Counter = .{ .c = use_counts };
                func.forEachOperand(inst, &c, error{}, Counter.visit) catch unreachable;
            }
        }

        var removed_any = false;
        for (cfg.rpo) |bid| {
            const blk = func.blockPtr(bid);
            var write_i: usize = 0;
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                const is_subsumed = iid.index() < subsumed_loads.len and subsumed_loads[iid.index()];
                if (use_counts[iid.index()] == 0 and (isPureForDce(inst.op) or is_subsumed or isDeadInBoundsStackLoad(func, inst))) {
                    func.instPtr(iid).block = .none;
                    stats.dce_removed += 1;
                    removed_any = true;
                } else {
                    blk.insts.items[write_i] = iid;
                    write_i += 1;
                }
            }
            blk.insts.items.len = write_i;
        }
        if (!removed_any) break;
    }
}

/// Returns true iff `inst` is a non-volatile, non-atomic `.load` strictly inside a local stack
/// slot (`stack_addr` or `ptr_add(stack_addr, iconst)` base). Such loads cannot fault or observe
/// side effects, so dead-eliminating them is sound and unlocks subsequent `mem2reg` promotion of
/// the slot (e.g. dead scalar `array_elem_val` loads left behind after `aggregate_init` vector-load
/// fast paths).
fn isDeadInBoundsStackLoad(func: *const Func, inst: *const Inst) bool {
    if (inst.op != .load) return false;
    const ld = inst.data.load;
    if (ld.flags.is_volatile or ld.flags.is_atomic) return false;
    var base = func.instConst(ld.ptr);
    var extra_off: i64 = ld.off;
    if (base.op == .ptr_add) {
        const rhs = func.instConst(base.data.bin.b);
        if (rhs.op != .iconst) return false;
        extra_off = std.math.add(i64, extra_off, @bitCast(rhs.data.imm64)) catch return false;
        base = func.instConst(base.data.bin.a);
    }
    if (base.op != .stack_addr) return false;
    const so = base.data.slot_off;
    const total_off = std.math.add(i64, @as(i64, so.off), extra_off) catch return false;
    if (total_off < 0) return false;
    const slot = func.slots.items[so.slot.index()];
    const load_bytes: u64 = inst.ty.byteSize(func.target);
    const end_off = std.math.add(u64, @intCast(total_off), load_bytes) catch return false;
    return end_off <= slot.size;
}

/// Replaces any `.ptr` block parameter `p_i` of block `B` where EVERY incoming edge
/// passes `ptr_add(inv_base, arg_j)` or `ptr_add(inv_base, shl(arg_j, k))` (`1 <= k <= 3`)
/// (or self-passes `(p_i, p_j)`) for the same strictly-dominating `inv_base`, same shift `k`,
/// and same integer block parameter `p_j` of `B`.
fn eliminateDerivedPtrParams(gpa: Allocator, func: *Func, cfg: *const Cfg, stats: *Stats) Allocator.Error!void {
    if (cfg.rpo.len <= 1 or cfg.is_irreducible) return;

    var edge_ranges: std.ArrayListUnmanaged(ir.ExtraRange) = .empty;
    defer edge_ranges.deinit(gpa);

    for (cfg.rpo) |bb| {
        if (bb.index() == 0) continue;
        const param_count = func.blockConst(bb).params.items.len;
        if (param_count < 2) continue;

        // Gather all incoming edges to `bb` (skip blocks targeted by `.br_table`).
        edge_ranges.clearRetainingCapacity();
        const preds = cfg.preds(bb);
        if (preds.len == 0) continue;
        var ok_preds = true;
        for (preds, 0..) |p, pi| {
            var dup = false;
            for (preds[0..pi]) |prev| {
                if (prev == p) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const term_id = func.blockConst(p).terminator() orelse {
                ok_preds = false;
                break;
            };
            const term = func.instConst(term_id);
            switch (term.op) {
                .jmp => {
                    if (term.data.jmp.target == bb) {
                        try edge_ranges.append(gpa, term.data.jmp.args);
                    }
                },
                .br_if => {
                    const br = func.getBrIf(term.data.br_if.payload);
                    if (br.then_bb == bb) try edge_ranges.append(gpa, br.then_args);
                    if (br.else_bb == bb) try edge_ranges.append(gpa, br.else_args);
                },
                else => {
                    ok_preds = false;
                    break;
                },
            }
        }
        if (!ok_preds or edge_ranges.items.len == 0) continue;

        for (0..param_count) |pi| {
            const pid = func.blockConst(bb).params.items[pi];
            if (func.instConst(pid).ty != .ptr) continue;

            var matched_base: InstId = .none;
            var matched_pj: ?usize = null;
            var matched_shift: u8 = 0;

            for (0..param_count) |pj| {
                if (pj == pi) continue;
                const jid = func.blockConst(bb).params.items[pj];
                const jty = func.instConst(jid).ty;
                if (!jty.isInt()) continue;

                var common_base: InstId = .none;
                var common_shift: ?u8 = null;
                var saw_non_self = false;
                var all_match = true;
                for (edge_ranges.items) |er| {
                    const args = func.extraInsts(er);
                    if (args.len != param_count) {
                        all_match = false;
                        break;
                    }
                    const arg_p = args[pi];
                    const arg_j = args[pj];
                    if (arg_p == pid and arg_j == jid) continue;

                    const pa = func.instConst(arg_p);
                    if (pa.op != .ptr_add) {
                        all_match = false;
                        break;
                    }
                    var edge_shift: u8 = 0;
                    if (pa.data.bin.b == arg_j) {
                        edge_shift = 0;
                    } else if (jty == func.target.ptrIntType()) {
                        const sh = func.instConst(pa.data.bin.b);
                        if (sh.op != .shl or sh.ty != jty or sh.data.bin.a != arg_j) {
                            all_match = false;
                            break;
                        }
                        const sh_c = func.instConst(sh.data.bin.b);
                        if (sh_c.op != .iconst or sh_c.data.imm64 < 1 or sh_c.data.imm64 > 3) {
                            all_match = false;
                            break;
                        }
                        edge_shift = @intCast(sh_c.data.imm64);
                    } else {
                        all_match = false;
                        break;
                    }
                    const base = pa.data.bin.a;
                    const base_bb = func.instConst(base).block;
                    if (base_bb == .none or !cfg.strictlyDominates(base_bb, bb)) {
                        all_match = false;
                        break;
                    }
                    if (common_base == .none) {
                        common_base = base;
                        common_shift = edge_shift;
                    } else if (common_base != base or common_shift.? != edge_shift) {
                        all_match = false;
                        break;
                    }
                    saw_non_self = true;
                }
                if (all_match and saw_non_self and common_base != .none) {
                    matched_base = common_base;
                    matched_pj = pj;
                    matched_shift = common_shift.?;
                    break;
                }
            }

            if (matched_pj) |pj| {
                const jid = func.blockConst(bb).params.items[pj];
                const new_ptr: InstId = if (matched_shift == 0) blk: {
                    const np = try func.appendInst(gpa, bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = matched_base, .b = jid },
                    });
                    // Move `new_ptr` to the start of `bb.insts` so it dominates all insts in `bb`.
                    _ = func.blockPtr(bb).insts.pop();
                    try func.blockPtr(bb).insts.insert(gpa, 0, np);
                    break :blk np;
                } else blk: {
                    const pit = func.target.ptrIntType();
                    const sh_c = try func.addIconst(gpa, bb, pit, matched_shift);
                    const sh_id = try func.appendInst(gpa, bb, .shl, pit, .{
                        .bin = .{ .a = jid, .b = sh_c },
                    });
                    const np = try func.appendInst(gpa, bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = matched_base, .b = sh_id },
                    });
                    // Move `[sh_c, sh_id, np]` to the start of `bb.insts` preserving def-use order.
                    const blk_insts = &func.blockPtr(bb).insts;
                    blk_insts.items.len -= 3;
                    try blk_insts.insertSlice(gpa, 0, &.{ sh_c, sh_id, np });
                    break :blk np;
                };

                const rep = try gpa.alloc(InstId, func.insts.items.len);
                defer gpa.free(rep);
                @memset(rep, .none);
                rep[pid.index()] = new_ptr;
                for (func.blocks.items) |*rb| {
                    for (rb.insts.items) |iid| {
                        simplify_cfg.rewriteOperands(func, iid, rep);
                    }
                }
                stats.insts_simplified += 1;
            }
        }
    }
}

/// Returns true iff `param_id` is a `block_param` of `bb` and `bb`'s terminator passes
/// `step_id` back into `param_id`'s slot on a self-backedge to `bb`.
fn isBlockParamBackedgeStep(func: *const Func, bb: BlockId, step_id: InstId, param_id: InstId) bool {
    const p_inst = func.instConst(param_id);
    if (p_inst.op != .block_param or p_inst.block != bb) return false;
    const blk = func.blockConst(bb);
    const param_idx: usize = blk_find: {
        for (blk.params.items, 0..) |pid, pi| {
            if (pid == param_id) break :blk_find pi;
        }
        return false;
    };
    const term_id = blk.terminator() orelse return false;
    const term = func.instConst(term_id);
    switch (term.op) {
        .jmp => if (term.data.jmp.target == bb) {
            const args = func.extraInsts(term.data.jmp.args);
            if (param_idx < args.len and args[param_idx] == step_id) return true;
        },
        .br_if => {
            const br = func.getBrIf(term.data.br_if.payload);
            if (br.then_bb == bb) {
                const args = func.extraInsts(br.then_args);
                if (param_idx < args.len and args[param_idx] == step_id) return true;
            }
            if (br.else_bb == bb) {
                const args = func.extraInsts(br.else_args);
                if (param_idx < args.len and args[param_idx] == step_id) return true;
            }
        },
        else => {},
    }
    return false;
}

/// Extracts `(base, step_mod_mask)` if `id` is `add(base, iconst k)`, `add(iconst k, base)`,
/// or `sub(base, iconst k)` with a non-zero wrapping delta `step` masked to `mask`.
fn matchConstStepDelta(func: *const Func, id: InstId, expected_base: InstId, mask: u64) ?u64 {
    const inst = func.instConst(id);
    switch (inst.op) {
        .add => {
            if (inst.data.bin.a == expected_base) {
                const bi = func.instConst(inst.data.bin.b);
                if (bi.op == .iconst) return bi.data.imm64 & mask;
            }
            if (inst.data.bin.b == expected_base) {
                const ai = func.instConst(inst.data.bin.a);
                if (ai.op == .iconst) return ai.data.imm64 & mask;
            }
        },
        .sub => {
            if (inst.data.bin.a == expected_base) {
                const bi = func.instConst(inst.data.bin.b);
                if (bi.op == .iconst) return (0 -% bi.data.imm64) & mask;
            }
        },
        else => {},
    }
    return null;
}

/// Eliminates 2-step pipelined derived-IV pairs `(p0, p1)` on single-latch loop headers:
/// - On the unique backedge `L -> H`: `arg[p0] == p1` and `arg[p1] == p1 +% K` (`K != 0`).
/// - On every non-backedge incoming edge `e -> H`: `arg_e[p1] == arg_e[p0] +% K` (mod `2^W`).
///
/// Why: Loop rotation of `while (i + K <= len)` (`base64Encode`, `crc32cSlice8`) creates a
/// 2-step pipelined IV `(i, i + K)` that forces a 3-move swap cycle on the hot backedge and
/// blocks single-branch backedge inversion (`ja exit; <swaps>; jmp hdr` -> `jbe hdr`).
///
/// How: Because `p1 == p0 +% K` (mod `2^W`) holds unconditionally on every iteration even
/// under unsigned wraparound (zero overflow/UB assumptions needed!), replacing every use of
/// `p1` with `p0_next = add(p0, iconst K)` inserted immediately before `p1`'s first use in `H`
/// updates `p0` in-place (`p0_back = p0_next`), eliminates the swap cycle, and lets
/// `simplify_cfg` delete the now-dead `p1` block parameter.
fn eliminatePipelinedDerivedIvParams(gpa: Allocator, func: *Func, cfg: *const Cfg, stats: *Stats) Allocator.Error!void {
    if (cfg.rpo.len <= 1 or cfg.is_irreducible) return;

    const IncomingEdge = struct {
        pred: BlockId,
        args: ir.ExtraRange,
        is_backedge: bool,
    };
    var incoming: std.ArrayListUnmanaged(IncomingEdge) = .empty;
    defer incoming.deinit(gpa);

    for (cfg.rpo) |bb| {
        if (bb.index() == 0) continue;
        const param_count = func.blockConst(bb).params.items.len;
        if (param_count < 2) continue;

        incoming.clearRetainingCapacity();
        const preds = cfg.preds(bb);
        if (preds.len == 0) continue;

        // Guard against unreachable predecessors targeting `bb`.
        var ok_preds = true;
        var backedge_idx: ?usize = null;
        var backedge_count: usize = 0;

        for (preds, 0..) |p, pi| {
            var dup = false;
            for (preds[0..pi]) |prev| {
                if (prev == p) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const term_id = func.blockConst(p).terminator() orelse {
                ok_preds = false;
                break;
            };
            const term = func.instConst(term_id);
            const is_back = cfg.dominates(bb, p);
            switch (term.op) {
                .jmp => {
                    if (term.data.jmp.target == bb) {
                        if (is_back) {
                            backedge_idx = incoming.items.len;
                            backedge_count += 1;
                        }
                        try incoming.append(gpa, .{ .pred = p, .args = term.data.jmp.args, .is_backedge = is_back });
                    }
                },
                .br_if => {
                    const br = func.getBrIf(term.data.br_if.payload);
                    if (br.then_bb == bb) {
                        if (is_back) {
                            backedge_idx = incoming.items.len;
                            backedge_count += 1;
                        }
                        try incoming.append(gpa, .{ .pred = p, .args = br.then_args, .is_backedge = is_back });
                    }
                    if (br.else_bb == bb) {
                        if (is_back) {
                            backedge_idx = incoming.items.len;
                            backedge_count += 1;
                        }
                        try incoming.append(gpa, .{ .pred = p, .args = br.else_args, .is_backedge = is_back });
                    }
                },
                else => {
                    ok_preds = false;
                    break;
                },
            }
        }
        // Require exactly one backedge and at least one non-backedge entry edge.
        if (!ok_preds or backedge_count != 1 or incoming.items.len < 2) continue;

        const back_args = func.extraInsts(incoming.items[backedge_idx.?].args);
        if (back_args.len != param_count) continue;

        // Track already-eliminated param indices in this block so chains don't collide.
        var eliminated_mask: u64 = 0;

        for (0..param_count) |pi0| {
            if (pi0 < 64 and (eliminated_mask & (@as(u64, 1) << @intCast(pi0))) != 0) continue;
            const p0 = func.blockConst(bb).params.items[pi0];
            const ty = func.instConst(p0).ty;
            if (!ty.isInt() or ty == .i1) continue;
            const mask = typeMask(ty, func.target) orelse continue;

            // Backedge must pass another block parameter `p1` of `bb` into `p0`.
            const back_p0 = back_args[pi0];
            var pi1_opt: ?usize = null;
            for (0..param_count) |cand_i1| {
                if (cand_i1 == pi0) continue;
                if (func.blockConst(bb).params.items[cand_i1] == back_p0) {
                    pi1_opt = cand_i1;
                    break;
                }
            }
            const pi1 = pi1_opt orelse continue;
            if (pi1 < 64 and (eliminated_mask & (@as(u64, 1) << @intCast(pi1))) != 0) continue;
            const p1 = func.blockConst(bb).params.items[pi1];
            if (func.instConst(p1).ty != ty) continue;

            // Backedge must pass `p1 +% K` (`K != 0`) into `p1`.
            const step = matchConstStepDelta(func, back_args[pi1], p1, mask) orelse continue;
            if (step == 0) continue;

            // Every non-backedge incoming edge must satisfy `arg[pi1] == arg[pi0] +% step (mod 2^W)`.
            var all_entries_match = true;
            for (incoming.items) |inc| {
                if (inc.is_backedge) continue;
                const eargs = func.extraInsts(inc.args);
                if (eargs.len != param_count) {
                    all_entries_match = false;
                    break;
                }
                const a0 = eargs[pi0];
                const a1 = eargs[pi1];
                const a0_i = func.instConst(a0);
                const a1_i = func.instConst(a1);
                const const_ok = a0_i.op == .iconst and a1_i.op == .iconst and
                    ((a1_i.data.imm64 & mask) == ((a0_i.data.imm64 +% step) & mask));
                const expr_ok = if (matchConstStepDelta(func, a1, a0, mask)) |d| d == step else false;
                if (!const_ok and !expr_ok) {
                    all_entries_match = false;
                    break;
                }
            }
            if (!all_entries_match) continue;

            // Insert `k_const = iconst step; p0_next = add(p0, k_const)` immediately before the
            // first use of `p1` in `bb` (or before `bb`'s terminator if `p1` is only used in
            // dominated blocks / terminator), so `p0` can die before `p0_next` and coalesce in-place!
            const blk_insts_slice = func.blockConst(bb).insts.items;
            if (blk_insts_slice.len == 0) continue;
            var insert_pos: usize = blk_insts_slice.len - 1;
            for (blk_insts_slice, 0..) |iid, pos| {
                const Finder = struct {
                    target: InstId,
                    found: bool = false,
                    fn visit(s: *@This(), ref: InstId) error{}!void {
                        if (ref == s.target) s.found = true;
                    }
                };
                var finder: Finder = .{ .target = p1 };
                func.forEachOperand(func.instConst(iid), &finder, error{}, Finder.visit) catch unreachable;
                if (finder.found) {
                    insert_pos = pos;
                    break;
                }
            }

            const k_const = try func.addIconst(gpa, bb, ty, step);
            const p0_next = try func.appendInst(gpa, bb, .add, ty, .{ .bin = .{ .a = p0, .b = k_const } });
            // Move `[k_const, p0_next]` from the end of `bb.insts` to `insert_pos`.
            const blk_insts = &func.blockPtr(bb).insts;
            blk_insts.items.len -= 2;
            try blk_insts.insertSlice(gpa, insert_pos, &.{ k_const, p0_next });

            const rep = try gpa.alloc(InstId, func.insts.items.len);
            defer gpa.free(rep);
            @memset(rep, .none);
            rep[p1.index()] = p0_next;
            for (func.blocks.items) |*rb| {
                for (rb.insts.items) |iid| {
                    simplify_cfg.rewriteOperands(func, iid, rep);
                }
            }
            if (pi1 < 64) eliminated_mask |= (@as(u64, 1) << @intCast(pi1));
            stats.insts_simplified += 1;
        }
    }
}
