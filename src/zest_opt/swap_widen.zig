//! Byte-swap loop widening pass for ZestOpt.
//!
//! Recognizes canonical constant-trip-count byte-by-byte swap loops such as
//! `std.mem.swap`:
//!   var i: usize = 0;
//!   while (i < N) : (i += 1) {
//!       const tmp = a[i];
//!       a[i] = b[i];
//!       b[i] = tmp;
//!   }
//! and lowers them into straight-line word-sized swaps (`u64`/`u32`/`u16`/`u8`)
//! using the proven minimum pointer alignment `min(align(a), align(b))`.
//!
//! Soundness with respect to aliasing:
//! Because both `a` and `b` are aligned to `W <= min(align(a), align(b))`, their
//! address difference `b - a` is an exact multiple of `W`. Therefore swapping
//! `W`-byte chunks in ascending offset order produces the exact same bytes as
//! swapping byte-by-byte in ascending order, even if `a` and `b` are equal or
//! overlap at a multiple of `W`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const InternPool = @import("../InternPool.zig");
const Type = @import("../Type.zig");
const Zcu = @import("../Zcu.zig");

const air_walk = @import("air_walk.zig");
const fold = @import("fold.zig");

const MAX_SWAP_BYTES: u64 = 64;
const MAX_SWAP_CHUNKS: usize = 8;

const SwapCtx = struct {
    pt: Zcu.PerThread,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    orig_inst_count: usize,
    use_counts: []u32,
};

pub fn widenByteSwapLoops(pt: Zcu.PerThread, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const orig_inst_count = air.instructions.len;
    if (orig_inst_count < 8) return;

    // Fast pre-check: must have at least one `.loop`.
    var has_loop = false;
    for (air.instructions.items(.tag)) |tag| {
        if (tag == .loop) {
            has_loop = true;
            break;
        }
    }
    if (!has_loop) return;

    const use_counts = try gpa.alloc(u32, orig_inst_count);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);
    countUsesBody(zcu, air, air.getMainBody(), use_counts);

    var ctx: SwapCtx = .{
        .pt = pt,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .orig_inst_count = orig_inst_count,
        .use_counts = use_counts,
    };
    defer {
        air.instructions = ctx.air_instructions.slice();
    }

    var known_zero_allocs: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty;
    defer known_zero_allocs.deinit(gpa);

    try visitBody(&ctx, air.getMainBody(), &known_zero_allocs);
}

const UseCountCtx = struct {
    use_counts: []u32,
};

fn countOperandUse(u: *UseCountCtx, ref: *Air.Inst.Ref) void {
    if (ref.toIndexAllowNone()) |idx| {
        const raw = @backingInt(idx);
        if (raw < u.use_counts.len) {
            u.use_counts[raw] += 1;
        }
    }
}

fn countUsesBody(zcu: *const Zcu, air: *Air, body: []const Air.Inst.Index, use_counts: []u32) void {
    var u: UseCountCtx = .{ .use_counts = use_counts };
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        air_walk.forEachOperandAir(zcu, air, inst, &u, countOperandUse);
        switch (tags[@backingInt(inst)]) {
            .block, .loop => countUsesBody(zcu, air, air.unwrapBlock(inst).body, use_counts),
            .dbg_inline_block => countUsesBody(zcu, air, air.unwrapDbgBlock(inst).body, use_counts),
            .@"try", .try_cold => countUsesBody(zcu, air, air.unwrapTry(inst).else_body, use_counts),
            .try_ptr, .try_ptr_cold => countUsesBody(zcu, air, air.unwrapTryPtr(inst).else_body, use_counts),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                countUsesBody(zcu, air, cb.then_body, use_counts);
                countUsesBody(zcu, air, cb.else_body, use_counts);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    countUsesBody(zcu, air, case.body, use_counts);
                }
                countUsesBody(zcu, air, it.elseBody(), use_counts);
            },
            else => {},
        }
    }
}

fn isDbgNoop(tag: Air.Inst.Tag) bool {
    return tag == .dbg_stmt or tag == .dbg_empty_stmt or
        tag == .dbg_var_val or tag == .dbg_var_ptr or tag == .dbg_arg_inline;
}

fn visitBody(
    ctx: *SwapCtx,
    body: []const Air.Inst.Index,
    known_zero_allocs: *std.AutoHashMapUnmanaged(Air.Inst.Index, void),
) Allocator.Error!void {
    const body_copy = try ctx.gpa.dupe(Air.Inst.Index, body);
    defer ctx.gpa.free(body_copy);

    const zcu = ctx.pt.zcu;

    for (body_copy) |inst| {
        ctx.air.instructions = ctx.air_instructions.slice();
        const tag = ctx.air.instructions.items(.tag)[@backingInt(inst)];
        const data = ctx.air.instructions.items(.data)[@backingInt(inst)];

        switch (tag) {
            .store, .store_safe => {
                if (data.bin_op.lhs.toIndexAllowNone()) |dst_idx| {
                    if (ctx.air.instructions.items(.tag)[@backingInt(dst_idx)] == .alloc) {
                        if (fold.getConstU64(zcu, data.bin_op.rhs) == @as(?u64, 0)) {
                            try known_zero_allocs.put(ctx.gpa, dst_idx, {});
                        } else {
                            _ = known_zero_allocs.remove(dst_idx);
                        }
                    }
                }
            },
            .block => {
                if (try tryWidenSwapBlock(ctx, inst, known_zero_allocs)) {
                    continue;
                }
                var sub_known: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty;
                defer sub_known.deinit(ctx.gpa);
                try visitBody(ctx, ctx.air.unwrapBlock(inst).body, &sub_known);
                known_zero_allocs.clearRetainingCapacity();
            },
            .loop => {
                var sub_known: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty;
                defer sub_known.deinit(ctx.gpa);
                try visitBody(ctx, ctx.air.unwrapBlock(inst).body, &sub_known);
                known_zero_allocs.clearRetainingCapacity();
            },
            .dbg_inline_block => {
                var sub_known: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty;
                defer sub_known.deinit(ctx.gpa);
                try visitBody(ctx, ctx.air.unwrapDbgBlock(inst).body, &sub_known);
                known_zero_allocs.clearRetainingCapacity();
            },
            .@"try", .try_cold => {
                var sub_known: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty;
                defer sub_known.deinit(ctx.gpa);
                try visitBody(ctx, ctx.air.unwrapTry(inst).else_body, &sub_known);
                known_zero_allocs.clearRetainingCapacity();
            },
            .try_ptr, .try_ptr_cold => {
                var sub_known: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty;
                defer sub_known.deinit(ctx.gpa);
                try visitBody(ctx, ctx.air.unwrapTryPtr(inst).else_body, &sub_known);
                known_zero_allocs.clearRetainingCapacity();
            },
            .cond_br => {
                const cb = ctx.air.unwrapCondBr(inst);
                const then_copy = try ctx.gpa.dupe(Air.Inst.Index, cb.then_body);
                defer ctx.gpa.free(then_copy);
                const else_copy = try ctx.gpa.dupe(Air.Inst.Index, cb.else_body);
                defer ctx.gpa.free(else_copy);
                var k1: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty;
                defer k1.deinit(ctx.gpa);
                try visitBody(ctx, then_copy, &k1);
                var k2: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty;
                defer k2.deinit(ctx.gpa);
                try visitBody(ctx, else_copy, &k2);
                known_zero_allocs.clearRetainingCapacity();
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
                    var k: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty;
                    defer k.deinit(ctx.gpa);
                    try visitBody(ctx, b, &k);
                }
                known_zero_allocs.clearRetainingCapacity();
            },
            else => {},
        }
    }
}

fn unwrapPtrCastAndBitCast(air: *const Air, ref: Air.Inst.Ref) Air.Inst.Ref {
    var cur = ref;
    var depth: u32 = 0;
    while (depth < 8) : (depth += 1) {
        const idx = cur.toIndexAllowNone() orelse return cur;
        const tag = air.instructions.items(.tag)[@backingInt(idx)];
        if (tag == .bit_cast or tag == .ptr_cast) {
            cur = air.instructions.items(.data)[@backingInt(idx)].ty_op.operand;
        } else {
            return cur;
        }
    }
    return cur;
}

fn isBytePtr(zcu: *const Zcu, ty: Type) bool {
    if (!fold.isPlainPtr(zcu, ty)) return false;
    if (ty.isVolatilePtr(zcu)) return false;
    if (ty.ptrAddressSpace(zcu) != .generic) return false;
    const size = ty.ptrSize(zcu);
    if (size != .many and size != .c) return false;
    if (size != .c and ty.isAllowzeroPtr(zcu)) return false;
    const child = ty.childType(zcu);
    return child.toIntern() == .u8_type;
}

/// Returns true iff `ty` is a plain, non-volatile, non-allowzero generic-address-space
/// byte slice (`[]align(A) u8` / `[:s]align(A) u8`), as produced by `std.mem.swap`.
fn isByteSlice(zcu: *const Zcu, ty: Type) bool {
    if (!fold.isPlainPtr(zcu, ty)) return false;
    if (ty.isVolatilePtr(zcu)) return false;
    if (ty.isAllowzeroPtr(zcu)) return false;
    if (ty.ptrAddressSpace(zcu) != .generic) return false;
    if (ty.ptrSize(zcu) != .slice) return false;
    const child = ty.childType(zcu);
    return child.toIntern() == .u8_type;
}

/// Extracts a single-word byte pointer (`[*]align(A) u8` or `[*c]u8`) from `base_ref`.
/// For `.slice` bases (from `.slice_elem_ptr`), unwraps `.slice(ptr, len)` directly when
/// the underlying pointer already has the exact slice pointer type, or emits a single
/// `.slice_ptr` instruction into `new_body` once before the widened word-swap chunks.
fn extractByteBasePtr(
    ctx: *SwapCtx,
    base_ref: Air.Inst.Ref,
    base_ty: Type,
    new_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!Air.Inst.Ref {
    const zcu = ctx.pt.zcu;
    if (base_ty.ptrSize(zcu) != .slice) return base_ref;
    const ip = &zcu.intern_pool;
    const ptr_ty = base_ty.slicePtrFieldType(zcu);
    if (base_ref.toIndexAllowNone()) |slice_idx| {
        const raw = @backingInt(slice_idx);
        if (ctx.air.instructions.items(.tag)[raw] == .slice) {
            const extra = ctx.air.extraData(Air.Bin, ctx.air.instructions.items(.data)[raw].ty_pl.payload).data;
            if (ctx.air.typeOf(extra.lhs, ip).toIntern() == ptr_ty.toIntern()) {
                return extra.lhs;
            }
        }
    }
    const sp = try appendInst(ctx, .slice_ptr, .{ .ty_op = .{ .ty = ptr_ty, .operand = base_ref } });
    try new_body.append(ctx.gpa, sp);
    return sp.toRef();
}

fn countAllocUsesInBody(air: *const Air, body: []const Air.Inst.Index, target: Air.Inst.Index, zcu: *const Zcu) u32 {
    var count: u32 = 0;
    const Ctx = struct {
        target: Air.Inst.Index,
        count: *u32,
        fn cb(c: *@This(), ref: *Air.Inst.Ref) void {
            if (ref.toIndexAllowNone()) |idx| {
                if (idx == c.target) c.count.* += 1;
            }
        }
    };
    var c: Ctx = .{ .target = target, .count = &count };
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        air_walk.forEachOperandAir(zcu, @constCast(air), inst, &c, Ctx.cb);
        switch (tags[@backingInt(inst)]) {
            .block, .loop => count += countAllocUsesInBody(air, air.unwrapBlock(inst).body, target, zcu),
            .dbg_inline_block => count += countAllocUsesInBody(air, air.unwrapDbgBlock(inst).body, target, zcu),
            .@"try", .try_cold => count += countAllocUsesInBody(air, air.unwrapTry(inst).else_body, target, zcu),
            .try_ptr, .try_ptr_cold => count += countAllocUsesInBody(air, air.unwrapTryPtr(inst).else_body, target, zcu),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                count += countAllocUsesInBody(air, cb.then_body, target, zcu);
                count += countAllocUsesInBody(air, cb.else_body, target, zcu);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    count += countAllocUsesInBody(air, case.body, target, zcu);
                }
                count += countAllocUsesInBody(air, it.elseBody(), target, zcu);
            },
            else => {},
        }
    }
    return count;
}

fn tryWidenSwapBlock(
    ctx: *SwapCtx,
    outer_blk: Air.Inst.Index,
    known_zero_allocs: *const std.AutoHashMapUnmanaged(Air.Inst.Index, void),
) Allocator.Error!bool {
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;
    ctx.air.instructions = ctx.air_instructions.slice();
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);

    if (datas[@backingInt(outer_blk)].ty_pl.ty.toIntern() != .void_type) return false;
    const outer_body = ctx.air.unwrapBlock(outer_blk).body;

    // `outer_blk` must contain a single `.loop` (ignoring debug noops).
    var lp_opt: ?Air.Inst.Index = null;
    for (outer_body) |inst| {
        const t = tags[@backingInt(inst)];
        if (isDbgNoop(t)) continue;
        if (lp_opt != null or t != .loop) return false;
        lp_opt = inst;
    }
    const lp = lp_opt orelse return false;
    const lp_body = ctx.air.unwrapBlock(lp).body;

    // Extract `(header, cb_inst, cond_blk_opt, post_inc)` from `lp_body`:
    // Canonical `for` loop form: `[header...], cond_blk(void) { [header2...], cond_br }, [post_inc...], repeat(lp)`
    // Or direct form: `[header...], cond_br`.
    var header_buf: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer header_buf.deinit(ctx.gpa);
    var post_inc: []const Air.Inst.Index = &.{};
    var cond_blk_opt: ?Air.Inst.Index = null;
    var cb_inst: Air.Inst.Index = undefined;

    {
        var last_non_dbg: ?usize = null;
        var ri = lp_body.len;
        while (ri > 0) {
            ri -= 1;
            if (!isDbgNoop(tags[@backingInt(lp_body[ri])])) {
                last_non_dbg = ri;
                break;
            }
        }
        const repeat_pos = last_non_dbg orelse return false;
        if (tags[@backingInt(lp_body[repeat_pos])] == .repeat and
            datas[@backingInt(lp_body[repeat_pos])].repeat.loop_inst == lp)
        {
            var blk_pos_opt: ?usize = null;
            for (lp_body[0..repeat_pos], 0..) |inst, pos| {
                if (tags[@backingInt(inst)] == .block and
                    datas[@backingInt(inst)].ty_pl.ty.toIntern() == .void_type)
                {
                    if (blk_pos_opt != null) return false;
                    blk_pos_opt = pos;
                }
            }
            const blk_pos = blk_pos_opt orelse return false;
            const cond_blk = lp_body[blk_pos];
            const cond_body = ctx.air.unwrapBlock(cond_blk).body;
            if (cond_body.len == 0 or tags[@backingInt(cond_body[cond_body.len - 1])] != .cond_br) return false;
            cond_blk_opt = cond_blk;
            try header_buf.appendSlice(ctx.gpa, lp_body[0..blk_pos]);
            try header_buf.appendSlice(ctx.gpa, cond_body[0 .. cond_body.len - 1]);
            post_inc = lp_body[blk_pos + 1 .. repeat_pos];
            cb_inst = cond_body[cond_body.len - 1];
        } else if (tags[@backingInt(lp_body[repeat_pos])] == .cond_br) {
            try header_buf.appendSlice(ctx.gpa, lp_body[0..repeat_pos]);
            cb_inst = lp_body[repeat_pos];
        } else {
            return false;
        }
    }

    const cb = ctx.air.unwrapCondBr(cb_inst);

    // `else_body` must be `[dbg]*, br(outer_blk, void)`.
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

    // Condition must be `cmp_lt(i_val, N)` where `1 <= N <= MAX_SWAP_BYTES`.
    const cond_idx = cb.condition.toIndexAllowNone() orelse return false;
    if (tags[@backingInt(cond_idx)] != .cmp_lt) return false;
    const cmp_bin = datas[@backingInt(cond_idx)].bin_op;
    const n_bytes = fold.getConstU64(zcu, cmp_bin.rhs) orelse return false;
    if (n_bytes == 0 or n_bytes > MAX_SWAP_BYTES) return false;

    const i_val_ref = unwrapPtrCastAndBitCast(ctx.air, cmp_bin.lhs);
    const i_val_idx = i_val_ref.toIndexAllowNone() orelse return false;
    if (tags[@backingInt(i_val_idx)] != .load) return false;
    const i_alloc_ref = unwrapPtrCastAndBitCast(ctx.air, datas[@backingInt(i_val_idx)].ty_op.operand);
    const i_alloc = i_alloc_ref.toIndexAllowNone() orelse return false;
    if (!known_zero_allocs.contains(i_alloc)) return false;

    // Verify `i_alloc` is ONLY used by the init store + inside `outer_blk` (never read after loop).
    const inside_uses = countAllocUsesInBody(ctx.air, outer_body, i_alloc, zcu);
    if (@backingInt(i_alloc) >= ctx.orig_inst_count) return false;
    // Expected total uses = 1 (the init store before outer_blk) + inside_uses.
    if (ctx.use_counts[@backingInt(i_alloc)] != inside_uses + 1) return false;

    // Verify header has no side effects (only dbg, ptr_cast, bit_cast, load(i_alloc), cmp_lt).
    for (header_buf.items) |h| {
        const ht = tags[@backingInt(h)];
        if (isDbgNoop(ht)) continue;
        if (h == cond_idx or h == i_val_idx) continue;
        if (ht == .bit_cast or ht == .ptr_cast) continue;
        return false;
    }

    // Verify `then_body` ends with `br(cond_blk, void)` (if Form 3) or `repeat(lp)` (if direct).
    if (cb.then_body.len == 0) return false;
    const then_term = cb.then_body[cb.then_body.len - 1];
    if (cond_blk_opt) |cblk| {
        if (tags[@backingInt(then_term)] != .br) return false;
        const br = datas[@backingInt(then_term)].br;
        if (br.block_inst != cblk or br.operand != .void_value) return false;
    } else {
        if (tags[@backingInt(then_term)] != .repeat or datas[@backingInt(then_term)].repeat.loop_inst != lp) return false;
    }

    // Collect the non-dbg body instructions (before the terminator) + post_inc.
    // Check that `post_inc` (or tail of `then_body`) is `add(i_val, 1)` + `store(i_alloc, add)`.
    var swap_insts: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer swap_insts.deinit(ctx.gpa);
    for (cb.then_body[0 .. cb.then_body.len - 1]) |inst| {
        if (!isDbgNoop(tags[@backingInt(inst)])) try swap_insts.append(ctx.gpa, inst);
    }

    var inc_insts: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer inc_insts.deinit(ctx.gpa);
    if (cond_blk_opt != null) {
        for (post_inc) |inst| {
            if (!isDbgNoop(tags[@backingInt(inst)])) try inc_insts.append(ctx.gpa, inst);
        }
    } else {
        // Direct form: last 2 non-dbg insts of `swap_insts` should be add + store.
        if (swap_insts.items.len < 6) return false;
        const store_i = swap_insts.pop().?;
        const add_i = swap_insts.pop().?;
        try inc_insts.append(ctx.gpa, add_i);
        try inc_insts.append(ctx.gpa, store_i);
    }

    // Validate `inc_insts`: must be `[add(i_val, 1), store(i_alloc, add)]` (possibly with load(i_alloc)).
    if (inc_insts.items.len < 2 or inc_insts.items.len > 4) return false;
    const inc_store = inc_insts.items[inc_insts.items.len - 1];
    const inc_store_tag = tags[@backingInt(inc_store)];
    if (inc_store_tag != .store and inc_store_tag != .store_safe) return false;
    if (datas[@backingInt(inc_store)].bin_op.lhs != i_alloc.toRef()) return false;
    const inc_add = datas[@backingInt(inc_store)].bin_op.rhs.toIndexAllowNone() orelse return false;
    const inc_add_tag = tags[@backingInt(inc_add)];
    if (inc_add_tag != .add and inc_add_tag != .add_wrap) return false;
    const inc_add_bin = datas[@backingInt(inc_add)].bin_op;
    const inc_lhs = if (fold.getConstU64(zcu, inc_add_bin.rhs) == @as(?u64, 1))
        inc_add_bin.lhs
    else if (fold.getConstU64(zcu, inc_add_bin.lhs) == @as(?u64, 1))
        inc_add_bin.rhs
    else
        return false;
    const inc_lhs_idx = unwrapPtrCastAndBitCast(ctx.air, inc_lhs).toIndexAllowNone() orelse return false;
    if (inc_lhs_idx != i_val_idx) {
        if (tags[@backingInt(inc_lhs_idx)] != .load) return false;
        const load_src = unwrapPtrCastAndBitCast(ctx.air, datas[@backingInt(inc_lhs_idx)].ty_op.operand).toIndexAllowNone() orelse return false;
        if (load_src != i_alloc) return false;
    }
    // Validate EVERY instruction in `inc_insts` so no arbitrary side effect, call,
    // or safety check in `post_inc` can be silently dropped!
    for (inc_insts.items) |ii| {
        if (ii == inc_store or ii == inc_add) continue;
        switch (tags[@backingInt(ii)]) {
            .load => {
                const lsrc = unwrapPtrCastAndBitCast(ctx.air, datas[@backingInt(ii)].ty_op.operand).toIndexAllowNone() orelse return false;
                if (lsrc != i_alloc) return false;
            },
            .ptr_cast, .bit_cast => {},
            else => return false,
        }
    }

    // Match the exact byte-swap body in `swap_insts`:
    //   pa = ptr_elem_ptr(base_a, i_val)   or   slice_elem_ptr(base_a, i_val)
    //   pb = ptr_elem_ptr(base_b, i_val)   or   slice_elem_ptr(base_b, i_val)
    //   va = load(u8, pa)
    //   vb = load(u8, pb)
    //   store(pa, vb)
    //   store(pb, va)
    // (Allowing optional `ptr_cast`/`bit_cast` on `i_val` or pointers, and either order of loads/stores,
    // while strictly requiring both loads to execute before both stores.)
    var elem_ptrs: [4]Air.Inst.Index = undefined;
    var elem_ptr_count: usize = 0;
    var loads: [2]struct { inst: Air.Inst.Index, ptr: Air.Inst.Index } = undefined;
    var load_count: usize = 0;
    var stores: [2]struct { ptr: Air.Inst.Index, val: Air.Inst.Index } = undefined;
    var store_count: usize = 0;

    for (swap_insts.items) |inst| {
        const t = tags[@backingInt(inst)];
        switch (t) {
            .ptr_elem_ptr, .slice_elem_ptr => {
                if (elem_ptr_count >= elem_ptrs.len) return false;
                const pep = ctx.air.extraData(Air.Bin, datas[@backingInt(inst)].ty_pl.payload).data;
                const idx_ref = unwrapPtrCastAndBitCast(ctx.air, pep.rhs);
                if (idx_ref != i_val_ref) return false;
                const base_ty = ctx.air.typeOf(pep.lhs, ip);
                const valid_base = if (t == .ptr_elem_ptr) isBytePtr(zcu, base_ty) else isByteSlice(zcu, base_ty);
                if (!valid_base) return false;
                // Base pointer/slice must be defined outside `swap_insts`, `header_buf`, and `inc_insts`
                // (all of which are dropped when `outer_blk` is replaced with `new_body`).
                if (pep.lhs.toIndexAllowNone()) |b_idx| {
                    for (swap_insts.items) |si| {
                        if (si == b_idx) return false;
                    }
                    for (header_buf.items) |hi| {
                        if (hi == b_idx) return false;
                    }
                    for (inc_insts.items) |ii| {
                        if (ii == b_idx) return false;
                    }
                }
                elem_ptrs[elem_ptr_count] = inst;
                elem_ptr_count += 1;
            },
            .load => {
                // Both loads must happen before any store so aliasing/interleaved overwrite cannot occur.
                if (load_count >= 2 or store_count != 0) return false;
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.ty.toIntern() != .u8_type) return false;
                // Check the actual load pointer operand BEFORE unwrapping `ptr_cast`/`bit_cast`
                // so `@volatileCast(&a[i]).*` or non-plain/non-generic pointers are never silently widened.
                const op_ptr_ty = ctx.air.typeOf(ty_op.operand, ip);
                if (!fold.isPlainPtr(zcu, op_ptr_ty) or op_ptr_ty.isVolatilePtr(zcu) or op_ptr_ty.ptrAddressSpace(zcu) != .generic) return false;
                const ptr_idx = unwrapPtrCastAndBitCast(ctx.air, ty_op.operand).toIndexAllowNone() orelse return false;
                var in_validated = false;
                for (elem_ptrs[0..elem_ptr_count]) |ep| {
                    if (ep == ptr_idx) {
                        in_validated = true;
                        break;
                    }
                }
                if (!in_validated) return false;
                loads[load_count] = .{ .inst = inst, .ptr = ptr_idx };
                load_count += 1;
            },
            .store, .store_safe => {
                if (store_count >= 2) return false;
                const bin = datas[@backingInt(inst)].bin_op;
                // Check the actual store pointer operand BEFORE unwrapping `ptr_cast`/`bit_cast`
                // so `@volatileCast(&a[i]).* = ...` is never silently converted to non-volatile writes.
                const op_ptr_ty = ctx.air.typeOf(bin.lhs, ip);
                if (!fold.isPlainPtr(zcu, op_ptr_ty) or op_ptr_ty.isVolatilePtr(zcu) or op_ptr_ty.ptrAddressSpace(zcu) != .generic) return false;
                const ptr_idx = unwrapPtrCastAndBitCast(ctx.air, bin.lhs).toIndexAllowNone() orelse return false;
                const val_idx = bin.rhs.toIndexAllowNone() orelse return false;
                stores[store_count] = .{ .ptr = ptr_idx, .val = val_idx };
                store_count += 1;
            },
            .ptr_cast, .bit_cast => {},
            else => return false,
        }
    }

    if (load_count != 2 or store_count != 2) return false;
    const pa = loads[0].ptr;
    const pb = loads[1].ptr;
    const va = loads[0].inst;
    const vb = loads[1].inst;
    if (pa == pb) return false;

    // Verify stores swap: `{ (pa, vb), (pb, va) }` in either order.
    const is_swap_01 = (stores[0].ptr == pa and stores[0].val == vb and stores[1].ptr == pb and stores[1].val == va);
    const is_swap_10 = (stores[0].ptr == pb and stores[0].val == va and stores[1].ptr == pa and stores[1].val == vb);
    if (!is_swap_01 and !is_swap_10) return false;

    const base_a = ctx.air.extraData(Air.Bin, datas[@backingInt(pa)].ty_pl.payload).data.lhs;
    const base_b = ctx.air.extraData(Air.Bin, datas[@backingInt(pb)].ty_pl.payload).data.lhs;
    const ty_a = ctx.air.typeOf(base_a, ip);
    const ty_b = ctx.air.typeOf(base_b, ip);
    if (ty_a.isConstPtr(zcu) or ty_b.isConstPtr(zcu)) return false;

    const align_a = ty_a.ptrAlignment(zcu).toByteUnits() orelse 1;
    const align_b = ty_b.ptrAlignment(zcu).toByteUnits() orelse 1;
    const max_chunk: u64 = @min(@min(align_a, align_b), 8);

    // Plan ascending power-of-2 chunks covering `0..n_bytes`.
    const Chunk = struct { offset: u64, width: u64 };
    var chunks: [MAX_SWAP_CHUNKS]Chunk = undefined;
    var chunk_count: usize = 0;
    var off: u64 = 0;
    while (off < n_bytes) {
        if (chunk_count >= MAX_SWAP_CHUNKS) return false;
        const rem = n_bytes - off;
        var w: u64 = max_chunk;
        while (w > 1 and (w > rem or (off % w) != 0)) {
            w >>= 1;
        }
        chunks[chunk_count] = .{ .offset = off, .width = w };
        chunk_count += 1;
        off += w;
    }

    // Build straight-line word-sized swap instructions into `new_body`.
    var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer new_body.deinit(ctx.gpa);

    const ptr_a = try extractByteBasePtr(ctx, base_a, ty_a, &new_body);
    const ptr_b = try extractByteBasePtr(ctx, base_b, ty_b, &new_body);

    for (chunks[0..chunk_count]) |ch| {
        const word_ty: Type = switch (ch.width) {
            8 => Type.u64,
            4 => Type.u32,
            2 => Type.u16,
            1 => Type.u8,
            else => unreachable,
        };
        const word_align = InternPool.Alignment.fromByteUnits(ch.width);
        const many_word_ptr_ty = try ctx.pt.ptrType(.{
            .child = word_ty.toIntern(),
            .flags = .{ .size = .many, .alignment = word_align },
        });
        const one_word_ptr_ty = try ctx.pt.ptrType(.{
            .child = word_ty.toIntern(),
            .flags = .{ .size = .one, .alignment = word_align },
        });

        const elem_idx_ref = try ctx.pt.intRef(Type.usize, ch.offset / ch.width);

        const wa_ref: Air.Inst.Ref = if (ch.width == 1) ptr_a else blk: {
            const c = try appendInst(ctx, .ptr_cast, .{ .ty_op = .{ .ty = many_word_ptr_ty, .operand = ptr_a } });
            try new_body.append(ctx.gpa, c);
            break :blk c.toRef();
        };
        const wb_ref: Air.Inst.Ref = if (ch.width == 1) ptr_b else blk: {
            const c = try appendInst(ctx, .ptr_cast, .{ .ty_op = .{ .ty = many_word_ptr_ty, .operand = ptr_b } });
            try new_body.append(ctx.gpa, c);
            break :blk c.toRef();
        };

        const p1_extra: u32 = @intCast(ctx.air.extra.items.len);
        try ctx.air.extra.appendSlice(ctx.gpa, &.{ @backingInt(wa_ref), @backingInt(elem_idx_ref) });
        const p1 = try appendInst(ctx, .ptr_elem_ptr, .{ .ty_pl = .{ .ty = one_word_ptr_ty, .payload = p1_extra } });
        try new_body.append(ctx.gpa, p1);

        const p2_extra: u32 = @intCast(ctx.air.extra.items.len);
        try ctx.air.extra.appendSlice(ctx.gpa, &.{ @backingInt(wb_ref), @backingInt(elem_idx_ref) });
        const p2 = try appendInst(ctx, .ptr_elem_ptr, .{ .ty_pl = .{ .ty = one_word_ptr_ty, .payload = p2_extra } });
        try new_body.append(ctx.gpa, p2);

        const v1 = try appendInst(ctx, .load, .{ .ty_op = .{ .ty = word_ty, .operand = p1.toRef() } });
        try new_body.append(ctx.gpa, v1);

        const v2 = try appendInst(ctx, .load, .{ .ty_op = .{ .ty = word_ty, .operand = p2.toRef() } });
        try new_body.append(ctx.gpa, v2);

        const s1 = try appendInst(ctx, .store, .{ .bin_op = .{ .lhs = p1.toRef(), .rhs = v2.toRef() } });
        try new_body.append(ctx.gpa, s1);

        const s2 = try appendInst(ctx, .store, .{ .bin_op = .{ .lhs = p2.toRef(), .rhs = v1.toRef() } });
        try new_body.append(ctx.gpa, s2);
    }

    const exit_br = try appendInst(ctx, .br, .{ .br = .{ .block_inst = outer_blk, .operand = .void_value } });
    try new_body.append(ctx.gpa, exit_br);

    const new_payload: u32 = @intCast(ctx.air.extra.items.len);
    try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + new_body.items.len);
    ctx.air.extra.appendAssumeCapacity(@intCast(new_body.items.len));
    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body.items));

    ctx.air_instructions.items(.data)[@backingInt(outer_blk)].ty_pl.payload = new_payload;
    ctx.air.instructions = ctx.air_instructions.slice();
    return true;
}

fn appendInst(ctx: *SwapCtx, tag: Air.Inst.Tag, data: Air.Inst.Data) Allocator.Error!Air.Inst.Index {
    const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
    try ctx.air_instructions.append(ctx.gpa, .{ .tag = tag, .data = data });
    ctx.air.instructions = ctx.air_instructions.slice();
    return idx;
}
