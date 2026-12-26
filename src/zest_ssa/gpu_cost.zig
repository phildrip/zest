//! Static per-thread roofline cost estimator for ZestSSA GPU compute kernels.
//!
//! Why: Feeds empirical/compiler-derived arithmetic intensity (`flops / global_bytes`)
//! directly into `std.zest.gpu.schedule.classifyWorkCost` without hand-annotated FLOP
//! counts, separating streaming kernels from shared-memory tiled kernels and excluding
//! private thread-stack spills from off-chip memory traffic.
//!
//! How:
//! - Walks reachable CFG blocks (`cfg.rpo`) once in O(insts) time using flat arrays.
//! - Multiplies each block's op/byte contribution by a capped loop-nesting weight
//!   (`8^depth`, clamped at `max_loop_weight = 4096`) to prevent overflow in deep nests.
//! - Classifies pointer provenance via a bounded monotonic fixed-point over `cfg.rpo`
//!   using a 4-state lattice (`unvisited` < `shared`/`private_stack` < `global`),
//!   seeding entry/global/shared/stack roots and propagating across `ptr_add`, `bitcast`,
//!   `select`, and CFG edge arguments (`forEachSuccEdge`). Conflicting joins widen
//!   conservatively to `global`. Stack-buffered up to 1024 instructions with heap fallback.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const Cfg = cfg_mod.Cfg;

/// Static per-invocation compute and memory traffic estimate produced by `estimateKernelThreadCost`.
pub const KernelThreadCost = struct {
    flops_per_thread: u64,
    global_bytes_per_thread: u64,
    shared_bytes_per_thread: u64,
    loop_blocks: u32,
    max_loop_depth: u32,

    /// Arithmetic intensity in FLOPs per off-chip byte (excluding shared/LDS bytes).
    ///
    /// Returns `0.0` when `flops_per_thread == 0`, and `1e12` when FLOPs are positive
    /// with zero off-chip global memory traffic.
    pub fn arithmeticIntensity(self: KernelThreadCost) f64 {
        if (self.flops_per_thread == 0) return 0.0;
        if (self.global_bytes_per_thread == 0) return 1e12;
        return @as(f64, @floatFromInt(self.flops_per_thread)) /
            @as(f64, @floatFromInt(self.global_bytes_per_thread));
    }
};

/// Derived pointer address-space provenance tracked over a 4-state monotonic lattice.
///
/// Join rules: `unvisited` is bottom, `global` is top, and conflicting joins between
/// `shared` and `private_stack` widen conservatively to `global`.
const PtrSpace = enum(u2) {
    unvisited = 0,
    shared = 1,
    private_stack = 2,
    global = 3,

    /// Least upper bound on the pointer provenance lattice.
    inline fn join(a: PtrSpace, b: PtrSpace) PtrSpace {
        if (a == .unvisited) return b;
        if (b == .unvisited) return a;
        if (a == b) return a;
        return .global;
    }
};

const loop_trip_factor: u64 = 8;
const max_loop_weight: u64 = 4096;
const stack_inst_cap: usize = 1024;
const max_prov_iters: usize = 16;

/// Returns `min(8^depth, max_loop_weight)` without overflow.
fn loopWeight(depth: u32) u64 {
    var w: u64 = 1;
    var d: u32 = 0;
    while (d < depth and w < max_loop_weight) : (d += 1) {
        w = @min(w *| loop_trip_factor, max_loop_weight);
    }
    return w;
}

/// Joins `incoming` into `ptr_space[dst_idx]`, returning `true` iff the lattice state widened.
inline fn joinSlot(ptr_space: []PtrSpace, dst_idx: usize, incoming: PtrSpace) bool {
    const old = ptr_space[dst_idx];
    const next = old.join(incoming);
    if (next == old) return false;
    ptr_space[dst_idx] = next;
    return true;
}

/// Resolves pointer space from explicit `MemFlags.addr_space` first, falling back to
/// SSA provenance computed for `ptr_id`.
fn classifyMemSpace(flags: ir.MemFlags, ptr_id: InstId, ptr_space: []const PtrSpace) PtrSpace {
    return switch (flags.addr_space) {
        .shared => .shared,
        .private => .private_stack,
        .global, .push_constant => .global,
        .generic => if (ptr_id != .none and ptr_id.index() < ptr_space.len)
            ptr_space[ptr_id.index()]
        else
            .global,
    };
}

/// Adds `bytes` into `global_bytes` or `shared_bytes` according to `space` (private ignored).
inline fn recordMemBytes(
    space: PtrSpace,
    bytes: u64,
    global_bytes: *u64,
    shared_bytes: *u64,
) void {
    switch (space) {
        .unvisited, .global => global_bytes.* +|= bytes,
        .shared => shared_bytes.* +|= bytes,
        .private_stack => {},
    }
}

/// Returns the FLOP count contributed by a single execution of `inst`.
fn instFlops(func: *const Func, inst: *const Inst) u64 {
    return switch (inst.op) {
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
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
        => 1,
        .fma => 2,
        .gpu_pk_fma_f16 => 4,
        .vfma => blk: {
            const elem_b = inst.data.vfma.elem.byteSize();
            const vec_b = inst.ty.byteSize(func.target);
            const lanes: u64 = if (elem_b > 0) @as(u64, vec_b / elem_b) else 1;
            break :blk lanes *| 2;
        },
        .vbin => blk: {
            const elem = inst.data.vbin.elem;
            if (elem != .f32 and elem != .f64) break :blk 0;
            const elem_b = elem.byteSize();
            const vec_b = inst.ty.byteSize(func.target);
            break :blk if (elem_b > 0) @as(u64, vec_b / elem_b) else 1;
        },
        .vreduce => blk: {
            const elem = inst.data.vred.elem;
            if (elem != .f32 and elem != .f64) break :blk 0;
            const elem_b = elem.byteSize();
            const vec_b = func.instConst(inst.data.vred.a).ty.byteSize(func.target);
            break :blk if (elem_b > 0) @as(u64, vec_b / elem_b) else 1;
        },
        .gpu_mma => switch (inst.data.gpu_mma.kind) {
            // 2 * 16 * 8 * 16 = 4096 FLOPs per warp of 32 lanes -> 128 FLOPs/thread.
            .m16n8k16_f16_f32 => 128,
        },
        else => 0,
    };
}

/// Estimates per-thread FLOPs, global/shared memory bytes, and loop stats for a ZestSSA
/// GPU kernel function across reachable CFG blocks (`cfg.rpo`).
///
/// Uses a bounded stack provenance array when `func.insts.items.len <= 1024` (zero heap
/// allocations on typical kernels), falling back to `gpa` for larger kernels.
pub fn estimateKernelThreadCost(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
) Allocator.Error!KernelThreadCost {
    const n_insts = func.insts.items.len;
    var stack_buf: [stack_inst_cap]PtrSpace = undefined;
    const use_heap = n_insts > stack_buf.len;
    const ptr_space: []PtrSpace = if (use_heap)
        try gpa.alloc(PtrSpace, n_insts)
    else
        stack_buf[0..n_insts];
    defer if (use_heap) gpa.free(ptr_space);
    @memset(ptr_space, .unvisited);

    // Seed direct pointer roots across reachable blocks (entry params, global roots,
    // shared/LDS slots, and private stack slots).
    if (func.blocks.items.len > 0) {
        for (func.blocks.items[0].params.items) |pid| {
            if (pid != .none and pid.index() < n_insts and func.instConst(pid).ty == .ptr) {
                ptr_space[pid.index()] = .global;
            }
        }
    }
    for (cfg.rpo) |bb| {
        const blk = func.blockConst(bb);
        for (blk.insts.items) |iid| {
            const idx = iid.index();
            const inst = func.instConst(iid);
            switch (inst.op) {
                .stack_addr => ptr_space[idx] = .private_stack,
                .gpu_shared_ptr => ptr_space[idx] = .shared,
                .gpu_push_const,
                .int_to_ptr,
                .sym_addr,
                .arg_addr,
                .call_arg_addr,
                .ret_addr,
                .tls_addr,
                .load,
                .call,
                .call_indirect,
                .call_ret2,
                => if (inst.ty == .ptr) {
                    ptr_space[idx] = .global;
                },
                else => {},
            }
        }
    }

    // Bounded monotonic fixed-point propagation over ptr_add, bitcast, select, and CFG edges.
    const EdgeCtx = struct {
        func: *const Func,
        ptr_space: []PtrSpace,
        changed: *bool,
        fn onEdge(ctx: *@This(), target: ir.BlockId, args: ir.ExtraRange) error{}!void {
            if (target == .none or target.index() >= ctx.func.blocks.items.len) return;
            const tgt_params = ctx.func.blockConst(target).params.items;
            const edge_args = ctx.func.extraInsts(args);
            const n = @min(tgt_params.len, edge_args.len);
            for (0..n) |pi| {
                const param_id = tgt_params[pi];
                const arg_id = edge_args[pi];
                if (param_id == .none or arg_id == .none) continue;
                if (param_id.index() >= ctx.ptr_space.len or arg_id.index() >= ctx.ptr_space.len) continue;
                if (ctx.func.instConst(param_id).ty != .ptr) continue;
                if (joinSlot(ctx.ptr_space, param_id.index(), ctx.ptr_space[arg_id.index()])) {
                    ctx.changed.* = true;
                }
            }
        }
    };

    var iter: usize = 0;
    while (iter < max_prov_iters) : (iter += 1) {
        var changed = false;
        var edge_ctx: EdgeCtx = .{
            .func = func,
            .ptr_space = ptr_space,
            .changed = &changed,
        };
        for (cfg.rpo) |bb| {
            const blk = func.blockConst(bb);
            for (blk.insts.items) |iid| {
                const idx = iid.index();
                const inst = func.instConst(iid);
                switch (inst.op) {
                    .ptr_add => {
                        const base = inst.data.bin.a;
                        if (base != .none and base.index() < n_insts) {
                            if (joinSlot(ptr_space, idx, ptr_space[base.index()])) changed = true;
                        }
                    },
                    .bitcast => if (inst.ty == .ptr) {
                        const src = inst.data.un.a;
                        if (src != .none and src.index() < n_insts) {
                            if (joinSlot(ptr_space, idx, ptr_space[src.index()])) changed = true;
                        }
                    },
                    .select => if (inst.ty == .ptr) {
                        const t = inst.data.select.t;
                        const f = inst.data.select.f;
                        if (t != .none and t.index() < n_insts) {
                            if (joinSlot(ptr_space, idx, ptr_space[t.index()])) changed = true;
                        }
                        if (f != .none and f.index() < n_insts) {
                            if (joinSlot(ptr_space, idx, ptr_space[f.index()])) changed = true;
                        }
                    },
                    else => if (inst.op.isTerminator()) {
                        func.forEachSuccEdge(inst, &edge_ctx, error{}, EdgeCtx.onEdge) catch unreachable;
                    },
                }
            }
        }
        if (!changed) break;
    }

    var total_flops: u64 = 0;
    var global_bytes: u64 = 0;
    var shared_bytes: u64 = 0;
    var loop_blocks: u32 = 0;
    var max_loop_depth: u32 = 0;

    for (cfg.rpo) |bb| {
        const bi = bb.index();
        const depth: u32 = if (bi < cfg.loop_depth.len) cfg.loop_depth[bi] else 0;
        if (depth > 0) {
            loop_blocks += 1;
            if (depth > max_loop_depth) max_loop_depth = depth;
        }
        const weight = loopWeight(depth);

        for (func.blockConst(bb).insts.items) |iid| {
            const inst = func.instConst(iid);
            const fl = instFlops(func, inst);
            if (fl > 0) total_flops +|= fl *| weight;

            switch (inst.op) {
                .load => {
                    const b: u64 = @as(u64, inst.ty.byteSize(func.target)) *| weight;
                    const sp = classifyMemSpace(inst.data.load.flags, inst.data.load.ptr, ptr_space);
                    recordMemBytes(sp, b, &global_bytes, &shared_bytes);
                },
                .store => {
                    const val_ty = func.instConst(inst.data.store.val).ty;
                    const b: u64 = @as(u64, val_ty.byteSize(func.target)) *| weight;
                    const sp = classifyMemSpace(inst.data.store.flags, inst.data.store.ptr, ptr_space);
                    recordMemBytes(sp, b, &global_bytes, &shared_bytes);
                },
                .vload_ext => {
                    const dst_elem_b = inst.data.vload_ext.dst_elem.byteSize();
                    const src_elem_b = inst.data.vload_ext.src_elem.byteSize();
                    const vec_b = inst.ty.byteSize(func.target);
                    const lanes: u64 = if (dst_elem_b > 0) @as(u64, vec_b / dst_elem_b) else 1;
                    const b: u64 = (lanes *| @as(u64, src_elem_b)) *| weight;
                    const sp = classifyMemSpace(inst.data.vload_ext.flags, inst.data.vload_ext.ptr, ptr_space);
                    recordMemBytes(sp, b, &global_bytes, &shared_bytes);
                },
                .gpu_atomic => {
                    const b: u64 = @as(u64, inst.ty.byteSize(func.target)) *| weight;
                    const sp = classifyMemSpace(inst.data.gpu_atomic.flags, inst.data.gpu_atomic.ptr, ptr_space);
                    recordMemBytes(sp, b, &global_bytes, &shared_bytes);
                },
                .atomic_rmw => {
                    const b: u64 = @as(u64, inst.ty.byteSize(func.target)) *| weight;
                    const sp = classifyMemSpace(inst.data.atomic_rmw.flags, inst.data.atomic_rmw.ptr, ptr_space);
                    recordMemBytes(sp, b, &global_bytes, &shared_bytes);
                },
                .atomic_cmpxchg => {
                    const b: u64 = @as(u64, inst.ty.byteSize(func.target)) *| weight;
                    const sp = classifyMemSpace(inst.data.atomic_cmpxchg.flags, inst.data.atomic_cmpxchg.ptr, ptr_space);
                    recordMemBytes(sp, b, &global_bytes, &shared_bytes);
                },
                .gpu_cp_async => {
                    const b: u64 = 16 *| weight;
                    global_bytes +|= b;
                    shared_bytes +|= b;
                },
                .gpu_ldmatrix => {
                    const b: u64 = (@as(u64, inst.data.gpu_ldmatrix.kind.numRegs()) * 4) *| weight;
                    shared_bytes +|= b;
                },
                else => {},
            }
        }
    }

    return .{
        .flops_per_thread = total_flops,
        .global_bytes_per_thread = global_bytes,
        .shared_bytes_per_thread = shared_bytes,
        .loop_blocks = loop_blocks,
        .max_loop_depth = max_loop_depth,
    };
}
