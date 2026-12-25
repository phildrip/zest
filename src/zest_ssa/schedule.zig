//! Target-independent basic-block critical-path list scheduler.
//!
//! Reorders instructions inside basic blocks containing high-latency operations
//! (`fdiv`, `fsqrt`, `div_s`, `div_u`, `rem_s`, `rem_u`) to issue critical
//! dependency chains earlier and overlap high-latency execution with independent
//! work, while strictly preserving all SSA data dependencies and memory /
//! side-effect ordering.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ir = @import("ir.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const Opcode = ir.Opcode;

pub const Stats = struct {
    blocks_scheduled: u32 = 0,
};

const MAX_SCHED_BLOCK_INSTS = 256;

pub fn run(gpa: Allocator, func: *Func) Allocator.Error!Stats {
    var stats: Stats = .{};
    const num_insts = func.insts.items.len;
    if (num_insts == 0 or func.blocks.items.len == 0) return stats;

    // Reusable map from global InstId -> local index in the current block (or maxInt).
    const local_idx = try gpa.alloc(u16, num_insts);
    defer gpa.free(local_idx);
    @memset(local_idx, std.math.maxInt(u16));

    var edges_head: std.ArrayListUnmanaged(u32) = .empty;
    defer edges_head.deinit(gpa);
    var edges_to: std.ArrayListUnmanaged(u16) = .empty;
    defer edges_to.deinit(gpa);
    var edges_next: std.ArrayListUnmanaged(u32) = .empty;
    defer edges_next.deinit(gpa);
    var in_deg: std.ArrayListUnmanaged(u16) = .empty;
    defer in_deg.deinit(gpa);
    var lat: std.ArrayListUnmanaged(u16) = .empty;
    defer lat.deinit(gpa);
    var height: std.ArrayListUnmanaged(u32) = .empty;
    defer height.deinit(gpa);
    var ready: std.ArrayListUnmanaged(u16) = .empty;
    defer ready.deinit(gpa);
    var ordered: std.ArrayListUnmanaged(InstId) = .empty;
    defer ordered.deinit(gpa);

    for (func.blocks.items) |*blk| {
        const insts = blk.insts.items;
        if (insts.len < 4) continue;
        // Keep the terminator fixed at the very end.
        const n = insts.len - 1;
        if (n < 3 or n > MAX_SCHED_BLOCK_INSTS) continue;

        var has_high_lat = false;
        for (insts[0..n]) |iid| {
            if (isHighLatencyOp(func.instConst(iid).op)) {
                has_high_lat = true;
                break;
            }
        }
        if (!has_high_lat) continue;

        for (insts[0..n], 0..) |iid, li| {
            local_idx[iid.index()] = @intCast(li);
        }
        defer {
            for (insts[0..n]) |iid| local_idx[iid.index()] = std.math.maxInt(u16);
        }

        const NONE: u32 = std.math.maxInt(u32);
        edges_head.clearRetainingCapacity();
        edges_to.clearRetainingCapacity();
        edges_next.clearRetainingCapacity();
        in_deg.clearRetainingCapacity();
        lat.clearRetainingCapacity();
        height.clearRetainingCapacity();
        ready.clearRetainingCapacity();
        ordered.clearRetainingCapacity();

        try edges_head.appendNTimes(gpa, NONE, n);
        try in_deg.appendNTimes(gpa, 0, n);
        try lat.ensureTotalCapacity(gpa, n);
        try height.appendNTimes(gpa, 0, n);

        for (insts[0..n]) |iid| {
            lat.appendAssumeCapacity(opLatency(func.instConst(iid).op));
        }

        const AddEdgeCtx = struct {
            gpa: Allocator,
            head: *std.ArrayListUnmanaged(u32),
            to: *std.ArrayListUnmanaged(u16),
            next: *std.ArrayListUnmanaged(u32),
            deg: *std.ArrayListUnmanaged(u16),

            fn add(self: *@This(), u: u16, v: u16) Allocator.Error!void {
                if (u >= v) return;
                // Deduplicate against existing edges from `u`.
                var e = self.head.items[u];
                while (e != NONE) : (e = self.next.items[e]) {
                    if (self.to.items[e] == v) return;
                }
                const ei: u32 = @intCast(self.to.items.len);
                try self.to.append(self.gpa, v);
                try self.next.append(self.gpa, self.head.items[u]);
                self.head.items[u] = ei;
                self.deg.items[v] += 1;
            }
        };
        var edge_ctx: AddEdgeCtx = .{
            .gpa = gpa,
            .head = &edges_head,
            .to = &edges_to,
            .next = &edges_next,
            .deg = &in_deg,
        };

        // 1. Add SSA data dependency edges + strict memory/side-effect serialization edges.
        //    - Loads serialize against prior barriers/stores.
        //    - Barriers/stores/calls/traps/may-trap ops serialize against all prior loads
        //      and the previous barrier/store.
        var last_barrier: ?u16 = null;
        var loads_since_barrier: [MAX_SCHED_BLOCK_INSTS]u16 = undefined;
        var num_loads_since_barrier: usize = 0;
        // Instructions that must stay immediately adjacent to `li - 1` when scheduled:
        // - `.call_ret2` immediately following `.call`/`.call_indirect` (required by verifier & ISel)
        // - `.zext` immediately following its `i8`/`i16`/`i32` `.load` (preserves ISel `fused_zext_load`)
        var pin_after_prev: [MAX_SCHED_BLOCK_INSTS]bool = @splat(false);

        for (insts[0..n], 0..) |iid, li_usize| {
            const li: u16 = @intCast(li_usize);
            const inst = func.instConst(iid);

            if (li > 0) {
                const prev_id = insts[li - 1];
                const prev = func.instConst(prev_id);
                if (inst.op == .call_ret2 and inst.data.un.a == prev_id) {
                    pin_after_prev[li] = true;
                } else if (inst.op == .zext and inst.data.un.a == prev_id and
                    prev.op == .load and (prev.ty == .i8 or prev.ty == .i16 or prev.ty == .i32))
                {
                    pin_after_prev[li] = true;
                }
            }

            const DataCb = struct {
                ec: *AddEdgeCtx,
                lidx: []const u16,
                dst: u16,
                fn visit(self: *@This(), used_id: InstId) Allocator.Error!void {
                    if (used_id == .none) return;
                    const src = self.lidx[used_id.index()];
                    if (src != std.math.maxInt(u16)) {
                        try self.ec.add(src, self.dst);
                    }
                }
            };
            var dcb: DataCb = .{ .ec = &edge_ctx, .lidx = local_idx, .dst = li };
            try func.forEachOperand(inst, &dcb, Allocator.Error, DataCb.visit);

            switch (memKind(inst)) {
                .pure => {},
                .load => {
                    if (last_barrier) |b| try edge_ctx.add(b, li);
                    loads_since_barrier[num_loads_since_barrier] = li;
                    num_loads_since_barrier += 1;
                },
                .barrier => {
                    if (last_barrier) |b| try edge_ctx.add(b, li);
                    for (loads_since_barrier[0..num_loads_since_barrier]) |ld| {
                        try edge_ctx.add(ld, li);
                    }
                    num_loads_since_barrier = 0;
                    last_barrier = li;
                },
            }
        }

        // 2. Compute bottom-up critical-path height (`height[u] = lat[u] + max_{u->v} height[v]`).
        var li_rev: usize = n;
        while (li_rev > 0) {
            li_rev -= 1;
            var max_succ: u32 = 0;
            var e = edges_head.items[li_rev];
            while (e != NONE) : (e = edges_next.items[e]) {
                const v = edges_to.items[e];
                if (height.items[v] > max_succ) max_succ = height.items[v];
            }
            height.items[li_rev] = @as(u32, lat.items[li_rev]) + max_succ;
        }

        // 3. Greedy critical-path list scheduling (tie-break by original program order).
        for (0..n) |li| {
            if (in_deg.items[li] == 0 and !pin_after_prev[li]) {
                try ready.append(gpa, @intCast(li));
            }
        }

        var changed = false;
        try ordered.ensureTotalCapacity(gpa, n);
        while (ready.items.len > 0) {
            var best_pos: usize = 0;
            var best_node = ready.items[0];
            for (ready.items[1..], 1..) |cand, pos| {
                const hc = height.items[cand];
                const hb = height.items[best_node];
                if (hc > hb or (hc == hb and cand < best_node)) {
                    best_pos = pos;
                    best_node = cand;
                }
            }
            _ = ready.swapRemove(best_pos);

            // Emit `best_node` and any immediately-pinned successor (e.g. `call_ret2` or `zext(load)`)
            // atomically so no independent instruction can interleave between them.
            var cur = best_node;
            while (true) {
                if (cur != ordered.items.len) changed = true;
                ordered.appendAssumeCapacity(insts[cur]);

                var e = edges_head.items[cur];
                while (e != NONE) : (e = edges_next.items[e]) {
                    const v = edges_to.items[e];
                    in_deg.items[v] -= 1;
                    if (in_deg.items[v] == 0 and !pin_after_prev[v]) {
                        try ready.append(gpa, v);
                    }
                }
                if (cur + 1 < n and pin_after_prev[cur + 1]) {
                    std.debug.assert(in_deg.items[cur + 1] == 0);
                    cur += 1;
                } else {
                    break;
                }
            }
        }

        if (changed and ordered.items.len == n) {
            @memcpy(insts[0..n], ordered.items);
            stats.blocks_scheduled += 1;
        }
    }

    return stats;
}

const MemKind = enum { pure, load, barrier };

fn memKind(inst: *const ir.Inst) MemKind {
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
        .float_to_int_s,
        .float_to_int_u,
        .float_cast,
        .f16_to_f32,
        .gpu_pack_f16x2,
        .gpu_pk_fma_f16,
        .ptr_add,
        .ptr_to_int,
        .int_to_ptr,
        .block_param,
        => .pure,
        .load => if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) .barrier else .load,
        // Division/remainder can trap on zero/overflow; stores, calls, volatile/atomic loads,
        // traps, memcpy/memset are strict ordering barriers.
        else => .barrier,
    };
}

fn isHighLatencyOp(op: Opcode) bool {
    return switch (op) {
        .fdiv, .fsqrt, .fexp, .div_s, .div_u, .rem_s, .rem_u => true,
        else => false,
    };
}

fn opLatency(op: Opcode) u16 {
    return switch (op) {
        .fdiv, .fsqrt, .fexp, .div_s, .div_u, .rem_s, .rem_u => 14,
        .fmul, .fma, .gpu_pk_fma_f16, .mul, .load => 4,
        .fadd, .fsub, .int_to_float_s, .int_to_float_u, .float_to_int_s, .float_to_int_u, .float_cast, .f16_to_f32, .gpu_pack_f16x2 => 3,
        .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .arg_addr => 0,
        else => 1,
    };
}
