//! Static call-graph fiber stack-budget analyzer for ZestSSA.
//!
//! Why: Upstream Zig 0.17 allocates 60 MiB fixed virtual stacks per fiber because the runtime
//! has no static bound on call-chain stack depth. Because ZestSSA computes exact per-function
//! frame sizes (`arch/x86_64/frame_layout.zig` / `emit_mir.zig`), propagating worst-case stack
//! usage across the static call graph lets acyclic direct-call async tasks run safely on tiny,
//! exact-sized fiber stacks (typically 4–16 KiB) instead of 60 MiB virtual reservations.
//!
//! How:
//! - Stores function frame records and outgoing direct callee edges in flat, contiguous arrays
//!   (`nodes` + `callee_pool`) indexed via a dense `FnId -> u32` map for cache-friendly O(V + E)
//!   traversal with minimal allocations.
//! - Resolves worst-case stack usage via an explicit-stack iterative 3-color DFS with cycle
//!   detection and persistent memoization (zero compiler call-stack recursion, so deep chains
//!   of thousands of functions never risk overflowing the compiler stack).
//! - Assigns strict monotonic precedence (`unbounded_recursion > unbounded_dynamic_alloca >
//!   unbounded_indirect > unbounded_external > bounded`) so memoizing finished nodes across
//!   overlapping cycles and multiple roots is mathematically sound and order-independent.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const regalloc = @import("regalloc.zig");
const x86_frame = @import("arch/x86_64/frame_layout.zig");

/// Dense function identifier matching `InternPool.Nav.Index` (`u32`) in compiler builds.
pub const FnId = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    pub inline fn index(self: FnId) u32 {
        assert(self != .none);
        return @backingInt(self);
    }

    pub inline fn fromIndex(i: u32) FnId {
        assert(i != std.math.maxInt(u32));
        return @fromBackingInt(i);
    }
};

/// Exact static stack-frame and call-target summary for a single compiled function.
pub const FnStackSummary = struct {
    /// Exact worst-case bytes pushed by this function itself (return address + frame pointer +
    /// callee-saved regs + locals/spills + alignment pad + outgoing call stack args).
    local_frame_bytes: u32,
    /// Direct internal callees referenced by `.call` instructions targeting `.nav` symbols.
    direct_callees: []const FnId = &.{},
    /// True iff the function contains any `.call_indirect` instruction.
    has_indirect_call: bool = false,
    /// Reserved for dynamic stack allocation (`alloca`/VLA) if ever lowered in ZestSSA.
    has_dynamic_alloca: bool = false,
    /// True iff the function directly calls a non-`.nav` symbol (`.extern_sym`, `.lazy_sym`, `.uav`).
    has_external_call: bool = false,
};

/// Heap-owning wrapper around `FnStackSummary` returned by `summarizeFunc`.
pub const OwnedFnStackSummary = struct {
    local_frame_bytes: u32,
    direct_callees: []FnId,
    has_indirect_call: bool,
    has_dynamic_alloca: bool,
    has_external_call: bool,

    pub fn asSummary(self: *const OwnedFnStackSummary) FnStackSummary {
        return .{
            .local_frame_bytes = self.local_frame_bytes,
            .direct_callees = self.direct_callees,
            .has_indirect_call = self.has_indirect_call,
            .has_dynamic_alloca = self.has_dynamic_alloca,
            .has_external_call = self.has_external_call,
        };
    }

    pub fn deinit(self: *OwnedFnStackSummary, gpa: Allocator) void {
        gpa.free(self.direct_callees);
        self.* = undefined;
    }
};

/// Exact static bound for an acyclic, direct-call-only call subgraph.
pub const BoundedBudget = struct {
    /// Worst-case total stack bytes along any call path starting at `root` (saturating).
    max_bytes: u64,
    /// Maximum call-chain depth in frames reachable from `root` (1 for a leaf, saturating).
    deepest_path_len: u32,
};

/// Result of static call-graph stack-budget analysis for a root function.
pub const BudgetResult = union(enum) {
    bounded: BoundedBudget,
    unbounded_recursion: void,
    unbounded_dynamic_alloca: void,
    unbounded_indirect: void,
    unbounded_external: void,
};

/// Default fallback stack size used when static analysis cannot prove a finite bound.
pub const default_unbounded_stack_bytes: usize = 64 * 1024;

/// Default safety headroom added to a proven static bound (yield trampoline / signal headroom).
pub const default_safety_margin_bytes: usize = 4 * 1024;

/// Extracts a deduplicated `OwnedFnStackSummary` by scanning live CFG blocks of `func`.
///
/// How: Walks `func.blocks` (ignoring dead orphaned instructions in `func.insts` left behind
/// by middle-end passes). Direct `.nav` calls are deduplicated into `direct_callees` in
/// deterministic first-seen order; `.call_indirect` sets `has_indirect_call`; calls to
/// `.extern_sym`, `.lazy_sym`, or `.uav` set `has_external_call`.
pub fn summarizeFunc(gpa: Allocator, func: *const ir.Func, local_frame_bytes: u32) Allocator.Error!OwnedFnStackSummary {
    var callees: std.ArrayListUnmanaged(FnId) = .empty;
    errdefer callees.deinit(gpa);
    var seen: std.AutoHashMapUnmanaged(FnId, void) = .empty;
    defer seen.deinit(gpa);

    var has_indirect = false;
    var has_external = false;

    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            switch (inst.op) {
                .call => {
                    switch (inst.data.call.sym_kind) {
                        .nav => {
                            const callee_id = FnId.fromIndex(inst.data.call.sym_id);
                            // Linear scan for tiny callee counts avoids hashing overhead;
                            // switch to hash set once > 8 distinct callees to keep O(I).
                            if (callees.items.len <= 8 and seen.count() == 0) {
                                var dup = false;
                                for (callees.items) |existing| {
                                    if (existing == callee_id) {
                                        dup = true;
                                        break;
                                    }
                                }
                                if (!dup) {
                                    try callees.append(gpa, callee_id);
                                }
                            } else {
                                if (seen.count() == 0) {
                                    try seen.ensureTotalCapacity(gpa, @intCast(callees.items.len + 4));
                                    for (callees.items) |existing| {
                                        seen.putAssumeCapacity(existing, {});
                                    }
                                }
                                const gop = try seen.getOrPut(gpa, callee_id);
                                if (!gop.found_existing) {
                                    try callees.append(gpa, callee_id);
                                }
                            }
                        },
                        .extern_sym, .lazy_sym, .uav => {
                            has_external = true;
                        },
                    }
                },
                .call_indirect => {
                    has_indirect = true;
                },
                else => {},
            }
        }
    }

    return .{
        .local_frame_bytes = local_frame_bytes,
        .direct_callees = try callees.toOwnedSlice(gpa),
        .has_indirect_call = has_indirect,
        .has_dynamic_alloca = false,
        .has_external_call = has_external,
    };
}

/// Flat, data-oriented static call-graph stack-budget analyzer.
///
/// Storage layout:
/// - `nodes` holds compact per-function records indexed `0..V-1`.
/// - `callee_pool` packs all outgoing direct callee `FnId` slices contiguously.
/// - `fn_map` maps sparse `FnId`s (e.g. `InternPool.Nav.Index`) to dense node indices.
/// - `memo` caches resolved `BudgetResult`s across queries and is invalidated automatically
///   whenever `addFunction` mutates the graph.
pub const StackBudgetGraph = struct {
    const NodeRecord = struct {
        fn_id: FnId,
        local_frame_bytes: u32,
        callee_start: u32,
        callee_len: u32,
        has_indirect_call: bool,
        has_dynamic_alloca: bool,
        has_external_call: bool,
    };

    const Color = enum(u2) {
        white = 0,
        gray = 1,
        black = 2,
    };

    /// Strict monotonic priority order for unbounded reasons.
    ///
    /// Why: Making `recursion` strictly highest precedence guarantees that whenever a node `u`
    /// encounters a gray ancestor `w`, every node on the cycle `w -> ... -> u -> w` resolves to
    /// `.unbounded_recursion` regardless of unexplored sibling edges on `w`, keeping single-pass
    /// black-node memoization 100% sound even across tangled overlapping SCCs and multiple roots.
    const UnboundedKind = enum(u8) {
        none = 0,
        external = 1,
        indirect = 2,
        dynamic_alloca = 3,
        recursion = 4,

        inline fn merge(a: UnboundedKind, b: UnboundedKind) UnboundedKind {
            return if (@backingInt(a) >= @backingInt(b)) a else b;
        }
    };

    const DfsFrame = struct {
        node_idx: u32,
        next_callee_offset: u32,
        acc_unbounded: UnboundedKind,
        max_callee_bytes: u64,
        max_callee_depth: u32,
    };

    fn_map: std.AutoHashMapUnmanaged(FnId, u32) = .empty,
    nodes: std.ArrayListUnmanaged(NodeRecord) = .empty,
    callee_pool: std.ArrayListUnmanaged(FnId) = .empty,
    memo: std.ArrayListUnmanaged(?BudgetResult) = .empty,

    pub const empty: StackBudgetGraph = .{};

    pub fn deinit(self: *StackBudgetGraph, gpa: Allocator) void {
        self.fn_map.deinit(gpa);
        self.nodes.deinit(gpa);
        self.callee_pool.deinit(gpa);
        self.memo.deinit(gpa);
        self.* = undefined;
    }

    /// Returns the number of registered functions in the graph.
    pub fn functionCount(self: *const StackBudgetGraph) usize {
        return self.nodes.items.len;
    }

    /// Registers or replaces the stack summary for `fn_id` and invalidates cached budgets.
    pub fn addFunction(self: *StackBudgetGraph, gpa: Allocator, fn_id: FnId, summary: FnStackSummary) Allocator.Error!void {
        assert(fn_id != .none);
        // Pre-reserve both hash map and arrays before mutating so OOM leaves the graph intact.
        try self.callee_pool.ensureUnusedCapacity(gpa, summary.direct_callees.len);
        const gop = try self.fn_map.getOrPut(gpa, fn_id);
        if (!gop.found_existing) {
            errdefer _ = self.fn_map.remove(fn_id);
            try self.nodes.ensureUnusedCapacity(gpa, 1);
            const node_idx: u32 = @intCast(self.nodes.items.len);
            const start: u32 = @intCast(self.callee_pool.items.len);
            self.callee_pool.appendSliceAssumeCapacity(summary.direct_callees);
            self.nodes.appendAssumeCapacity(.{
                .fn_id = fn_id,
                .local_frame_bytes = summary.local_frame_bytes,
                .callee_start = start,
                .callee_len = @intCast(summary.direct_callees.len),
                .has_indirect_call = summary.has_indirect_call,
                .has_dynamic_alloca = summary.has_dynamic_alloca,
                .has_external_call = summary.has_external_call,
            });
            gop.value_ptr.* = node_idx;
        } else {
            const start: u32 = @intCast(self.callee_pool.items.len);
            self.callee_pool.appendSliceAssumeCapacity(summary.direct_callees);
            self.nodes.items[gop.value_ptr.*] = .{
                .fn_id = fn_id,
                .local_frame_bytes = summary.local_frame_bytes,
                .callee_start = start,
                .callee_len = @intCast(summary.direct_callees.len),
                .has_indirect_call = summary.has_indirect_call,
                .has_dynamic_alloca = summary.has_dynamic_alloca,
                .has_external_call = summary.has_external_call,
            };
        }
        // Any graph mutation can resolve previously missing callees or introduce new edges/cycles.
        self.memo.clearRetainingCapacity();
    }

    /// Extracts call targets from an `ir.Func` and registers it with exact `local_frame_bytes`.
    pub fn addIrFunc(self: *StackBudgetGraph, gpa: Allocator, fn_id: FnId, func: *const ir.Func, local_frame_bytes: u32) Allocator.Error!void {
        var owned = try summarizeFunc(gpa, func, local_frame_bytes);
        defer owned.deinit(gpa);
        try self.addFunction(gpa, fn_id, owned.asSummary());
    }

    inline fn initNodeUnbounded(node: NodeRecord) UnboundedKind {
        var kind: UnboundedKind = .none;
        if (node.has_external_call) kind = kind.merge(.external);
        if (node.has_indirect_call) kind = kind.merge(.indirect);
        if (node.has_dynamic_alloca) kind = kind.merge(.dynamic_alloca);
        return kind;
    }

    inline fn applyChildResult(parent: *DfsFrame, child: BudgetResult) void {
        switch (child) {
            .bounded => |b| {
                if (b.max_bytes > parent.max_callee_bytes) {
                    parent.max_callee_bytes = b.max_bytes;
                }
                if (b.deepest_path_len > parent.max_callee_depth) {
                    parent.max_callee_depth = b.deepest_path_len;
                }
            },
            .unbounded_external => parent.acc_unbounded = parent.acc_unbounded.merge(.external),
            .unbounded_indirect => parent.acc_unbounded = parent.acc_unbounded.merge(.indirect),
            .unbounded_dynamic_alloca => parent.acc_unbounded = parent.acc_unbounded.merge(.dynamic_alloca),
            .unbounded_recursion => parent.acc_unbounded = parent.acc_unbounded.merge(.recursion),
        }
    }

    /// Computes the exact worst-case static stack budget reachable from `root`.
    ///
    /// Complexity: O(V + E) amortized across repeated queries via persistent memoization.
    /// Uses an explicit heap-backed DFS stack (`work_stack`) so arbitrarily deep call graphs
    /// never risk overflowing the compiler's own stack.
    pub fn computeBudget(self: *StackBudgetGraph, gpa: Allocator, root: FnId) Allocator.Error!BudgetResult {
        const root_idx = self.fn_map.get(root) orelse return .unbounded_external;
        const num_nodes = self.nodes.items.len;

        if (self.memo.items.len != num_nodes) {
            try self.memo.resize(gpa, num_nodes);
            @memset(self.memo.items, null);
        }
        if (self.memo.items[root_idx]) |cached| {
            return cached;
        }

        const colors = try gpa.alloc(Color, num_nodes);
        defer gpa.free(colors);
        @memset(colors, .white);

        var work_stack: std.ArrayListUnmanaged(DfsFrame) = .empty;
        defer work_stack.deinit(gpa);

        const root_node = self.nodes.items[root_idx];
        colors[root_idx] = .gray;
        try work_stack.append(gpa, .{
            .node_idx = root_idx,
            .next_callee_offset = 0,
            .acc_unbounded = initNodeUnbounded(root_node),
            .max_callee_bytes = 0,
            .max_callee_depth = 0,
        });

        while (work_stack.items.len > 0) {
            const top_idx = work_stack.items.len - 1;
            const u = work_stack.items[top_idx].node_idx;
            const node = self.nodes.items[u];

            if (work_stack.items[top_idx].next_callee_offset < node.callee_len) {
                const offset = work_stack.items[top_idx].next_callee_offset;
                work_stack.items[top_idx].next_callee_offset = offset + 1;
                const callee_fn_id = self.callee_pool.items[node.callee_start + offset];

                const v = self.fn_map.get(callee_fn_id) orelse {
                    work_stack.items[top_idx].acc_unbounded = work_stack.items[top_idx].acc_unbounded.merge(.external);
                    continue;
                };

                if (self.memo.items[v]) |cached| {
                    applyChildResult(&work_stack.items[top_idx], cached);
                    continue;
                }

                switch (colors[v]) {
                    .white => {
                        const child_node = self.nodes.items[v];
                        colors[v] = .gray;
                        try work_stack.append(gpa, .{
                            .node_idx = v,
                            .next_callee_offset = 0,
                            .acc_unbounded = initNodeUnbounded(child_node),
                            .max_callee_bytes = 0,
                            .max_callee_depth = 0,
                        });
                    },
                    .gray => {
                        work_stack.items[top_idx].acc_unbounded = work_stack.items[top_idx].acc_unbounded.merge(.recursion);
                    },
                    .black => {
                        applyChildResult(&work_stack.items[top_idx], self.memo.items[v].?);
                    },
                }
            } else {
                const finished = work_stack.pop().?;
                const res: BudgetResult = switch (finished.acc_unbounded) {
                    .none => .{ .bounded = .{
                        .max_bytes = @as(u64, node.local_frame_bytes) +| finished.max_callee_bytes,
                        .deepest_path_len = @as(u32, 1) +| finished.max_callee_depth,
                    } },
                    .external => .unbounded_external,
                    .indirect => .unbounded_indirect,
                    .dynamic_alloca => .unbounded_dynamic_alloca,
                    .recursion => .unbounded_recursion,
                };
                colors[u] = .black;
                self.memo.items[u] = res;

                if (work_stack.items.len > 0) {
                    applyChildResult(&work_stack.items[work_stack.items.len - 1], res);
                } else {
                    return res;
                }
            }
        }
        unreachable;
    }
};

/// Recommends a page-aligned fiber stack size in bytes from a static `BudgetResult`.
///
/// How:
/// - For `.bounded`, adds `default_safety_margin_bytes` (4 KiB headroom for context-switch
///   trampoline and leaf runtime helpers) using saturating arithmetic, clamps up to
///   `min_bytes`, and rounds up to a multiple of `page_size` without overflowing `usize`.
/// - For any unbounded variant, falls back to `@max(default_unbounded_stack_bytes, min_bytes)`
///   rounded up to a multiple of `page_size`.
pub fn recommendFiberStackSize(budget: BudgetResult, min_bytes: usize, page_size: usize) usize {
    const eff_page: usize = if (page_size == 0) 4096 else page_size;
    assert(std.math.isPowerOfTwo(eff_page));

    const target_bytes: usize = switch (budget) {
        .bounded => |b| blk: {
            const with_margin: u64 = b.max_bytes +| @as(u64, default_safety_margin_bytes);
            const clamped: usize = @intCast(@min(with_margin, @as(u64, std.math.maxInt(usize))));
            break :blk @max(clamped, min_bytes);
        },
        .unbounded_recursion, .unbounded_dynamic_alloca, .unbounded_indirect, .unbounded_external => @max(default_unbounded_stack_bytes, min_bytes),
    };

    const max_aligned = std.mem.alignBackward(usize, std.math.maxInt(usize), eff_page);
    if (target_bytes >= max_aligned) return max_aligned;
    return std.mem.alignForward(usize, target_bytes, eff_page);
}

/// Thread-safe module-level collector accumulating per-function ZestSSA stack summaries
/// across parallel codegen workers and emitting a sorted transitive call-graph report.
///
/// Why: ZestSSA compiles functions concurrently across worker threads in arbitrary order.
/// Storing each function's local frame size, deduplicated direct callee `FnId`s, and owned
/// FQN string inside a mutex-guarded collector lets `Compilation.update` materialize the
/// complete call graph once codegen finishes and report exact transitive stack bounds
/// deterministically regardless of thread scheduling.
///
/// How:
/// - `recordIrFunc` runs `summarizeFunc` and duplicates `name` *before* acquiring `mutex`,
///   keeping the critical section minimal.
/// - `names` maps each recorded `FnId` to an owned slice so `InternPool` resizes or
///   post-codegen resets cannot dangle; re-recording the same `FnId` frees the old name.
/// - `writeReport` sorts recorded functions by `(name, fn_id)` and resolves each root via
///   `StackBudgetGraph.computeBudget` (which memoizes shared subgraphs in O(V + E)).
/// - `deinit` frees every owned name and resets the collector to `.empty` so repeated
///   compilations or leak-checked tests leave zero residual allocations.
pub const StackBudgetCollector = struct {
    mutex: std.Io.Mutex = .init,
    graph: StackBudgetGraph = .empty,
    names: std.AutoHashMapUnmanaged(FnId, []u8) = .empty,

    pub const empty: StackBudgetCollector = .{};

    /// Frees all accumulated graph storage and owned symbol names and resets to `.empty`.
    pub fn deinit(self: *StackBudgetCollector, gpa: Allocator) void {
        var it = self.names.valueIterator();
        while (it.next()) |name_ptr| {
            gpa.free(name_ptr.*);
        }
        self.names.deinit(gpa);
        self.graph.deinit(gpa);
        self.* = .empty;
    }

    /// Returns the number of distinct functions currently recorded.
    pub fn count(self: *const StackBudgetCollector) usize {
        return self.graph.functionCount();
    }

    /// Records (or replaces) a function's stack summary and owned symbol name thread-safely.
    ///
    /// OOM-safe: pre-allocates `name_copy` and reserves `names` capacity before mutating
    /// `graph` so an allocation failure never leaves `graph` and `names` out of sync.
    pub fn recordSummary(
        self: *StackBudgetCollector,
        io: std.Io,
        gpa: Allocator,
        fn_id: FnId,
        name: []const u8,
        summary: FnStackSummary,
    ) Allocator.Error!void {
        const name_copy = try gpa.dupe(u8, name);
        errdefer gpa.free(name_copy);

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        try self.names.ensureUnusedCapacity(gpa, 1);
        try self.graph.addFunction(gpa, fn_id, summary);
        const gop = self.names.getOrPutAssumeCapacity(fn_id);
        if (gop.found_existing) {
            gpa.free(gop.value_ptr.*);
        }
        gop.value_ptr.* = name_copy;
    }

    /// Extracts direct callees and call flags from `func` outside the lock, then records
    /// the resulting summary under `mutex`.
    pub fn recordIrFunc(
        self: *StackBudgetCollector,
        io: std.Io,
        gpa: Allocator,
        fn_id: FnId,
        name: []const u8,
        func: *const ir.Func,
        local_frame_bytes: u32,
    ) Allocator.Error!void {
        var owned = try summarizeFunc(gpa, func, local_frame_bytes);
        defer owned.deinit(gpa);
        try self.recordSummary(io, gpa, fn_id, name, owned.asSummary());
    }

    /// Computes transitive stack budgets for all recorded functions and writes one sorted
    /// `ZEST_STACK_BUDGET_GRAPH:` line per function to `writer`.
    ///
    /// Caller must hold exclusive access to `self` (e.g. after detaching from the registry
    /// at the end of compilation).
    pub fn writeReport(
        self: *StackBudgetCollector,
        gpa: Allocator,
        writer: *std.Io.Writer,
        min_stack_bytes: usize,
        page_size: usize,
    ) (Allocator.Error || std.Io.Writer.Error)!void {
        const n = self.graph.nodes.items.len;
        if (n == 0) return;

        const SortEntry = struct {
            name: []const u8,
            fn_id: FnId,
            local_frame_bytes: u32,

            fn lessThan(_: void, a: @This(), b: @This()) bool {
                const ord = std.mem.order(u8, a.name, b.name);
                if (ord != .eq) return ord == .lt;
                return a.fn_id.index() < b.fn_id.index();
            }
        };

        const entries = try gpa.alloc(SortEntry, n);
        defer gpa.free(entries);

        for (self.graph.nodes.items, 0..) |node, i| {
            entries[i] = .{
                .name = self.names.get(node.fn_id) orelse "<unnamed>",
                .fn_id = node.fn_id,
                .local_frame_bytes = node.local_frame_bytes,
            };
        }
        std.mem.sort(SortEntry, entries, {}, SortEntry.lessThan);

        for (entries) |e| {
            const budget = try self.graph.computeBudget(gpa, e.fn_id);
            const rec_stack = recommendFiberStackSize(budget, min_stack_bytes, page_size);
            switch (budget) {
                .bounded => |b| try writer.print(
                    "ZEST_STACK_BUDGET_GRAPH: {s} local={d}B total={d}B depth={d} rec_stack={d}B\n",
                    .{ e.name, e.local_frame_bytes, b.max_bytes, b.deepest_path_len, rec_stack },
                ),
                .unbounded_recursion => try writer.print(
                    "ZEST_STACK_BUDGET_GRAPH: {s} local={d}B total=unbounded_recursion rec_stack={d}B\n",
                    .{ e.name, e.local_frame_bytes, rec_stack },
                ),
                .unbounded_dynamic_alloca => try writer.print(
                    "ZEST_STACK_BUDGET_GRAPH: {s} local={d}B total=unbounded_dynamic_alloca rec_stack={d}B\n",
                    .{ e.name, e.local_frame_bytes, rec_stack },
                ),
                .unbounded_indirect => try writer.print(
                    "ZEST_STACK_BUDGET_GRAPH: {s} local={d}B total=unbounded_indirect rec_stack={d}B\n",
                    .{ e.name, e.local_frame_bytes, rec_stack },
                ),
                .unbounded_external => try writer.print(
                    "ZEST_STACK_BUDGET_GRAPH: {s} local={d}B total=unbounded_external rec_stack={d}B\n",
                    .{ e.name, e.local_frame_bytes, rec_stack },
                ),
            }
        }
    }
};

// =============================================================================
// Unit Tests (TDD)
// =============================================================================

const testing = std.testing;

test "stack_budget: leaf function and recommendFiberStackSize rounding" {
    const gpa = testing.allocator;
    var graph: StackBudgetGraph = .empty;
    defer graph.deinit(gpa);

    const f_leaf = FnId.fromIndex(1);
    try graph.addFunction(gpa, f_leaf, .{ .local_frame_bytes = 24 });

    const res = try graph.computeBudget(gpa, f_leaf);
    try testing.expectEqual(BudgetResult{ .bounded = .{ .max_bytes = 24, .deepest_path_len = 1 } }, res);

    // 24B + 4096B margin = 4120B -> rounds up to 8192B (2 x 4KiB pages) when min_bytes = 4096.
    try testing.expectEqual(@as(usize, 8192), recommendFiberStackSize(res, 4096, 4096));
    // Respects higher `min_bytes` floor (16 KiB).
    try testing.expectEqual(@as(usize, 16 * 1024), recommendFiberStackSize(res, 16 * 1024, 4096));
    // Unbounded falls back to default (64 KiB) or `min_bytes` if larger, rounded to page size.
    try testing.expectEqual(@as(usize, 64 * 1024), recommendFiberStackSize(.unbounded_recursion, 4096, 4096));
    try testing.expectEqual(@as(usize, 128 * 1024), recommendFiberStackSize(.unbounded_indirect, 128 * 1024, 4096));
    // Overflow safety near maxInt(u64) / maxInt(usize).
    const huge: BudgetResult = .{ .bounded = .{ .max_bytes = std.math.maxInt(u64), .deepest_path_len = 1 } };
    const rec_huge = recommendFiberStackSize(huge, 4096, 4096);
    try testing.expect(rec_huge % 4096 == 0);
    try testing.expect(rec_huge > 0);
}

test "stack_budget: diamond DAG picks max path (not sum) and memoizes across roots" {
    const gpa = testing.allocator;
    var graph: StackBudgetGraph = .empty;
    defer graph.deinit(gpa);

    // A(32) -> B(128) -> D(16)  [path = 176]
    //       -> C(48)  -> D(16)  [path = 96]
    // Shared leaf D must NOT be double-counted, and A must select max(B, C) = 128+16 = 144.
    const f_a = FnId.fromIndex(10);
    const f_b = FnId.fromIndex(11);
    const f_c = FnId.fromIndex(12);
    const f_d = FnId.fromIndex(13);

    try graph.addFunction(gpa, f_d, .{ .local_frame_bytes = 16 });
    try graph.addFunction(gpa, f_b, .{ .local_frame_bytes = 128, .direct_callees = &.{f_d} });
    try graph.addFunction(gpa, f_c, .{ .local_frame_bytes = 48, .direct_callees = &.{f_d} });
    try graph.addFunction(gpa, f_a, .{ .local_frame_bytes = 32, .direct_callees = &.{ f_b, f_c } });

    try testing.expectEqual(
        BudgetResult{ .bounded = .{ .max_bytes = 176, .deepest_path_len = 3 } },
        try graph.computeBudget(gpa, f_a),
    );
    // Repeated query on sub-roots reuses memo cleanly.
    try testing.expectEqual(
        BudgetResult{ .bounded = .{ .max_bytes = 64, .deepest_path_len = 2 } },
        try graph.computeBudget(gpa, f_c),
    );
    try testing.expectEqual(
        BudgetResult{ .bounded = .{ .max_bytes = 16, .deepest_path_len = 1 } },
        try graph.computeBudget(gpa, f_d),
    );
}

test "stack_budget: 1000-node linear chain succeeds via iterative DFS without stack overflow" {
    const gpa = testing.allocator;
    var graph: StackBudgetGraph = .empty;
    defer graph.deinit(gpa);

    const chain_len: u32 = 1000;
    var i: u32 = 0;
    while (i < chain_len) : (i += 1) {
        const id = FnId.fromIndex(i);
        if (i + 1 < chain_len) {
            const next = FnId.fromIndex(i + 1);
            try graph.addFunction(gpa, id, .{
                .local_frame_bytes = 32,
                .direct_callees = &.{next},
            });
        } else {
            try graph.addFunction(gpa, id, .{ .local_frame_bytes = 32 });
        }
    }

    const res = try graph.computeBudget(gpa, FnId.fromIndex(0));
    try testing.expectEqual(
        BudgetResult{ .bounded = .{ .max_bytes = 32 * chain_len, .deepest_path_len = chain_len } },
        res,
    );
}

test "stack_budget: direct recursion, mutual recursion A->B->C->A, and overlapping SCC" {
    const gpa = testing.allocator;
    var graph: StackBudgetGraph = .empty;
    defer graph.deinit(gpa);

    // Direct self-recursion: R -> R
    const f_self = FnId.fromIndex(100);
    try graph.addFunction(gpa, f_self, .{ .local_frame_bytes = 32, .direct_callees = &.{f_self} });
    try testing.expectEqual(BudgetResult.unbounded_recursion, try graph.computeBudget(gpa, f_self));

    // Mutual recursion: A -> B -> C -> A, plus bounded leaf L called by B, plus entry E -> A,
    // plus cross-edge D inside overlapping SCC (B -> D -> C) AND indirect call on A!
    // Recursion has highest precedence so every node in the SCC consistently reports recursion.
    const f_e = FnId.fromIndex(200);
    const f_a = FnId.fromIndex(201);
    const f_b = FnId.fromIndex(202);
    const f_c = FnId.fromIndex(203);
    const f_l = FnId.fromIndex(204);
    const f_d = FnId.fromIndex(205);
    try graph.addFunction(gpa, f_l, .{ .local_frame_bytes = 16 });
    try graph.addFunction(gpa, f_a, .{ .local_frame_bytes = 32, .direct_callees = &.{f_b}, .has_indirect_call = true });
    try graph.addFunction(gpa, f_b, .{ .local_frame_bytes = 48, .direct_callees = &.{ f_l, f_c, f_d } });
    try graph.addFunction(gpa, f_c, .{ .local_frame_bytes = 64, .direct_callees = &.{f_a} });
    try graph.addFunction(gpa, f_d, .{ .local_frame_bytes = 24, .direct_callees = &.{f_c} });
    try graph.addFunction(gpa, f_e, .{ .local_frame_bytes = 16, .direct_callees = &.{f_a} });

    try testing.expectEqual(BudgetResult.unbounded_recursion, try graph.computeBudget(gpa, f_e));
    try testing.expectEqual(BudgetResult.unbounded_recursion, try graph.computeBudget(gpa, f_a));
    try testing.expectEqual(BudgetResult.unbounded_recursion, try graph.computeBudget(gpa, f_b));
    try testing.expectEqual(BudgetResult.unbounded_recursion, try graph.computeBudget(gpa, f_c));
    try testing.expectEqual(BudgetResult.unbounded_recursion, try graph.computeBudget(gpa, f_d));
    // Bounded leaf inside same graph still computes bounded!
    try testing.expectEqual(
        BudgetResult{ .bounded = .{ .max_bytes = 16, .deepest_path_len = 1 } },
        try graph.computeBudget(gpa, f_l),
    );
}

test "stack_budget: non-cyclic entry into 2-cycle, order-independent 3-cycle starts, and u64/u32 saturation" {
    const gpa = testing.allocator;

    // 1. Non-cyclic entry `A -> {B, C}` into 2-cycle `B <-> C` (with bounded leaf `L` on `A`).
    {
        var graph: StackBudgetGraph = .empty;
        defer graph.deinit(gpa);
        const f_a = FnId.fromIndex(1);
        const f_b = FnId.fromIndex(2);
        const f_c = FnId.fromIndex(3);
        const f_l = FnId.fromIndex(4);
        try graph.addFunction(gpa, f_l, .{ .local_frame_bytes = 16 });
        try graph.addFunction(gpa, f_b, .{ .local_frame_bytes = 32, .direct_callees = &.{f_c} });
        try graph.addFunction(gpa, f_c, .{ .local_frame_bytes = 48, .direct_callees = &.{f_b} });
        try graph.addFunction(gpa, f_a, .{ .local_frame_bytes = 24, .direct_callees = &.{ f_l, f_b, f_c } });

        try testing.expectEqual(BudgetResult.unbounded_recursion, try graph.computeBudget(gpa, f_a));
        try testing.expectEqual(BudgetResult.unbounded_recursion, try graph.computeBudget(gpa, f_b));
        try testing.expectEqual(BudgetResult.unbounded_recursion, try graph.computeBudget(gpa, f_c));
        try testing.expectEqual(
            BudgetResult{ .bounded = .{ .max_bytes = 16, .deepest_path_len = 1 } },
            try graph.computeBudget(gpa, f_l),
        );
    }

    // 2. Starting from every node of `A -> B -> C -> A` (with mixed indirect/external sibling
    //    flags) on fresh graphs must consistently report `.unbounded_recursion` regardless of root.
    const starts = [_]FnId{ FnId.fromIndex(10), FnId.fromIndex(11), FnId.fromIndex(12) };
    for (starts) |start_root| {
        var g: StackBudgetGraph = .empty;
        defer g.deinit(gpa);
        const a = FnId.fromIndex(10);
        const b = FnId.fromIndex(11);
        const c = FnId.fromIndex(12);
        const missing = FnId.fromIndex(99);
        try g.addFunction(gpa, a, .{ .local_frame_bytes = 32, .direct_callees = &.{ b, missing } });
        try g.addFunction(gpa, b, .{ .local_frame_bytes = 48, .direct_callees = &.{c}, .has_indirect_call = true });
        try g.addFunction(gpa, c, .{ .local_frame_bytes = 64, .direct_callees = &.{a} });

        try testing.expectEqual(BudgetResult.unbounded_recursion, try g.computeBudget(gpa, start_root));
        for (starts) |other| {
            try testing.expectEqual(BudgetResult.unbounded_recursion, try g.computeBudget(gpa, other));
        }
    }

    // 3. u64 accumulation beyond maxInt(u32) AND saturating arithmetic at maxInt(u64) / maxInt(u32).
    {
        var g: StackBudgetGraph = .empty;
        defer g.deinit(gpa);
        const max_u32 = std.math.maxInt(u32);
        const n0 = FnId.fromIndex(50);
        const n1 = FnId.fromIndex(51);
        const n2 = FnId.fromIndex(52);
        try g.addFunction(gpa, n2, .{ .local_frame_bytes = max_u32 });
        try g.addFunction(gpa, n1, .{ .local_frame_bytes = max_u32, .direct_callees = &.{n2} });
        try g.addFunction(gpa, n0, .{ .local_frame_bytes = max_u32, .direct_callees = &.{n1} });

        try testing.expectEqual(
            BudgetResult{ .bounded = .{ .max_bytes = @as(u64, max_u32) * 3, .deepest_path_len = 3 } },
            try g.computeBudget(gpa, n0),
        );

        // White-box saturation verification: pre-seed `n2`'s memo near `maxInt(u64)` and at
        // `maxInt(u32)` depth, clear `n1`/`n0`, and confirm `computeBudget(n1)` saturates
        // cleanly without integer overflow!
        const idx0 = g.fn_map.get(n0).?;
        const idx1 = g.fn_map.get(n1).?;
        const idx2 = g.fn_map.get(n2).?;
        g.memo.items[idx0] = null;
        g.memo.items[idx1] = null;
        g.memo.items[idx2] = .{ .bounded = .{
            .max_bytes = std.math.maxInt(u64) - 10,
            .deepest_path_len = std.math.maxInt(u32),
        } };
        try testing.expectEqual(
            BudgetResult{ .bounded = .{
                .max_bytes = std.math.maxInt(u64),
                .deepest_path_len = std.math.maxInt(u32),
            } },
            try g.computeBudget(gpa, n1),
        );
    }
}

test "stack_budget: indirect call, external/unknown callee, dynamic alloca, and memo invalidation" {
    const gpa = testing.allocator;
    var graph: StackBudgetGraph = .empty;
    defer graph.deinit(gpa);

    const f_root_ind = FnId.fromIndex(300);
    const f_ind = FnId.fromIndex(301);
    try graph.addFunction(gpa, f_ind, .{ .local_frame_bytes = 40, .has_indirect_call = true });
    try graph.addFunction(gpa, f_root_ind, .{ .local_frame_bytes = 24, .direct_callees = &.{f_ind} });
    try testing.expectEqual(BudgetResult.unbounded_indirect, try graph.computeBudget(gpa, f_root_ind));

    // Unknown/external callee (not registered in graph).
    const f_caller = FnId.fromIndex(400);
    const f_missing = FnId.fromIndex(401);
    try graph.addFunction(gpa, f_caller, .{ .local_frame_bytes = 32, .direct_callees = &.{f_missing} });
    try testing.expectEqual(BudgetResult.unbounded_external, try graph.computeBudget(gpa, f_caller));
    // Unknown root itself also reports unbounded_external.
    try testing.expectEqual(BudgetResult.unbounded_external, try graph.computeBudget(gpa, FnId.fromIndex(999)));

    // Once `f_missing` IS registered, stale `.unbounded_external` memo MUST be invalidated!
    try graph.addFunction(gpa, f_missing, .{ .local_frame_bytes = 48 });
    try testing.expectEqual(
        BudgetResult{ .bounded = .{ .max_bytes = 80, .deepest_path_len = 2 } },
        try graph.computeBudget(gpa, f_caller),
    );

    // Updating an existing function replaces its summary and invalidates cached budgets.
    try graph.addFunction(gpa, f_missing, .{ .local_frame_bytes = 128 });
    try testing.expectEqual(
        BudgetResult{ .bounded = .{ .max_bytes = 160, .deepest_path_len = 2 } },
        try graph.computeBudget(gpa, f_caller),
    );

    // Dynamic alloca in callee.
    const f_dyn = FnId.fromIndex(500);
    const f_dyn_caller = FnId.fromIndex(501);
    try graph.addFunction(gpa, f_dyn, .{ .local_frame_bytes = 32, .has_dynamic_alloca = true });
    try graph.addFunction(gpa, f_dyn_caller, .{ .local_frame_bytes = 16, .direct_callees = &.{f_dyn} });
    try testing.expectEqual(BudgetResult.unbounded_dynamic_alloca, try graph.computeBudget(gpa, f_dyn_caller));
}

test "stack_budget: summarizeFunc deduplicates callees and detects call_indirect & extern_sym" {
    const gpa = testing.allocator;

    var f = ir.Func.init("mixed_calls", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const fn_ptr = try f.addBlockParam(gpa, bb0, .ptr);

    // Duplicate direct calls to nav 10 and 20, plus 12 distinct nav callees to exercise hash dedup path.
    _ = try f.addCall(gpa, bb0, .void, .nav, 10, 0, &.{});
    _ = try f.addCall(gpa, bb0, .void, .nav, 10, 0, &.{});
    var k: u32 = 11;
    while (k <= 22) : (k += 1) {
        _ = try f.addCall(gpa, bb0, .void, .nav, k, 0, &.{});
    }
    _ = try f.addCall(gpa, bb0, .void, .nav, 20, 0, &.{});
    _ = try f.addCall(gpa, bb0, .void, .extern_sym, 55, 0, &.{});
    const ind_args = try f.addInstList(gpa, &.{fn_ptr});
    _ = try f.appendInst(gpa, bb0, .call_indirect, .void, .{
        .call = .{ .sym_kind = .nav, .sym_id = 0, .args = ind_args, .cc = 0 },
    });
    _ = try f.addRet(gpa, bb0, &.{});

    var summary = try summarizeFunc(gpa, &f, 64);
    defer summary.deinit(gpa);

    try testing.expectEqual(@as(u32, 64), summary.local_frame_bytes);
    try testing.expectEqual(@as(usize, 13), summary.direct_callees.len);
    try testing.expect(summary.has_indirect_call);
    try testing.expect(summary.has_external_call);
    try testing.expect(!summary.has_dynamic_alloca);
}

test "stack_budget: x86_64 frame layout integration (frameless leaf vs framed spills + callee-saved + IR call extraction)" {
    const gpa = testing.allocator;

    // 1. Frameless leaf: `fn add(a: i64, b: i64) i64 { return a + b; }`
    //    No callee-saved GP regs, no spills, no calls -> `!has_frame`, exact total = 8B (ret addr).
    var f_leaf = ir.Func.init("leaf_add", .{ .ptr_bits = 64, .endian = .little });
    defer f_leaf.deinit(gpa);
    try f_leaf.addRetType(gpa, .i64);
    const bb_leaf = try f_leaf.addBlock(gpa);
    const a = try f_leaf.addBlockParam(gpa, bb_leaf, .i64);
    const b = try f_leaf.addBlockParam(gpa, bb_leaf, .i64);
    const sum = try f_leaf.appendInst(gpa, bb_leaf, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
    _ = try f_leaf.addRet(gpa, bb_leaf, &.{sum});

    var layout_leaf = try x86_frame.compute(gpa, &f_leaf, .{});
    defer layout_leaf.deinit(gpa);

    try testing.expect(!layout_leaf.has_frame);
    try testing.expectEqual(@as(u32, 8), layout_leaf.totalStackBytes(0));

    // 2. Framed function with local StackSlot (40B, align 8), 2 callee-saved GP regs (16B),
    //    2 RA spill slots (8B + 16B = 24B), and a direct `.nav` call to `f_leaf` (id 77).
    var f_caller = ir.Func.init("framed_caller", .{ .ptr_bits = 64, .endian = .little });
    defer f_caller.deinit(gpa);
    try f_caller.addRetType(gpa, .i64);
    const slot = try f_caller.addSlot(gpa, .{ .size = 40, .alignment = 8 });
    const bb_c = try f_caller.addBlock(gpa);
    const p0 = try f_caller.addBlockParam(gpa, bb_c, .i64);
    const p1 = try f_caller.addBlockParam(gpa, bb_c, .i64);
    const sp = try f_caller.appendInst(gpa, bb_c, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    _ = try f_caller.appendInst(gpa, bb_c, .store, .void, .{ .store = .{ .ptr = sp, .val = p0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
    const call_res = try f_caller.addCall(gpa, bb_c, .i64, .nav, 77, 0, &.{ p0, p1 });
    const ld = try f_caller.appendInst(gpa, bb_c, .load, .i64, .{ .load = .{ .ptr = sp, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
    const t = try f_caller.appendInst(gpa, bb_c, .add, .i64, .{ .bin = .{ .a = call_res, .b = ld } });
    _ = try f_caller.addRet(gpa, bb_c, &.{t});

    const spills = [_]regalloc.SpillSlotInfo{
        .{ .size = 8, .alignment = 8 },
        .{ .size = 16, .alignment = 16 },
    };
    // 2 callee-saved regs (16B): frame_cursor = 16 -> +40B slot (align 8) = 56 ->
    // +8B spill (align 8) = 64 -> +16B spill (align 16) = 80 -> alignForward(80, 16) = 80 ->
    // sub_rsp_bytes = 80 - 16 = 64. Total (no AVX) = 8(ret) + 8(rbp) + 16(saved) + 64(sub_rsp) = 96B!
    var layout_c = try x86_frame.compute(gpa, &f_caller, .{
        .used_callee_saved_gp = (@as(u64, 1) << 3) | (@as(u64, 1) << 12),
        .spill_slots = &spills,
        .has_calls = true,
        .has_avx = false,
    });
    defer layout_c.deinit(gpa);

    try testing.expect(layout_c.has_frame);
    try testing.expectEqual(@as(u8, 2), layout_c.saved_gp_count);
    try testing.expectEqual(@as(u32, 16), layout_c.saved_bytes);
    try testing.expectEqual(@as(u32, 64), layout_c.sub_rsp_bytes);
    try testing.expectEqual(@as(u32, 96), layout_c.totalStackBytes(0));

    // With AVX enabled (`has_avx = true`), `.auto` callers stay 16B aligned (callees needing >16B
    // self-align via `and rsp, -32`), while explicit `call_stack_align = 32` adds 16B worst-case
    // alignment pad -> 112B!
    var layout_c_avx = try x86_frame.compute(gpa, &f_caller, .{
        .used_callee_saved_gp = (@as(u64, 1) << 3) | (@as(u64, 1) << 12),
        .spill_slots = &spills,
        .has_calls = true,
        .has_avx = true,
    });
    defer layout_c_avx.deinit(gpa);
    try testing.expect(!layout_c_avx.needs_dynamic_align);
    try testing.expectEqual(@as(u32, 0), layout_c_avx.dynamic_align_pad_bytes);
    try testing.expectEqual(@as(u32, 96), layout_c_avx.totalStackBytes(0));

    f_caller.call_stack_align = 32;
    var layout_c_avx32 = try x86_frame.compute(gpa, &f_caller, .{
        .used_callee_saved_gp = (@as(u64, 1) << 3) | (@as(u64, 1) << 12),
        .spill_slots = &spills,
        .has_calls = true,
        .has_avx = true,
    });
    defer layout_c_avx32.deinit(gpa);
    try testing.expect(layout_c_avx32.needs_dynamic_align);
    try testing.expectEqual(@as(u32, 16), layout_c_avx32.dynamic_align_pad_bytes);
    try testing.expectEqual(@as(u32, 112), layout_c_avx32.totalStackBytes(0));
    f_caller.call_stack_align = 16;

    // Wire both IR functions directly into `StackBudgetGraph` and resolve exact end-to-end budget!
    var graph: StackBudgetGraph = .empty;
    defer graph.deinit(gpa);
    const id_leaf = FnId.fromIndex(77);
    const id_caller = FnId.fromIndex(78);
    try graph.addIrFunc(gpa, id_leaf, &f_leaf, layout_leaf.totalStackBytes(0));
    try graph.addIrFunc(gpa, id_caller, &f_caller, layout_c.totalStackBytes(0));

    const budget = try graph.computeBudget(gpa, id_caller);
    try testing.expectEqual(
        BudgetResult{ .bounded = .{
            .max_bytes = 96 + 8,
            .deepest_path_len = 2,
        } },
        budget,
    );
}

test "stack_budget: StackBudgetCollector emits sorted deterministic transitive graph report and resets cleanly" {
    const gpa = testing.allocator;
    const io = testing.io;

    var collector: StackBudgetCollector = .empty;
    defer collector.deinit(gpa);

    // Record out-of-order: diamond DAG (root -> {left, right} -> leaf), recursive fn,
    // indirect-call fn, external-call fn, and dynamic-alloca fn.
    const id_leaf = FnId.fromIndex(10);
    const id_left = FnId.fromIndex(11);
    const id_right = FnId.fromIndex(12);
    const id_root = FnId.fromIndex(13);
    const id_rec = FnId.fromIndex(14);
    const id_ind = FnId.fromIndex(15);
    const id_ext = FnId.fromIndex(16);
    const id_dyn = FnId.fromIndex(17);

    // Record initial version of `leaf`, then overwrite it to prove zero leaks on re-record.
    try collector.recordSummary(io, gpa, id_leaf, "z_old_leaf", .{ .local_frame_bytes = 999 });
    try collector.recordSummary(io, gpa, id_root, "app.diamondRoot", .{
        .local_frame_bytes = 32,
        .direct_callees = &.{ id_left, id_right },
    });
    try collector.recordSummary(io, gpa, id_rec, "app.recurse", .{
        .local_frame_bytes = 48,
        .direct_callees = &.{id_rec},
    });
    try collector.recordSummary(io, gpa, id_leaf, "app.leaf", .{ .local_frame_bytes = 16 });
    try collector.recordSummary(io, gpa, id_right, "app.right", .{
        .local_frame_bytes = 48,
        .direct_callees = &.{id_leaf},
    });
    try collector.recordSummary(io, gpa, id_left, "app.left", .{
        .local_frame_bytes = 128,
        .direct_callees = &.{id_leaf},
    });
    try collector.recordSummary(io, gpa, id_ind, "app.indirect", .{
        .local_frame_bytes = 24,
        .has_indirect_call = true,
    });
    try collector.recordSummary(io, gpa, id_ext, "app.external", .{
        .local_frame_bytes = 24,
        .has_external_call = true,
    });
    try collector.recordSummary(io, gpa, id_dyn, "app.dynAlloca", .{
        .local_frame_bytes = 40,
        .has_dynamic_alloca = true,
    });

    try testing.expectEqual(@as(usize, 8), collector.count());

    var out = std.Io.Writer.Allocating.init(gpa);
    defer out.deinit();
    try collector.writeReport(gpa, &out.writer, 4096, 4096);

    const expected =
        \\ZEST_STACK_BUDGET_GRAPH: app.diamondRoot local=32B total=176B depth=3 rec_stack=8192B
        \\ZEST_STACK_BUDGET_GRAPH: app.dynAlloca local=40B total=unbounded_dynamic_alloca rec_stack=65536B
        \\ZEST_STACK_BUDGET_GRAPH: app.external local=24B total=unbounded_external rec_stack=65536B
        \\ZEST_STACK_BUDGET_GRAPH: app.indirect local=24B total=unbounded_indirect rec_stack=65536B
        \\ZEST_STACK_BUDGET_GRAPH: app.leaf local=16B total=16B depth=1 rec_stack=8192B
        \\ZEST_STACK_BUDGET_GRAPH: app.left local=128B total=144B depth=2 rec_stack=8192B
        \\ZEST_STACK_BUDGET_GRAPH: app.recurse local=48B total=unbounded_recursion rec_stack=65536B
        \\ZEST_STACK_BUDGET_GRAPH: app.right local=48B total=64B depth=2 rec_stack=8192B
        \\
    ;
    try testing.expectEqualStrings(expected, out.written());

    // Reset/deinit leaves collector empty and reusable without leaks.
    collector.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), collector.count());
    try collector.recordSummary(io, gpa, id_leaf, "app.leaf", .{ .local_frame_bytes = 8 });
    try testing.expectEqual(@as(usize, 1), collector.count());
}
