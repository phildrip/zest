//! Fast, data-oriented per-function Aro AST usage and control-flow analysis.
//!
//! Runs once per C function definition in a single exhaustive AST traversal,
//! producing:
//! 1. Per-declaration usage flags (`VarInfo`) keyed by exact Aro `Node.Index`
//!    (so shadowed locals with identical C names never collide):
//!    - whether a variable/parameter is referenced,
//!    - whether its address is taken (including `&x`, array-to-pointer decay
//!      outside direct array indexing, and `__attribute__((cleanup(...)))`),
//!    - a saturating mutation count and the first mutation AST node so
//!      split-declaration merging (`T x; x = expr;`) can infer `const` in O(1).
//! 2. A verified `GotoPlan` for structured forward `goto` lowering to Zig
//!    labeled blocks, enforcing strict forwardness, enclosing-block scoping,
//!    non-crossing nesting, absence of computed gotos / label addresses, and
//!    variable-lifetime soundness (no skipped declaration referenced after the
//!    target label).
//! 3. Targeted subtree helpers (`scanDeclInSubtree`, `exprReferencesDecl`) used
//!    for canonical counting `for`-loop lowering and split-declaration safety.

const std = @import("std");
const mem = std.mem;
const aro = @import("aro");
const Tree = aro.Tree;
const Node = Tree.Node;

const Analysis = @This();

/// Usage summary for a single C parameter or local variable declaration, keyed
/// by its exact Aro declaration `Node.Index`.
pub const VarInfo = struct {
    /// True if this declaration was declared inside the analyzed function body
    /// (as opposed to a file-scope global variable).
    declared_in_fn: bool = false,
    /// True if any `decl_ref_expr` in the function references this declaration.
    referenced: bool = false,
    /// True if the variable's address escapes via `&x`, non-subscript
    /// `array_to_pointer` decay, or `__attribute__((cleanup(...)))`.
    addr_taken: bool = false,
    /// Saturated count of mutation sites targeting this variable (`0`, `1`, or `2`).
    /// Saturation at 2 gives O(1) answers for both "is mutated at all?" and
    /// "is mutated anywhere other than a specific merged initial assignment?".
    mut_count: u8 = 0,
    /// AST node of the first recorded mutation site (when `mut_count >= 1`).
    first_mut_node: ?Node.Index = null,

    pub inline fn isMutated(self: VarInfo) bool {
        return self.mut_count > 0;
    }

    /// Returns true if this variable is mutated at any site other than
    /// `assign_node`. Used when merging `T x; x = expr;` to decide whether `x`
    /// can become `const` after absorbing its initial assignment.
    pub inline fn isMutatedOtherThan(self: VarInfo, assign_node: Node.Index) bool {
        if (self.mut_count == 0) return false;
        if (self.mut_count == 1 and self.first_mut_node == assign_node) return false;
        return true;
    }

    fn recordMutation(self: *VarInfo, mut_node: Node.Index) void {
        if (self.mut_count == 0) {
            self.first_mut_node = mut_node;
            self.mut_count = 1;
        } else if (self.mut_count == 1) {
            self.mut_count = 2;
        }
    }
};

/// A verified labeled-block span wrapping `compound.body[start..end)` for one
/// or more C labels located at `compound.body[end]`.
///
/// Within a compound statement, spans are sorted in pre-order (`start` ascending,
/// `end` descending) and guaranteed to be strictly nested or disjoint so they
/// map directly to nested Zig labeled blocks `label: { ... }`.
pub const GotoSpan = struct {
    start: u32,
    end: u32,
    /// All C label names that exit this exact `[start, end)` span (usually one;
    /// multiple when stacked labels like `err1: err2: stmt;` share the exact
    /// same earliest goto site and target statement index).
    c_labels: []const []const u8,
};

/// Verified structured forward-`goto` lowering plan for a function body.
pub const GotoPlan = struct {
    /// True iff all `goto` statements in the function satisfy every soundness
    /// invariant (forward-only, enclosing compound block, non-crossing spans,
    /// no computed gotos / label addresses, no skipped declarations referenced
    /// after the target label). When false, no goto blocks are emitted and
    /// `Translator` falls back to `UnsupportedTranslation` (`extern fn`).
    valid: bool = true,
    /// Maps each `compound_stmt` `Node.Index` that owns one or more goto spans
    /// to its pre-order sorted slice of `GotoSpan`s.
    spans_by_compound: std.AutoHashMapUnmanaged(Node.Index, []const GotoSpan) = .empty,
    /// Set of C label names that are targeted by at least one `goto`. Used to
    /// distinguish genuinely unused labels (safe to unwrap anywhere when
    /// `valid == true`) from targeted labels.
    targeted_labels: std.StringHashMapUnmanaged(void) = .empty,

    pub fn spansFor(self: *const GotoPlan, compound_node: Node.Index) []const GotoSpan {
        if (!self.valid) return &.{};
        return self.spans_by_compound.get(compound_node) orelse &.{};
    }

    pub fn isTargetedLabel(self: *const GotoPlan, c_label: []const u8) bool {
        return self.targeted_labels.contains(c_label);
    }

    pub fn deinit(self: *GotoPlan, gpa: mem.Allocator) void {
        var it = self.spans_by_compound.valueIterator();
        while (it.next()) |spans_ptr| {
            for (spans_ptr.*) |span| {
                gpa.free(span.c_labels);
            }
            gpa.free(spans_ptr.*);
        }
        self.spans_by_compound.deinit(gpa);
        self.targeted_labels.deinit(gpa);
        self.* = undefined;
    }
};

/// Verified labeled-`switch` state-machine fallback plan for unstructured
/// `goto` functions (backward loops, cross-case `goto` inside a top-level
/// `switch`, crossing spans, or jumps over top-level declarations) that cannot
/// be lowered by structured forward-`goto` blocks (`GotoPlan`).
pub const GotoStateMachinePlan = struct {
    /// True iff every `goto` in the function can be soundly lowered via a
    /// Zig 0.17 labeled `switch` (`state: switch (State.entry)`) with
    /// `continue :state .target` transitions and hoisted top-level locals.
    valid: bool = false,
    /// Set of top-level `switch_stmt` `Node.Index`es in the function body that
    /// directly contain at least one targeted `labeled_stmt` and must be
    /// flattened into state-machine arms.
    flattened_switches: std.AutoHashMapUnmanaged(Node.Index, void) = .empty,
    /// Set of C label names targeted by at least one `goto` in the function.
    targeted_labels: std.StringHashMapUnmanaged(void) = .empty,

    pub fn isFlattenedSwitch(self: *const GotoStateMachinePlan, switch_node: Node.Index) bool {
        return self.flattened_switches.contains(switch_node);
    }

    pub fn isTargetedLabel(self: *const GotoStateMachinePlan, c_label: []const u8) bool {
        return self.targeted_labels.contains(c_label);
    }

    pub fn deinit(self: *GotoStateMachinePlan, gpa: mem.Allocator) void {
        self.flattened_switches.deinit(gpa);
        self.targeted_labels.deinit(gpa);
        self.* = undefined;
    }
};

/// Per-declaration usage table keyed by exact Aro `.param` / `.variable` `Node.Index`.
vars: std.AutoHashMapUnmanaged(Node.Index, VarInfo) = .empty,
/// Verified structured forward-`goto` lowering plan for this function.
goto_plan: GotoPlan = .{},
/// Verified labeled-`switch` state-machine fallback plan for unstructured `goto`s.
goto_state_machine: GotoStateMachinePlan = .{},

pub fn deinit(self: *Analysis, gpa: mem.Allocator) void {
    self.vars.deinit(gpa);
    self.goto_plan.deinit(gpa);
    self.goto_state_machine.deinit(gpa);
    self.* = undefined;
}

/// Returns the recorded `VarInfo` for `decl_node`, or a default zeroed
/// `VarInfo` if the declaration was never referenced/mutated/addr-taken.
pub fn getVarInfo(self: *const Analysis, decl_node: Node.Index) VarInfo {
    return self.vars.get(decl_node) orelse .{};
}

/// Analyzes a C function definition's body (`body_node`, which must be a
/// `.compound_stmt`) in a single exhaustive pass over the Aro AST.
pub fn analyze(
    gpa: mem.Allocator,
    tree: *const Tree,
    comp: *const aro.Compilation,
    body_node: Node.Index,
) mem.Allocator.Error!Analysis {
    var self: Analysis = .{};
    errdefer self.deinit(gpa);

    var walker: Walker = .{
        .gpa = gpa,
        .tree = tree,
        .comp = comp,
        .analysis = &self,
    };
    defer walker.deinit();

    try walker.walkCompound(body_node, true);
    try walker.finalizeGotoPlan();
    if (!self.goto_plan.valid) {
        try walker.finalizeGotoStateMachine(body_node);
    }
    return self;
}

/// Summary of how a single declaration `target_decl` is used inside a specific
/// AST subtree (e.g. the body of a `for` loop, excluding its init/cond/incr).
pub const SubtreeUsage = struct {
    referenced: bool = false,
    mutated: bool = false,
    addr_taken: bool = false,
    /// True if `target_decl` is referenced inside a `typeof(expr)` / `__typeof__(expr)`
    /// type specifier, where Zig emits `@TypeOf(i)` and therefore requires the exact
    /// Zig type of `i` (not merely an implicitly coercible type like `c_ulong` vs `usize`).
    in_typeof: bool = false,
};

/// Exhaustively scans `root` for references, mutations, and address-taking of
/// `target_decl`. Used to verify that a counting `for` loop's induction variable
/// is neither mutated nor address-taken in the loop body, and whether its
/// capture is actually referenced (`|i|` vs `|_|`).
pub fn scanDeclInSubtree(
    tree: *const Tree,
    comp: *const aro.Compilation,
    root: Node.Index,
    target_decl: Node.Index,
) SubtreeUsage {
    return scanDeclInSubtreeSkipping(tree, comp, root, target_decl, &.{});
}

/// Like `scanDeclInSubtree`, but skips any AST subtrees rooted at a node in
/// `skip_nodes`. Used to prove that a C89 outer-declared induction variable has
/// zero references anywhere in the function outside its verified range-loop
/// `for_stmt`s (preventing post-loop reads or mixed-loop elision bugs).
pub fn scanDeclInSubtreeSkipping(
    tree: *const Tree,
    comp: *const aro.Compilation,
    root: Node.Index,
    target_decl: Node.Index,
    skip_nodes: []const Node.Index,
) SubtreeUsage {
    var usage: SubtreeUsage = .{};
    scanSubtreeNode(tree, comp, root, target_decl, &usage, false, skip_nodes);
    return usage;
}

/// Returns true if `expr` contains any `decl_ref_expr` targeting `target_decl`.
/// Used as a guard before merging `T x; x = expr;` so self-referential
/// assignments like `x = x + 1;` are never collapsed into an initializer.
pub fn exprReferencesDecl(
    tree: *const Tree,
    comp: *const aro.Compilation,
    expr: Node.Index,
    target_decl: Node.Index,
) bool {
    return scanDeclInSubtree(tree, comp, expr, target_decl).referenced;
}

/// Peels lvalue projections (`.paren_expr`, `.member_access_expr`, direct
/// array/vector `.array_access_expr`, `.cast(.no_op/.array_to_pointer)`, and
/// `_Generic` wrappers) to find the underlying local/parameter `decl_ref_expr`,
/// if any.
///
/// Crucially stops at pointer indirections (`.deref_expr`,
/// `.member_access_ptr_expr`, and pointer subscript `p[i]`): writing `*p = 1`,
/// `p->a = 1`, or `p[0] = 1` modifies the pointee, NOT the pointer variable `p`
/// itself. By contrast, writing `s.a = 1` or `arr[0] = 1` DOES mutate the local
/// struct/array `s`/`arr`.
pub fn findLvalueRootDecl(
    tree: *const Tree,
    comp: *const aro.Compilation,
    expr: Node.Index,
) ?Node.DeclRef {
    var cur = expr;
    while (true) {
        switch (cur.get(tree)) {
            .decl_ref_expr => |dr| return dr,
            .paren_expr => |u| cur = u.operand,
            .member_access_expr => |ma| cur = ma.base,
            .array_access_expr => |aa| {
                // Peel parens and no-op casts on `aa.base` (and handle commuted
                // `i[arr]` indexing via `aa.index`) to check whether this
                // subscript indexes a local array (via Aro's implicit
                // `array_to_pointer` decay) or a local vector, vs. a pointer.
                const sub_sides = [2]Node.Index{ aa.base, aa.index };
                var matched_side: ?Node.Index = null;
                for (sub_sides) |side_init| {
                    var side = side_init;
                    while (true) {
                        switch (side.get(tree)) {
                            .paren_expr => |p| side = p.operand,
                            .cast => |c| if (c.kind == .no_op) {
                                side = c.operand;
                            } else break,
                            else => break,
                        }
                    }
                    switch (side.get(tree)) {
                        .cast => |c| if (c.kind == .array_to_pointer) {
                            matched_side = c.operand;
                            break;
                        },
                        else => {
                            const side_qt = side.qt(tree);
                            if (side_qt.is(comp, .vector) or side_qt.is(comp, .array)) {
                                matched_side = side;
                                break;
                            }
                        },
                    }
                }
                if (matched_side) |next| {
                    cur = next;
                    continue;
                }
                return null;
            },
            .cast => |c| switch (c.kind) {
                .no_op, .array_to_pointer => cur = c.operand,
                else => return null,
            },
            .generic_expr => |g| cur = g.chosen,
            .generic_association_expr => |g| cur = g.expr,
            .generic_default_expr => |g| cur = g.expr,
            else => return null,
        }
    }
}

// ============================================================================
// Internal single-pass AST walker & GotoPlan verifier
// ============================================================================

const CompoundFrame = struct {
    compound_node: Node.Index,
    stmt_idx: u32,
};

const LabelDef = struct {
    c_label: []const u8,
    compound_node: Node.Index,
    stmt_idx: u32,
    min_goto_idx: u32 = std.math.maxInt(u32),
    targeted: bool = false,
};

const GotoUse = struct {
    c_label: []const u8,
    /// Slice into `Walker.ancestor_pool`.
    ancestors_start: u32,
    ancestors_len: u32,
};

const LocalDeclSite = struct {
    compound_node: Node.Index,
    stmt_idx: u32,
    /// Highest statement index in `compound_node` where this declaration is
    /// referenced (initialized to `stmt_idx`). If a goto span `[start, end)`
    /// contains `stmt_idx` and `max_ref_idx >= end`, the declaration would be
    /// out of scope after the labeled block closes.
    max_ref_idx: u32,
};

const NonVarDeclSite = struct {
    compound_node: Node.Index,
    stmt_idx: u32,
    body_len: u32,
};

const RawSpan = struct {
    start: u32,
    end: u32,
    c_label: []const u8,
};

const Walker = struct {
    gpa: mem.Allocator,
    tree: *const Tree,
    comp: *const aro.Compilation,
    analysis: *Analysis,

    compound_stack: std.ArrayList(CompoundFrame) = .empty,
    ancestor_pool: std.ArrayList(CompoundFrame) = .empty,
    label_defs: std.StringArrayHashMapUnmanaged(LabelDef) = .empty,
    gotos: std.ArrayList(GotoUse) = .empty,
    /// Maps each local `.variable` `Node.Index` declared directly in an
    /// eligible compound block to its declaration/reference site index.
    local_decl_sites: std.AutoArrayHashMapUnmanaged(Node.Index, LocalDeclSite) = .empty,
    /// Non-variable declarations (local typedef/record/enum/fn) or
    /// `cleanup`-attributed variables declared directly in an eligible compound
    /// block, which cannot safely be wrapped inside a goto block ending before
    /// the end of the compound statement.
    non_var_decl_sites: std.ArrayList(NonVarDeclSite) = .empty,
    has_computed_goto: bool = false,

    fn deinit(w: *Walker) void {
        w.compound_stack.deinit(w.gpa);
        w.ancestor_pool.deinit(w.gpa);
        w.label_defs.deinit(w.gpa);
        w.gotos.deinit(w.gpa);
        w.local_decl_sites.deinit(w.gpa);
        w.non_var_decl_sites.deinit(w.gpa);
    }

    fn getOrPutVar(w: *Walker, decl_node: Node.Index) mem.Allocator.Error!*VarInfo {
        const gop = try w.analysis.vars.getOrPut(w.gpa, decl_node);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{};
        }
        return gop.value_ptr;
    }

    fn markLvalue(
        w: *Walker,
        expr: Node.Index,
        kind: enum { mutated, addr_taken },
        site_node: Node.Index,
    ) mem.Allocator.Error!void {
        const dr = findLvalueRootDecl(w.tree, w.comp, expr) orelse return;
        const info = try w.getOrPutVar(dr.decl);
        switch (kind) {
            .mutated => info.recordMutation(site_node),
            .addr_taken => info.addr_taken = true,
        }
    }

    fn recordDirectDecl(w: *Walker, compound_node: Node.Index, stmt_idx: u32, body_len: u32, decl: Node.Index) mem.Allocator.Error!void {
        switch (decl.get(w.tree)) {
            .variable => {
                if (w.tree.attr_map.getAttribute(decl, .cleanup) != null) {
                    try w.non_var_decl_sites.append(w.gpa, .{
                        .compound_node = compound_node,
                        .stmt_idx = stmt_idx,
                        .body_len = body_len,
                    });
                }
                try w.local_decl_sites.put(w.gpa, decl, .{
                    .compound_node = compound_node,
                    .stmt_idx = stmt_idx,
                    .max_ref_idx = stmt_idx,
                });
            },
            .decl_stmt => |ds| {
                for (ds.decls) |sub| {
                    try w.recordDirectDecl(compound_node, stmt_idx, body_len, sub);
                }
            },
            .typedef,
            .struct_decl,
            .union_decl,
            .enum_decl,
            .struct_forward_decl,
            .union_forward_decl,
            .enum_forward_decl,
            .function,
            => {
                try w.non_var_decl_sites.append(w.gpa, .{
                    .compound_node = compound_node,
                    .stmt_idx = stmt_idx,
                    .body_len = body_len,
                });
            },
            else => {},
        }
    }

    fn walkCompound(w: *Walker, compound_node: Node.Index, eligible_for_goto: bool) mem.Allocator.Error!void {
        const compound = compound_node.get(w.tree).compound_stmt;
        if (!eligible_for_goto) {
            for (compound.body) |stmt| {
                try w.walkNode(stmt);
            }
            return;
        }

        const frame_idx = w.compound_stack.items.len;
        try w.compound_stack.append(w.gpa, .{
            .compound_node = compound_node,
            .stmt_idx = 0,
        });
        defer _ = w.compound_stack.pop();

        const body_len: u32 = @intCast(compound.body.len);
        for (compound.body, 0..) |stmt, idx| {
            const u32_idx: u32 = @intCast(idx);
            w.compound_stack.items[frame_idx].stmt_idx = u32_idx;

            // Unwrap any leading chained `labeled_stmt`s (e.g. `err1: err2: stmt;`)
            // and register each label at `u32_idx` in this compound block.
            var inner = stmt;
            while (inner.get(w.tree) == .labeled_stmt) {
                const lbl = inner.get(w.tree).labeled_stmt;
                const c_label = w.tree.tokSlice(lbl.label_tok);
                try w.label_defs.put(w.gpa, c_label, .{
                    .c_label = c_label,
                    .compound_node = compound_node,
                    .stmt_idx = u32_idx,
                });
                inner = lbl.body;
            }

            try w.recordDirectDecl(compound_node, u32_idx, body_len, inner);
            try w.walkNode(inner);
        }
    }

    /// Walks any `typeof(expr)` / `__typeof__(expr)` expressions embedded inside
    /// `qt` (including pointer/array/vector/function/atomic/complex/block
    /// wrappers, stopping at nominal records/enums/typedefs). Aro stores
    /// `typeof(expr)`'s operand on the `QualType` rather than as an AST child,
    /// so without this walk `Analysis` would miss references and mutations inside
    /// `@TypeOf(...)` emitted by `Translator.transType`.
    fn walkQualType(w: *Walker, qt: aro.QualType) mem.Allocator.Error!void {
        switch (qt._index) {
            .invalid, .auto_type, .c23_auto, .declarator_combine => return,
            else => {},
        }
        switch (qt.type(w.comp)) {
            .typeof => |to| {
                if (to.expr) |expr| try w.walkNode(expr);
                try w.walkQualType(to.base);
            },
            .pointer => |p| try w.walkQualType(p.child),
            .array => |a| try w.walkQualType(a.elem),
            .vector => |v| try w.walkQualType(v.elem),
            .func => |f| {
                try w.walkQualType(f.return_type);
                for (f.params) |param| try w.walkQualType(param.qt);
            },
            .block => |b| try w.walkQualType(b.func),
            .atomic, .complex => |inner| try w.walkQualType(inner),
            .@"struct",
            .@"union",
            .@"enum",
            .typedef,
            .void,
            .bool,
            .nullptr_t,
            .int,
            .float,
            .storage_float,
            .bit_int,
            => {},
        }
    }

    fn walkNode(w: *Walker, node_idx: Node.Index) mem.Allocator.Error!void {
        switch (node_idx.get(w.tree)) {
            .compound_stmt => try w.walkCompound(node_idx, true),

            .labeled_stmt => |l| {
                // Labels that appear inside non-compound positions (e.g. directly
                // under `if`/`while`/`for`/`switch`/`case`) are intentionally NOT
                // registered in `label_defs`, so any `goto` targeting them fails
                // validation cleanly. Unused labels still have their body walked.
                try w.walkNode(l.body);
            },

            .goto_stmt => |g| {
                const start: u32 = @intCast(w.ancestor_pool.items.len);
                try w.ancestor_pool.appendSlice(w.gpa, w.compound_stack.items);
                try w.gotos.append(w.gpa, .{
                    .c_label = w.tree.tokSlice(g.label_tok),
                    .ancestors_start = start,
                    .ancestors_len = @intCast(w.compound_stack.items.len),
                });
            },

            .computed_goto_stmt => |g| {
                w.has_computed_goto = true;
                try w.walkNode(g.expr);
            },
            .addr_of_label => {
                w.has_computed_goto = true;
            },

            .if_stmt => |if_s| {
                try w.walkNode(if_s.cond);
                try w.walkNode(if_s.then_body);
                if (if_s.else_body) |eb| try w.walkNode(eb);
            },
            .switch_stmt => |s| {
                try w.walkNode(s.cond);
                // A `switch` body is lowered by `transSwitch`, NOT `transCompoundStmtInline`,
                // so labels directly inside it cannot be goto block targets.
                if (s.body.get(w.tree) == .compound_stmt) {
                    try w.walkCompound(s.body, false);
                } else {
                    try w.walkNode(s.body);
                }
            },
            .case_stmt => |c| {
                try w.walkNode(c.start);
                if (c.end) |e| try w.walkNode(e);
                try w.walkNode(c.body);
            },
            .default_stmt => |d| try w.walkNode(d.body),
            .while_stmt => |wh| {
                try w.walkNode(wh.cond);
                try w.walkNode(wh.body);
            },
            .do_while_stmt => |d| {
                try w.walkNode(d.body);
                try w.walkNode(d.cond);
            },
            .for_stmt => |f| {
                if (f.init) |init_n| try w.walkNode(init_n);
                if (f.cond) |cond_n| try w.walkNode(cond_n);
                if (f.incr) |incr_n| try w.walkNode(incr_n);
                try w.walkNode(f.body);
            },
            .return_stmt => |r| switch (r.operand) {
                .expr => |e| try w.walkNode(e),
                .implicit, .none => {},
            },
            .decl_stmt => |ds| {
                for (ds.decls) |d| try w.walkNode(d);
            },
            .variable => |v| {
                const info = try w.getOrPutVar(node_idx);
                info.declared_in_fn = true;
                if (w.tree.attr_map.getAttribute(node_idx, .cleanup) != null) {
                    info.addr_taken = true;
                }
                try w.walkQualType(v.qt);
                if (v.initializer) |init_n| try w.walkNode(init_n);
            },
            .typedef => |td| try w.walkQualType(td.qt),
            .static_assert => |sa| {
                try w.walkNode(sa.cond);
                if (sa.message) |m| try w.walkNode(m);
            },
            .asm_stmt => |a| {
                if (a.labels.len > 0 or a.quals.goto) w.has_computed_goto = true;
                try w.walkNode(a.asm_str);
                for (a.outputs) |op| {
                    try w.markLvalue(op.expr, .mutated, node_idx);
                    try w.walkNode(op.expr);
                }
                for (a.inputs) |op| try w.walkNode(op.expr);
            },

            // Assignment expressions mutate their LHS lvalue root.
            .assign_expr,
            .mul_assign_expr,
            .div_assign_expr,
            .mod_assign_expr,
            .add_assign_expr,
            .sub_assign_expr,
            .shl_assign_expr,
            .shr_assign_expr,
            .bit_and_assign_expr,
            .bit_xor_assign_expr,
            .bit_or_assign_expr,
            => |b| {
                try w.markLvalue(b.lhs, .mutated, node_idx);
                try w.walkNode(b.lhs);
                try w.walkNode(b.rhs);
            },

            // Increment / decrement expressions mutate their operand lvalue root.
            .pre_inc_expr,
            .pre_dec_expr,
            .post_inc_expr,
            .post_dec_expr,
            => |u| {
                try w.markLvalue(u.operand, .mutated, node_idx);
                try w.walkNode(u.operand);
            },

            // Address-of marks its operand lvalue root as address-taken.
            .addr_of_expr => |u| {
                try w.markLvalue(u.operand, .addr_taken, node_idx);
                try w.walkNode(u.operand);
            },

            .cast => |c| {
                // Non-subscript array-to-pointer decay translates to `&arr` in
                // Zig, so the underlying array (or struct containing it) must
                // remain mutable `var` unless declared `const` in C.
                if (c.kind == .array_to_pointer) {
                    try w.markLvalue(c.operand, .addr_taken, node_idx);
                }
                try w.walkQualType(c.qt);
                try w.walkNode(c.operand);
            },

            .array_access_expr => |aa| {
                // Match `Translator.transArrayAccess`: direct `array_to_pointer`
                // on `aa.base` is unwrapped into plain Zig array indexing `a[i]`
                // without taking `&a`. Only unwrap direct `.cast(.array_to_pointer)`.
                const base = blk: {
                    const base_node = aa.base.get(w.tree);
                    if (base_node == .cast and base_node.cast.kind == .array_to_pointer) {
                        break :blk base_node.cast.operand;
                    }
                    break :blk aa.base;
                };
                try w.walkNode(base);
                try w.walkNode(aa.index);
            },

            .decl_ref_expr => |dr| {
                const info = try w.getOrPutVar(dr.decl);
                info.referenced = true;
                if (w.local_decl_sites.getPtr(dr.decl)) |site| {
                    // Find the enclosing CompoundFrame for `site.compound_node`
                    // to record the highest statement index where `dr.decl` is used.
                    for (w.compound_stack.items) |frame| {
                        if (frame.compound_node == site.compound_node) {
                            site.max_ref_idx = @max(site.max_ref_idx, frame.stmt_idx);
                            break;
                        }
                    }
                }
            },

            .stmt_expr => |se| {
                // GNU statement expressions are translated by `transStmtExpr`
                // when value-used, so their inner compound block is not an
                // eligible goto target container.
                if (se.operand.get(w.tree) == .compound_stmt) {
                    try w.walkCompound(se.operand, false);
                } else {
                    try w.walkNode(se.operand);
                }
            },

            // Standard binary expressions.
            .comma_expr,
            .bool_or_expr,
            .bool_and_expr,
            .bit_or_expr,
            .bit_xor_expr,
            .bit_and_expr,
            .equal_expr,
            .not_equal_expr,
            .less_than_expr,
            .less_than_equal_expr,
            .greater_than_expr,
            .greater_than_equal_expr,
            .shl_expr,
            .shr_expr,
            .add_expr,
            .sub_expr,
            .mul_expr,
            .div_expr,
            .mod_expr,
            => |b| {
                try w.walkNode(b.lhs);
                try w.walkNode(b.rhs);
            },

            // Standard unary expressions.
            .deref_expr,
            .plus_expr,
            .negate_expr,
            .bit_not_expr,
            .bool_not_expr,
            .imag_expr,
            .real_expr,
            .paren_expr,
            .imaginary_literal,
            .compound_assign_dummy_expr,
            .cond_dummy_expr,
            => |u| try w.walkNode(u.operand),

            .member_access_expr, .member_access_ptr_expr => |ma| try w.walkNode(ma.base),

            .call_expr => |call| {
                try w.walkNode(call.callee);
                for (call.args) |arg| try w.walkNode(arg);
            },
            .builtin_call_expr => |call| {
                // On targets where C `va_list` is a non-array value (struct on
                // aarch64/arm/xtensa or `char *`/`void *` on Windows/macOS-arm64/x86),
                // `transVaArg` takes `&ap`, so mark `ap` as address-taken here so
                // `-fidiomatic` keeps it mutable `var`.
                if (call.args.len > 0 and mem.eql(u8, w.tree.tokSlice(call.builtin_tok), "__builtin_va_arg")) {
                    const ap_lval = switch (call.args[0].get(w.tree)) {
                        .cast => |c| if (c.kind == .lval_to_rval) c.operand else call.args[0],
                        else => call.args[0],
                    };
                    try w.markLvalue(ap_lval, .addr_taken, node_idx);
                }
                for (call.args) |arg| try w.walkNode(arg);
            },
            .builtin_convertvector => |cv| {
                try w.walkQualType(cv.dest_qt);
                try w.walkNode(cv.operand);
            },
            .builtin_types_compatible_p => |tc| {
                try w.walkQualType(tc.lhs);
                try w.walkQualType(tc.rhs);
            },
            .builtin_shufflevector => |sv| {
                try w.walkNode(sv.lhs);
                try w.walkNode(sv.rhs);
                for (sv.indexes) |idx| try w.walkNode(idx);
            },
            .compound_literal_expr => |cl| {
                try w.walkQualType(cl.qt);
                try w.walkNode(cl.initializer);
            },
            .sizeof_expr, .alignof_expr => |ti| {
                if (ti.expr) |inner| {
                    try w.walkNode(inner);
                } else {
                    try w.walkQualType(ti.operand_qt);
                }
            },
            .generic_expr => |g| try w.walkNode(g.chosen),
            .generic_association_expr => |g| {
                try w.walkQualType(g.association_qt);
                try w.walkNode(g.expr);
            },
            .generic_default_expr => |g| try w.walkNode(g.expr),
            .binary_cond_expr, .cond_expr, .builtin_choose_expr => |c| {
                try w.walkNode(c.cond);
                try w.walkNode(c.then_expr);
                try w.walkNode(c.else_expr);
            },
            .array_init_expr, .struct_init_expr => |ci| {
                for (ci.items) |item| try w.walkNode(item);
            },
            .union_init_expr => |ui| {
                if (ui.initializer) |init_n| try w.walkNode(init_n);
            },

            // Leaves and non-body declarations.
            .empty_decl,
            .function,
            .param,
            .global_asm,
            .struct_decl,
            .union_decl,
            .enum_decl,
            .struct_forward_decl,
            .union_forward_decl,
            .enum_forward_decl,
            .enum_field,
            .record_field,
            .continue_stmt,
            .break_stmt,
            .null_stmt,
            .enumeration_ref,
            .builtin_ref,
            .builtin_va_arg_pack,
            .builtin_va_arg_pack_len,
            .bool_literal,
            .nullptr_literal,
            .int_literal,
            .char_literal,
            .float_literal,
            .string_literal_expr,
            .array_filler_expr,
            .default_init_expr,
            .codegen_diagnostic,
            .alignas_type,
            .identifier_arg,
            => {},
        }
    }

    /// Verifies all goto soundness invariants and populates `analysis.goto_plan`.
    fn finalizeGotoPlan(w: *Walker) mem.Allocator.Error!void {
        const plan = &w.analysis.goto_plan;
        if (w.has_computed_goto) {
            plan.valid = false;
            return;
        }
        if (w.gotos.items.len == 0) {
            plan.valid = true;
            return;
        }

        // 1. Validate every `goto L`:
        //    - target `L` must be a direct child of an eligible `compound_stmt` B
        //    - `B` must be an enclosing ancestor of the `goto`
        //    - the `goto`'s statement index in `B` must be strictly < `L`'s index
        for (w.gotos.items) |goto_use| {
            const label_def = w.label_defs.getPtr(goto_use.c_label) orelse {
                plan.valid = false;
                return;
            };
            const ancestors = w.ancestor_pool.items[goto_use.ancestors_start..][0..goto_use.ancestors_len];
            var found_idx: ?u32 = null;
            for (ancestors) |frame| {
                if (frame.compound_node == label_def.compound_node) {
                    found_idx = frame.stmt_idx;
                    break;
                }
            }
            const goto_stmt_idx = found_idx orelse {
                plan.valid = false;
                return;
            };
            if (goto_stmt_idx >= label_def.stmt_idx) {
                // Backward jump or self-jump (`L: goto L;`) -> reject.
                plan.valid = false;
                return;
            }
            label_def.min_goto_idx = @min(label_def.min_goto_idx, goto_stmt_idx);
            label_def.targeted = true;
            try plan.targeted_labels.put(w.gpa, label_def.c_label, {});
        }

        // 2. Group targeted labels by owning `compound_stmt`.
        var grouped: std.AutoArrayHashMapUnmanaged(Node.Index, std.ArrayList(RawSpan)) = .empty;
        defer {
            for (grouped.values()) |*list| list.deinit(w.gpa);
            grouped.deinit(w.gpa);
        }

        for (w.label_defs.values()) |def| {
            if (!def.targeted) continue;
            const gop = try grouped.getOrPut(w.gpa, def.compound_node);
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            try gop.value_ptr.append(w.gpa, .{
                .start = def.min_goto_idx,
                .end = def.stmt_idx,
                .c_label = def.c_label,
            });
        }

        // 3. For each compound block, sort spans, deduplicate identical
        //    (start, end) stacked labels, verify strict nesting (non-crossing),
        //    and verify variable-lifetime soundness.
        var active_stack: std.ArrayList(GotoSpan) = .empty;
        defer active_stack.deinit(w.gpa);

        for (grouped.keys(), grouped.values()) |compound_node, *raw_list| {
            mem.sort(RawSpan, raw_list.items, {}, struct {
                fn lessThan(_: void, a: RawSpan, b: RawSpan) bool {
                    if (a.start != b.start) return a.start < b.start;
                    // Wider span opens first (outermost) when sharing `start`.
                    if (a.end != b.end) return a.end > b.end;
                    return mem.lessThan(u8, a.c_label, b.c_label);
                }
            }.lessThan);

            var merged: std.ArrayList(GotoSpan) = .empty;
            errdefer {
                for (merged.items) |s| w.gpa.free(s.c_labels);
                merged.deinit(w.gpa);
            }

            var i: usize = 0;
            while (i < raw_list.items.len) {
                const first = raw_list.items[i];
                var j = i + 1;
                while (j < raw_list.items.len and
                    raw_list.items[j].start == first.start and
                    raw_list.items[j].end == first.end)
                {
                    j += 1;
                }
                const labels = try w.gpa.alloc([]const u8, j - i);
                errdefer w.gpa.free(labels);
                for (raw_list.items[i..j], 0..) |r, k| {
                    labels[k] = r.c_label;
                }
                try merged.append(w.gpa, .{
                    .start = first.start,
                    .end = first.end,
                    .c_labels = labels,
                });
                i = j;
            }

            // Check strict nesting / non-crossing via stack.
            active_stack.clearRetainingCapacity();
            for (merged.items) |span| {
                while (active_stack.items.len > 0 and active_stack.items[active_stack.items.len - 1].end <= span.start) {
                    _ = active_stack.pop();
                }
                if (active_stack.items.len > 0) {
                    const top = active_stack.items[active_stack.items.len - 1];
                    if (span.end > top.end) {
                        // Crossing spans: top.start < span.start < top.end < span.end.
                        for (merged.items) |s| w.gpa.free(s.c_labels);
                        merged.deinit(w.gpa);
                        plan.valid = false;
                        return;
                    }
                }
                try active_stack.append(w.gpa, span);
            }

            // Check variable lifetime / skipped-declaration soundness for every span.
            for (merged.items) |span| {
                for (w.local_decl_sites.values()) |site| {
                    if (site.compound_node != compound_node) continue;
                    if (site.stmt_idx >= span.start and site.stmt_idx < span.end) {
                        if (site.max_ref_idx >= span.end) {
                            for (merged.items) |s| w.gpa.free(s.c_labels);
                            merged.deinit(w.gpa);
                            plan.valid = false;
                            return;
                        }
                    }
                }
                for (w.non_var_decl_sites.items) |site| {
                    if (site.compound_node != compound_node) continue;
                    if (site.stmt_idx >= span.start and site.stmt_idx < span.end and span.end < site.body_len) {
                        for (merged.items) |s| w.gpa.free(s.c_labels);
                        merged.deinit(w.gpa);
                        plan.valid = false;
                        return;
                    }
                }
            }

            // Reserve map capacity before detaching `merged` so OOM cannot leak
            // the owned span slice or its label arrays.
            try plan.spans_by_compound.ensureUnusedCapacity(w.gpa, 1);
            const owned_spans = try merged.toOwnedSlice(w.gpa);
            plan.spans_by_compound.putAssumeCapacity(compound_node, owned_spans);
        }

        plan.valid = true;
    }

    fn containsVlaType(comp: *const aro.Compilation, qt: aro.QualType) bool {
        var cur = qt;
        while (true) {
            switch (cur._index) {
                .invalid, .auto_type, .c23_auto, .declarator_combine => return false,
                else => {},
            }
            switch (cur.type(comp)) {
                .array => |a| switch (a.len) {
                    .variable, .unspecified_variable => return true,
                    else => cur = a.elem,
                },
                .pointer => |p| cur = p.child,
                .typedef => |td| cur = td.base,
                .typeof => |to| cur = to.base,
                .atomic => |inner| cur = inner,
                else => return false,
            }
        }
    }

    /// Returns true if a variable declaration can be soundly hoisted before the
    /// `state: switch` (no VLA, no `cleanup` attribute, no `_Thread_local`, no
    /// incomplete/opaque type).
    fn isHoistableStateMachineVar(w: *const Walker, var_node: Node.Index) bool {
        const v = switch (var_node.get(w.tree)) {
            .variable => |vr| vr,
            else => return false,
        };
        if (v.thread_local) return false;
        if (w.tree.attr_map.getAttribute(var_node, .cleanup) != null) return false;
        if (containsVlaType(w.comp, v.qt)) return false;
        if (v.storage_class != .@"extern") {
            if (v.qt.hasIncompleteSize(w.comp)) return false;
            if (isOpaqueOrDemotedType(w.comp, v.qt, 16)) return false;
        }
        return true;
    }

    /// Returns true if `stmt` contains any nested `case_stmt` or `default_stmt`
    /// inside sub-statements (e.g. Duff's device), which cannot be flattened cleanly.
    fn hasNestedCaseOrDefault(tree: *const Tree, node_idx: Node.Index) bool {
        return switch (node_idx.get(tree)) {
            .case_stmt, .default_stmt => true,
            .compound_stmt => |c| {
                for (c.body) |s| if (hasNestedCaseOrDefault(tree, s)) return true;
                return false;
            },
            .labeled_stmt => |l| hasNestedCaseOrDefault(tree, l.body),
            .if_stmt => |if_s| hasNestedCaseOrDefault(tree, if_s.then_body) or
                (if (if_s.else_body) |eb| hasNestedCaseOrDefault(tree, eb) else false),
            .while_stmt => |wh| hasNestedCaseOrDefault(tree, wh.body),
            .do_while_stmt => |d| hasNestedCaseOrDefault(tree, d.body),
            .for_stmt => |f| hasNestedCaseOrDefault(tree, f.body),
            // Nested inner `switch_stmt` owns its own cases, not the outer switch's.
            .switch_stmt => false,
            else => false,
        };
    }

    /// Checks whether a top-level function body with unstructured `goto`s
    /// (rejected by `finalizeGotoPlan`) can be lowered soundly to a Zig 0.17
    /// labeled-`switch` state machine (`state: switch (State.entry)`).
    fn finalizeGotoStateMachine(w: *Walker, body_node: Node.Index) mem.Allocator.Error!void {
        const sm = &w.analysis.goto_state_machine;
        sm.valid = false;
        if (w.has_computed_goto or w.gotos.items.len == 0) return;

        const compound = switch (body_node.get(w.tree)) {
            .compound_stmt => |c| c,
            else => return,
        };

        for (w.gotos.items) |g| {
            try sm.targeted_labels.put(w.gpa, g.c_label, {});
        }

        var found_labels: std.StringHashMapUnmanaged(void) = .empty;
        defer found_labels.deinit(w.gpa);

        var hoisted_names: std.StringHashMapUnmanaged(void) = .empty;
        defer hoisted_names.deinit(w.gpa);

        // Flatten bare top-level `{ ... }` compound statements that directly host
        // targeted labels (e.g. libtiff's `LZWDecode`: `begin: { ... code_below_256: ... }`).
        var top_items: std.ArrayList(FlatSmItem) = .empty;
        defer top_items.deinit(w.gpa);
        try flattenTopLevelCompoundStmts(w.gpa, w.tree, compound.body, &sm.targeted_labels, &top_items);

        // Validate top-level statements, collect top-level labels and hoisted
        // variable names, and identify any top-level `switch` that directly
        // hosts a targeted label.
        for (top_items.items) |item| {
            const raw_stmt = switch (item) {
                .label_only => |lbl| {
                    try found_labels.put(w.gpa, lbl, {});
                    continue;
                },
                .stmt => |s| s,
            };
            var cur = raw_stmt;
            while (cur.get(w.tree) == .labeled_stmt) {
                const l = cur.get(w.tree).labeled_stmt;
                try found_labels.put(w.gpa, w.tree.tokSlice(l.label_tok), {});
                cur = l.body;
            }
            switch (cur.get(w.tree)) {
                .variable => |v| {
                    if (!w.isHoistableStateMachineVar(cur)) return;
                    const v_name = w.tree.tokSlice(v.name_tok);
                    if ((try hoisted_names.getOrPut(w.gpa, v_name)).found_existing) return;
                },
                .decl_stmt => |ds| {
                    for (ds.decls) |d| {
                        if (d.get(w.tree) == .variable) {
                            if (!w.isHoistableStateMachineVar(d)) return;
                            const v_name = w.tree.tokSlice(d.get(w.tree).variable.name_tok);
                            if ((try hoisted_names.getOrPut(w.gpa, v_name)).found_existing) return;
                        }
                    }
                },
                .switch_stmt => |sw| {
                    const sw_body = switch (sw.body.get(w.tree)) {
                        .compound_stmt => |sc| sc,
                        else => continue,
                    };
                    // Check if any direct statement in this switch hosts a targeted label.
                    var has_targeted = false;
                    for (sw_body.body) |sw_raw| {
                        var s_cur = sw_raw;
                        while (true) {
                            switch (s_cur.get(w.tree)) {
                                .case_stmt => |cs| s_cur = cs.body,
                                .default_stmt => |ds| s_cur = ds.body,
                                .labeled_stmt => |ls| {
                                    if (sm.targeted_labels.contains(w.tree.tokSlice(ls.label_tok))) {
                                        has_targeted = true;
                                    }
                                    s_cur = ls.body;
                                },
                                else => break,
                            }
                        }
                    }
                    if (!has_targeted) continue;

                    // Validate that every case/default is direct (no Duff's device)
                    // and every direct variable decl in the switch can be hoisted
                    // without shadowing a top-level hoisted variable.
                    for (sw_body.body) |sw_raw| {
                        var s_cur = sw_raw;
                        while (true) {
                            switch (s_cur.get(w.tree)) {
                                .case_stmt => |cs| s_cur = cs.body,
                                .default_stmt => |ds| s_cur = ds.body,
                                .labeled_stmt => |ls| {
                                    try found_labels.put(w.gpa, w.tree.tokSlice(ls.label_tok), {});
                                    s_cur = ls.body;
                                },
                                else => break,
                            }
                        }
                        if (hasNestedCaseOrDefault(w.tree, s_cur)) return;
                        switch (s_cur.get(w.tree)) {
                            .variable => |v| {
                                if (!w.isHoistableStateMachineVar(s_cur)) return;
                                const v_name = w.tree.tokSlice(v.name_tok);
                                if ((try hoisted_names.getOrPut(w.gpa, v_name)).found_existing) return;
                            },
                            .decl_stmt => |ds| {
                                for (ds.decls) |d| {
                                    if (d.get(w.tree) == .variable) {
                                        if (!w.isHoistableStateMachineVar(d)) return;
                                        const v_name = w.tree.tokSlice(d.get(w.tree).variable.name_tok);
                                        if ((try hoisted_names.getOrPut(w.gpa, v_name)).found_existing) return;
                                    }
                                }
                            },
                            else => {},
                        }
                    }
                    try sm.flattened_switches.put(w.gpa, cur, {});
                },
                else => {},
            }
        }

        // Every `goto` target MUST reside at top level or directly inside a
        // validated flattened top-level `switch`. Any jump into a nested loop,
        // `if`, or block fails cleanly and demotes to `extern fn`.
        var it = sm.targeted_labels.keyIterator();
        while (it.next()) |lbl| {
            if (!found_labels.contains(lbl.*)) return;
        }
        sm.valid = true;
    }
};

/// Returns true if `compound_node` directly contains (or via nested bare
/// compound blocks contains) any `labeled_stmt` whose C label is in
/// `targeted_labels`.
fn compoundHasDirectTargetedLabel(
    tree: *const Tree,
    compound_node: Node.Index,
    targeted_labels: *const std.StringHashMapUnmanaged(void),
) bool {
    const c = switch (compound_node.get(tree)) {
        .compound_stmt => |cs| cs,
        else => return false,
    };
    for (c.body) |raw_stmt| {
        var cur = raw_stmt;
        while (cur.get(tree) == .labeled_stmt) {
            const l = cur.get(tree).labeled_stmt;
            if (targeted_labels.contains(tree.tokSlice(l.label_tok))) return true;
            cur = l.body;
        }
        if (cur.get(tree) == .compound_stmt) {
            if (compoundHasDirectTargetedLabel(tree, cur, targeted_labels)) return true;
        }
    }
    return false;
}

pub const FlatSmItem = union(enum) {
    label_only: []const u8,
    stmt: Node.Index,
};

/// Flattens top-level bare `{ ... }` compound statements that directly host
/// targeted `goto` labels (e.g. `begin: { ... code_below_256: ... }` in
/// libtiff's `LZWDecode`) into a flat top-level stream of labels and statements.
pub fn flattenTopLevelCompoundStmts(
    gpa: mem.Allocator,
    tree: *const Tree,
    stmts: []const Node.Index,
    targeted_labels: *const std.StringHashMapUnmanaged(void),
    out: *std.ArrayList(FlatSmItem),
) mem.Allocator.Error!void {
    for (stmts) |raw_stmt| {
        var cur = raw_stmt;
        while (cur.get(tree) == .labeled_stmt) {
            cur = cur.get(tree).labeled_stmt.body;
        }
        if (cur.get(tree) == .compound_stmt and compoundHasDirectTargetedLabel(tree, cur, targeted_labels)) {
            var lbl_cur = raw_stmt;
            while (lbl_cur.get(tree) == .labeled_stmt) {
                const l = lbl_cur.get(tree).labeled_stmt;
                try out.append(gpa, .{ .label_only = tree.tokSlice(l.label_tok) });
                lbl_cur = l.body;
            }
            try flattenTopLevelCompoundStmts(gpa, tree, cur.get(tree).compound_stmt.body, targeted_labels, out);
        } else {
            try out.append(gpa, .{ .stmt = raw_stmt });
        }
    }
}

// ============================================================================
// Targeted subtree scanner (zero-allocation, exhaustive)
// ============================================================================

/// Scans any `typeof(expr)` / `__typeof__(expr)` expressions embedded in `qt`,
/// setting `in_typeof = true` while inspecting `typeof.expr`.
fn scanQualType(
    tree: *const Tree,
    comp: *const aro.Compilation,
    qt: aro.QualType,
    target_decl: Node.Index,
    usage: *SubtreeUsage,
    skip_nodes: []const Node.Index,
) void {
    switch (qt._index) {
        .invalid, .auto_type, .c23_auto, .declarator_combine => return,
        else => {},
    }
    switch (qt.type(comp)) {
        .typeof => |to| {
            if (to.expr) |expr| scanSubtreeNode(tree, comp, expr, target_decl, usage, true, skip_nodes);
            scanQualType(tree, comp, to.base, target_decl, usage, skip_nodes);
        },
        .pointer => |p| scanQualType(tree, comp, p.child, target_decl, usage, skip_nodes),
        .array => |a| scanQualType(tree, comp, a.elem, target_decl, usage, skip_nodes),
        .vector => |v| scanQualType(tree, comp, v.elem, target_decl, usage, skip_nodes),
        .func => |f| {
            scanQualType(tree, comp, f.return_type, target_decl, usage, skip_nodes);
            for (f.params) |param| scanQualType(tree, comp, param.qt, target_decl, usage, skip_nodes);
        },
        .block => |b| scanQualType(tree, comp, b.func, target_decl, usage, skip_nodes),
        .atomic, .complex => |inner| scanQualType(tree, comp, inner, target_decl, usage, skip_nodes),
        .@"struct",
        .@"union",
        .@"enum",
        .typedef,
        .void,
        .bool,
        .nullptr_t,
        .int,
        .float,
        .storage_float,
        .bit_int,
        => {},
    }
}

fn scanSubtreeNode(
    tree: *const Tree,
    comp: *const aro.Compilation,
    node_idx: Node.Index,
    target_decl: Node.Index,
    usage: *SubtreeUsage,
    in_typeof: bool,
    skip_nodes: []const Node.Index,
) void {
    for (skip_nodes) |skip| {
        if (node_idx == skip) return;
    }
    switch (node_idx.get(tree)) {
        .decl_ref_expr => |dr| {
            if (dr.decl == target_decl) {
                usage.referenced = true;
                if (in_typeof) usage.in_typeof = true;
            }
        },

        .assign_expr,
        .mul_assign_expr,
        .div_assign_expr,
        .mod_assign_expr,
        .add_assign_expr,
        .sub_assign_expr,
        .shl_assign_expr,
        .shr_assign_expr,
        .bit_and_assign_expr,
        .bit_xor_assign_expr,
        .bit_or_assign_expr,
        => |b| {
            if (findLvalueRootDecl(tree, comp, b.lhs)) |dr| {
                if (dr.decl == target_decl) usage.mutated = true;
            }
            scanSubtreeNode(tree, comp, b.lhs, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, b.rhs, target_decl, usage, in_typeof, skip_nodes);
        },

        .pre_inc_expr,
        .pre_dec_expr,
        .post_inc_expr,
        .post_dec_expr,
        => |u| {
            if (findLvalueRootDecl(tree, comp, u.operand)) |dr| {
                if (dr.decl == target_decl) usage.mutated = true;
            }
            scanSubtreeNode(tree, comp, u.operand, target_decl, usage, in_typeof, skip_nodes);
        },

        .addr_of_expr => |u| {
            if (findLvalueRootDecl(tree, comp, u.operand)) |dr| {
                if (dr.decl == target_decl) usage.addr_taken = true;
            }
            scanSubtreeNode(tree, comp, u.operand, target_decl, usage, in_typeof, skip_nodes);
        },

        .cast => |c| {
            if (c.kind == .array_to_pointer) {
                if (findLvalueRootDecl(tree, comp, c.operand)) |dr| {
                    if (dr.decl == target_decl) usage.addr_taken = true;
                }
            }
            scanQualType(tree, comp, c.qt, target_decl, usage, skip_nodes);
            scanSubtreeNode(tree, comp, c.operand, target_decl, usage, in_typeof, skip_nodes);
        },

        .array_access_expr => |aa| {
            const base = blk: {
                const base_node = aa.base.get(tree);
                if (base_node == .cast and base_node.cast.kind == .array_to_pointer) {
                    break :blk base_node.cast.operand;
                }
                break :blk aa.base;
            };
            scanSubtreeNode(tree, comp, base, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, aa.index, target_decl, usage, in_typeof, skip_nodes);
        },

        .compound_stmt => |c| {
            for (c.body) |stmt| scanSubtreeNode(tree, comp, stmt, target_decl, usage, in_typeof, skip_nodes);
        },
        .labeled_stmt => |l| scanSubtreeNode(tree, comp, l.body, target_decl, usage, in_typeof, skip_nodes),
        .if_stmt => |if_s| {
            scanSubtreeNode(tree, comp, if_s.cond, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, if_s.then_body, target_decl, usage, in_typeof, skip_nodes);
            if (if_s.else_body) |eb| scanSubtreeNode(tree, comp, eb, target_decl, usage, in_typeof, skip_nodes);
        },
        .switch_stmt => |s| {
            scanSubtreeNode(tree, comp, s.cond, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, s.body, target_decl, usage, in_typeof, skip_nodes);
        },
        .case_stmt => |c| {
            scanSubtreeNode(tree, comp, c.start, target_decl, usage, in_typeof, skip_nodes);
            if (c.end) |e| scanSubtreeNode(tree, comp, e, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, c.body, target_decl, usage, in_typeof, skip_nodes);
        },
        .default_stmt => |d| scanSubtreeNode(tree, comp, d.body, target_decl, usage, in_typeof, skip_nodes),
        .while_stmt => |wh| {
            scanSubtreeNode(tree, comp, wh.cond, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, wh.body, target_decl, usage, in_typeof, skip_nodes);
        },
        .do_while_stmt => |d| {
            scanSubtreeNode(tree, comp, d.body, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, d.cond, target_decl, usage, in_typeof, skip_nodes);
        },
        .for_stmt => |f| {
            if (f.init) |init_n| scanSubtreeNode(tree, comp, init_n, target_decl, usage, in_typeof, skip_nodes);
            if (f.cond) |cond_n| scanSubtreeNode(tree, comp, cond_n, target_decl, usage, in_typeof, skip_nodes);
            if (f.incr) |incr_n| scanSubtreeNode(tree, comp, incr_n, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, f.body, target_decl, usage, in_typeof, skip_nodes);
        },
        .computed_goto_stmt => |g| scanSubtreeNode(tree, comp, g.expr, target_decl, usage, in_typeof, skip_nodes),
        .return_stmt => |r| switch (r.operand) {
            .expr => |e| scanSubtreeNode(tree, comp, e, target_decl, usage, in_typeof, skip_nodes),
            .implicit, .none => {},
        },
        .asm_stmt => |a| {
            scanSubtreeNode(tree, comp, a.asm_str, target_decl, usage, in_typeof, skip_nodes);
            for (a.outputs) |op| {
                if (findLvalueRootDecl(tree, comp, op.expr)) |dr| {
                    if (dr.decl == target_decl) usage.mutated = true;
                }
                scanSubtreeNode(tree, comp, op.expr, target_decl, usage, in_typeof, skip_nodes);
            }
            for (a.inputs) |op| scanSubtreeNode(tree, comp, op.expr, target_decl, usage, in_typeof, skip_nodes);
        },
        .decl_stmt => |ds| {
            for (ds.decls) |d| scanSubtreeNode(tree, comp, d, target_decl, usage, in_typeof, skip_nodes);
        },
        .variable => |v| {
            scanQualType(tree, comp, v.qt, target_decl, usage, skip_nodes);
            if (v.initializer) |init_n| scanSubtreeNode(tree, comp, init_n, target_decl, usage, in_typeof, skip_nodes);
        },
        .typedef => |td| scanQualType(tree, comp, td.qt, target_decl, usage, skip_nodes),
        .static_assert => |sa| {
            scanSubtreeNode(tree, comp, sa.cond, target_decl, usage, in_typeof, skip_nodes);
            if (sa.message) |m| scanSubtreeNode(tree, comp, m, target_decl, usage, in_typeof, skip_nodes);
        },

        .comma_expr,
        .bool_or_expr,
        .bool_and_expr,
        .bit_or_expr,
        .bit_xor_expr,
        .bit_and_expr,
        .equal_expr,
        .not_equal_expr,
        .less_than_expr,
        .less_than_equal_expr,
        .greater_than_expr,
        .greater_than_equal_expr,
        .shl_expr,
        .shr_expr,
        .add_expr,
        .sub_expr,
        .mul_expr,
        .div_expr,
        .mod_expr,
        => |b| {
            scanSubtreeNode(tree, comp, b.lhs, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, b.rhs, target_decl, usage, in_typeof, skip_nodes);
        },

        .deref_expr,
        .plus_expr,
        .negate_expr,
        .bit_not_expr,
        .bool_not_expr,
        .imag_expr,
        .real_expr,
        .paren_expr,
        .stmt_expr,
        .imaginary_literal,
        .compound_assign_dummy_expr,
        .cond_dummy_expr,
        => |u| scanSubtreeNode(tree, comp, u.operand, target_decl, usage, in_typeof, skip_nodes),

        .member_access_expr, .member_access_ptr_expr => |ma| {
            scanSubtreeNode(tree, comp, ma.base, target_decl, usage, in_typeof, skip_nodes);
        },
        .call_expr => |call| {
            scanSubtreeNode(tree, comp, call.callee, target_decl, usage, in_typeof, skip_nodes);
            for (call.args) |arg| scanSubtreeNode(tree, comp, arg, target_decl, usage, in_typeof, skip_nodes);
        },
        .builtin_call_expr => |call| {
            // Mirror `Walker.walkNode`: `__builtin_va_arg(ap, T)` mutates `ap`
            // (and takes `&ap` on non-array `va_list` targets).
            if (call.args.len > 0 and mem.eql(u8, tree.tokSlice(call.builtin_tok), "__builtin_va_arg")) {
                const ap_lval = switch (call.args[0].get(tree)) {
                    .cast => |c| if (c.kind == .lval_to_rval) c.operand else call.args[0],
                    else => call.args[0],
                };
                if (findLvalueRootDecl(tree, comp, ap_lval)) |dr| {
                    if (dr.decl == target_decl) usage.mutated = true;
                }
            }
            for (call.args) |arg| scanSubtreeNode(tree, comp, arg, target_decl, usage, in_typeof, skip_nodes);
        },
        .builtin_convertvector => |cv| {
            scanQualType(tree, comp, cv.dest_qt, target_decl, usage, skip_nodes);
            scanSubtreeNode(tree, comp, cv.operand, target_decl, usage, in_typeof, skip_nodes);
        },
        .builtin_types_compatible_p => |tc| {
            scanQualType(tree, comp, tc.lhs, target_decl, usage, skip_nodes);
            scanQualType(tree, comp, tc.rhs, target_decl, usage, skip_nodes);
        },
        .builtin_shufflevector => |sv| {
            scanSubtreeNode(tree, comp, sv.lhs, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, sv.rhs, target_decl, usage, in_typeof, skip_nodes);
            for (sv.indexes) |idx| scanSubtreeNode(tree, comp, idx, target_decl, usage, in_typeof, skip_nodes);
        },
        .compound_literal_expr => |cl| {
            scanQualType(tree, comp, cl.qt, target_decl, usage, skip_nodes);
            scanSubtreeNode(tree, comp, cl.initializer, target_decl, usage, in_typeof, skip_nodes);
        },
        .sizeof_expr, .alignof_expr => |ti| {
            if (ti.expr) |inner| {
                scanSubtreeNode(tree, comp, inner, target_decl, usage, in_typeof, skip_nodes);
            } else {
                scanQualType(tree, comp, ti.operand_qt, target_decl, usage, skip_nodes);
            }
        },
        .generic_expr => |g| scanSubtreeNode(tree, comp, g.chosen, target_decl, usage, in_typeof, skip_nodes),
        .generic_association_expr => |g| {
            scanQualType(tree, comp, g.association_qt, target_decl, usage, skip_nodes);
            scanSubtreeNode(tree, comp, g.expr, target_decl, usage, in_typeof, skip_nodes);
        },
        .generic_default_expr => |g| scanSubtreeNode(tree, comp, g.expr, target_decl, usage, in_typeof, skip_nodes),
        .binary_cond_expr, .cond_expr, .builtin_choose_expr => |c| {
            scanSubtreeNode(tree, comp, c.cond, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, c.then_expr, target_decl, usage, in_typeof, skip_nodes);
            scanSubtreeNode(tree, comp, c.else_expr, target_decl, usage, in_typeof, skip_nodes);
        },
        .array_init_expr, .struct_init_expr => |ci| {
            for (ci.items) |item| scanSubtreeNode(tree, comp, item, target_decl, usage, in_typeof, skip_nodes);
        },
        .union_init_expr => |ui| {
            if (ui.initializer) |init_n| scanSubtreeNode(tree, comp, init_n, target_decl, usage, in_typeof, skip_nodes);
        },

        .empty_decl,
        .function,
        .param,
        .global_asm,
        .struct_decl,
        .union_decl,
        .enum_decl,
        .struct_forward_decl,
        .union_forward_decl,
        .enum_forward_decl,
        .enum_field,
        .record_field,
        .goto_stmt,
        .continue_stmt,
        .break_stmt,
        .null_stmt,
        .addr_of_label,
        .enumeration_ref,
        .builtin_ref,
        .builtin_va_arg_pack,
        .builtin_va_arg_pack_len,
        .bool_literal,
        .nullptr_literal,
        .int_literal,
        .char_literal,
        .float_literal,
        .string_literal_expr,
        .array_filler_expr,
        .default_init_expr,
        .codegen_diagnostic,
        .alignas_type,
        .identifier_arg,
        => {},
    }
}

// ============================================================================
// Phase 3: Optional-capture subtree helpers & Whole-TU Pointer/Slice Analysis
// ============================================================================

/// Returns the canonical defining `Node.Index` of a C function declaration
/// (mapping forward prototypes to their definition node when one exists in the TU).
pub fn canonicalFnDecl(tree: *const Tree, fn_decl: Node.Index) Node.Index {
    return switch (fn_decl.get(tree)) {
        .function => |f| f.definition orelse fn_decl,
        else => fn_decl,
    };
}

/// Returns true iff `qt` translates directly to Zig's `usize` type (via
/// `size_t` / `uintptr_t` or a typedef alias to one), as opposed to a distinct
/// same-width C integer type like `c_ulong`.
pub fn isLiterallyUsizeQt(comp: *const aro.Compilation, qt: aro.QualType) bool {
    var cur = qt;
    while (true) {
        switch (cur._index) {
            .invalid, .auto_type, .c23_auto, .declarator_combine => return false,
            else => {},
        }
        switch (cur.type(comp)) {
            .typedef => |td| {
                const td_name = td.name.lookup(comp);
                if (mem.eql(u8, td_name, "size_t") or mem.eql(u8, td_name, "uintptr_t")) {
                    return true;
                }
                // Any other stdint typedef (uint64_t, uint32_t, etc.) is NOT `usize`.
                if (mem.eql(u8, td_name, "uint8_t") or mem.eql(u8, td_name, "int8_t") or
                    mem.eql(u8, td_name, "uint16_t") or mem.eql(u8, td_name, "int16_t") or
                    mem.eql(u8, td_name, "uint24_t") or mem.eql(u8, td_name, "int24_t") or
                    mem.eql(u8, td_name, "uint32_t") or mem.eql(u8, td_name, "int32_t") or
                    mem.eql(u8, td_name, "uint48_t") or mem.eql(u8, td_name, "int48_t") or
                    mem.eql(u8, td_name, "uint64_t") or mem.eql(u8, td_name, "int64_t") or
                    mem.eql(u8, td_name, "intptr_t") or mem.eql(u8, td_name, "ssize_t"))
                {
                    return false;
                }
                cur = td.base;
            },
            .typeof => |ty| cur = ty.base,
            else => return false,
        }
    }
}

/// Exhaustively verifies that `expr` is a pure compile-time constant expression
/// with zero side effects (no calls, comma expressions, assignments, inc/dec,
/// statement expressions, or variable/volatile reads).
///
/// Aro may populate `tree.value_map` on expressions whose subexpressions carry
/// side effects (e.g. `(side_effect(), 0)` or `cond ? a : b`); gating constant
/// folding and null-pointer recognition with this check guarantees optimizations
/// never silently delete side effects.
pub fn isSideEffectFreeConstExpr(tree: *const Tree, expr: Node.Index) bool {
    return switch (expr.get(tree)) {
        .int_literal,
        .char_literal,
        .bool_literal,
        .nullptr_literal,
        .enumeration_ref,
        .builtin_types_compatible_p,
        => true,

        // `sizeof`/`alignof` of a non-VLA type or pure expression has no side effects.
        .sizeof_expr, .alignof_expr => |ti| if (ti.expr) |inner|
            isSideEffectFreeConstExpr(tree, inner)
        else
            true,

        .paren_expr,
        .plus_expr,
        .negate_expr,
        .bit_not_expr,
        .bool_not_expr,
        => |u| isSideEffectFreeConstExpr(tree, u.operand),

        .cast => |c| isSideEffectFreeConstExpr(tree, c.operand),

        .add_expr,
        .sub_expr,
        .mul_expr,
        .div_expr,
        .mod_expr,
        .shl_expr,
        .shr_expr,
        .bit_and_expr,
        .bit_or_expr,
        .bit_xor_expr,
        .equal_expr,
        .not_equal_expr,
        .less_than_expr,
        .less_than_equal_expr,
        .greater_than_expr,
        .greater_than_equal_expr,
        .bool_and_expr,
        .bool_or_expr,
        => |b| isSideEffectFreeConstExpr(tree, b.lhs) and isSideEffectFreeConstExpr(tree, b.rhs),

        .cond_expr, .binary_cond_expr, .builtin_choose_expr => |c| isSideEffectFreeConstExpr(tree, c.cond) and
            isSideEffectFreeConstExpr(tree, c.then_expr) and
            isSideEffectFreeConstExpr(tree, c.else_expr),

        .generic_expr => |g| isSideEffectFreeConstExpr(tree, g.chosen),
        .generic_association_expr => |g| isSideEffectFreeConstExpr(tree, g.expr),
        .generic_default_expr => |g| isSideEffectFreeConstExpr(tree, g.expr),

        // Explicitly reject comma, statement expressions, calls, assignments,
        // inc/dec, variable/memory accesses, and all non-constant AST forms.
        .comma_expr,
        .stmt_expr,
        .call_expr,
        .builtin_call_expr,
        .builtin_ref,
        .builtin_convertvector,
        .builtin_shufflevector,
        .builtin_va_arg_pack,
        .builtin_va_arg_pack_len,
        .assign_expr,
        .mul_assign_expr,
        .div_assign_expr,
        .mod_assign_expr,
        .add_assign_expr,
        .sub_assign_expr,
        .shl_assign_expr,
        .shr_assign_expr,
        .bit_and_assign_expr,
        .bit_xor_assign_expr,
        .bit_or_assign_expr,
        .compound_assign_dummy_expr,
        .cond_dummy_expr,
        .addr_of_expr,
        .deref_expr,
        .pre_inc_expr,
        .pre_dec_expr,
        .post_inc_expr,
        .post_dec_expr,
        .imag_expr,
        .real_expr,
        .addr_of_label,
        .array_access_expr,
        .member_access_expr,
        .member_access_ptr_expr,
        .decl_ref_expr,
        .float_literal,
        .string_literal_expr,
        .imaginary_literal,
        .compound_literal_expr,
        .array_init_expr,
        .struct_init_expr,
        .union_init_expr,
        .array_filler_expr,
        .default_init_expr,
        .empty_decl,
        .static_assert,
        .function,
        .param,
        .variable,
        .typedef,
        .global_asm,
        .struct_decl,
        .union_decl,
        .enum_decl,
        .struct_forward_decl,
        .union_forward_decl,
        .enum_forward_decl,
        .enum_field,
        .record_field,
        .labeled_stmt,
        .compound_stmt,
        .if_stmt,
        .switch_stmt,
        .case_stmt,
        .default_stmt,
        .while_stmt,
        .do_while_stmt,
        .for_stmt,
        .goto_stmt,
        .computed_goto_stmt,
        .continue_stmt,
        .break_stmt,
        .null_stmt,
        .return_stmt,
        .asm_stmt,
        .decl_stmt,
        .codegen_diagnostic,
        .alignas_type,
        .identifier_arg,
        => false,
    };
}

/// Returns true if `expr` is a pure C null pointer constant (`NULL`, `nullptr`,
/// `(void*)0`, `0` converted via `.null_to_pointer`, or a side-effect-free
/// compile-time zero integer cast to a pointer via `.int_to_pointer`), peeling
/// parentheses and no-op / pointer bitcasts.
///
/// Strictly requires purity so callers can safely replace `expr` with bare
/// `null` without discarding side effects. For nullability tracking / pointer
/// refinement (where an impure `(side_effect(), 0)` still evaluates to `null`),
/// use `mayYieldNullPointerExpr`.
pub fn isNullPointerExpr(tree: *const Tree, comp: *const aro.Compilation, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(tree)) {
            .nullptr_literal => return true,
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .null_to_pointer => return isSideEffectFreeConstExpr(tree, c.operand),
                .int_to_pointer => return isSideEffectFreeConstExpr(tree, c.operand) and isZeroIntConst(tree, comp, c.operand),
                .no_op, .bitcast => cur = c.operand,
                else => return false,
            },
            else => return false,
        }
    }
}

/// Returns true if evaluating `expr` yields a null pointer at runtime,
/// regardless of whether `expr` carries side effects (for example,
/// `(side_effect(), 0)` folded by Aro into `.null_to_pointer`).
///
/// Used by pointer-refinement analysis (call-site downgrades, null assignments,
/// null comparisons, and non-null sliceability checks) so Zig never assigns or
/// passes a `null`-yielding block into a non-optional `*T` / `[*]T` slot.
pub fn mayYieldNullPointerExpr(tree: *const Tree, comp: *const aro.Compilation, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(tree)) {
            .nullptr_literal => return true,
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .null_to_pointer => return true,
                .int_to_pointer => return isSideEffectFreeConstExpr(tree, c.operand) and isZeroIntConst(tree, comp, c.operand),
                .no_op, .bitcast => cur = c.operand,
                else => return false,
            },
            else => return false,
        }
    }
}

/// Returns true if evaluating `expr` can possibly yield a null pointer on any
/// execution path — including ternary expressions (`has_alpha ? p + 3 : NULL`),
/// GNU binary conditionals (`p ?: NULL`), comma expressions, assignments, and
/// `_Generic` selections — in addition to direct null pointer constants.
///
/// Distinct from `mayYieldNullPointerExpr` (which checks unconditional null
/// constants for `p == NULL` detection) so conditional null sources downgrade
/// non-optional `*T` / `[*]T` / `[]T` destinations without falsely marking
/// comparisons against a ternary expression as null checks.
pub fn canExprYieldNull(tree: *const Tree, comp: *const aro.Compilation, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(tree)) {
            .nullptr_literal => return true,
            .default_init_expr => |d| return d.qt.isPointer(comp),
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .null_to_pointer => return true,
                .int_to_pointer => return isSideEffectFreeConstExpr(tree, c.operand) and isZeroIntConst(tree, comp, c.operand),
                .lval_to_rval, .no_op, .bitcast => cur = c.operand,
                else => return false,
            },
            .generic_expr => |g| cur = g.chosen,
            .generic_association_expr => |g| cur = g.expr,
            .generic_default_expr => |g| cur = g.expr,
            .comma_expr => |b| cur = b.rhs,
            .assign_expr => |b| cur = b.rhs,
            .cond_expr, .builtin_choose_expr => |c| {
                return canExprYieldNull(tree, comp, c.then_expr) or canExprYieldNull(tree, comp, c.else_expr);
            },
            .binary_cond_expr => |c| {
                // `a ?: b` evaluates to `a` only when `a` is truthy (non-null),
                // so only `else_expr` can yield null.
                return canExprYieldNull(tree, comp, c.else_expr);
            },
            else => return false,
        }
    }
}

/// Returns the signedness of `qt` in translated Zig (where C `char` translates
/// to unsigned `u8`), or `null` for non-integer types.
fn zigSignedness(comp: *const aro.Compilation, qt: aro.QualType) ?std.builtin.Signedness {
    return loop: switch (qt.base(comp).type) {
        .bool => .unsigned,
        .bit_int => |bi| bi.signedness,
        .int => |int_ty| switch (int_ty) {
            .char, .uchar, .ushort, .uint, .ulong, .ulong_long, .uint128, .uint24 => .unsigned,
            .schar, .short, .int, .long, .long_long, .int128, .int24 => .signed,
        },
        .@"enum" => |e| {
            const tag_qt = e.tag orelse return .signed;
            continue :loop tag_qt.base(comp).type;
        },
        else => null,
    };
}

/// Verified Zig lowering plan for a C `struct` containing bitfields.
///
/// Computed strictly from Aro's resolved ABI layout (`record_ty.layout` and
/// per-field `field.layout.offset_bits`/`size_bits`) on little-endian targets,
/// then mathematically verified against Zig's `packed struct` / `extern struct`
/// layout rules so every named field's bit offset, bit width, total struct size,
/// and struct alignment match C identically.
pub const BitfieldLayout = struct {
    pub const Kind = enum {
        /// Entire struct lowers to `packed struct(u<backing_bits>)`.
        pure_packed,
        /// Struct lowers to `extern struct` containing regular fields and
        /// byte-aligned `_bfN: packed struct(u<W>)` bitfield storage units.
        mixed_extern,
    };

    pub const PackedMember = struct {
        /// Original index in `record_ty.fields`, or `null` for explicit `_padN` padding.
        field_index: ?u32,
        /// Bit width in the Zig `packed struct` (1..64 for fields, 1..64 for pads).
        bit_width: u16,
        /// True for `i<W>`, false for `u<W>` (always false for pads and bool/unsigned).
        is_signed: bool,
        /// True when the original C bitfield had type `_Bool` (width 1, stored as `u1`).
        is_bool: bool = false,
    };

    pub const BitfieldGroup = struct {
        group_idx: u16,
        backing_bits: u16,
        byte_offset: u64,
        align_override: ?u32,
        members_start: u32,
        members_len: u32,
    };

    pub const ExternItem = union(enum) {
        regular_field: struct {
            field_index: u32,
            align_override: ?u32,
        },
        bitfield_group: BitfieldGroup,
        pad_bytes: struct {
            pad_idx: u16,
            byte_len: u64,
        },
    };

    pub const FieldAccessInfo = struct {
        /// For `mixed_extern`, index of the enclosing `_bf<group_idx>` field;
        /// `null` for `pure_packed` or regular non-bitfield fields.
        group_idx: ?u16 = null,
        /// True if this field is emitted as a bit-sized integer in a `packed struct`.
        is_bitfield: bool = false,
        bit_width: u16 = 0,
        is_signed: bool = false,
        is_bool: bool = false,
    };

    kind: Kind,
    /// For `pure_packed`, the backing integer width in bits (8, 16, 32, 64, or 128).
    backing_bits: u16,
    packed_members: []const PackedMember,
    extern_items: []const ExternItem,
    /// Parallel 1-to-1 with `record_ty.fields`.
    field_info: []const FieldAccessInfo,

    pub fn deinit(self: *BitfieldLayout, gpa: mem.Allocator) void {
        gpa.free(self.packed_members);
        gpa.free(self.extern_items);
        gpa.free(self.field_info);
        self.* = undefined;
    }
};

/// Returns the natural ABI alignment in bytes of Zig's `packed struct(uN)`
/// backing integer `u<backing_bits>` on `comp.target`, or `null` if that width
/// does not have a portable power-of-two backing alignment on this target.
/// Used to verify that Zig's `packed struct(uN)` alignment matches C's ABI.
fn expectedBackingAlignBytes(comp: *const aro.Compilation, backing_bits: u16) ?u32 {
    return switch (backing_bits) {
        8 => 1,
        16 => 2,
        32 => 4,
        64 => if (comp.target.ptrBitWidth() >= 64) 8 else null,
        128 => if (comp.target.ptrBitWidth() >= 64) 16 else null,
        else => null,
    };
}

/// Returns true if any named field in `record_ty` already uses `candidate_name`.
fn recordHasFieldName(comp: *const aro.Compilation, record_ty: aro.TypeStore.Type.Record, candidate_name: []const u8) bool {
    for (record_ty.fields) |f| {
        if (f.name_tok != 0 and mem.eql(u8, f.name.lookup(comp), candidate_name)) return true;
    }
    return false;
}

/// Advances `*counter` until `<prefix><counter>` does not collide with any
/// existing C field name in `record_ty.fields`.
fn nextFreeSynthIndex(comp: *const aro.Compilation, record_ty: aro.TypeStore.Type.Record, comptime prefix: []const u8, counter: *u16) u16 {
    var buf: [32]u8 = undefined;
    while (true) {
        const idx = counter.*;
        counter.* += 1;
        const name = std.fmt.bufPrint(&buf, prefix ++ "{d}", .{idx}) catch continue;
        if (!recordHasFieldName(comp, record_ty, name)) return idx;
    }
}

fn alignForwardU64(val: u64, alignment: u64) u64 {
    std.debug.assert(alignment > 0 and std.math.isPowerOfTwo(alignment));
    return (val + alignment - 1) & ~(alignment - 1);
}

fn appendPadMembers(
    gpa: mem.Allocator,
    list: *std.ArrayList(BitfieldLayout.PackedMember),
    gap_bits: u64,
) mem.Allocator.Error!void {
    var rem = gap_bits;
    while (rem > 0) {
        const chunk: u16 = @intCast(@min(rem, 64));
        try list.append(gpa, .{
            .field_index = null,
            .bit_width = chunk,
            .is_signed = false,
            .is_bool = false,
        });
        rem -= chunk;
    }
}

/// Attempts to construct and mathematically verify a Zig `BitfieldLayout` for a
/// C `struct` containing bitfields. Returns `null` on big-endian targets,
/// unsupported field types, misaligned/overlapping layouts, or any simulated
/// offset/size/alignment mismatch, causing callers to fall back to `opaque {}`.
/// When `allow_pure_packed` is false (e.g. because C takes `&s->regular_field`
/// and needs a byte-aligned pointer `*T` rather than a bit-aligned packed field
/// pointer), skips Case A and verifies Case B (`mixed_extern`) instead.
pub fn computeBitfieldLayout(
    gpa: mem.Allocator,
    comp: *const aro.Compilation,
    record_ty: aro.TypeStore.Type.Record,
    allow_pure_packed: bool,
) mem.Allocator.Error!?BitfieldLayout {
    if (comp.target.cpu.arch.endian() != .little) return null;
    const layout = record_ty.layout orelse return null;
    if (layout.size_bits == 0 or (layout.size_bits % 8) != 0) return null;
    if (layout.pointer_alignment_bits < 8 or (layout.pointer_alignment_bits % 8) != 0) return null;
    const ptr_align_bytes: u32 = layout.pointer_alignment_bits / 8;
    if (!std.math.isPowerOfTwo(ptr_align_bytes)) return null;

    const ActiveField = struct {
        field_index: u32,
        is_bitfield: bool,
        offset_bits: u64,
        size_bits: u64,
        is_signed: bool,
        is_bool: bool,
        is_plain_int: bool,
    };

    var active: std.ArrayList(ActiveField) = .empty;
    defer active.deinit(gpa);

    var any_bitfield = false;
    var has_named_bitfield = false;
    for (record_ty.fields, 0..) |field, fi| {
        if (field.bit_width != .null) {
            any_bitfield = true;
            const bw = field.bit_width.unpack().?;
            // Unnamed bitfields (`uint32_t : 5;` or `: 0;`) have `name_tok == 0`
            // and `layout.offset_bits == INVALID`; Aro already baked their padding
            // into subsequent fields' bit offsets, so skip them here.
            if (field.name_tok == 0 or bw == 0 or field.layout.offset_bits == std.math.maxInt(u64)) {
                continue;
            }
            if (bw > 64) return null;
            if (field.layout.size_bits != bw) return null;
            const base_t = field.qt.base(comp).type;
            if (base_t != .int and base_t != .bool) return null;
            if (field.qt.@"volatile") return null;

            has_named_bitfield = true;
            try active.append(gpa, .{
                .field_index = @intCast(fi),
                .is_bitfield = true,
                .offset_bits = field.layout.offset_bits,
                .size_bits = bw,
                .is_signed = base_t == .int and zigSignedness(comp, field.qt) == .signed,
                .is_bool = base_t == .bool,
                .is_plain_int = true,
            });
        } else {
            if (field.layout.offset_bits == std.math.maxInt(u64)) return null;
            if (field.layout.size_bits == 0) return null;
            // Reject flexible arrays or opaque value fields.
            if (field.qt.get(comp, .array)) |arr| {
                if (arr.len != .fixed and arr.len != .static) return null;
            }
            const base_t = field.qt.base(comp).type;
            if (base_t != .pointer and isOpaqueOrDemotedType(comp, field.qt, 16)) return null;
            const is_plain_int = base_t == .int and
                !field.qt.@"volatile" and
                (field.layout.size_bits == 8 or field.layout.size_bits == 16 or
                    field.layout.size_bits == 32 or field.layout.size_bits == 64) and
                field.qt.bitSizeof(comp) == field.layout.size_bits;

            try active.append(gpa, .{
                .field_index = @intCast(fi),
                .is_bitfield = false,
                .offset_bits = field.layout.offset_bits,
                .size_bits = field.layout.size_bits,
                .is_signed = base_t == .int and zigSignedness(comp, field.qt) == .signed,
                .is_bool = false,
                .is_plain_int = is_plain_int,
            });
        }
    }

    if (!any_bitfield or !has_named_bitfield) return null;

    // Verify fields are strictly ordered, non-overlapping, and within `size_bits`.
    var prev_end: u64 = 0;
    for (active.items) |af| {
        if (af.offset_bits < prev_end) return null;
        if (af.offset_bits + af.size_bits > layout.size_bits) return null;
        prev_end = af.offset_bits + af.size_bits;
    }

    // ------------------------------------------------------------------------
    // Case A: Pure `packed struct(uN)` when total size & alignment match uN
    // and every active field is a plain integer/bitfield.
    // ------------------------------------------------------------------------
    case_a: {
        if (!allow_pure_packed) break :case_a;
        const backing_bits: u16 = switch (layout.size_bits) {
            8, 16, 32, 64, 128 => @intCast(layout.size_bits),
            else => break :case_a,
        };
        const backing_align = expectedBackingAlignBytes(comp, backing_bits) orelse break :case_a;
        if (backing_align != ptr_align_bytes) break :case_a;
        if (layout.field_alignment_bits != layout.pointer_alignment_bits) break :case_a;

        for (active.items) |af| {
            if (!af.is_plain_int) break :case_a;
        }

        var members: std.ArrayList(BitfieldLayout.PackedMember) = .empty;
        errdefer members.deinit(gpa);

        var cursor: u64 = 0;
        for (active.items) |af| {
            if (af.offset_bits > cursor) {
                try appendPadMembers(gpa, &members, af.offset_bits - cursor);
            }
            try members.append(gpa, .{
                .field_index = af.field_index,
                .bit_width = @intCast(af.size_bits),
                .is_signed = af.is_signed,
                .is_bool = af.is_bool,
            });
            cursor = af.offset_bits + af.size_bits;
        }
        if (cursor < layout.size_bits) {
            try appendPadMembers(gpa, &members, layout.size_bits - cursor);
        }

        // Mathematical verification of exact bit offsets and total width.
        var verify_bit: u64 = 0;
        for (members.items) |m| {
            if (m.field_index) |fi| {
                const rf = record_ty.fields[fi];
                if (rf.layout.offset_bits != verify_bit or rf.layout.size_bits != m.bit_width) {
                    members.deinit(gpa);
                    break :case_a;
                }
            }
            verify_bit += m.bit_width;
        }
        if (verify_bit != layout.size_bits) {
            members.deinit(gpa);
            break :case_a;
        }

        const field_info = try gpa.alloc(BitfieldLayout.FieldAccessInfo, record_ty.fields.len);
        errdefer gpa.free(field_info);
        @memset(field_info, .{});
        for (active.items) |af| {
            field_info[af.field_index] = .{
                .group_idx = null,
                .is_bitfield = af.is_bitfield,
                .bit_width = @intCast(af.size_bits),
                .is_signed = af.is_signed,
                .is_bool = af.is_bool,
            };
        }

        return .{
            .kind = .pure_packed,
            .backing_bits = backing_bits,
            .packed_members = try members.toOwnedSlice(gpa),
            .extern_items = &.{},
            .field_info = field_info,
        };
    }

    // ------------------------------------------------------------------------
    // Case B: Mixed `extern struct` with byte-aligned `packed struct(uW)` groups
    // and regular C fields, verified via exact Zig extern-struct simulation.
    // ------------------------------------------------------------------------
    var packed_pool: std.ArrayList(BitfieldLayout.PackedMember) = .empty;
    errdefer packed_pool.deinit(gpa);
    var items: std.ArrayList(BitfieldLayout.ExternItem) = .empty;
    errdefer items.deinit(gpa);
    const field_info = try gpa.alloc(BitfieldLayout.FieldAccessInfo, record_ty.fields.len);
    errdefer gpa.free(field_info);
    @memset(field_info, .{});

    var group_count: u16 = 0;
    var pad_count: u16 = 0;
    var sim_byte_offset: u64 = 0;
    var sim_max_align: u32 = 1;

    var idx: usize = 0;
    while (idx < active.items.len) {
        const af = active.items[idx];
        if (!af.is_bitfield) {
            // Regular field must be byte-aligned and whole-byte sized.
            if ((af.offset_bits % 8) != 0 or (af.size_bits % 8) != 0) {
                packed_pool.deinit(gpa);
                items.deinit(gpa);
                gpa.free(field_info);
                return null;
            }
            const target_byte = af.offset_bits / 8;
            const field_size_bytes = af.size_bits / 8;
            const rf = record_ty.fields[af.field_index];
            if (rf.qt.sizeof(comp) != field_size_bytes) {
                packed_pool.deinit(gpa);
                items.deinit(gpa);
                gpa.free(field_info);
                return null;
            }
            const nat_align: u32 = @intCast(rf.qt.alignof(comp));
            if (nat_align == 0 or !std.math.isPowerOfTwo(nat_align)) {
                packed_pool.deinit(gpa);
                items.deinit(gpa);
                gpa.free(field_info);
                return null;
            }

            if (target_byte < sim_byte_offset) {
                packed_pool.deinit(gpa);
                items.deinit(gpa);
                gpa.free(field_info);
                return null;
            }

            var align_override: ?u32 = null;
            var eff_align: u32 = nat_align;
            const nat_placed = alignForwardU64(sim_byte_offset, nat_align);
            if (nat_placed == target_byte and nat_align <= ptr_align_bytes) {
                // Naturally aligned.
            } else if (target_byte < nat_placed or nat_align > ptr_align_bytes) {
                // Under-aligned field: find largest power-of-two <= min(nat_align, ptr_align_bytes)
                // that places the field at `target_byte`.
                var cand: u32 = @min(nat_align, ptr_align_bytes);
                while (cand > 1) : (cand /= 2) {
                    if (alignForwardU64(sim_byte_offset, cand) == target_byte) break;
                }
                if (alignForwardU64(sim_byte_offset, cand) != target_byte) {
                    packed_pool.deinit(gpa);
                    items.deinit(gpa);
                    gpa.free(field_info);
                    return null;
                }
                align_override = cand;
                eff_align = cand;
            } else {
                // target_byte > nat_placed: emit explicit byte padding.
                const pad_len = target_byte - sim_byte_offset;
                const free_pad = nextFreeSynthIndex(comp, record_ty, "_pad_bytes", &pad_count);
                try items.append(gpa, .{ .pad_bytes = .{ .pad_idx = free_pad, .byte_len = pad_len } });
                sim_byte_offset += pad_len;
                if (alignForwardU64(sim_byte_offset, nat_align) != target_byte) {
                    packed_pool.deinit(gpa);
                    items.deinit(gpa);
                    gpa.free(field_info);
                    return null;
                }
            }

            try items.append(gpa, .{ .regular_field = .{
                .field_index = af.field_index,
                .align_override = align_override,
            } });
            sim_byte_offset = target_byte + field_size_bytes;
            sim_max_align = @max(sim_max_align, eff_align);
            idx += 1;
            continue;
        }

        // Bitfield run: find maximal prefix starting at `idx` that fits cleanly
        // in a single byte-aligned `packed struct(u8/u16/u32/u64)` unit.
        const group_start_bits: u64 = af.offset_bits & ~@as(u64, 7);
        const group_start_byte = group_start_bits / 8;
        if (group_start_byte < sim_byte_offset) {
            packed_pool.deinit(gpa);
            items.deinit(gpa);
            gpa.free(field_info);
            return null;
        }

        // Collect consecutive bitfields.
        var run_end = idx + 1;
        while (run_end < active.items.len and active.items[run_end].is_bitfield) : (run_end += 1) {}

        // Choose a prefix `[idx .. chosen_end)` and backing width `u8/u16/u32/u64`
        // such that the unit does not overlap the following active field (or struct end).
        var chosen_end: usize = idx;
        var chosen_backing: u16 = 0;

        // First try the entire contiguous bitfield run; if it doesn't fit a single
        // standard width (e.g. 24-bit span), split at the largest byte-aligned boundary.
        var try_end = run_end;
        while (try_end > idx) : (try_end -= 1) {
            // If splitting mid-run, the next bitfield must start on a byte boundary
            // at or after the chosen unit's end.
            const next_limit_bits: u64 = if (try_end < active.items.len)
                active.items[try_end].offset_bits
            else
                layout.size_bits;
            if (try_end < run_end and (next_limit_bits % 8) != 0) continue;

            const last_bf = active.items[try_end - 1];
            const span_bits = (last_bf.offset_bits + last_bf.size_bits) - group_start_bits;
            const widths = [_]u16{ 8, 16, 32, 64 };
            for (widths) |w| {
                if (w < span_bits) continue;
                if (expectedBackingAlignBytes(comp, w) == null) continue;
                if (group_start_bits + w <= next_limit_bits) {
                    chosen_end = try_end;
                    chosen_backing = w;
                    break;
                }
            }
            if (chosen_backing != 0) break;
        }

        if (chosen_backing == 0) {
            packed_pool.deinit(gpa);
            items.deinit(gpa);
            gpa.free(field_info);
            return null;
        }

        const unit_bytes: u64 = chosen_backing / 8;
        const unit_nat_align = expectedBackingAlignBytes(comp, chosen_backing).?;
        var unit_align_override: ?u32 = null;
        var unit_eff_align: u32 = unit_nat_align;
        const unit_nat_placed = alignForwardU64(sim_byte_offset, unit_nat_align);
        if (unit_nat_placed == group_start_byte and unit_nat_align <= ptr_align_bytes) {
            // Naturally aligned.
        } else if (group_start_byte < unit_nat_placed or unit_nat_align > ptr_align_bytes) {
            var cand: u32 = @min(unit_nat_align, ptr_align_bytes);
            while (cand > 1) : (cand /= 2) {
                if (alignForwardU64(sim_byte_offset, cand) == group_start_byte) break;
            }
            if (alignForwardU64(sim_byte_offset, cand) != group_start_byte) {
                packed_pool.deinit(gpa);
                items.deinit(gpa);
                gpa.free(field_info);
                return null;
            }
            unit_align_override = cand;
            unit_eff_align = cand;
        } else {
            const pad_len = group_start_byte - sim_byte_offset;
            const free_pad = nextFreeSynthIndex(comp, record_ty, "_pad_bytes", &pad_count);
            try items.append(gpa, .{ .pad_bytes = .{ .pad_idx = free_pad, .byte_len = pad_len } });
            sim_byte_offset += pad_len;
            if (alignForwardU64(sim_byte_offset, unit_nat_align) != group_start_byte) {
                // `group_start_byte` is not a multiple of `unit_nat_align`; clamp alignment.
                var cand: u32 = @min(unit_nat_align, ptr_align_bytes);
                while (cand > 1) : (cand /= 2) {
                    if (alignForwardU64(sim_byte_offset, cand) == group_start_byte) break;
                }
                if (alignForwardU64(sim_byte_offset, cand) != group_start_byte) {
                    packed_pool.deinit(gpa);
                    items.deinit(gpa);
                    gpa.free(field_info);
                    return null;
                }
                unit_align_override = cand;
                unit_eff_align = cand;
            }
        }

        const free_group = nextFreeSynthIndex(comp, record_ty, "_bf", &group_count);
        const members_start: u32 = @intCast(packed_pool.items.len);
        var rel_bit: u64 = 0;
        for (active.items[idx..chosen_end]) |bf| {
            const target_rel = bf.offset_bits - group_start_bits;
            if (target_rel > rel_bit) {
                try appendPadMembers(gpa, &packed_pool, target_rel - rel_bit);
            }
            try packed_pool.append(gpa, .{
                .field_index = bf.field_index,
                .bit_width = @intCast(bf.size_bits),
                .is_signed = bf.is_signed,
                .is_bool = bf.is_bool,
            });
            field_info[bf.field_index] = .{
                .group_idx = free_group,
                .is_bitfield = true,
                .bit_width = @intCast(bf.size_bits),
                .is_signed = bf.is_signed,
                .is_bool = bf.is_bool,
            };
            rel_bit = target_rel + bf.size_bits;
        }
        if (rel_bit < chosen_backing) {
            try appendPadMembers(gpa, &packed_pool, chosen_backing - rel_bit);
        }
        const members_len: u32 = @intCast(packed_pool.items.len - members_start);

        try items.append(gpa, .{ .bitfield_group = .{
            .group_idx = free_group,
            .backing_bits = chosen_backing,
            .byte_offset = group_start_byte,
            .align_override = unit_align_override,
            .members_start = members_start,
            .members_len = members_len,
        } });
        sim_byte_offset = group_start_byte + unit_bytes;
        sim_max_align = @max(sim_max_align, unit_eff_align);
        idx = chosen_end;
    }

    // If overall simulated alignment is smaller than C's pointer alignment
    // (e.g. `struct { uint32_t a : 4; uint8_t b; }` has align 4 in C), boost
    // the first item at offset 0 with `align(ptr_align_bytes)`.
    if (sim_max_align < ptr_align_bytes and items.items.len > 0) {
        switch (items.items[0]) {
            .regular_field => |*rf| {
                if (record_ty.fields[rf.field_index].layout.offset_bits == 0) {
                    rf.align_override = ptr_align_bytes;
                    sim_max_align = ptr_align_bytes;
                }
            },
            .bitfield_group => |*bg| {
                if (bg.byte_offset == 0) {
                    bg.align_override = ptr_align_bytes;
                    sim_max_align = ptr_align_bytes;
                }
            },
            .pad_bytes => {},
        }
    }

    // Add trailing pad bytes if C struct has tail padding beyond `alignForward(sim_byte_offset, sim_max_align)`.
    const target_size_bytes = layout.size_bits / 8;
    if (sim_max_align != ptr_align_bytes) {
        packed_pool.deinit(gpa);
        items.deinit(gpa);
        gpa.free(field_info);
        return null;
    }
    const aligned_end = alignForwardU64(sim_byte_offset, sim_max_align);
    if (aligned_end < target_size_bytes) {
        const free_pad = nextFreeSynthIndex(comp, record_ty, "_pad_bytes", &pad_count);
        try items.append(gpa, .{ .pad_bytes = .{
            .pad_idx = free_pad,
            .byte_len = target_size_bytes - sim_byte_offset,
        } });
    }

    // Final end-to-end simulation check of Zig's `extern struct` layout!
    var verify_byte: u64 = 0;
    var verify_align: u32 = 1;
    for (items.items) |it| {
        switch (it) {
            .regular_field => |rf| {
                const f = record_ty.fields[rf.field_index];
                const a: u32 = rf.align_override orelse @intCast(f.qt.alignof(comp));
                verify_byte = alignForwardU64(verify_byte, a);
                if (verify_byte * 8 != f.layout.offset_bits) {
                    packed_pool.deinit(gpa);
                    items.deinit(gpa);
                    gpa.free(field_info);
                    return null;
                }
                verify_byte += f.layout.size_bits / 8;
                verify_align = @max(verify_align, a);
            },
            .bitfield_group => |bg| {
                const a: u32 = bg.align_override orelse expectedBackingAlignBytes(comp, bg.backing_bits).?;
                verify_byte = alignForwardU64(verify_byte, a);
                if (verify_byte != bg.byte_offset) {
                    packed_pool.deinit(gpa);
                    items.deinit(gpa);
                    gpa.free(field_info);
                    return null;
                }
                var unit_bit: u64 = 0;
                for (packed_pool.items[bg.members_start .. bg.members_start + bg.members_len]) |m| {
                    if (m.field_index) |fi| {
                        const f = record_ty.fields[fi];
                        if (verify_byte * 8 + unit_bit != f.layout.offset_bits or m.bit_width != f.layout.size_bits) {
                            packed_pool.deinit(gpa);
                            items.deinit(gpa);
                            gpa.free(field_info);
                            return null;
                        }
                    }
                    unit_bit += m.bit_width;
                }
                if (unit_bit != bg.backing_bits) {
                    packed_pool.deinit(gpa);
                    items.deinit(gpa);
                    gpa.free(field_info);
                    return null;
                }
                verify_byte += bg.backing_bits / 8;
                verify_align = @max(verify_align, a);
            },
            .pad_bytes => |pb| {
                verify_byte += pb.byte_len;
            },
        }
    }
    const final_size = alignForwardU64(verify_byte, verify_align);
    if (final_size * 8 != layout.size_bits or verify_align * 8 != layout.pointer_alignment_bits) {
        packed_pool.deinit(gpa);
        items.deinit(gpa);
        gpa.free(field_info);
        return null;
    }

    const packed_members = try packed_pool.toOwnedSlice(gpa);
    errdefer gpa.free(packed_members);
    const extern_items = try items.toOwnedSlice(gpa);
    return .{
        .kind = .mixed_extern,
        .backing_bits = 0,
        .packed_members = packed_members,
        .extern_items = extern_items,
        .field_info = field_info,
    };
}

/// Fast allocation-light check used by `isOpaqueOrDemotedType` to determine
/// whether a bitfield struct will lower to a concrete Zig struct rather than
/// `opaque {}`. Uses a fixed stack buffer so it never allocates on the heap.
pub fn hasVerifiableBitfieldLayout(comp: *const aro.Compilation, record_ty: aro.TypeStore.Type.Record) bool {
    var stack_buf: [8192]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
    var res = computeBitfieldLayout(fba.allocator(), comp, record_ty, true) catch return false;
    if (res) |*bl| {
        bl.deinit(fba.allocator());
        return true;
    }
    return false;
}

/// Recognized C standard library memory/string functions eligible for lifting
/// to Zig builtins (`@memcpy`, `@memmove`, `@memset`) or `std.mem` (`eql`, `len`).
pub const StdlibFn = enum {
    memcpy,
    memmove,
    memset,
    memcmp,
    strlen,
};

/// Returns the `StdlibFn` kind iff `callee_fn` is a top-level `extern`
/// declaration (no user-defined body in the TU) whose name and C parameter/return
/// types match the standard C library signature.
pub fn matchExternStdlibFn(
    tree: *const Tree,
    comp: *const aro.Compilation,
    callee_fn: Node.Index,
) ?StdlibFn {
    const f = switch (callee_fn.get(tree)) {
        .function => |fn_node| fn_node,
        else => return null,
    };
    if (f.definition != null or f.body != null) return null;
    const func_ty = f.qt.get(comp, .func) orelse return null;
    if (func_ty.kind != .normal) return null;
    const fn_name = tree.tokSlice(f.name_tok);

    if (mem.eql(u8, fn_name, "memcpy") or mem.eql(u8, fn_name, "memmove")) {
        if (func_ty.params.len != 3) return null;
        if (!isVoidPtrQt(comp, func_ty.return_type, false)) return null;
        if (!isVoidPtrQt(comp, func_ty.params[0].qt, false)) return null;
        if (!isVoidPtrQt(comp, func_ty.params[1].qt, true)) return null;
        if (!func_ty.params[2].qt.isInt(comp)) return null;
        return if (fn_name[3] == 'c') .memcpy else .memmove;
    }
    if (mem.eql(u8, fn_name, "memset")) {
        if (func_ty.params.len != 3) return null;
        if (!isVoidPtrQt(comp, func_ty.return_type, false)) return null;
        if (!isVoidPtrQt(comp, func_ty.params[0].qt, false)) return null;
        if (!func_ty.params[1].qt.isInt(comp)) return null;
        if (!func_ty.params[2].qt.isInt(comp)) return null;
        return .memset;
    }
    if (mem.eql(u8, fn_name, "memcmp")) {
        if (func_ty.params.len != 3) return null;
        if (!func_ty.return_type.isInt(comp)) return null;
        if (!isVoidPtrQt(comp, func_ty.params[0].qt, true)) return null;
        if (!isVoidPtrQt(comp, func_ty.params[1].qt, true)) return null;
        if (!func_ty.params[2].qt.isInt(comp)) return null;
        return .memcmp;
    }
    if (mem.eql(u8, fn_name, "strlen")) {
        if (func_ty.params.len != 1) return null;
        if (!func_ty.return_type.isInt(comp) or zigSignedness(comp, func_ty.return_type) != .unsigned) return null;
        const p0 = func_ty.params[0].qt;
        if (p0.@"volatile") return null;
        const ptr_ty = p0.get(comp, .pointer) orelse return null;
        if (ptr_ty.child.@"volatile") return null;
        switch (ptr_ty.child.base(comp).type) {
            .int => |it| if (it != .char) return null,
            else => return null,
        }
        return .strlen;
    }
    return null;
}

fn isVoidPtrQt(comp: *const aro.Compilation, qt: aro.QualType, allow_const: bool) bool {
    if (qt.@"volatile") return false;
    const ptr_ty = qt.get(comp, .pointer) orelse return false;
    if (ptr_ty.child.@"volatile") return false;
    if (!allow_const and ptr_ty.child.@"const") return false;
    return ptr_ty.child.base(comp).type == .void;
}

pub const BytePtrMatch = struct {
    /// Pre-void-cast pointer expression whose pointee is a single byte (`u8` or `i8`).
    expr: Node.Index,
    /// True for `signed char` (`i8`), false for `char` / `unsigned char` (`u8`).
    is_signed_char: bool,
};

/// Unwraps implicit `void *` / `const void *` bitcasts and parens from a C
/// stdlib pointer argument (`memcpy`/`memmove`/`memset`/`memcmp`), returning
/// the underlying byte-pointer expression iff its pointee is non-volatile
/// `char`, `unsigned char`, or `signed char` and it is not `&single_scalar`.
pub fn unwrapStdlibBytePtr(
    tree: *const Tree,
    comp: *const aro.Compilation,
    arg: Node.Index,
) ?BytePtrMatch {
    var cur = arg;
    while (true) {
        switch (cur.get(tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .no_op => if (c.implicit) {
                    cur = c.operand;
                } else break,
                .bitcast => if (c.implicit and c.qt.isPointer(comp) and
                    c.qt.childType(comp).base(comp).type == .void and
                    c.operand.qt(tree).isPointer(comp))
                {
                    cur = c.operand;
                } else break,
                else => break,
            },
            .generic_expr => |g| cur = g.chosen,
            .generic_association_expr => |g| cur = g.expr,
            .generic_default_expr => |g| cur = g.expr,
            else => break,
        }
    }
    if (mayYieldNullPointerExpr(tree, comp, cur)) return null;

    // Reject `&single_byte` (Zig single-item `*u8` cannot be sliced `p[0..n]`).
    var chk = cur;
    while (true) {
        switch (chk.get(tree)) {
            .paren_expr => |p| chk = p.operand,
            .cast => |c| if (c.kind == .lval_to_rval or c.kind == .no_op) {
                chk = c.operand;
            } else break,
            .addr_of_expr => |u| {
                const op_qt = u.operand.qt(tree);
                if (!op_qt.is(comp, .array) and !op_qt.is(comp, .func)) return null;
                break;
            },
            else => break,
        }
    }

    const qt = cur.qt(tree);
    if (qt.@"volatile") return null;
    const ptr_ty = qt.get(comp, .pointer) orelse return null;
    const child = ptr_ty.child;
    if (child.@"volatile") return null;
    return switch (child.base(comp).type) {
        .int => |it| switch (it) {
            .char, .uchar => .{ .expr = cur, .is_signed_char = false },
            .schar => .{ .expr = cur, .is_signed_char = true },
            else => null,
        },
        else => null,
    };
}

pub const TypedPtrMatch = struct {
    expr: Node.Index,
    elem_qt: aro.QualType,
    fixed_array_expr: ?Node.Index = null,
    fixed_array_qt: ?aro.QualType = null,
};

/// Unwraps implicit `void *` / `const void *` bitcasts, parens, and `_Generic`
/// wrappers from a C stdlib pointer argument (`memset`/`memcpy`/`memmove`),
/// returning the underlying typed pointer expression and concrete non-opaque,
/// sized, non-volatile element `QualType`.
pub fn unwrapStdlibTypedPtr(
    tree: *const Tree,
    comp: *const aro.Compilation,
    arg: Node.Index,
    allow_const_elem: bool,
) ?TypedPtrMatch {
    var cur = arg;
    while (true) {
        switch (cur.get(tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .no_op => if (c.implicit) {
                    cur = c.operand;
                } else break,
                .bitcast => if (c.implicit and c.qt.isPointer(comp) and
                    c.qt.childType(comp).base(comp).type == .void and
                    c.operand.qt(tree).isPointer(comp))
                {
                    cur = c.operand;
                } else break,
                else => break,
            },
            .generic_expr => |g| cur = g.chosen,
            .generic_association_expr => |g| cur = g.expr,
            .generic_default_expr => |g| cur = g.expr,
            else => break,
        }
    }
    if (mayYieldNullPointerExpr(tree, comp, cur)) return null;

    const qt = cur.qt(tree);
    if (qt.@"volatile") return null;
    const ptr_ty = qt.get(comp, .pointer) orelse return null;
    const child = ptr_ty.child;
    if (child.@"volatile") return null;
    if (!allow_const_elem and child.@"const") return null;
    if (child.is(comp, .void) or child.hasIncompleteSize(comp)) return null;
    if (child.base(comp).type == .atomic) return null;
    if (isOpaqueOrDemotedType(comp, child, 16)) return null;
    if (child.sizeof(comp) == 0) return null;

    var fixed_arr_expr: ?Node.Index = null;
    var fixed_arr_qt: ?aro.QualType = null;
    if (cur.get(tree) == .cast and cur.get(tree).cast.kind == .array_to_pointer) {
        const op = cur.get(tree).cast.operand;
        const op_qt = op.qt(tree);
        if (op.get(tree) != .string_literal_expr) {
            if (op_qt.get(comp, .array)) |arr_ty| {
                if (arr_ty.len == .fixed) {
                    fixed_arr_expr = op;
                    fixed_arr_qt = op_qt;
                }
            }
        }
    }

    return .{
        .expr = cur,
        .elem_qt = child,
        .fixed_array_expr = fixed_arr_expr,
        .fixed_array_qt = fixed_arr_qt,
    };
}

/// Returns true iff `std.mem.zeroes(T)` is guaranteed to pass Zig Sema for `qt`
/// (scalars, arrays, enums, and concrete extern/packed structs/unions — never
/// opaque, atomic, complex, or raw pointer types that may refine to non-optional).
pub fn isZeroInitSafeQt(comp: *const aro.Compilation, qt: aro.QualType) bool {
    if (qt.@"volatile" or qt.hasIncompleteSize(comp)) return false;
    if (isOpaqueOrDemotedType(comp, qt, 16)) return false;
    return switch (qt.base(comp).type) {
        .bool, .int, .float, .@"enum", .@"struct", .@"union" => true,
        .array => |a| a.len == .fixed and isZeroInitSafeQt(comp, a.elem),
        else => false,
    };
}

pub const TypedElemCount = union(enum) {
    single,
    const_count: u64,
    expr: Node.Index,
};

pub fn evalConstU64(tree: *const Tree, comp: *const aro.Compilation, expr: Node.Index) ?u64 {
    var cur = expr;
    while (true) {
        if (tree.value_map.get(cur)) |val| {
            if (val.opt_ref == .none) return null;
            const interned = comp.interner.get(val.ref());
            if (interned != .int) return null;
            var space: aro.Interner.Tag.Int.BigIntSpace = undefined;
            const big = interned.toBigInt(&space);
            if (!big.positive) return null;
            return big.toInt(u64) catch null;
        }
        switch (cur.get(tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.kind == .no_op or (c.implicit and c.kind == .int_cast)) {
                cur = c.operand;
            } else return null,
            else => return null,
        }
    }
}

/// Matches a byte-length expression against an element byte size `elem_size`
/// (`sizeof(T)`, `K * sizeof(T)`, `n * sizeof(T)`, or `sizeof(T) * n`) so
/// typed `memcpy`/`memmove` can lift to `dst.* = src.*` or `@memcpy(dst[0..n], src[0..n])`.
pub fn matchTypedByteCount(
    tree: *const Tree,
    comp: *const aro.Compilation,
    byte_len_expr: Node.Index,
    elem_size: u64,
) ?TypedElemCount {
    if (elem_size == 0) return null;
    if (evalConstU64(tree, comp, byte_len_expr)) |bytes| {
        if (bytes == 0 or (bytes % elem_size) != 0) return null;
        const count = bytes / elem_size;
        return if (count == 1) .single else .{ .const_count = count };
    }
    var cur = byte_len_expr;
    while (true) {
        switch (cur.get(tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.implicit and (c.kind == .no_op or c.kind == .int_cast)) {
                cur = c.operand;
            } else break,
            else => break,
        }
    }
    const mul = switch (cur.get(tree)) {
        .mul_expr => |b| b,
        else => return null,
    };
    // Guard against narrow-width multiplication wrapping before widening to `size_t`.
    if (mul.qt.bitSizeof(comp) < comp.target.ptrBitWidth()) return null;
    if (evalConstU64(tree, comp, mul.rhs)) |rhs_c| {
        if (rhs_c == elem_size) return .{ .expr = mul.lhs };
    }
    if (evalConstU64(tree, comp, mul.lhs)) |lhs_c| {
        if (lhs_c == elem_size) return .{ .expr = mul.rhs };
    }
    return null;
}

/// Returns true iff `expr` evaluates to compile-time integer constant 0.
pub fn isZeroIntConst(tree: *const Tree, comp: *const aro.Compilation, expr: Node.Index) bool {
    return (evalConstU64(tree, comp, expr) orelse return false) == 0;
}

pub const MemcmpZeroMatch = struct {
    call_node: Node.Index,
    a: BytePtrMatch,
    b: BytePtrMatch,
    len_expr: Node.Index,
    /// True for `memcmp(...) == 0` / `!memcmp(...)`, false for `memcmp(...) != 0`.
    is_eq_zero: bool,
};

fn isConstZeroIntExpr(tree: *const Tree, comp: *const aro.Compilation, expr: Node.Index) bool {
    var cur = expr;
    while (cur.get(tree) == .paren_expr) cur = cur.get(tree).paren_expr.operand;
    if (!cur.qt(tree).isInt(comp)) return false;
    const val = tree.value_map.get(cur) orelse return false;
    return val.isZero(comp);
}

fn unwrapDirectStdlibCall(tree: *const Tree, comp: *const aro.Compilation, expr: Node.Index, want: StdlibFn) ?Node.Index {
    var cur = expr;
    while (true) {
        switch (cur.get(tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.implicit and (c.kind == .no_op or c.kind == .int_to_bool)) {
                cur = c.operand;
            } else return null,
            .call_expr => |call| {
                var callee = call.callee;
                while (true) {
                    switch (callee.get(tree)) {
                        .paren_expr => |p| callee = p.operand,
                        .cast => |c| if (c.kind == .function_to_pointer or (c.kind == .no_op and c.implicit)) {
                            callee = c.operand;
                        } else return null,
                        .deref_expr, .addr_of_expr => |u| callee = u.operand,
                        .decl_ref_expr => |dr| {
                            if (dr.decl.get(tree) != .function) return null;
                            const canon = canonicalFnDecl(tree, dr.decl);
                            if (matchExternStdlibFn(tree, comp, canon) == want) return cur;
                            return null;
                        },
                        else => return null,
                    }
                }
            },
            else => return null,
        }
    }
}

/// Matches `memcmp(a, b, n) == 0`, `0 == memcmp(a, b, n)`, `memcmp(a, b, n) != 0`,
/// or `0 != memcmp(a, b, n)` when both `a` and `b` are liftable `u8` byte pointers.
pub fn matchMemcmpZeroCmp(
    tree: *const Tree,
    comp: *const aro.Compilation,
    lhs: Node.Index,
    rhs: Node.Index,
    is_eq: bool,
) ?MemcmpZeroMatch {
    const call_node = if (isConstZeroIntExpr(tree, comp, rhs))
        unwrapDirectStdlibCall(tree, comp, lhs, .memcmp) orelse return null
    else if (isConstZeroIntExpr(tree, comp, lhs))
        unwrapDirectStdlibCall(tree, comp, rhs, .memcmp) orelse return null
    else
        return null;

    const call = call_node.get(tree).call_expr;
    if (call.args.len != 3) return null;
    const a = unwrapStdlibBytePtr(tree, comp, call.args[0]) orelse return null;
    const b = unwrapStdlibBytePtr(tree, comp, call.args[1]) orelse return null;
    if (a.is_signed_char or b.is_signed_char) return null;
    return .{
        .call_node = call_node,
        .a = a,
        .b = b,
        .len_expr = call.args[2],
        .is_eq_zero = is_eq,
    };
}

/// Matches `!memcmp(a, b, n)` (where `operand` is the child of `.bool_not_expr`).
pub fn matchNotMemcmp(
    tree: *const Tree,
    comp: *const aro.Compilation,
    operand: Node.Index,
) ?MemcmpZeroMatch {
    const call_node = unwrapDirectStdlibCall(tree, comp, operand, .memcmp) orelse return null;
    const call = call_node.get(tree).call_expr;
    if (call.args.len != 3) return null;
    const a = unwrapStdlibBytePtr(tree, comp, call.args[0]) orelse return null;
    const b = unwrapStdlibBytePtr(tree, comp, call.args[1]) orelse return null;
    if (a.is_signed_char or b.is_signed_char) return null;
    return .{
        .call_node = call_node,
        .a = a,
        .b = b,
        .len_expr = call.args[2],
        .is_eq_zero = true,
    };
}

/// Returns true if `qt` is opaque or would be demoted to `opaque {}` in Zig
/// (incomplete record, `void`, unsupported field types such as `_Atomic`,
/// `_Complex`, or unsupported float formats, unions with bitfields, structs
/// with unverifiable bitfield layouts, or records directly containing an opaque
/// value/array field). Bounded recursion prevents cycles.
fn isOpaqueOrDemotedType(comp: *const aro.Compilation, qt: aro.QualType, depth: u8) bool {
    if (depth == 0) return true;
    switch (qt._index) {
        .invalid, .auto_type, .c23_auto, .declarator_combine => return true,
        else => {},
    }
    return switch (qt.base(comp).type) {
        .void, .atomic, .complex, .func => true,
        .float => |float_ty| switch (float_ty) {
            .bf16, .dfloat32, .dfloat64, .dfloat128, .dfloat64x => true,
            else => false,
        },
        .array => |a| isOpaqueOrDemotedType(comp, a.elem, depth - 1),
        .@"struct" => |record_ty| {
            if (record_ty.layout == null) return true;
            var has_bitfield = false;
            for (record_ty.fields) |field| {
                if (field.bit_width != .null) {
                    has_bitfield = true;
                } else {
                    // Only value/array fields cause opaque demotion; pointer fields do not.
                    const base_t = field.qt.base(comp).type;
                    if (base_t != .pointer) {
                        if (isOpaqueOrDemotedType(comp, field.qt, depth - 1)) return true;
                    }
                }
            }
            if (has_bitfield) return !hasVerifiableBitfieldLayout(comp, record_ty);
            return false;
        },
        .@"union" => |record_ty| {
            if (record_ty.layout == null) return true;
            for (record_ty.fields) |field| {
                if (field.bit_width != .null) return true;
                // Only value/array fields cause opaque demotion; pointer fields do not.
                const base_t = field.qt.base(comp).type;
                if (base_t != .pointer) {
                    if (isOpaqueOrDemotedType(comp, field.qt, depth - 1)) return true;
                }
            }
            return false;
        },
        else => false,
    };
}

/// Returns true if `qt` is a directly spelled C pointer type (`T *` / `const T *`,
/// not a typedef-wrapped pointer or `typeof`) pointing to a complete, sized,
/// non-void, non-opaque, non-volatile, non-atomic, non-function type `T`.
pub fn isRefinablePointerQt(comp: *const aro.Compilation, qt: aro.QualType) bool {
    switch (qt._index) {
        .invalid, .auto_type, .c23_auto, .declarator_combine => return false,
        else => {},
    }
    if (qt.@"volatile") return false;
    const ptr_ty = switch (qt.type(comp)) {
        .pointer => |p| p,
        else => return false,
    };
    const child = ptr_ty.child;
    switch (child._index) {
        .invalid, .auto_type, .c23_auto, .declarator_combine => return false,
        else => {},
    }
    if (child.@"volatile") return false;
    const child_base = child.base(comp).type;
    switch (child_base) {
        .void, .func, .atomic, .complex => return false,
        else => {},
    }
    if (isOpaqueOrDemotedType(comp, child, 16)) return false;
    return true;
}

/// Summary of how a candidate optional-capture declaration `target_decl` is used
/// inside a potential `if (p) |val|` or `while (cur) |node|` body.
pub const CaptureSubtreeUsage = struct {
    referenced: bool = false,
    mutated: bool = false,
    addr_taken: bool = false,
    in_typeof: bool = false,
    /// True if `target_decl` is compared with `NULL` or tested as a boolean
    /// (e.g. `if (p)`, `p != NULL`, `!p`, `p ? ...`), which would be a Zig
    /// compile error once `p` is unwrapped to a non-optional `*T` / `[*]T`.
    null_checked: bool = false,
};

/// Exhaustively scans `root` for references, mutations, address-taking,
/// `typeof(...)` uses, and null checks on `target_decl`.
pub fn scanDeclForCapture(
    tree: *const Tree,
    comp: *const aro.Compilation,
    root: Node.Index,
    target_decl: Node.Index,
) CaptureSubtreeUsage {
    var usage: CaptureSubtreeUsage = .{};
    scanCaptureNode(tree, comp, root, target_decl, &usage, false);
    return usage;
}

fn isDirectDeclRef(tree: *const Tree, expr: Node.Index, target_decl: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .lval_to_rval, .no_op => cur = c.operand,
                .bitcast => if (c.implicit) {
                    cur = c.operand;
                } else return false,
                else => return false,
            },
            .generic_expr => |g| cur = g.chosen,
            .generic_association_expr => |g| cur = g.expr,
            .generic_default_expr => |g| cur = g.expr,
            .comma_expr => |b| cur = b.rhs,
            .cond_expr, .builtin_choose_expr => |c| {
                return isDirectDeclRef(tree, c.then_expr, target_decl) or
                    isDirectDeclRef(tree, c.else_expr, target_decl);
            },
            .binary_cond_expr => |c| {
                return isDirectDeclRef(tree, c.cond, target_decl) or
                    isDirectDeclRef(tree, c.else_expr, target_decl);
            },
            .assign_expr => |b| {
                return isDirectDeclRef(tree, b.lhs, target_decl) or
                    isDirectDeclRef(tree, b.rhs, target_decl);
            },
            .stmt_expr => |se| {
                if (se.operand.get(tree) == .compound_stmt) {
                    const body = se.operand.get(tree).compound_stmt.body;
                    if (body.len == 0) return false;
                    cur = body[body.len - 1];
                } else return false;
            },
            .decl_ref_expr => |dr| return dr.decl == target_decl,
            else => return false,
        }
    }
}

fn scanCaptureQualType(
    tree: *const Tree,
    comp: *const aro.Compilation,
    qt: aro.QualType,
    target_decl: Node.Index,
    usage: *CaptureSubtreeUsage,
) void {
    switch (qt._index) {
        .invalid, .auto_type, .c23_auto, .declarator_combine => return,
        else => {},
    }
    switch (qt.type(comp)) {
        .typeof => |to| {
            if (to.expr) |expr| scanCaptureNode(tree, comp, expr, target_decl, usage, true);
            scanCaptureQualType(tree, comp, to.base, target_decl, usage);
        },
        .pointer => |p| scanCaptureQualType(tree, comp, p.child, target_decl, usage),
        .array => |a| scanCaptureQualType(tree, comp, a.elem, target_decl, usage),
        .vector => |v| scanCaptureQualType(tree, comp, v.elem, target_decl, usage),
        .func => |f| {
            scanCaptureQualType(tree, comp, f.return_type, target_decl, usage);
            for (f.params) |param| scanCaptureQualType(tree, comp, param.qt, target_decl, usage);
        },
        .block => |b| scanCaptureQualType(tree, comp, b.func, target_decl, usage),
        .atomic, .complex => |inner| scanCaptureQualType(tree, comp, inner, target_decl, usage),
        else => {},
    }
}

fn scanCaptureNode(
    tree: *const Tree,
    comp: *const aro.Compilation,
    node_idx: Node.Index,
    target_decl: Node.Index,
    usage: *CaptureSubtreeUsage,
    in_typeof: bool,
) void {
    switch (node_idx.get(tree)) {
        .decl_ref_expr => |dr| {
            if (dr.decl == target_decl) {
                usage.referenced = true;
                if (in_typeof) usage.in_typeof = true;
            }
        },
        .equal_expr, .not_equal_expr => |b| {
            if ((mayYieldNullPointerExpr(tree, comp, b.lhs) and isDirectDeclRef(tree, b.rhs, target_decl)) or
                (mayYieldNullPointerExpr(tree, comp, b.rhs) and isDirectDeclRef(tree, b.lhs, target_decl)))
            {
                usage.null_checked = true;
            }
            scanCaptureNode(tree, comp, b.lhs, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, b.rhs, target_decl, usage, in_typeof);
        },
        .cast => |c| {
            if (c.kind == .pointer_to_bool and isDirectDeclRef(tree, c.operand, target_decl)) {
                usage.null_checked = true;
            }
            if (c.kind == .array_to_pointer) {
                if (findLvalueRootDecl(tree, comp, c.operand)) |dr| {
                    if (dr.decl == target_decl) usage.addr_taken = true;
                }
            }
            scanCaptureQualType(tree, comp, c.qt, target_decl, usage);
            scanCaptureNode(tree, comp, c.operand, target_decl, usage, in_typeof);
        },
        .bool_not_expr => |u| {
            if (isDirectDeclRef(tree, u.operand, target_decl)) usage.null_checked = true;
            scanCaptureNode(tree, comp, u.operand, target_decl, usage, in_typeof);
        },
        .bool_and_expr, .bool_or_expr => |b| {
            if (isDirectDeclRef(tree, b.lhs, target_decl) or isDirectDeclRef(tree, b.rhs, target_decl)) {
                usage.null_checked = true;
            }
            scanCaptureNode(tree, comp, b.lhs, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, b.rhs, target_decl, usage, in_typeof);
        },
        .assign_expr,
        .mul_assign_expr,
        .div_assign_expr,
        .mod_assign_expr,
        .add_assign_expr,
        .sub_assign_expr,
        .shl_assign_expr,
        .shr_assign_expr,
        .bit_and_assign_expr,
        .bit_xor_assign_expr,
        .bit_or_assign_expr,
        => |b| {
            if (findLvalueRootDecl(tree, comp, b.lhs)) |dr| {
                if (dr.decl == target_decl) usage.mutated = true;
            }
            scanCaptureNode(tree, comp, b.lhs, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, b.rhs, target_decl, usage, in_typeof);
        },
        .pre_inc_expr,
        .pre_dec_expr,
        .post_inc_expr,
        .post_dec_expr,
        => |u| {
            if (findLvalueRootDecl(tree, comp, u.operand)) |dr| {
                if (dr.decl == target_decl) usage.mutated = true;
            }
            scanCaptureNode(tree, comp, u.operand, target_decl, usage, in_typeof);
        },
        .addr_of_expr => |u| {
            if (findLvalueRootDecl(tree, comp, u.operand)) |dr| {
                if (dr.decl == target_decl) usage.addr_taken = true;
            }
            scanCaptureNode(tree, comp, u.operand, target_decl, usage, in_typeof);
        },
        .array_access_expr => |aa| {
            const base = blk: {
                const bn = aa.base.get(tree);
                if (bn == .cast and bn.cast.kind == .array_to_pointer) break :blk bn.cast.operand;
                break :blk aa.base;
            };
            scanCaptureNode(tree, comp, base, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, aa.index, target_decl, usage, in_typeof);
        },
        .compound_stmt => |c| {
            for (c.body) |stmt| scanCaptureNode(tree, comp, stmt, target_decl, usage, in_typeof);
        },
        .labeled_stmt => |l| scanCaptureNode(tree, comp, l.body, target_decl, usage, in_typeof),
        .if_stmt => |if_s| {
            if (isDirectDeclRef(tree, if_s.cond, target_decl)) usage.null_checked = true;
            scanCaptureNode(tree, comp, if_s.cond, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, if_s.then_body, target_decl, usage, in_typeof);
            if (if_s.else_body) |eb| scanCaptureNode(tree, comp, eb, target_decl, usage, in_typeof);
        },
        .switch_stmt => |s| {
            scanCaptureNode(tree, comp, s.cond, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, s.body, target_decl, usage, in_typeof);
        },
        .case_stmt => |c| {
            scanCaptureNode(tree, comp, c.start, target_decl, usage, in_typeof);
            if (c.end) |e| scanCaptureNode(tree, comp, e, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, c.body, target_decl, usage, in_typeof);
        },
        .default_stmt => |d| scanCaptureNode(tree, comp, d.body, target_decl, usage, in_typeof),
        .while_stmt => |wh| {
            if (isDirectDeclRef(tree, wh.cond, target_decl)) usage.null_checked = true;
            scanCaptureNode(tree, comp, wh.cond, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, wh.body, target_decl, usage, in_typeof);
        },
        .do_while_stmt => |d| {
            scanCaptureNode(tree, comp, d.body, target_decl, usage, in_typeof);
            if (isDirectDeclRef(tree, d.cond, target_decl)) usage.null_checked = true;
            scanCaptureNode(tree, comp, d.cond, target_decl, usage, in_typeof);
        },
        .for_stmt => |f| {
            if (f.init) |init_n| scanCaptureNode(tree, comp, init_n, target_decl, usage, in_typeof);
            if (f.cond) |cond_n| {
                if (isDirectDeclRef(tree, cond_n, target_decl)) usage.null_checked = true;
                scanCaptureNode(tree, comp, cond_n, target_decl, usage, in_typeof);
            }
            if (f.incr) |incr_n| scanCaptureNode(tree, comp, incr_n, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, f.body, target_decl, usage, in_typeof);
        },
        .computed_goto_stmt => |g| scanCaptureNode(tree, comp, g.expr, target_decl, usage, in_typeof),
        .return_stmt => |r| switch (r.operand) {
            .expr => |e| scanCaptureNode(tree, comp, e, target_decl, usage, in_typeof),
            .implicit, .none => {},
        },
        .asm_stmt => |a| {
            scanCaptureNode(tree, comp, a.asm_str, target_decl, usage, in_typeof);
            for (a.outputs) |op| {
                if (findLvalueRootDecl(tree, comp, op.expr)) |dr| {
                    if (dr.decl == target_decl) usage.mutated = true;
                }
                scanCaptureNode(tree, comp, op.expr, target_decl, usage, in_typeof);
            }
            for (a.inputs) |op| scanCaptureNode(tree, comp, op.expr, target_decl, usage, in_typeof);
        },
        .decl_stmt => |ds| {
            for (ds.decls) |d| scanCaptureNode(tree, comp, d, target_decl, usage, in_typeof);
        },
        .variable => |v| {
            scanCaptureQualType(tree, comp, v.qt, target_decl, usage);
            if (v.initializer) |init_n| scanCaptureNode(tree, comp, init_n, target_decl, usage, in_typeof);
        },
        .typedef => |td| scanCaptureQualType(tree, comp, td.qt, target_decl, usage),
        .static_assert => |sa| {
            scanCaptureNode(tree, comp, sa.cond, target_decl, usage, in_typeof);
            if (sa.message) |m| scanCaptureNode(tree, comp, m, target_decl, usage, in_typeof);
        },
        .comma_expr,
        .bit_or_expr,
        .bit_xor_expr,
        .bit_and_expr,
        .less_than_expr,
        .less_than_equal_expr,
        .greater_than_expr,
        .greater_than_equal_expr,
        .shl_expr,
        .shr_expr,
        .add_expr,
        .sub_expr,
        .mul_expr,
        .div_expr,
        .mod_expr,
        => |b| {
            scanCaptureNode(tree, comp, b.lhs, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, b.rhs, target_decl, usage, in_typeof);
        },
        .deref_expr,
        .plus_expr,
        .negate_expr,
        .bit_not_expr,
        .imag_expr,
        .real_expr,
        .paren_expr,
        .stmt_expr,
        .imaginary_literal,
        .compound_assign_dummy_expr,
        .cond_dummy_expr,
        => |u| scanCaptureNode(tree, comp, u.operand, target_decl, usage, in_typeof),
        .member_access_expr, .member_access_ptr_expr => |ma| {
            scanCaptureNode(tree, comp, ma.base, target_decl, usage, in_typeof);
        },
        .call_expr => |call| {
            scanCaptureNode(tree, comp, call.callee, target_decl, usage, in_typeof);
            for (call.args) |arg| scanCaptureNode(tree, comp, arg, target_decl, usage, in_typeof);
        },
        .builtin_call_expr => |call| {
            for (call.args) |arg| scanCaptureNode(tree, comp, arg, target_decl, usage, in_typeof);
        },
        .builtin_convertvector => |cv| {
            scanCaptureQualType(tree, comp, cv.dest_qt, target_decl, usage);
            scanCaptureNode(tree, comp, cv.operand, target_decl, usage, in_typeof);
        },
        .builtin_types_compatible_p => |tc| {
            scanCaptureQualType(tree, comp, tc.lhs, target_decl, usage);
            scanCaptureQualType(tree, comp, tc.rhs, target_decl, usage);
        },
        .builtin_shufflevector => |sv| {
            scanCaptureNode(tree, comp, sv.lhs, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, sv.rhs, target_decl, usage, in_typeof);
            for (sv.indexes) |idx| scanCaptureNode(tree, comp, idx, target_decl, usage, in_typeof);
        },
        .compound_literal_expr => |cl| {
            scanCaptureQualType(tree, comp, cl.qt, target_decl, usage);
            scanCaptureNode(tree, comp, cl.initializer, target_decl, usage, in_typeof);
        },
        .sizeof_expr, .alignof_expr => |ti| {
            if (ti.expr) |inner| {
                scanCaptureNode(tree, comp, inner, target_decl, usage, in_typeof);
            } else {
                scanCaptureQualType(tree, comp, ti.operand_qt, target_decl, usage);
            }
        },
        .generic_expr => |g| scanCaptureNode(tree, comp, g.chosen, target_decl, usage, in_typeof),
        .generic_association_expr => |g| {
            scanCaptureQualType(tree, comp, g.association_qt, target_decl, usage);
            scanCaptureNode(tree, comp, g.expr, target_decl, usage, in_typeof);
        },
        .generic_default_expr => |g| scanCaptureNode(tree, comp, g.expr, target_decl, usage, in_typeof),
        .binary_cond_expr, .cond_expr, .builtin_choose_expr => |c| {
            if (isDirectDeclRef(tree, c.cond, target_decl)) usage.null_checked = true;
            scanCaptureNode(tree, comp, c.cond, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, c.then_expr, target_decl, usage, in_typeof);
            scanCaptureNode(tree, comp, c.else_expr, target_decl, usage, in_typeof);
        },
        .array_init_expr, .struct_init_expr => |ci| {
            for (ci.items) |item| scanCaptureNode(tree, comp, item, target_decl, usage, in_typeof);
        },
        .union_init_expr => |ui| {
            if (ui.initializer) |init_n| scanCaptureNode(tree, comp, init_n, target_decl, usage, in_typeof);
        },
        else => {},
    }
}

/// Returns true if `stmt` contains a `continue` targeting an enclosing loop
/// (stopping at nested `while`/`do`/`for` loops, while descending into `if`,
/// `switch`, blocks, labels, and GNU statement expressions).
///
/// Used before hoisting the tail `cur = cur->next;` of a C `while (cur != NULL)`
/// loop into Zig's `: (cur = node.next)` continuation clause, because C
/// `continue` skips the tail statement whereas Zig's `: (cont)` executes on
/// `continue`.
pub fn stmtHasUnnestedContinue(tree: *const Tree, stmt: Node.Index) bool {
    return switch (stmt.get(tree)) {
        .continue_stmt => true,
        .while_stmt, .do_while_stmt, .for_stmt => false,
        .compound_stmt => |c| {
            for (c.body) |s| {
                if (stmtHasUnnestedContinue(tree, s)) return true;
            }
            return false;
        },
        .labeled_stmt => |l| stmtHasUnnestedContinue(tree, l.body),
        .if_stmt => |if_s| stmtHasUnnestedContinue(tree, if_s.cond) or
            stmtHasUnnestedContinue(tree, if_s.then_body) or
            (if (if_s.else_body) |eb| stmtHasUnnestedContinue(tree, eb) else false),
        .switch_stmt => |s| stmtHasUnnestedContinue(tree, s.cond) or stmtHasUnnestedContinue(tree, s.body),
        .case_stmt => |c| stmtHasUnnestedContinue(tree, c.body),
        .default_stmt => |d| stmtHasUnnestedContinue(tree, d.body),
        .stmt_expr => |se| stmtHasUnnestedContinue(tree, se.operand),
        .paren_expr, .deref_expr, .plus_expr, .negate_expr, .bit_not_expr, .bool_not_expr, .addr_of_expr, .pre_inc_expr, .pre_dec_expr, .post_inc_expr, .post_dec_expr => |u| stmtHasUnnestedContinue(tree, u.operand),
        .cast => |c| stmtHasUnnestedContinue(tree, c.operand),
        .return_stmt => |r| switch (r.operand) {
            .expr => |e| stmtHasUnnestedContinue(tree, e),
            .implicit, .none => false,
        },
        .decl_stmt => |ds| {
            for (ds.decls) |d| {
                if (stmtHasUnnestedContinue(tree, d)) return true;
            }
            return false;
        },
        .variable => |v| if (v.initializer) |init_n| stmtHasUnnestedContinue(tree, init_n) else false,
        .assign_expr,
        .mul_assign_expr,
        .div_assign_expr,
        .mod_assign_expr,
        .add_assign_expr,
        .sub_assign_expr,
        .shl_assign_expr,
        .shr_assign_expr,
        .bit_and_assign_expr,
        .bit_xor_assign_expr,
        .bit_or_assign_expr,
        .comma_expr,
        .bool_or_expr,
        .bool_and_expr,
        .bit_or_expr,
        .bit_xor_expr,
        .bit_and_expr,
        .equal_expr,
        .not_equal_expr,
        .less_than_expr,
        .less_than_equal_expr,
        .greater_than_expr,
        .greater_than_equal_expr,
        .shl_expr,
        .shr_expr,
        .add_expr,
        .sub_expr,
        .mul_expr,
        .div_expr,
        .mod_expr,
        => |b| stmtHasUnnestedContinue(tree, b.lhs) or stmtHasUnnestedContinue(tree, b.rhs),
        .array_access_expr => |aa| stmtHasUnnestedContinue(tree, aa.base) or stmtHasUnnestedContinue(tree, aa.index),
        .member_access_expr, .member_access_ptr_expr => |ma| stmtHasUnnestedContinue(tree, ma.base),
        .call_expr => |call| {
            if (stmtHasUnnestedContinue(tree, call.callee)) return true;
            for (call.args) |a| {
                if (stmtHasUnnestedContinue(tree, a)) return true;
            }
            return false;
        },
        .builtin_call_expr => |call| {
            for (call.args) |a| {
                if (stmtHasUnnestedContinue(tree, a)) return true;
            }
            return false;
        },
        .binary_cond_expr, .cond_expr, .builtin_choose_expr => |c| stmtHasUnnestedContinue(tree, c.cond) or
            stmtHasUnnestedContinue(tree, c.then_expr) or
            stmtHasUnnestedContinue(tree, c.else_expr),
        else => false,
    };
}

/// Refined Zig pointer representation for a C pointer parameter, local variable,
/// or struct field in idiomatic mode.
pub const PtrKind = enum(u8) {
    /// Default C pointer `[*c]T` (or unrefined non-pointer parameter).
    c_ptr,
    /// Non-null single-item pointer `*T` / `*const T`.
    single_ptr,
    /// Nullable single-item pointer `?*T` / `?*const T`.
    opt_single_ptr,
    /// Non-null many-item pointer `[*]T` / `[*]const T`.
    many_ptr,
    /// Nullable many-item pointer `?[*]T` / `?[*]const T`.
    opt_many_ptr,
    /// Non-null Zig slice `[]T` / `[]const T` (absorbs following `size_t` param).
    slice_ptr,
    /// Nullable Zig slice `?[]T` / `?[]const T` (absorbs following `size_t` param
    /// when `data` is null-checked and `len` is only read under `data != NULL`).
    opt_slice_ptr,
    /// `size_t` length parameter absorbed into the preceding `.slice_ptr` / `.opt_slice_ptr` param.
    slice_len_omitted,

    pub inline fn isOptional(self: PtrKind) bool {
        return self == .opt_single_ptr or self == .opt_many_ptr or self == .opt_slice_ptr;
    }

    pub inline fn isSlice(self: PtrKind) bool {
        return self == .slice_ptr or self == .opt_slice_ptr;
    }

    /// True iff a Zig expression of type `self` implicitly coerces to `[*c]T`.
    /// Note that in Zig `*T` and `[*]T` coerce to `[*c]T`, while `?*T`, `?[*]T`,
    /// `[]T`, and `?[]T` do NOT.
    pub inline fn coercesToCPtr(self: PtrKind) bool {
        return switch (self) {
            .c_ptr, .single_ptr, .many_ptr => true,
            .opt_single_ptr, .opt_many_ptr, .slice_ptr, .opt_slice_ptr, .slice_len_omitted => false,
        };
    }

    /// True iff a Zig value of pointer kind `src` implicitly coerces to `dst`
    /// (assuming compatible element types and constness).
    pub inline fn coercesTo(src: PtrKind, dst: PtrKind) bool {
        if (src == dst) return true;
        return switch (dst) {
            .c_ptr => src.coercesToCPtr(),
            .single_ptr => src == .c_ptr,
            .opt_single_ptr => src == .c_ptr or src == .single_ptr,
            .many_ptr => src == .c_ptr,
            .opt_many_ptr => src == .c_ptr or src == .many_ptr,
            .opt_slice_ptr => src == .slice_ptr,
            .slice_ptr, .slice_len_omitted => false,
        };
    }
};

/// Key identifying a single field of a specific C record (`struct` / `union`).
/// `record_qt_idx` is always normalized via `@intFromEnum(qt.base(comp).qt.unqualified()._index)`.
pub const FieldKey = struct {
    record_qt_idx: u32,
    field_index: u32,

    pub inline fn init(record_qt: aro.QualType, field_index: u32) FieldKey {
        return .{
            .record_qt_idx = @backingInt(record_qt.unqualified()._index),
            .field_index = field_index,
        };
    }
};

/// Whole-TU summary for a single defined C function.
pub const FnInfo = struct {
    /// True if the function must retain C ABI (`callconv(.c)` + unrefined `[*c]` params).
    keep_c_abi: bool = false,
    /// True if the function's address is taken anywhere in the TU (e.g. passed as a callback).
    addr_taken: bool = false,
    /// True if `export` linkage should be preserved (e.g. `main`, explicit section/dllexport).
    keep_export: bool = false,
    /// Refined kind per C parameter, 1-to-1 with `func_ty.params` (empty when `keep_c_abi`).
    param_kinds: []PtrKind = &.{},
};

/// Metadata for a C `enum` type promoted to a native Zig `enum(BackingInt)` in
/// idiomatic mode after whole-TU soundness verification proves it has no
/// duplicate tag values, no integer/bitflag/conversion abuse, and no macro
/// references to its enumerator constants.
pub const NativeEnumInfo = struct {
    enum_qt: aro.QualType,
    /// Zig variant names 1-to-1 with `enum_ty.fields`.
    variant_names: []const []const u8,
    /// True if each slice in `variant_names` was heap-allocated by `TuInfo`
    /// (prefix-stripped snake_case) and must be freed in `deinit`.
    owns_names: bool,
    /// Variant name whose integer value is `0`, if present (for clean default init).
    zero_variant_name: ?[]const u8 = null,

    pub fn deinit(self: *NativeEnumInfo, gpa: mem.Allocator) void {
        if (self.owns_names) {
            for (self.variant_names) |s| gpa.free(s);
        }
        gpa.free(self.variant_names);
        self.* = undefined;
    }
};

/// Fast O(1) lookup payload mapping an Aro `.enum_field` `Node.Index` to its
/// promoted Zig enum and variant name.
pub const EnumFieldVariant = struct {
    enum_qt_idx: u32,
    variant_name: []const u8,
};

/// Whole-translation-unit pointer, slice, struct-field, native-enum, bitfield,
/// and ABI analysis for idiomatic mode.
///
/// Computed once before translating top-level declarations via a single linear
/// AST walk followed by a bounded monotonic fixpoint pass that strictly
/// downgrades any caller/callee/assignment mismatch toward `.c_ptr`,
/// guaranteeing type-sound convergence in O(N).
pub const TuInfo = struct {
    fns: std.AutoHashMapUnmanaged(Node.Index, FnInfo) = .empty,
    param_kinds_by_node: std.AutoHashMapUnmanaged(Node.Index, PtrKind) = .empty,
    slice_len_to_ptr_param: std.AutoHashMapUnmanaged(Node.Index, Node.Index) = .empty,
    local_ptr_kinds: std.AutoHashMapUnmanaged(Node.Index, PtrKind) = .empty,
    refined_fields: std.AutoHashMapUnmanaged(FieldKey, PtrKind) = .empty,
    /// Promoted native Zig enums keyed by normalized `@backingInt(enum_qt.unqualified()._index)`.
    native_enums: std.AutoHashMapUnmanaged(u32, NativeEnumInfo) = .empty,
    /// Maps each `.enum_field` `Node.Index` of a promoted enum to its Zig variant name.
    enum_field_variants: std.AutoHashMapUnmanaged(Node.Index, EnumFieldVariant) = .empty,
    /// Layout-verified bitfield struct lowering plans keyed by normalized record `QualType` index.
    bitfield_layouts: std.AutoHashMapUnmanaged(u32, BitfieldLayout) = .empty,
    /// True if any C declaration (top-level, parameter, or local) is named `std`,
    /// preventing top-level `const std = @import("std");` from shadowing/colliding.
    has_std_identifier: bool = false,

    pub fn deinit(self: *TuInfo, gpa: mem.Allocator) void {
        var it = self.fns.valueIterator();
        while (it.next()) |fn_info| {
            if (fn_info.param_kinds.len > 0) gpa.free(fn_info.param_kinds);
        }
        self.fns.deinit(gpa);
        self.param_kinds_by_node.deinit(gpa);
        self.slice_len_to_ptr_param.deinit(gpa);
        self.local_ptr_kinds.deinit(gpa);
        self.refined_fields.deinit(gpa);

        var enum_it = self.native_enums.valueIterator();
        while (enum_it.next()) |ne| ne.deinit(gpa);
        self.native_enums.deinit(gpa);
        self.enum_field_variants.deinit(gpa);

        var bf_it = self.bitfield_layouts.valueIterator();
        while (bf_it.next()) |bf| bf.deinit(gpa);
        self.bitfield_layouts.deinit(gpa);

        self.* = undefined;
    }

    pub fn getFnInfo(self: *const TuInfo, fn_decl: Node.Index) ?FnInfo {
        return self.fns.get(fn_decl);
    }

    pub fn getParamKindByNode(self: *const TuInfo, param_node: Node.Index) PtrKind {
        return self.param_kinds_by_node.get(param_node) orelse .c_ptr;
    }

    pub fn getSlicePtrParamForLen(self: *const TuInfo, len_param_node: Node.Index) ?Node.Index {
        return self.slice_len_to_ptr_param.get(len_param_node);
    }

    pub fn getLocalKind(self: *const TuInfo, var_node: Node.Index) PtrKind {
        return self.local_ptr_kinds.get(var_node) orelse .c_ptr;
    }

    pub fn getFieldKind(self: *const TuInfo, record_qt: aro.QualType, field_index: u32) PtrKind {
        return self.refined_fields.get(FieldKey.init(record_qt, field_index)) orelse .c_ptr;
    }

    pub fn getNativeEnum(self: *const TuInfo, comp: *const aro.Compilation, enum_qt: aro.QualType) ?*const NativeEnumInfo {
        const base = enum_qt.base(comp);
        if (base.type != .@"enum") return null;
        return self.native_enums.getPtr(@backingInt(base.qt.unqualified()._index));
    }

    pub fn getNativeEnumByIdx(self: *const TuInfo, enum_qt_idx: u32) ?*const NativeEnumInfo {
        return self.native_enums.getPtr(enum_qt_idx);
    }

    pub fn getNativeEnumForField(self: *const TuInfo, enum_field_decl: Node.Index) ?EnumFieldVariant {
        return self.enum_field_variants.get(enum_field_decl);
    }

    pub fn getBitfieldLayout(self: *const TuInfo, comp: *const aro.Compilation, record_qt: aro.QualType) ?*const BitfieldLayout {
        const base = record_qt.base(comp);
        if (base.type != .@"struct") return null;
        return self.bitfield_layouts.getPtr(@backingInt(base.qt.unqualified()._index));
    }

    pub fn analyze(
        gpa: mem.Allocator,
        tree: *const Tree,
        comp: *const aro.Compilation,
        pp: ?*const aro.Preprocessor,
        func_bodies: bool,
        export_abi: bool,
    ) mem.Allocator.Error!TuInfo {
        var result: TuInfo = .{};
        errdefer result.deinit(gpa);

        var w: TuWalker = .{
            .gpa = gpa,
            .tree = tree,
            .comp = comp,
            .pp = pp,
            .func_bodies = func_bodies,
            .export_abi = export_abi,
            .result = &result,
        };
        defer w.deinit();

        try w.preRegisterDecls();
        try w.walkTranslationUnit();
        try w.downgradeAddrTakenPackedStructs();
        w.auditUnwhitelistedEnumRefs();
        try w.solveFixpoint();
        try w.materialize();
        return result;
    }
};

// ============================================================================
// Internal Whole-TU Walker & Monotonic Fixpoint Solver
// ============================================================================

const PtrRef = union(enum) {
    param: Node.Index,
    local: Node.Index,
    field: FieldKey,
};

const PtrUsage = struct {
    derefed: bool = false,
    indexed: bool = false,
    neg_indexed: bool = false,
    signed_var_indexed: bool = false,
    ptr_arith: bool = false,
    null_checked: bool = false,
    mutated: bool = false,
    addr_taken: bool = false,
    bad_cast_or_escape: bool = false,
    in_typeof: bool = false,
    in_sizeof: bool = false,
    flows_to_c_ptr: bool = false,
    assigned_null: bool = false,
    assigned_from_c_ptr: bool = false,
    /// True if assigned a string literal (`*const [N:0]u8`), pointer arithmetic
    /// (`[*]T`), or compound expression that cannot coerce to `*T` / `?*T`.
    assigned_non_single_ptr: bool = false,
    /// True if assigned a single-item pointer expression (e.g. `&x`, `c ? &x : &y`)
    /// that cannot coerce to `[*]T` / `?[*]T`.
    assigned_single_ptr: bool = false,
    non_slice_use: bool = false,
    passed_with_paired_len: bool = false,
    passed_to_tu_callee: bool = false,
};

const ParamMeta = struct {
    owner_fn: Node.Index,
    param_idx: u32,
    qt: aro.QualType,
    is_refinable_ptr: bool,
    is_usize: bool,
    /// True if this `usize` parameter directly indexes any array or pointer
    /// (`p[idx]`, `idx[p]`, `*(p + idx)`, `(p + idx)->f`). An index parameter
    /// must never be absorbed into a preceding pointer as a slice length.
    used_as_array_index: bool = false,
    /// True if this `usize` parameter (or a local variable initialized from it)
    /// participates in a genuine length/bound role (comparison, boolean test,
    /// lifted stdlib length argument, non-index bound arithmetic, or return).
    used_as_length_role: bool = false,
    usage: PtrUsage = .{},
};

const LocalMeta = struct {
    owner_fn: Node.Index,
    qt: aro.QualType,
    usage: PtrUsage = .{},
    kind: PtrKind = .c_ptr,
};

const FieldMeta = struct {
    qt: aro.QualType,
    usage: PtrUsage = .{},
    kind: PtrKind = .c_ptr,
};

const FlowEdge = struct {
    src: PtrRef,
    dst: PtrRef,
};

const AllowzeroAssign = struct {
    dst: PtrRef,
    rhs: Node.Index,
};

const EqConstraint = struct {
    a: PtrRef,
    b: PtrRef,
};

const CallSite = struct {
    caller_fn: ?Node.Index,
    callee_fn: Node.Index,
    args: []const Node.Index,
};

const EnumCandidate = struct {
    enum_qt: aro.QualType,
    disqualified: bool = false,
};

const TuWalker = struct {
    gpa: mem.Allocator,
    tree: *const Tree,
    comp: *const aro.Compilation,
    pp: ?*const aro.Preprocessor,
    func_bodies: bool,
    /// When true (`-fexport-abi`), pin all external-linkage (non-`static`,
    /// non-`inline`) function definitions to C ABI + `export` so translated C
    /// libraries preserve exact C ABI symbol exports even under `-fidiomatic`.
    export_abi: bool,
    result: *TuInfo,

    seen_structs: std.AutoHashMapUnmanaged(u32, void) = .empty,
    /// Top-level `.function` nodes in `tree.root_decls.items` (distinguishes
    /// file-scope declarations from block-scope `extern` prototypes).
    root_fn_decls: std.AutoHashMapUnmanaged(Node.Index, void) = .empty,
    /// Maps top-level function name -> canonical defining `Node.Index` so a
    /// block-scope `extern` redeclaration can pin the matching TU definition
    /// to C ABI.
    fn_by_name: std.StringHashMapUnmanaged(Node.Index) = .empty,
    params: std.AutoArrayHashMapUnmanaged(Node.Index, ParamMeta) = .empty,
    locals: std.AutoArrayHashMapUnmanaged(Node.Index, LocalMeta) = .empty,
    fields: std.AutoArrayHashMapUnmanaged(FieldKey, FieldMeta) = .empty,
    fn_order: std.ArrayList(Node.Index) = .empty,
    flows: std.ArrayList(FlowEdge) = .empty,
    allowzero_assigns: std.ArrayList(AllowzeroAssign) = .empty,
    eq_constraints: std.ArrayList(EqConstraint) = .empty,
    call_sites: std.ArrayList(CallSite) = .empty,

    /// Candidate native Zig enums keyed by normalized `enum_qt` index.
    enum_candidates: std.AutoArrayHashMapUnmanaged(u32, EnumCandidate) = .empty,
    /// Maps each `.enum_field` `Node.Index` to its owning candidate `enum_qt` index.
    enum_field_to_enum: std.AutoHashMapUnmanaged(Node.Index, u32) = .empty,
    /// Maps each enumerator C name to its owning candidate `enum_qt` index (for macro check).
    enum_const_name_to_enum: std.StringHashMapUnmanaged(u32) = .empty,
    /// Maps each candidate enum's tag/typedef type names to its `enum_qt` index (for macro cast check).
    enum_type_name_to_enum: std.StringHashMapUnmanaged(u32) = .empty,
    /// `.enumeration_ref` nodes verified in an allowed enum context during walking.
    allowed_enum_refs: std.AutoHashMapUnmanaged(Node.Index, void) = .empty,
    /// Pure-packed bitfield structs whose regular field had `&s.field` taken,
    /// requiring downgrade to `mixed_extern` (or `opaque {}` fallback).
    addr_taken_packed_structs: std.AutoHashMapUnmanaged(u32, aro.QualType) = .empty,
    /// Automatic/register non-thread-local integer local variables declared in
    /// the function currently being walked. Restricts `usize_param_aliases` and
    /// `mutated_usize_aliases` strictly to function-local integers so globals and
    /// `static` locals can never leak length/index info across functions.
    local_int_vars: std.AutoHashMapUnmanaged(Node.Index, void) = .empty,
    /// Maps local integer variables initialized/assigned from a `usize` parameter
    /// (e.g. `size_t hi = len;` in binary search) back to that parameter so
    /// subsequent length comparisons (`lo < hi`) credit `len.used_as_length_role`.
    usize_param_aliases: std.AutoHashMapUnmanaged(Node.Index, Node.Index) = .empty,
    /// Local integer variables that were mutated or had their address taken
    /// (e.g. a reverse loop counter `size_t i = len; while (i > 0) { i--; arr[i]; }`),
    /// distinguishing them from unmodified copies `size_t i = idx; arr[i]`.
    mutated_usize_aliases: std.AutoHashMapUnmanaged(Node.Index, void) = .empty,
    /// Deferred `(local_var, usize_param)` pairs where `local_var` directly
    /// indexed a pointer/array. Resolved at the end of each function body: if
    /// `local_var` was never mutated, credits `usize_param.used_as_array_index = true`.
    alias_index_uses: std.ArrayList(struct { local: Node.Index, param: Node.Index }) = .empty,

    current_fn: ?Node.Index = null,
    in_typeof: bool = false,
    in_sizeof: bool = false,
    in_bad_cast: bool = false,
    /// True while walking inside an `array_access_expr.index` subtree so index
    /// arithmetic like `arr[idx + 1]` or `arr[idx & 3]` is not misclassified
    /// as a length/bound expression.
    in_array_index: bool = false,
    /// True when the expression currently being walked produces a value used by
    /// its enclosing expression (false for top-level statement expressions,
    /// `(void)expr`, `for` init/incr, and `comma_expr.lhs`).
    expr_value_used: bool = true,

    fn deinit(w: *TuWalker) void {
        w.seen_structs.deinit(w.gpa);
        w.root_fn_decls.deinit(w.gpa);
        w.fn_by_name.deinit(w.gpa);
        w.params.deinit(w.gpa);
        w.locals.deinit(w.gpa);
        w.fields.deinit(w.gpa);
        w.fn_order.deinit(w.gpa);
        w.flows.deinit(w.gpa);
        w.allowzero_assigns.deinit(w.gpa);
        w.eq_constraints.deinit(w.gpa);
        w.call_sites.deinit(w.gpa);
        w.enum_candidates.deinit(w.gpa);
        w.enum_field_to_enum.deinit(w.gpa);
        w.enum_const_name_to_enum.deinit(w.gpa);
        w.enum_type_name_to_enum.deinit(w.gpa);
        w.allowed_enum_refs.deinit(w.gpa);
        w.addr_taken_packed_structs.deinit(w.gpa);
        w.local_int_vars.deinit(w.gpa);
        w.usize_param_aliases.deinit(w.gpa);
        w.mutated_usize_aliases.deinit(w.gpa);
        w.alias_index_uses.deinit(w.gpa);
    }

    fn hasCAbiAttr(w: *const TuWalker, decl: Node.Index) bool {
        const attrs = &w.tree.attr_map;
        return attrs.getAttribute(decl, .section) != null or
            attrs.getAttribute(decl, .alias) != null or
            attrs.getAttribute(decl, .weak) != null or
            attrs.getAttribute(decl, .visibility) != null or
            attrs.getAttribute(decl, .constructor) != null or
            attrs.getAttribute(decl, .destructor) != null or
            attrs.getAttribute(decl, .dllexport) != null or
            attrs.getAttribute(decl, .dllimport) != null or
            attrs.getAttribute(decl, .used) != null;
    }

    /// Recursively discovers complete `struct` definitions referenced by `qt`
    /// and registers their refinable pointer fields.
    fn registerStructsInQt(w: *TuWalker, qt: aro.QualType) mem.Allocator.Error!void {
        switch (qt._index) {
            .invalid, .auto_type, .c23_auto, .declarator_combine => return,
            else => {},
        }
        const base = qt.base(w.comp);
        switch (base.type) {
            .@"struct" => |record_ty| {
                const norm_qt = base.qt.unqualified();
                const norm_idx = @backingInt(norm_qt._index);
                const gop = try w.seen_structs.getOrPut(w.gpa, norm_idx);
                if (gop.found_existing) return;
                if (record_ty.layout == null) return;
                var has_bf = false;
                for (record_ty.fields) |field| {
                    if (field.bit_width != .null) {
                        has_bf = true;
                        // Any enum used as a bitfield cannot be promoted to a native enum(c_int).
                        const f_base = field.qt.base(w.comp);
                        if (f_base.type == .@"enum") {
                            w.disqualifyEnum(@backingInt(f_base.qt.unqualified()._index));
                        }
                    }
                }
                if (has_bf) {
                    if (try computeBitfieldLayout(w.gpa, w.comp, record_ty, true)) |bf_layout_val| {
                        var bf_layout = bf_layout_val;
                        errdefer bf_layout.deinit(w.gpa);
                        try w.result.bitfield_layouts.ensureUnusedCapacity(w.gpa, 1);
                        w.result.bitfield_layouts.putAssumeCapacity(norm_idx, bf_layout);
                    }
                }
                if (isOpaqueOrDemotedType(w.comp, norm_qt, 16)) return;
                for (record_ty.fields, 0..) |field, fi| {
                    if (field.bit_width == .null and isRefinablePointerQt(w.comp, field.qt)) {
                        try w.fields.put(w.gpa, FieldKey.init(norm_qt, @intCast(fi)), .{ .qt = field.qt });
                    }
                    try w.registerStructsInQt(field.qt);
                }
            },
            .@"union" => |record_ty| {
                const norm_qt = base.qt.unqualified();
                const gop = try w.seen_structs.getOrPut(w.gpa, @backingInt(norm_qt._index));
                if (gop.found_existing) return;
                for (record_ty.fields) |field| {
                    if (field.bit_width != .null) {
                        const f_base = field.qt.base(w.comp);
                        if (f_base.type == .@"enum") {
                            w.disqualifyEnum(@backingInt(f_base.qt.unqualified()._index));
                        }
                    }
                    try w.registerStructsInQt(field.qt);
                }
            },
            .pointer => |p| try w.registerStructsInQt(p.child),
            .array => |a| try w.registerStructsInQt(a.elem),
            .func => |f| {
                try w.registerStructsInQt(f.return_type);
                for (f.params) |param| try w.registerStructsInQt(param.qt);
            },
            .typeof => |to| try w.registerStructsInQt(to.base),
            else => {},
        }
    }

    /// Returns true when `body_node` must keep C calling convention
    /// (`keep_c_abi = true`): either because it contains constructs that cause
    /// `Translator` to demote the function to `extern fn` (inline assembly,
    /// computed goto / label addresses, complex/imaginary ops, va_arg_pack,
    /// non-compound `switch` body, codegen diagnostics, or an invalid
    /// forward-goto plan), or because it lowers `__builtin_va_arg` to Zig's
    /// `@cVaArg` (which Zig forbids in `callconv(.auto)` functions).
    fn bodyMayDemoteToExtern(w: *TuWalker, body_node: Node.Index) mem.Allocator.Error!bool {
        const flags = scanBodyDemoteFlags(w.tree, body_node);
        if (flags.always_demotes or flags.uses_c_va_arg) return true;
        if (!flags.has_goto) return false;
        var fn_an = try Analysis.analyze(w.gpa, w.tree, w.comp, body_node);
        defer fn_an.deinit(w.gpa);
        return !fn_an.goto_plan.valid and !fn_an.goto_state_machine.valid;
    }

    fn disqualifyEnum(w: *TuWalker, enum_qt_idx: u32) void {
        if (w.enum_candidates.getPtr(enum_qt_idx)) |cand| {
            cand.disqualified = true;
        }
    }

    fn candidateEnumIdx(w: *const TuWalker, qt: aro.QualType) ?u32 {
        switch (qt._index) {
            .invalid, .auto_type, .c23_auto, .declarator_combine => return null,
            else => {},
        }
        const base = qt.base(w.comp);
        if (base.type != .@"enum") return null;
        const idx = @backingInt(base.qt.unqualified()._index);
        if (w.enum_candidates.get(idx)) |cand| {
            if (!cand.disqualified) return idx;
        }
        return null;
    }

    /// Registers every complete top-level C `enum` (named or top-level typedef'd)
    /// that satisfies the structural prerequisites for native Zig `enum(BackingInt)`
    /// promotion (concrete integer tag, >=1 enumerator, no duplicate tag values,
    /// no `_` enumerator name), and immediately disqualifies any enum whose
    /// enumerator names OR tag/typedef type names are referenced by a non-builtin
    /// C macro (since macro translations operate on C integers/casts).
    fn registerCandidateEnums(w: *TuWalker) mem.Allocator.Error!void {
        // First collect all anonymous enums that have a top-level typedef name,
        // and map all top-level typedef names referencing enums for macro checks.
        var typedefd_enums: std.AutoHashMapUnmanaged(u32, void) = .empty;
        defer typedefd_enums.deinit(w.gpa);
        for (w.tree.root_decls.items) |decl| {
            if (decl.get(w.tree) == .typedef) {
                const td = decl.get(w.tree).typedef;
                const base = td.qt.base(w.comp);
                if (base.type == .@"enum") {
                    const e_idx = @backingInt(base.qt.unqualified()._index);
                    try typedefd_enums.put(w.gpa, e_idx, {});
                    try w.enum_type_name_to_enum.put(w.gpa, w.tree.tokSlice(td.name_tok), e_idx);
                }
            }
        }

        for (w.tree.root_decls.items) |decl| {
            const enum_qt = switch (decl.get(w.tree)) {
                .enum_decl => |ed| ed.container_qt,
                else => continue,
            };
            const base = enum_qt.base(w.comp);
            const enum_ty = base.type.@"enum";
            if (enum_ty.incomplete or enum_ty.tag == null or enum_ty.fields.len == 0) continue;
            const norm_qt = base.qt.unqualified();
            const norm_idx = @backingInt(norm_qt._index);
            if (w.enum_candidates.contains(norm_idx)) continue;

            // Require a clean type name (either named `enum Foo` or typedef'd `typedef enum { ... } Foo`).
            if (enum_ty.isAnonymous(w.comp) and !typedefd_enums.contains(norm_idx)) continue;

            // Backing type must be a concrete integer type.
            if (enum_ty.tag.?.base(w.comp).type != .int) continue;

            // Reject duplicate enumerator integer values (forbidden by Zig enums)
            // and reject `_` as an enumerator name.
            const enum_decl = enum_ty.decl_node.get(w.tree).enum_decl;
            var has_dup = false;
            var vals = try w.gpa.alloc(aro.Value, enum_decl.fields.len);
            defer w.gpa.free(vals);
            for (enum_decl.fields, 0..) |field_node, fi| {
                const f_name = enum_ty.fields[fi].name.lookup(w.comp);
                if (mem.eql(u8, f_name, "_")) {
                    has_dup = true;
                    break;
                }
                const val = w.tree.value_map.get(field_node) orelse {
                    has_dup = true;
                    break;
                };
                for (vals[0..fi]) |prev_val| {
                    if (val.compare(.eq, prev_val, w.comp)) {
                        has_dup = true;
                        break;
                    }
                }
                if (has_dup) break;
                vals[fi] = val;
            }
            if (has_dup) continue;

            try w.enum_candidates.put(w.gpa, norm_idx, .{ .enum_qt = norm_qt });
            if (!enum_ty.isAnonymous(w.comp)) {
                try w.enum_type_name_to_enum.put(w.gpa, enum_ty.name.lookup(w.comp), norm_idx);
            }
            for (enum_decl.fields, enum_ty.fields) |field_node, field| {
                try w.enum_field_to_enum.put(w.gpa, field_node, norm_idx);
                try w.enum_const_name_to_enum.put(w.gpa, field.name.lookup(w.comp), norm_idx);
            }
        }

        // Disqualify any candidate enum whose enumerator name or type name is
        // referenced by a non-builtin, non-self-defined C macro, and detect any
        // active macro named `std` to avoid colliding with `const std = @import("std");`.
        if (w.pp) |pp| {
            for (pp.defines.keys(), pp.defines.values()) |macro_name, macro| {
                if (macro.isBuiltin()) continue;
                if (macro.loc.id == aro.Source.Id.generated or macro.loc.id == aro.Source.Id.unused) continue;
                const src = w.comp.getSource(macro.loc.id);
                if (mem.eql(u8, src.path, "<builtin>")) continue;
                if (!macro.is_func and macro.tokens.len >= 1) {
                    const t0 = macro.tokens[0];
                    if (mem.eql(u8, macro_name, src.buf[t0.start..t0.end])) continue;
                }
                if (mem.eql(u8, macro_name, "std")) w.result.has_std_identifier = true;
                // Also disqualify if a macro collides with an enumerator/type name directly.
                if (w.enum_const_name_to_enum.get(macro_name)) |e_idx| {
                    w.disqualifyEnum(e_idx);
                }
                if (w.enum_type_name_to_enum.get(macro_name)) |e_idx| {
                    w.disqualifyEnum(e_idx);
                }
                var skip_next = false;
                for (macro.tokens) |tok| {
                    switch (tok.id) {
                        .invalid, .whitespace, .comment, .macro_ws => continue,
                        .period, .arrow => {
                            skip_next = true;
                            continue;
                        },
                        .identifier, .extended_identifier => {
                            if (skip_next) {
                                skip_next = false;
                                continue;
                            }
                            const ident = pp.tokSlice(tok);
                            if (w.enum_const_name_to_enum.get(ident)) |e_idx| {
                                w.disqualifyEnum(e_idx);
                            }
                            if (w.enum_type_name_to_enum.get(ident)) |e_idx| {
                                w.disqualifyEnum(e_idx);
                            }
                        },
                        else => skip_next = false,
                    }
                }
            }
        }
    }

    fn preRegisterDecls(w: *TuWalker) mem.Allocator.Error!void {
        try w.registerCandidateEnums();
        for (w.tree.root_decls.items) |decl| {
            switch (decl.get(w.tree)) {
                .struct_decl => |sd| {
                    if (mem.eql(u8, sd.container_qt.base(w.comp).type.@"struct".name.lookup(w.comp), "std")) {
                        w.result.has_std_identifier = true;
                    }
                    try w.registerStructsInQt(sd.container_qt);
                },
                .union_decl => |ud| {
                    if (mem.eql(u8, ud.container_qt.base(w.comp).type.@"union".name.lookup(w.comp), "std")) {
                        w.result.has_std_identifier = true;
                    }
                    try w.registerStructsInQt(ud.container_qt);
                },
                .enum_decl => |ed| {
                    const enum_ty = ed.container_qt.base(w.comp).type.@"enum";
                    if (mem.eql(u8, enum_ty.name.lookup(w.comp), "std")) w.result.has_std_identifier = true;
                    for (enum_ty.fields) |ef| {
                        if (mem.eql(u8, ef.name.lookup(w.comp), "std")) w.result.has_std_identifier = true;
                    }
                },
                .struct_forward_decl, .union_forward_decl, .enum_forward_decl => {
                    const base = decl.qt(w.tree).base(w.comp);
                    const tag_name = switch (base.type) {
                        .@"struct" => |r| r.name.lookup(w.comp),
                        .@"union" => |r| r.name.lookup(w.comp),
                        .@"enum" => |e| e.name.lookup(w.comp),
                        else => "",
                    };
                    if (mem.eql(u8, tag_name, "std")) w.result.has_std_identifier = true;
                },
                .typedef => |td| {
                    if (mem.eql(u8, w.tree.tokSlice(td.name_tok), "std")) w.result.has_std_identifier = true;
                    try w.registerStructsInQt(td.qt);
                },
                .variable => |v| {
                    if (mem.eql(u8, w.tree.tokSlice(v.name_tok), "std")) w.result.has_std_identifier = true;
                    try w.registerStructsInQt(v.qt);
                },
                .function => |f| {
                    try w.root_fn_decls.put(w.gpa, decl, {});
                    try w.registerStructsInQt(f.qt);
                    if (mem.eql(u8, w.tree.tokSlice(f.name_tok), "std")) w.result.has_std_identifier = true;
                    if (f.qt.get(w.comp, .func)) |fty_chk| {
                        for (fty_chk.params) |p_chk| {
                            if (p_chk.name != .empty and mem.eql(u8, p_chk.name.lookup(w.comp), "std")) {
                                w.result.has_std_identifier = true;
                            }
                        }
                    }
                    if (f.definition != null) continue;

                    const func_ty = f.qt.get(w.comp, .func) orelse continue;
                    const fn_name = w.tree.tokSlice(f.name_tok);
                    const has_body = f.body != null and func_ty.kind == .normal and w.func_bodies;
                    // Match `Translator.transFnDecl`'s body-translation eligibility
                    // (includes C89/C17 empty-paren `.old_style` definitions such
                    // as `const char *zlibVersion() { ... }`, excluding variadics).
                    const has_translatable_body = f.body != null and func_ty.kind != .variadic and w.func_bodies;
                    const is_main = mem.eql(u8, fn_name, "main");
                    const c_abi_attr = w.hasCAbiAttr(decl);
                    const non_strong = w.tree.linkage(decl) != .strong;
                    const non_default_cc = func_ty.cc != .default;
                    const has_align = w.tree.attr_map.requestedAlignment(decl, w.comp) != null;

                    var all_params_named = true;
                    for (func_ty.params) |p| {
                        if (p.name == .empty or p.node.unpack() == null) {
                            all_params_named = false;
                            break;
                        }
                    }

                    const may_demote = if (has_body)
                        try w.bodyMayDemoteToExtern(f.body.?)
                    else
                        false;

                    const is_always_inline = has_translatable_body and w.tree.attr_map.getAttribute(decl, .always_inline) != null;
                    const export_abi_fn = w.export_abi and !f.static and has_translatable_body and
                        !is_always_inline and !f.@"inline" and !non_strong;
                    const keep_c_abi = !has_body or is_main or c_abi_attr or non_strong or
                        non_default_cc or has_align or !all_params_named or may_demote or export_abi_fn;
                    const keep_export = is_main or c_abi_attr or non_default_cc or has_align or export_abi_fn;

                    // Reserve map capacity before allocating `param_kinds` so OOM
                    // cannot leak the owned slice.
                    try w.result.fns.ensureUnusedCapacity(w.gpa, 1);
                    const param_kinds: []PtrKind = if (!keep_c_abi and func_ty.params.len > 0) blk: {
                        const slice = try w.gpa.alloc(PtrKind, func_ty.params.len);
                        @memset(slice, .c_ptr);
                        break :blk slice;
                    } else &.{};

                    w.result.fns.putAssumeCapacity(decl, .{
                        .keep_c_abi = keep_c_abi,
                        .addr_taken = false,
                        .keep_export = keep_export,
                        .param_kinds = param_kinds,
                    });
                    try w.fn_by_name.put(w.gpa, fn_name, decl);
                    try w.fn_order.append(w.gpa, decl);

                    if (!keep_c_abi) {
                        for (func_ty.params, 0..) |p, pi| {
                            const p_node = p.node.unpack().?;
                            try w.params.put(w.gpa, p_node, .{
                                .owner_fn = decl,
                                .param_idx = @intCast(pi),
                                .qt = p.qt,
                                .is_refinable_ptr = isRefinablePointerQt(w.comp, p.qt),
                                .is_usize = isLiterallyUsizeQt(w.comp, p.qt) and !p.qt.@"volatile" and p.qt.base(w.comp).type != .atomic,
                            });
                        }
                    }
                },
                else => {},
            }
        }
    }

    fn walkTranslationUnit(w: *TuWalker) mem.Allocator.Error!void {
        for (w.tree.root_decls.items) |decl| {
            switch (decl.get(w.tree)) {
                .function => |f| {
                    if (f.definition != null) continue;
                    const body = f.body orelse continue;
                    if (!w.func_bodies) continue;
                    w.current_fn = decl;
                    defer {
                        w.current_fn = null;
                        w.local_int_vars.clearRetainingCapacity();
                        w.usize_param_aliases.clearRetainingCapacity();
                        w.mutated_usize_aliases.clearRetainingCapacity();
                        w.alias_index_uses.clearRetainingCapacity();
                    }
                    try w.walkNode(body);
                    // Resolve deferred array-index uses of local copies within this
                    // function body before clearing per-function alias tables.
                    for (w.alias_index_uses.items) |u| {
                        if (!w.mutated_usize_aliases.contains(u.local)) {
                            if (w.params.getPtr(u.param)) |pm| pm.used_as_array_index = true;
                        }
                    }
                },
                .variable => |v| {
                    if (v.definition != null) continue;
                    if (v.initializer) |init_n| {
                        if (w.candidateEnumIdx(v.qt)) |e_idx| {
                            try w.walkExpectedEnumExpr(init_n, e_idx);
                        } else {
                            try w.walkNode(init_n);
                        }
                    }
                },
                .static_assert => |sa| {
                    try w.walkNode(sa.cond);
                    if (sa.message) |m| try w.walkNode(m);
                },
                else => {},
            }
        }
    }

    fn getUsagePtr(w: *TuWalker, ref: PtrRef) ?*PtrUsage {
        return switch (ref) {
            .param => |p| if (w.params.getPtr(p)) |m| &m.usage else null,
            .local => |l| if (w.locals.getPtr(l)) |m| &m.usage else null,
            .field => |f| if (w.fields.getPtr(f)) |m| &m.usage else null,
        };
    }

    fn getUsageConst(w: *const TuWalker, ref: PtrRef) ?PtrUsage {
        return switch (ref) {
            .param => |p| if (w.params.get(p)) |m| m.usage else null,
            .local => |l| if (w.locals.get(l)) |m| m.usage else null,
            .field => |f| if (w.fields.get(f)) |m| m.usage else null,
        };
    }

    fn unwrapPtrRef(w: *const TuWalker, expr: Node.Index, allow_implicit_bitcast: bool) ?PtrRef {
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| switch (c.kind) {
                    .lval_to_rval => cur = c.operand,
                    .no_op => if (c.implicit) {
                        cur = c.operand;
                    } else return null,
                    .bitcast => if (allow_implicit_bitcast and c.implicit and c.operand.qt(w.tree).isPointer(w.comp)) {
                        cur = c.operand;
                    } else return null,
                    else => return null,
                },
                .generic_expr => |g| cur = g.chosen,
                .generic_association_expr => |g| cur = g.expr,
                .generic_default_expr => |g| cur = g.expr,
                .decl_ref_expr => |dr| {
                    if (w.params.contains(dr.decl)) {
                        if (w.params.get(dr.decl).?.is_refinable_ptr) return .{ .param = dr.decl };
                        return null;
                    }
                    if (w.locals.contains(dr.decl)) return .{ .local = dr.decl };
                    return null;
                },
                .member_access_expr => |ma| {
                    const fk = FieldKey.init(ma.base.qt(w.tree).base(w.comp).qt, ma.member_index);
                    if (w.fields.contains(fk)) return .{ .field = fk };
                    return null;
                },
                .member_access_ptr_expr => |ma| {
                    const fk = FieldKey.init(ma.base.qt(w.tree).childType(w.comp).base(w.comp).qt, ma.member_index);
                    if (w.fields.contains(fk)) return .{ .field = fk };
                    return null;
                },
                else => return null,
            }
        }
    }

    /// Walks the base expression of a `.member_access_expr` / `.member_access_ptr_expr`
    /// when `expr` unwrapped to a `PtrRef.field`, ensuring `p` in `p->next` is
    /// recorded as dereferenced without marking `next` itself as escaping.
    fn walkPtrRefBase(w: *TuWalker, expr: Node.Index, allow_implicit_bitcast: bool) mem.Allocator.Error!void {
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| switch (c.kind) {
                    .lval_to_rval => cur = c.operand,
                    .no_op => if (c.implicit) {
                        cur = c.operand;
                    } else return,
                    .bitcast => if (allow_implicit_bitcast and c.implicit) {
                        cur = c.operand;
                    } else return,
                    else => return,
                },
                .generic_expr => |g| cur = g.chosen,
                .generic_association_expr => |g| cur = g.expr,
                .generic_default_expr => |g| cur = g.expr,
                .member_access_expr => |ma| {
                    try w.walkExpr(ma.base);
                    return;
                },
                .member_access_ptr_expr => |ma| {
                    try w.walkDerefBase(ma.base);
                    return;
                },
                else => return,
            }
        }
    }

    /// Marks any underlying `PtrRef` whose value is dereferenced through a
    /// compound pointer expression (`*(p + i)`, `(p + i)->x`, `*p++`, `*++p`,
    /// `*(p += k)`, `*(cond ? p : q)`, `*(a, p)`), ensuring `u.derefed` and
    /// `u.ptr_arith` combine to keep `[*c]T` instead of emitting invalid `.*`
    /// on a `[*]T` many-pointer.
    fn markDerefPtrExpr(w: *TuWalker, expr: Node.Index) void {
        if (w.unwrapPtrRef(expr, false)) |ref| {
            if (w.getUsagePtr(ref)) |u| {
                u.derefed = true;
                u.non_slice_use = true;
            }
            return;
        }
        switch (expr.get(w.tree)) {
            .paren_expr => |p| w.markDerefPtrExpr(p.operand),
            .cast => |c| if (c.kind == .lval_to_rval or (c.kind == .no_op and c.implicit)) {
                w.markDerefPtrExpr(c.operand);
            },
            .generic_expr => |g| w.markDerefPtrExpr(g.chosen),
            .generic_association_expr => |g| w.markDerefPtrExpr(g.expr),
            .generic_default_expr => |g| w.markDerefPtrExpr(g.expr),
            .add_expr, .sub_expr => |b| {
                if (b.lhs.qt(w.tree).isPointer(w.comp)) w.markDerefPtrExpr(b.lhs);
                if (b.rhs.qt(w.tree).isPointer(w.comp)) w.markDerefPtrExpr(b.rhs);
            },
            .pre_inc_expr, .post_inc_expr, .pre_dec_expr, .post_dec_expr => |u| {
                w.markDerefPtrExpr(u.operand);
            },
            .add_assign_expr, .sub_assign_expr => |b| {
                w.markDerefPtrExpr(b.lhs);
            },
            .assign_expr => |b| {
                w.markDerefPtrExpr(b.lhs);
                if (b.rhs.qt(w.tree).isPointer(w.comp)) w.markDerefPtrExpr(b.rhs);
            },
            .comma_expr => |b| w.markDerefPtrExpr(b.rhs),
            .cond_expr, .builtin_choose_expr => |c| {
                w.markDerefPtrExpr(c.then_expr);
                w.markDerefPtrExpr(c.else_expr);
            },
            .binary_cond_expr => |c| {
                w.markDerefPtrExpr(c.cond);
                w.markDerefPtrExpr(c.else_expr);
            },
            else => {},
        }
    }

    fn walkDerefBase(w: *TuWalker, base_expr: Node.Index) mem.Allocator.Error!void {
        if (w.unwrapPtrRef(base_expr, false)) |ref| {
            if (w.getUsagePtr(ref)) |u| {
                u.derefed = true;
                u.non_slice_use = true;
            }
            try w.walkPtrRefBase(base_expr, false);
        } else {
            w.markDerefPtrExpr(base_expr);
            try w.walkExpr(base_expr);
        }
    }

    fn walkStmt(w: *TuWalker, stmt: Node.Index) mem.Allocator.Error!void {
        const prev = w.expr_value_used;
        w.expr_value_used = false;
        defer w.expr_value_used = prev;
        try w.walkNode(stmt);
    }

    fn walkExpr(w: *TuWalker, expr: Node.Index) mem.Allocator.Error!void {
        const prev = w.expr_value_used;
        w.expr_value_used = true;
        defer w.expr_value_used = prev;
        try w.walkNode(expr);
    }

    fn markFnAddrTaken(w: *TuWalker, fn_decl: Node.Index) void {
        const canon = canonicalFnDecl(w.tree, fn_decl);
        if (w.result.fns.getPtr(canon)) |info| {
            info.addr_taken = true;
            info.keep_c_abi = true;
        }
    }

    fn resolveDirectCallee(w: *const TuWalker, callee: Node.Index) ?Node.Index {
        var cur = callee;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.kind == .function_to_pointer or (c.kind == .no_op and c.implicit)) {
                    cur = c.operand;
                } else return null,
                .deref_expr, .addr_of_expr => |u| cur = u.operand,
                .generic_expr => |g| cur = g.chosen,
                .generic_association_expr => |g| cur = g.expr,
                .generic_default_expr => |g| cur = g.expr,
                .decl_ref_expr => |dr| {
                    if (dr.decl.get(w.tree) == .function) {
                        // A block-scope `extern` prototype is wrapped in an
                        // `extern_local_*` struct with unrefined C ABI, not a
                        // direct call to a native-Zig TU definition.
                        if (!w.root_fn_decls.contains(dr.decl)) return null;
                        return canonicalFnDecl(w.tree, dr.decl);
                    }
                    return null;
                },
                else => return null,
            }
        }
    }

    fn isAddrOfSingleObject(w: *const TuWalker, expr: Node.Index) bool {
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.kind == .lval_to_rval or c.kind == .no_op) {
                    cur = c.operand;
                } else return false,
                .addr_of_expr => |u| {
                    const op_qt = u.operand.qt(w.tree);
                    return !op_qt.is(w.comp, .array) and !op_qt.is(w.comp, .func);
                },
                else => return false,
            }
        }
    }

    /// Returns true if `expr` is a pointer `.bitcast` originating from a Zig
    /// optional pointer source (`void *`, opaque pointer, function pointer, or
    /// optional-refined `PtrRef`), which cannot coerce to non-optional `*T`/`[*]T`.
    fn isOptionalSourceBitcast(w: *const TuWalker, expr: Node.Index) bool {
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| switch (c.kind) {
                    .lval_to_rval, .no_op => cur = c.operand,
                    .bitcast => {
                        const src_qt = c.operand.qt(w.tree);
                        if (!src_qt.isPointer(w.comp)) return false;
                        const src_child = src_qt.childType(w.comp);
                        if (src_child.is(w.comp, .void) or src_child.is(w.comp, .func) or isOpaqueOrDemotedType(w.comp, src_child, 16)) {
                            return true;
                        }
                        if (w.unwrapPtrRef(c.operand, false)) |ref| {
                            return w.getRefKind(ref).isOptional();
                        }
                        return false;
                    },
                    else => return false,
                },
                else => return false,
            }
        }
    }

    /// Returns true if `expr` may evaluate in Zig to a non-single-item pointer
    /// (`*const [N:0]u8` string literal, `[*]T` pointer arithmetic, or a
    /// compound expression containing one) that cannot coerce to `*T` or `?*T`.
    fn isNonSinglePtrExpr(w: *const TuWalker, expr: Node.Index) bool {
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| switch (c.kind) {
                    .lval_to_rval, .no_op => cur = c.operand,
                    .array_to_pointer => return w.isStringLiteralArg(cur),
                    else => return false,
                },
                .generic_expr => |g| cur = g.chosen,
                .generic_association_expr => |g| cur = g.expr,
                .generic_default_expr => |g| cur = g.expr,
                .string_literal_expr => return true,
                .add_expr,
                .sub_expr,
                .add_assign_expr,
                .sub_assign_expr,
                .pre_inc_expr,
                .post_inc_expr,
                .pre_dec_expr,
                .post_dec_expr,
                => return cur.qt(w.tree).isPointer(w.comp),
                .comma_expr => |b| cur = b.rhs,
                .assign_expr => |b| cur = b.rhs,
                .cond_expr, .builtin_choose_expr => |c| {
                    return w.isNonSinglePtrExpr(c.then_expr) or w.isNonSinglePtrExpr(c.else_expr);
                },
                .binary_cond_expr => |c| {
                    return w.isNonSinglePtrExpr(c.cond) or w.isNonSinglePtrExpr(c.else_expr);
                },
                else => return false,
            }
        }
    }

    /// Returns true if `expr` may evaluate in Zig to a single-item pointer
    /// (`*T` from `&x` or a compound expression yielding `&x`), which cannot
    /// coerce to `[*]T` or `?[*]T`.
    fn mayYieldSinglePtrExpr(w: *const TuWalker, expr: Node.Index) bool {
        if (w.isAddrOfSingleObject(expr)) return true;
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.kind == .lval_to_rval or c.kind == .no_op) {
                    cur = c.operand;
                } else return false,
                .generic_expr => |g| cur = g.chosen,
                .generic_association_expr => |g| cur = g.expr,
                .generic_default_expr => |g| cur = g.expr,
                .comma_expr => |b| cur = b.rhs,
                .assign_expr => |b| cur = b.rhs,
                .cond_expr, .builtin_choose_expr => |c| {
                    return w.mayYieldSinglePtrExpr(c.then_expr) or w.mayYieldSinglePtrExpr(c.else_expr);
                },
                .binary_cond_expr => |c| {
                    return w.mayYieldSinglePtrExpr(c.cond) or w.mayYieldSinglePtrExpr(c.else_expr);
                },
                else => return false,
            }
        }
    }

    /// Returns true if `expr` translates in Zig to a `*allowzero T` pointer —
    /// specifically taking the address of an element (or member of an element)
    /// subscripted from a `[*c]T` pointer (`&c_ptr[i]`, `&c_ptr[0]`, `&c_ptr[i].f`).
    ///
    /// Zig's `*allowzero T` cannot coerce to `*T`, `?*T`, `[*]T`, `?[*]T`, or
    /// `[]T`, so any internal helper parameter or refined local/field receiving
    /// such an expression must stay `.c_ptr` (`[*c]T`).
    fn mayYieldAllowzeroPtrExpr(w: *const TuWalker, expr: Node.Index) bool {
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.kind == .lval_to_rval or c.kind == .no_op) {
                    cur = c.operand;
                } else return false,
                .generic_expr => |g| cur = g.chosen,
                .generic_association_expr => |g| cur = g.expr,
                .generic_default_expr => |g| cur = g.expr,
                .comma_expr => |b| cur = b.rhs,
                .assign_expr => |b| cur = b.rhs,
                .cond_expr, .builtin_choose_expr => |c| {
                    return w.mayYieldAllowzeroPtrExpr(c.then_expr) or w.mayYieldAllowzeroPtrExpr(c.else_expr);
                },
                .binary_cond_expr => |c| {
                    return w.mayYieldAllowzeroPtrExpr(c.cond) or w.mayYieldAllowzeroPtrExpr(c.else_expr);
                },
                .addr_of_expr => |u| {
                    var op = u.operand;
                    while (true) {
                        switch (op.get(w.tree)) {
                            .paren_expr => |p| op = p.operand,
                            .member_access_expr => |ma| op = ma.base,
                            .array_access_expr => |aa| {
                                // Check both `aa.base` and `aa.index` to handle commuted C
                                // subscripting (`&idx[c_ptr]` as well as `&c_ptr[idx]`).
                                const sides = [2]Node.Index{ aa.base, aa.index };
                                var found_array: ?Node.Index = null;
                                for (sides) |side_init| {
                                    var side = side_init;
                                    while (true) {
                                        switch (side.get(w.tree)) {
                                            .paren_expr => |p| side = p.operand,
                                            .cast => |c| if (c.kind == .no_op and c.implicit) {
                                                side = c.operand;
                                            } else break,
                                            else => break,
                                        }
                                    }
                                    // Fixed-size array decay (`&arr[i]`, `&(arr)[i]`) yields `*T`,
                                    // never `*allowzero T`, unless the array is inside an outer `c_ptr[j]`.
                                    // Explicit casts such as `&((const int *)arr)[i]` emit `[*c]` in
                                    // `transArrayAccess`, so they DO yield `*allowzero T` and must not peel.
                                    if (side.get(w.tree) == .cast and side.get(w.tree).cast.kind == .array_to_pointer) {
                                        found_array = side.get(w.tree).cast.operand;
                                        break;
                                    }
                                    if (side.qt(w.tree).is(w.comp, .array)) {
                                        found_array = side;
                                        break;
                                    }
                                    if (w.unwrapPtrRef(side_init, false)) |base_ref| {
                                        return w.getRefKind(base_ref) == .c_ptr;
                                    }
                                    if (side_init.qt(w.tree).isPointer(w.comp)) {
                                        // Any untracked pointer subscript (`&get_ptr()[i]`, `&(p + k)[i]`)
                                        // translates with a `[*c]T` base, yielding `*allowzero T`.
                                        return true;
                                    }
                                }
                                if (found_array) |arr_op| {
                                    op = arr_op;
                                    continue;
                                }
                                return false;
                            },
                            else => return false,
                        }
                    }
                },
                else => return false,
            }
        }
    }

    fn walkQualType(w: *TuWalker, qt: aro.QualType) mem.Allocator.Error!void {
        switch (qt._index) {
            .invalid, .auto_type, .c23_auto, .declarator_combine => return,
            else => {},
        }
        try w.registerStructsInQt(qt);
        switch (qt.type(w.comp)) {
            .typeof => |to| {
                if (to.expr) |expr| {
                    const prev = w.in_typeof;
                    w.in_typeof = true;
                    defer w.in_typeof = prev;
                    try w.walkNode(expr);
                }
                try w.walkQualType(to.base);
            },
            .pointer => |p| try w.walkQualType(p.child),
            .array => |a| try w.walkQualType(a.elem),
            .vector => |v| try w.walkQualType(v.elem),
            .func => |f| {
                try w.walkQualType(f.return_type);
                for (f.params) |param| try w.walkQualType(param.qt);
            },
            .block => |b| try w.walkQualType(b.func),
            .atomic, .complex => |inner| try w.walkQualType(inner),
            else => {},
        }
    }

    fn markEscapingRef(w: *TuWalker, ref: PtrRef) void {
        if (w.getUsagePtr(ref)) |u| {
            u.flows_to_c_ptr = true;
            u.non_slice_use = true;
            if (w.in_typeof) u.in_typeof = true;
            if (w.in_sizeof) u.in_sizeof = true;
            if (w.in_bad_cast) u.bad_cast_or_escape = true;
        }
    }

    fn walkNode(w: *TuWalker, node_idx: Node.Index) mem.Allocator.Error!void {
        switch (node_idx.get(w.tree)) {
            .compound_stmt => |c| {
                for (c.body) |stmt| try w.walkStmt(stmt);
            },
            .labeled_stmt => |l| try w.walkStmt(l.body),
            .if_stmt => |if_s| {
                try w.walkBoolCond(if_s.cond);
                try w.walkStmt(if_s.then_body);
                if (if_s.else_body) |eb| try w.walkStmt(eb);
            },
            .while_stmt => |wh| {
                try w.walkBoolCond(wh.cond);
                try w.walkStmt(wh.body);
            },
            .do_while_stmt => |d| {
                try w.walkStmt(d.body);
                try w.walkBoolCond(d.cond);
            },
            .for_stmt => |f| {
                if (f.init) |init_n| try w.walkStmt(init_n);
                if (f.cond) |cond_n| try w.walkBoolCond(cond_n);
                if (f.incr) |incr_n| try w.walkStmt(incr_n);
                try w.walkStmt(f.body);
            },
            .switch_stmt => |s| {
                if (w.extractEnumOperand(s.cond)) |e_idx| {
                    if (try w.walkEnumSwitch(s, e_idx)) return;
                    w.disqualifyEnum(e_idx);
                }
                try w.walkExpr(s.cond);
                try w.walkStmt(s.body);
            },
            .case_stmt => |c| {
                try w.walkExpr(c.start);
                if (c.end) |e| try w.walkExpr(e);
                try w.walkStmt(c.body);
            },
            .default_stmt => |d| try w.walkStmt(d.body),
            .return_stmt => |r| switch (r.operand) {
                .expr => |e| {
                    if (w.current_fn) |cur_fn| {
                        if (cur_fn.get(w.tree).function.qt.get(w.comp, .func)) |fty| {
                            if (w.candidateEnumIdx(fty.return_type)) |e_idx| {
                                try w.walkExpectedEnumExpr(e, e_idx);
                                return;
                            }
                        }
                    }
                    if (!e.qt(w.tree).isPointer(w.comp)) {
                        w.markLengthRoleInExpr(e);
                    }
                    try w.walkExpr(e);
                },
                .implicit, .none => {},
            },
            .decl_stmt => |ds| {
                for (ds.decls) |d| try w.walkStmt(d);
            },
            .function => |f| {
                // Block-scope `extern` function declaration: pin any same-named
                // top-level TU definition to C ABI so callers using the block
                // prototype and callers using the top-level decl stay consistent.
                if (!w.root_fn_decls.contains(node_idx)) {
                    const fn_name = w.tree.tokSlice(f.name_tok);
                    if (w.fn_by_name.get(fn_name)) |top_decl| {
                        if (w.result.fns.getPtr(top_decl)) |info| {
                            info.keep_c_abi = true;
                        }
                    }
                    if (f.definition) |def_decl| {
                        if (w.result.fns.getPtr(def_decl)) |info| {
                            info.keep_c_abi = true;
                        }
                    }
                }
            },
            .variable => |v| {
                if (mem.eql(u8, w.tree.tokSlice(v.name_tok), "std")) w.result.has_std_identifier = true;
                try w.walkQualType(v.qt);
                if (w.tree.attr_map.getAttribute(node_idx, .cleanup)) |attr| {
                    w.markFnAddrTaken(attr.args.cleanup.function);
                }
                const is_refinable_local = w.current_fn != null and
                    (v.storage_class == .auto or v.storage_class == .register) and
                    !v.thread_local and
                    w.tree.attr_map.getAttribute(node_idx, .cleanup) == null and
                    isRefinablePointerQt(w.comp, v.qt);
                if (is_refinable_local) {
                    try w.locals.put(w.gpa, node_idx, .{
                        .owner_fn = w.current_fn.?,
                        .qt = v.qt,
                    });
                    if (v.initializer) |init_n| {
                        try w.walkAssignmentRhs(.{ .local = node_idx }, init_n);
                    }
                } else {
                    const is_local_int = w.current_fn != null and
                        (v.storage_class == .auto or v.storage_class == .register) and
                        !v.thread_local and
                        v.qt.isInt(w.comp);
                    if (is_local_int) {
                        try w.local_int_vars.put(w.gpa, node_idx, {});
                    }
                    if (v.initializer) |init_n| {
                        if (is_local_int) {
                            if (w.unwrapUsizeParamOrAlias(init_n)) |p_node| {
                                try w.usize_param_aliases.put(w.gpa, node_idx, p_node);
                            }
                        }
                        if (w.candidateEnumIdx(v.qt)) |e_idx| {
                            try w.walkExpectedEnumExpr(init_n, e_idx);
                        } else {
                            try w.walkExpr(init_n);
                        }
                    }
                }
            },
            .typedef => |td| {
                if (mem.eql(u8, w.tree.tokSlice(td.name_tok), "std")) w.result.has_std_identifier = true;
                try w.walkQualType(td.qt);
            },
            .struct_decl => |sd| try w.registerStructsInQt(sd.container_qt),
            .union_decl => |ud| try w.registerStructsInQt(ud.container_qt),
            .static_assert => |sa| {
                try w.walkExpr(sa.cond);
                if (sa.message) |m| try w.walkExpr(m);
            },
            .computed_goto_stmt => |g| try w.walkExpr(g.expr),
            .asm_stmt => |a| {
                try w.walkExpr(a.asm_str);
                for (a.outputs) |op| {
                    if (findLvalueRootDecl(w.tree, w.comp, op.expr)) |dr| {
                        if (w.params.getPtr(dr.decl)) |pm| {
                            pm.usage.mutated = true;
                            pm.usage.bad_cast_or_escape = true;
                            pm.usage.non_slice_use = true;
                        }
                        if (w.locals.getPtr(dr.decl)) |lm| {
                            lm.usage.mutated = true;
                            lm.usage.bad_cast_or_escape = true;
                            lm.usage.non_slice_use = true;
                        }
                        if (w.local_int_vars.contains(dr.decl)) {
                            try w.mutated_usize_aliases.put(w.gpa, dr.decl, {});
                        }
                    }
                    try w.walkExpr(op.expr);
                }
                for (a.inputs) |op| try w.walkExpr(op.expr);
            },

            .assign_expr => |b| {
                const value_used = w.expr_value_used;
                if (w.unwrapPtrRef(b.lhs, false)) |lhs_ref| {
                    if (w.getUsagePtr(lhs_ref)) |u| {
                        u.mutated = true;
                        u.non_slice_use = true;
                        // When an assignment expression's pointer value is used
                        // (e.g. `return (x = c);` or `(cur = cur->next)->v`),
                        // `Translator` emits a block returning the assigned value
                        // where downstream consumers expect `[*c]T`. Force both
                        // sides to stay `[*c]T`-compatible.
                        if (value_used) u.flows_to_c_ptr = true;
                    }
                    try w.walkPtrRefBase(b.lhs, false);
                    if (value_used) {
                        if (w.unwrapPtrRef(b.rhs, false)) |rhs_ref| {
                            if (w.getUsagePtr(rhs_ref)) |ru| {
                                ru.flows_to_c_ptr = true;
                                ru.non_slice_use = true;
                            }
                        }
                    }
                    try w.walkAssignmentRhs(lhs_ref, b.rhs);
                } else if (w.candidateEnumIdx(b.lhs.qt(w.tree))) |e_idx| {
                    if (findLvalueRootDecl(w.tree, w.comp, b.lhs)) |dr| {
                        if (w.params.getPtr(dr.decl)) |pm| {
                            pm.usage.mutated = true;
                        } else if (w.local_int_vars.contains(dr.decl)) {
                            try w.mutated_usize_aliases.put(w.gpa, dr.decl, {});
                        }
                    }
                    try w.walkEnumLvalue(b.lhs);
                    try w.walkExpectedEnumExpr(b.rhs, e_idx);
                } else {
                    var seeded_alias = false;
                    var lhs_cur = b.lhs;
                    while (lhs_cur.get(w.tree) == .paren_expr) lhs_cur = lhs_cur.get(w.tree).paren_expr.operand;
                    if (w.current_fn != null and lhs_cur.get(w.tree) == .decl_ref_expr) {
                        const dr = lhs_cur.get(w.tree).decl_ref_expr;
                        if (w.local_int_vars.contains(dr.decl) and
                            !w.usize_param_aliases.contains(dr.decl) and
                            !w.mutated_usize_aliases.contains(dr.decl))
                        {
                            if (w.unwrapUsizeParamOrAlias(b.rhs)) |p_node| {
                                try w.usize_param_aliases.put(w.gpa, dr.decl, p_node);
                                seeded_alias = true;
                            }
                        }
                    }
                    if (findLvalueRootDecl(w.tree, w.comp, b.lhs)) |dr| {
                        if (w.params.getPtr(dr.decl)) |pm| {
                            pm.usage.mutated = true;
                        } else if (!seeded_alias and w.local_int_vars.contains(dr.decl)) {
                            try w.mutated_usize_aliases.put(w.gpa, dr.decl, {});
                        }
                    }
                    try w.walkExpr(b.lhs);
                    try w.walkExpr(b.rhs);
                }
            },

            .add_assign_expr, .sub_assign_expr => |b| {
                if (w.unwrapPtrRef(b.lhs, false)) |lhs_ref| {
                    if (w.getUsagePtr(lhs_ref)) |u| {
                        u.mutated = true;
                        u.ptr_arith = true;
                        u.non_slice_use = true;
                    }
                    try w.walkPtrRefBase(b.lhs, false);
                    try w.walkExpr(b.rhs);
                } else {
                    if (findLvalueRootDecl(w.tree, w.comp, b.lhs)) |dr| {
                        if (w.params.getPtr(dr.decl)) |pm| {
                            pm.usage.mutated = true;
                        } else if (w.local_int_vars.contains(dr.decl)) {
                            try w.mutated_usize_aliases.put(w.gpa, dr.decl, {});
                        }
                    }
                    try w.walkExpr(b.lhs);
                    try w.walkExpr(b.rhs);
                }
            },

            .mul_assign_expr,
            .div_assign_expr,
            .mod_assign_expr,
            .shl_assign_expr,
            .shr_assign_expr,
            .bit_and_assign_expr,
            .bit_xor_assign_expr,
            .bit_or_assign_expr,
            => |b| {
                if (findLvalueRootDecl(w.tree, w.comp, b.lhs)) |dr| {
                    if (w.params.getPtr(dr.decl)) |pm| {
                        pm.usage.mutated = true;
                    } else if (w.local_int_vars.contains(dr.decl)) {
                        try w.mutated_usize_aliases.put(w.gpa, dr.decl, {});
                    }
                }
                try w.walkExpr(b.lhs);
                try w.walkExpr(b.rhs);
            },

            .pre_inc_expr, .pre_dec_expr, .post_inc_expr, .post_dec_expr => |u| {
                if (w.unwrapPtrRef(u.operand, false)) |ref| {
                    if (w.getUsagePtr(ref)) |usage| {
                        usage.mutated = true;
                        usage.ptr_arith = true;
                        usage.non_slice_use = true;
                    }
                    try w.walkPtrRefBase(u.operand, false);
                } else {
                    if (findLvalueRootDecl(w.tree, w.comp, u.operand)) |dr| {
                        if (w.params.getPtr(dr.decl)) |pm| {
                            pm.usage.mutated = true;
                        } else if (w.local_int_vars.contains(dr.decl)) {
                            try w.mutated_usize_aliases.put(w.gpa, dr.decl, {});
                        }
                    }
                    try w.walkExpr(u.operand);
                }
            },

            .addr_of_expr => |u| {
                // Taking `&s.regular_field` or `&p->regular_field` on a `pure_packed`
                // bitfield struct would yield a bit-aligned Zig pointer (`*align(N:B:W) T`)
                // instead of `*T` / `[*c]T`; record it to downgrade to `mixed_extern`.
                {
                    var ao_cur = u.operand;
                    while (ao_cur.get(w.tree) == .paren_expr) ao_cur = ao_cur.get(w.tree).paren_expr.operand;
                    const rec_qt_opt: ?aro.QualType = switch (ao_cur.get(w.tree)) {
                        .member_access_expr => |ma| ma.base.qt(w.tree).base(w.comp).qt.unqualified(),
                        .member_access_ptr_expr => |ma| ma.base.qt(w.tree).childType(w.comp).base(w.comp).qt.unqualified(),
                        else => null,
                    };
                    if (rec_qt_opt) |r_qt| {
                        const r_idx = @backingInt(r_qt._index);
                        if (w.result.bitfield_layouts.get(r_idx)) |bf| {
                            if (bf.kind == .pure_packed) {
                                try w.addr_taken_packed_structs.put(w.gpa, r_idx, r_qt);
                            }
                        }
                    }
                }
                if (w.unwrapPtrRef(u.operand, false)) |ref| {
                    if (w.getUsagePtr(ref)) |usage| {
                        usage.addr_taken = true;
                        usage.bad_cast_or_escape = true;
                        usage.non_slice_use = true;
                    }
                    try w.walkPtrRefBase(u.operand, false);
                } else {
                    // Taking `&data[idx]` (especially one-past-the-end `&data[len]`)
                    // is valid on `[*c]T`/`[*]T` in Zig but panics on `[]T` slices.
                    var op_cur = u.operand;
                    while (op_cur.get(w.tree) == .paren_expr) op_cur = op_cur.get(w.tree).paren_expr.operand;
                    if (op_cur.get(w.tree) == .array_access_expr) {
                        const aa = op_cur.get(w.tree).array_access_expr;
                        if (w.unwrapPtrRef(aa.base, false)) |arr_ref| {
                            if (w.getUsagePtr(arr_ref)) |arr_u| {
                                arr_u.non_slice_use = true;
                            }
                        }
                    }
                    if (findLvalueRootDecl(w.tree, w.comp, u.operand)) |dr| {
                        if (w.params.getPtr(dr.decl)) |pm| {
                            pm.usage.addr_taken = true;
                        } else if (w.local_int_vars.contains(dr.decl)) {
                            try w.mutated_usize_aliases.put(w.gpa, dr.decl, {});
                        }
                    }
                    if (w.candidateEnumIdx(u.operand.qt(w.tree)) != null) {
                        try w.walkEnumLvalue(u.operand);
                    } else {
                        try w.walkExpr(u.operand);
                    }
                }
            },

            .deref_expr => |u| {
                if (w.candidateEnumIdx(u.qt)) |e_idx| w.disqualifyEnum(e_idx);
                try w.recordDerefOffsetIndexUse(u.operand);
                try w.walkDerefBase(u.operand);
            },

            .member_access_ptr_expr => |ma| {
                if (w.candidateEnumIdx(ma.qt)) |e_idx| w.disqualifyEnum(e_idx);
                try w.recordDerefOffsetIndexUse(ma.base);
                const fk = FieldKey.init(ma.base.qt(w.tree).childType(w.comp).base(w.comp).qt, ma.member_index);
                if (w.fields.contains(fk)) {
                    w.markEscapingRef(.{ .field = fk });
                }
                try w.walkDerefBase(ma.base);
            },

            .member_access_expr => |ma| {
                if (w.candidateEnumIdx(ma.qt)) |e_idx| w.disqualifyEnum(e_idx);
                const fk = FieldKey.init(ma.base.qt(w.tree).base(w.comp).qt, ma.member_index);
                if (w.fields.contains(fk)) {
                    w.markEscapingRef(.{ .field = fk });
                }
                try w.walkExpr(ma.base);
            },

            .array_access_expr => |aa| {
                if (w.candidateEnumIdx(aa.qt)) |e_idx| w.disqualifyEnum(e_idx);
                try w.recordArrayIndexUse(aa.index);
                try w.recordArrayIndexUse(aa.base);
                const base_node = aa.base.get(w.tree);
                if (base_node == .cast and base_node.cast.kind == .array_to_pointer) {
                    try w.walkExpr(base_node.cast.operand);
                    try w.walkArrayIndexExpr(aa.index);
                } else if (w.unwrapPtrRef(aa.base, false)) |ref| {
                    if (w.getUsagePtr(ref)) |u| {
                        u.indexed = true;
                        if (w.tree.value_map.get(aa.index)) |val| {
                            if (val.compare(.lt, .zero, w.comp)) {
                                u.neg_indexed = true;
                                u.non_slice_use = true;
                            }
                        } else if (zigSignedness(w.comp, aa.index.qt(w.tree)) == .signed) {
                            u.signed_var_indexed = true;
                        }
                    }
                    try w.walkPtrRefBase(aa.base, false);
                    try w.walkArrayIndexExpr(aa.index);
                } else {
                    try w.walkExpr(aa.base);
                    try w.walkArrayIndexExpr(aa.index);
                }
            },

            .equal_expr, .not_equal_expr => |b| {
                const is_eq = node_idx.get(w.tree) == .equal_expr;
                if (matchMemcmpZeroCmp(w.tree, w.comp, b.lhs, b.rhs, is_eq)) |mc| {
                    try w.walkLiftableStdlibBytePtr(mc.a.expr);
                    try w.walkLiftableStdlibBytePtr(mc.b.expr);
                    w.markLengthRoleInExpr(mc.len_expr);
                    try w.walkExpr(mc.len_expr);
                    return;
                }
                const lhs_e = w.extractEnumOperand(b.lhs);
                const rhs_e = w.extractEnumOperand(b.rhs);
                if (lhs_e != null or rhs_e != null) {
                    if (lhs_e != null and lhs_e == rhs_e) {
                        try w.walkExpectedEnumExpr(b.lhs, lhs_e.?);
                        try w.walkExpectedEnumExpr(b.rhs, rhs_e.?);
                        return;
                    }
                    if (lhs_e) |e| w.disqualifyEnum(e);
                    if (rhs_e) |e| w.disqualifyEnum(e);
                }
                const lhs_null = mayYieldNullPointerExpr(w.tree, w.comp, b.lhs);
                const rhs_null = mayYieldNullPointerExpr(w.tree, w.comp, b.rhs);
                if (lhs_null != rhs_null) {
                    const null_side = if (lhs_null) b.lhs else b.rhs;
                    const other = if (lhs_null) b.rhs else b.lhs;
                    if (!isNullPointerExpr(w.tree, w.comp, null_side)) {
                        try w.walkExpr(null_side);
                    }
                    if (w.unwrapPtrRef(other, true)) |ref| {
                        if (w.getUsagePtr(ref)) |u| {
                            u.null_checked = true;
                        }
                        try w.walkPtrRefBase(other, true);
                    } else {
                        try w.walkExpr(other);
                    }
                } else if (b.lhs.qt(w.tree).isPointer(w.comp) and b.rhs.qt(w.tree).isPointer(w.comp)) {
                    const lhs_ref = w.unwrapPtrRef(b.lhs, false);
                    const rhs_ref = w.unwrapPtrRef(b.rhs, false);
                    if (lhs_ref != null and rhs_ref != null) {
                        if (w.getUsagePtr(lhs_ref.?)) |u| u.non_slice_use = true;
                        if (w.getUsagePtr(rhs_ref.?)) |u| u.non_slice_use = true;
                        try w.eq_constraints.append(w.gpa, .{ .a = lhs_ref.?, .b = rhs_ref.? });
                        try w.walkPtrRefBase(b.lhs, false);
                        try w.walkPtrRefBase(b.rhs, false);
                    } else {
                        try w.walkExpr(b.lhs);
                        try w.walkExpr(b.rhs);
                    }
                } else {
                    if (!w.in_array_index) {
                        w.markLengthRoleInExpr(b.lhs);
                        w.markLengthRoleInExpr(b.rhs);
                    }
                    try w.walkExpr(b.lhs);
                    try w.walkExpr(b.rhs);
                }
            },

            .less_than_expr, .less_than_equal_expr, .greater_than_expr, .greater_than_equal_expr => |b| {
                // Zig forbids relational pointer comparisons (`<`, `<=`, `>`, `>=`) on
                // `*T`, `?*T`, `[*]T`, `?[*]T`, and `[]T` — only `[*c]T` supports them.
                if (b.lhs.qt(w.tree).isPointer(w.comp) or b.rhs.qt(w.tree).isPointer(w.comp)) {
                    const prev = w.in_bad_cast;
                    w.in_bad_cast = true;
                    defer w.in_bad_cast = prev;
                    try w.walkExpr(b.lhs);
                    try w.walkExpr(b.rhs);
                } else {
                    if (!w.in_array_index) {
                        w.markLengthRoleInExpr(b.lhs);
                        w.markLengthRoleInExpr(b.rhs);
                    }
                    try w.walkExpr(b.lhs);
                    try w.walkExpr(b.rhs);
                }
            },

            .add_expr, .sub_expr => |b| {
                const lhs_ptr = b.lhs.qt(w.tree).isPointer(w.comp);
                const rhs_ptr = b.rhs.qt(w.tree).isPointer(w.comp);
                if (lhs_ptr or rhs_ptr) {
                    if (lhs_ptr) {
                        if (w.unwrapPtrRef(b.lhs, false)) |ref| {
                            if (w.getUsagePtr(ref)) |u| {
                                u.ptr_arith = true;
                                u.non_slice_use = true;
                            }
                            try w.walkPtrRefBase(b.lhs, false);
                        } else {
                            try w.walkExpr(b.lhs);
                        }
                    } else {
                        try w.walkExpr(b.lhs);
                    }
                    if (rhs_ptr) {
                        if (w.unwrapPtrRef(b.rhs, false)) |ref| {
                            if (w.getUsagePtr(ref)) |u| {
                                u.ptr_arith = true;
                                u.non_slice_use = true;
                            }
                            try w.walkPtrRefBase(b.rhs, false);
                        } else {
                            try w.walkExpr(b.rhs);
                        }
                    } else {
                        try w.walkExpr(b.rhs);
                    }
                } else {
                    if (!w.in_array_index and node_idx.get(w.tree) == .sub_expr) {
                        if (w.unwrapUsizeParamOrAlias(b.lhs) != null) w.markLengthRoleInExpr(b.lhs);
                        if (w.unwrapUsizeParamOrAlias(b.rhs) != null) w.markLengthRoleInExpr(b.rhs);
                    }
                    try w.walkExpr(b.lhs);
                    try w.walkExpr(b.rhs);
                }
            },

            .bool_not_expr => |u| {
                if (matchNotMemcmp(w.tree, w.comp, u.operand)) |mc| {
                    try w.walkLiftableStdlibBytePtr(mc.a.expr);
                    try w.walkLiftableStdlibBytePtr(mc.b.expr);
                    w.markLengthRoleInExpr(mc.len_expr);
                    try w.walkExpr(mc.len_expr);
                    return;
                }
                try w.walkBoolCond(u.operand);
            },
            .bool_and_expr, .bool_or_expr => |b| {
                try w.walkBoolCond(b.lhs);
                try w.walkBoolCond(b.rhs);
            },

            .cast => |c| {
                try w.walkQualType(c.qt);
                if (c.kind != .lval_to_rval and !(c.kind == .no_op and c.implicit)) {
                    if (w.candidateEnumIdx(c.qt)) |e_idx| w.disqualifyEnum(e_idx);
                    if (w.candidateEnumIdx(c.operand.qt(w.tree))) |e_idx| w.disqualifyEnum(e_idx);
                }
                switch (c.kind) {
                    .pointer_to_bool => {
                        if (w.unwrapPtrRef(c.operand, false)) |ref| {
                            if (w.getUsagePtr(ref)) |u| {
                                u.null_checked = true;
                            }
                            try w.walkPtrRefBase(c.operand, false);
                        } else {
                            try w.walkExpr(c.operand);
                        }
                    },
                    .lval_to_rval => try w.walkExpr(c.operand),
                    .no_op => {
                        if (c.implicit) {
                            try w.walkNode(c.operand);
                        } else {
                            const prev = w.in_bad_cast;
                            w.in_bad_cast = true;
                            defer w.in_bad_cast = prev;
                            try w.walkExpr(c.operand);
                        }
                    },
                    .bitcast, .pointer_to_int => {
                        const prev = w.in_bad_cast;
                        w.in_bad_cast = true;
                        defer w.in_bad_cast = prev;
                        try w.walkExpr(c.operand);
                    },
                    .to_void => try w.walkStmt(c.operand),
                    .array_to_pointer => {
                        if (findLvalueRootDecl(w.tree, w.comp, c.operand)) |dr| {
                            if (w.params.getPtr(dr.decl)) |pm| pm.usage.addr_taken = true;
                        }
                        try w.walkExpr(c.operand);
                    },
                    else => try w.walkExpr(c.operand),
                }
            },

            .call_expr => |call| {
                const direct_callee = w.resolveDirectCallee(call.callee);
                if (direct_callee == null) {
                    try w.walkExpr(call.callee);
                }

                // Check for liftable extern C stdlib calls (`memcpy`, `memmove`,
                // `memset`, `strlen`) so byte pointers refine cleanly instead of
                // being pinned to `[*c]u8` by `void *` implicit bitcasts.
                if (direct_callee) |c_fn| {
                    if (matchExternStdlibFn(w.tree, w.comp, c_fn)) |std_fn| {
                        switch (std_fn) {
                            .memcpy, .memmove => {
                                if (!w.expr_value_used and call.args.len == 3) {
                                    const dst_bp = unwrapStdlibBytePtr(w.tree, w.comp, call.args[0]);
                                    const src_bp = unwrapStdlibBytePtr(w.tree, w.comp, call.args[1]);
                                    if (dst_bp != null and src_bp != null and dst_bp.?.is_signed_char == src_bp.?.is_signed_char) {
                                        try w.walkLiftableStdlibBytePtr(dst_bp.?.expr);
                                        try w.walkLiftableStdlibBytePtr(src_bp.?.expr);
                                        w.markLengthRoleInExpr(call.args[2]);
                                        try w.walkExpr(call.args[2]);
                                        return;
                                    }
                                    // Typed `memcpy`/`memmove(dst, src, sizeof(T))` or `n * sizeof(T)`.
                                    if (unwrapStdlibTypedPtr(w.tree, w.comp, call.args[0], false)) |dst_tp| {
                                        if (unwrapStdlibTypedPtr(w.tree, w.comp, call.args[1], true)) |src_tp| {
                                            if (dst_tp.elem_qt.unqualified().eql(src_tp.elem_qt.unqualified(), w.comp)) {
                                                const elem_sz = dst_tp.elem_qt.sizeof(w.comp);
                                                if (matchTypedByteCount(w.tree, w.comp, call.args[2], elem_sz)) |cnt| {
                                                    switch (cnt) {
                                                        .single => if (dst_tp.fixed_array_expr == null and src_tp.fixed_array_expr == null) {
                                                            try w.walkDerefBase(dst_tp.expr);
                                                            try w.walkDerefBase(src_tp.expr);
                                                            try w.walkExpr(call.args[2]);
                                                            return;
                                                        } else {
                                                            try w.walkLiftableStdlibBytePtr(dst_tp.expr);
                                                            try w.walkLiftableStdlibBytePtr(src_tp.expr);
                                                            try w.walkExpr(call.args[2]);
                                                            return;
                                                        },
                                                        .const_count => {
                                                            try w.walkLiftableStdlibBytePtr(dst_tp.expr);
                                                            try w.walkLiftableStdlibBytePtr(src_tp.expr);
                                                            try w.walkExpr(call.args[2]);
                                                            return;
                                                        },
                                                        .expr => |count_expr| {
                                                            try w.walkLiftableStdlibBytePtr(dst_tp.expr);
                                                            try w.walkLiftableStdlibBytePtr(src_tp.expr);
                                                            w.markLengthRoleInExpr(count_expr);
                                                            try w.walkExpr(count_expr);
                                                            return;
                                                        },
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            },
                            .memset => {
                                if (!w.expr_value_used and call.args.len == 3) {
                                    if (unwrapStdlibBytePtr(w.tree, w.comp, call.args[0])) |dst_bp| {
                                        if (!dst_bp.is_signed_char) {
                                            try w.walkLiftableStdlibBytePtr(dst_bp.expr);
                                            try w.walkExpr(call.args[1]);
                                            w.markLengthRoleInExpr(call.args[2]);
                                            try w.walkExpr(call.args[2]);
                                            return;
                                        }
                                    }
                                    // Typed zero-`memset(p, 0, sizeof(*p))` or `memset(arr, 0, sizeof(arr))`.
                                    if (isZeroIntConst(w.tree, w.comp, call.args[1])) {
                                        if (unwrapStdlibTypedPtr(w.tree, w.comp, call.args[0], false)) |dst_tp| {
                                            if (dst_tp.fixed_array_expr) |arr_e| {
                                                const arr_qt = dst_tp.fixed_array_qt.?;
                                                if (isZeroInitSafeQt(w.comp, arr_qt) and !arr_qt.@"const") {
                                                    if (evalConstU64(w.tree, w.comp, call.args[2])) |bytes| {
                                                        if (bytes == arr_qt.sizeof(w.comp)) {
                                                            try w.walkExpr(arr_e);
                                                            return;
                                                        }
                                                    }
                                                }
                                            }
                                            if (isZeroInitSafeQt(w.comp, dst_tp.elem_qt)) {
                                                if (evalConstU64(w.tree, w.comp, call.args[2])) |bytes| {
                                                    if (bytes == dst_tp.elem_qt.sizeof(w.comp)) {
                                                        try w.walkDerefBase(dst_tp.expr);
                                                        return;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            },
                            .strlen => {
                                if (call.args.len == 1) {
                                    if (w.unwrapPtrRef(call.args[0], false)) |ref| {
                                        if (w.getUsagePtr(ref)) |u| {
                                            u.flows_to_c_ptr = true;
                                            u.non_slice_use = true;
                                        }
                                        try w.walkPtrRefBase(call.args[0], false);
                                    } else {
                                        try w.walkExpr(call.args[0]);
                                    }
                                    return;
                                }
                            },
                            .memcmp => {},
                        }
                    }
                }

                const callee_qt = call.callee.qt(w.tree);
                const callee_func_ty: ?aro.TypeStore.Type.Func = blk_fty: {
                    const f_qt = if (callee_qt.get(w.comp, .pointer)) |p| p.child else callee_qt;
                    break :blk_fty f_qt.get(w.comp, .func);
                };

                const tu_callee: ?Node.Index = if (direct_callee) |c_fn|
                    if (w.result.fns.get(c_fn)) |info| (if (!info.keep_c_abi) c_fn else null) else null
                else
                    null;

                if (tu_callee) |callee_fn| {
                    try w.call_sites.append(w.gpa, .{
                        .caller_fn = w.current_fn,
                        .callee_fn = callee_fn,
                        .args = call.args,
                    });
                    for (call.args, 0..) |arg, ai| {
                        if (w.unwrapPtrRef(arg, false)) |ref| {
                            if (w.getUsagePtr(ref)) |u| {
                                u.passed_to_tu_callee = true;
                                // Check if `(param[k], param[k+1])` is passed together
                                // to the callee, qualifying `param[k]` as a forwarded slice.
                                if (ref == .param and ai + 1 < call.args.len) {
                                    if (w.params.get(ref.param)) |pm| {
                                        if (w.isParamRefAt(call.args[ai + 1], pm.owner_fn, pm.param_idx + 1)) {
                                            u.passed_with_paired_len = true;
                                        }
                                    }
                                }
                            }
                            try w.walkPtrRefBase(arg, false);
                        } else if (callee_func_ty != null and ai < callee_func_ty.?.params.len) {
                            if (w.candidateEnumIdx(callee_func_ty.?.params[ai].qt)) |e_idx| {
                                try w.walkExpectedEnumExpr(arg, e_idx);
                            } else {
                                try w.walkExpr(arg);
                            }
                        } else {
                            try w.walkExpr(arg);
                        }
                    }
                } else {
                    for (call.args, 0..) |arg, ai| {
                        if (callee_func_ty != null and ai < callee_func_ty.?.params.len) {
                            if (w.candidateEnumIdx(callee_func_ty.?.params[ai].qt)) |e_idx| {
                                try w.walkExpectedEnumExpr(arg, e_idx);
                                continue;
                            }
                        }
                        try w.walkExpr(arg);
                    }
                }
            },

            .enumeration_ref => |er| {
                // Reached outside any verified same-enum context: disqualify!
                if (w.enum_field_to_enum.get(er.decl)) |e_idx| {
                    w.disqualifyEnum(e_idx);
                }
            },

            .decl_ref_expr => |dr| {
                if (w.candidateEnumIdx(dr.qt)) |e_idx| w.disqualifyEnum(e_idx);
                if (dr.decl.get(w.tree) == .function) {
                    w.markFnAddrTaken(dr.decl);
                } else if (w.params.getPtr(dr.decl)) |pm| {
                    if (w.in_typeof) pm.usage.in_typeof = true;
                    if (w.in_sizeof) pm.usage.in_sizeof = true;
                    if (pm.is_refinable_ptr) {
                        w.markEscapingRef(.{ .param = dr.decl });
                    }
                } else if (w.locals.contains(dr.decl)) {
                    w.markEscapingRef(.{ .local = dr.decl });
                }
            },

            .struct_init_expr => |si| {
                const rec_base = node_idx.qt(w.tree).base(w.comp);
                const rec_qt = rec_base.qt;
                const rec_fields = if (rec_base.type == .@"struct") rec_base.type.@"struct".fields else &.{};
                for (si.items, 0..) |item, fi| {
                    const fk = FieldKey.init(rec_qt, @intCast(fi));
                    if (w.fields.contains(fk)) {
                        try w.walkAssignmentRhs(.{ .field = fk }, item);
                    } else if (fi < rec_fields.len and w.candidateEnumIdx(rec_fields[fi].qt) != null) {
                        try w.walkExpectedEnumExpr(item, w.candidateEnumIdx(rec_fields[fi].qt).?);
                    } else {
                        try w.walkExpr(item);
                    }
                }
            },
            .array_init_expr => |ai| {
                const elem_enum = if (node_idx.qt(w.tree).get(w.comp, .array)) |arr|
                    w.candidateEnumIdx(arr.elem)
                else
                    null;
                for (ai.items) |item| {
                    if (elem_enum) |e_idx| {
                        try w.walkExpectedEnumExpr(item, e_idx);
                    } else {
                        try w.walkExpr(item);
                    }
                }
            },
            .union_init_expr => |ui| {
                if (ui.initializer) |init_n| try w.walkExpr(init_n);
            },
            .sizeof_expr, .alignof_expr => |ti| {
                if (ti.expr) |inner| {
                    const prev = w.in_sizeof;
                    w.in_sizeof = true;
                    defer w.in_sizeof = prev;
                    if (w.candidateEnumIdx(inner.qt(w.tree))) |e_idx| {
                        try w.walkExpectedEnumExpr(inner, e_idx);
                    } else {
                        try w.walkExpr(inner);
                    }
                } else {
                    try w.walkQualType(ti.operand_qt);
                }
            },
            .binary_cond_expr, .cond_expr, .builtin_choose_expr => |c| {
                try w.walkBoolCond(c.cond);
                try w.walkNode(c.then_expr);
                try w.walkNode(c.else_expr);
            },
            .builtin_call_expr => |call| {
                for (call.args) |arg| try w.walkExpr(arg);
            },
            .builtin_convertvector => |cv| {
                try w.walkQualType(cv.dest_qt);
                try w.walkExpr(cv.operand);
            },
            .builtin_types_compatible_p => |tc| {
                try w.walkQualType(tc.lhs);
                try w.walkQualType(tc.rhs);
            },
            .builtin_shufflevector => |sv| {
                try w.walkExpr(sv.lhs);
                try w.walkExpr(sv.rhs);
                for (sv.indexes) |idx| try w.walkExpr(idx);
            },
            .compound_literal_expr => |cl| {
                try w.walkQualType(cl.qt);
                try w.walkExpr(cl.initializer);
            },
            .generic_expr => |g| try w.walkNode(g.chosen),
            .generic_association_expr => |g| {
                try w.walkQualType(g.association_qt);
                try w.walkNode(g.expr);
            },
            .generic_default_expr => |g| try w.walkNode(g.expr),
            .stmt_expr => |se| {
                if (se.operand.get(w.tree) == .compound_stmt) {
                    const body = se.operand.get(w.tree).compound_stmt.body;
                    for (body, 0..) |s, si| {
                        if (si + 1 == body.len and w.expr_value_used) {
                            try w.walkExpr(s);
                        } else {
                            try w.walkStmt(s);
                        }
                    }
                } else {
                    try w.walkNode(se.operand);
                }
            },
            .comma_expr => |b| {
                try w.walkStmt(b.lhs);
                try w.walkNode(b.rhs);
            },
            .bit_and_expr,
            .shr_expr,
            .div_expr,
            .mod_expr,
            => |b| {
                if (!w.in_array_index) {
                    if (w.unwrapUsizeParamOrAlias(b.lhs) != null) w.markLengthRoleInExpr(b.lhs);
                    if (w.unwrapUsizeParamOrAlias(b.rhs) != null) w.markLengthRoleInExpr(b.rhs);
                }
                try w.walkExpr(b.lhs);
                try w.walkExpr(b.rhs);
            },
            .bit_or_expr,
            .bit_xor_expr,
            .shl_expr,
            .mul_expr,
            => |b| {
                try w.walkExpr(b.lhs);
                try w.walkExpr(b.rhs);
            },
            .paren_expr => |u| try w.walkNode(u.operand),
            .plus_expr,
            .negate_expr,
            .bit_not_expr,
            .imag_expr,
            .real_expr,
            .imaginary_literal,
            .compound_assign_dummy_expr,
            .cond_dummy_expr,
            => |u| try w.walkExpr(u.operand),
            else => {},
        }
    }

    fn walkLiftableStdlibBytePtr(w: *TuWalker, ptr_expr: Node.Index) mem.Allocator.Error!void {
        if (w.unwrapPtrRef(ptr_expr, false)) |ref| {
            if (w.getUsagePtr(ref)) |u| {
                u.indexed = true;
            }
            try w.walkPtrRefBase(ptr_expr, false);
        } else {
            try w.walkExpr(ptr_expr);
        }
    }

    /// Extracts the owning candidate enum index from `expr`, unwrapping parens,
    /// implicit `lval_to_rval` / `no_op`, and C's implicit enum<->int promotion
    /// casts inserted by Aro around `==`, `!=`, and `switch`.
    fn extractEnumOperand(w: *const TuWalker, expr: Node.Index) ?u32 {
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .generic_expr => |g| cur = g.chosen,
                .generic_association_expr => |g| cur = g.expr,
                .generic_default_expr => |g| cur = g.expr,
                .cast => |c| switch (c.kind) {
                    .lval_to_rval => cur = c.operand,
                    .no_op => if (c.implicit) {
                        cur = c.operand;
                    } else return null,
                    .int_cast => if (c.implicit) {
                        // Implicit `Enum -> int` promotion or `enumerator(int) -> Enum`.
                        if (w.candidateEnumIdx(c.operand.qt(w.tree))) |e_idx| return e_idx;
                        if (w.candidateEnumIdx(c.qt) != null) {
                            cur = c.operand;
                            continue;
                        }
                        return null;
                    } else return null,
                    else => return null,
                },
                .enumeration_ref => |er| {
                    const idx = w.enum_field_to_enum.get(er.decl) orelse return null;
                    if (w.enum_candidates.get(idx)) |cand| {
                        if (!cand.disqualified) return idx;
                    }
                    return null;
                },
                else => return w.candidateEnumIdx(cur.qt(w.tree)),
            }
        }
    }

    fn walkEnumLvalue(w: *TuWalker, expr: Node.Index) mem.Allocator.Error!void {
        switch (expr.get(w.tree)) {
            .paren_expr => |p| try w.walkEnumLvalue(p.operand),
            .decl_ref_expr => {},
            .member_access_expr => |ma| try w.walkExpr(ma.base),
            .member_access_ptr_expr => |ma| {
                try w.recordDerefOffsetIndexUse(ma.base);
                try w.walkDerefBase(ma.base);
            },
            .deref_expr => |u| {
                try w.recordDerefOffsetIndexUse(u.operand);
                try w.walkDerefBase(u.operand);
            },
            .array_access_expr => |aa| {
                try w.recordArrayIndexUse(aa.index);
                try w.recordArrayIndexUse(aa.base);
                const base_node = aa.base.get(w.tree);
                if (base_node == .cast and base_node.cast.kind == .array_to_pointer) {
                    try w.walkExpr(base_node.cast.operand);
                    try w.walkArrayIndexExpr(aa.index);
                } else if (w.unwrapPtrRef(aa.base, false)) |ref| {
                    if (w.getUsagePtr(ref)) |u| {
                        u.indexed = true;
                        if (w.tree.value_map.get(aa.index)) |val| {
                            if (val.compare(.lt, .zero, w.comp)) {
                                u.neg_indexed = true;
                                u.non_slice_use = true;
                            }
                        } else if (zigSignedness(w.comp, aa.index.qt(w.tree)) == .signed) {
                            u.signed_var_indexed = true;
                        }
                    }
                    try w.walkPtrRefBase(aa.base, false);
                    try w.walkArrayIndexExpr(aa.index);
                } else {
                    try w.walkExpr(aa.base);
                    try w.walkArrayIndexExpr(aa.index);
                }
            },
            else => try w.walkExpr(expr),
        }
    }

    /// Walks an expression in a typed context expecting candidate enum
    /// `expected_enum` (return, var init, assignment RHS, typed call arg,
    /// struct/array init, same-enum `==`/`!=`). Whitelists matching
    /// `.enumeration_ref` nodes and disqualifies `expected_enum` if any
    /// non-enum integer or different enum flows into this context.
    fn walkExpectedEnumExpr(w: *TuWalker, expr: Node.Index, expected_enum: u32) mem.Allocator.Error!void {
        switch (expr.get(w.tree)) {
            .paren_expr => |p| try w.walkExpectedEnumExpr(p.operand, expected_enum),
            .generic_expr => |g| try w.walkExpectedEnumExpr(g.chosen, expected_enum),
            .generic_association_expr => |g| try w.walkExpectedEnumExpr(g.expr, expected_enum),
            .generic_default_expr => |g| try w.walkExpectedEnumExpr(g.expr, expected_enum),
            .default_init_expr => return,
            .cast => |c| {
                switch (c.kind) {
                    .lval_to_rval => try w.walkExpectedEnumExpr(c.operand, expected_enum),
                    .no_op => if (c.implicit) {
                        try w.walkExpectedEnumExpr(c.operand, expected_enum);
                    } else {
                        w.disqualifyEnum(expected_enum);
                        try w.walkExpr(expr);
                    },
                    .int_cast => if (c.implicit and
                        (w.candidateEnumIdx(c.qt) == expected_enum or w.candidateEnumIdx(c.operand.qt(w.tree)) == expected_enum))
                    {
                        try w.walkExpectedEnumExpr(c.operand, expected_enum);
                    } else {
                        w.disqualifyEnum(expected_enum);
                        try w.walkExpr(expr);
                    },
                    else => {
                        w.disqualifyEnum(expected_enum);
                        try w.walkExpr(expr);
                    },
                }
            },
            .enumeration_ref => |er| {
                if (w.enum_field_to_enum.get(er.decl) == expected_enum) {
                    try w.allowed_enum_refs.put(w.gpa, expr, {});
                } else {
                    w.disqualifyEnum(expected_enum);
                    if (w.enum_field_to_enum.get(er.decl)) |other_e| w.disqualifyEnum(other_e);
                }
            },
            .cond_expr, .builtin_choose_expr => |c| {
                try w.walkBoolCond(c.cond);
                try w.walkExpectedEnumExpr(c.then_expr, expected_enum);
                try w.walkExpectedEnumExpr(c.else_expr, expected_enum);
            },
            .comma_expr => |b| {
                try w.walkStmt(b.lhs);
                try w.walkExpectedEnumExpr(b.rhs, expected_enum);
            },
            .decl_ref_expr => |dr| {
                if (w.candidateEnumIdx(dr.qt) == expected_enum) return;
                w.disqualifyEnum(expected_enum);
                try w.walkExpr(expr);
            },
            .member_access_expr => |ma| {
                if (w.candidateEnumIdx(ma.qt) == expected_enum) {
                    try w.walkExpr(ma.base);
                } else {
                    w.disqualifyEnum(expected_enum);
                    try w.walkExpr(expr);
                }
            },
            .member_access_ptr_expr => |ma| {
                if (w.candidateEnumIdx(ma.qt) == expected_enum) {
                    try w.walkDerefBase(ma.base);
                } else {
                    w.disqualifyEnum(expected_enum);
                    try w.walkExpr(expr);
                }
            },
            .deref_expr => |u| {
                if (w.candidateEnumIdx(u.qt) == expected_enum) {
                    try w.walkDerefBase(u.operand);
                } else {
                    w.disqualifyEnum(expected_enum);
                    try w.walkExpr(expr);
                }
            },
            .array_access_expr => |aa| {
                if (w.candidateEnumIdx(aa.qt) == expected_enum) {
                    try w.walkEnumLvalue(expr);
                } else {
                    w.disqualifyEnum(expected_enum);
                    try w.walkExpr(expr);
                }
            },
            .call_expr => |call| {
                if (w.candidateEnumIdx(call.qt) == expected_enum) {
                    try w.walkExpr(expr);
                } else {
                    w.disqualifyEnum(expected_enum);
                    try w.walkExpr(expr);
                }
            },
            .assign_expr => |b| {
                if (w.candidateEnumIdx(b.qt) == expected_enum) {
                    if (findLvalueRootDecl(w.tree, w.comp, b.lhs)) |dr| {
                        if (w.params.getPtr(dr.decl)) |pm| pm.usage.mutated = true;
                    }
                    try w.walkEnumLvalue(b.lhs);
                    try w.walkExpectedEnumExpr(b.rhs, expected_enum);
                } else {
                    w.disqualifyEnum(expected_enum);
                    try w.walkExpr(expr);
                }
            },
            else => {
                w.disqualifyEnum(expected_enum);
                try w.walkExpr(expr);
            },
        }
    }

    /// Verifies and walks a `switch (st)` statement on candidate enum `e_idx`.
    /// Returns `true` iff every direct `case` label in the switch body is a
    /// non-range enumerator of `e_idx` (whitelisting those case `.enumeration_ref`
    /// nodes and walking the condition and case bodies).
    fn walkEnumSwitch(w: *TuWalker, s: Node.SwitchStmt, e_idx: u32) mem.Allocator.Error!bool {
        if (s.body.get(w.tree) != .compound_stmt) return false;
        const body = s.body.get(w.tree).compound_stmt.body;

        // Pass 1: verify all direct case labels belong exclusively to `e_idx` and have no ranges.
        for (body) |stmt| {
            var cur = stmt;
            while (true) {
                switch (cur.get(w.tree)) {
                    .case_stmt => |cs| {
                        if (cs.end != null) return false;
                        const label_ref = w.unwrapDirectEnumRef(cs.start) orelse return false;
                        if (w.enum_field_to_enum.get(label_ref.get(w.tree).enumeration_ref.decl) != e_idx) {
                            return false;
                        }
                        cur = cs.body;
                    },
                    .default_stmt => |ds| cur = ds.body,
                    else => break,
                }
            }
        }

        // Pass 2: walk condition, whitelist verified case labels, and walk bodies.
        try w.walkExpectedEnumExpr(s.cond, e_idx);
        for (body) |stmt| {
            var cur = stmt;
            while (true) {
                switch (cur.get(w.tree)) {
                    .case_stmt => |cs| {
                        const label_ref = w.unwrapDirectEnumRef(cs.start).?;
                        try w.allowed_enum_refs.put(w.gpa, label_ref, {});
                        cur = cs.body;
                    },
                    .default_stmt => |ds| cur = ds.body,
                    else => break,
                }
            }
            try w.walkStmt(cur);
        }
        return true;
    }

    fn unwrapDirectEnumRef(w: *const TuWalker, expr: Node.Index) ?Node.Index {
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.implicit and (c.kind == .no_op or c.kind == .int_cast)) {
                    cur = c.operand;
                } else return null,
                .enumeration_ref => return cur,
                else => return null,
            }
        }
    }

    /// Downgrades any `pure_packed` bitfield struct whose regular field had its
    /// address taken (`&s.field` / `&p->field`) to `mixed_extern` so Zig emits a
    /// standard byte-aligned `*T` pointer; if `mixed_extern` cannot be verified,
    /// removes the layout (falling back to `opaque {}`) and pins pointers to it.
    fn downgradeAddrTakenPackedStructs(w: *TuWalker) mem.Allocator.Error!void {
        var it = w.addr_taken_packed_structs.iterator();
        while (it.next()) |entry| {
            const norm_idx = entry.key_ptr.*;
            const rec_qt = entry.value_ptr.*;
            const record_ty = rec_qt.base(w.comp).type.@"struct";
            if (try computeBitfieldLayout(w.gpa, w.comp, record_ty, false)) |mixed_val| {
                var mixed = mixed_val;
                errdefer mixed.deinit(w.gpa);
                const slot = w.result.bitfield_layouts.getPtr(norm_idx).?;
                slot.deinit(w.gpa);
                slot.* = mixed;
            } else {
                if (w.result.bitfield_layouts.fetchRemove(norm_idx)) |removed| {
                    var old = removed.value;
                    old.deinit(w.gpa);
                }
                // Pin any pointers to this now-opaque struct so pointer refinement stays sound.
                for (w.params.values()) |*pm| {
                    if (pm.is_refinable_ptr and pm.qt.childType(w.comp).base(w.comp).qt.unqualified()._index == rec_qt._index) {
                        pm.usage.bad_cast_or_escape = true;
                    }
                }
                for (w.locals.values()) |*lm| {
                    if (lm.qt.childType(w.comp).base(w.comp).qt.unqualified()._index == rec_qt._index) {
                        lm.usage.bad_cast_or_escape = true;
                    }
                }
                for (w.fields.values()) |*fm| {
                    if (fm.qt.childType(w.comp).base(w.comp).qt.unqualified()._index == rec_qt._index) {
                        fm.usage.bad_cast_or_escape = true;
                    }
                }
            }
        }
    }

    /// O(N) whole-TU soundness audit over Aro's flat `nodes` tag array: any
    /// `.enumeration_ref` in the entire AST (including array dimensions like
    /// `int arr[STATUS_COUNT]`, enum constant initializers, bitfield widths,
    /// `_Alignas`, or `_Static_assert`) that was NOT explicitly whitelisted by
    /// a safe enum context disqualifies its owning enum.
    fn auditUnwhitelistedEnumRefs(w: *TuWalker) void {
        if (w.enum_candidates.count() == 0) return;
        const tags = w.tree.nodes.items(.tag);
        for (tags, 0..) |tag, raw_idx| {
            if (tag != .enumeration_ref) continue;
            const n_idx: Node.Index = @fromBackingInt(@as(u32, @intCast(raw_idx)));
            if (w.allowed_enum_refs.contains(n_idx)) continue;
            const er = n_idx.get(w.tree).enumeration_ref;
            if (w.enum_field_to_enum.get(er.decl)) |e_idx| {
                w.disqualifyEnum(e_idx);
            }
        }
    }

    /// Recursively records any `usize` parameter (or local alias) used inside a
    /// non-shrinking array index expression (`arr[idx]`, `arr[idx + 1]`,
    /// `arr[idx * 2]`, `arr[idx < 16 ? idx : 15]`, etc.). Deliberately does NOT
    /// descend into shrinking ops (`.sub_expr` like `arr[len - 1]`, `.div_expr`
    /// like `arr[len / 2]`, `.shr_expr` like `arr[len >> 1]`) so genuine length
    /// bounds remain eligible for slice refinement.
    fn recordArrayIndexUse(w: *TuWalker, expr: Node.Index) mem.Allocator.Error!void {
        switch (expr.get(w.tree)) {
            .paren_expr => |p| try w.recordArrayIndexUse(p.operand),
            .plus_expr => |u| try w.recordArrayIndexUse(u.operand),
            .generic_expr => |g| try w.recordArrayIndexUse(g.chosen),
            .generic_association_expr => |g| try w.recordArrayIndexUse(g.expr),
            .generic_default_expr => |g| try w.recordArrayIndexUse(g.expr),
            .cast => |c| switch (c.kind) {
                .lval_to_rval => try w.recordArrayIndexUse(c.operand),
                .no_op, .int_cast => if (c.implicit) {
                    try w.recordArrayIndexUse(c.operand);
                },
                else => {},
            },
            .decl_ref_expr => |dr| {
                if (w.params.getPtr(dr.decl)) |pm| {
                    if (pm.is_usize) pm.used_as_array_index = true;
                } else if (w.usize_param_aliases.get(dr.decl)) |p_node| {
                    try w.alias_index_uses.append(w.gpa, .{ .local = dr.decl, .param = p_node });
                }
            },
            .add_expr,
            .mul_expr,
            .shl_expr,
            .bit_and_expr,
            .bit_or_expr,
            .bit_xor_expr,
            .mod_expr,
            => |b| {
                if (!b.lhs.qt(w.tree).isPointer(w.comp) and !b.rhs.qt(w.tree).isPointer(w.comp)) {
                    try w.recordArrayIndexUse(b.lhs);
                    try w.recordArrayIndexUse(b.rhs);
                }
            },
            .cond_expr, .builtin_choose_expr => |c| {
                try w.recordArrayIndexUse(c.then_expr);
                try w.recordArrayIndexUse(c.else_expr);
            },
            .binary_cond_expr => |c| {
                try w.recordArrayIndexUse(c.cond);
                try w.recordArrayIndexUse(c.else_expr);
            },
            .comma_expr => |b| try w.recordArrayIndexUse(b.rhs),
            else => {},
        }
    }

    fn walkArrayIndexExpr(w: *TuWalker, index_expr: Node.Index) mem.Allocator.Error!void {
        const prev = w.in_array_index;
        w.in_array_index = true;
        defer w.in_array_index = prev;
        try w.walkExpr(index_expr);
    }

    /// Resolves a `usize` parameter or unmutated local integer variable
    /// initialized from one (e.g. `size_t hi = len`). Does not propagate through
    /// locals already recorded in `mutated_usize_aliases`.
    fn unwrapUsizeParamOrAlias(w: *const TuWalker, expr: Node.Index) ?Node.Index {
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .generic_expr => |g| cur = g.chosen,
                .generic_association_expr => |g| cur = g.expr,
                .generic_default_expr => |g| cur = g.expr,
                .cast => |c| switch (c.kind) {
                    .lval_to_rval => cur = c.operand,
                    .no_op, .int_cast => if (c.implicit) {
                        cur = c.operand;
                    } else return null,
                    else => return null,
                },
                .decl_ref_expr => |dr| {
                    if (w.params.get(dr.decl)) |pm| {
                        return if (pm.is_usize) dr.decl else null;
                    }
                    if (w.mutated_usize_aliases.contains(dr.decl)) return null;
                    return w.usize_param_aliases.get(dr.decl);
                },
                else => return null,
            }
        }
    }

    /// Detects `*(p + idx)` / `*(idx + p)` / `(p + idx)->field` (including
    /// compound offset expressions like `*(p + (idx + 1))`) and records array
    /// index usage on the integer offset operand.
    fn recordDerefOffsetIndexUse(w: *TuWalker, ptr_expr: Node.Index) mem.Allocator.Error!void {
        var cur = ptr_expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.kind == .lval_to_rval or (c.kind == .no_op and c.implicit)) {
                    cur = c.operand;
                } else return,
                .add_expr => |b| {
                    const lhs_ptr = b.lhs.qt(w.tree).isPointer(w.comp);
                    const rhs_ptr = b.rhs.qt(w.tree).isPointer(w.comp);
                    if (lhs_ptr and !rhs_ptr) {
                        try w.recordArrayIndexUse(b.rhs);
                    } else if (rhs_ptr and !lhs_ptr) {
                        try w.recordArrayIndexUse(b.lhs);
                    }
                    return;
                },
                else => return,
            }
        }
    }

    /// Credits any `usize` parameter (or local alias initialized from one)
    /// referenced in `expr` with `used_as_length_role = true`, without crossing
    /// into pointer arithmetic or array subscript indexing.
    fn markLengthRoleInExpr(w: *TuWalker, expr: Node.Index) void {
        switch (expr.get(w.tree)) {
            .paren_expr => |u| w.markLengthRoleInExpr(u.operand),
            .generic_expr => |g| w.markLengthRoleInExpr(g.chosen),
            .generic_association_expr => |g| w.markLengthRoleInExpr(g.expr),
            .generic_default_expr => |g| w.markLengthRoleInExpr(g.expr),
            .cast => |c| switch (c.kind) {
                .lval_to_rval, .no_op, .int_cast, .int_to_bool => w.markLengthRoleInExpr(c.operand),
                else => {},
            },
            .decl_ref_expr => |dr| {
                const target = if (w.params.get(dr.decl)) |pm|
                    (if (pm.is_usize) dr.decl else null)
                else
                    w.usize_param_aliases.get(dr.decl);
                if (target) |p_node| {
                    if (w.params.getPtr(p_node)) |pm| pm.used_as_length_role = true;
                }
            },
            .plus_expr,
            .negate_expr,
            .bit_not_expr,
            .bool_not_expr,
            .pre_inc_expr,
            .pre_dec_expr,
            .post_inc_expr,
            .post_dec_expr,
            => |u| w.markLengthRoleInExpr(u.operand),
            .add_expr,
            .sub_expr,
            .mul_expr,
            .div_expr,
            .mod_expr,
            .shl_expr,
            .shr_expr,
            .bit_and_expr,
            .bit_or_expr,
            .bit_xor_expr,
            => |b| {
                if (!b.lhs.qt(w.tree).isPointer(w.comp) and !b.rhs.qt(w.tree).isPointer(w.comp)) {
                    w.markLengthRoleInExpr(b.lhs);
                    w.markLengthRoleInExpr(b.rhs);
                }
            },
            .cond_expr, .builtin_choose_expr => |c| {
                w.markLengthRoleInExpr(c.then_expr);
                w.markLengthRoleInExpr(c.else_expr);
            },
            .comma_expr => |b| w.markLengthRoleInExpr(b.rhs),
            else => {},
        }
    }

    /// Walks a C boolean condition expression (`if`, `while`, `do-while`, `for`,
    /// `!`, `&&`, `||`, ternary `cond`).
    ///
    /// - Pointer expressions record `.null_checked` for optional refinement.
    /// - Candidate native enum expressions (`if (get_status())`, `if (st)`,
    ///   `if (!h->st)`) are walked via `walkExpectedEnumExpr` so they stay
    ///   promoted to native Zig enums; `Translator.finishBoolExpr` lowers them
    ///   to `@backingInt(expr) != 0` (and `!expr` folds to `== 0`). Because C
    ///   enumerator constants (`VP8_STATUS_OK`) have type `int` rather than the
    ///   enum type, bare constants still fall through and disqualify as before.
    fn walkBoolCond(w: *TuWalker, cond: Node.Index) mem.Allocator.Error!void {
        if (w.unwrapPtrRef(cond, false)) |ref| {
            if (w.getUsagePtr(ref)) |u| {
                u.null_checked = true;
            }
            try w.walkPtrRefBase(cond, false);
        } else if (w.candidateEnumIdx(cond.qt(w.tree))) |e_idx| {
            try w.walkExpectedEnumExpr(cond, e_idx);
        } else {
            if (!cond.qt(w.tree).isPointer(w.comp) and !w.in_array_index) {
                w.markLengthRoleInExpr(cond);
            }
            try w.walkExpr(cond);
        }
    }

    /// Analyzes the RHS of a pointer assignment or initializer (`dst_ref = rhs`),
    /// recording either a null assignment, a direct `FlowEdge` between tracked
    /// pointer entities, or compatibility flags when `rhs` is a string literal,
    /// pointer arithmetic, or arbitrary `[*c]T` expression.
    fn walkAssignmentRhs(w: *TuWalker, dst_ref: PtrRef, rhs: Node.Index) mem.Allocator.Error!void {
        if (mayYieldNullPointerExpr(w.tree, w.comp, rhs)) {
            if (w.getUsagePtr(dst_ref)) |u| u.assigned_null = true;
            if (!isNullPointerExpr(w.tree, w.comp, rhs)) {
                try w.walkExpr(rhs);
            }
            return;
        }
        if (canExprYieldNull(w.tree, w.comp, rhs)) {
            if (w.getUsagePtr(dst_ref)) |u| u.assigned_null = true;
        }
        if (w.unwrapPtrRef(rhs, false)) |src_ref| {
            if (w.getUsagePtr(src_ref)) |u| u.non_slice_use = true;
            try w.flows.append(w.gpa, .{ .src = src_ref, .dst = dst_ref });
            try w.walkPtrRefBase(rhs, false);
            return;
        }
        if (w.isNonSinglePtrExpr(rhs)) {
            if (w.getUsagePtr(dst_ref)) |u| u.assigned_non_single_ptr = true;
        }
        if (w.mayYieldSinglePtrExpr(rhs) or w.isAddrOfSingleObject(rhs)) {
            if (w.getUsagePtr(dst_ref)) |u| u.assigned_single_ptr = true;
            try w.allowzero_assigns.append(w.gpa, .{ .dst = dst_ref, .rhs = rhs });
        }
        if (!w.isAddrOfSingleObject(rhs)) {
            if (w.getUsagePtr(dst_ref)) |u| u.assigned_from_c_ptr = true;
        }
        try w.walkExpr(rhs);
    }

    fn isParamRefAt(w: *const TuWalker, expr: Node.Index, owner_fn: Node.Index, expected_idx: u32) bool {
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.kind == .lval_to_rval or (c.kind == .no_op and c.implicit)) {
                    cur = c.operand;
                } else return false,
                .decl_ref_expr => |dr| {
                    const pm = w.params.get(dr.decl) orelse return false;
                    return pm.owner_fn == owner_fn and pm.param_idx == expected_idx;
                },
                else => return false,
            }
        }
    }

    fn getRefKind(w: *const TuWalker, ref: PtrRef) PtrKind {
        return switch (ref) {
            .param => |p| blk: {
                const pm = w.params.get(p) orelse break :blk .c_ptr;
                const fn_info = w.result.fns.get(pm.owner_fn) orelse break :blk .c_ptr;
                if (fn_info.keep_c_abi or pm.param_idx >= fn_info.param_kinds.len) break :blk .c_ptr;
                break :blk fn_info.param_kinds[pm.param_idx];
            },
            .local => |l| if (w.locals.get(l)) |lm| lm.kind else .c_ptr,
            .field => |f| if (w.fields.get(f)) |fm| fm.kind else .c_ptr,
        };
    }

    fn setRefKind(w: *TuWalker, ref: PtrRef, kind: PtrKind) void {
        switch (ref) {
            .param => |p| {
                const pm = w.params.get(p) orelse return;
                const fn_info = w.result.fns.getPtr(pm.owner_fn) orelse return;
                if (fn_info.keep_c_abi or pm.param_idx >= fn_info.param_kinds.len) return;
                fn_info.param_kinds[pm.param_idx] = kind;
            },
            .local => |l| if (w.locals.getPtr(l)) |lm| {
                lm.kind = kind;
            },
            .field => |f| if (w.fields.getPtr(f)) |fm| {
                fm.kind = kind;
            },
        }
    }

    /// Computes the initial optimistic non-slice `PtrKind` for a single pointer
    /// parameter from its local usage summary:
    /// - Any cast/escape, `typeof`, or `&p` keeps `[*c]T`.
    /// - Indexed / pointer-arithmetic params become `[*]T` / `?[*]T` only when
    ///   never dereferenced via `*p`/`p->f` and never indexed with negative or
    ///   runtime signed integers.
    /// - Single-item params become `*T` / `?*T` only when never assigned a
    ///   non-single pointer (string literal / ptr arith) and (if optional) never
    ///   flowing into an unrefined `[*c]T` sink.
    fn classifyNonSliceParam(u: PtrUsage) PtrKind {
        if (u.bad_cast_or_escape or u.in_typeof or u.addr_taken) return .c_ptr;
        if (u.indexed or u.ptr_arith) {
            if (u.derefed or u.neg_indexed or u.signed_var_indexed or u.assigned_single_ptr) return .c_ptr;
            if (u.null_checked or u.assigned_null) {
                return if (u.flows_to_c_ptr or u.ptr_arith) .c_ptr else .opt_many_ptr;
            }
            return .many_ptr;
        }
        if (u.assigned_non_single_ptr) return .c_ptr;
        if (u.null_checked or u.assigned_null) {
            return if (u.flows_to_c_ptr) .c_ptr else .opt_single_ptr;
        }
        if (u.derefed or u.passed_to_tu_callee) {
            return .single_ptr;
        }
        return .c_ptr;
    }

    fn downgradeSliceParam(w: *TuWalker, fn_decl: Node.Index, k: usize) void {
        const fn_info = w.result.fns.getPtr(fn_decl) orelse return;
        const f = fn_decl.get(w.tree).function;
        const func_ty = f.qt.get(w.comp, .func).?;
        fn_info.param_kinds[k + 1] = .c_ptr;
        const p_node = func_ty.params[k].node.unpack().?;
        const u = w.params.get(p_node).?.usage;
        fn_info.param_kinds[k] = classifyNonSliceParam(u);
    }

    fn downgradeRefFromSlice(w: *TuWalker, ref: PtrRef) void {
        if (ref == .param) {
            const pm = w.params.get(ref.param) orelse return;
            w.downgradeSliceParam(pm.owner_fn, pm.param_idx);
        }
    }

    fn downgradeRefToOptOrC(w: *TuWalker, ref: PtrRef) bool {
        const cur = w.getRefKind(ref);
        const u = w.getUsagePtr(ref) orelse return false;
        const next: PtrKind = switch (cur) {
            .single_ptr => if (u.flows_to_c_ptr) .c_ptr else .opt_single_ptr,
            .many_ptr => if (u.flows_to_c_ptr or u.ptr_arith) .c_ptr else .opt_many_ptr,
            .opt_single_ptr, .opt_many_ptr => .c_ptr,
            .slice_ptr, .opt_slice_ptr => {
                w.downgradeRefFromSlice(ref);
                return true;
            },
            .c_ptr, .slice_len_omitted => return false,
        };
        if (next == cur) return false;
        w.setRefKind(ref, next);
        return true;
    }

    fn downgradeRefToC(w: *TuWalker, ref: PtrRef) bool {
        const cur = w.getRefKind(ref);
        if (cur == .c_ptr) return false;
        if (cur.isSlice()) {
            w.downgradeRefFromSlice(ref);
            if (w.getRefKind(ref) != .c_ptr) w.setRefKind(ref, .c_ptr);
            return true;
        }
        w.setRefKind(ref, .c_ptr);
        return true;
    }

    fn isUsizeCompatibleArg(w: *const TuWalker, expr: Node.Index) bool {
        const qt = expr.qt(w.tree);
        if (!qt.isInt(w.comp) or qt.is(w.comp, .bool)) return false;
        const ptr_bits = w.comp.target.ptrBitWidth();
        if (w.tree.value_map.get(expr)) |val| {
            if (val.compare(.lt, .zero, w.comp)) return false;
            if (ptr_bits < 64) {
                const interned = w.comp.interner.get(val.ref());
                if (interned != .int) return false;
                var space: aro.Interner.Tag.Int.BigIntSpace = undefined;
                const big = interned.toBigInt(&space);
                const u = big.toInt(u64) catch return false;
                const max_usize = (@as(u64, 1) << @intCast(ptr_bits)) - 1;
                if (u > max_usize) return false;
            }
            return true;
        }
        return zigSignedness(w.comp, qt) == .unsigned and qt.bitSizeof(w.comp) <= ptr_bits;
    }

    /// Verifies that a `(arg_p, arg_len)` argument pair at a call site targeting
    /// a slice-refined parameter (`[]T` / `[]const T`) can be soundly rewritten
    /// to either a forwarded slice or `base[0..len]`.
    ///
    /// Uses a strict AST whitelist for `arg_p` so single-item pointers (`&x`,
    /// `c ? &x : &y`, `(const T *)&x`), `NULL`, and optional pointers are
    /// rejected rather than producing invalid Zig slice syntax.
    fn isSliceableCallArgPair(w: *const TuWalker, arg_p: Node.Index, arg_len: Node.Index, callee_p_qt: aro.QualType) bool {
        if (!w.isUsizeCompatibleArg(arg_len)) return false;
        return w.isProvablySliceablePtrExpr(arg_p, callee_p_qt);
    }

    /// Returns true if `expr` is a compile-time zero integer constant.
    fn isZeroConstExpr(w: *const TuWalker, expr: Node.Index) bool {
        var cur = expr;
        while (true) {
            if (w.tree.value_map.get(cur)) |val| {
                return val.compare(.eq, .zero, w.comp);
            }
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.kind == .no_op or c.kind == .int_cast) {
                    cur = c.operand;
                } else return false,
                else => return false,
            }
        }
    }

    /// Returns true if `expr` is a pure, side-effect-free simple expression
    /// (direct decl ref or compile-time literal) safe to place inside a
    /// conditional `if (p != null) p[0..n] else null` without dropping side
    /// effects or double-evaluating `p`.
    fn isPureSimpleArg(w: *const TuWalker, expr: Node.Index) bool {
        if (w.tree.value_map.get(expr) != null) return true;
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.kind == .lval_to_rval or c.kind == .no_op or (c.implicit and c.kind == .int_cast)) {
                    cur = c.operand;
                } else return false,
                .decl_ref_expr => |dr| return !dr.qt.@"volatile",
                .int_literal, .char_literal, .bool_literal, .enumeration_ref => return true,
                else => return false,
            }
        }
    }

    /// Verifies that a `(arg_p, arg_len)` argument pair at a call site targeting
    /// an optional-slice parameter (`?[]T` / `?[]const T`) can be soundly
    /// lowered without dropping a non-zero `len` on `NULL` or double-evaluating
    /// side effects:
    /// - `NULL` is accepted ONLY when `arg_len` is provably compile-time `0`
    ///   (so `foo(NULL, 5)` never loses its `len == 5`).
    /// - Existing `.opt_slice_ptr` params are accepted when forwarded with their
    ///   paired omitted length or a pure-simple length.
    /// - Potentially-null `.c_ptr` / `.opt_many_ptr` args are accepted only when
    ///   both `arg_p` and `arg_len` are pure-simple expressions so conditional
    ///   `if (p != null) p[0..n] else null` preserves exact evaluation semantics.
    /// - Non-null sliceable expressions (arrays, `.slice_ptr`, `.many_ptr`) always
    ///   coerce cleanly from `[]T` to `?[]T`.
    fn isOptSliceableCallArgPair(w: *const TuWalker, arg_p: Node.Index, arg_len: Node.Index, callee_p_qt: aro.QualType) bool {
        if (!w.isUsizeCompatibleArg(arg_len)) return false;
        if (isNullPointerExpr(w.tree, w.comp, arg_p)) {
            return w.isZeroConstExpr(arg_len);
        }
        if (w.unwrapPtrRef(arg_p, false)) |ref| {
            return switch (w.getRefKind(ref)) {
                .slice_ptr, .many_ptr => true,
                .opt_slice_ptr => blk_os: {
                    if (ref == .param) {
                        const pm = w.params.get(ref.param) orelse break :blk_os false;
                        if (w.isParamRefAt(arg_len, pm.owner_fn, pm.param_idx + 1)) break :blk_os true;
                    }
                    break :blk_os w.isPureSimpleArg(arg_p) and w.isPureSimpleArg(arg_len);
                },
                .c_ptr, .opt_many_ptr => w.isPureSimpleArg(arg_p) and w.isPureSimpleArg(arg_len),
                .single_ptr, .opt_single_ptr, .slice_len_omitted => false,
            };
        }
        return w.isProvablySliceablePtrExpr(arg_p, callee_p_qt);
    }

    fn isProvablySliceablePtrExpr(w: *const TuWalker, arg_p: Node.Index, callee_p_qt: aro.QualType) bool {
        if (canExprYieldNull(w.tree, w.comp, arg_p)) return false;
        if (w.isAddrOfSingleObject(arg_p)) return false;

        var cur = arg_p;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.kind == .lval_to_rval or c.kind == .no_op) {
                    cur = c.operand;
                } else break,
                .generic_expr => |g| cur = g.chosen,
                .generic_association_expr => |g| cur = g.expr,
                .generic_default_expr => |g| cur = g.expr,
                else => break,
            }
        }
        if (mayYieldNullPointerExpr(w.tree, w.comp, cur) or w.isAddrOfSingleObject(cur)) return false;

        if (w.unwrapPtrRef(cur, false)) |ref| {
            return switch (w.getRefKind(ref)) {
                .slice_ptr, .many_ptr => true,
                .c_ptr => blk_cp: {
                    // A `[*c]T` local/param/field known to be nullable (`assigned_null`
                    // or `null_checked`) must NOT pass into a non-optional `[]T` slice,
                    // because slicing `null[0..0]` traps in Zig ReleaseSafe.
                    if (w.getUsageConst(ref)) |u| {
                        if (u.assigned_null or u.null_checked) break :blk_cp false;
                    }
                    break :blk_cp true;
                },
                .single_ptr, .opt_single_ptr, .opt_many_ptr, .opt_slice_ptr, .slice_len_omitted => false,
            };
        }

        const expected_elem = callee_p_qt.childType(w.comp);
        return switch (cur.get(w.tree)) {
            .comma_expr => |b| w.isProvablySliceablePtrExpr(b.rhs, callee_p_qt),
            .cond_expr, .builtin_choose_expr => |c| w.isProvablySliceablePtrExpr(c.then_expr, callee_p_qt) and
                w.isProvablySliceablePtrExpr(c.else_expr, callee_p_qt),
            .binary_cond_expr => |c| w.isProvablySliceablePtrExpr(c.cond, callee_p_qt) and
                w.isProvablySliceablePtrExpr(c.else_expr, callee_p_qt),
            .cast => |c| switch (c.kind) {
                .array_to_pointer => blk: {
                    if (w.isStringLiteralArg(cur)) {
                        break :blk expected_elem.@"const";
                    }
                    const arr_qt = c.operand.qt(w.tree);
                    const arr_ty = arr_qt.get(w.comp, .array) orelse break :blk false;
                    // Reject mutable-slice refinement if the source array carries
                    // `const` or `volatile` on either the outer array (e.g. a field
                    // of a `const`/`volatile` struct) or any nested element type
                    // (C99 §6.7.3p8) while the callee parameter omits it.
                    if (!isArrayOrElemConst(w.comp, expected_elem) and isArrayOrElemConst(w.comp, arr_qt)) break :blk false;
                    if (!isArrayOrElemVolatile(w.comp, expected_elem) and isArrayOrElemVolatile(w.comp, arr_qt)) break :blk false;
                    break :blk arr_ty.elem.unqualified().eql(expected_elem.unqualified(), w.comp);
                },
                .bitcast => blk: {
                    if (mayYieldNullPointerExpr(w.tree, w.comp, c.operand)) break :blk false;
                    const dest_qt = cur.qt(w.tree);
                    if (!dest_qt.isPointer(w.comp)) break :blk false;
                    const child = dest_qt.childType(w.comp);
                    break :blk !child.is(w.comp, .func) and !isOpaqueOrDemotedType(w.comp, child, 16);
                },
                else => false,
            },
            .decl_ref_expr,
            .member_access_expr,
            .member_access_ptr_expr,
            .array_access_expr,
            .deref_expr,
            .add_expr,
            .sub_expr,
            .call_expr,
            => blk: {
                const qt = cur.qt(w.tree);
                if (!qt.isPointer(w.comp)) break :blk false;
                const child = qt.childType(w.comp);
                break :blk !child.is(w.comp, .func) and !isOpaqueOrDemotedType(w.comp, child, 16);
            },
            else => false,
        };
    }

    fn isStringLiteralArg(w: *const TuWalker, expr: Node.Index) bool {
        var cur = expr;
        while (true) {
            switch (cur.get(w.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.kind == .array_to_pointer or c.kind == .no_op) {
                    cur = c.operand;
                } else return false,
                .string_literal_expr => return true,
                else => return false,
            }
        }
    }

    /// Runs optimistic local classification for struct fields, local pointers,
    /// and function parameters, then iterates a bounded monotonic fixpoint pass
    /// that strictly downgrades any caller/callee, assignment, or equality
    /// mismatch toward `.c_ptr` until stable (reverting all refinements on
    /// non-convergence).
    fn solveFixpoint(w: *TuWalker) mem.Allocator.Error!void {
        // 1. Free param_kinds for any function discovered to be addr-taken during the walk.
        for (w.fn_order.items) |fn_decl| {
            const info = w.result.fns.getPtr(fn_decl).?;
            if (info.keep_c_abi and info.param_kinds.len > 0) {
                w.gpa.free(info.param_kinds);
                info.param_kinds = &.{};
            }
        }

        // 2. Optimistic initial classification for struct fields.
        for (w.fields.values()) |*fm| {
            const u = fm.usage;
            if (u.indexed or u.ptr_arith or u.addr_taken or u.bad_cast_or_escape or u.in_typeof or u.flows_to_c_ptr or u.assigned_non_single_ptr) {
                fm.kind = .c_ptr;
            } else {
                fm.kind = .opt_single_ptr;
            }
        }

        // 3. Optimistic initial classification for local pointer variables.
        //    Track which locals receive values from tracked PtrRefs so e.g.
        //    `const Node *cur = head;` starts as `.opt_single_ptr`.
        for (w.locals.keys(), w.locals.values()) |loc_node, *lm| {
            const owner_info = w.result.fns.get(lm.owner_fn) orelse continue;
            if (owner_info.keep_c_abi) {
                lm.kind = .c_ptr;
                continue;
            }
            const u = lm.usage;
            if (u.indexed or u.ptr_arith or u.addr_taken or u.bad_cast_or_escape or u.in_typeof or u.flows_to_c_ptr or u.assigned_non_single_ptr) {
                lm.kind = .c_ptr;
            } else if (u.null_checked or u.assigned_null) {
                lm.kind = .opt_single_ptr;
            } else {
                // Check if any flow edge writes a tracked PtrRef into this local.
                var has_flow_in = false;
                for (w.flows.items) |edge| {
                    if (edge.dst == .local and edge.dst.local == loc_node) {
                        has_flow_in = true;
                        break;
                    }
                }
                lm.kind = if (has_flow_in) .opt_single_ptr else .c_ptr;
            }
        }

        // 4. Optimistic initial classification for function parameters.
        for (w.fn_order.items) |fn_decl| {
            const info = w.result.fns.getPtr(fn_decl).?;
            if (info.keep_c_abi) continue;
            const f = fn_decl.get(w.tree).function;
            const func_ty = f.qt.get(w.comp, .func).?;

            var k: usize = 0;
            while (k < func_ty.params.len) {
                const p_node = func_ty.params[k].node.unpack().?;
                const pm = w.params.get(p_node).?;
                if (!pm.is_refinable_ptr) {
                    info.param_kinds[k] = .c_ptr;
                    k += 1;
                    continue;
                }

                // Try slice pair `(T *p, size_t len)` — either non-null `[]T`
                // or null-checked `?[]T` (when `len` is provably only read under
                // `p != NULL` so `p == NULL` can never observe a mismatched `len`).
                if (k + 1 < func_ty.params.len) {
                    const len_node = func_ty.params[k + 1].node.unpack().?;
                    const lm = w.params.get(len_node).?;
                    const u_p = pm.usage;
                    const u_len = lm.usage;
                    if (lm.is_usize and
                        !lm.used_as_array_index and
                        (lm.used_as_length_role or u_p.passed_with_paired_len) and
                        !u_p.mutated and !u_p.addr_taken and !u_p.in_typeof and !u_p.in_sizeof and
                        !u_p.bad_cast_or_escape and !u_p.non_slice_use and !u_p.derefed and
                        !u_p.ptr_arith and !u_p.neg_indexed and !u_p.signed_var_indexed and
                        !u_p.flows_to_c_ptr and
                        !u_len.mutated and !u_len.addr_taken and !u_len.in_typeof and
                        (u_p.indexed or u_p.passed_with_paired_len))
                    {
                        if (!u_p.null_checked) {
                            info.param_kinds[k] = .slice_ptr;
                            info.param_kinds[k + 1] = .slice_len_omitted;
                            k += 2;
                            continue;
                        } else if (f.body) |fn_body| {
                            if (isLenGuardedByNonNull(w.tree, w.comp, fn_body, p_node, len_node)) {
                                info.param_kinds[k] = .opt_slice_ptr;
                                info.param_kinds[k + 1] = .slice_len_omitted;
                                k += 2;
                                continue;
                            }
                        }
                    }
                }

                // Single-parameter classification.
                var pk = classifyNonSliceParam(pm.usage);
                // If not directly derefed/null-checked, check if it flows into a local/field.
                if (pk == .c_ptr and !pm.usage.bad_cast_or_escape and !pm.usage.in_typeof and
                    !pm.usage.addr_taken and !pm.usage.indexed and !pm.usage.ptr_arith and
                    !pm.usage.flows_to_c_ptr and !pm.usage.assigned_non_single_ptr)
                {
                    for (w.flows.items) |edge| {
                        if (edge.src == .param and edge.src.param == p_node) {
                            pk = .opt_single_ptr;
                            break;
                        }
                    }
                }
                info.param_kinds[k] = pk;
                k += 1;
            }
        }

        // 4b. Seed forwarding parameters (never directly dereferenced or indexed)
        //     by computing `reaches_many` and `reaches_intrinsic_single` across
        //     pure forwarders to a fixed point first, then assigning `.many_ptr` /
        //     `.opt_many_ptr` / `.c_ptr` once. This handles self-recursive and
        //     forward-declared multi-hop forwarders (`top_fwd -> fwd1/fwd2 -> qr`)
        //     without poisoning them via speculative `.single_ptr` peers, while
        //     keeping mutated / `state = &x` forwarding params out of `.many_ptr`.
        const param_count = w.params.count();
        if (param_count > 0) {
            const is_fwd = try w.gpa.alloc(bool, param_count);
            defer w.gpa.free(is_fwd);
            const reaches_many = try w.gpa.alloc(bool, param_count);
            defer w.gpa.free(reaches_many);
            const reaches_single = try w.gpa.alloc(bool, param_count);
            defer w.gpa.free(reaches_single);

            for (w.params.values(), 0..) |pm, idx| {
                is_fwd[idx] = false;
                reaches_many[idx] = false;
                reaches_single[idx] = false;

                const info = w.result.fns.get(pm.owner_fn) orelse continue;
                if (info.keep_c_abi or pm.param_idx >= info.param_kinds.len) continue;
                const pk = info.param_kinds[pm.param_idx];
                const u = pm.usage;
                if (pk == .many_ptr or pk == .opt_many_ptr) {
                    reaches_many[idx] = true;
                } else if (pk == .single_ptr or pk == .opt_single_ptr) {
                    const fwd_eligible = !u.derefed and !u.indexed and !u.ptr_arith and
                        !u.neg_indexed and !u.signed_var_indexed and u.passed_to_tu_callee;
                    if (fwd_eligible) {
                        is_fwd[idx] = true;
                        // A forwarding param that is mutated or assigned `&x`
                        // (`u.assigned_single_ptr`) must never become `.many_ptr`;
                        // marking `reaches_single` forces `.c_ptr` whenever it also
                        // reaches a `.many_ptr` callee (keeping the callee `[*]T`).
                        if (u.mutated or u.assigned_single_ptr) {
                            reaches_single[idx] = true;
                        }
                    } else {
                        reaches_single[idx] = true;
                    }
                }
            }

            // A forwarding parameter flowing into a local/field participates in
            // single-pointer flow edges.
            for (w.flows.items) |edge| {
                if (edge.src == .param) {
                    if (w.params.getIndex(edge.src.param)) |src_idx| {
                        if (is_fwd[src_idx]) reaches_single[src_idx] = true;
                    }
                }
            }

            var seed_iter: usize = 0;
            while (seed_iter < 32) : (seed_iter += 1) {
                var seed_changed = false;
                for (w.call_sites.items) |cs| {
                    const callee_info = w.result.fns.get(cs.callee_fn) orelse continue;
                    if (callee_info.keep_c_abi) continue;
                    const callee_fn = cs.callee_fn.get(w.tree).function;
                    const callee_ty = callee_fn.qt.get(w.comp, .func).?;
                    for (cs.args, 0..) |arg, ai| {
                        if (ai >= callee_ty.params.len) break;
                        const arg_ref = w.unwrapPtrRef(arg, false) orelse continue;
                        if (arg_ref != .param) continue;
                        const src_idx = w.params.getIndex(arg_ref.param) orelse continue;
                        if (!is_fwd[src_idx]) continue;
                        const dst_node = callee_ty.params[ai].node.unpack() orelse continue;
                        const dst_idx = w.params.getIndex(dst_node) orelse continue;
                        if (reaches_many[dst_idx] and !reaches_many[src_idx]) {
                            reaches_many[src_idx] = true;
                            seed_changed = true;
                        }
                        if (reaches_single[dst_idx] and !reaches_single[src_idx]) {
                            reaches_single[src_idx] = true;
                            seed_changed = true;
                        }
                    }
                }
                if (!seed_changed) break;
            }

            for (w.params.values(), 0..) |pm, idx| {
                if (!is_fwd[idx] or !reaches_many[idx]) continue;
                const info = w.result.fns.getPtr(pm.owner_fn) orelse continue;
                if (info.keep_c_abi or pm.param_idx >= info.param_kinds.len) continue;
                const u = pm.usage;
                info.param_kinds[pm.param_idx] = if (reaches_single[idx] or u.mutated or u.assigned_single_ptr)
                    .c_ptr
                else if (u.null_checked or u.assigned_null)
                    (if (u.flows_to_c_ptr) .c_ptr else .opt_many_ptr)
                else
                    .many_ptr;
            }
        }

        // 5. Bounded monotonic fixpoint convergence.
        const max_iters = 32;
        var iter: usize = 0;
        var converged = false;
        while (iter < max_iters) : (iter += 1) {
            var changed = false;

            // 5a. Flow edges (assignments, initializers, struct field inits).
            for (w.flows.items) |edge| {
                const src_k = w.getRefKind(edge.src);
                const dst_k = w.getRefKind(edge.dst);
                // Propagate concrete nullability transitively across flow edges:
                // a nullable `[*c]T` local (e.g. `const p = cond ? q + 3 : NULL;`)
                // still coerces at compile time to `*T`/`[*]T` in Zig, but traps
                // at runtime if null!
                const src_nullable = src_k == .opt_single_ptr or src_k == .opt_many_ptr or src_k == .opt_slice_ptr or blk_sn: {
                    const su = w.getUsagePtr(edge.src) orelse break :blk_sn false;
                    break :blk_sn su.assigned_null or su.null_checked;
                };
                if (src_nullable) {
                    if (w.getUsagePtr(edge.dst)) |du| {
                        if (!du.assigned_null) {
                            du.assigned_null = true;
                            changed = true;
                        }
                    }
                    if (dst_k == .single_ptr or dst_k == .many_ptr or dst_k == .slice_ptr) {
                        if (w.downgradeRefToOptOrC(edge.dst)) changed = true;
                    }
                }
                const cur_src_k = w.getRefKind(edge.src);
                const cur_dst_k = w.getRefKind(edge.dst);
                if (cur_src_k.isSlice()) {
                    w.downgradeRefFromSlice(edge.src);
                    changed = true;
                    continue;
                }
                if (cur_dst_k.isSlice()) continue;
                if (!cur_src_k.coercesTo(cur_dst_k)) {
                    if (cur_src_k == .opt_single_ptr and cur_dst_k == .single_ptr) {
                        if (w.downgradeRefToOptOrC(edge.dst)) changed = true;
                    } else if (cur_src_k == .opt_many_ptr and cur_dst_k == .many_ptr) {
                        if (w.downgradeRefToOptOrC(edge.dst)) changed = true;
                    } else if (cur_dst_k == .c_ptr and !cur_src_k.coercesToCPtr()) {
                        if (w.downgradeRefToC(edge.src)) changed = true;
                    } else if (cur_src_k.coercesToCPtr()) {
                        if (w.downgradeRefToC(edge.dst)) changed = true;
                    } else {
                        if (w.downgradeRefToC(edge.src)) changed = true;
                    }
                }
            }

            // 5a2. Assignments from `&c_ptr[i]` (`*allowzero T`) must stay `.c_ptr`.
            for (w.allowzero_assigns.items) |az| {
                if (w.getRefKind(az.dst) != .c_ptr and w.mayYieldAllowzeroPtrExpr(az.rhs)) {
                    if (w.downgradeRefToC(az.dst)) changed = true;
                }
            }

            // 5b. Non-null pointer equality constraints (`a == b` / `a != b`).
            for (w.eq_constraints.items) |eq| {
                const ak = w.getRefKind(eq.a);
                const bk = w.getRefKind(eq.b);
                if (ak.isSlice()) {
                    w.downgradeRefFromSlice(eq.a);
                    changed = true;
                    continue;
                }
                if (bk.isSlice()) {
                    w.downgradeRefFromSlice(eq.b);
                    changed = true;
                    continue;
                }
                if (!ak.coercesTo(bk) and !bk.coercesTo(ak)) {
                    if (w.downgradeRefToC(eq.a)) changed = true;
                    if (w.downgradeRefToC(eq.b)) changed = true;
                }
            }

            // 5c. Direct call sites across the TU.
            for (w.call_sites.items) |cs| {
                const callee_info_ptr = w.result.fns.getPtr(cs.callee_fn) orelse continue;
                const callee_fn = cs.callee_fn.get(w.tree).function;
                const callee_ty = callee_fn.qt.get(w.comp, .func).?;

                if (!callee_info_ptr.keep_c_abi and cs.args.len != callee_ty.params.len) {
                    // Arity mismatch (e.g. K&R prototype call with different arg count):
                    // pin callee to C ABI so call sites never rewrite parameters.
                    callee_info_ptr.keep_c_abi = true;
                    if (callee_info_ptr.param_kinds.len > 0) {
                        w.gpa.free(callee_info_ptr.param_kinds);
                        callee_info_ptr.param_kinds = &.{};
                    }
                    changed = true;
                }

                const callee_info = callee_info_ptr.*;
                if (callee_info.keep_c_abi) {
                    for (cs.args) |arg| {
                        if (w.unwrapPtrRef(arg, false)) |ref| {
                            const ak = w.getRefKind(ref);
                            if (!ak.coercesToCPtr()) {
                                if (w.downgradeRefToC(ref)) changed = true;
                            }
                        }
                    }
                    continue;
                }

                var k: usize = 0;
                while (k < callee_ty.params.len) {
                    const dst_k = callee_info.param_kinds[k];
                    if (dst_k == .slice_ptr) {
                        if (k + 1 >= cs.args.len or !w.isSliceableCallArgPair(cs.args[k], cs.args[k + 1], callee_ty.params[k].qt)) {
                            w.downgradeSliceParam(cs.callee_fn, k);
                            changed = true;
                        }
                        k += 2;
                        continue;
                    }
                    if (dst_k == .opt_slice_ptr) {
                        if (k + 1 >= cs.args.len or !w.isOptSliceableCallArgPair(cs.args[k], cs.args[k + 1], callee_ty.params[k].qt)) {
                            w.downgradeSliceParam(cs.callee_fn, k);
                            changed = true;
                        }
                        k += 2;
                        continue;
                    }

                    if (k >= cs.args.len) break;
                    const arg = cs.args[k];
                    const callee_p_ref: PtrRef = .{ .param = callee_ty.params[k].node.unpack().? };

                    if (w.mayYieldAllowzeroPtrExpr(arg)) {
                        if (w.downgradeRefToC(callee_p_ref)) changed = true;
                    } else if (canExprYieldNull(w.tree, w.comp, arg) or w.isOptionalSourceBitcast(arg)) {
                        if (w.getUsagePtr(callee_p_ref)) |cu| {
                            if (!cu.assigned_null) {
                                cu.assigned_null = true;
                                changed = true;
                            }
                        }
                        if (dst_k == .single_ptr or dst_k == .many_ptr) {
                            if (w.downgradeRefToOptOrC(callee_p_ref)) changed = true;
                        }
                        // Do NOT short-circuit pointer-shape checks on conditional null
                        // expressions: e.g. `cond ? &x : NULL` cannot coerce to `?[*]T`,
                        // and `cond ? arr + 1 : NULL` / `cond ? "abc" : NULL` cannot
                        // coerce to `?*T`.
                        const cur_dst_k = w.getRefKind(callee_p_ref);
                        if (w.mayYieldSinglePtrExpr(arg) and (cur_dst_k == .many_ptr or cur_dst_k == .opt_many_ptr)) {
                            if (w.downgradeRefToC(callee_p_ref)) changed = true;
                        }
                        if ((w.isStringLiteralArg(arg) or w.isNonSinglePtrExpr(arg)) and (cur_dst_k == .single_ptr or cur_dst_k == .opt_single_ptr)) {
                            if (w.downgradeRefToC(callee_p_ref)) changed = true;
                        }
                    } else if (w.unwrapPtrRef(arg, false)) |src_ref| {
                        const src_k = w.getRefKind(src_ref);
                        const src_nullable = src_k == .opt_single_ptr or src_k == .opt_many_ptr or src_k == .opt_slice_ptr or blk_csn: {
                            const su = w.getUsagePtr(src_ref) orelse break :blk_csn false;
                            break :blk_csn su.assigned_null or su.null_checked;
                        };
                        if (src_nullable) {
                            if (w.getUsagePtr(callee_p_ref)) |cu| {
                                if (!cu.assigned_null) {
                                    cu.assigned_null = true;
                                    changed = true;
                                }
                            }
                            if (dst_k == .single_ptr or dst_k == .many_ptr) {
                                if (w.downgradeRefToOptOrC(callee_p_ref)) changed = true;
                            }
                        }
                        const cur_dst_k = w.getRefKind(callee_p_ref);
                        if (src_k.isSlice()) {
                            w.downgradeRefFromSlice(src_ref);
                            changed = true;
                        } else if (!src_k.coercesTo(cur_dst_k)) {
                            if ((src_k == .opt_single_ptr and cur_dst_k == .single_ptr) or
                                (src_k == .opt_many_ptr and cur_dst_k == .many_ptr))
                            {
                                if (w.downgradeRefToOptOrC(callee_p_ref)) changed = true;
                            } else if (cur_dst_k == .c_ptr and !src_k.coercesToCPtr()) {
                                if (w.downgradeRefToC(src_ref)) changed = true;
                            } else if (src_k.coercesToCPtr()) {
                                if (w.downgradeRefToC(callee_p_ref)) changed = true;
                            } else {
                                if (w.downgradeRefToC(src_ref)) changed = true;
                            }
                        }
                    } else {
                        if (w.mayYieldSinglePtrExpr(arg) and (dst_k == .many_ptr or dst_k == .opt_many_ptr)) {
                            if (w.downgradeRefToC(callee_p_ref)) changed = true;
                        }
                        if ((w.isStringLiteralArg(arg) or w.isNonSinglePtrExpr(arg)) and (dst_k == .single_ptr or dst_k == .opt_single_ptr)) {
                            if (w.downgradeRefToC(callee_p_ref)) changed = true;
                        }
                    }
                    k += 1;
                }
            }

            // 5d. Verify forwarding params:
            //     - A `.slice_ptr` param that is not directly indexed must still feed
            //       at least one active `.slice_ptr` callee param.
            //     - A `.single_ptr` param that is not directly dereferenced should
            //       only stay `.single_ptr` if it feeds a `.single_ptr` destination;
            //       if it only feeds `.opt_single_ptr`, refine to `.opt_single_ptr`;
            //       if it only feeds `.c_ptr`, downgrade to `.c_ptr`.
            for (w.fn_order.items) |fn_decl| {
                const info = w.result.fns.getPtr(fn_decl).?;
                if (info.keep_c_abi) continue;
                const f = fn_decl.get(w.tree).function;
                const func_ty = f.qt.get(w.comp, .func).?;

                for (func_ty.params, 0..) |p, k| {
                    const p_node = p.node.unpack().?;
                    const pm = w.params.get(p_node).?;
                    const pk = info.param_kinds[k];

                    if (pk.isSlice()) {
                        const len_pm = w.params.get(func_ty.params[k + 1].node.unpack().?).?;
                        if (!pm.usage.indexed or !len_pm.used_as_length_role) {
                            var feeds_active_slice = false;
                            for (w.call_sites.items) |cs| {
                                if (cs.caller_fn != fn_decl) continue;
                                const callee_info = w.result.fns.get(cs.callee_fn) orelse continue;
                                if (callee_info.keep_c_abi) continue;
                                for (cs.args, 0..) |arg, ai| {
                                    if (ai >= callee_info.param_kinds.len) break;
                                    const dk = callee_info.param_kinds[ai];
                                    const feeds_compatible = if (pk == .opt_slice_ptr)
                                        dk == .opt_slice_ptr
                                    else
                                        dk.isSlice();
                                    if (feeds_compatible and ai + 1 < cs.args.len) {
                                        if (w.unwrapPtrRef(arg, false)) |ref| {
                                            if (ref == .param and ref.param == p_node and
                                                w.isParamRefAt(cs.args[ai + 1], fn_decl, @intCast(k + 1)))
                                            {
                                                feeds_active_slice = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if (feeds_active_slice) break;
                            }
                            if (!feeds_active_slice) {
                                w.downgradeSliceParam(fn_decl, k);
                                changed = true;
                            }
                        }
                    } else if (pk == .many_ptr and !pm.usage.indexed and !pm.usage.ptr_arith) {
                        var feeds_many = false;
                        var feeds_opt_many = false;
                        for (w.call_sites.items) |cs| {
                            if (cs.caller_fn != fn_decl) continue;
                            const callee_info = w.result.fns.get(cs.callee_fn) orelse continue;
                            if (callee_info.keep_c_abi) continue;
                            for (cs.args, 0..) |arg, ai| {
                                if (ai >= callee_info.param_kinds.len) break;
                                if (w.unwrapPtrRef(arg, false)) |ref| {
                                    if (ref == .param and ref.param == p_node) {
                                        const dk = callee_info.param_kinds[ai];
                                        if (dk == .many_ptr) feeds_many = true;
                                        if (dk == .opt_many_ptr) feeds_opt_many = true;
                                    }
                                }
                            }
                        }
                        if (!feeds_many) {
                            const new_k: PtrKind = if (feeds_opt_many and !pm.usage.flows_to_c_ptr) .opt_many_ptr else .c_ptr;
                            if (new_k != pk) {
                                info.param_kinds[k] = new_k;
                                changed = true;
                            }
                        }
                    } else if (pk == .single_ptr and !pm.usage.derefed) {
                        var feeds_single = false;
                        var feeds_opt = false;
                        for (w.flows.items) |edge| {
                            if (edge.src == .param and edge.src.param == p_node) {
                                const dk = w.getRefKind(edge.dst);
                                if (dk == .single_ptr) feeds_single = true;
                                if (dk == .opt_single_ptr) feeds_opt = true;
                            }
                        }
                        for (w.call_sites.items) |cs| {
                            if (cs.caller_fn != fn_decl) continue;
                            const callee_info = w.result.fns.get(cs.callee_fn) orelse continue;
                            if (callee_info.keep_c_abi) continue;
                            for (cs.args, 0..) |arg, ai| {
                                if (ai >= callee_info.param_kinds.len) break;
                                if (w.unwrapPtrRef(arg, false)) |ref| {
                                    if (ref == .param and ref.param == p_node) {
                                        const dk = callee_info.param_kinds[ai];
                                        if (dk == .single_ptr) feeds_single = true;
                                        if (dk == .opt_single_ptr) feeds_opt = true;
                                    }
                                }
                            }
                        }
                        if (!feeds_single) {
                            const new_k: PtrKind = if (feeds_opt and !pm.usage.flows_to_c_ptr) .opt_single_ptr else .c_ptr;
                            if (new_k != pk) {
                                info.param_kinds[k] = new_k;
                                changed = true;
                            }
                        }
                    }
                }
            }

            if (!changed) {
                converged = true;
                break;
            }
        }

        // Defensive soundness fallback: if a pathological graph did not converge
        // within `max_iters`, conservatively revert all pointer/slice refinements
        // to `.c_ptr` rather than risking an inconsistent type assignment.
        if (!converged) {
            for (w.fn_order.items) |fn_decl| {
                const info = w.result.fns.getPtr(fn_decl).?;
                @memset(info.param_kinds, .c_ptr);
            }
            for (w.locals.values()) |*lm| lm.kind = .c_ptr;
            for (w.fields.values()) |*fm| fm.kind = .c_ptr;
        }
    }

    fn materialize(w: *TuWalker) mem.Allocator.Error!void {
        for (w.fn_order.items) |fn_decl| {
            const info = w.result.fns.get(fn_decl).?;
            if (info.keep_c_abi) continue;
            const f = fn_decl.get(w.tree).function;
            const func_ty = f.qt.get(w.comp, .func).?;

            for (func_ty.params, 0..) |p, k| {
                const p_node = p.node.unpack().?;
                const pk = info.param_kinds[k];
                if (pk != .c_ptr) {
                    try w.result.param_kinds_by_node.put(w.gpa, p_node, pk);
                }
                if (pk == .slice_len_omitted and k > 0) {
                    const ptr_p_node = func_ty.params[k - 1].node.unpack().?;
                    try w.result.slice_len_to_ptr_param.put(w.gpa, p_node, ptr_p_node);
                }
            }
        }

        for (w.locals.keys(), w.locals.values()) |loc_node, lm| {
            if (lm.kind != .c_ptr) {
                try w.result.local_ptr_kinds.put(w.gpa, loc_node, lm.kind);
            }
        }

        for (w.fields.keys(), w.fields.values()) |fk, fm| {
            if (fm.kind != .c_ptr) {
                try w.result.refined_fields.put(w.gpa, fk, fm.kind);
            }
        }

        // Materialize surviving candidate native Zig enums with clean variant names.
        for (w.enum_candidates.keys(), w.enum_candidates.values()) |enum_idx, cand| {
            if (cand.disqualified) continue;
            const enum_ty = cand.enum_qt.base(w.comp).type.@"enum";
            const enum_decl = enum_ty.decl_node.get(w.tree).enum_decl;
            const variants, const owns_names = try computeEnumVariantNames(w.gpa, w.comp, enum_ty);
            var ne: NativeEnumInfo = .{
                .enum_qt = cand.enum_qt,
                .variant_names = variants,
                .owns_names = owns_names,
                .zero_variant_name = null,
            };
            errdefer ne.deinit(w.gpa);

            try w.result.enum_field_variants.ensureUnusedCapacity(w.gpa, @intCast(enum_decl.fields.len));
            try w.result.native_enums.ensureUnusedCapacity(w.gpa, 1);

            for (enum_decl.fields, variants) |field_node, vname| {
                w.result.enum_field_variants.putAssumeCapacity(field_node, .{
                    .enum_qt_idx = enum_idx,
                    .variant_name = vname,
                });
                if (ne.zero_variant_name == null) {
                    if (w.tree.value_map.get(field_node)) |val| {
                        if (val.isZero(w.comp)) ne.zero_variant_name = vname;
                    }
                }
            }
            w.result.native_enums.putAssumeCapacity(enum_idx, ne);
        }
    }
};

/// Computes clean Zig variant names for a promoted C enum.
///
/// If all enumerators share a common prefix ending with `_` (length >= 2, e.g.
/// `STATUS_` in `STATUS_OK`, `STATUS_ERR_EOF`), strips that prefix and converts
/// the suffixes to lowercase `snake_case` — ONLY if every resulting name is a
/// valid, non-empty, lowercase-starting, non-keyword, non-primitive, distinct
/// Zig identifier. Otherwise keeps the original C enumerator names.
fn computeEnumVariantNames(
    gpa: mem.Allocator,
    comp: *const aro.Compilation,
    enum_ty: aro.TypeStore.Type.Enum,
) mem.Allocator.Error!struct { []const []const u8, bool } {
    const n = enum_ty.fields.len;
    std.debug.assert(n > 0);

    // Find longest common prefix across all enumerator names, trimmed back to `_`.
    var prefix: []const u8 = enum_ty.fields[0].name.lookup(comp);
    for (enum_ty.fields[1..]) |f| {
        const name = f.name.lookup(comp);
        const min_len = @min(prefix.len, name.len);
        var k: usize = 0;
        while (k < min_len and prefix[k] == name[k]) : (k += 1) {}
        prefix = prefix[0..k];
    }
    const prefix_len: usize = if (mem.lastIndexOfScalar(u8, prefix, '_')) |u_pos|
        if (u_pos >= 1) u_pos + 1 else 0
    else
        0;

    try_strip: {
        if (prefix_len < 2) break :try_strip;

        var stripped = try gpa.alloc([]const u8, n);
        var built: usize = 0;
        errdefer {
            for (stripped[0..built]) |s| gpa.free(s);
            gpa.free(stripped);
        }

        var valid = true;
        for (enum_ty.fields, 0..) |f, i| {
            const raw = f.name.lookup(comp)[prefix_len..];
            if (raw.len == 0) {
                valid = false;
                break;
            }
            const buf = try gpa.alloc(u8, raw.len);
            for (raw, 0..) |ch, ci| {
                buf[ci] = std.ascii.toLower(ch);
            }
            stripped[i] = buf;
            built += 1;

            if (!(buf[0] >= 'a' and buf[0] <= 'z')) {
                valid = false;
                break;
            }
            for (buf) |ch| {
                if (!((ch >= 'a' and ch <= 'z') or (ch >= '0' and ch <= '9') or ch == '_')) {
                    valid = false;
                    break;
                }
            }
            if (!valid) break;
            if (mem.eql(u8, buf, "_") or
                std.zig.Token.getKeyword(buf) != null or
                std.zig.primitives.isPrimitive(buf))
            {
                valid = false;
                break;
            }
            for (stripped[0..i]) |prev| {
                if (mem.eql(u8, prev, buf)) {
                    valid = false;
                    break;
                }
            }
            if (!valid) break;
        }

        if (valid) {
            return .{ stripped, true };
        }
        for (stripped[0..built]) |s| gpa.free(s);
        gpa.free(stripped);
    }

    const orig = try gpa.alloc([]const u8, n);
    for (enum_ty.fields, 0..) |f, i| {
        orig[i] = f.name.lookup(comp);
    }
    return .{ orig, false };
}

const BodyDemoteFlags = struct {
    always_demotes: bool = false,
    has_goto: bool = false,
    /// True when the body calls `__builtin_va_arg` (lowered to `@cVaArg`).
    /// Zig rejects `@cVaArg` inside `callconv(.auto)` functions (`auto does not
    /// support var args`), so functions containing `__builtin_va_arg` must
    /// keep `callconv(.c)` (`keep_c_abi = true`).
    uses_c_va_arg: bool = false,
};

fn scanBodyDemoteFlags(tree: *const Tree, node_idx: Node.Index) BodyDemoteFlags {
    var flags: BodyDemoteFlags = .{};
    scanBodyDemoteRec(tree, node_idx, &flags);
    return flags;
}

fn scanBodyDemoteRec(tree: *const Tree, node_idx: Node.Index, flags: *BodyDemoteFlags) void {
    if (flags.always_demotes) return;
    switch (node_idx.get(tree)) {
        .asm_stmt,
        .computed_goto_stmt,
        .addr_of_label,
        .codegen_diagnostic,
        .imaginary_literal,
        .imag_expr,
        .real_expr,
        .builtin_va_arg_pack,
        .builtin_va_arg_pack_len,
        => {
            flags.always_demotes = true;
        },
        .goto_stmt => {
            flags.has_goto = true;
        },
        .switch_stmt => |s| {
            scanBodyDemoteRec(tree, s.cond, flags);
            if (s.body.get(tree) != .compound_stmt) {
                flags.always_demotes = true;
                return;
            }
            scanBodyDemoteRec(tree, s.body, flags);
        },
        .compound_stmt => |c| {
            for (c.body) |s| scanBodyDemoteRec(tree, s, flags);
        },
        .labeled_stmt => |l| scanBodyDemoteRec(tree, l.body, flags),
        .if_stmt => |if_s| {
            scanBodyDemoteRec(tree, if_s.cond, flags);
            scanBodyDemoteRec(tree, if_s.then_body, flags);
            if (if_s.else_body) |eb| scanBodyDemoteRec(tree, eb, flags);
        },
        .while_stmt => |wh| {
            scanBodyDemoteRec(tree, wh.cond, flags);
            scanBodyDemoteRec(tree, wh.body, flags);
        },
        .do_while_stmt => |d| {
            scanBodyDemoteRec(tree, d.body, flags);
            scanBodyDemoteRec(tree, d.cond, flags);
        },
        .for_stmt => |f| {
            if (f.init) |n| scanBodyDemoteRec(tree, n, flags);
            if (f.cond) |n| scanBodyDemoteRec(tree, n, flags);
            if (f.incr) |n| scanBodyDemoteRec(tree, n, flags);
            scanBodyDemoteRec(tree, f.body, flags);
        },
        .case_stmt => |c| {
            scanBodyDemoteRec(tree, c.start, flags);
            if (c.end) |e| scanBodyDemoteRec(tree, e, flags);
            scanBodyDemoteRec(tree, c.body, flags);
        },
        .default_stmt => |d| scanBodyDemoteRec(tree, d.body, flags),
        .return_stmt => |r| switch (r.operand) {
            .expr => |e| scanBodyDemoteRec(tree, e, flags),
            .implicit, .none => {},
        },
        .decl_stmt => |ds| {
            for (ds.decls) |d| scanBodyDemoteRec(tree, d, flags);
        },
        .variable => |v| {
            if (v.initializer) |init_n| scanBodyDemoteRec(tree, init_n, flags);
        },
        .stmt_expr => |se| scanBodyDemoteRec(tree, se.operand, flags),
        .paren_expr, .deref_expr, .addr_of_expr, .plus_expr, .negate_expr, .bit_not_expr, .bool_not_expr, .pre_inc_expr, .pre_dec_expr, .post_inc_expr, .post_dec_expr => |u| scanBodyDemoteRec(tree, u.operand, flags),
        .cast => |c| scanBodyDemoteRec(tree, c.operand, flags),
        .assign_expr,
        .mul_assign_expr,
        .div_assign_expr,
        .mod_assign_expr,
        .add_assign_expr,
        .sub_assign_expr,
        .shl_assign_expr,
        .shr_assign_expr,
        .bit_and_assign_expr,
        .bit_xor_assign_expr,
        .bit_or_assign_expr,
        .comma_expr,
        .bool_or_expr,
        .bool_and_expr,
        .bit_or_expr,
        .bit_xor_expr,
        .bit_and_expr,
        .equal_expr,
        .not_equal_expr,
        .less_than_expr,
        .less_than_equal_expr,
        .greater_than_expr,
        .greater_than_equal_expr,
        .shl_expr,
        .shr_expr,
        .add_expr,
        .sub_expr,
        .mul_expr,
        .div_expr,
        .mod_expr,
        => |b| {
            scanBodyDemoteRec(tree, b.lhs, flags);
            scanBodyDemoteRec(tree, b.rhs, flags);
        },
        .array_access_expr => |aa| {
            scanBodyDemoteRec(tree, aa.base, flags);
            scanBodyDemoteRec(tree, aa.index, flags);
        },
        .member_access_expr, .member_access_ptr_expr => |ma| scanBodyDemoteRec(tree, ma.base, flags),
        .call_expr => |call| {
            scanBodyDemoteRec(tree, call.callee, flags);
            for (call.args) |a| scanBodyDemoteRec(tree, a, flags);
        },
        .builtin_call_expr => |call| {
            if (mem.eql(u8, tree.tokSlice(call.builtin_tok), "__builtin_va_arg")) {
                flags.uses_c_va_arg = true;
            }
            for (call.args) |a| scanBodyDemoteRec(tree, a, flags);
        },
        .struct_init_expr, .array_init_expr => |ci| {
            for (ci.items) |item| scanBodyDemoteRec(tree, item, flags);
        },
        .union_init_expr => |ui| {
            if (ui.initializer) |init_n| scanBodyDemoteRec(tree, init_n, flags);
        },
        .compound_literal_expr => |cl| scanBodyDemoteRec(tree, cl.initializer, flags),
        .generic_expr => |g| scanBodyDemoteRec(tree, g.chosen, flags),
        .generic_association_expr => |g| scanBodyDemoteRec(tree, g.expr, flags),
        .generic_default_expr => |g| scanBodyDemoteRec(tree, g.expr, flags),
        .binary_cond_expr, .cond_expr, .builtin_choose_expr => |c| {
            scanBodyDemoteRec(tree, c.cond, flags);
            scanBodyDemoteRec(tree, c.then_expr, flags);
            scanBodyDemoteRec(tree, c.else_expr, flags);
        },
        else => {},
    }
}

// ============================================================================
// Null-checked optional slice (`?[]T` / `?[]const T`) soundness verification
// ============================================================================

fn peelBoolCondWrappers(tree: *const Tree, expr: Node.Index) Node.Index {
    var cur = expr;
    while (true) {
        switch (cur.get(tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.implicit and (c.kind == .no_op or c.kind == .int_to_bool or c.kind == .pointer_to_bool or c.kind == .lval_to_rval)) {
                cur = c.operand;
            } else return cur,
            else => return cur,
        }
    }
}

fn isDirectPtrParamRef(tree: *const Tree, comp: *const aro.Compilation, expr: Node.Index, ptr_param: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .lval_to_rval, .pointer_to_bool => cur = c.operand,
                .no_op, .bitcast => if (c.implicit and c.operand.qt(tree).isPointer(comp)) {
                    cur = c.operand;
                } else return false,
                else => return false,
            },
            .decl_ref_expr => |dr| return dr.decl == ptr_param,
            else => return false,
        }
    }
}

fn isNonNullCheckOf(tree: *const Tree, comp: *const aro.Compilation, expr: Node.Index, ptr_param: Node.Index) bool {
    const cur = peelBoolCondWrappers(tree, expr);
    return switch (cur.get(tree)) {
        .not_equal_expr => |b| (isDirectPtrParamRef(tree, comp, b.lhs, ptr_param) and isNullPointerExpr(tree, comp, b.rhs)) or
            (isDirectPtrParamRef(tree, comp, b.rhs, ptr_param) and isNullPointerExpr(tree, comp, b.lhs)),
        .bool_not_expr => |u| isNullCheckOf(tree, comp, u.operand, ptr_param),
        else => isDirectPtrParamRef(tree, comp, cur, ptr_param),
    };
}

fn isNullCheckOf(tree: *const Tree, comp: *const aro.Compilation, expr: Node.Index, ptr_param: Node.Index) bool {
    const cur = peelBoolCondWrappers(tree, expr);
    return switch (cur.get(tree)) {
        .equal_expr => |b| (isDirectPtrParamRef(tree, comp, b.lhs, ptr_param) and isNullPointerExpr(tree, comp, b.rhs)) or
            (isDirectPtrParamRef(tree, comp, b.rhs, ptr_param) and isNullPointerExpr(tree, comp, b.lhs)),
        .bool_not_expr => |u| isNonNullCheckOf(tree, comp, u.operand, ptr_param),
        else => false,
    };
}

fn isNoreturnCall(tree: *const Tree, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.kind == .to_void or c.kind == .no_op) {
                cur = c.operand;
            } else break,
            else => break,
        }
    }
    const call = switch (cur.get(tree)) {
        .call_expr => |c| c,
        else => return false,
    };
    var callee = call.callee;
    while (true) {
        switch (callee.get(tree)) {
            .paren_expr => |p| callee = p.operand,
            .cast => |c| if (c.kind == .function_to_pointer or (c.kind == .no_op and c.implicit)) {
                callee = c.operand;
            } else return false,
            .decl_ref_expr => |dr| {
                if (dr.decl.get(tree) != .function) return false;
                if (tree.attr_map.hasAttribute(dr.decl, .noreturn)) return true;
                const canon = canonicalFnDecl(tree, dr.decl);
                return tree.attr_map.hasAttribute(canon, .noreturn);
            },
            else => return false,
        }
    }
}

fn stmtContainsLabel(tree: *const Tree, stmt: Node.Index) bool {
    return switch (stmt.get(tree)) {
        .labeled_stmt => true,
        .compound_stmt => |c| {
            for (c.body) |s| if (stmtContainsLabel(tree, s)) return true;
            return false;
        },
        .if_stmt => |if_s| stmtContainsLabel(tree, if_s.then_body) or
            (if (if_s.else_body) |eb| stmtContainsLabel(tree, eb) else false),
        .while_stmt => |wh| stmtContainsLabel(tree, wh.body),
        .do_while_stmt => |d| stmtContainsLabel(tree, d.body),
        .for_stmt => |f| stmtContainsLabel(tree, f.body),
        .switch_stmt => |s| stmtContainsLabel(tree, s.body),
        .case_stmt => |c| stmtContainsLabel(tree, c.body),
        .default_stmt => |d| stmtContainsLabel(tree, d.body),
        else => false,
    };
}

fn stmtAlwaysExits(tree: *const Tree, stmt: Node.Index) bool {
    var cur = stmt;
    while (true) {
        switch (cur.get(tree)) {
            .paren_expr => |p| cur = p.operand,
            .stmt_expr => |u| cur = u.operand,
            .labeled_stmt => |l| cur = l.body,
            .cast => |c| if (c.kind == .to_void or c.kind == .no_op) {
                cur = c.operand;
            } else break,
            else => break,
        }
    }
    return switch (cur.get(tree)) {
        .return_stmt => true,
        .call_expr => isNoreturnCall(tree, cur),
        .compound_stmt => |c| {
            var exits = false;
            for (c.body) |s| {
                // Any label inside the block may be entered via `goto`,
                // invalidating an earlier `return` (e.g. `if (c) goto skip; return 0; skip: ;`).
                if (stmtContainsLabel(tree, s)) {
                    exits = false;
                }
                if (!exits and stmtAlwaysExits(tree, s)) {
                    exits = true;
                }
            }
            return exits;
        },
        .if_stmt => |if_s| if (if_s.else_body) |eb|
            stmtAlwaysExits(tree, if_s.then_body) and stmtAlwaysExits(tree, eb)
        else
            false,
        else => false,
    };
}

/// Checks whether a boolean-OR chain `cond` establishes `ptr_param != NULL`
/// whenever `cond` evaluates to false, without evaluating `len_param` before
/// `ptr_param == NULL` has short-circuited.
fn boolOrGuardedNullCheck(
    tree: *const Tree,
    comp: *const aro.Compilation,
    cond: Node.Index,
    ptr_param: Node.Index,
    len_param: Node.Index,
) bool {
    const cur = peelBoolCondWrappers(tree, cond);
    if (isNullCheckOf(tree, comp, cur, ptr_param)) return true;
    return switch (cur.get(tree)) {
        .bool_or_expr => |b| {
            if (boolOrGuardedNullCheck(tree, comp, b.lhs, ptr_param, len_param)) return true;
            if (exprReferencesDecl(tree, comp, b.lhs, len_param)) return false;
            return boolOrGuardedNullCheck(tree, comp, b.rhs, ptr_param, len_param);
        },
        else => false,
    };
}

/// Checks whether a boolean-AND chain `cond` establishes `ptr_param != NULL`
/// whenever `cond` evaluates to true, without evaluating `len_param` before
/// `ptr_param != NULL` has been established.
fn boolAndGuardedNonNullCheck(
    tree: *const Tree,
    comp: *const aro.Compilation,
    cond: Node.Index,
    ptr_param: Node.Index,
    len_param: Node.Index,
) bool {
    const cur = peelBoolCondWrappers(tree, cond);
    if (isNonNullCheckOf(tree, comp, cur, ptr_param)) return true;
    return switch (cur.get(tree)) {
        .bool_and_expr => |b| {
            if (boolAndGuardedNonNullCheck(tree, comp, b.lhs, ptr_param, len_param)) return true;
            if (exprReferencesDecl(tree, comp, b.lhs, len_param)) return false;
            return boolAndGuardedNonNullCheck(tree, comp, b.rhs, ptr_param, len_param);
        },
        else => false,
    };
}

/// Returns true iff `stmt` guarantees `ptr_param != NULL` on fallthrough
/// (via early `return` or `noreturn` call like `assert`/`abort`) and never
/// reads `len_param` when `ptr_param == NULL`.
fn isEarlyExitNullGuard(
    tree: *const Tree,
    comp: *const aro.Compilation,
    stmt: Node.Index,
    ptr_param: Node.Index,
    len_param: Node.Index,
) bool {
    var cur = stmt;
    while (true) {
        switch (cur.get(tree)) {
            .paren_expr => |p| cur = p.operand,
            .stmt_expr => |u| cur = u.operand,
            .cast => |c| if (c.kind == .to_void or c.kind == .no_op) {
                cur = c.operand;
            } else break,
            .comma_expr => |b| {
                // glibc `assert(data != NULL)` expands to `((void)sizeof(data != NULL ? 1 : 0), ({ if (data != NULL) ; else __assert_fail(...); }))`.
                if (exprReferencesDecl(tree, comp, b.lhs, len_param)) return false;
                cur = b.rhs;
            },
            .compound_stmt => |cs| {
                if (cs.body.len == 1) {
                    cur = cs.body[0];
                } else break;
            },
            else => break,
        }
    }
    return switch (cur.get(tree)) {
        .if_stmt => |if_s| {
            if (boolOrGuardedNullCheck(tree, comp, if_s.cond, ptr_param, len_param) and
                stmtAlwaysExits(tree, if_s.then_body) and
                !exprReferencesDecl(tree, comp, if_s.then_body, len_param))
            {
                return true;
            }
            if (if_s.else_body) |eb| {
                if (boolAndGuardedNonNullCheck(tree, comp, if_s.cond, ptr_param, len_param) and
                    stmtAlwaysExits(tree, eb) and
                    !exprReferencesDecl(tree, comp, eb, len_param))
                {
                    return true;
                }
            }
            return false;
        },
        .cond_expr => |ce| {
            // Standard `assert(data != NULL)` expansion: `((data != NULL) ? (void)0 : __assert_fail(...))`.
            if (isNonNullCheckOf(tree, comp, ce.cond, ptr_param) and
                !exprReferencesDecl(tree, comp, ce.then_expr, len_param) and
                stmtAlwaysExits(tree, ce.else_expr) and
                !exprReferencesDecl(tree, comp, ce.else_expr, len_param))
            {
                return true;
            }
            if (isNullCheckOf(tree, comp, ce.cond, ptr_param) and
                stmtAlwaysExits(tree, ce.then_expr) and
                !exprReferencesDecl(tree, comp, ce.then_expr, len_param) and
                !exprReferencesDecl(tree, comp, ce.else_expr, len_param))
            {
                return true;
            }
            return false;
        },
        else => false,
    };
}

fn exprOnlyUsesLenUnderNonNull(
    tree: *const Tree,
    comp: *const aro.Compilation,
    expr: Node.Index,
    ptr_param: Node.Index,
    len_param: Node.Index,
) bool {
    if (!exprReferencesDecl(tree, comp, expr, len_param)) return true;
    const cur = peelBoolCondWrappers(tree, expr);
    return switch (cur.get(tree)) {
        .cond_expr => |ce| {
            if (boolAndGuardedNonNullCheck(tree, comp, ce.cond, ptr_param, len_param) and
                !exprReferencesDecl(tree, comp, ce.else_expr, len_param))
            {
                return true;
            }
            if (boolOrGuardedNullCheck(tree, comp, ce.cond, ptr_param, len_param) and
                !exprReferencesDecl(tree, comp, ce.then_expr, len_param))
            {
                return true;
            }
            return false;
        },
        else => false,
    };
}

fn stmtOnlyUsesLenUnderNonNull(
    tree: *const Tree,
    comp: *const aro.Compilation,
    stmt: Node.Index,
    ptr_param: Node.Index,
    len_param: Node.Index,
) bool {
    if (!exprReferencesDecl(tree, comp, stmt, len_param)) return true;
    return switch (stmt.get(tree)) {
        .if_stmt => |if_s| {
            if (boolAndGuardedNonNullCheck(tree, comp, if_s.cond, ptr_param, len_param)) {
                return if (if_s.else_body) |eb| !exprReferencesDecl(tree, comp, eb, len_param) else true;
            }
            if (isNullCheckOf(tree, comp, if_s.cond, ptr_param)) {
                return !exprReferencesDecl(tree, comp, if_s.then_body, len_param);
            }
            return false;
        },
        .return_stmt => |r| switch (r.operand) {
            .expr => |e| exprOnlyUsesLenUnderNonNull(tree, comp, e, ptr_param, len_param),
            .implicit, .none => true,
        },
        else => false,
    };
}

/// Proves that `len_param` is NEVER read when `ptr_param == NULL` inside
/// `body_node`, making it sound to pair `(ptr_param, len_param)` into a single
/// Zig optional slice `?[]T` / `?[]const T` (whose length only exists when
/// non-null). Rejects functions that inspect `len_param` prior to establishing
/// `ptr_param != NULL` (which would diverge on `(NULL, non_zero)` calls).
fn isLenGuardedByNonNull(
    tree: *const Tree,
    comp: *const aro.Compilation,
    body_node: Node.Index,
    ptr_param: Node.Index,
    len_param: Node.Index,
) bool {
    const compound = switch (body_node.get(tree)) {
        .compound_stmt => |c| c,
        else => return false,
    };
    var non_null_established = false;
    for (compound.body) |stmt| {
        if (stmt.get(tree) == .labeled_stmt) {
            // A `goto` could jump directly to this label, bypassing prior guards.
            non_null_established = false;
        }
        if (non_null_established) continue;
        if (isEarlyExitNullGuard(tree, comp, stmt, ptr_param, len_param)) {
            non_null_established = true;
            continue;
        }
        if (!stmtOnlyUsesLenUnderNonNull(tree, comp, stmt, ptr_param, len_param)) {
            return false;
        }
    }
    return true;
}

/// Returns true if `qt` or any nested array element type of `qt` is `const`.
///
/// Per C99 §6.7.3p8, qualifiers on an array type attach to its element type,
/// while member access on a `const`-qualified struct places `const` on the
/// outer array `QualType`. Walking both levels ensures Zig pointer/slice types
/// (which carry `const` on the pointer rather than on `[N]T`) stay consistent.
pub fn isArrayOrElemConst(comp: *const aro.Compilation, qt: aro.QualType) bool {
    var cur = qt;
    while (true) {
        if (cur.@"const") return true;
        if (cur.get(comp, .array)) |arr| {
            cur = arr.elem;
        } else return false;
    }
}

/// Returns true if `qt` or any nested array element type of `qt` is `volatile`.
/// Mirrors `isArrayOrElemConst` for `volatile` propagation onto Zig pointers.
pub fn isArrayOrElemVolatile(comp: *const aro.Compilation, qt: aro.QualType) bool {
    var cur = qt;
    while (true) {
        if (cur.@"volatile") return true;
        if (cur.get(comp, .array)) |arr| {
            cur = arr.elem;
        } else return false;
    }
}
