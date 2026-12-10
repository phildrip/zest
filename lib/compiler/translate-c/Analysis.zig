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

/// Per-declaration usage table keyed by exact Aro `.param` / `.variable` `Node.Index`.
vars: std.AutoHashMapUnmanaged(Node.Index, VarInfo) = .empty,
/// Verified structured forward-`goto` lowering plan for this function.
goto_plan: GotoPlan = .{},

pub fn deinit(self: *Analysis, gpa: mem.Allocator) void {
    self.vars.deinit(gpa);
    self.goto_plan.deinit(gpa);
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
    var usage: SubtreeUsage = .{};
    scanSubtreeNode(tree, comp, root, target_decl, &usage, false);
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
                // Peel parens on `aa.base` to check whether this subscript
                // indexes a local array (via Aro's implicit `array_to_pointer`
                // decay) or a local vector, vs. a pointer variable.
                var base = aa.base;
                while (base.get(tree) == .paren_expr) {
                    base = base.get(tree).paren_expr.operand;
                }
                switch (base.get(tree)) {
                    .cast => |c| if (c.kind == .array_to_pointer) {
                        cur = c.operand;
                        continue;
                    } else return null,
                    else => {
                        const base_qt = base.qt(tree);
                        if (base_qt.is(comp, .vector) or base_qt.is(comp, .array)) {
                            cur = base;
                            continue;
                        }
                        return null;
                    },
                }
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
};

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
) void {
    switch (qt._index) {
        .invalid, .auto_type, .c23_auto, .declarator_combine => return,
        else => {},
    }
    switch (qt.type(comp)) {
        .typeof => |to| {
            if (to.expr) |expr| scanSubtreeNode(tree, comp, expr, target_decl, usage, true);
            scanQualType(tree, comp, to.base, target_decl, usage);
        },
        .pointer => |p| scanQualType(tree, comp, p.child, target_decl, usage),
        .array => |a| scanQualType(tree, comp, a.elem, target_decl, usage),
        .vector => |v| scanQualType(tree, comp, v.elem, target_decl, usage),
        .func => |f| {
            scanQualType(tree, comp, f.return_type, target_decl, usage);
            for (f.params) |param| scanQualType(tree, comp, param.qt, target_decl, usage);
        },
        .block => |b| scanQualType(tree, comp, b.func, target_decl, usage),
        .atomic, .complex => |inner| scanQualType(tree, comp, inner, target_decl, usage),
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
) void {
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
            scanSubtreeNode(tree, comp, b.lhs, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, b.rhs, target_decl, usage, in_typeof);
        },

        .pre_inc_expr,
        .pre_dec_expr,
        .post_inc_expr,
        .post_dec_expr,
        => |u| {
            if (findLvalueRootDecl(tree, comp, u.operand)) |dr| {
                if (dr.decl == target_decl) usage.mutated = true;
            }
            scanSubtreeNode(tree, comp, u.operand, target_decl, usage, in_typeof);
        },

        .addr_of_expr => |u| {
            if (findLvalueRootDecl(tree, comp, u.operand)) |dr| {
                if (dr.decl == target_decl) usage.addr_taken = true;
            }
            scanSubtreeNode(tree, comp, u.operand, target_decl, usage, in_typeof);
        },

        .cast => |c| {
            if (c.kind == .array_to_pointer) {
                if (findLvalueRootDecl(tree, comp, c.operand)) |dr| {
                    if (dr.decl == target_decl) usage.addr_taken = true;
                }
            }
            scanQualType(tree, comp, c.qt, target_decl, usage);
            scanSubtreeNode(tree, comp, c.operand, target_decl, usage, in_typeof);
        },

        .array_access_expr => |aa| {
            const base = blk: {
                const base_node = aa.base.get(tree);
                if (base_node == .cast and base_node.cast.kind == .array_to_pointer) {
                    break :blk base_node.cast.operand;
                }
                break :blk aa.base;
            };
            scanSubtreeNode(tree, comp, base, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, aa.index, target_decl, usage, in_typeof);
        },

        .compound_stmt => |c| {
            for (c.body) |stmt| scanSubtreeNode(tree, comp, stmt, target_decl, usage, in_typeof);
        },
        .labeled_stmt => |l| scanSubtreeNode(tree, comp, l.body, target_decl, usage, in_typeof),
        .if_stmt => |if_s| {
            scanSubtreeNode(tree, comp, if_s.cond, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, if_s.then_body, target_decl, usage, in_typeof);
            if (if_s.else_body) |eb| scanSubtreeNode(tree, comp, eb, target_decl, usage, in_typeof);
        },
        .switch_stmt => |s| {
            scanSubtreeNode(tree, comp, s.cond, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, s.body, target_decl, usage, in_typeof);
        },
        .case_stmt => |c| {
            scanSubtreeNode(tree, comp, c.start, target_decl, usage, in_typeof);
            if (c.end) |e| scanSubtreeNode(tree, comp, e, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, c.body, target_decl, usage, in_typeof);
        },
        .default_stmt => |d| scanSubtreeNode(tree, comp, d.body, target_decl, usage, in_typeof),
        .while_stmt => |wh| {
            scanSubtreeNode(tree, comp, wh.cond, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, wh.body, target_decl, usage, in_typeof);
        },
        .do_while_stmt => |d| {
            scanSubtreeNode(tree, comp, d.body, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, d.cond, target_decl, usage, in_typeof);
        },
        .for_stmt => |f| {
            if (f.init) |init_n| scanSubtreeNode(tree, comp, init_n, target_decl, usage, in_typeof);
            if (f.cond) |cond_n| scanSubtreeNode(tree, comp, cond_n, target_decl, usage, in_typeof);
            if (f.incr) |incr_n| scanSubtreeNode(tree, comp, incr_n, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, f.body, target_decl, usage, in_typeof);
        },
        .computed_goto_stmt => |g| scanSubtreeNode(tree, comp, g.expr, target_decl, usage, in_typeof),
        .return_stmt => |r| switch (r.operand) {
            .expr => |e| scanSubtreeNode(tree, comp, e, target_decl, usage, in_typeof),
            .implicit, .none => {},
        },
        .asm_stmt => |a| {
            scanSubtreeNode(tree, comp, a.asm_str, target_decl, usage, in_typeof);
            for (a.outputs) |op| {
                if (findLvalueRootDecl(tree, comp, op.expr)) |dr| {
                    if (dr.decl == target_decl) usage.mutated = true;
                }
                scanSubtreeNode(tree, comp, op.expr, target_decl, usage, in_typeof);
            }
            for (a.inputs) |op| scanSubtreeNode(tree, comp, op.expr, target_decl, usage, in_typeof);
        },
        .decl_stmt => |ds| {
            for (ds.decls) |d| scanSubtreeNode(tree, comp, d, target_decl, usage, in_typeof);
        },
        .variable => |v| {
            scanQualType(tree, comp, v.qt, target_decl, usage);
            if (v.initializer) |init_n| scanSubtreeNode(tree, comp, init_n, target_decl, usage, in_typeof);
        },
        .typedef => |td| scanQualType(tree, comp, td.qt, target_decl, usage),
        .static_assert => |sa| {
            scanSubtreeNode(tree, comp, sa.cond, target_decl, usage, in_typeof);
            if (sa.message) |m| scanSubtreeNode(tree, comp, m, target_decl, usage, in_typeof);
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
            scanSubtreeNode(tree, comp, b.lhs, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, b.rhs, target_decl, usage, in_typeof);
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
        => |u| scanSubtreeNode(tree, comp, u.operand, target_decl, usage, in_typeof),

        .member_access_expr, .member_access_ptr_expr => |ma| {
            scanSubtreeNode(tree, comp, ma.base, target_decl, usage, in_typeof);
        },
        .call_expr => |call| {
            scanSubtreeNode(tree, comp, call.callee, target_decl, usage, in_typeof);
            for (call.args) |arg| scanSubtreeNode(tree, comp, arg, target_decl, usage, in_typeof);
        },
        .builtin_call_expr => |call| {
            for (call.args) |arg| scanSubtreeNode(tree, comp, arg, target_decl, usage, in_typeof);
        },
        .builtin_convertvector => |cv| {
            scanQualType(tree, comp, cv.dest_qt, target_decl, usage);
            scanSubtreeNode(tree, comp, cv.operand, target_decl, usage, in_typeof);
        },
        .builtin_types_compatible_p => |tc| {
            scanQualType(tree, comp, tc.lhs, target_decl, usage);
            scanQualType(tree, comp, tc.rhs, target_decl, usage);
        },
        .builtin_shufflevector => |sv| {
            scanSubtreeNode(tree, comp, sv.lhs, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, sv.rhs, target_decl, usage, in_typeof);
            for (sv.indexes) |idx| scanSubtreeNode(tree, comp, idx, target_decl, usage, in_typeof);
        },
        .compound_literal_expr => |cl| {
            scanQualType(tree, comp, cl.qt, target_decl, usage);
            scanSubtreeNode(tree, comp, cl.initializer, target_decl, usage, in_typeof);
        },
        .sizeof_expr, .alignof_expr => |ti| {
            if (ti.expr) |inner| {
                scanSubtreeNode(tree, comp, inner, target_decl, usage, in_typeof);
            } else {
                scanQualType(tree, comp, ti.operand_qt, target_decl, usage);
            }
        },
        .generic_expr => |g| scanSubtreeNode(tree, comp, g.chosen, target_decl, usage, in_typeof),
        .generic_association_expr => |g| {
            scanQualType(tree, comp, g.association_qt, target_decl, usage);
            scanSubtreeNode(tree, comp, g.expr, target_decl, usage, in_typeof);
        },
        .generic_default_expr => |g| scanSubtreeNode(tree, comp, g.expr, target_decl, usage, in_typeof),
        .binary_cond_expr, .cond_expr, .builtin_choose_expr => |c| {
            scanSubtreeNode(tree, comp, c.cond, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, c.then_expr, target_decl, usage, in_typeof);
            scanSubtreeNode(tree, comp, c.else_expr, target_decl, usage, in_typeof);
        },
        .array_init_expr, .struct_init_expr => |ci| {
            for (ci.items) |item| scanSubtreeNode(tree, comp, item, target_decl, usage, in_typeof);
        },
        .union_init_expr => |ui| {
            if (ui.initializer) |init_n| scanSubtreeNode(tree, comp, init_n, target_decl, usage, in_typeof);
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
