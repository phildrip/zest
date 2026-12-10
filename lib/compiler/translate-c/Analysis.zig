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

/// Returns true if `expr` is a C null pointer constant (`NULL`, `nullptr`,
/// `(void*)0`, `0` converted via `.null_to_pointer`), peeling parentheses and
/// no-op / pointer bitcasts.
pub fn isNullPointerExpr(tree: *const Tree, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(tree)) {
            .nullptr_literal => return true,
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .null_to_pointer => return true,
                .no_op, .bitcast => cur = c.operand,
                else => return false,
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

/// Returns true if `qt` is opaque or would be demoted to `opaque {}` in Zig
/// (incomplete record, `void`, unsupported field types such as `_Atomic`,
/// `_Complex`, or unsupported float formats, records with bitfields, or
/// records directly containing an opaque value/array field). Bounded recursion
/// prevents cycles.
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
        .@"struct", .@"union" => |record_ty| {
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
            if ((isNullPointerExpr(tree, b.lhs) and isDirectDeclRef(tree, b.rhs, target_decl)) or
                (isNullPointerExpr(tree, b.rhs) and isDirectDeclRef(tree, b.lhs, target_decl)))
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
    /// `size_t` length parameter absorbed into the preceding `.slice_ptr` param.
    slice_len_omitted,

    pub inline fn isOptional(self: PtrKind) bool {
        return self == .opt_single_ptr or self == .opt_many_ptr;
    }

    /// True iff a Zig expression of type `self` implicitly coerces to `[*c]T`.
    /// Note that in Zig `*T` and `[*]T` coerce to `[*c]T`, while `?*T`, `?[*]T`,
    /// and `[]T` do NOT.
    pub inline fn coercesToCPtr(self: PtrKind) bool {
        return switch (self) {
            .c_ptr, .single_ptr, .many_ptr => true,
            .opt_single_ptr, .opt_many_ptr, .slice_ptr, .slice_len_omitted => false,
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

/// Whole-translation-unit pointer, slice, struct-field, and ABI analysis for
/// idiomatic mode.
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

    pub fn analyze(
        gpa: mem.Allocator,
        tree: *const Tree,
        comp: *const aro.Compilation,
        func_bodies: bool,
    ) mem.Allocator.Error!TuInfo {
        var result: TuInfo = .{};
        errdefer result.deinit(gpa);

        var w: TuWalker = .{
            .gpa = gpa,
            .tree = tree,
            .comp = comp,
            .func_bodies = func_bodies,
            .result = &result,
        };
        defer w.deinit();

        try w.preRegisterDecls();
        try w.walkTranslationUnit();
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

const EqConstraint = struct {
    a: PtrRef,
    b: PtrRef,
};

const CallSite = struct {
    caller_fn: ?Node.Index,
    callee_fn: Node.Index,
    args: []const Node.Index,
};

const TuWalker = struct {
    gpa: mem.Allocator,
    tree: *const Tree,
    comp: *const aro.Compilation,
    func_bodies: bool,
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
    eq_constraints: std.ArrayList(EqConstraint) = .empty,
    call_sites: std.ArrayList(CallSite) = .empty,

    current_fn: ?Node.Index = null,
    in_typeof: bool = false,
    in_sizeof: bool = false,
    in_bad_cast: bool = false,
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
        w.eq_constraints.deinit(w.gpa);
        w.call_sites.deinit(w.gpa);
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
                const gop = try w.seen_structs.getOrPut(w.gpa, @backingInt(norm_qt._index));
                if (gop.found_existing) return;
                if (record_ty.layout == null) return;
                if (isOpaqueOrDemotedType(w.comp, norm_qt, 16)) return;
                for (record_ty.fields, 0..) |field, fi| {
                    if (isRefinablePointerQt(w.comp, field.qt)) {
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

    /// Returns true if `body_node` contains constructs that cause `Translator`
    /// to demote the function to `extern fn` (inline assembly, computed goto /
    /// label addresses, complex/imaginary ops, va_arg_pack, non-compound
    /// `switch` body, codegen diagnostics, or an invalid forward-goto plan).
    fn bodyMayDemoteToExtern(w: *TuWalker, body_node: Node.Index) mem.Allocator.Error!bool {
        const flags = scanBodyDemoteFlags(w.tree, body_node);
        if (flags.always_demotes) return true;
        if (!flags.has_goto) return false;
        var fn_an = try Analysis.analyze(w.gpa, w.tree, w.comp, body_node);
        defer fn_an.deinit(w.gpa);
        return !fn_an.goto_plan.valid;
    }

    fn preRegisterDecls(w: *TuWalker) mem.Allocator.Error!void {
        for (w.tree.root_decls.items) |decl| {
            switch (decl.get(w.tree)) {
                .struct_decl => |sd| try w.registerStructsInQt(sd.container_qt),
                .union_decl => |ud| try w.registerStructsInQt(ud.container_qt),
                .typedef => |td| try w.registerStructsInQt(td.qt),
                .variable => |v| try w.registerStructsInQt(v.qt),
                .function => |f| {
                    try w.root_fn_decls.put(w.gpa, decl, {});
                    try w.registerStructsInQt(f.qt);
                    if (f.definition != null) continue;

                    const func_ty = f.qt.get(w.comp, .func) orelse continue;
                    const fn_name = w.tree.tokSlice(f.name_tok);
                    const has_body = f.body != null and func_ty.kind == .normal and w.func_bodies;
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

                    const keep_c_abi = !has_body or is_main or c_abi_attr or non_strong or
                        non_default_cc or has_align or !all_params_named or may_demote;
                    const keep_export = is_main or c_abi_attr or non_default_cc or has_align;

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
                    defer w.current_fn = null;
                    try w.walkNode(body);
                },
                .variable => |v| {
                    if (v.definition != null) continue;
                    if (v.initializer) |init_n| {
                        try w.walkNode(init_n);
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
                .expr => |e| try w.walkExpr(e),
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
                } else if (v.initializer) |init_n| {
                    try w.walkExpr(init_n);
                }
            },
            .typedef => |td| try w.walkQualType(td.qt),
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
                } else {
                    if (findLvalueRootDecl(w.tree, w.comp, b.lhs)) |dr| {
                        if (w.params.getPtr(dr.decl)) |pm| pm.usage.mutated = true;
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
                        if (w.params.getPtr(dr.decl)) |pm| pm.usage.mutated = true;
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
                    if (w.params.getPtr(dr.decl)) |pm| pm.usage.mutated = true;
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
                        if (w.params.getPtr(dr.decl)) |pm| pm.usage.mutated = true;
                    }
                    try w.walkExpr(u.operand);
                }
            },

            .addr_of_expr => |u| {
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
                        if (w.params.getPtr(dr.decl)) |pm| pm.usage.addr_taken = true;
                    }
                    try w.walkExpr(u.operand);
                }
            },

            .deref_expr => |u| {
                try w.walkDerefBase(u.operand);
            },

            .member_access_ptr_expr => |ma| {
                const fk = FieldKey.init(ma.base.qt(w.tree).childType(w.comp).base(w.comp).qt, ma.member_index);
                if (w.fields.contains(fk)) {
                    w.markEscapingRef(.{ .field = fk });
                }
                try w.walkDerefBase(ma.base);
            },

            .member_access_expr => |ma| {
                const fk = FieldKey.init(ma.base.qt(w.tree).base(w.comp).qt, ma.member_index);
                if (w.fields.contains(fk)) {
                    w.markEscapingRef(.{ .field = fk });
                }
                try w.walkExpr(ma.base);
            },

            .array_access_expr => |aa| {
                const base_node = aa.base.get(w.tree);
                if (base_node == .cast and base_node.cast.kind == .array_to_pointer) {
                    try w.walkExpr(base_node.cast.operand);
                    try w.walkExpr(aa.index);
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
                    try w.walkExpr(aa.index);
                } else {
                    try w.walkExpr(aa.base);
                    try w.walkExpr(aa.index);
                }
            },

            .equal_expr, .not_equal_expr => |b| {
                const lhs_null = isNullPointerExpr(w.tree, b.lhs);
                const rhs_null = isNullPointerExpr(w.tree, b.rhs);
                if (lhs_null != rhs_null) {
                    const other = if (lhs_null) b.rhs else b.lhs;
                    if (w.unwrapPtrRef(other, true)) |ref| {
                        if (w.getUsagePtr(ref)) |u| {
                            u.null_checked = true;
                            u.non_slice_use = true;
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
                    try w.walkExpr(b.lhs);
                    try w.walkExpr(b.rhs);
                }
            },

            .bool_not_expr => |u| try w.walkBoolCond(u.operand),
            .bool_and_expr, .bool_or_expr => |b| {
                try w.walkBoolCond(b.lhs);
                try w.walkBoolCond(b.rhs);
            },

            .cast => |c| {
                try w.walkQualType(c.qt);
                switch (c.kind) {
                    .pointer_to_bool => {
                        if (w.unwrapPtrRef(c.operand, false)) |ref| {
                            if (w.getUsagePtr(ref)) |u| {
                                u.null_checked = true;
                                u.non_slice_use = true;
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
                        } else {
                            try w.walkExpr(arg);
                        }
                    }
                } else {
                    for (call.args) |arg| try w.walkExpr(arg);
                }
            },

            .decl_ref_expr => |dr| {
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
                const rec_qt = node_idx.qt(w.tree).base(w.comp).qt;
                for (si.items, 0..) |item, fi| {
                    const fk = FieldKey.init(rec_qt, @intCast(fi));
                    if (w.fields.contains(fk)) {
                        try w.walkAssignmentRhs(.{ .field = fk }, item);
                    } else {
                        try w.walkExpr(item);
                    }
                }
            },
            .array_init_expr => |ai| {
                for (ai.items) |item| try w.walkExpr(item);
            },
            .union_init_expr => |ui| {
                if (ui.initializer) |init_n| try w.walkExpr(init_n);
            },
            .sizeof_expr, .alignof_expr => |ti| {
                if (ti.expr) |inner| {
                    const prev = w.in_sizeof;
                    w.in_sizeof = true;
                    defer w.in_sizeof = prev;
                    try w.walkExpr(inner);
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
            .bit_or_expr,
            .bit_xor_expr,
            .bit_and_expr,
            .shl_expr,
            .shr_expr,
            .mul_expr,
            .div_expr,
            .mod_expr,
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

    fn walkBoolCond(w: *TuWalker, cond: Node.Index) mem.Allocator.Error!void {
        if (w.unwrapPtrRef(cond, false)) |ref| {
            if (w.getUsagePtr(ref)) |u| {
                u.null_checked = true;
                u.non_slice_use = true;
            }
            try w.walkPtrRefBase(cond, false);
        } else {
            try w.walkExpr(cond);
        }
    }

    /// Analyzes the RHS of a pointer assignment or initializer (`dst_ref = rhs`),
    /// recording either a null assignment, a direct `FlowEdge` between tracked
    /// pointer entities, or compatibility flags when `rhs` is a string literal,
    /// pointer arithmetic, or arbitrary `[*c]T` expression.
    fn walkAssignmentRhs(w: *TuWalker, dst_ref: PtrRef, rhs: Node.Index) mem.Allocator.Error!void {
        if (isNullPointerExpr(w.tree, rhs)) {
            if (w.getUsagePtr(dst_ref)) |u| u.assigned_null = true;
            return;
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
            if (u.derefed or u.neg_indexed or u.signed_var_indexed) return .c_ptr;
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
            .slice_ptr => {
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
        if (cur == .slice_ptr) {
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

    fn isProvablySliceablePtrExpr(w: *const TuWalker, arg_p: Node.Index, callee_p_qt: aro.QualType) bool {
        if (isNullPointerExpr(w.tree, arg_p)) return false;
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
        if (isNullPointerExpr(w.tree, cur) or w.isAddrOfSingleObject(cur)) return false;

        if (w.unwrapPtrRef(cur, false)) |ref| {
            return switch (w.getRefKind(ref)) {
                .slice_ptr, .many_ptr, .c_ptr => true,
                .single_ptr, .opt_single_ptr, .opt_many_ptr, .slice_len_omitted => false,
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
                    const arr_ty = c.operand.qt(w.tree).get(w.comp, .array) orelse break :blk false;
                    if (!expected_elem.@"const" and arr_ty.elem.@"const") break :blk false;
                    break :blk arr_ty.elem.unqualified().eql(expected_elem.unqualified(), w.comp);
                },
                .bitcast => blk: {
                    if (isNullPointerExpr(w.tree, c.operand)) break :blk false;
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

                // Try slice pair `(T *p, size_t len)`.
                if (k + 1 < func_ty.params.len) {
                    const len_node = func_ty.params[k + 1].node.unpack().?;
                    const lm = w.params.get(len_node).?;
                    const u_p = pm.usage;
                    const u_len = lm.usage;
                    if (lm.is_usize and
                        !u_p.mutated and !u_p.addr_taken and !u_p.in_typeof and !u_p.in_sizeof and
                        !u_p.bad_cast_or_escape and !u_p.non_slice_use and !u_p.derefed and
                        !u_p.ptr_arith and !u_p.null_checked and !u_p.neg_indexed and !u_p.signed_var_indexed and
                        !u_p.flows_to_c_ptr and
                        !u_len.mutated and !u_len.addr_taken and !u_len.in_typeof and
                        (u_p.indexed or u_p.passed_with_paired_len))
                    {
                        info.param_kinds[k] = .slice_ptr;
                        info.param_kinds[k + 1] = .slice_len_omitted;
                        k += 2;
                        continue;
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
                if (src_k == .slice_ptr) {
                    w.downgradeRefFromSlice(edge.src);
                    changed = true;
                    continue;
                }
                if (dst_k == .slice_ptr) continue;
                if (!src_k.coercesTo(dst_k)) {
                    if (src_k == .opt_single_ptr and dst_k == .single_ptr) {
                        if (w.downgradeRefToOptOrC(edge.dst)) changed = true;
                    } else if (src_k == .opt_many_ptr and dst_k == .many_ptr) {
                        if (w.downgradeRefToOptOrC(edge.dst)) changed = true;
                    } else if (dst_k == .c_ptr and !src_k.coercesToCPtr()) {
                        if (w.downgradeRefToC(edge.src)) changed = true;
                    } else if (src_k.coercesToCPtr()) {
                        if (w.downgradeRefToC(edge.dst)) changed = true;
                    } else {
                        if (w.downgradeRefToC(edge.src)) changed = true;
                    }
                }
            }

            // 5b. Non-null pointer equality constraints (`a == b` / `a != b`).
            for (w.eq_constraints.items) |eq| {
                const ak = w.getRefKind(eq.a);
                const bk = w.getRefKind(eq.b);
                if (ak == .slice_ptr) {
                    w.downgradeRefFromSlice(eq.a);
                    changed = true;
                    continue;
                }
                if (bk == .slice_ptr) {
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

                    if (k >= cs.args.len) break;
                    const arg = cs.args[k];
                    const callee_p_ref: PtrRef = .{ .param = callee_ty.params[k].node.unpack().? };

                    if (isNullPointerExpr(w.tree, arg) or w.isOptionalSourceBitcast(arg)) {
                        if (dst_k == .single_ptr or dst_k == .many_ptr) {
                            if (w.downgradeRefToOptOrC(callee_p_ref)) changed = true;
                        }
                    } else if (w.unwrapPtrRef(arg, false)) |src_ref| {
                        const src_k = w.getRefKind(src_ref);
                        if (src_k == .slice_ptr) {
                            w.downgradeRefFromSlice(src_ref);
                            changed = true;
                        } else if (!src_k.coercesTo(dst_k)) {
                            if ((src_k == .opt_single_ptr and dst_k == .single_ptr) or
                                (src_k == .opt_many_ptr and dst_k == .many_ptr))
                            {
                                if (w.downgradeRefToOptOrC(callee_p_ref)) changed = true;
                            } else if (dst_k == .c_ptr and !src_k.coercesToCPtr()) {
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

                    if (pk == .slice_ptr and !pm.usage.indexed) {
                        var feeds_active_slice = false;
                        for (w.call_sites.items) |cs| {
                            if (cs.caller_fn != fn_decl) continue;
                            const callee_info = w.result.fns.get(cs.callee_fn) orelse continue;
                            if (callee_info.keep_c_abi) continue;
                            for (cs.args, 0..) |arg, ai| {
                                if (ai >= callee_info.param_kinds.len) break;
                                if (callee_info.param_kinds[ai] == .slice_ptr) {
                                    if (w.unwrapPtrRef(arg, false)) |ref| {
                                        if (ref == .param and ref.param == p_node) {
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
    }
};

const BodyDemoteFlags = struct {
    always_demotes: bool = false,
    has_goto: bool = false,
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
            for (call.args) |a| scanBodyDemoteRec(tree, a, flags);
        },
        .binary_cond_expr, .cond_expr, .builtin_choose_expr => |c| {
            scanBodyDemoteRec(tree, c.cond, flags);
            scanBodyDemoteRec(tree, c.then_expr, flags);
            scanBodyDemoteRec(tree, c.else_expr, flags);
        },
        else => {},
    }
}
