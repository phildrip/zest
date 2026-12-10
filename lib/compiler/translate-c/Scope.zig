const std = @import("std");

const aro = @import("aro");

const ast = @import("ast.zig");
const Translator = @import("Translator.zig");

const Scope = @This();

pub const SymbolTable = std.StringArrayHashMapUnmanaged(ast.Node);
pub const AliasList = std.ArrayList(struct {
    alias: []const u8,
    name: []const u8,
});

/// Associates a container (structure or union) with its relevant member functions.
pub const ContainerMemberFns = struct {
    container_decl_ptr: *ast.Node,
    member_fns: std.ArrayList(*ast.Payload.Func) = .empty,
};
pub const ContainerMemberFnsHashMap = std.ArrayHashMapUnmanaged(
    aro.QualType,
    ContainerMemberFns,
    struct {
        pub fn hash(self: @This(), key: aro.QualType) u32 {
            const auto_hash = std.array_hash_map.getAutoHashFn(aro.QualType, @This());
            return auto_hash(self, key.unqualified());
        }

        pub fn eql(self: @This(), a: aro.QualType, b: aro.QualType, b_index: usize) bool {
            const auto_eql = std.array_hash_map.getAutoEqlFn(aro.QualType, @This());
            return auto_eql(self, a.unqualified(), b.unqualified(), b_index);
        }
    },
    false,
);

id: Id,
parent: ?*Scope,

pub const Id = enum {
    block,
    root,
    condition,
    loop,
    do_loop,
    @"switch",
    /// Flattened switch arm inside a labeled-switch `goto` state machine;
    /// redirects direct `break;` statements to `continue :<state_label> .<end_tag>;`.
    sm_switch,
};

/// Scope wrapping a flattened top-level `switch` arm inside a labeled-switch
/// `goto` state machine so direct `break;` statements jump to `end_tag` while
/// inner loops / inner unflattened switches keep normal `break`.
pub const SmSwitch = struct {
    base: Scope,
    state_label: []const u8,
    end_tag: []const u8,
};

/// Scope for a C `do { ... } while (cond)` loop.
///
/// Because `translate-c` lowers `do-while` to `while (true) { <body>; if (!cond) break; }`,
/// a bare Zig `continue;` inside `<body>` would jump straight back to `while (true)` and
/// skip evaluating `cond` (causing infinite loops when `cond` terminates on continued
/// iterations). When `<body>` contains an unnested `continue` targeting this loop,
/// `continue_label` holds a unique Zig block label so `continue;` lowers to
/// `break :<continue_label>;` and falls through to `if (!cond) break;`.
pub const DoLoop = struct {
    base: Scope,
    continue_label: ?[]const u8 = null,
    continue_label_used: bool = false,
};

/// Used for the scope of condition expressions, for example `if (cond)`.
/// The block is lazily initialized because it is only needed for rare
/// cases of comma operators being used.
pub const Condition = struct {
    base: Scope,
    block: ?Block = null,

    fn getBlockScope(cond: *Condition, t: *Translator) !*Block {
        if (cond.block) |*b| return b;
        cond.block = try Block.init(t, &cond.base, true);
        return &cond.block.?;
    }

    pub fn deinit(cond: *Condition) void {
        if (cond.block) |*b| b.deinit();
    }
};

/// Represents an in-progress Node.Block. This struct is stack-allocated.
/// When it is deinitialized, it produces an Node.Block which is allocated
/// into the main arena.
pub const Block = struct {
    base: Scope,
    translator: *Translator,
    statements: std.ArrayList(ast.Node),
    variables: AliasList,
    mangle_count: u32 = 0,
    label: ?[]const u8 = null,

    /// By default all variables are discarded, since we do not know in advance if they
    /// will be used. This maps the variable's mangled name to its Discard payload, so
    /// that if the variable is subsequently referenced/mutated we can indicate that the
    /// discard should be skipped during the intermediate AST -> Zig AST render step.
    variable_discards: std.StringArrayHashMapUnmanaged(VariableDiscard),

    /// If this block lowers a structured forward-`goto` span, holds the C label
    /// name(s) that exit this block via `break :label`, and tracks whether at
    /// least one `goto` was actually emitted targeting it (so unused labels can
    /// be stripped before completion, avoiding Zig's `unused block label` error).
    goto_c_labels: []const []const u8 = &.{},
    goto_label_used: bool = false,

    /// When the block corresponds to a function, keep track of the return type
    /// so that the return expression can be cast, if necessary
    return_type: ?aro.QualType = null,

    /// Tracks a deferred `_ = x;` / `_ = &x;` discard emitted at declaration
    /// time so idiomatic mode can elide it once a real emitted use (or, for
    /// mutable `var`s, an emitted mutation or address-of) proves Zig will not
    /// diagnose an unused or never-mutated binding.
    pub const VariableDiscard = struct {
        node: *ast.Payload.Discard,
        needs_mutation: bool,
    };

    pub const DiscardOpts = struct {
        take_addr: bool = true,
        needs_mutation: bool = true,
    };

    /// C static local variables are wrapped in a block-local struct. The struct
    /// is named `mangle(static_local_ + name)` and the Zig variable within the
    /// struct keeps the name of the C variable.
    pub const static_local_prefix = "static_local";

    /// C extern local variables are wrapped in a block-local struct. The struct
    /// is named `mangle(extern_local + name)` and the Zig variable within the
    /// struct keeps the name of the C variable.
    pub const extern_local_prefix = "extern_local";

    pub fn init(t: *Translator, parent: *Scope, labeled: bool) !Block {
        var blk: Block = .{
            .base = .{
                .id = .block,
                .parent = parent,
            },
            .translator = t,
            .statements = .empty,
            .variables = .empty,
            .variable_discards = .empty,
        };
        if (labeled) {
            blk.label = try blk.makeMangledName("blk");
        }
        return blk;
    }

    pub fn deinit(block: *Block) void {
        block.statements.deinit(block.translator.gpa);
        block.variables.deinit(block.translator.gpa);
        block.variable_discards.deinit(block.translator.gpa);
        block.* = undefined;
    }

    pub fn complete(block: *Block) !ast.Node {
        const arena = block.translator.arena;
        if (block.base.parent.?.id == .do_loop) {
            // We reserve 1 extra statement if the parent is a do_loop. This is in case of
            // do while, we want to put `if (cond) break;` at the end.
            const alloc_len = block.statements.items.len + @intFromBool(block.base.parent.?.id == .do_loop);
            var stmts = try arena.alloc(ast.Node, alloc_len);
            stmts.len = block.statements.items.len;
            @memcpy(stmts[0..block.statements.items.len], block.statements.items);
            return ast.Node.Tag.block.create(arena, .{
                .label = block.label,
                .stmts = stmts,
            });
        }
        if (block.statements.items.len == 0) return ast.Node.Tag.empty_block.init();
        return ast.Node.Tag.block.create(arena, .{
            .label = block.label,
            .stmts = try arena.dupe(ast.Node, block.statements.items),
        });
    }

    /// Given the desired name, return a name that does not shadow anything from outer scopes.
    /// Inserts the returned name into the scope.
    /// The name will not be visible to callers of getAlias.
    pub fn reserveMangledName(block: *Block, name: []const u8) ![]const u8 {
        return block.createMangledName(name, true, null);
    }

    /// Same as reserveMangledName, but enables the alias immediately.
    pub fn makeMangledName(block: *Block, name: []const u8) ![]const u8 {
        return block.createMangledName(name, false, null);
    }

    /// Allocates a unique Zig block label name that does not shadow any outer
    /// variable, outer label, or global symbol, and reserves it so inner locals
    /// and labels will mangle around it without hijacking C variable lookup
    /// (`getAlias`) when a C label shares a name with a C variable.
    pub fn makeLabelName(block: *Block, name: []const u8) ![]const u8 {
        const arena = block.translator.arena;
        var proposed_name = try arena.dupe(u8, name);
        while (block.contains(proposed_name)) {
            block.mangle_count += 1;
            proposed_name = try std.fmt.allocPrint(arena, "{s}_{d}", .{ name, block.mangle_count });
        }
        try block.variables.append(block.translator.gpa, .{
            .name = "",
            .alias = proposed_name,
        });
        return proposed_name;
    }

    pub fn createMangledName(block: *Block, name: []const u8, reservation: bool, prefix_opt: ?[]const u8) ![]const u8 {
        const arena = block.translator.arena;
        const name_copy = try arena.dupe(u8, name);
        const alias_base = if (prefix_opt) |prefix|
            try std.fmt.allocPrint(arena, "{s}_{s}", .{ prefix, name })
        else
            name;
        var proposed_name = alias_base;
        while (block.contains(proposed_name)) {
            block.mangle_count += 1;
            proposed_name = try std.fmt.allocPrint(arena, "{s}_{d}", .{ alias_base, block.mangle_count });
        }
        const new_mangle = try block.variables.addOne(block.translator.gpa);
        if (reservation) {
            new_mangle.* = .{ .name = name_copy, .alias = name_copy };
        } else {
            new_mangle.* = .{ .name = name_copy, .alias = proposed_name };
        }
        return proposed_name;
    }

    fn getAlias(block: *Block, name: []const u8) ?[]const u8 {
        for (block.variables.items) |p| {
            if (std.mem.eql(u8, p.name, name))
                return p.alias;
        }
        return block.base.parent.?.getAlias(name);
    }

    fn localContains(block: *Block, name: []const u8) bool {
        for (block.variables.items) |p| {
            if (std.mem.eql(u8, p.alias, name))
                return true;
        }
        return false;
    }

    fn contains(block: *Block, name: []const u8) bool {
        if (block.localContains(name))
            return true;
        return block.base.parent.?.contains(name);
    }

    pub fn discardVariable(block: *Block, name: []const u8) Translator.Error!void {
        return block.discardVariableOpts(name, .{});
    }

    pub fn discardVariableOpts(block: *Block, name: []const u8, opts: DiscardOpts) Translator.Error!void {
        const gpa = block.translator.gpa;
        const arena = block.translator.arena;
        const name_node = try ast.Node.Tag.identifier.create(arena, name);
        const discard = try ast.Node.Tag.discard.create(arena, .{
            .should_skip = false,
            .take_addr = opts.take_addr,
            .value = name_node,
        });
        try block.statements.append(gpa, discard);
        try block.variable_discards.putNoClobber(gpa, name, .{
            .node = discard.castTag(.discard).?,
            .needs_mutation = opts.needs_mutation,
        });
    }
};

pub const Root = struct {
    base: Scope,
    translator: *Translator,
    sym_table: SymbolTable,
    blank_macros: std.StringArrayHashMapUnmanaged(void),
    nodes: std.ArrayList(ast.Node),
    container_member_fns_map: ContainerMemberFnsHashMap,

    pub fn init(t: *Translator) Root {
        return .{
            .base = .{
                .id = .root,
                .parent = null,
            },
            .translator = t,
            .sym_table = .empty,
            .blank_macros = .empty,
            .nodes = .empty,
            .container_member_fns_map = .empty,
        };
    }

    pub fn deinit(root: *Root) void {
        root.sym_table.deinit(root.translator.gpa);
        root.blank_macros.deinit(root.translator.gpa);
        root.nodes.deinit(root.translator.gpa);
        for (root.container_member_fns_map.values()) |*members| {
            members.member_fns.deinit(root.translator.gpa);
        }
        root.container_member_fns_map.deinit(root.translator.gpa);
    }

    /// Check if the global scope contains this name, without looking into the "future", e.g.
    /// ignore the preprocessed decl and macro names.
    pub fn containsNow(root: *Root, name: []const u8) bool {
        return root.sym_table.contains(name);
    }

    /// Check if the global scope contains the name, includes all decls that haven't been translated yet.
    pub fn contains(root: *Root, name: []const u8) bool {
        return root.containsNow(name) or root.translator.global_names.contains(name) or root.translator.weak_global_names.contains(name);
    }

    pub fn addMemberFunction(root: *Root, func_ty: aro.Type.Func, func: *ast.Payload.Func) !void {
        std.debug.assert(func.data.name != null);
        if (func_ty.params.len == 0) return;

        const param1_base = func_ty.params[0].qt.base(root.translator.comp);
        const container_qt = if (param1_base.type == .pointer)
            param1_base.type.pointer.child.base(root.translator.comp).qt
        else
            param1_base.qt;

        if (root.container_member_fns_map.getPtr(container_qt.unqualified())) |members| {
            try members.member_fns.append(root.translator.gpa, func);
        }
    }

    pub fn processContainerMemberFns(root: *Root) !void {
        const gpa = root.translator.gpa;
        const arena = root.translator.arena;

        var member_names: std.StringArrayHashMapUnmanaged(void) = .empty;
        defer member_names.deinit(gpa);
        for (root.container_member_fns_map.keys(), root.container_member_fns_map.values()) |container_qt, members| {
            // Get the container name
            const container_name = root.translator.unnamed_typedefs.get(container_qt.unqualified()) orelse
                container_qt.getRecord(root.translator.comp).?.name.lookup(root.translator.comp);
            std.debug.assert(container_name.len > 0);

            member_names.clearRetainingCapacity();
            const decls_ptr = switch (members.container_decl_ptr.tag()) {
                .@"struct", .@"union" => blk_record: {
                    const payload: *ast.Payload.Container = @alignCast(@fieldParentPtr("base", members.container_decl_ptr.ptr_otherwise));
                    // Avoid duplication with field names
                    for (payload.data.fields) |field| {
                        try member_names.put(gpa, field.name, {});
                    }
                    break :blk_record &payload.data.decls;
                },
                .opaque_literal => blk_opaque: {
                    const container_decl = try ast.Node.Tag.@"opaque".create(arena, .{
                        .layout = .none,
                        .fields = &.{},
                        .decls = &.{},
                    });
                    members.container_decl_ptr.* = container_decl;
                    break :blk_opaque &container_decl.castTag(.@"opaque").?.data.decls;
                },
                else => continue,
            };

            const old_decls = decls_ptr.*;
            const new_decls = try arena.alloc(ast.Node, old_decls.len + members.member_fns.items.len * 2);
            @memcpy(new_decls[0..old_decls.len], old_decls);
            // Assume the allocator of payload.data.decls is arena,
            // so don't add arena.free(old_variables).
            const func_ref_vars = new_decls[old_decls.len..];
            var count: u32 = 0;

            // Add members without mangling them - only fields may cause name conflicts
            for (members.member_fns.items) |func| {
                const func_name = func.data.name.?;
                const member_name_slot = try member_names.getOrPutValue(gpa, func_name, {});
                if (member_name_slot.found_existing) continue;
                func_ref_vars[count] = try ast.Node.Tag.pub_var_simple.create(arena, .{
                    .name = func_name,
                    .init = try ast.Node.Tag.root_ref.create(arena, func_name),
                });
                count += 1;
            }

            for (members.member_fns.items) |func| {
                const func_name = func.data.name.?;
                const func_name_alias = blk: {
                    // Try multiple candidate prefixes to extract the alias
                    // 1. typedef struct { ... } foo; -> foo_get_bar() extracts "get_bar"
                    // 2. typedef struct _foo foo; -> foo_get_bar() extracts "get_bar"
                    const container_name_trimmed = std.mem.trimStart(u8, container_name, "_");
                    const suffix = std.mem.cutPrefix(u8, func_name, container_name_trimmed);
                    // Check suffix starts with '_' to avoid invalid aliases like "1_get_bar" from foo1_get_bar()
                    if (suffix) |alias| if (alias.len > 0 and alias[0] == '_') {
                        const alias_trimmed = std.mem.trimStart(u8, alias, "_");
                        if (alias_trimmed.len > 0) break :blk alias_trimmed;
                    };

                    // Doesn't match any prefix - fallback to trimming trailing underscores and using last segment
                    const func_name_trimmed = std.mem.trimEnd(u8, func_name, "_");
                    const last_idx = std.mem.findLast(u8, func_name_trimmed, "_") orelse continue;
                    break :blk func_name[last_idx + 1 ..];
                };

                // Skip if the alias conflicts with an existing type
                if (root.contains(func_name_alias)) continue;
                const member_name_slot = try member_names.getOrPutValue(gpa, func_name_alias, {});
                if (member_name_slot.found_existing) continue;
                func_ref_vars[count] = try ast.Node.Tag.pub_var_simple.create(arena, .{
                    .name = func_name_alias,
                    .init = try ast.Node.Tag.root_ref.create(arena, func_name),
                });
                count += 1;
            }

            decls_ptr.* = new_decls[0 .. old_decls.len + count];
        }
    }
};

/// Used for switch scoping because the `break`s should not escape this scope while
/// still allowing `continue`s to pass. `label_used` is necessary because we only
/// insert the label when we `break` to it.
pub const Switch = struct {
    base: Scope,
    label: []const u8,
    label_used: bool = false,
};

pub fn findBlockScope(inner: *Scope, t: *Translator) !*Block {
    var scope = inner;
    while (true) {
        switch (scope.id) {
            .root => unreachable,
            .block => return @fieldParentPtr("base", scope),
            .condition => return @as(*Condition, @fieldParentPtr("base", scope)).getBlockScope(t),
            else => scope = scope.parent.?,
        }
    }
}

pub fn findBlockReturnType(inner: *Scope) aro.QualType {
    var scope = inner;
    while (true) {
        switch (scope.id) {
            .root => unreachable,
            .block => {
                const block: *Block = @fieldParentPtr("base", scope);
                if (block.return_type) |qt| return qt;
                scope = scope.parent.?;
            },
            else => scope = scope.parent.?,
        }
    }
}

pub fn getAlias(scope: *Scope, name: []const u8) ?[]const u8 {
    return switch (scope.id) {
        .root => null,
        .block => @as(*Block, @fieldParentPtr("base", scope)).getAlias(name),
        .loop, .do_loop, .condition, .@"switch", .sm_switch => scope.parent.?.getAlias(name),
    };
}

pub fn contains(scope: *Scope, name: []const u8) bool {
    return switch (scope.id) {
        .root => @as(*Root, @fieldParentPtr("base", scope)).contains(name),
        .block => @as(*Block, @fieldParentPtr("base", scope)).contains(name),
        .loop, .do_loop, .condition, .@"switch", .sm_switch => scope.parent.?.contains(name),
    };
}

/// Appends a node to the first block scope if inside a function, or to the root tree if not.
pub fn appendNode(inner: *Scope, node: ast.Node) !void {
    var scope = inner;
    while (true) {
        switch (scope.id) {
            .root => {
                const root: *Root = @fieldParentPtr("base", scope);
                return root.nodes.append(root.translator.gpa, node);
            },
            .block => {
                const block: *Block = @fieldParentPtr("base", scope);
                return block.statements.append(block.translator.gpa, node);
            },
            else => scope = scope.parent.?,
        }
    }
}

/// Searches enclosing block scopes for a lowered forward-`goto` block owning
/// `c_label`. When found, marks that block's label as used and returns its
/// mangled Zig label identifier.
pub fn resolveGotoLabel(inner: *Scope, c_label: []const u8) ?[]const u8 {
    var scope = inner;
    while (true) {
        switch (scope.id) {
            .root => return null,
            .block => {
                const block: *Block = @fieldParentPtr("base", scope);
                for (block.goto_c_labels) |lbl| {
                    if (std.mem.eql(u8, lbl, c_label)) {
                        block.goto_label_used = true;
                        return block.label.?;
                    }
                }
            },
            else => {},
        }
        scope = scope.parent.?;
    }
}

/// Saved `should_skip` state of a deferred variable discard, used to roll back
/// speculative expression translations (`typeof(expr)` / `_Static_assert`) when
/// they fail and fall back so discarded expressions never silence Zig's unused
/// or never-mutated variable checks.
pub const DiscardSnapshot = struct {
    node: *ast.Payload.Discard,
    should_skip: bool,
};

/// Captures the current `should_skip` state of every variable discard along the
/// enclosing block chain of `inner`. Caller frees the returned slice with `gpa`.
pub fn snapshotDiscards(inner: *Scope, gpa: std.mem.Allocator) std.mem.Allocator.Error![]DiscardSnapshot {
    var count: usize = 0;
    var cur = inner;
    while (true) {
        switch (cur.id) {
            .root => break,
            .block => {
                const block: *Block = @fieldParentPtr("base", cur);
                if (!block.translator.idiomatic) return &.{};
                count += block.variable_discards.count();
            },
            else => {},
        }
        cur = cur.parent.?;
    }
    if (count == 0) return &.{};

    const saved = try gpa.alloc(DiscardSnapshot, count);
    var idx: usize = 0;
    cur = inner;
    while (true) {
        switch (cur.id) {
            .root => break,
            .block => {
                const block: *Block = @fieldParentPtr("base", cur);
                for (block.variable_discards.values()) |entry| {
                    saved[idx] = .{
                        .node = entry.node,
                        .should_skip = entry.node.data.should_skip,
                    };
                    idx += 1;
                }
            },
            else => {},
        }
        cur = cur.parent.?;
    }
    std.debug.assert(idx == saved.len);
    return saved;
}

/// Restores deferred variable discard flags captured by `snapshotDiscards`.
pub fn restoreDiscards(saved: []const DiscardSnapshot) void {
    for (saved) |entry| {
        entry.node.data.should_skip = entry.should_skip;
    }
}

/// In idiomatic mode, marks a variable's deferred discard as skipped once an
/// emitted reference (or, for mutable `var` bindings, an emitted mutation or
/// address-of) proves Zig will not report an unused or never-mutated error.
pub fn skipVariableDiscard(inner: *Scope, name: []const u8, is_mutation: bool) void {
    var scope = inner;
    while (true) {
        switch (scope.id) {
            .root => return,
            .block => {
                const block: *Block = @fieldParentPtr("base", scope);
                if (!block.translator.idiomatic) return;
                if (block.variable_discards.get(name)) |entry| {
                    if (!entry.needs_mutation or is_mutation) {
                        entry.node.data.should_skip = true;
                    }
                    return;
                }
            },
            else => {},
        }
        scope = scope.parent.?;
    }
}
