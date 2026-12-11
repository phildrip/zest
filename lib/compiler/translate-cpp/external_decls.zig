//! External header symbol projection, auto-imports, and namespace injection.
//!
//! Bridges skipped local/system headers with emitted user Zig code:
//! - Indexes zero-DOM `ClangAst.ExternalSymbol` entries and emits deduplicated
//!   cross-module `@import("<rel>.zig")` namespace trees when `auto_imports`
//!   is enabled.
//! - Prescans and lazily queues demanded external types, templates, enum
//!   constants, C/C++ functions, and record members (`fields`, `methods`,
//!   `ctors`) during Pass 2, then converges transitive typedef/type upgrades
//!   via fixpoint closure in `emitAutoExterns`.
//! - Splices external declarations belonging to a user-emitted top-level
//!   namespace directly into that namespace's Zig `struct` via recorded byte
//!   offsets (`appendBodyWithNsInjections`).

const std = @import("std");
const ClangAst = @import("ClangAst.zig");
const Root = @import("CppTranslator.zig");
const CppTranslator = Root.CppTranslator;
const AutoExternFn = Root.AutoExternFn;
const ExternalDemandKind = Root.ExternalDemandKind;
const DemandedExternal = Root.DemandedExternal;
const ExtCppFuncTarget = Root.ExtCppFuncTarget;
const DemandedExtMember = Root.DemandedExtMember;
const TemplateParamInfo = Root.TemplateParamInfo;
const ClassTemplateInfo = Root.ClassTemplateInfo;
const AutoImportBinding = Root.AutoImportBinding;
const Types = @import("types.zig");
const AstUtils = @import("ast_utils.zig");

/// Indexes external symbols recorded from skipped non-system local project
/// headers, filtering out pure lifted vocabulary headers (`span.h`,
/// `byteorder.h`, `unowned_ptr.h`, etc.), registering external enums (so
/// `@intFromEnum` casts emit cleanly) and external `ClassTemplateDecl`s
/// (preserving explicit `is_non_type` parameter flags and allowing definitions
/// to replace earlier forward declarations).
pub fn indexExternalSymbols(self: *CppTranslator) !void {
    for (self.options.external_symbols) |sym| {
        if (Types.isLiftedVocabularyHeader(sym.file)) continue;
        if (sym.name.len == 0) continue;

        if (sym.decl_id.len > 0) {
            try self.ext_sym_by_id.put(self.arena, sym.decl_id, sym);
        }
        for (sym.methods) |em| {
            if (em.decl_id.len > 0) {
                try self.ext_method_by_id.put(self.arena, em.decl_id, em);
            }
        }

        // Register external enums in `enum_underlying_types` ONLY in
        // `--auto-imports` mode (where imported modules emit real Zig `enum`
        // types). In standalone demand-driven mode, unscoped external enum
        // constants emit as direct integer `pub const NAME: T = <val>;` so
        // they must NOT be wrapped in `@intFromEnum(...)`.
        if (sym.is_enum and self.options.auto_imports and !sym.is_system_header) {
            if (!self.enum_underlying_types.contains(sym.name)) {
                try self.enum_underlying_types.put(self.arena, sym.name, "i32");
            }
            if (sym.ns_prefix.len > 0) {
                const qual = try self.arena.print("{s}::{s}", .{ sym.ns_prefix, sym.name });
                if (!self.enum_underlying_types.contains(qual)) {
                    try self.enum_underlying_types.put(self.arena, qual, "i32");
                }
            }
        }

        // Register external ClassTemplateDecl metadata (even when `auto_imports`
        // is false, so comptime generic calls work cleanly with `--import` or
        // demand-driven generic stubs). Allow a full definition to replace an
        // earlier forward declaration, and never overwrite a def with a fwd decl.
        if (sym.is_class_template) {
            const existing_is_def = self.class_template_is_def.get(sym.name) orelse false;
            const should_set = !self.class_templates.contains(sym.name) or (!existing_is_def and sym.is_definition);
            if (should_set) {
                var params: std.ArrayList(TemplateParamInfo) = .empty;
                for (sym.template_params, 0..) |tp, pidx| {
                    try params.append(self.arena, .{
                        .name = try self.arena.print("P{d}", .{pidx}),
                        .is_type = !tp.is_non_type,
                        .value_zig_type = if (tp.is_non_type) "usize" else "",
                        .default_arg = tp.default_arg,
                    });
                }
                const info: ClassTemplateInfo = .{
                    .name = sym.name,
                    .params = try params.toOwnedSlice(self.arena),
                };
                try self.class_templates.put(self.arena, sym.name, info);
                try self.class_template_is_def.put(self.arena, sym.name, sym.is_definition);
                if (sym.ns_prefix.len > 0) {
                    const qual = try self.arena.print("{s}::{s}", .{ sym.ns_prefix, sym.name });
                    const q_is_def = self.class_template_is_def.get(qual) orelse false;
                    if (!self.class_templates.contains(qual) or (!q_is_def and sym.is_definition)) {
                        try self.class_templates.put(self.arena, qual, info);
                        try self.class_template_is_def.put(self.arena, qual, sym.is_definition);
                    }
                }
            }
        }

        if (sym.is_namespace) continue;

        // Reserve candidate auto-import root names before Pass 1 shadow analysis
        // (local project headers only — never system headers).
        if (self.options.auto_imports and !sym.is_system_header) {
            if (sym.ns_prefix.len > 0) {
                const first_sep = std.mem.find(u8, sym.ns_prefix, "::") orelse sym.ns_prefix.len;
                const root_ns = sym.ns_prefix[0..first_sep];
                if (root_ns.len > 0) try self.external_import_names.put(self.arena, root_ns, {});
            }
            if (sym.ns_prefix.len == 0 or sym.enum_owner.len > 0) {
                try self.external_import_names.put(self.arena, sym.name, {});
            }
        }

        // Prefer full definitions (and local project headers over system headers)
        // over bare forward declarations (`class Foo;`).
        if (self.ext_sym_by_name.get(sym.name)) |existing| {
            const better = (!existing.is_definition and sym.is_definition) or
                (existing.is_system_header and !sym.is_system_header and sym.is_definition);
            if (better) {
                try self.ext_sym_by_name.put(self.arena, sym.name, sym);
            }
        } else {
            try self.ext_sym_by_name.put(self.arena, sym.name, sym);
        }

        if (sym.ns_prefix.len > 0) {
            const qual = try self.arena.print("{s}::{s}", .{ sym.ns_prefix, sym.name });
            if (self.ext_sym_by_qual.get(qual)) |existing| {
                const better = (!existing.is_definition and sym.is_definition) or
                    (existing.is_system_header and !sym.is_system_header and sym.is_definition);
                if (better) {
                    try self.ext_sym_by_qual.put(self.arena, qual, sym);
                }
            } else {
                try self.ext_sym_by_qual.put(self.arena, qual, sym);
            }
        }
    }
}

/// Records a referenced external local-header symbol for automatic
/// `@import("<rel_stem>.zig")` emission, guarding against self-imports,
/// deduplicating module aliases cleanly (`_imp_foo_2`, `_imp_foo_3`, ...),
/// and preserving multi-level namespace paths for nested re-export trees.
pub fn recordAutoImport(self: *CppTranslator, sym: ClangAst.ExternalSymbol, emit_under_ns: bool) !void {
    if (!self.options.auto_imports) return;
    if (sym.is_system_header) return;
    if (Types.isLiftedVocabularyHeader(sym.file)) return;

    // Guard against self-imports (paired header or identical target `.zig` path).
    if (self.options.source_file) |sf| {
        const norm_hdr = try Types.normalizePosixPath(self.arena, sym.file);
        const norm_src = try Types.normalizePosixPath(self.arena, sf);
        if (std.mem.eql(u8, norm_hdr, norm_src) or ClangAst.isPairedHeader(norm_hdr, norm_src)) {
            return;
        }
    }
    const target_zig = try Types.computeTargetZigPath(
        self.arena,
        sym.file,
        self.options.project_root,
        self.options.out_dir,
    );
    if (self.options.output_file) |out_f| {
        const norm_out = try Types.normalizePosixPath(self.arena, out_f);
        if (std.mem.eql(u8, target_zig, norm_out)) return;
    }

    const ns_path: []const u8 = if (emit_under_ns and sym.ns_prefix.len > 0) sym.ns_prefix else "";
    if (ns_path.len > 0) {
        const first_sep = std.mem.find(u8, ns_path, "::") orelse ns_path.len;
        const ns_root = ns_path[0..first_sep];
        if (self.top_level_global_names.contains(ns_root)) return;
    } else {
        if (self.top_level_global_names.contains(sym.name)) return;
    }

    const dedup_key = if (ns_path.len > 0)
        try self.arena.print("{s}::{s}", .{ ns_path, sym.name })
    else
        sym.name;
    if (self.auto_import_bindings_seen.contains(dedup_key)) return;
    try self.auto_import_bindings_seen.put(self.arena, dedup_key, {});

    // Obtain or allocate a unique `_imp_<stem>` module alias for `sym.file`.
    const mod_alias = if (self.auto_import_mods_seen.get(sym.file)) |existing|
        existing
    else blk: {
        const rel_zig = try Types.computeRelativeZigImportPath(
            self.arena,
            sym.file,
            self.options.project_root,
            self.options.out_dir,
            self.options.output_file,
        );
        const base_name = std.fs.path.basename(sym.file);
        const ext = std.fs.path.extension(base_name);
        const stem = base_name[0 .. base_name.len - ext.len];
        var alias_buf: std.ArrayList(u8) = .empty;
        try alias_buf.appendSlice(self.arena, "_imp_");
        for (stem) |ch| {
            try alias_buf.append(self.arena, if (std.ascii.isAlphanumeric(ch) or ch == '_') ch else '_');
        }
        const base_alias = try alias_buf.toOwnedSlice(self.arena);
        var candidate = base_alias;
        var suffix: usize = 2;
        while (self.top_level_global_names.contains(candidate) or autoImportAliasUsed(self, candidate)) : (suffix += 1) {
            candidate = try self.arena.print("{s}_{d}", .{ base_alias, suffix });
        }
        try self.auto_import_mods_seen.put(self.arena, sym.file, candidate);
        try self.auto_import_mods_list.append(self.arena, .{
            .header_file = sym.file,
            .alias = candidate,
            .zig_import_path = rel_zig,
        });
        break :blk candidate;
    };

    // Build member path inside the imported Zig module (e.g. `pdfium.agg.pod_deque`).
    var mpath: std.ArrayList(u8) = .empty;
    if (sym.ns_prefix.len > 0) {
        var ns_it = std.mem.splitSequence(u8, sym.ns_prefix, "::");
        while (ns_it.next()) |seg| {
            if (seg.len == 0) continue;
            try mpath.appendSlice(self.arena, try Types.escapeZigIdent(self.arena, seg));
            try mpath.append(self.arena, '.');
        }
    }
    if (sym.enum_owner.len > 0) {
        try mpath.appendSlice(self.arena, try Types.escapeZigIdent(self.arena, sym.enum_owner));
        try mpath.append(self.arena, '.');
        try mpath.appendSlice(self.arena, try Types.escapeZigIdent(self.arena, try Types.toZigEnumTag(self.arena, sym.name)));
    } else {
        try mpath.appendSlice(self.arena, try Types.escapeZigIdent(self.arena, sym.name));
    }

    try self.auto_import_bindings_list.append(self.arena, .{
        .local_name = sym.name,
        .mod_alias = mod_alias,
        .member_path = try mpath.toOwnedSlice(self.arena),
        .ns_path = ns_path,
    });
}

fn autoImportAliasUsed(self: *const CppTranslator, alias: []const u8) bool {
    for (self.auto_import_mods_list.items) |m| {
        if (std.mem.eql(u8, m.alias, alias)) return true;
    }
    return false;
}

const NsTreeNode = struct {
    name: []const u8,
    children: std.ArrayList(*NsTreeNode) = .empty,
    leaves: std.ArrayList(AutoImportBinding) = .empty,
};

/// Emits deduplicated `@import("<rel>.zig")` declarations, direct file-scope
/// bindings, and a recursive namespace re-export tree for multi-level
/// qualified imports (`ns.a.Item`, `ns.b.Item`, `pdfium.agg.pod_deque`).
pub fn emitAutoImports(self: *CppTranslator, dst: *std.ArrayList(u8)) !bool {
    if (self.auto_import_mods_list.items.len == 0) return false;

    for (self.auto_import_mods_list.items) |m| {
        const escaped_mod = try AstUtils.formatZigStringLiteral(self.arena, m.zig_import_path);
        const line = try self.arena.print("const {s} = @import({s});\n", .{ m.alias, escaped_mod });
        try dst.appendSlice(self.arena, line);
    }

    var root_nodes: std.ArrayList(*NsTreeNode) = .empty;
    for (self.auto_import_bindings_list.items) |b| {
        if (b.ns_path.len == 0) {
            const line = try self.arena.print("const {s} = {s}.{s};\n", .{
                try Types.escapeZigIdent(self.arena, b.local_name),
                b.mod_alias,
                b.member_path,
            });
            try dst.appendSlice(self.arena, line);
        } else {
            var cur_list = &root_nodes;
            var cur_node: ?*NsTreeNode = null;
            var seg_it = std.mem.splitSequence(u8, b.ns_path, "::");
            while (seg_it.next()) |seg| {
                if (seg.len == 0) continue;
                var found: ?*NsTreeNode = null;
                for (cur_list.items) |n| {
                    if (std.mem.eql(u8, n.name, seg)) {
                        found = n;
                        break;
                    }
                }
                if (found == null) {
                    const created = try self.arena.create(NsTreeNode);
                    created.* = .{ .name = seg };
                    try cur_list.append(self.arena, created);
                    found = created;
                }
                cur_node = found;
                cur_list = &found.?.children;
            }
            if (cur_node) |leaf_ns| {
                var dup = false;
                for (leaf_ns.leaves.items) |ex| {
                    if (std.mem.eql(u8, ex.local_name, b.local_name)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) try leaf_ns.leaves.append(self.arena, b);
            }
        }
    }

    for (root_nodes.items) |rn| {
        try emitNsTreeNode(self, dst, rn, 0);
    }
    return true;
}

fn emitNsTreeNode(self: *CppTranslator, dst: *std.ArrayList(u8), node: *const NsTreeNode, depth: usize) !void {
    for (0..depth) |_| try dst.appendSlice(self.arena, "    ");
    const vis = if (depth == 0) "" else "pub ";
    const hdr = try self.arena.print("{s}const {s} = struct {{\n", .{ vis, try Types.escapeZigIdent(self.arena, node.name) });
    try dst.appendSlice(self.arena, hdr);
    for (node.leaves.items) |b| {
        for (0..depth + 1) |_| try dst.appendSlice(self.arena, "    ");
        const line = try self.arena.print("pub const {s} = {s}.{s};\n", .{
            try Types.escapeZigIdent(self.arena, b.local_name),
            b.mod_alias,
            b.member_path,
        });
        try dst.appendSlice(self.arena, line);
    }
    for (node.children.items) |child| {
        try emitNsTreeNode(self, dst, child, depth + 1);
    }
    for (0..depth) |_| try dst.appendSlice(self.arena, "    ");
    try dst.appendSlice(self.arena, "};\n");
}

/// Emits minimal `extern "c"` declarations plus demand-driven external header
/// declarations (exact typedefs, evaluated enum constants, `opaque {}` vs
/// sized `extern struct {}` records/bases, generic template stubs, external
/// C++ functions, and recursive external namespace containers) ONLY for
/// symbols transitively referenced by user code.
///
/// Two-phase architecture (prevents stale `opaque {}` and duplicate containers):
/// 1. **Phase 1 (Bounded Fixpoint Discovery):** Walks `auto_extern_vars_list`,
///    `auto_extern_fns_list`, and up to 8 rounds of `demanded_ext_list` so
///    every transitive typedef target, `cpp_func` return type, and
///    `.pointer_type` -> `.value_type` upgrade settles BEFORE anything is rendered.
/// 2. **Phase 2 (Final Rendering + Container Merging):** Records every prefix
///    path that has nested children (e.g. `ExtPath` when `ExtPath.Point` is
///    demanded, `cv.Mat` when `cv.Mat.MSize` is demanded) and merges the
///    record type and its nested members into ONE `pub const X = extern struct { ... };`.
pub fn emitAutoExterns(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
    const has_any = self.opaque_c_types_list.items.len > 0 or
        self.auto_extern_vars_list.items.len > 0 or
        self.auto_extern_fns_list.items.len > 0 or
        self.demanded_ext_list.items.len > 0;
    if (!has_any) return;

    const prev_in_auto = self.in_auto_extern_emit;
    self.in_auto_extern_emit = true;
    defer self.in_auto_extern_emit = prev_in_auto;

    // Phase 1a: Pre-scan `auto_extern_vars` and `auto_extern_fns` signatures
    // to queue any demanded/opaque external types they reference.
    var discard_buf: std.ArrayList(u8) = .empty;
    for (self.auto_extern_vars_list.items) |v| {
        _ = try Types.translateType(self, v.qual_type, false);
    }
    for (self.auto_extern_fns_list.items) |f| {
        discard_buf.clearRetainingCapacity();
        try emitAutoExternFnSig(self, &discard_buf, f);
    }

    // Phase 1b: Bounded 8-round fixpoint discovery over `demanded_ext_list`
    // AND `demanded_ext_members`. Re-scans newly queued entries AND any entry
    // upgraded from `.pointer_type` to `.value_type` so multi-hop typedef chains
    // and external field/method return types all settle BEFORE Phase 2 renders.
    var scanned_kinds: std.ArrayList(ExternalDemandKind) = .empty;
    var scanned_member_pass = false;
    var round: usize = 0;
    while (round < 8) : (round += 1) {
        const prev_len = self.demanded_ext_list.items.len;
        const prev_upgrades = self.demanded_ext_upgrade_count;
        var idx: usize = 0;
        while (idx < prev_len) : (idx += 1) {
            const item = self.demanded_ext_list.items[idx];
            if (idx < scanned_kinds.items.len and scanned_kinds.items[idx] == item.kind) {
                continue;
            }
            if (idx < scanned_kinds.items.len) {
                scanned_kinds.items[idx] = item.kind;
            } else {
                try scanned_kinds.append(self.arena, item.kind);
            }
            if (item.emit_path.len == 0) continue;
            const dot_pos = std.mem.findScalarLast(u8, item.emit_path, '.');
            const ns_prefix_dot = if (dot_pos) |dp| item.emit_path[0..dp] else "";
            const leaf_name = if (dot_pos) |dp| item.emit_path[dp + 1 ..] else item.emit_path;
            if (leaf_name.len == 0 or !Types.isSimpleIdent(leaf_name)) continue;
            _ = try renderDemandedExternal(self, item, leaf_name, ns_prefix_dot);
        }
        if (!scanned_member_pass) {
            scanned_member_pass = true;
            var mem_keys: std.ArrayList([]const u8) = .empty;
            var mit = self.demanded_ext_members.keyIterator();
            while (mit.next()) |mk| try mem_keys.append(self.arena, mk.*);
            for (mem_keys.items) |mkey| {
                const is_tpl = if (self.demanded_ext_index.get(mkey)) |didx|
                    self.demanded_ext_list.items[didx].kind == .template_fn
                else
                    false;
                var tmp_buf: std.ArrayList(u8) = .empty;
                _ = try renderExtRecordBody(self, mkey, is_tpl, &tmp_buf, 1, null);
            }
        }
        if (self.demanded_ext_list.items.len == prev_len and
            self.demanded_ext_upgrade_count == prev_upgrades)
        {
            break;
        }
    }

    // Populate `user_ns_symbol_owner` from BOTH real user declarations inside
    // top-level user namespaces (`user_ns_decl_names`, e.g. `IntParam` in
    // `tesseract`) AND spliced external children (`<user_ns>.<child>`, e.g.
    // `fxcrt.StringViewTemplate`, `cv.detail`, `tesseract.BLOB_CHOICE_LIST`).
    // This guarantees:
    // 1. We NEVER emit a colliding bare root-scope decl (preventing Zig
    //    `ambiguous reference` inside the user namespace).
    // 2. Root-scope auto-extern types/methods automatically qualify bare
    //    references to those symbols as `<owner_ns>.<name>`!
    self.user_ns_symbol_owner.clearRetainingCapacity();
    var uns_it = self.user_ns_decl_names.iterator();
    while (uns_it.next()) |entry| {
        const owner_ns = entry.key_ptr.*;
        var d_it = entry.value_ptr.keyIterator();
        while (d_it.next()) |dname| {
            if (!self.top_level_global_names.contains(dname.*)) {
                try self.user_ns_symbol_owner.put(self.arena, dname.*, owner_ns);
            }
        }
    }
    for (self.demanded_ext_list.items) |item| {
        if (std.mem.findScalar(u8, item.emit_path, '.')) |dp| {
            const root_s = item.emit_path[0..dp];
            if (self.user_ns_names.contains(root_s)) {
                const tail = item.emit_path[dp + 1 ..];
                const first_child = tail[0 .. std.mem.findScalar(u8, tail, '.') orelse tail.len];
                if (first_child.len > 0 and !self.top_level_global_names.contains(first_child)) {
                    try self.user_ns_symbol_owner.put(self.arena, first_child, root_s);
                }
            }
        }
    }

    // Collect all prefix paths that own nested external children (e.g.
    // `"ExtPath"` for `"ExtPath.Point"`, `"cv"` and `"cv.Mat"` for `"cv.Mat.MSize"`)
    // so we emit ONE merged `extern struct` container instead of colliding
    // a standalone leaf decl with a container decl of the same name.
    var container_paths: std.StringHashMapUnmanaged(void) = .empty;
    for (self.demanded_ext_list.items) |item| {
        var p = item.emit_path;
        const first_seg = if (std.mem.findScalar(u8, p, '.')) |fp| p[0..fp] else "";
        const reparent_ns = if (first_seg.len > 0 and !self.user_ns_names.contains(first_seg))
            self.user_ns_symbol_owner.get(first_seg)
        else
            null;
        while (std.mem.findScalarLast(u8, p, '.')) |dp| {
            const prefix = p[0..dp];
            if (prefix.len == 0) break;
            try container_paths.put(self.arena, prefix, {});
            if (reparent_ns) |ons| {
                try container_paths.put(self.arena, try self.arena.print("{s}.{s}", .{ ons, prefix }), {});
            }
            p = prefix;
        }
    }

    // Phase 2a: Render `extern "c"` vars and functions NOW that all transitive
    // typedefs and opaque/value upgrades have settled (so `isOpaqueExternalType`
    // sees `MyFile -> OpaqueFileImpl` and keeps `?*MyFile` instead of `[*c]MyFile`).
    var extern_decls_buf: std.ArrayList(u8) = .empty;
    for (self.auto_extern_vars_list.items) |v| {
        const zig_ty = try Types.translateType(self, v.qual_type, false);
        const line = if (v.const_value) |cv| blk: {
            const esc_name = try Types.escapeZigIdent(self.arena, v.name);
            if (Types.zigIntInfo(zig_ty)) |int_info| {
                const fits = fits_blk: {
                    const parsed = std.fmt.parseInt(i128, cv, 10) catch break :fits_blk false;
                    if (int_info.is_unsigned) {
                        if (parsed < 0) break :fits_blk false;
                        if (int_info.bits >= 127) break :fits_blk true;
                        break :fits_blk parsed <= (@as(i128, 1) << @intCast(int_info.bits)) - 1;
                    } else {
                        if (int_info.bits >= 128) break :fits_blk true;
                        const half: i128 = @as(i128, 1) << @intCast(int_info.bits - 1);
                        break :fits_blk parsed >= -half and parsed <= half - 1;
                    }
                };
                if (!fits) {
                    // C++ negative or narrowing integer constants initialized into
                    // `constexpr` vars (`static_cast<uint8_t>(-1000)`, `static_cast<int8_t>(0xFF)`)
                    // wrap modulo 2^N via two's complement truncation in Zig.
                    if (int_info.is_unsigned) {
                        break :blk try self.arena.print(
                            "pub const {0s}: {1s} = @as({1s}, @truncate(@as(u128, @bitCast(@as(i128, {2s})))));\n",
                            .{ esc_name, zig_ty, cv },
                        );
                    }
                    break :blk try self.arena.print(
                        "pub const {0s}: {1s} = @as({1s}, @bitCast(@as(@Int(.unsigned, @bitSizeOf({1s})), @truncate(@as(u128, @bitCast(@as(i128, {2s})))))));\n",
                        .{ esc_name, zig_ty, cv },
                    );
                }
            }
            break :blk try self.arena.print("pub const {s}: {s} = {s};\n", .{ esc_name, zig_ty, cv });
        } else try self.arena.print("extern \"c\" var {s}: {s};\n", .{ try Types.escapeZigIdent(self.arena, v.name), zig_ty });
        try extern_decls_buf.appendSlice(self.arena, line);
    }
    for (self.auto_extern_fns_list.items) |f| {
        try emitAutoExternFnSig(self, &extern_decls_buf, f);
    }

    // Phase 2a-bis: Unify namespace-qualified external types/templates (`ns.Foo`)
    // with duplicate bare root entries (`Foo`) arising from `using namespace ns;`
    // or `using ns::Foo;`. Merge all demanded members onto the canonical qualified
    // entry (`ns.Foo`) and emit the bare name as a zero-cost Zig type alias
    // `pub const Foo = ns.Foo;` so both spellings share ONE Zig type and ONE method set!
    var bare_to_qualified: std.StringHashMapUnmanaged([]const u8) = .empty;
    for (self.demanded_ext_list.items) |*q_item| {
        if (q_item.kind == .cpp_func or q_item.kind == .enum_const) continue;
        const dp = std.mem.findScalarLast(u8, q_item.emit_path, '.') orelse continue;
        const q_root = q_item.emit_path[0 .. std.mem.findScalar(u8, q_item.emit_path, '.') orelse dp];
        const is_user_ns = self.user_ns_names.contains(q_root);
        const q_leaf = q_item.emit_path[dp + 1 ..];
        if (q_leaf.len == 0) continue;
        if (!is_user_ns and bare_to_qualified.contains(q_leaf)) continue;
        if (self.demanded_ext_index.get(q_leaf)) |bare_idx| {
            const b_item = self.demanded_ext_list.items[bare_idx];
            if (b_item.kind == .cpp_func or b_item.kind == .enum_const) continue;
            if ((b_item.kind == .template_fn) != (q_item.kind == .template_fn)) continue;
            // Merge demanded members and `.value_type` upgrades from bare `Foo`
            // onto canonical `ns.Foo` (for BOTH external AND user namespaces so
            // embedded bases like `tesseract.ELIST_LINK` never regress to `opaque {}`!).
            if (self.demanded_ext_members.get(q_leaf)) |b_mems| {
                for (b_mems.items) |bm| {
                    _ = try recordDemandedExtMember(self, q_item.emit_path, bm);
                }
            }
            if (b_item.kind == .value_type and q_item.kind == .pointer_type) {
                q_item.kind = .value_type;
            }
            if (!is_user_ns and !container_paths.contains(q_leaf)) {
                try bare_to_qualified.put(self.arena, q_leaf, q_item.emit_path);
            }
        }
    }

    // Phase 2b: Render all settled demanded externals into root decls,
    // user-namespace splices, or merged `NsExtNode` containers.
    const NsExtNode = struct {
        name: []const u8,
        children: std.ArrayList(*@This()) = .empty,
        decls: std.ArrayList([]const u8) = .empty,
    };
    var root_ext_decls: std.ArrayList([]const u8) = .empty;
    var root_ns_nodes: std.ArrayList(*NsExtNode) = .empty;
    var emitted_keys: std.StringHashMapUnmanaged(void) = .empty;
    var fg_it = self.top_level_global_names.keyIterator();
    while (fg_it.next()) |k| {
        try emitted_keys.put(self.arena, k.*, {});
    }
    var afn_it = self.auto_extern_fns_seen.keyIterator();
    while (afn_it.next()) |k| {
        try emitted_keys.put(self.arena, k.*, {});
    }
    var avar_it = self.auto_extern_vars_seen.keyIterator();
    while (avar_it.next()) |k| {
        try emitted_keys.put(self.arena, k.*, {});
    }

    var ns_injected_names: std.StringHashMapUnmanaged(void) = .empty;
    var di: usize = 0;
    while (di < self.demanded_ext_list.items.len) : (di += 1) {
        const item = self.demanded_ext_list.items[di];
        if (item.emit_path.len == 0) continue;
        if (emitted_keys.contains(item.emit_path)) continue;
        if (std.mem.findScalar(u8, item.emit_path, '.') == null) {
            if (self.user_ns_symbol_owner.get(item.emit_path)) |owner_ns| {
                // Skip bare root emission when the user namespace ACTUALLY declares or
                // receives a spliced external definition for this symbol (avoiding Zig
                // `ambiguous reference` inside that namespace). For `.template_fn`,
                // check `user_emitted_templates` (not `user_ns_decl_names`, which also
                // records bodyless forward declarations like `template<T> class StringViewTemplate;`).
                const qual_key = try self.arena.print("{s}.{s}", .{ owner_ns, item.emit_path });
                const ns_has_decl = if (item.kind == .template_fn)
                    (self.user_emitted_templates.contains(item.emit_path) or self.demanded_ext_index.contains(qual_key))
                else
                    ((self.user_ns_decl_names.get(owner_ns) != null and
                        self.user_ns_decl_names.get(owner_ns).?.contains(item.emit_path)) or
                        self.demanded_ext_index.contains(qual_key));
                if (ns_has_decl) continue;
            }
        }
        // If this path also owns nested external children (`ExtPath` + `ExtPath.Point`,
        // `cv.Mat` + `cv.Mat.MSize`), skip the standalone leaf decl — `NsExtNode`
        // emits it once as `pub const ExtPath = extern struct { pub const Point = ...; };`.
        if (item.kind != .template_fn and container_paths.contains(item.emit_path)) continue;

        const dot_pos = std.mem.findScalarLast(u8, item.emit_path, '.');
        var ns_prefix_dot = if (dot_pos) |dp| item.emit_path[0..dp] else "";
        const leaf_name = if (dot_pos) |dp| item.emit_path[dp + 1 ..] else item.emit_path;
        if (leaf_name.len == 0 or !Types.isSimpleIdent(leaf_name)) continue;

        // If a root-level external container prefix (e.g. `detail` in
        // `detail.CheckContext`) is also owned by a user namespace (`cv`),
        // reparent it under `cv.detail` so we merge into one container instead
        // of emitting a colliding root `pub const detail`!
        if (ns_prefix_dot.len > 0) {
            const first_seg = ns_prefix_dot[0 .. std.mem.findScalar(u8, ns_prefix_dot, '.') orelse ns_prefix_dot.len];
            if (!self.user_ns_names.contains(first_seg)) {
                if (self.user_ns_symbol_owner.get(first_seg)) |owner_ns| {
                    ns_prefix_dot = try self.arena.print("{s}.{s}", .{ owner_ns, ns_prefix_dot });
                    const reparented_key = try self.arena.print("{s}.{s}", .{ ns_prefix_dot, leaf_name });
                    if (emitted_keys.contains(reparented_key)) continue;
                    try emitted_keys.put(self.arena, reparented_key, {});
                }
            }
        }

        const root_seg = if (ns_prefix_dot.len > 0)
            ns_prefix_dot[0 .. std.mem.findScalar(u8, ns_prefix_dot, '.') orelse ns_prefix_dot.len]
        else
            leaf_name;

        const splice_into_user_ns = ns_prefix_dot.len > 0 and
            std.mem.findScalar(u8, ns_prefix_dot, '.') == null and
            self.user_ns_names.contains(root_seg);
        if (splice_into_user_ns) {
            if (item.kind == .template_fn) {
                if (self.user_emitted_templates.contains(leaf_name)) continue;
            } else if (self.user_ns_decl_names.get(root_seg)) |ns_set| {
                if (ns_set.contains(leaf_name)) continue;
            }
            const inj_key = try self.arena.print("{s}.{s}", .{ root_seg, leaf_name });
            if (ns_injected_names.contains(inj_key) or (item.kind != .template_fn and container_paths.contains(inj_key))) continue;
            try ns_injected_names.put(self.arena, inj_key, {});
        } else if (ns_prefix_dot.len > 0 and
            self.top_level_global_names.contains(root_seg) and
            !self.user_ns_names.contains(root_seg))
        {
            continue;
        }

        try emitted_keys.put(self.arena, item.emit_path, {});

        if (ns_prefix_dot.len == 0) {
            if (bare_to_qualified.get(leaf_name)) |qual_target| {
                const alias_line = try self.arena.print("pub const {s} = {s};\n", .{
                    try Types.escapeZigIdent(self.arena, leaf_name),
                    qual_target,
                });
                try root_ext_decls.append(self.arena, alias_line);
                continue;
            }
        }

        const rendered = (try renderDemandedExternal(self, item, leaf_name, ns_prefix_dot)) orelse continue;

        if (splice_into_user_ns) {
            const gop = try self.ns_inject_snippets.getOrPut(self.arena, root_seg);
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            try gop.value_ptr.append(self.arena, rendered);
        } else if (ns_prefix_dot.len == 0) {
            try root_ext_decls.append(self.arena, rendered);
        } else {
            var cur_list = &root_ns_nodes;
            var cur_node: ?*NsExtNode = null;
            var seg_it = std.mem.splitScalar(u8, ns_prefix_dot, '.');
            while (seg_it.next()) |seg| {
                if (seg.len == 0) continue;
                var found: ?*NsExtNode = null;
                for (cur_list.items) |n| {
                    if (std.mem.eql(u8, n.name, seg)) {
                        found = n;
                        break;
                    }
                }
                if (found == null) {
                    const created = try self.arena.create(NsExtNode);
                    created.* = .{ .name = seg };
                    try cur_list.append(self.arena, created);
                    found = created;
                }
                cur_node = found;
                cur_list = &found.?.children;
            }
            if (cur_node) |leaf_ns| {
                try leaf_ns.decls.append(self.arena, rendered);
            }
        }
    }

    // Emit `opaque_c_types_list` entries not already emitted via `demanded_ext_list`,
    // merged into a container node, or owned by a user namespace.
    for (self.opaque_c_types_list.items) |tname| {
        if (emitted_keys.contains(tname) or container_paths.contains(tname) or self.user_ns_symbol_owner.contains(tname)) continue;
        try emitted_keys.put(self.arena, tname, {});
        const line = try self.arena.print("pub const {s} = opaque {{}};\n", .{try Types.escapeZigIdent(self.arena, tname)});
        try dst.appendSlice(self.arena, line);
    }
    for (root_ext_decls.items) |decl_src| {
        try dst.appendSlice(self.arena, decl_src);
    }
    // Emit synthesized external namespace / nested-type containers as `extern struct`
    // (or `struct` when demanded fields contain non-extern Zig types like slices/ArrayLists)
    // so containers that also double as record types (`ExtPath`, `ExtStride`, `cv.Mat`)
    // carry BOTH their nested types AND their demanded fields, ctors, and methods!
    const NsEmitter = struct {
        fn emit(tr: *CppTranslator, out: *std.ArrayList(u8), node: *const NsExtNode, parent_path: []const u8, depth: usize) !void {
            const arena = tr.arena;
            const full_path = if (parent_path.len == 0)
                node.name
            else
                try arena.print("{s}.{s}", .{ parent_path, node.name });
            // Collect nested child container and declaration names so demanded
            // fields/methods in `body_buf` never collide with nested `node.decls`
            // or `node.children` inside the same Zig struct container.
            var nested_names: std.StringHashMapUnmanaged(void) = .empty;
            for (node.children.items) |ch| {
                try nested_names.put(arena, ch.name, {});
            }
            for (node.decls.items) |d| {
                if (AstUtils.extractTopDeclNameFromZigSnippet(d)) |dn| {
                    try nested_names.put(arena, dn, {});
                }
            }
            var body_buf: std.ArrayList(u8) = .empty;
            const br = try renderExtRecordBody(tr, full_path, false, &body_buf, depth + 1, &nested_names);
            for (0..depth) |_| try out.appendSlice(arena, "    ");
            const struct_kw: []const u8 = if (br.is_ext_compat) "extern struct" else "struct";
            const hdr = try arena.print("pub const {s} = {s} {{\n", .{ try Types.escapeZigIdent(arena, node.name), struct_kw });
            try out.appendSlice(arena, hdr);
            if (body_buf.items.len > 0) {
                try out.appendSlice(arena, body_buf.items);
            }
            for (node.decls.items) |d| {
                var lines = std.mem.splitScalar(u8, d, '\n');
                while (lines.next()) |ln| {
                    if (ln.len == 0) continue;
                    for (0..depth + 1) |_| try out.appendSlice(arena, "    ");
                    try out.appendSlice(arena, ln);
                    try out.append(arena, '\n');
                }
            }
            for (node.children.items) |ch| {
                try emit(tr, out, ch, full_path, depth + 1);
            }
            for (0..depth) |_| try out.appendSlice(arena, "    ");
            try out.appendSlice(arena, "};\n");
        }
    };
    for (root_ns_nodes.items) |rn| {
        if (self.user_ns_names.contains(rn.name)) {
            // Multi-level external paths rooted in an existing top-level user
            // namespace (e.g. `cv.Mat.MSize`, `cv.detail.Helper` when the TU
            // opens `namespace cv`) splice their direct children/decls into
            // that namespace instead of emitting a duplicate `pub const cv`.
            const ns_existing = self.user_ns_decl_names.get(rn.name);
            const gop = try self.ns_inject_snippets.getOrPut(self.arena, rn.name);
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            for (rn.decls.items) |d| {
                try gop.value_ptr.append(self.arena, d);
            }
            for (rn.children.items) |ch| {
                if (ns_existing) |ns_set| {
                    if (ns_set.contains(ch.name)) continue;
                }
                var ch_buf: std.ArrayList(u8) = .empty;
                try NsEmitter.emit(self, &ch_buf, ch, rn.name, 0);
                try gop.value_ptr.append(self.arena, try ch_buf.toOwnedSlice(self.arena));
            }
            continue;
        }
        if (emitted_keys.contains(rn.name)) continue;
        try emitted_keys.put(self.arena, rn.name, {});
        try NsEmitter.emit(self, dst, rn, "", 0);
    }
    try dst.appendSlice(self.arena, extern_decls_buf.items);
    try dst.append(self.arena, '\n');
}

/// Renders a single `DemandedExternal` entry into its Zig declaration string.
fn renderDemandedExternal(
    self: *CppTranslator,
    item: DemandedExternal,
    leaf_name: []const u8,
    ns_prefix_dot: []const u8,
) !?[]const u8 {
    const escaped_leaf = try Types.escapeZigIdent(self.arena, leaf_name);
    switch (item.kind) {
        .enum_const => {
            // If this enumerator belongs to an external `enum : bool` (e.g.
            // `enum class ClipType : bool { kRect, kMask }`), emit a `bool`
            // constant so comparisons (`rgn->GetType() != kRect`) match the
            // enum's Zig `bool` representation cleanly.
            const sym_ec = (if (item.lookup_id.len > 0) self.ext_sym_by_id.get(item.lookup_id) else null) orelse
                self.ext_sym_by_name.get(leaf_name);
            const owner_hint = if (item.fn_qt.len > 0)
                Types.stripTypeQualifiers(item.fn_qt)
            else if (sym_ec) |ec|
                ec.enum_owner
            else
                "";
            const is_bool_owner = blk_bo: {
                if (owner_hint.len > 0) {
                    const owner_sym = self.ext_sym_by_qual.get(owner_hint) orelse
                        self.ext_sym_by_name.get(Types.bareNameAfterColons(owner_hint));
                    if (owner_sym) |os| {
                        if (os.kind == .enum_decl and std.mem.eql(u8, os.qual_type, "bool")) {
                            break :blk_bo true;
                        }
                    }
                }
                break :blk_bo false;
            };
            if (is_bool_owner) {
                const bval = if (item.enum_val) |ev|
                    (!std.mem.eql(u8, ev, "0") and !std.mem.eql(u8, ev, "false"))
                else
                    false;
                return try self.arena.print("pub const {s}: bool = {s};\n", .{ escaped_leaf, if (bval) "true" else "false" });
            }
            // Assign distinct sequential fallback values when Clang did not
            // expose the enumerator's constant value so `switch` prongs over
            // external enums never fail with `duplicate switch value '0'`.
            const val_s = if (item.enum_val) |ev|
                ev
            else blk: {
                const seq = self.ext_enum_const_seq;
                self.ext_enum_const_seq += 1;
                break :blk try self.arena.print("{d}", .{seq});
            };
            // If the enumerator belongs to a forward-declared user `enum class`
            // (e.g. `namespace fxge { enum class FontEncoding : uint32_t; }` whose
            // enumerators live in a skipped header), type the constant as that
            // Zig enum via `@fromBackingInt(...)` so both `switch` and `return` match!
            if (owner_hint.len > 0 and (self.enum_underlying_types.contains(owner_hint) or
                self.enum_underlying_types.contains(Types.bareNameAfterColons(owner_hint))))
            {
                const owner_zig = try Types.translateType(self, owner_hint, false);
                return try self.arena.print("pub const {s}: {s} = @fromBackingInt({s});\n", .{ escaped_leaf, owner_zig, val_s });
            }
            const int_ty = Types.inferIntTypeForConstStr(val_s);
            return try self.arena.print("pub const {s}: {s} = {s};\n", .{ escaped_leaf, int_ty, val_s });
        },
        .template_fn => {
            const arity = item.template_arity;
            var buf: std.ArrayList(u8) = .empty;
            try buf.appendSlice(self.arena, try self.arena.print("pub fn {s}(", .{escaped_leaf}));
            for (0..arity) |idx| {
                if (idx > 0) try buf.appendSlice(self.arena, ", ");
                try buf.appendSlice(self.arena, try self.arena.print("comptime _P{d}: anytype", .{idx}));
            }
            try buf.appendSlice(self.arena, ") type {\n");
            var body_buf: std.ArrayList(u8) = .empty;
            const br = try renderExtRecordBody(self, item.emit_path, true, &body_buf, 2, null);
            const is_ext_compat = br.is_ext_compat;
            for (0..arity) |idx| {
                const pname = try self.arena.print("_P{d}", .{idx});
                if (!AstUtils.containsIdentToken(body_buf.items, pname)) {
                    try buf.appendSlice(self.arena, try self.arena.print("    _ = {s};\n", .{pname}));
                }
            }
            if (body_buf.items.len > 0) {
                const struct_kw: []const u8 = if (is_ext_compat) "extern struct" else "struct";
                try buf.appendSlice(self.arena, try self.arena.print("    return {s} {{\n", .{struct_kw}));
                try buf.appendSlice(self.arena, body_buf.items);
                try buf.appendSlice(self.arena, "    };\n}\n");
            } else {
                try buf.appendSlice(self.arena, "    return extern struct {};\n}\n");
            }
            return try buf.toOwnedSlice(self.arena);
        },
        .cpp_func => {
            const qt = Types.stripNoexcept(item.fn_qt);
            const dqt = Types.stripNoexcept(item.fn_dqt);
            const ret_qt_s = if (item.call_ret_qt.len > 0) item.call_ret_qt else Types.extractReturnType(qt);
            const ret_dqt_s = if (item.call_ret_dqt.len > 0) item.call_ret_dqt else Types.extractReturnType(dqt);
            const eff_ret_s = if (ret_dqt_s.len > 0 and shouldPreferDesugaredReturnType(self, ret_qt_s, ret_dqt_s))
                ret_dqt_s
            else if (ret_qt_s.len > 0)
                ret_qt_s
            else
                ret_dqt_s;
            var ret_ty = if (eff_ret_s.len > 0 and !std.mem.eql(u8, eff_ret_s, "void"))
                try Types.translateTypeFull(self, eff_ret_s, false, false, false)
            else
                "void";
            if (item.fn_returns_ref and !std.mem.eql(u8, ret_ty, "void") and !std.mem.startsWith(u8, ret_ty, "*")) {
                ret_ty = try self.arena.print("*{s}", .{ret_ty});
            }
            // If emitting inside a (possibly nested) namespace container
            // (`pub const testing = struct { pub const internal = struct { ... }; };`)
            // and `ret_ty` (possibly wrapped in `?*`, `*const `, `[]`, etc.) names a
            // bare type ALSO declared inside `ns_prefix_dot` or any ancestor namespace
            // (while a file-scope alias of the same name exists), qualify with the
            // owning namespace (`?*testing.TestInfo`) to prevent Zig `ambiguous reference`.
            if (ns_prefix_dot.len > 0) {
                ret_ty = try qualifyAmbiguousTypeInNs(self, ret_ty, ns_prefix_dot);
            }
            var param_count: usize = 0;
            var is_variadic = false;
            var fixed_param_raws: std.ArrayList([]const u8) = .empty;
            if (std.mem.findScalar(u8, qt, '(')) |lp| {
                if (std.mem.findScalarLast(u8, qt, ')')) |rp| {
                    if (rp > lp) {
                        const params_s = std.mem.trim(u8, qt[lp + 1 .. rp], " \t");
                        if (params_s.len > 0 and !std.mem.eql(u8, params_s, "void")) {
                            var it = Types.splitTopLevelCommas(params_s);
                            while (it.next()) |raw_p| {
                                const p = std.mem.trim(u8, raw_p, " \t");
                                if (p.len == 0) continue;
                                if (std.mem.eql(u8, p, "...")) {
                                    is_variadic = true;
                                } else {
                                    param_count += 1;
                                    try fixed_param_raws.append(self.arena, p);
                                }
                            }
                        }
                    }
                }
            }
            if (!is_variadic) {
                if (item.call_param_count) |cpc| {
                    param_count = cpc;
                }
            }
            // For variadic external C++ functions (e.g. `tesseract::tprintf(const char*, ...)`),
            // emit a C-variadic `pub extern fn` when all fixed parameter types and return type
            // are C-ABI compatible so call sites with 0..N trailing arguments pass Deep Sema
            // without arity mismatches.
            if (is_variadic) {
                var c_abi_ok = Types.isZigTypeCAbiCompatibleSimple(ret_ty);
                var fixed_zig_tys: std.ArrayList([]const u8) = .empty;
                if (c_abi_ok) {
                    for (fixed_param_raws.items) |raw_p| {
                        const pty = try Types.translateExternType(self, raw_p);
                        if (!Types.isZigTypeCAbiCompatibleSimple(pty)) {
                            c_abi_ok = false;
                            break;
                        }
                        try fixed_zig_tys.append(self.arena, pty);
                    }
                }
                if (c_abi_ok) {
                    var vbuf: std.ArrayList(u8) = .empty;
                    try vbuf.appendSlice(self.arena, try self.arena.print("pub extern fn {s}(", .{escaped_leaf}));
                    for (fixed_zig_tys.items, 0..) |pty, idx| {
                        if (idx > 0) try vbuf.appendSlice(self.arena, ", ");
                        try vbuf.appendSlice(self.arena, pty);
                    }
                    if (fixed_zig_tys.items.len > 0) try vbuf.appendSlice(self.arena, ", ");
                    try vbuf.appendSlice(self.arena, try self.arena.print("...) {s};\n", .{ret_ty}));
                    return try vbuf.toOwnedSlice(self.arena);
                }
            }
            var buf: std.ArrayList(u8) = .empty;
            if (item.is_generic_ret_param) {
                try buf.appendSlice(self.arena, try self.arena.print("pub fn {s}(comptime _T0: type", .{escaped_leaf}));
                for (0..param_count) |idx| {
                    try buf.appendSlice(self.arena, try self.arena.print(", _a{d}: anytype", .{idx}));
                }
                try buf.appendSlice(self.arena, ") _T0 {\n");
                for (0..param_count) |idx| {
                    try buf.appendSlice(self.arena, try self.arena.print("    _ = _a{d};\n", .{idx}));
                }
                self.uses_default_init = true;
                try buf.appendSlice(self.arena, "    if (@inComptime()) return zestDefaultInit(_T0);\n");
                try buf.appendSlice(self.arena, "    @panic(\"external C++ function template\");\n}\n");
                return try buf.toOwnedSlice(self.arena);
            }
            try buf.appendSlice(self.arena, try self.arena.print("pub fn {s}(", .{escaped_leaf}));
            for (0..param_count) |idx| {
                if (idx > 0) try buf.appendSlice(self.arena, ", ");
                try buf.appendSlice(self.arena, try self.arena.print("_a{d}: anytype", .{idx}));
            }
            if (is_variadic) {
                if (param_count > 0) try buf.appendSlice(self.arena, ", ");
                try buf.appendSlice(self.arena, "_zest_varargs: anytype");
            }
            try buf.appendSlice(self.arena, try self.arena.print(") {s} {{\n", .{ret_ty}));
            for (0..param_count) |idx| {
                try buf.appendSlice(self.arena, try self.arena.print("    _ = _a{d};\n", .{idx}));
            }
            if (is_variadic) {
                try buf.appendSlice(self.arena, "    _ = _zest_varargs;\n");
            }
            // Allow global comptime initializers calling external helper
            // functions (e.g. `kInit = ExtHelper()`) to pass Deep Sema without
            // hitting `encountered @panic at comptime`.
            if (!std.mem.eql(u8, ret_ty, "void")) {
                self.uses_default_init = true;
                try buf.appendSlice(self.arena, try self.arena.print("    if (@inComptime()) return zestDefaultInit({s});\n", .{ret_ty}));
            }
            try buf.appendSlice(self.arena, "    @panic(\"external C++ function\");\n}\n");
            return try buf.toOwnedSlice(self.arena);
        },
        .pointer_type, .value_type => {
            // Resolve against indexed skipped-header symbols first: exact
            // typedefs/using aliases and enums emit their real Zig types!
            const sym_opt: ?ClangAst.ExternalSymbol = blk: {
                if (item.lookup_id.len > 0) {
                    if (self.ext_sym_by_id.get(item.lookup_id)) |s| break :blk s;
                }
                if (item.lookup_name.len > 0) {
                    if (self.ext_sym_by_qual.get(item.lookup_name)) |s| break :blk s;
                    if (self.ext_sym_by_name.get(item.lookup_name)) |s| break :blk s;
                }
                if (self.ext_sym_by_name.get(leaf_name)) |s| break :blk s;
                break :blk null;
            };
            if (sym_opt) |sym| {
                if (sym.kind == .typedef) {
                    const raw_target = if (sym.qual_type.len > 0) sym.qual_type else sym.desugared_qual_type;
                    const clean_t = Types.stripTypeQualifiers(raw_target);
                    const clean_dt = Types.stripTypeQualifiers(sym.desugared_qual_type);
                    // C `typedef enum { ... } Foo;` may record `qualType = "Foo"` (or `"enum Foo"`)
                    // with `desugaredQualType = "enum (unnamed at ...)"` — always lower to `i32`!
                    if (Types.isAnonymousEnumQualType(clean_t) or
                        Types.isAnonymousEnumQualType(clean_dt) or
                        std.mem.startsWith(u8, std.mem.trimStart(u8, raw_target, " \t"), "enum ") or
                        std.mem.startsWith(u8, std.mem.trimStart(u8, sym.desugared_qual_type, " \t"), "enum "))
                    {
                        return try self.arena.print("pub const {s} = i32;\n", .{escaped_leaf});
                    }
                    // Avoid self-referential typedef cycles (`typedef struct Foo Foo;` or mutual typedefs).
                    if (raw_target.len > 0 and
                        !std.mem.eql(u8, clean_t, leaf_name) and
                        !Types.isAnonymousRecordQualType(clean_t) and
                        !Types.isAnonymousEnumQualType(clean_t) and
                        !self.resolving_ext_typedefs.contains(item.emit_path))
                    {
                        try self.resolving_ext_typedefs.put(self.arena, item.emit_path, {});
                        defer _ = self.resolving_ext_typedefs.remove(item.emit_path);
                        const eff_t = if (Types.shouldPreferDesugaredType(raw_target, sym.desugared_qual_type))
                            sym.desugared_qual_type
                        else
                            raw_target;
                        // Propagate pointer-only vs by-value demand through typedef
                        // aliases (`MyFile*` -> `OpaqueFileImpl` stays `.pointer_type`,
                        // while `TransitiveAlias v` upgrades `TransitiveVal` -> `.value_type`!).
                        var resolved = try Types.translateTypeInternal(self, eff_t, false, false, false, item.kind == .pointer_type);
                        // External `extern "C"` function-pointer typedefs (e.g. FreeType's
                        // `FT_Outline_MoveToFunc`) carry `callconv(.c)` when an `extern "C"`
                        // function is assigned to them, preserving plain `fn` for C++ callbacks.
                        if (sym.is_extern_c and
                            self.extern_c_cb_typedefs.contains(leaf_name) and
                            (std.mem.startsWith(u8, resolved, "?*const fn (") or std.mem.startsWith(u8, resolved, "*const fn (")) and
                            std.mem.find(u8, resolved, "callconv(.c)") == null)
                        {
                            if (Types.findClosingFnParen(resolved)) |rp| {
                                resolved = try self.arena.print("{s} callconv(.c){s}", .{ resolved[0 .. rp + 1], resolved[rp + 1 ..] });
                            }
                        }
                        if (!std.mem.eql(u8, resolved, escaped_leaf) and !std.mem.eql(u8, resolved, item.emit_path)) {
                            return try self.arena.print("pub const {s} = {s};\n", .{ escaped_leaf, resolved });
                        }
                    }
                } else if (sym.kind == .enum_decl) {
                    const under = if (sym.qual_type.len > 0)
                        try Types.translateTypeFull(self, sym.qual_type, false, false, false)
                    else
                        "i32";
                    return try self.arena.print("pub const {s} = {s};\n", .{ escaped_leaf, under });
                } else if (sym.kind == .enum_const) {
                    const val_s = sym.enum_const_value orelse "0";
                    const int_ty = Types.inferIntTypeForConstStr(val_s);
                    return try self.arena.print("pub const {s}: {s} = {s};\n", .{ escaped_leaf, int_ty, val_s });
                } else if (sym.kind == .record and sym.is_union) {
                    var ubody: std.ArrayList(u8) = .empty;
                    const ur = try renderExtRecordBody(self, item.emit_path, false, &ubody, 1, null);
                    if (ubody.items.len > 0) {
                        const union_kw: []const u8 = if (ur.is_ext_compat) "extern union" else "union";
                        // Zig forbids 0-field `extern union` / `union`: when only methods or
                        // ctors were demanded on an external union, prepend a fallback `_raw: u8` field.
                        const pad_field: []const u8 = if (ur.field_count == 0) "    _raw: u8,\n" else "";
                        return try self.arena.print("pub const {s} = {s} {{\n{s}{s}}};\n", .{
                            escaped_leaf,
                            union_kw,
                            pad_field,
                            ubody.items,
                        });
                    }
                    return try self.arena.print("pub const {s} = extern union {{ _raw: u8 }};\n", .{escaped_leaf});
                }
            }
            if (item.kind == .value_type) {
                var body_buf: std.ArrayList(u8) = .empty;
                const br = try renderExtRecordBody(self, item.emit_path, false, &body_buf, 1, null);
                if (body_buf.items.len > 0) {
                    const struct_kw: []const u8 = if (br.is_ext_compat) "extern struct" else "struct";
                    return try self.arena.print("pub const {s} = {s} {{\n{s}}};\n", .{
                        escaped_leaf,
                        struct_kw,
                        body_buf.items,
                    });
                }
                return try self.arena.print("pub const {s} = extern struct {{}};\n", .{escaped_leaf});
            }
            return try self.arena.print("pub const {s} = opaque {{}};\n", .{escaped_leaf});
        },
    }
}

/// Resolves a receiver/constructed C++ type (`raw_qt`, `raw_dqt`) to its
/// canonical external record or class-template `emit_path` (e.g. `"_ExtImage"`,
/// `"ExtDerived"`, `"ExtGrid"`, `"ExtStride"`, `"ExtStride.Index"`,
/// `"std_wstring_convert_convert_type_wchar_t"`), returning `null` for user-defined
/// records, primitives, and natively-lifted STL types.
///
/// Side effect: automatically upgrades the resolved external type (and every
/// typedef hop leading to it, e.g. `ExtImage` -> `_ExtImage`) from
/// `.pointer_type` (`opaque {}`) to `.value_type` (`struct { ... }`) so field
/// and method accesses NEVER hit `opaque {}` in Deep Sema!
pub fn resolveExternalRecordKey(
    self: *CppTranslator,
    raw_qt: []const u8,
    raw_dqt: []const u8,
) !?[]const u8 {
    return try resolveExternalRecordKeyDepth(self, raw_qt, raw_dqt, 0);
}

fn resolveExternalRecordKeyDepth(
    self: *CppTranslator,
    raw_qt: []const u8,
    raw_dqt: []const u8,
    depth: usize,
) anyerror!?[]const u8 {
    if (depth > 8) return null;
    if (self.options.auto_imports) return null;
    const qt_trim = std.mem.trim(u8, raw_qt, " \t");
    const dqt_trim = std.mem.trim(u8, raw_dqt, " \t");
    // Prefer `desugaredQualType` when `qualType` is an STL/container member
    // typedef (`value_type &`, `reference`, `const_reference`, `pointer`,
    // `element_type`, `mapped_type`) or smart-pointer wrapper so members
    // accessed through `vec[i].field` or `unique_ptr->method()` resolve
    // onto the REAL underlying external struct (e.g. `JBig2HuffmanCode`,
    // `CJBig2_Image`, `CJBig2_GRDProc`)!
    const prefer_dqt = dqt_trim.len > 0 and (qt_trim.len == 0 or
        Types.shouldPreferDesugaredType(qt_trim, dqt_trim) or
        shouldPreferDesugaredReturnType(self, qt_trim, dqt_trim) or
        std.mem.find(u8, qt_trim, "value_type") != null or
        std.mem.find(u8, qt_trim, "reference") != null or
        std.mem.find(u8, qt_trim, "pointer") != null or
        std.mem.find(u8, qt_trim, "element_type") != null or
        std.mem.find(u8, qt_trim, "mapped_type") != null);
    var s = if (prefer_dqt) dqt_trim else qt_trim;
    if (s.len == 0) return null;

    // Peel pointers, references, fixed array dims (`ExtHeap[60]`), leading/trailing
    // const, and C++ elaborators in a loop so every qualifier order (`const class ELIST_LINK *`,
    // `LinkNode *const`, `class ELIST_LINK const &`, `RecodeHeap[60]`) reduces cleanly.
    while (s.len > 0) {
        const before = s;
        s = Types.stripFixedArrayDims(s);
        s = Types.stripTrailingPtrCvQuals(s);
        if (std.mem.endsWith(u8, s, "*") or std.mem.endsWith(u8, s, "&")) {
            s = std.mem.trimEnd(u8, s[0 .. s.len - 1], " \t");
        }
        s = Types.stripTypeQualifiers(s);
        if (std.mem.startsWith(u8, s, "::")) s = std.mem.trimStart(u8, s[2..], " \t");
        if (s.len == before.len and std.mem.eql(u8, s, before)) break;
    }
    if (std.mem.find(u8, s, "std::__1::") != null) {
        s = try std.mem.replaceOwned(u8, self.arena, s, "std::__1::", "std::");
    }
    if (s.len == 0) return null;

    // Never synthesize external declarations for anonymous enums, lifted
    // GoogleTest fixture base classes, or user-owned anonymous nested records.
    // External anonymous header unions/structs (`union (unnamed at Foo.h:40:3)`)
    // ARE resolved to their sanitized identifier so field accesses (`flags_.s`,
    // `flags_.c`) synthesize cleanly on the stub type!
    if (Types.isAnonymousEnumQualType(s) or
        Types.isDependentOrAutoType(s) or
        std.mem.eql(u8, s, "testing::Test") or
        std.mem.startsWith(u8, s, "testing::TestWithParam<") or
        self.known_template_param_names.contains(s))
    {
        return null;
    }
    if (Types.isAnonymousRecordQualType(s) or
        std.mem.find(u8, s, "unnamed at ") != null or
        std.mem.find(u8, s, "anonymous struct") != null or
        std.mem.find(u8, s, "anonymous union") != null or
        std.mem.find(u8, s, "anonymous class") != null)
    {
        if (self.user_anon_record_qts.contains(s)) return null;
        const sanitized_anon = try Types.sanitizeCppTypeToIdent(self.arena, s);
        if (self.demanded_ext_index.contains(sanitized_anon) or
            (self.current_source_file != null and std.mem.find(u8, s, self.current_source_file.?) == null))
        {
            try demandExternalType(self, sanitized_anon, s, false);
            return sanitized_anon;
        }
        return null;
    }

    // Unwrap smart pointers (`std::unique_ptr<T>`, `RetainPtr<T>`, `UnownedPtr<T>`)
    // so `ptr->method()` / `ptr->field` demands members on pointee `T`!
    if (Types.extractSmartPtrInner(s)) |sp_inner| {
        var pit = Types.splitTopLevelCommas(sp_inner);
        const first_arg = std.mem.trim(u8, pit.next() orelse sp_inner, " \t");
        if (first_arg.len > 0 and !std.mem.endsWith(u8, first_arg, "[]")) {
            return try resolveExternalRecordKeyDepth(self, first_arg, "", depth + 1);
        }
        return null;
    }

    // Skip primitives (including typedefs that desugar to primitives such as
    // `UnderlyingType -> int`, `cmsBool -> int`), va_list, and lifted STL types.
    if (Types.mapPrimitiveType(s) != null or Types.isVaListType(s)) return null;
    if (dqt_trim.len > 0) {
        const clean_dqt = Types.stripTypeQualifiers(dqt_trim);
        if (Types.mapPrimitiveType(clean_dqt) != null or Types.isVaListType(clean_dqt)) return null;
    }
    if (Types.isStlLiftedType(s) or
        Types.isStlVectorType(s) or
        Types.isAnyStlStringType(s) or
        Types.isStlMapType(s) or
        Types.isStlOptionalType(s) or
        Types.isCheckedNumericType(s) or
        Types.isStlPairType(s) or Types.isStlTupleType(s) or
        Types.isStdArrayType(s) or Types.isSpanType(s) or
        Types.isStringViewType(s) or Types.isStlWStringViewType(s) or
        Types.isStdMt19937Type(s) or
        std.mem.find(u8, s, "initializer_list<") != null)
    {
        return null;
    }

    // Check if it is an external `ClassTemplateDecl` instantiation (e.g. `ExtGrid<int>`,
    // `stemming::english_stem<std::wstring>`). Use `findMatchingOpenAngle` from the
    // trailing `>` so nested member templates like `Outer<int>::Inner<float>` do NOT
    // falsely split on `Outer`'s `<`!
    if (std.mem.endsWith(u8, s, ">")) {
        if (Types.findMatchingOpenAngle(s)) |lt| {
            const raw_base = std.mem.trim(u8, s[0..lt], " \t");
            const stripped_base = self.stripCurrentNamespace(raw_base);
            if (self.class_templates.get(raw_base) orelse self.class_templates.get(stripped_base)) |info| {
                if (self.user_emitted_templates.contains(info.name)) return null;
                // Keep canonical namespace-qualified emit path (`ns.Tpl`) WITHOUT
                // stripping `current_ns`, so overloads invoked both inside and outside
                // `namespace ns` share ONE `record_key` and disambiguate cleanly.
                const tpl_sym_opt = self.ext_sym_by_qual.get(raw_base) orelse
                    self.ext_sym_by_name.get(Types.bareNameAfterColons(raw_base));
                const emit_tpl_path = if (std.mem.find(u8, raw_base, "::") != null)
                    try std.mem.replaceOwned(u8, self.arena, raw_base, "::", ".")
                else if (tpl_sym_opt != null and tpl_sym_opt.?.ns_prefix.len > 0)
                    try self.arena.print("{s}.{s}", .{
                        try std.mem.replaceOwned(u8, self.arena, tpl_sym_opt.?.ns_prefix, "::", "."),
                        raw_base,
                    })
                else
                    raw_base;
                // Count template args for demandExternalTemplate in case it hasn't been queued yet.
                var arg_cnt: usize = 0;
                var ait = Types.splitTopLevelCommas(s[lt + 1 .. s.len - 1]);
                while (ait.next()) |a| {
                    if (std.mem.trim(u8, a, " \t").len > 0) arg_cnt += 1;
                }
                const final_arity = @max(arg_cnt, info.params.len);
                try demandExternalTemplate(self, emit_tpl_path, raw_base, final_arity);
                return emit_tpl_path;
            }
            // Non-indexed C++ template (e.g. `std::wstring_convert<...>`):
            // sanitize to its identifier and upgrade to `.value_type`.
            if (self.template_type_names.contains(s) or self.user_type_names.contains(raw_base)) return null;
            const sanitized = try Types.sanitizeCppTypeToIdent(self.arena, s);
            try demandExternalType(self, sanitized, s, false);
            return sanitized;
        }
    }

    if (Types.hasInvalidZigTypePathChars(s)) {
        // Anonymous-namespace user classes (`fxcodec::(anonymous namespace)::RLScanlineDecoder`)
        // contain `(` / `)` in Clang's qualified name — NEVER synthesize a fake external
        // struct for a user-defined record, or inherited base fields (`ScanlineDecoder`) break!
        const bare_inv = Types.bareNameAfterColons(s);
        if (self.record_nodes_by_name.contains(bare_inv) or self.vtable_interfaces.contains(bare_inv)) {
            return null;
        }
        const sanitized = try Types.sanitizeCppTypeToIdent(self.arena, s);
        try demandExternalType(self, sanitized, s, false);
        return sanitized;
    }

    // Follow external typedef chains (e.g. `ExtImage` -> `_ExtImage`,
    // `IplImage` -> `_IplImage`, `WideStringView` -> `StringViewTemplate<wchar_t>`),
    // re-stripping pointers/qualifiers and re-checking primitives/enums/lifted STL
    // types on EVERY hop so external enums (`enum Foo`, `typedef enum { ... } Bar`)
    // and typedefs to primitives/STL types are NEVER misclassified as records!
    var cur_cpp = s;
    var hop: usize = 0;
    while (hop < 6) : (hop += 1) {
        while (cur_cpp.len > 0) {
            const before = cur_cpp;
            if (std.mem.endsWith(u8, cur_cpp, "*") or std.mem.endsWith(u8, cur_cpp, "&")) {
                cur_cpp = std.mem.trimEnd(u8, cur_cpp[0 .. cur_cpp.len - 1], " \t");
            }
            if (std.mem.endsWith(u8, cur_cpp, " const")) {
                cur_cpp = std.mem.trimEnd(u8, cur_cpp[0 .. cur_cpp.len - " const".len], " \t");
            }
            cur_cpp = Types.stripTypeQualifiers(cur_cpp);
            if (std.mem.startsWith(u8, cur_cpp, "::")) cur_cpp = std.mem.trimStart(u8, cur_cpp[2..], " \t");
            if (cur_cpp.len == before.len and std.mem.eql(u8, cur_cpp, before)) break;
        }
        if (cur_cpp.len == 0) return null;
        if (Types.mapPrimitiveType(cur_cpp) != null or Types.isVaListType(cur_cpp) or
            Types.isAnonymousRecordQualType(cur_cpp) or Types.isAnonymousEnumQualType(cur_cpp) or
            Types.isStlLiftedType(cur_cpp) or Types.isStlVectorType(cur_cpp) or
            Types.isAnyStlStringType(cur_cpp) or Types.isStlMapType(cur_cpp) or
            Types.isStlOptionalType(cur_cpp) or Types.isCheckedNumericType(cur_cpp) or
            Types.isStlPairType(cur_cpp) or Types.isStlTupleType(cur_cpp) or
            Types.isStdArrayType(cur_cpp) or Types.isSpanType(cur_cpp) or
            Types.isStringViewType(cur_cpp) or Types.isStlWStringViewType(cur_cpp) or
            Types.isStdMt19937Type(cur_cpp))
        {
            return null;
        }
        const bare = Types.bareNameAfterColons(cur_cpp);
        if (self.record_nodes_by_name.contains(cur_cpp) or
            self.record_nodes_by_name.contains(bare) or
            self.vtable_interfaces.contains(cur_cpp) or
            self.vtable_interfaces.contains(bare))
        {
            return null;
        }
        // Only fall back to bare `user_type_alias_targets` lookup when `cur_cpp` is
        // itself unqualified, so a namespace-qualified external type (`ext::ExtType`)
        // never collides with an unrelated local/nested alias (`struct S { using ExtType = ...; }`).
        const alias_opt = self.user_type_alias_targets.get(cur_cpp) orelse
            (if (std.mem.find(u8, cur_cpp, "::") == null) self.user_type_alias_targets.get(bare) else null);
        if (alias_opt) |alias_target| {
            // Follow user-defined type aliases (`using TopPair = ExtTemplate<...>;`,
            // `using extns::NodeHeap = ExtHeap<NodePair>;`) so constructors/methods
            // called through the alias synthesize on the real underlying external type.
            const peeled_next = Types.stripTypeQualifiers(Types.stripFixedArrayDims(alias_target));
            if (peeled_next.len > 0 and !std.mem.eql(u8, peeled_next, cur_cpp) and !std.mem.eql(u8, peeled_next, bare)) {
                return try resolveExternalRecordKeyDepth(self, alias_target, "", depth + 1);
            }
        }
        if (std.mem.find(u8, cur_cpp, "::") == null and self.user_type_names.contains(cur_cpp)) {
            if (dqt_trim.len > 0) {
                const peeled_next = Types.stripTypeQualifiers(Types.stripFixedArrayDims(dqt_trim));
                if (peeled_next.len > 0 and !std.mem.eql(u8, peeled_next, cur_cpp)) {
                    return try resolveExternalRecordKeyDepth(self, dqt_trim, "", depth + 1);
                }
            }
            return null;
        }
        // Check if this typedef resolves to an external template or underlying struct.
        const sym_opt = self.ext_sym_by_qual.get(cur_cpp) orelse self.ext_sym_by_name.get(bare);
        const cur_emit = try canonicalizeExternalEmitPath(self, cur_cpp, sym_opt);
        if (sym_opt) |sym| {
            if (sym.kind == .enum_decl or sym.kind == .enum_const or sym.kind == .function or sym.kind == .variable) {
                return null;
            }
            if (sym.kind == .typedef) {
                const raw_t = if (sym.qual_type.len > 0) sym.qual_type else sym.desugared_qual_type;
                const next_clean = Types.stripTypeQualifiers(raw_t);
                const next_dclean = Types.stripTypeQualifiers(sym.desugared_qual_type);
                if (Types.isAnonymousEnumQualType(next_clean) or
                    Types.isAnonymousEnumQualType(next_dclean) or
                    std.mem.startsWith(u8, std.mem.trimStart(u8, raw_t, " \t"), "enum ") or
                    std.mem.startsWith(u8, std.mem.trimStart(u8, sym.desugared_qual_type, " \t"), "enum "))
                {
                    return null;
                }
                if (next_clean.len > 0 and !std.mem.eql(u8, next_clean, cur_cpp) and
                    !std.mem.eql(u8, next_clean, bare) and
                    !Types.isAnonymousRecordQualType(next_clean))
                {
                    // If the typedef resolves directly to a primitive or lifted STL type,
                    // bail BEFORE upgrading `cur_emit` from typedef to `.value_type`!
                    var peek_t = next_clean;
                    while (peek_t.len > 0 and (std.mem.endsWith(u8, peek_t, "*") or std.mem.endsWith(u8, peek_t, "&"))) {
                        peek_t = Types.stripTypeQualifiers(std.mem.trimEnd(u8, peek_t[0 .. peek_t.len - 1], " \t"));
                    }
                    if (Types.mapPrimitiveType(peek_t) != null or Types.isVaListType(peek_t) or Types.isStlLiftedType(peek_t)) {
                        return null;
                    }
                    try demandExternalType(self, cur_emit, cur_cpp, false);
                    // If typedef targets a class template (`WideStringView = StringViewTemplate<wchar_t>`),
                    // resolve onto that template!
                    if (std.mem.findScalar(u8, next_clean, '<') != null) {
                        return try resolveExternalRecordKeyDepth(self, next_clean, "", depth + 1);
                    }
                    cur_cpp = next_clean;
                    continue;
                }
            }
        }
        // Upgrade from `opaque {}` -> `extern struct { ... }`!
        try demandExternalType(self, cur_emit, cur_cpp, false);
        return cur_emit;
    }
    return null;
}

/// Computes the canonical Zig `emit_path` for an external C++ type name
/// (`"ns::Foo"` -> `"ns.Foo"`, bare `"NodeChild"` whose external symbol lives
/// in user namespace `tesseract` -> `"tesseract.NodeChild"`, etc.).
fn canonicalizeExternalEmitPath(
    self: *CppTranslator,
    cpp_name: []const u8,
    sym_opt: ?ClangAst.ExternalSymbol,
) ![]const u8 {
    _ = sym_opt;
    if (std.mem.startsWith(u8, cpp_name, "std::")) {
        return try Types.sanitizeCppTypeToIdent(self.arena, cpp_name);
    }
    const stripped = self.stripCurrentNamespace(cpp_name);
    if (std.mem.find(u8, stripped, "::") != null) {
        return try std.mem.replaceOwned(u8, self.arena, stripped, "::", ".");
    }
    return stripped;
}

/// Records a demanded field, method, or constructor on external record/template
/// `record_key`, returning the effective Zig member name.
///
/// For `.method` and `.ctor` members called with differing arities across call
/// sites (`ExtOver::set(int)` vs `ExtOver::set(int, int)`), deterministically
/// disambiguates overloads by arity (`set`, `set_2`, `set_3`, ...) and returns
/// that exact Zig name so both the call site and the synthesized stub agree!
/// Ensures an external record/template `record_key` emits at least one field
/// (preferring its first indexed header field when available, else a 1-byte
/// `_zest_pad: u8` matching C++'s `sizeof >= 1` rule). Prevents Zig from treating
/// `&ext_val` inside `reinterpret_cast<T&>(ext_val)` as a zero-sized comptime pointer.
pub fn ensureExternalRecordNonEmpty(self: *CppTranslator, record_key: []const u8) !void {
    if (self.demanded_ext_members.get(record_key)) |list| {
        for (list.items) |m| {
            if (m.kind == .field) return;
        }
    }
    const leaf = if (std.mem.findScalarLast(u8, record_key, '.')) |dp|
        record_key[dp + 1 ..]
    else
        record_key;
    if (self.ext_sym_by_name.get(leaf)) |sym| {
        if (sym.fields.len > 0) {
            _ = try recordDemandedExtMember(self, record_key, .{
                .name = sym.fields[0].name,
                .kind = .field,
                .qual_type = sym.fields[0].qual_type,
                .desugared_qual_type = sym.fields[0].desugared_qual_type,
            });
            return;
        }
    }
    _ = try recordDemandedExtMember(self, record_key, .{
        .name = "_zest_pad",
        .kind = .field,
        .qual_type = "unsigned char",
    });
}

pub fn recordDemandedExtMember(
    self: *CppTranslator,
    record_key: []const u8,
    member: DemandedExtMember,
) ![]const u8 {
    if (record_key.len == 0 or member.name.len == 0 or !Types.isSimpleIdent(member.name)) return member.name;
    const gop = try self.demanded_ext_members.getOrPut(self.arena, record_key);
    if (!gop.found_existing) gop.value_ptr.* = .empty;
    const base = if (member.base_name.len > 0) member.base_name else member.name;

    if (member.kind == .field) {
        for (gop.value_ptr.items) |*existing| {
            if (std.mem.eql(u8, existing.name, member.name)) {
                if (existing.decl_id.len == 0 and member.decl_id.len > 0) {
                    existing.decl_id = member.decl_id;
                }
                return existing.name;
            }
        }
        try gop.value_ptr.append(self.arena, member);
        return member.name;
    }

    // Method or constructor: reuse existing overload with matching `(base, param_count)`,
    // otherwise allocate the next disambiguated name (`name`, `name_2`, `name_3`, ...).
    var overload_count: usize = 0;
    for (gop.value_ptr.items) |*existing| {
        const ex_base = if (existing.base_name.len > 0) existing.base_name else existing.name;
        if (existing.kind == member.kind and std.mem.eql(u8, ex_base, base)) {
            if (existing.param_count == member.param_count) {
                // C++ classes often overload `const T* op[](int) const` and
                // `T* op[](int)`. Zig coerces `*T` -> `*const T` implicitly
                // (not vice versa), so upgrade a const-pointer return type to
                // mutable whenever a non-const overload is also called!
                if ((Types.isConstPointee(existing.qual_type) or Types.isConstPointee(existing.desugared_qual_type)) and
                    (Types.isPointerType(member.qual_type) or Types.isPointerType(member.desugared_qual_type)) and
                    !Types.isConstPointee(member.qual_type) and !Types.isConstPointee(member.desugared_qual_type))
                {
                    existing.qual_type = member.qual_type;
                    existing.desugared_qual_type = member.desugared_qual_type;
                }
                if (!existing.template_ret_param_conflicted) {
                    if (existing.template_ret_param_idx != null and member.template_ret_param_idx == null) {
                        // Cross-instantiation disagreement (e.g. `ExtGrid<int>.size() -> int`
                        // matched `_P0`, then `ExtGrid<float>.size() -> int` did not):
                        // fall back to the concrete non-parameterized return type.
                        existing.template_ret_param_idx = null;
                        existing.template_ret_is_unsigned_of_param = false;
                        existing.template_ret_param_conflicted = true;
                    } else if (existing.template_ret_param_idx == null and member.template_ret_param_idx != null) {
                        if (existing.template_ret_seen_non_match) {
                            existing.template_ret_param_conflicted = true;
                        } else {
                            existing.template_ret_param_idx = member.template_ret_param_idx;
                            existing.template_ret_is_ptr = member.template_ret_is_ptr;
                            existing.template_ret_is_const = member.template_ret_is_const;
                            existing.template_ret_is_cstr = member.template_ret_is_cstr;
                            existing.template_ret_is_unsigned_of_param = member.template_ret_is_unsigned_of_param;
                        }
                    } else if (existing.template_ret_param_idx != null and member.template_ret_param_idx != null) {
                        if (existing.template_ret_param_idx.? != member.template_ret_param_idx.? or
                            existing.template_ret_is_ptr != member.template_ret_is_ptr)
                        {
                            existing.template_ret_param_idx = null;
                            existing.template_ret_is_unsigned_of_param = false;
                            existing.template_ret_param_conflicted = true;
                        } else {
                            if (!member.template_ret_is_const) existing.template_ret_is_const = false;
                            if (!member.template_ret_is_cstr) existing.template_ret_is_cstr = false;
                            if (member.template_ret_is_unsigned_of_param) existing.template_ret_is_unsigned_of_param = true;
                        }
                    } else {
                        existing.template_ret_seen_non_match = true;
                    }
                }
                return existing.name;
            }
            overload_count += 1;
        }
    }
    var chosen_name = member.name;
    if (overload_count > 0) {
        var suffix: usize = overload_count + 1;
        while (true) : (suffix += 1) {
            const cand = try self.arena.print("{s}_{d}", .{ base, suffix });
            var taken = false;
            for (gop.value_ptr.items) |existing| {
                if (std.mem.eql(u8, existing.name, cand)) {
                    taken = true;
                    break;
                }
            }
            if (!taken) {
                chosen_name = cand;
                break;
            }
        }
    } else {
        // Avoid colliding with an already-recorded field of the same name.
        for (gop.value_ptr.items) |existing| {
            if (std.mem.eql(u8, existing.name, chosen_name)) {
                chosen_name = try self.arena.print("{s}_fn", .{base});
                break;
            }
        }
    }
    var copy = member;
    copy.name = chosen_name;
    copy.base_name = base;
    if (copy.template_ret_param_idx == null) copy.template_ret_seen_non_match = true;
    try gop.value_ptr.append(self.arena, copy);
    return chosen_name;
}

const TemplateRetParamMatch = struct {
    param_idx: ?usize = null,
    is_ptr: bool = false,
    is_const: bool = false,
    is_cstr: bool = false,
    is_unsigned_of_param: bool = false,
};

/// Resolves a member `using` / `typedef` alias (e.g. `const CharT *`, `const Elem &`)
/// declared on external record/template `record_key` (or its bases, including
/// concrete template bases like `Derived : BaseTemplate<char>` with `using Elem = T;`)
/// into its underlying C++ type string (preserving `const`, `*`, `&` wrappers).
/// Used when Clang omits `desugaredQualType` on pointer-to-typedef call expressions.
fn resolveExtMemberTypedefQualType(
    self: *const CppTranslator,
    record_key: []const u8,
    raw_qt: []const u8,
    depth: usize,
) !?[]const u8 {
    if (depth > 4 or raw_qt.len == 0) return null;
    const leaf = if (std.mem.findScalarLast(u8, record_key, '.')) |dp|
        record_key[dp + 1 ..]
    else
        record_key;
    const sym = self.ext_sym_by_name.get(leaf) orelse return null;
    const bare_inner = Types.bareNameAfterColons(Types.stripTypeQualifiers(Types.stripPtrRefQuals(raw_qt)));
    if (bare_inner.len == 0 or std.mem.findScalar(u8, bare_inner, '<') != null) return null;
    for (sym.member_typedefs) |td| {
        if (std.mem.eql(u8, td.name, bare_inner)) {
            const target = if (td.desugared_qual_type.len > 0) td.desugared_qual_type else td.qual_type;
            if (target.len == 0 or std.mem.eql(u8, target, bare_inner)) return null;
            // Follow multi-hop member typedef chains within the same template
            // (e.g. `using CharType = T; using const_iterator = const CharType*;`).
            const chained = (try resolveExtMemberTypedefQualType(self, record_key, target, depth + 1)) orelse target;
            return try rewrapPtrRefQuals(self, raw_qt, chained);
        }
    }
    for (sym.base_names) |bname| {
        const clean_b = Types.stripTypeQualifiers(bname);
        if (Types.findMatchingOpenAngle(clean_b)) |lt| {
            const tpl_head = Types.bareNameAfterColons(std.mem.trim(u8, clean_b[0..lt], " \t"));
            const base_args = clean_b[lt + 1 .. clean_b.len - 1];
            if (try resolveExtMemberTypedefQualType(self, tpl_head, raw_qt, depth + 1)) |res| {
                // Substitute template parameter `T` from the template base with the
                // concrete base argument (e.g. `Derived : BaseTpl<char>` -> `T = char`).
                if (self.ext_sym_by_name.get(tpl_head)) |bsym| {
                    const res_inner = Types.stripTypeQualifiers(Types.stripPtrRefQuals(res));
                    for (bsym.template_params, 0..) |tp, pidx| {
                        if (tp.name.len > 0 and std.mem.eql(u8, res_inner, tp.name)) {
                            var ait = Types.splitTopLevelCommas(base_args);
                            var ai: usize = 0;
                            while (ait.next()) |ra| : (ai += 1) {
                                if (ai == pidx) {
                                    const conc = Types.stripTypeQualifiers(std.mem.trim(u8, ra, " \t"));
                                    if (conc.len > 0) return try rewrapPtrRefQuals(self, res, conc);
                                    break;
                                }
                            }
                        }
                    }
                }
                return res;
            }
        } else {
            const bare_b = Types.bareNameAfterColons(clean_b);
            if (try resolveExtMemberTypedefQualType(self, bare_b, raw_qt, depth + 1)) |res| return res;
        }
    }
    return null;
}

fn rewrapPtrRefQuals(self: *const CppTranslator, orig_qt: []const u8, inner_target: []const u8) ![]const u8 {
    const is_ptr = Types.isPointerType(orig_qt);
    const is_ref = Types.isReferenceType(orig_qt);
    const is_const = Types.isConstPointee(orig_qt);
    if (is_ptr) {
        return if (is_const)
            try self.arena.print("const {s} *", .{inner_target})
        else
            try self.arena.print("{s} *", .{inner_target});
    }
    if (is_ref) {
        return if (is_const)
            try self.arena.print("const {s} &", .{inner_target})
        else
            try self.arena.print("{s} &", .{inner_target});
    }
    return inner_target;
}

/// Matches a method's concrete return type (`ret_qt`/`ret_dqt`, e.g. `float *`,
/// `const signed char *`, or `std::make_unsigned_t<wchar_t>` = `unsigned int`)
/// against the concrete template arguments of its receiver (`recv_qt`/`recv_dqt`,
/// e.g. `ExtGrid2D<float>` or nested `ExtOuter<int>::Inner<float>`).
///
/// Finds the `<` matching the trailing `>` by walking backwards with angle depth
/// so nested template qualifiers (`Outer<A>::Inner<B>`) extract only the innermost
/// template argument list. Infers both exact `_P{k}` matches and matching-width
/// unsigned counterparts (`iN` -> `uN` => `@Int(.unsigned, @bitSizeOf(_P{k}))`),
/// and resolves member `using`/`typedef` aliases (`using MyChar = T;`) from the
/// external `ClassTemplateDecl` when Clang omits `desugaredQualType` on pointers.
pub fn inferTemplateReturnParam(
    self: *const CppTranslator,
    record_key: []const u8,
    recv_qt: []const u8,
    recv_dqt: []const u8,
    ret_qt: []const u8,
    ret_dqt: []const u8,
) !TemplateRetParamMatch {
    const src = blk_src: {
        if (std.mem.findScalar(u8, recv_dqt, '<') != null) break :blk_src recv_dqt;
        if (std.mem.findScalar(u8, recv_qt, '<') != null) break :blk_src recv_qt;
        // Follow user/external typedef aliases (e.g. `NodeHeap*` -> `ExtHeap<NodePair>`)
        // so calls through an alias still infer `_P{idx}` instead of conflicting!
        const peeled = Types.stripTypeQualifiers(Types.stripPtrRefQuals(Types.stripFixedArrayDims(recv_qt)));
        const bare_p = Types.bareNameAfterColons(peeled);
        if (self.user_type_alias_targets.get(peeled) orelse self.user_type_alias_targets.get(bare_p)) |ut| {
            if (std.mem.findScalar(u8, ut, '<') != null) break :blk_src ut;
        }
        if (self.ext_sym_by_qual.get(peeled) orelse self.ext_sym_by_name.get(bare_p)) |es| {
            if (es.kind == .typedef) {
                if (std.mem.findScalar(u8, es.desugared_qual_type, '<') != null) break :blk_src es.desugared_qual_type;
                if (std.mem.findScalar(u8, es.qual_type, '<') != null) break :blk_src es.qual_type;
            }
        }
        return .{};
    };
    var s = std.mem.trim(u8, src, " \t");
    while (s.len > 0) {
        const before = s;
        s = Types.stripTrailingPtrCvQuals(s);
        if (std.mem.endsWith(u8, s, "*") or std.mem.endsWith(u8, s, "&")) {
            s = std.mem.trimEnd(u8, s[0 .. s.len - 1], " \t");
        }
        s = Types.stripTypeQualifiers(s);
        if (s.len == before.len and std.mem.eql(u8, s, before)) break;
    }
    if (!std.mem.endsWith(u8, s, ">")) return .{};
    // Walk backwards from trailing `>` with angle-bracket depth so nested
    // templates like `Outer<int>::Inner<float>` match Inner's `<`, not Outer's.
    const lt = Types.findMatchingOpenAngle(s) orelse return .{};
    const args_inner = s[lt + 1 .. s.len - 1];

    var eff_ret = if (ret_dqt.len > 0) ret_dqt else ret_qt;
    if (eff_ret.len == 0 or std.mem.eql(u8, eff_ret, "void")) return .{};
    var ret_is_ptr = Types.isPointerType(eff_ret) or Types.isPointerType(ret_qt);
    var ret_is_const = Types.isConstPointee(eff_ret) or Types.isConstPointee(ret_qt);

    // When Clang omits `desugaredQualType` on a pointer-to-member-typedef return
    // (e.g. `const ElemType *` where `using ElemType = T;`, or multi-hop
    // `using CharType = T; using const_iterator = const CharType *;`), look up
    // in the external class template's indexed `member_typedefs`, preserving
    // pointer/const qualifiers introduced by the resolved typedef target!
    const leaf = if (std.mem.findScalarLast(u8, record_key, '.')) |dp|
        record_key[dp + 1 ..]
    else
        record_key;
    if (self.ext_sym_by_name.get(leaf)) |sym| {
        if (sym.is_class_template) {
            const td_cand = (try resolveExtMemberTypedefQualType(self, record_key, ret_qt, 0)) orelse
                (if (ret_dqt.len > 0 and !std.mem.eql(u8, ret_dqt, ret_qt))
                    try resolveExtMemberTypedefQualType(self, record_key, ret_dqt, 0)
                else
                    null);
            if (td_cand) |resolved_td| {
                const td_is_ptr = ret_is_ptr or Types.isPointerType(resolved_td);
                const td_is_const = ret_is_const or Types.isConstPointee(resolved_td);
                const td_inner = Types.stripTypeQualifiers(Types.stripPtrRefQuals(resolved_td));
                for (sym.template_params, 0..) |tp, pidx| {
                    if (tp.name.len > 0 and std.mem.eql(u8, td_inner, tp.name)) {
                        // Inspect concrete template arg `pidx` to determine whether
                        // `const _P{pidx} *` is a C-string (`char`/`wchar_t`).
                        var ait = Types.splitTopLevelCommas(args_inner);
                        var ai: usize = 0;
                        var conc_arg: []const u8 = "";
                        while (ait.next()) |ra| : (ai += 1) {
                            if (ai == pidx) {
                                conc_arg = Types.stripTypeQualifiers(std.mem.trim(u8, ra, " \t"));
                                break;
                            }
                        }
                        const conc_is_char = std.mem.eql(u8, conc_arg, "char") or std.mem.eql(u8, conc_arg, "wchar_t");
                        return .{
                            .param_idx = pidx,
                            .is_ptr = td_is_ptr,
                            .is_const = td_is_const,
                            .is_cstr = td_is_ptr and td_is_const and conc_is_char,
                        };
                    }
                }
                // Only fall back to the uninstantiated typedef text when Clang did
                // not actually desugar `ret_qt` (remember `ClangAst.getDesugaredQualType`
                // falls back to `qualType` when `desugaredQualType` is absent — never
                // clobber a genuinely desugared `unsigned int` with `std::make_unsigned<T>`!).
                if (ret_dqt.len == 0 or std.mem.eql(u8, ret_dqt, ret_qt)) {
                    eff_ret = resolved_td;
                    ret_is_ptr = td_is_ptr;
                    ret_is_const = td_is_const;
                }
            }
        }
    }

    const ret_is_cstr = ret_is_ptr and ret_is_const and
        (Types.isConstCharPtrType(eff_ret) or Types.isConstWCharPtrType(eff_ret));
    var ret_inner = Types.stripTypeQualifiers(Types.stripPtrRefQuals(eff_ret));
    if (std.mem.findScalar(u8, ret_inner, '<') == null) {
        const bare_ri = Types.bareNameAfterColons(ret_inner);
        if (self.user_type_alias_targets.get(ret_inner) orelse self.user_type_alias_targets.get(bare_ri)) |ut| {
            ret_inner = Types.stripTypeQualifiers(Types.stripPtrRefQuals(ut));
        }
    }
    const ret_prim = Types.mapPrimitiveType(ret_inner);
    const ret_norm = try stripNsPrefixesForTemplateMatch(self.arena, ret_inner);

    var it = Types.splitTopLevelCommas(args_inner);
    var idx: usize = 0;
    while (it.next()) |raw_arg| : (idx += 1) {
        var arg_clean = Types.stripTypeQualifiers(std.mem.trim(u8, raw_arg, " \t"));
        if (arg_clean.len == 0) continue;
        if (std.mem.findScalar(u8, arg_clean, '<') == null) {
            const bare_ac = Types.bareNameAfterColons(arg_clean);
            if (self.user_type_alias_targets.get(arg_clean) orelse self.user_type_alias_targets.get(bare_ac)) |ut| {
                arg_clean = Types.stripTypeQualifiers(Types.stripPtrRefQuals(ut));
            }
        }
        const arg_prim = Types.mapPrimitiveType(arg_clean);
        const arg_norm = try stripNsPrefixesForTemplateMatch(self.arena, arg_clean);
        const matched = std.mem.eql(u8, arg_clean, ret_inner) or
            std.mem.eql(u8, arg_norm, ret_norm) or
            (ret_prim != null and arg_prim != null and std.mem.eql(u8, ret_prim.?, arg_prim.?));
        if (matched) {
            return .{
                .param_idx = idx,
                .is_ptr = ret_is_ptr,
                .is_const = ret_is_const,
                .is_cstr = ret_is_cstr,
            };
        }
        if (!ret_is_ptr and ret_prim != null and arg_prim != null) {
            const is_same_width_unsigned =
                (std.mem.eql(u8, arg_prim.?, "i8") and std.mem.eql(u8, ret_prim.?, "u8")) or
                (std.mem.eql(u8, arg_prim.?, "i16") and std.mem.eql(u8, ret_prim.?, "u16")) or
                (std.mem.eql(u8, arg_prim.?, "i32") and std.mem.eql(u8, ret_prim.?, "u32")) or
                (std.mem.eql(u8, arg_prim.?, "i64") and std.mem.eql(u8, ret_prim.?, "u64"));
            if (is_same_width_unsigned) {
                return .{
                    .param_idx = idx,
                    .is_ptr = false,
                    .is_const = false,
                    .is_cstr = false,
                    .is_unsigned_of_param = true,
                };
            }
        }
    }
    return .{};
}

/// Strips C++ namespace qualifiers (`ns::`, `a::b::`) and `class `/`struct `
/// elaborators across an entire type spelling (including nested template args)
/// so `ns::Pair<double, ns::Node>` matches `Pair<double, Node>` when inferring
/// whether an external template method returns `_P{idx}`.
fn stripNsPrefixesForTemplateMatch(arena: std.mem.Allocator, s: []const u8) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        // Skip `class ` / `struct ` / `typename ` elaborators at token boundaries.
        const at_boundary = i == 0 or !(std.ascii.isAlphanumeric(s[i - 1]) or s[i - 1] == '_');
        if (at_boundary) {
            if (std.mem.startsWith(u8, s[i..], "class ")) {
                i += "class ".len;
                continue;
            }
            if (std.mem.startsWith(u8, s[i..], "struct ")) {
                i += "struct ".len;
                continue;
            }
            if (std.mem.startsWith(u8, s[i..], "typename ")) {
                i += "typename ".len;
                continue;
            }
        }
        // Skip any identifier immediately followed by `::` (namespace/scope prefix).
        if (std.ascii.isAlphabetic(s[i]) or s[i] == '_') {
            var j = i + 1;
            while (j < s.len and (std.ascii.isAlphanumeric(s[j]) or s[j] == '_')) : (j += 1) {}
            if (j + 1 < s.len and s[j] == ':' and s[j + 1] == ':') {
                i = j + 2;
                continue;
            }
            try buf.appendSlice(arena, s[i..j]);
            i = j;
            continue;
        }
        if (s[i] == ' ' or s[i] == '\t') {
            i += 1;
            continue;
        }
        try buf.append(arena, s[i]);
        i += 1;
    }
    return try buf.toOwnedSlice(arena);
}

/// Looks up the real `FieldDecl` qualType for `field_name` on external symbol
/// `record_key` (walking `base_names` up to depth 4 for inherited fields).
pub fn findExternalFieldQualType(
    self: *const CppTranslator,
    record_key: []const u8,
    field_name: []const u8,
    depth: usize,
) ?ClangAst.ExternalField {
    if (depth > 4) return null;
    const dot_to_colon_bare = if (std.mem.findScalarLast(u8, record_key, '.')) |dp|
        record_key[dp + 1 ..]
    else
        record_key;
    const sym = self.ext_sym_by_name.get(dot_to_colon_bare) orelse return null;
    for (sym.fields) |f| {
        if (std.mem.eql(u8, f.name, field_name)) return f;
    }
    for (sym.base_names) |bname| {
        const clean_b = Types.stripTypeQualifiers(bname);
        const base_no_tpl = if (Types.findMatchingOpenAngle(clean_b)) |lt|
            std.mem.trim(u8, clean_b[0..lt], " \t")
        else
            clean_b;
        const bare_b = Types.bareNameAfterColons(base_no_tpl);
        if (findExternalFieldQualType(self, bare_b, field_name, depth + 1)) |bf| return bf;
    }
    return null;
}

const ExtRecordBodyResult = struct {
    is_ext_compat: bool = true,
    field_count: usize = 0,
};

/// Substitutes integral non-type template parameter identifiers (`m`, `n`, `N`)
/// in a C++ fixed-array bracket expression (`m * n`, `N`) with their Zig `_P{idx}`
/// names, returning `null` if any identifier token is unknown or expression is empty.
fn substituteTemplateArrayDimExpr(
    arena: std.mem.Allocator,
    dim_expr: []const u8,
    template_params: []const ClangAst.ExternalTemplateParam,
) !?[]const u8 {
    const s = std.mem.trim(u8, dim_expr, " \t");
    if (s.len == 0) return null;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    var saw_any = false;
    while (i < s.len) {
        const ch = s[i];
        if (std.ascii.isAlphabetic(ch) or ch == '_') {
            const start = i;
            i += 1;
            while (i < s.len and (std.ascii.isAlphanumeric(s[i]) or s[i] == '_')) : (i += 1) {}
            const tok = s[start..i];
            var found_idx: ?usize = null;
            for (template_params, 0..) |tp, pidx| {
                if (tp.is_non_type and tp.is_integral and tp.name.len > 0 and std.mem.eql(u8, tp.name, tok)) {
                    found_idx = pidx;
                    break;
                }
            }
            const idx = found_idx orelse return null;
            try out.appendSlice(arena, try arena.print("_P{d}", .{idx}));
            saw_any = true;
        } else if (std.ascii.isDigit(ch) or ch == ' ' or ch == '\t' or
            ch == '+' or ch == '-' or ch == '*' or ch == '/' or ch == '(' or ch == ')')
        {
            try out.append(arena, ch);
            i += 1;
        } else {
            return null;
        }
    }
    if (!saw_any) return null;
    return try out.toOwnedSlice(arena);
}

/// Renders all demanded fields, `const Self = @This();`, constructors (`init`),
/// and methods for external record/template `record_key` into `out_buf`.
/// Returns `{ .is_ext_compat, .field_count }` so callers choose `extern struct` /
/// `extern union` vs plain `struct` / `union` and never emit illegal 0-field unions.
fn renderExtRecordBody(
    self: *CppTranslator,
    record_key: []const u8,
    is_template: bool,
    out_buf: *std.ArrayList(u8),
    indent_depth: usize,
    skip_names: ?*const std.StringHashMapUnmanaged(void),
) !ExtRecordBodyResult {
    const list_opt = self.demanded_ext_members.get(record_key) orelse blk: {
        if (std.mem.findScalarLast(u8, record_key, '.')) |dp| {
            break :blk self.demanded_ext_members.get(record_key[dp + 1 ..]);
        }
        break :blk null;
    };
    const members = if (list_opt) |l| l.items else return .{};
    if (members.len == 0) return .{};

    const dot_pos = std.mem.findScalarLast(u8, record_key, '.');
    const parent_ns_dot = if (dot_pos) |dp| record_key[0..dp] else "";
    const leaf = if (dot_pos) |dp| record_key[dp + 1 ..] else record_key;
    const ext_sym = self.ext_sym_by_name.get(leaf);

    var is_ext_compat = true;
    var emitted_field_count: usize = 0;
    var emitted_names: std.StringHashMapUnmanaged(void) = .empty;

    // 1. Emit demanded fields first (fields must precede decls cleanly).
    for (members) |m| {
        if (m.kind != .field) continue;
        if (skip_names) |sn| {
            if (sn.contains(m.name)) continue;
        }
        if (emitted_names.contains(m.name)) continue;
        try emitted_names.put(self.arena, m.name, {});
        emitted_field_count += 1;

        const field_is_indexed = m.decl_id.len > 0 and self.ext_indexed_field_ids.contains(m.decl_id);
        const field_is_nullable = m.decl_id.len > 0 and self.ext_nullable_field_ids.contains(m.decl_id);
        var field_zig_ty: []const u8 = "i32";
        const real_f = findExternalFieldQualType(self, record_key, m.name, 0);
        if (is_template and ext_sym != null and real_f != null) {
            const fqt = Types.stripTypeQualifiers(real_f.?.qual_type);
            var matched_tp = false;
            for (ext_sym.?.template_params, 0..) |tp, pidx| {
                if (tp.name.len > 0 and std.mem.eql(u8, fqt, tp.name)) {
                    field_zig_ty = try self.arena.print("_P{d}", .{pidx});
                    matched_tp = true;
                    break;
                }
            }
            // Fixed-array member on a class template (or inherited from a template base,
            // e.g. `T val[m * n]`): preserve concrete element types (`char name[32]`) and
            // concrete integer dimensions (`T data[8]`), and map dependent dimensions onto
            // integral non-type template parameters (`m * n` -> `_P1 * _P2`, `cn` -> `_P1`).
            if (!matched_tp and Types.isFixedArrayType(fqt)) {
                const elem_s = Types.stripTypeQualifiers(Types.stripFixedArrayDims(fqt));
                const elem_is_concrete = Types.mapPrimitiveType(elem_s) != null or
                    self.user_type_names.contains(elem_s) or
                    self.ext_sym_by_name.contains(elem_s) or
                    !Types.isSimpleIdent(elem_s);
                var elem_pidx: ?usize = null;
                var first_int_ntp: ?usize = null;
                for (ext_sym.?.template_params, 0..) |tp, pidx| {
                    if (!tp.is_non_type and elem_pidx == null) {
                        if (tp.name.len > 0 and std.mem.eql(u8, elem_s, tp.name)) {
                            elem_pidx = pidx;
                        }
                    } else if (tp.is_non_type and tp.is_integral and first_int_ntp == null) {
                        first_int_ntp = pidx;
                    }
                }
                if (elem_pidx == null and !elem_is_concrete) {
                    // Inherited template base may use a different type parameter name (`T` vs `_Tp`).
                    for (ext_sym.?.template_params, 0..) |tp, pidx| {
                        if (!tp.is_non_type) {
                            elem_pidx = pidx;
                            break;
                        }
                    }
                }
                if (elem_pidx) |ep| {
                    const lb = std.mem.findScalar(u8, fqt, '[');
                    const rb = if (lb) |l| std.mem.findScalarPos(u8, fqt, l + 1, ']') else null;
                    const dim_raw = if (lb != null and rb != null) std.mem.trim(u8, fqt[lb.? + 1 .. rb.?], " \t") else "";
                    const dim_is_concrete_int = dim_raw.len > 0 and blk_ci: {
                        for (dim_raw) |ch| {
                            if (!std.ascii.isDigit(ch)) break :blk_ci false;
                        }
                        break :blk_ci true;
                    };
                    if (dim_is_concrete_int) {
                        field_zig_ty = try self.arena.print("[{s}]_P{d}", .{ dim_raw, ep });
                    } else if (try substituteTemplateArrayDimExpr(self.arena, dim_raw, ext_sym.?.template_params)) |dim_sub| {
                        field_zig_ty = try self.arena.print("[{s}]_P{d}", .{ dim_sub, ep });
                    } else if (first_int_ntp) |lp| {
                        field_zig_ty = try self.arena.print("[_P{d}]_P{d}", .{ lp, ep });
                    } else {
                        field_zig_ty = try self.arena.print("[4]_P{d}", .{ep});
                    }
                    matched_tp = true;
                }
            }
            if (!matched_tp) {
                const raw_t = if (m.desugared_qual_type.len > 0 and !Types.isDependentOrAutoType(m.desugared_qual_type) and Types.shouldPreferDesugaredType(m.qual_type, m.desugared_qual_type))
                    m.desugared_qual_type
                else if (m.qual_type.len > 0 and !Types.isDependentOrAutoType(m.qual_type))
                    m.qual_type
                else
                    real_f.?.qual_type;
                field_zig_ty = try translateExtMemberType(self, raw_t, record_key, leaf, parent_ns_dot, field_is_indexed, field_is_nullable);
            }
        } else {
            const raw_t = if (real_f) |rf|
                (if (Types.shouldPreferDesugaredType(rf.qual_type, rf.desugared_qual_type)) rf.desugared_qual_type else rf.qual_type)
            else if (m.desugared_qual_type.len > 0 and Types.shouldPreferDesugaredType(m.qual_type, m.desugared_qual_type))
                m.desugared_qual_type
            else
                m.qual_type;
            if (raw_t.len > 0) {
                if (Types.findTopLevelFnPtrMarker(raw_t) != null) {
                    field_zig_ty = try Types.translateTypeFull(self, raw_t, false, false, true);
                } else {
                    field_zig_ty = try translateExtMemberType(self, raw_t, record_key, leaf, parent_ns_dot, field_is_indexed, field_is_nullable);
                }
            }
        }
        if (!Types.isExternCompatibleZigType(field_zig_ty) or
            (!std.mem.startsWith(u8, field_zig_ty, "*") and
                !std.mem.startsWith(u8, field_zig_ty, "?*") and
                !std.mem.startsWith(u8, field_zig_ty, "[*") and
                !std.mem.startsWith(u8, field_zig_ty, "?[*") and
                (std.mem.findScalar(u8, field_zig_ty, '.') != null or
                    self.user_type_names.contains(field_zig_ty))))
        {
            is_ext_compat = false;
        }
        for (0..indent_depth) |_| try out_buf.appendSlice(self.arena, "    ");
        try out_buf.appendSlice(self.arena, try self.arena.print("{s}: {s},\n", .{
            try Types.escapeZigIdent(self.arena, m.name),
            field_zig_ty,
        }));
    }

    // 2. Emit demanded constructors (`init` returning `@This()`, avoiding
    // nested `Self` shadowing/ambiguous reference in containers like `ExtStride.Index`)
    // and methods.
    for (members) |m| {
        if (m.kind == .field) continue;
        if (skip_names) |sn| {
            if (sn.contains(m.name)) continue;
        }
        if (emitted_names.contains(m.name)) continue;
        try emitted_names.put(self.arena, m.name, {});

        for (0..indent_depth) |_| try out_buf.appendSlice(self.arena, "    ");
        if (m.kind == .ctor) {
            try out_buf.appendSlice(self.arena, try self.arena.print("pub fn {s}(", .{try Types.escapeZigIdent(self.arena, m.name)}));
            for (0..m.param_count) |idx| {
                if (idx > 0) try out_buf.appendSlice(self.arena, ", ");
                try out_buf.appendSlice(self.arena, try self.arena.print("_a{d}: anytype", .{idx}));
            }
            try out_buf.appendSlice(self.arena, ") @This() {\n");
            for (0..m.param_count) |idx| {
                for (0..indent_depth + 1) |_| try out_buf.appendSlice(self.arena, "    ");
                try out_buf.appendSlice(self.arena, try self.arena.print("_ = _a{d};\n", .{idx}));
            }
            for (0..indent_depth + 1) |_| try out_buf.appendSlice(self.arena, "    ");
            self.uses_default_init = true;
            try out_buf.appendSlice(self.arena, "if (@inComptime()) return zestDefaultInit(@This());\n");
            for (0..indent_depth + 1) |_| try out_buf.appendSlice(self.arena, "    ");
            try out_buf.appendSlice(self.arena, "@panic(\"external C++ constructor\");\n");
            for (0..indent_depth) |_| try out_buf.appendSlice(self.arena, "    ");
            try out_buf.appendSlice(self.arena, "}\n");
        } else {
            // Inside an external class template (`ExtSpan(comptime _P0: anytype)`),
            // map inferred template-parameter returns onto `_P{idx}`,
            // `@Int(.unsigned, @bitSizeOf(_P{idx}))`, or pointer-to-`_P{idx}`, and
            // handle standard C++ container `value_type` aliases cleanly.
            var ret_ty: []const u8 = "void";
            var resolved_tpl_ret = false;
            if (is_template) {
                if (m.template_ret_param_idx) |pidx| {
                    if (m.template_ret_is_ptr) {
                        if (m.template_ret_is_cstr) {
                            ret_ty = try self.arena.print("?[*:0]const _P{d}", .{pidx});
                        } else if (m.template_ret_is_const) {
                            ret_ty = try self.arena.print("?*const _P{d}", .{pidx});
                        } else {
                            ret_ty = try self.arena.print("?*_P{d}", .{pidx});
                        }
                    } else if (m.template_ret_is_unsigned_of_param) {
                        ret_ty = try self.arena.print("@Int(.unsigned, @bitSizeOf(_P{d}))", .{pidx});
                    } else {
                        ret_ty = try self.arena.print("_P{d}", .{pidx});
                    }
                    resolved_tpl_ret = true;
                }
            }
            if (!resolved_tpl_ret and is_template and !m.template_ret_param_conflicted) {
                const bare_m_ret = Types.bareNameAfterColons(Types.stripPtrRefQuals(m.qual_type));
                const is_val_type = std.mem.findScalar(u8, bare_m_ret, '<') == null and std.mem.eql(u8, bare_m_ret, "value_type");
                if (is_val_type) {
                    if (Types.isPointerType(m.qual_type)) {
                        if (Types.isConstPointee(m.qual_type) and
                            (Types.isConstCharPtrType(m.desugared_qual_type) or Types.isConstWCharPtrType(m.desugared_qual_type)))
                        {
                            ret_ty = "?[*:0]const _P0";
                        } else {
                            ret_ty = if (Types.isConstPointee(m.qual_type)) "?*const _P0" else "?*_P0";
                        }
                        resolved_tpl_ret = true;
                    } else {
                        ret_ty = "_P0";
                        resolved_tpl_ret = true;
                    }
                }
            }
            // `std::bitset<N>::operator[]` non-const overload returns proxy `bitset::reference`
            // (`__bit_reference`) which implicitly converts to `bool` in C++.
            if (!resolved_tpl_ret and
                (std.mem.find(u8, m.qual_type, "bitset<") != null or
                    std.mem.find(u8, m.desugared_qual_type, "bitset<") != null or
                    std.mem.find(u8, m.desugared_qual_type, "__bit_reference<") != null) and
                (std.mem.endsWith(u8, Types.stripTypeQualifiers(m.qual_type), "::reference") or
                    std.mem.find(u8, m.desugared_qual_type, "__bit_reference<") != null))
            {
                ret_ty = "bool";
                resolved_tpl_ret = true;
            }
            // Stream shift operators (`std::ostringstream::operator<<` /
            // `std::istringstream::operator>>`) return `basic_ostream&` /
            // `basic_istream&` in C++; return `*@This()` so chained `oss << a << b`
            // stays on the concrete derived stream type without needing base stubs!
            const is_stream_chain_op = m.returns_ref and
                (std.mem.eql(u8, m.name, "shl") or std.mem.eql(u8, m.name, "shr")) and
                (std.mem.find(u8, m.qual_type, "ostream") != null or
                    std.mem.find(u8, m.desugared_qual_type, "ostream") != null or
                    std.mem.find(u8, m.qual_type, "istream") != null or
                    std.mem.find(u8, m.desugared_qual_type, "istream") != null);
            if (is_stream_chain_op) {
                ret_ty = "*@This()";
                resolved_tpl_ret = true;
            }
            // Prefix `++it` / `--it` on external iterator types return a reference
            // to the iterator itself (`*@This()`), avoiding unresolved nested
            // `iterator` / `const_iterator` member typedefs.
            if (!resolved_tpl_ret and m.returns_ref and
                (std.mem.eql(u8, m.name, "inc") or std.mem.eql(u8, m.name, "dec")) and
                (Types.isStlIterType(m.qual_type) or Types.isStlIterType(m.desugared_qual_type)))
            {
                ret_ty = "*@This()";
                resolved_tpl_ret = true;
            }
            if (!resolved_tpl_ret) {
                const resolved_td = if (!is_template and (m.desugared_qual_type.len == 0 or std.mem.eql(u8, m.desugared_qual_type, m.qual_type)))
                    try resolveExtMemberTypedefQualType(self, record_key, m.qual_type, 0)
                else
                    null;
                const eff_dqt = resolved_td orelse m.desugared_qual_type;
                var raw_ret = if (eff_dqt.len > 0 and
                    shouldPreferDesugaredReturnType(self, m.qual_type, eff_dqt))
                    eff_dqt
                else
                    m.qual_type;
                // When a method was demanded from an uninstantiated template body
                // (`<dependent type>`), recover its concrete return type from the
                // indexed skipped-header method signature (e.g. `int extHelper(int)` -> `i32`).
                if ((raw_ret.len == 0 or Types.isDependentOrAutoType(raw_ret)) and ext_sym != null) {
                    const lookup_m = if (m.base_name.len > 0) m.base_name else m.name;
                    for (ext_sym.?.methods) |em| {
                        if (std.mem.eql(u8, em.name, lookup_m) and em.qual_type.len > 0) {
                            const cand_r = Types.extractReturnType(em.qual_type);
                            const cand_inner = Types.stripTypeQualifiers(Types.stripPtrRefQuals(cand_r));
                            var mentions_tp = std.mem.findScalar(u8, cand_r, '<') != null;
                            if (!mentions_tp) {
                                for (ext_sym.?.template_params) |tp| {
                                    if (tp.name.len > 0 and std.mem.eql(u8, cand_inner, tp.name)) {
                                        mentions_tp = true;
                                        break;
                                    }
                                }
                            }
                            if (cand_r.len > 0 and !Types.isDependentOrAutoType(cand_r) and !mentions_tp) {
                                raw_ret = cand_r;
                                break;
                            }
                        }
                    }
                }
                ret_ty = if (raw_ret.len > 0 and !std.mem.eql(u8, raw_ret, "void"))
                    try translateExtMemberType(self, raw_ret, record_key, leaf, parent_ns_dot, false, false)
                else
                    "void";
            }
            // Qualify return types referencing an enclosing namespace's type/template
            // (e.g. `AssertionResult` inside `testing.internal.MatcherWrap` or
            // `FixedBuf(MyCtx)` inside `extg.FixedBuf`) so top-level aliases
            // `pub const FixedBuf = extg.FixedBuf;` never trigger `ambiguous reference`!
            if (parent_ns_dot.len > 0) {
                ret_ty = try qualifyAmbiguousTypeInNs(self, ret_ty, parent_ns_dot);
            }
            if (m.returns_ref and !std.mem.eql(u8, ret_ty, "void") and !std.mem.startsWith(u8, ret_ty, "*")) {
                ret_ty = try self.arena.print("*{s}", .{ret_ty});
            }
            try out_buf.appendSlice(self.arena, try self.arena.print("pub fn {s}(self: anytype", .{try Types.escapeZigIdent(self.arena, m.name)}));
            for (0..m.param_count) |idx| {
                try out_buf.appendSlice(self.arena, try self.arena.print(", _a{d}: anytype", .{idx}));
            }
            try out_buf.appendSlice(self.arena, try self.arena.print(") {s} {{\n", .{ret_ty}));
            for (0..indent_depth + 1) |_| try out_buf.appendSlice(self.arena, "    ");
            try out_buf.appendSlice(self.arena, "_ = self;\n");
            for (0..m.param_count) |idx| {
                for (0..indent_depth + 1) |_| try out_buf.appendSlice(self.arena, "    ");
                try out_buf.appendSlice(self.arena, try self.arena.print("_ = _a{d};\n", .{idx}));
            }
            if (!std.mem.eql(u8, ret_ty, "void")) {
                self.uses_default_init = true;
                for (0..indent_depth + 1) |_| try out_buf.appendSlice(self.arena, "    ");
                try out_buf.appendSlice(self.arena, try self.arena.print("if (@inComptime()) return zestDefaultInit({s});\n", .{ret_ty}));
            }
            for (0..indent_depth + 1) |_| try out_buf.appendSlice(self.arena, "    ");
            try out_buf.appendSlice(self.arena, "@panic(\"external C++ method\");\n");
            for (0..indent_depth) |_| try out_buf.appendSlice(self.arena, "    ");
            try out_buf.appendSlice(self.arena, "}\n");
        }
    }
    return .{ .is_ext_compat = is_ext_compat, .field_count = emitted_field_count };
}

/// Translates a field or return type inside external container `record_key`,
/// disambiguating self-references (`Mat` inside `cv.Mat` -> `@This()`),
/// nested member types (`Type` inside `CFX_XMLNode` -> `@This().Type`), and
/// sibling namespace types (`MatSize` inside `cv.Mat` -> `cv.MatSize`) BEFORE
/// demanding a colliding root-scope declaration, and keeping `behind_ptr = false`
/// so by-value embedded fields (`J_COLOR_SPACE`, `FT_Outline_`) upgrade to sized structs!
fn translateExtMemberType(
    self: *CppTranslator,
    raw_t: []const u8,
    record_key: []const u8,
    leaf: []const u8,
    parent_ns_dot: []const u8,
    is_indexed: bool,
    is_nullable: bool,
) ![]const u8 {
    const clean_t = Types.stripTypeQualifiers(raw_t);
    if (!Types.isPointerType(raw_t) and !Types.isReferenceType(raw_t) and !Types.isFixedArrayType(raw_t)) {
        const bare_t = Types.bareNameAfterColons(clean_t);
        if (bare_t.len > 0 and Types.isSimpleIdent(bare_t)) {
            if (std.mem.eql(u8, bare_t, leaf) and std.mem.findScalar(u8, clean_t, '<') == null) {
                return "@This()";
            }
            const nested_key = try self.arena.print("{s}.{s}", .{ record_key, bare_t });
            if (self.demanded_ext_index.contains(nested_key)) {
                return try self.arena.print("@This().{s}", .{try Types.escapeZigIdent(self.arena, bare_t)});
            }
            if (parent_ns_dot.len > 0) {
                const sib_key = try self.arena.print("{s}.{s}", .{ parent_ns_dot, bare_t });
                if (self.demanded_ext_index.contains(sib_key)) {
                    return sib_key;
                }
            }
        }
    }
    return try Types.translateTypeInternal(self, raw_t, is_indexed, is_nullable, false, false);
}

/// Appends `self.out` to `dst`, splicing any demand-driven external members
/// belonging to top-level user namespaces right before each namespace's
/// closing `};` in a single linear forward pass (zero O(N^2) shifting).
pub fn appendBodyWithNsInjections(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
    if (self.ns_inject_snippets.count() == 0 or self.ns_inject_points.items.len == 0) {
        try dst.appendSlice(self.arena, self.out.items);
        return;
    }
    var last_pos: usize = 0;
    for (self.ns_inject_points.items) |pt| {
        if (pt.offset < last_pos or pt.offset > self.out.items.len) continue;
        try dst.appendSlice(self.arena, self.out.items[last_pos..pt.offset]);
        if (self.ns_inject_snippets.get(pt.ns_name)) |snippets| {
            for (snippets.items) |snip| {
                var lines = std.mem.splitScalar(u8, snip, '\n');
                while (lines.next()) |ln| {
                    if (ln.len == 0) continue;
                    try dst.appendSlice(self.arena, "    ");
                    try dst.appendSlice(self.arena, ln);
                    try dst.append(self.arena, '\n');
                }
            }
        }
        last_pos = pt.offset;
    }
    if (last_pos < self.out.items.len) {
        try dst.appendSlice(self.arena, self.out.items[last_pos..]);
    }
}

/// Pass 1 pre-scan collecting file-scope root identifiers of external types,
/// constants, functions, and namespaces referenced by user declarations BEFORE
/// `resolveShadowingInDeclList` runs. Prevents Zig parameter/local shadowing
/// errors against demand-emitted file-scope declarations (e.g. `model: ?*const model`
/// colliding with `pub const model = opaque {};`).
pub fn prescanDemandedExternalRoots(self: *CppTranslator, decls: []const std.json.Value) !void {
    for (decls) |decl| {
        try prescanNodeExternalRoots(self, decl, 0);
    }
}

fn prescanNodeExternalRoots(self: *CppTranslator, node: std.json.Value, depth: usize) anyerror!void {
    if (depth > 48) return;
    const kind = ClangAst.getKind(node);
    if (kind.len == 0) return;

    // Inspect `type.qualType` on decls and casts for external type root names.
    const qt = ClangAst.getQualType(node);
    if (qt.len > 0) {
        try prescanQualTypeRoot(self, qt);
    }

    // Inspect concrete base classes on `CXXRecordDecl`.
    if (std.mem.eql(u8, kind, "CXXRecordDecl")) {
        for (ClangAst.getBases(node)) |b| {
            const bqt = ClangAst.getQualType(b);
            if (bqt.len > 0) try prescanQualTypeRoot(self, bqt);
        }
    }

    // Inspect `DeclRefExpr` targeting external symbols (skipped-header
    // functions, enum constants, or indexed external globals — NEVER local
    // `VarDecl`s or `ParmVarDecl`s whose IDs are not in `user_decl_ids`).
    if (std.mem.eql(u8, kind, "DeclRefExpr")) {
        if (ClangAst.getRefDecl(node)) |rd| {
            const rid = ClangAst.getId(rd);
            const rkind = ClangAst.getKind(rd);
            const is_external_kind = std.mem.eql(u8, rkind, "FunctionDecl") or
                std.mem.eql(u8, rkind, "EnumConstantDecl") or
                (std.mem.eql(u8, rkind, "VarDecl") and self.ext_sym_by_id.contains(rid));
            if (is_external_kind and rid.len > 0 and !self.user_decl_ids.contains(rid)) {
                if (ClangAst.getStr(rd, "name")) |rname| {
                    if (rname.len > 0 and Types.isSimpleIdent(rname) and
                        !std.mem.startsWith(u8, rname, "operator") and
                        !self.top_level_global_names.contains(rname))
                    {
                        if (self.ext_sym_by_id.get(rid)) |es| {
                            if (es.ns_prefix.len > 0) {
                                const sep = std.mem.find(u8, es.ns_prefix, "::") orelse es.ns_prefix.len;
                                const root_ns = es.ns_prefix[0..sep];
                                if (root_ns.len > 0 and !self.user_ns_names.contains(root_ns)) {
                                    try self.external_import_names.put(self.arena, root_ns, {});
                                }
                            } else {
                                try self.external_import_names.put(self.arena, rname, {});
                            }
                        } else {
                            try self.external_import_names.put(self.arena, rname, {});
                        }
                    }
                }
            }
        }
    }

    for (ClangAst.getInner(node)) |child| {
        try prescanNodeExternalRoots(self, child, depth + 1);
    }
}

fn prescanQualTypeRoot(self: *CppTranslator, raw_qt: []const u8) !void {
    // Peel pointers, refs, const, array dims, and `struct`/`class`/`enum`.
    var s = std.mem.trim(u8, raw_qt, " \t");
    if (s.len == 0) return;
    // Skip function types (their params are scanned on individual `ParmVarDecl` nodes).
    if (std.mem.findScalar(u8, s, '(') != null) return;
    if (std.mem.find(u8, s, "std::") != null) return;
    while (s.len > 0) {
        if (std.mem.endsWith(u8, s, "*") or std.mem.endsWith(u8, s, "&")) {
            s = std.mem.trimEnd(u8, s[0 .. s.len - 1], " \t");
            continue;
        }
        if (std.mem.endsWith(u8, s, " const")) {
            s = std.mem.trimEnd(u8, s[0 .. s.len - " const".len], " \t");
            continue;
        }
        if (std.mem.endsWith(u8, s, "]")) {
            if (std.mem.findScalarLast(u8, s, '[')) |lb| {
                s = std.mem.trimEnd(u8, s[0..lb], " \t");
                continue;
            }
        }
        break;
    }
    s = Types.stripTypeQualifiers(s);
    if (s.len == 0) return;
    if (std.mem.findScalar(u8, s, '<')) |lt| {
        s = std.mem.trimEnd(u8, s[0..lt], " \t");
    }
    const root = if (std.mem.find(u8, s, "::")) |sep| s[0..sep] else s;
    if (root.len == 0 or !Types.isSimpleIdent(root)) return;
    if (Types.mapPrimitiveType(root) != null) return;
    if (Types.isVaListType(root) or Types.isSimdVectorTypedef(root)) return;
    if (self.user_type_names.contains(root) or self.top_level_global_names.contains(root)) return;
    // Reserve this external root name against parameter/local shadowing!
    if (self.ext_sym_by_name.contains(root) or std.mem.find(u8, raw_qt, "struct ") != null or
        std.mem.find(u8, raw_qt, "class ") != null or std.mem.find(u8, raw_qt, "enum ") != null)
    {
        try self.external_import_names.put(self.arena, root, {});
    }
}

/// Queues an external type (`emit_path` such as `"IplImage"`, `"uchar"`,
/// `"cv.Mat"`, `"CFX_Path.Point"`) for demand-driven emission. Upgrades an
/// earlier `.pointer_type` (`opaque {}`) entry to `.value_type` (`extern struct {}`)
/// in O(1) if the type is subsequently used by value or as a `base:` field.
pub fn demandExternalType(
    self: *CppTranslator,
    emit_path: []const u8,
    lookup_name: []const u8,
    behind_ptr: bool,
) !void {
    if (emit_path.len == 0) return;
    if (Types.isZigReservedOrBuiltinTypeName(emit_path)) return;
    const root_seg = emit_path[0 .. std.mem.findScalar(u8, emit_path, '.') orelse emit_path.len];
    if (std.mem.eql(u8, root_seg, self.std_alias) or
        std.mem.eql(u8, root_seg, "Self") or
        std.mem.eql(u8, root_seg, "CheckedNumeric") or
        std.mem.eql(u8, root_seg, "ZestPair") or
        std.mem.eql(u8, root_seg, "zest_str") or
        std.mem.eql(u8, root_seg, "zest_wstr") or
        std.mem.eql(u8, root_seg, "zest_map") or
        std.mem.eql(u8, root_seg, "zest_gmock"))
    {
        return;
    }
    // If `emit_path` is a bare type already defined at file scope or inside
    // an enclosing user container, do not synthesize a duplicate external.
    if (std.mem.findScalar(u8, emit_path, '.') == null) {
        if (self.known_template_param_names.contains(emit_path)) {
            return;
        }
        if (self.top_level_global_names.contains(emit_path) or
            self.user_type_names.contains(emit_path))
        {
            return;
        }
        // If this bare symbol is already declared inside a user namespace
        // (`user_ns_decl_names`), do NOT emit a colliding root-scope stub
        // that would trigger Zig `error: ambiguous reference`.
        var ns_it = self.user_ns_decl_names.valueIterator();
        while (ns_it.next()) |ns_set| {
            if (ns_set.contains(emit_path)) return;
        }
    } else {
        // If `emit_path` starts with a user record/struct name (e.g. `Self.Point`
        // or `Outer.Inner`), do not treat it as an external namespace.
        if (self.user_type_names.contains(root_seg) and !self.user_ns_names.contains(root_seg)) {
            return;
        }
    }
    // NOTE: Do NOT eagerly move bare external symbols into user namespaces!
    // File-scope `extern "c"` vars/fns and root-scope auto-externs reference
    // bare names (`ERRCODE`, `NetworkIO`, `StaticShape`), and in Zig file-scope
    // decls are already visible inside `pub const tesseract = struct { ... }`.
    // Duplicate avoidance against explicitly-qualified `<user_ns>.<name>` is
    // handled cleanly by `spliced_in_user_ns` in `emitAutoExterns`.
    const desired: ExternalDemandKind = if (behind_ptr) .pointer_type else .value_type;
    if (self.demanded_ext_index.get(emit_path)) |idx| {
        if (self.demanded_ext_list.items[idx].kind == .pointer_type and desired == .value_type) {
            self.demanded_ext_list.items[idx].kind = .value_type;
            self.demanded_ext_upgrade_count += 1;
        }
        return;
    }
    const idx = self.demanded_ext_list.items.len;
    try self.demanded_ext_index.put(self.arena, emit_path, idx);
    try self.demanded_ext_list.append(self.arena, .{
        .emit_path = emit_path,
        .lookup_name = lookup_name,
        .kind = desired,
    });
}

/// Queues an unscoped external `EnumConstantDecl` (`REG_ESPACE`, `CV_SHAPE_ELLIPSE`,
/// `MCSVM_CS`, `ABORT`, ...) with its exact Clang-evaluated integer value and
/// owner enum type (`enum_qt`, e.g. `ExtClip::ClipType`) so `: bool` enums emit `bool`.
pub fn demandExternalEnumConst(self: *CppTranslator, decl_id: []const u8, raw_name: []const u8, enum_qt: []const u8) !void {
    if (raw_name.len == 0 or !Types.isSimpleIdent(raw_name)) return;
    if (self.top_level_global_names.contains(raw_name)) return;
    if (self.demanded_ext_index.contains(raw_name)) return;

    const sym_opt = (if (decl_id.len > 0) self.ext_sym_by_id.get(decl_id) else null) orelse
        try lookupExternalSymbol(self, raw_name);
    const val_s: ?[]const u8 = if (sym_opt) |s| s.enum_const_value else null;

    const idx = self.demanded_ext_list.items.len;
    try self.demanded_ext_index.put(self.arena, raw_name, idx);
    try self.demanded_ext_list.append(self.arena, .{
        .emit_path = raw_name,
        .lookup_name = raw_name,
        .lookup_id = decl_id,
        .kind = .enum_const,
        .fn_qt = enum_qt,
        .enum_val = val_s,
    });
}

/// Queues an external class template (`AutoBuffer`, `GENERIC_2D_ARRAY`,
/// `cv.Point_`, `cv.Vec`, ...) to emit a clean Zig comptime generic stub.
pub fn demandExternalTemplate(
    self: *CppTranslator,
    emit_path: []const u8,
    lookup_name: []const u8,
    arity: usize,
) !void {
    if (emit_path.len == 0) return;
    if (self.demanded_ext_index.get(emit_path)) |idx| {
        // Keep existing `.template_fn` (or upgrade a `.pointer_type`/`.value_type`
        // if the template name was seen earlier).
        if (self.demanded_ext_list.items[idx].kind != .template_fn) {
            self.demanded_ext_list.items[idx].kind = .template_fn;
            self.demanded_ext_list.items[idx].template_arity = arity;
        }
        return;
    }
    const idx = self.demanded_ext_list.items.len;
    try self.demanded_ext_index.put(self.arena, emit_path, idx);
    try self.demanded_ext_list.append(self.arena, .{
        .emit_path = emit_path,
        .lookup_name = lookup_name,
        .kind = .template_fn,
        .template_arity = arity,
    });
}

/// Qualifies a bare leaf type inside a Zig type expression (`?*TestInfo` ->
/// `?*testing.TestInfo`, `Mat` -> `cv.Mat`) when emitting inside a nested
/// namespace container `ns_prefix_dot` (`testing.internal`) and an ancestor
/// namespace declares that type (preventing Zig `error: ambiguous reference`
/// when a file-scope alias `pub const TestInfo = testing.TestInfo;` exists).
fn qualifyAmbiguousTypeInNs(
    self: *CppTranslator,
    zig_ty: []const u8,
    ns_prefix_dot: []const u8,
) ![]const u8 {
    if (ns_prefix_dot.len == 0 or zig_ty.len == 0) return zig_ty;
    const prefixes = [_][]const u8{
        "?*const ", "?*", "*const ", "*", "[*]const ", "[*]", "[]const ", "[]", "?",
    };
    var pfx_len: usize = 0;
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, zig_ty, p)) {
            pfx_len = p.len;
            break;
        }
    }
    const rest = zig_ty[pfx_len..];
    const paren_pos = std.mem.findScalar(u8, rest, '(');
    const inner = if (paren_pos) |pp| rest[0..pp] else rest;
    const suffix = if (paren_pos) |pp| rest[pp..] else "";
    if (!Types.isSimpleIdent(inner)) return zig_ty;

    // Walk from innermost prefix (`testing.internal`) up to outermost (`testing`).
    var cur: []const u8 = ns_prefix_dot;
    while (cur.len > 0) {
        const cand = try self.arena.print("{s}.{s}", .{ cur, inner });
        const in_ext = self.demanded_ext_index.contains(cand);
        const in_user_ns = if (self.user_ns_decl_names.get(cur)) |set| set.contains(inner) else false;
        if (in_ext or in_user_ns) {
            return try self.arena.print("{s}{s}{s}", .{ zig_ty[0..pfx_len], cand, suffix });
        }
        if (std.mem.findScalarLast(u8, cur, '.')) |dp| {
            cur = cur[0..dp];
        } else {
            break;
        }
    }
    return zig_ty;
}

/// Returns true when `qt` is an unqualified non-primitive member typedef
/// (e.g. `StringView` -> `ns::ViewTpl<wchar_t>`, `pos_type` -> `std::fpos<mbstate_t>`)
/// that is neither a user-defined type nor a top-level external symbol, and `dqt`
/// names a concrete template instantiation or qualified external type. Used symmetrically
/// for both external method return types and `auto` local `VarDecl` bindings so
/// `const position = stream.tellg();` always agrees with `stream.tellg()`'s return type.
pub fn isUnqualifiedMemberTypedefToTemplateOrQual(self: *const CppTranslator, qt: []const u8, dqt: []const u8) bool {
    if (dqt.len == 0) return false;
    // Leave unresolved STL container member typedefs (`iterator`, `const_iterator`,
    // `value_type`, etc.) intact so `emitLocalVarDecl` omits the annotation and lets
    // Zig infer the exact lifted container iterator/element type from the initializer.
    if (Types.isUnresolvedStlTypedefType(qt)) return false;
    const clean_qt = Types.stripTypeQualifiers(qt);
    if (Types.isPointerType(qt) or Types.isVaListType(clean_qt) or Types.isSimdVectorTypedef(clean_qt)) return false;
    if (Types.mapPrimitiveType(clean_qt) != null) return false;
    const bare_qt = Types.bareNameAfterColons(Types.stripPtrRefQuals(qt));
    if (self.user_type_names.contains(bare_qt) or self.enum_underlying_types.contains(bare_qt)) return false;
    const clean_dqt = Types.stripTypeQualifiers(dqt);
    if (std.mem.find(u8, clean_qt, "::") == null and
        std.mem.findScalar(u8, clean_qt, '<') == null and
        (std.mem.endsWith(u8, clean_dqt, ">") or std.mem.find(u8, clean_dqt, "::") != null))
    {
        const sym_opt = self.ext_sym_by_name.get(clean_qt);
        if (sym_opt == null or sym_opt.?.ns_prefix.len > 0) {
            return true;
        }
    }
    return false;
}

/// Returns true when `dqt` should replace `qt` as the return type of a
/// demand-synthesized external function or method. Desugars un-indexed C++
/// typedef/alias templates whose underlying type is a primitive scalar,
/// C-string pointer, or pointer-from-alias (`UnsignedType` -> `unsigned int`,
/// `size_type` -> `unsigned long`, `streamoff` -> `long`, `__promote_t<float,int>` ->
/// `double`, `const CharType *` -> `const char *`, `borrowed_iterator_t<...>` ->
/// `const Item *`) while preserving real user-defined enums and records.
pub fn shouldPreferDesugaredReturnType(self: *const CppTranslator, qt: []const u8, dqt: []const u8) bool {
    if (dqt.len == 0) return false;
    if (Types.shouldPreferDesugaredType(qt, dqt)) return true;
    if (Types.isConstCharPtrType(dqt) or Types.isConstWCharPtrType(dqt)) return true;
    const clean_qt = Types.stripTypeQualifiers(qt);
    if (Types.isVaListType(clean_qt) or Types.isSimdVectorTypedef(clean_qt)) return false;
    // Preserve user-defined types (such as user enums or structs) when `qt` is a user type.
    const bare_qt = Types.bareNameAfterColons(Types.stripPtrRefQuals(qt));
    if (self.user_type_names.contains(bare_qt) or self.enum_underlying_types.contains(bare_qt)) return false;
    // Desugar when `dqt` resolves directly to a primitive scalar or pointer-to-primitive
    // (e.g. `UnsignedType` -> `unsigned int`, `const CharType *` -> `const char *`).
    const clean_dqt = Types.stripTypeQualifiers(dqt);
    if (Types.mapPrimitiveType(clean_dqt) != null) return true;
    if (Types.isPointerType(dqt) and Types.mapPrimitiveType(Types.stripPtrRefQuals(dqt)) != null) return true;
    // Desugar non-pointer alias templates that resolve to raw pointers
    // (e.g. `std::ranges::borrowed_iterator_t<...>` -> `const FX_CHARSET_MAP *`).
    if (Types.isPointerType(dqt) and !Types.isPointerType(qt)) return true;
    // Desugar unqualified member typedefs (e.g. `StringView` -> `ns::ViewTpl<wchar_t>`,
    // `const_iterator &` -> `std::__map_const_iterator<...> &`, `pos_type` -> `std::fpos<...>`)
    // when `qt` is not a user type or top-level external symbol and `dqt` names a concrete
    // template instantiation or qualified external type.
    return isUnqualifiedMemberTypedefToTemplateOrQual(self, qt, dqt);
}

/// Queues a generic external C++ function template (`template<typename T> T fn(args...)`)
/// called with an explicit template type argument (`saturate_cast<_Tp>(v)`, `clampCast<T>(v)`),
/// synthesizing `pub fn <name>(comptime _T0: type, _a0: anytype, ...) _T0` without
/// colliding with concrete `extern "c"` or `.cpp_func` overloads.
pub fn demandExternalGenericFn(
    self: *CppTranslator,
    raw_name: []const u8,
    arg_count: usize,
) ![]const u8 {
    const key = try self.arena.print("{s}|{d}", .{ raw_name, arg_count });
    if (self.ext_generic_fn_names.get(key)) |existing| return existing;
    var cand = raw_name;
    var suffix: usize = 2;
    while (self.demanded_ext_index.contains(cand) or
        self.top_level_global_names.contains(cand) or
        self.auto_extern_fns_seen.contains(cand) or
        self.user_ns_symbol_owner.contains(cand) or
        isDeclaredInInnerContainer(self, cand))
    {
        cand = try self.arena.print("{s}_tpl_{d}", .{ raw_name, suffix });
        suffix += 1;
    }
    try self.ext_generic_fn_names.put(self.arena, key, cand);
    const idx = self.demanded_ext_list.items.len;
    try self.demanded_ext_index.put(self.arena, cand, idx);
    try self.demanded_ext_list.append(self.arena, .{
        .emit_path = cand,
        .lookup_name = raw_name,
        .kind = .cpp_func,
        .call_param_count = arg_count,
        .is_generic_ret_param = true,
    });
    return cand;
}

/// Queues an external C++ function (`extns::extAlloc`, `cv::error`,
/// `pdfium::span_from_ref`, ...) and returns the relative namespace dot-prefix
/// and disambiguated Zig identifier (`MakeRetain_2`, `get_2`, `FlateOrLZWDecode_2`)
/// so overloaded or template-instantiated external functions with different arities
/// or concrete return types never collide with each other or with user functions.
pub fn demandExternalCppFunc(
    self: *CppTranslator,
    decl_id: []const u8,
    raw_name: []const u8,
    fn_qt: []const u8,
    fn_dqt: []const u8,
    ext_sym_opt: ?ClangAst.ExternalSymbol,
) !ExtCppFuncTarget {
    if (raw_name.len == 0 or !Types.isSimpleIdent(raw_name)) return .{ .prefix = "", .name = raw_name };
    if (std.mem.startsWith(u8, raw_name, "__zest_expect_") or
        std.mem.eql(u8, raw_name, "__builtin_expect") or
        std.mem.eql(u8, raw_name, "__builtin_trap") or
        std.mem.eql(u8, raw_name, "ImmediateCrash") or
        std.mem.eql(u8, raw_name, "__assert_fail") or
        std.mem.eql(u8, raw_name, "__assert_rtn"))
    {
        return .{ .prefix = "", .name = raw_name };
    }

    // Fast path: exact Clang decl_id already resolved to a disambiguated stub.
    if (decl_id.len > 0) {
        if (self.ext_cpp_func_by_id.get(decl_id)) |cached| {
            // Recompute relative call prefix against the current namespace stack
            // in case the same external decl is called from two different namespaces.
            var cur_prefix: []const u8 = "";
            if (ext_sym_opt) |es| {
                if (es.ns_prefix.len > 0) {
                    const ns_dot = try std.mem.replaceOwned(u8, self.arena, es.ns_prefix, "::", ".");
                    const cur_ns_dot = if (self.ns_stack.items.len > 0)
                        try std.mem.join(self.arena, ".", self.ns_stack.items)
                    else
                        "";
                    if (!std.mem.eql(u8, ns_dot, cur_ns_dot)) {
                        cur_prefix = ns_dot;
                    }
                }
            }
            return .{ .prefix = cur_prefix, .name = cached.name };
        }
    }

    // Determine namespace prefix from `ext_sym.ns_prefix`.
    var ns_dot: []const u8 = "";
    var call_prefix: []const u8 = "";
    if (ext_sym_opt) |es| {
        if (es.ns_prefix.len > 0) {
            ns_dot = try std.mem.replaceOwned(u8, self.arena, es.ns_prefix, "::", ".");
            const cur_ns_dot = if (self.ns_stack.items.len > 0)
                try std.mem.join(self.arena, ".", self.ns_stack.items)
            else
                "";
            if (!std.mem.eql(u8, ns_dot, cur_ns_dot)) {
                call_prefix = ns_dot;
            }
        }
    }

    // Extract concrete call-site return type & arity when invoked via `emitCallExpr`.
    const call_ret_qt: []const u8 = if (self.active_call_ctx) |ctx| ctx.ret_qt else "";
    const call_ret_dqt: []const u8 = if (self.active_call_ctx) |ctx| ctx.ret_dqt else "";
    const call_param_count: ?usize = if (self.active_call_ctx) |ctx| ctx.arg_count else null;
    const fn_returns_ref: bool = if (self.active_call_ctx) |ctx|
        ctx.returns_ref
    else
        Types.isReferenceType(Types.extractReturnType(Types.stripNoexcept(fn_qt)));

    // Compute normalized signature fingerprint for overload matching.
    const my_ret_qt = if (call_ret_qt.len > 0) call_ret_qt else Types.extractReturnType(Types.stripNoexcept(fn_qt));
    const my_ret_dqt = if (call_ret_dqt.len > 0) call_ret_dqt else Types.extractReturnType(Types.stripNoexcept(fn_dqt));
    const my_eff_ret = if (my_ret_dqt.len > 0 and shouldPreferDesugaredReturnType(self, my_ret_qt, my_ret_dqt))
        my_ret_dqt
    else if (my_ret_qt.len > 0)
        my_ret_qt
    else
        my_ret_dqt;
    const my_arity: usize = call_param_count orelse countFnQualTypeParams(fn_qt);

    // Pick a collision-free leaf name (`raw_name`, `raw_name_2`, `raw_name_3`, ...):
    // reuse an existing `.cpp_func` slot ONLY when both arity and effective return
    // type match; disambiguate when colliding with a top-level user decl, an
    // `extern "c"` auto-extern fn, or a different overload/template instantiation.
    var suffix: usize = 1;
    var chosen_leaf: []const u8 = raw_name;
    var chosen_path: []const u8 = if (ns_dot.len > 0)
        try self.arena.print("{s}.{s}", .{ ns_dot, raw_name })
    else
        raw_name;
    while (true) : (suffix += 1) {
        if (suffix > 1) {
            chosen_leaf = try self.arena.print("{s}_{d}", .{ raw_name, suffix });
            chosen_path = if (ns_dot.len > 0)
                try self.arena.print("{s}.{s}", .{ ns_dot, chosen_leaf })
            else
                chosen_leaf;
        }
        const collides_root = ns_dot.len == 0 and
            (self.top_level_global_names.contains(chosen_leaf) or self.auto_extern_fns_seen.contains(chosen_leaf));
        // Also avoid colliding with a user function/symbol declared inside an
        // enclosing namespace (e.g. external `cv::norm(Vec)` vs user `cv::norm(Point3_)`)
        // so single-namespace reparenting never drops the external stub!
        const collides_user_ns = self.user_ns_symbol_owner.contains(chosen_leaf) or
            isDeclaredInInnerContainer(self, chosen_leaf);
        if (collides_root or collides_user_ns) continue;

        if (self.demanded_ext_index.get(chosen_path)) |existing_idx| {
            const ex = self.demanded_ext_list.items[existing_idx];
            if (ex.kind != .cpp_func) continue;
            const ex_arity = ex.call_param_count orelse countFnQualTypeParams(ex.fn_qt);
            const ex_ret_qt = if (ex.call_ret_qt.len > 0) ex.call_ret_qt else Types.extractReturnType(Types.stripNoexcept(ex.fn_qt));
            const ex_ret_dqt = if (ex.call_ret_dqt.len > 0) ex.call_ret_dqt else Types.extractReturnType(Types.stripNoexcept(ex.fn_dqt));
            const ex_eff_ret = if (ex_ret_dqt.len > 0 and shouldPreferDesugaredReturnType(self, ex_ret_qt, ex_ret_dqt))
                ex_ret_dqt
            else if (ex_ret_qt.len > 0)
                ex_ret_qt
            else
                ex_ret_dqt;
            if (ex_arity == my_arity and
                ex.fn_returns_ref == fn_returns_ref and
                std.mem.eql(u8, Types.stripTypeQualifiers(ex_eff_ret), Types.stripTypeQualifiers(my_eff_ret)))
            {
                break;
            }
            continue;
        }

        const idx = self.demanded_ext_list.items.len;
        try self.demanded_ext_index.put(self.arena, chosen_path, idx);
        try self.demanded_ext_list.append(self.arena, .{
            .emit_path = chosen_path,
            .lookup_name = raw_name,
            .lookup_id = decl_id,
            .kind = .cpp_func,
            .fn_qt = fn_qt,
            .fn_dqt = fn_dqt,
            .call_ret_qt = call_ret_qt,
            .call_ret_dqt = call_ret_dqt,
            .call_param_count = call_param_count,
            .fn_returns_ref = fn_returns_ref,
        });
        break;
    }

    const result: ExtCppFuncTarget = .{ .prefix = call_prefix, .name = chosen_leaf };
    if (decl_id.len > 0) {
        try self.ext_cpp_func_by_id.put(self.arena, decl_id, result);
    }
    return result;
}

/// Returns true when a `CXXMemberCallExpr` invokes a read-only lifted STL /
/// vocabulary accessor (`std::optional::has_value`/`value`, `span::size`/`subspan`,
/// `unique_ptr::get`, `CheckedNumeric::IsValid`/`ValueOrDie`) that lowers to
/// non-mutating Zig syntax and therefore must NOT force `var` on the receiver.
pub fn isLiftedReadOnlyMemberCall(self: *const CppTranslator, recv: std.json.Value, mname: []const u8) bool {
    if (AstUtils.isStlOptionalExpr(self, recv)) {
        return std.mem.eql(u8, mname, "has_value") or
            std.mem.eql(u8, mname, "value") or
            std.mem.eql(u8, mname, "value_or") or
            std.mem.eql(u8, mname, "operator bool");
    }
    if (AstUtils.isSmartPtrExpr(self, recv)) {
        return std.mem.eql(u8, mname, "get") or
            std.mem.eql(u8, mname, "Get") or
            std.mem.eql(u8, mname, "operator bool");
    }
    if (AstUtils.isCheckedNumericExpr(self, recv)) {
        return std.mem.eql(u8, mname, "IsValid") or
            std.mem.eql(u8, mname, "ValueOrDie") or
            std.mem.eql(u8, mname, "ValueOrDefault") or
            std.mem.eql(u8, mname, "Cast") or
            std.mem.eql(u8, mname, "AssignIfValid");
    }
    if (AstUtils.isStlLiftedExpr(self, recv)) {
        return std.mem.eql(u8, mname, "size") or
            std.mem.eql(u8, mname, "length") or
            std.mem.eql(u8, mname, "empty") or
            std.mem.eql(u8, mname, "data") or
            std.mem.eql(u8, mname, "front") or
            std.mem.eql(u8, mname, "back") or
            std.mem.eql(u8, mname, "subspan") or
            std.mem.eql(u8, mname, "first") or
            std.mem.eql(u8, mname, "last") or
            std.mem.eql(u8, mname, "begin") or
            std.mem.eql(u8, mname, "end") or
            std.mem.eql(u8, mname, "cbegin") or
            std.mem.eql(u8, mname, "cend") or
            std.mem.eql(u8, mname, "size_bytes") or
            std.mem.eql(u8, mname, "substr") or
            std.mem.eql(u8, mname, "find") or
            std.mem.eql(u8, mname, "compare") or
            std.mem.eql(u8, mname, "starts_with") or
            std.mem.eql(u8, mname, "ends_with");
    }
    return false;
}

/// Returns the exact enclosing namespace dot-prefix (e.g. `"outer_ns"` rather
/// than `"outer_ns.inner_ns"`) where `name` is declared when `name` is ALSO
/// declared at file scope (e.g. `using Shared = outer_ns::Shared;`), so
/// sibling and nested-namespace references qualify to the actual owner.
pub fn findAmbiguousNsPrefix(self: *CppTranslator, name: []const u8) !?[]const u8 {
    const depth = @min(self.ns_stack.items.len, self.ns_decl_sets_stack.items.len);
    var i: usize = depth;
    while (i > 0) {
        i -= 1;
        if (self.ns_decl_sets_stack.items[i].contains(name)) {
            return try std.mem.join(self.arena, ".", self.ns_stack.items[0 .. i + 1]);
        }
    }
    return null;
}

/// Returns true if `name` is declared in ANY active enclosing Zig container
/// (current struct, enclosing structs, or enclosing namespaces).
pub fn isDeclaredInEnclosingContainer(self: *const CppTranslator, name: []const u8) bool {
    if (self.in_auto_extern_emit) return false;
    for (self.enclosing_container_decls.items) |*scope_set| {
        if (scope_set.contains(name)) return true;
    }
    return false;
}

/// Returns true if `name` is declared in an INNER enclosing Zig container
/// (a namespace or struct, index >= 1, excluding file-scope index 0), meaning
/// a bare reference to a file-scope symbol would trigger `ambiguous reference`.
pub fn isDeclaredInInnerContainer(self: *const CppTranslator, name: []const u8) bool {
    if (self.in_auto_extern_emit or self.enclosing_container_decls.items.len <= 1) return false;
    for (self.enclosing_container_decls.items[1..]) |*scope_set| {
        if (scope_set.contains(name)) return true;
    }
    return false;
}

/// Returns true when a non-lifted `CXXMemberCallExpr` / `CXXOperatorCallExpr`
/// returns a C++ lvalue reference (`T&` -> `*T` in Zig) that must be
/// dereferenced with `.*` so both reads (`const x = v.key().*`) and writes
/// (`v.index(i).* = val`, `v.index(i).* += 1`) are valid Zig expressions/lvalues.
pub fn isLvalueRefReturnCall(self: *const CppTranslator, call_node: std.json.Value, op_or_method: []const u8) bool {
    const vc = ClangAst.getStr(call_node, "valueCategory") orelse "";
    if (!std.mem.eql(u8, vc, "lvalue")) return false;
    // Never deref assignment / compound-assignment member calls (`a.assign(&b)`),
    // lifted GoogleTest `TEST_P` `GetParam()` (which returns `ParamType` by value
    // in Zig), or void / VTable interface returns.
    if (std.mem.eql(u8, op_or_method, "operator=") or
        AstUtils.isCompoundAssignOpName(op_or_method) or
        std.mem.eql(u8, op_or_method, "GetParam")) return false;
    const qt = ClangAst.getQualType(call_node);
    const dqt = ClangAst.getDesugaredQualType(call_node);
    if (qt.len == 0 or std.mem.eql(u8, qt, "void")) return false;
    // Never deref array-reference returns (`int (&)[N]` or `std::array<T, N>&` -> `*[N]T`):
    // dereferencing would copy the array by value into a `const` temporary instead of
    // preserving mutable pointer identity (`const _c = getSharedArr();`).
    if (Types.isFixedArrayType(qt) or Types.isFixedArrayType(dqt) or Types.isStdArrayType(qt) or Types.isStdArrayType(dqt)) return false;
    if (AstUtils.isVTableInterfaceRefOrPtr(self, qt)) return false;
    return true;
}

/// Returns true when `inner_ty` is an opaque external C/C++ type — following
/// bounded external typedef chains (`typedef struct _IO_FILE FILE;`), matching
/// `renderDemandedExternal`'s `opaque {}` fallback for self-referential and
/// anonymous struct/enum typedefs (`typedef struct Ctx Ctx;`,
/// `typedef struct { ... } AnonCtx;`), while returning `false` for pointer/ref
/// typedefs (`typedef OpaqueImpl *Handle;`) that have concrete pointer size.
pub fn isOpaqueExternalType(self: *const CppTranslator, inner_ty: []const u8) bool {
    var cur = inner_ty;
    var depth: usize = 0;
    while (depth < 8) : (depth += 1) {
        if (self.opaque_c_types_seen.contains(cur)) return true;
        if (self.demanded_ext_index.get(cur)) |idx| {
            const item = self.demanded_ext_list.items[idx];
            if (item.kind == .pointer_type) {
                const sym = self.ext_sym_by_name.get(cur);
                if (sym == null or (sym.?.kind == .record and !sym.?.is_union)) return true;
                if (sym.?.kind == .typedef) {
                    const raw_t = if (sym.?.qual_type.len > 0) sym.?.qual_type else sym.?.desugared_qual_type;
                    var trimmed_t = std.mem.trim(u8, raw_t, " \t");
                    if (std.mem.endsWith(u8, trimmed_t, " const")) {
                        trimmed_t = std.mem.trimEnd(u8, trimmed_t[0 .. trimmed_t.len - " const".len], " \t");
                    }
                    if (std.mem.endsWith(u8, trimmed_t, "*") or std.mem.endsWith(u8, trimmed_t, "&")) {
                        return false;
                    }
                    const next = Types.stripTypeQualifiers(raw_t);
                    if (next.len == 0 or std.mem.eql(u8, next, cur) or
                        Types.isAnonymousRecordQualType(next) or Types.isAnonymousEnumQualType(next))
                    {
                        return true;
                    }
                    if (!Types.isSimpleIdent(next)) return false;
                    cur = next;
                    continue;
                }
            }
            return false;
        }
        if (self.ext_sym_by_name.get(cur)) |sym| {
            if (sym.kind == .typedef) {
                const raw_t = if (sym.qual_type.len > 0) sym.qual_type else sym.desugared_qual_type;
                var trimmed_t = std.mem.trim(u8, raw_t, " \t");
                if (std.mem.endsWith(u8, trimmed_t, " const")) {
                    trimmed_t = std.mem.trimEnd(u8, trimmed_t[0 .. trimmed_t.len - " const".len], " \t");
                }
                if (std.mem.endsWith(u8, trimmed_t, "*") or std.mem.endsWith(u8, trimmed_t, "&")) {
                    return false;
                }
                const next = Types.stripTypeQualifiers(raw_t);
                if (next.len == 0 or std.mem.eql(u8, next, cur) or
                    Types.isAnonymousRecordQualType(next) or Types.isAnonymousEnumQualType(next))
                {
                    return false;
                }
                if (!Types.isSimpleIdent(next)) return false;
                cur = next;
                continue;
            }
        }
        return false;
    }
    return false;
}

/// Returns true if a function-local `static` variable's initializer AST node is
/// safe to evaluate at Zig `comptime` directly inside `struct { var val: T = ...; }`,
/// vs requiring one-time runtime lazy initialization (`if (!_static_x.initialized)`).
pub fn isStaticComptimeSafeInit(self: *const CppTranslator, raw_node: std.json.Value) bool {
    const node = AstUtils.unwrapCastsAndParens(raw_node);
    const kind = ClangAst.getKind(node);
    if (std.mem.eql(u8, kind, "IntegerLiteral") or
        std.mem.eql(u8, kind, "FloatingLiteral") or
        std.mem.eql(u8, kind, "CharacterLiteral") or
        std.mem.eql(u8, kind, "CXXBoolLiteralExpr") or
        std.mem.eql(u8, kind, "CXXNullPtrLiteralExpr") or
        std.mem.eql(u8, kind, "GNUNullExpr") or
        std.mem.eql(u8, kind, "StringLiteral") or
        std.mem.eql(u8, kind, "ConstantExpr"))
    {
        return true;
    }
    if (std.mem.eql(u8, kind, "UnaryOperator")) {
        const inner = ClangAst.getInner(node);
        return inner.len == 1 and isStaticComptimeSafeInit(self, inner[0]);
    }
    if (std.mem.eql(u8, kind, "InitListExpr")) {
        for (ClangAst.getInner(node)) |c| {
            if (!isStaticComptimeSafeInit(self, c)) return false;
        }
        return true;
    }
    if (std.mem.eql(u8, kind, "CXXConstructExpr")) {
        // Only 0-arg construction of lifted containers or trivial structs
        // WITHOUT a user-defined constructor is comptime-safe; classes with
        // explicit ctors must run lazily at runtime.
        const inner = ClangAst.getInner(node);
        if (inner.len != 0) return false;
        const qt = ClangAst.getQualType(node);
        const dqt = ClangAst.getDesugaredQualType(node);
        if (Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or
            Types.isStlMapType(qt) or Types.isStlMapType(dqt) or
            Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt) or
            Types.isStlOptionalType(qt) or Types.isStlOptionalType(dqt) or
            Types.isSmartPtrType(qt) or Types.isSmartPtrType(dqt) or
            Types.isStdArrayType(qt) or Types.isStdArrayType(dqt))
        {
            return true;
        }
        return !AstUtils.typeHasConstructor(self, qt) and !AstUtils.typeHasConstructor(self, dqt);
    }
    return false;
}

fn emitAutoExternFnSig(self: *CppTranslator, dst: *std.ArrayList(u8), f: AutoExternFn) !void {
    const qt = Types.stripNoexcept(f.qual_type);
    const ret_s = Types.extractReturnType(qt);
    // Return types use standard `?*T` (never `[*c]T`) so callers uniformly
    // match `exprProducesOptionalPtr` and nullable Zig pointer fields.
    const ret_ty = try Types.translateType(self, ret_s, false);

    const prefix = try self.arena.print("extern \"c\" fn {s}(", .{try Types.escapeZigIdent(self.arena, f.name)});
    try dst.appendSlice(self.arena, prefix);

    if (std.mem.findScalar(u8, qt, '(')) |lp| {
        if (std.mem.findScalarLast(u8, qt, ')')) |rp| {
            if (rp > lp) {
                const params_s = std.mem.trim(u8, qt[lp + 1 .. rp], " ");
                if (params_s.len > 0 and !std.mem.eql(u8, params_s, "void")) {
                    var it = Types.splitTopLevelCommas(params_s);
                    var first = true;
                    while (it.next()) |raw_p| {
                        const p = std.mem.trim(u8, raw_p, " \t");
                        if (p.len == 0) continue;
                        if (!first) try dst.appendSlice(self.arena, ", ");
                        first = false;
                        if (std.mem.eql(u8, p, "...")) {
                            try dst.appendSlice(self.arena, "...");
                        } else {
                            const pty = try Types.translateExternType(self, p);
                            try dst.appendSlice(self.arena, pty);
                        }
                    }
                }
            }
        }
    }

    const suffix = try self.arena.print(") {s};\n", .{ret_ty});
    try dst.appendSlice(self.arena, suffix);
}

pub fn recordAutoExternFn(self: *CppTranslator, name: []const u8, qt: []const u8) !void {
    if (name.len == 0 or std.mem.startsWith(u8, name, "operator")) return;
    // Skip compiler/assertion/GTest-shim builtins that are lifted or erased.
    if (std.mem.startsWith(u8, name, "__zest_expect_") or
        std.mem.eql(u8, name, "__builtin_expect") or
        std.mem.eql(u8, name, "__builtin_trap") or
        std.mem.eql(u8, name, "ImmediateCrash") or
        std.mem.eql(u8, name, "__assert_fail") or
        std.mem.eql(u8, name, "__assert_rtn"))
    {
        return;
    }
    // Never synthesize `extern "c"` for C++-only signatures (refs or namespace-qualified types)
    // or symbols already defined at file scope in the user's translation unit.
    if (std.mem.findScalar(u8, qt, '&') != null or std.mem.find(u8, qt, "::") != null) return;
    if (self.top_level_global_names.contains(name)) return;
    const gop = try self.auto_extern_fns_seen.getOrPut(self.arena, name);
    if (!gop.found_existing) {
        try self.auto_extern_fns_sigs.put(self.arena, name, qt);
        try self.auto_extern_fns_list.append(self.arena, .{ .name = name, .qual_type = qt });
    }
}

/// Counts top-level parameter entries in a Clang function `qualType`
/// (`int (int, double)` -> 2, `void ()` -> 0).
fn countFnQualTypeParams(qt: []const u8) usize {
    const clean = Types.stripNoexcept(qt);
    const lp = std.mem.findScalar(u8, clean, '(') orelse return 0;
    const rp = std.mem.findScalarLast(u8, clean, ')') orelse return 0;
    if (rp <= lp) return 0;
    const params_s = std.mem.trim(u8, clean[lp + 1 .. rp], " \t");
    if (params_s.len == 0 or std.mem.eql(u8, params_s, "void")) return 0;
    var count: usize = 0;
    var it = Types.splitTopLevelCommas(params_s);
    while (it.next()) |raw_p| {
        const p = std.mem.trim(u8, raw_p, " \t");
        if (p.len == 0 or std.mem.eql(u8, p, "...")) continue;
        count += 1;
    }
    return count;
}

pub fn recordAutoExternVar(self: *CppTranslator, name: []const u8, qt: []const u8) !void {
    try recordAutoExternVarEx(self, name, qt, null);
}

pub fn recordAutoExternVarEx(self: *CppTranslator, name: []const u8, qt: []const u8, const_value: ?[]const u8) !void {
    if (name.len == 0) return;
    if (self.top_level_global_names.contains(name)) return;
    // Never emit broken `extern "c" var foo: unnamed_at_...;` for external
    // anonymous functor/struct globals from skipped headers.
    if (Types.isAnonymousRecordQualType(qt)) return;
    const gop = try self.auto_extern_vars_seen.getOrPut(self.arena, name);
    if (!gop.found_existing) {
        try self.auto_extern_vars_list.append(self.arena, .{ .name = name, .qual_type = qt, .const_value = const_value });
    } else if (const_value != null) {
        for (self.auto_extern_vars_list.items) |*item| {
            if (std.mem.eql(u8, item.name, name) and item.const_value == null) {
                item.const_value = const_value;
                break;
            }
        }
    }
}

pub fn registerOpaqueCType(self: *CppTranslator, name: []const u8) !void {
    if (name.len == 0) return;
    const gop = try self.opaque_c_types_seen.getOrPut(self.arena, name);
    if (!gop.found_existing) {
        try self.opaque_c_types_list.append(self.arena, name);
    }
}

/// Pure (non-mutating) mirror of `resolveExternalRecordKey` used by
/// `willEmitZigAssignment` to predict whether `emitOperatorCallExpr` will
/// dispatch a non-member compound-assign (`+=`, `|=`, `/=`) to a synthesized
/// external method vs falling through to native Zig `lhs <op>= rhs`.
pub fn wouldResolveExternalRecordKey(self: *const CppTranslator, raw_qt: []const u8, raw_dqt: []const u8) bool {
    if (self.options.auto_imports) return false;
    const qt_trim = std.mem.trim(u8, raw_qt, " \t");
    const dqt_trim = std.mem.trim(u8, raw_dqt, " \t");
    var s = if (dqt_trim.len > 0) dqt_trim else qt_trim;
    if (s.len == 0) return false;
    while (s.len > 0) {
        const before = s;
        s = Types.stripTrailingPtrCvQuals(s);
        if (std.mem.endsWith(u8, s, "*") or std.mem.endsWith(u8, s, "&")) {
            s = std.mem.trimEnd(u8, s[0 .. s.len - 1], " \t");
        }
        s = Types.stripTypeQualifiers(s);
        if (std.mem.startsWith(u8, s, "::")) s = std.mem.trimStart(u8, s[2..], " \t");
        if (s.len == before.len and std.mem.eql(u8, s, before)) break;
    }
    if (s.len == 0 or Types.mapPrimitiveType(s) != null or Types.isVaListType(s)) return false;
    if (Types.isAnonymousRecordQualType(s) or Types.isAnonymousEnumQualType(s) or Types.isDependentOrAutoType(s)) return false;
    if (self.known_template_param_names.contains(s) or self.known_template_param_names.contains(Types.stripTypeQualifiers(qt_trim))) return false;
    if (self.enum_underlying_types.contains(s) or self.enum_underlying_types.contains(Types.bareNameAfterColons(s))) return false;
    if (self.user_type_names.contains(s) or self.user_type_names.contains(Types.bareNameAfterColons(s))) return false;
    if (Types.isStlLiftedType(s) or Types.isStlVectorType(s) or Types.isAnyStlStringType(s) or Types.isStlMapType(s) or
        Types.isStlOptionalType(s) or Types.isCheckedNumericType(s) or Types.isStlPairType(s) or Types.isStlTupleType(s) or
        Types.isStdArrayType(s) or Types.isSpanType(s) or Types.isStringViewType(s) or Types.isStlWStringViewType(s))
    {
        return false;
    }
    if (std.mem.endsWith(u8, s, ">")) {
        if (std.mem.findScalar(u8, s, '<')) |lt| {
            const raw_base = std.mem.trim(u8, s[0..lt], " \t");
            const stripped_base = self.stripCurrentNamespace(raw_base);
            if (self.class_templates.get(raw_base) orelse self.class_templates.get(stripped_base)) |info| {
                if (self.user_type_names.contains(info.name)) return false;
                return true;
            }
            if (self.template_type_names.contains(s) or self.user_type_names.contains(raw_base)) return false;
            return true;
        }
    }
    const bare = Types.bareNameAfterColons(s);
    if (self.ext_sym_by_qual.get(s) orelse self.ext_sym_by_name.get(bare)) |sym| {
        if (sym.kind == .enum_decl or sym.kind == .enum_const) return false;
    }
    return true;
}

/// Resolves `raw_name` (bare or `ns::Sym`) against the zero-DOM local header
/// symbol index, checking current namespace qualification first, then exact
/// qualified lookup, then bare symbol lookup.
pub fn lookupExternalSymbol(self: *CppTranslator, raw_name: []const u8) !?ClangAst.ExternalSymbol {
    var name = std.mem.trim(u8, raw_name, " \t");
    if (std.mem.startsWith(u8, name, "::")) name = name[2..];
    if (name.len == 0) return null;

    if (std.mem.find(u8, name, "::") != null) {
        if (self.ext_sym_by_qual.get(name)) |sym| return sym;
        const sep = std.mem.find(u8, name, "::").?;
        const head = name[0..sep];
        if (self.ext_sym_by_name.get(head)) |sym| return sym;
        return null;
    }
    if (self.ns_stack.items.len > 0) {
        const qual = try self.qualifyWithCurrentNs(name);
        if (self.ext_sym_by_qual.get(qual)) |sym| return sym;
    }
    return self.ext_sym_by_name.get(name);
}
