//! Pure-Zig lock-guarded struct verifier and ZIR scope/sync analysis for Zest Pass 4.

const std = @import("std");
const Allocator = std.mem.Allocator;
const InternPool = @import("InternPool.zig");
const Type = @import("Type.zig");
const Value = @import("Value.zig");
const Zcu = @import("Zcu.zig");
const Zir = std.zig.Zir;
const ZestCommon = @import("ZestCommon.zig");

const isPoisonOrNone = ZestCommon.isPoisonOrNone;
const structFieldsAreResolved = ZestCommon.structFieldsAreResolved;
const unionFieldsAreResolved = ZestCommon.unionFieldsAreResolved;
const structFqn = ZestCommon.structFqn;
const fqnMatchesPrefix = ZestCommon.fqnMatchesPrefix;
const unwrapOptAndErr = ZestCommon.unwrapOptAndErr;
const isTypedPtrOrSlice = ZestCommon.isTypedPtrOrSlice;
const isMutablePtrOrSlice = ZestCommon.isMutablePtrOrSlice;
const isStdModNav = ZestCommon.isStdModNav;

pub const LockKind = enum {
    mutex,
    rwlock,
    spinlock,
};

pub const LockGuardedInfo = struct {
    struct_ip: InternPool.Index,
    namespace: Zcu.Namespace.Index,
    lock_field_name: []const u8,
    lock_field_idx: u32 = 0,
    lock_kind: LockKind,
    lock_fn_name: ?[]const u8 = null,
    unlock_fn_name: ?[]const u8 = null,
    sync_fields: []const []const u8,
    non_sync_fields: []const []const u8,

    pub fn isSyncField(self: LockGuardedInfo, fname: []const u8) bool {
        for (self.sync_fields) |sf| {
            if (std.mem.eql(u8, sf, fname)) return true;
        }
        return false;
    }

    fn isNonSyncField(self: LockGuardedInfo, fname: []const u8) bool {
        for (self.non_sync_fields) |nf| {
            if (std.mem.eql(u8, nf, fname)) return true;
        }
        return false;
    }

    pub fn isSpinlockHelperName(self: LockGuardedInfo, fname: []const u8) bool {
        if (self.lock_kind != .spinlock) return false;
        if (self.lock_fn_name) |ln| {
            if (std.mem.eql(u8, ln, fname)) return true;
        }
        if (self.unlock_fn_name) |un| {
            if (std.mem.eql(u8, un, fname)) return true;
        }
        return false;
    }
};

fn isSyncStructFqn(fqn: []const u8) bool {
    return fqnMatchesPrefix(fqn, "atomic.Value(") or
        std.mem.eql(u8, fqn, "atomic.Mutex") or std.mem.endsWith(u8, fqn, ".atomic.Mutex") or
        std.mem.eql(u8, fqn, "Io.Mutex") or std.mem.endsWith(u8, fqn, ".Io.Mutex") or
        std.mem.eql(u8, fqn, "Thread.Mutex") or std.mem.endsWith(u8, fqn, ".Thread.Mutex") or
        std.mem.eql(u8, fqn, "Io.RwLock") or std.mem.endsWith(u8, fqn, ".Io.RwLock") or
        std.mem.eql(u8, fqn, "Thread.RwLock") or std.mem.endsWith(u8, fqn, ".Thread.RwLock") or
        std.mem.eql(u8, fqn, "Io.Semaphore") or std.mem.endsWith(u8, fqn, ".Io.Semaphore") or
        std.mem.eql(u8, fqn, "Thread.Semaphore") or std.mem.endsWith(u8, fqn, ".Thread.Semaphore") or
        std.mem.eql(u8, fqn, "Io.ResetEvent") or std.mem.endsWith(u8, fqn, ".Io.ResetEvent") or
        std.mem.eql(u8, fqn, "Thread.ResetEvent") or std.mem.endsWith(u8, fqn, ".Thread.ResetEvent") or
        std.mem.eql(u8, fqn, "Io.Condition") or std.mem.endsWith(u8, fqn, ".Io.Condition") or
        std.mem.eql(u8, fqn, "Thread.Condition") or std.mem.endsWith(u8, fqn, ".Thread.Condition") or
        std.mem.eql(u8, fqn, "Io.Futex") or std.mem.endsWith(u8, fqn, ".Io.Futex") or
        std.mem.eql(u8, fqn, "Thread.Futex") or std.mem.endsWith(u8, fqn, ".Thread.Futex");
}

pub fn isSynchronizedType(ty: Type, zcu: *const Zcu, depth: u8) bool {
    if (depth >= 8) return false;
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u)) return false;
    const ip = &zcu.intern_pool;
    switch (u.zigTypeTag(zcu)) {
        .@"struct" => {
            if (u.isTuple(zcu)) {
                const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                const types = tuple.types.get(ip);
                if (types.len == 0) return false;
                for (types) |fty_ip| {
                    if (!isSynchronizedType(.fromInterned(fty_ip), zcu, depth + 1)) return false;
                }
                return true;
            }
            if (structFqn(u, zcu)) |fqn| {
                if (isSyncStructFqn(fqn)) return true;
            }
            const st = ip.loadStructType(u.toIntern());
            if (!structFieldsAreResolved(st, ip)) return false;
            const ftypes = st.field_types.get(ip);
            if (ftypes.len == 0) return false;
            for (ftypes) |fty_ip| {
                if (!isSynchronizedType(.fromInterned(fty_ip), zcu, depth + 1)) return false;
            }
            return true;
        },
        .@"enum" => {
            const fqn = ip.loadEnumType(u.toIntern()).fqn.toSlice(ip);
            return std.mem.eql(u8, fqn, "atomic.Mutex") or std.mem.endsWith(u8, fqn, ".atomic.Mutex");
        },
        .array => return isSynchronizedType(u.childType(zcu), zcu, depth + 1),
        else => return false,
    }
}

fn isNonSendStructFqn(fqn: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, fqn, "heap.ArenaAllocator") or std.mem.endsWith(u8, fqn, ".heap.ArenaAllocator")) {
        return "std.heap.ArenaAllocator";
    }
    if (std.mem.eql(u8, fqn, "heap.FixedBufferAllocator") or std.mem.endsWith(u8, fqn, ".heap.FixedBufferAllocator")) {
        return "std.heap.FixedBufferAllocator";
    }
    if (fqnMatchesPrefix(fqn, "heap.StackFallbackAllocator(")) {
        return "std.heap.StackFallbackAllocator";
    }
    if (fqnMatchesPrefix(fqn, "array_list.Aligned(") or fqnMatchesPrefix(fqn, "array_list.AlignedManaged(")) {
        return "std.ArrayList";
    }
    if (fqnMatchesPrefix(fqn, "hash_map.") or fqnMatchesPrefix(fqn, "array_hash_map.")) {
        return "std.HashMap";
    }
    if (fqnMatchesPrefix(fqn, "multi_array_list.MultiArrayList(")) {
        return "std.MultiArrayList";
    }
    if (fqnMatchesPrefix(fqn, "segmented_list.SegmentedList(")) {
        return "std.SegmentedList";
    }
    if (std.mem.eql(u8, fqn, "buf_map.BufMap") or std.mem.endsWith(u8, fqn, ".buf_map.BufMap")) {
        return "std.BufMap";
    }
    if (std.mem.eql(u8, fqn, "buf_set.BufSet") or std.mem.endsWith(u8, fqn, ".buf_set.BufSet")) {
        return "std.BufSet";
    }
    return null;
}

fn zirFieldBodyNonSendName(zcu: *Zcu, zir: *const Zir, body: []const Zir.Inst.Index, ns: ?Zcu.Namespace.Index, depth: u8) ?[]const u8 {
    if (depth >= 4) return null;
    const tags = zir.instructions.items(.tag);
    const datas = zir.instructions.items(.data);
    for (body) |inst| {
        const tag = tags[@backingInt(inst)];
        const data = datas[@backingInt(inst)];
        switch (tag) {
            .field_ptr_load, .field_ptr => {
                const f = zir.extraData(Zir.Inst.Field, data.pl_node.payload_index).data;
                const name = zir.nullTerminatedString(f.field_name_start);
                if (std.mem.eql(u8, name, "ArenaAllocator")) return "std.heap.ArenaAllocator";
                if (std.mem.eql(u8, name, "FixedBufferAllocator")) return "std.heap.FixedBufferAllocator";
                if (std.mem.eql(u8, name, "StackFallbackAllocator")) return "std.heap.StackFallbackAllocator";
                if (std.mem.eql(u8, name, "ArrayList") or std.mem.eql(u8, name, "ArrayListUnmanaged")) return "std.ArrayList";
                if (std.mem.eql(u8, name, "AutoHashMap") or std.mem.eql(u8, name, "StringHashMap") or std.mem.eql(u8, name, "HashMap")) return "std.HashMap";
                if (std.mem.eql(u8, name, "BufMap")) return "std.BufMap";
                if (std.mem.eql(u8, name, "BufSet")) return "std.BufSet";
            },
            .field_call => {
                const fc = zir.extraData(Zir.Inst.FieldCall, data.pl_node.payload_index);
                const name = zir.nullTerminatedString(fc.data.field_name_start);
                if (std.mem.eql(u8, name, "ArrayList") or std.mem.eql(u8, name, "ArrayListUnmanaged") or std.mem.eql(u8, name, "Aligned") or std.mem.eql(u8, name, "AlignedManaged")) {
                    return "std.ArrayList";
                }
                if (std.mem.eql(u8, name, "StackFallbackAllocator")) return "std.heap.StackFallbackAllocator";
                if (std.mem.eql(u8, name, "AutoHashMap") or std.mem.eql(u8, name, "StringHashMap") or std.mem.eql(u8, name, "HashMap")) return "std.HashMap";
                const args_len = fc.data.flags.args_len;
                if (args_len > 0) {
                    const final_off = zir.extra[fc.end + args_len - 1];
                    const args_body = zir.bodySlice(fc.end + args_len, final_off - args_len);
                    if (zirFieldBodyNonSendName(zcu, zir, args_body, ns, depth + 1)) |n| return n;
                }
            },
            .decl_val, .decl_ref => {
                const name = data.str_tok.get(zir.*);
                if (ns) |ns_idx| {
                    if (lookupNavInNamespaceChain(zcu, ns_idx, name)) |nav| {
                        if (zcu.intern_pool.getNav(nav).resolved) |r| {
                            if (r.type == .type_type and r.value != .none and !zcu.intern_pool.isUndef(r.value)) {
                                if (isNonSendType(.fromInterned(r.value), zcu, depth + 1)) |n| return n;
                            }
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

pub fn isNonSendType(ty: Type, zcu: *Zcu, depth: u8) ?[]const u8 {
    if (depth >= 10) return null;
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u)) return null;
    const ip = &zcu.intern_pool;
    switch (u.zigTypeTag(zcu)) {
        .pointer => {
            const child = u.childType(zcu);
            if (isPoisonOrNone(child)) return null;
            if (child.zigTypeTag(zcu) == .@"fn" or child.zigTypeTag(zcu) == .@"opaque") return null;
            return isNonSendType(child, zcu, depth + 1);
        },
        .array, .vector => return isNonSendType(u.childType(zcu), zcu, depth + 1),
        .@"struct" => {
            if (u.isTuple(zcu)) {
                const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                for (tuple.types.get(ip)) |fty_ip| {
                    if (isNonSendType(.fromInterned(fty_ip), zcu, depth + 1)) |name| return name;
                }
                return null;
            }
            if (structFqn(u, zcu)) |fqn| {
                if (isNonSendStructFqn(fqn)) |name| return name;
            }
            const st = ip.loadStructType(u.toIntern());
            if (st.layout == .@"packed") return null;
            if (structFieldsAreResolved(st, ip)) {
                for (st.field_types.get(ip)) |fty_ip| {
                    if (isNonSendType(.fromInterned(fty_ip), zcu, depth + 1)) |name| return name;
                }
                return null;
            }
            // Lazy struct without layout: inspect ZIR struct_decl field type bodies directly
            if (st.zir_index.resolveFull(ip)) |res| {
                const file = zcu.fileByIndex(res.file);
                if (file.zir) |*zir| {
                    const t = zir.instructions.items(.tag)[@backingInt(res.inst)];
                    const d = zir.instructions.items(.data)[@backingInt(res.inst)];
                    if (t == .extended and d.extended.opcode == .struct_decl) {
                        var it = zir.getStructDecl(res.inst).iterateFields();
                        while (it.next()) |field| {
                            if (zirFieldBodyNonSendName(zcu, zir, field.type_body, st.namespace, depth + 1)) |name| {
                                return name;
                            }
                        }
                    }
                }
            }
            return null;
        },
        .@"union" => {
            const union_obj = ip.loadUnionType(u.toIntern());
            if (union_obj.layout == .@"packed") return null;
            if (unionFieldsAreResolved(union_obj, ip)) {
                for (union_obj.field_types.get(ip)) |fty_ip| {
                    if (isNonSendType(.fromInterned(fty_ip), zcu, depth + 1)) |name| return name;
                }
                return null;
            }
            if (union_obj.zir_index.resolveFull(ip)) |res| {
                const file = zcu.fileByIndex(res.file);
                if (file.zir) |*zir| {
                    const t = zir.instructions.items(.tag)[@backingInt(res.inst)];
                    const d = zir.instructions.items(.data)[@backingInt(res.inst)];
                    if (t == .extended and d.extended.opcode == .union_decl) {
                        var it = zir.getUnionDecl(res.inst).iterateFields();
                        while (it.next()) |field| {
                            if (field.type_body) |tb| {
                                if (zirFieldBodyNonSendName(zcu, zir, tb, union_obj.namespace, depth + 1)) |name| {
                                    return name;
                                }
                            }
                        }
                    }
                }
            }
            return null;
        },
        else => return null,
    }
}

pub fn typeHasMutablePtr(zcu: *Zcu, ty: Type, depth: u8) bool {
    if (depth >= 8) return false;
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u)) return false;
    const ip = &zcu.intern_pool;
    switch (u.zigTypeTag(zcu)) {
        .pointer => {
            const child = u.childType(zcu);
            if (isPoisonOrNone(child)) return u.ptrIsMutable(zcu);
            const ctag = child.zigTypeTag(zcu);
            if (ctag == .@"fn" or ctag == .@"opaque") return false;
            if (u.ptrIsMutable(zcu)) {
                return !isSynchronizedType(child, zcu, 0);
            }
            // *const T still provides interior mutability if T contains mutable pointer fields
            if (isSynchronizedType(child, zcu, 0)) return false;
            return typeHasMutablePtr(zcu, child, depth + 1);
        },
        .array, .vector => return typeHasMutablePtr(zcu, u.childType(zcu), depth + 1),
        .@"struct" => {
            if (u.isTuple(zcu)) {
                const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                for (tuple.types.get(ip)) |fty_ip| {
                    if (typeHasMutablePtr(zcu, .fromInterned(fty_ip), depth + 1)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(u.toIntern());
            if (st.layout == .@"packed") return false;
            if (isSynchronizedType(u, zcu, 0)) return false;
            if (structFieldsAreResolved(st, ip)) {
                for (st.field_types.get(ip)) |fty_ip| {
                    if (typeHasMutablePtr(zcu, .fromInterned(fty_ip), depth + 1)) return true;
                }
                return false;
            }
            if (st.zir_index.resolveFull(ip)) |res| {
                const file = zcu.fileByIndex(res.file);
                if (file.zir) |*zir| {
                    if (zir.instructions.items(.tag)[@backingInt(res.inst)] == .extended and
                        zir.instructions.items(.data)[@backingInt(res.inst)].extended.opcode == .struct_decl)
                    {
                        const sc: ScopeRef = .{ .zcu_ns = st.namespace };
                        var it = zir.getStructDecl(res.inst).iterateFields();
                        while (it.next()) |field| {
                            if (zirBodyHasMutablePtrType(zcu, res.file, zir, field.type_body, &sc, depth + 1)) return true;
                        }
                    }
                }
            }
            return false;
        },
        .@"union" => {
            const union_obj = ip.loadUnionType(u.toIntern());
            if (union_obj.layout == .@"packed") return false;
            if (unionFieldsAreResolved(union_obj, ip)) {
                for (union_obj.field_types.get(ip)) |fty_ip| {
                    if (typeHasMutablePtr(zcu, .fromInterned(fty_ip), depth + 1)) return true;
                }
                return false;
            }
            if (union_obj.zir_index.resolveFull(ip)) |res| {
                const file = zcu.fileByIndex(res.file);
                if (file.zir) |*zir| {
                    if (zir.instructions.items(.tag)[@backingInt(res.inst)] == .extended and
                        zir.instructions.items(.data)[@backingInt(res.inst)].extended.opcode == .union_decl)
                    {
                        const sc: ScopeRef = .{ .zcu_ns = union_obj.namespace };
                        var it = zir.getUnionDecl(res.inst).iterateFields();
                        while (it.next()) |field| {
                            if (field.type_body) |tb| {
                                if (zirBodyHasMutablePtrType(zcu, res.file, zir, tb, &sc, depth + 1)) return true;
                            }
                        }
                    }
                }
            }
            return false;
        },
        else => return false,
    }
}

fn typeContainsFnPtr(ty: Type, zcu: *const Zcu, depth: u8) bool {
    if (depth >= 8) return true;
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u)) return false;
    const ip = &zcu.intern_pool;
    switch (u.zigTypeTag(zcu)) {
        .@"fn" => return true,
        .pointer => {
            const child = u.childType(zcu);
            if (isPoisonOrNone(child)) return true;
            if (child.zigTypeTag(zcu) == .@"fn") return true;
            return typeContainsFnPtr(child, zcu, depth + 1);
        },
        .array, .vector => return typeContainsFnPtr(u.childType(zcu), zcu, depth + 1),
        .@"struct" => {
            if (u.isTuple(zcu)) {
                const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                for (tuple.types.get(ip)) |fty_ip| {
                    if (typeContainsFnPtr(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(u.toIntern());
            if (st.layout == .@"packed") return false;
            if (!structFieldsAreResolved(st, ip)) return true;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeContainsFnPtr(.fromInterned(fty_ip), zcu, depth + 1)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(u.toIntern());
            if (un.layout == .@"packed") return false;
            if (!unionFieldsAreResolved(un, ip)) return true;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeContainsFnPtr(.fromInterned(fty_ip), zcu, depth + 1)) return true;
            }
            return false;
        },
        else => return false,
    }
}

pub fn resolveFuncIp(zcu: *const Zcu, ip_idx: InternPool.Index) ?InternPool.Index {
    if (ip_idx == .none) return null;
    const ip = &zcu.intern_pool;
    return switch (ip.indexToKey(ip_idx)) {
        .func => ip_idx,
        .ptr => blk: {
            const nav = Value.fromInterned(ip_idx).pointerNav(zcu) orelse break :blk null;
            const r = ip.getNav(nav).resolved orelse break :blk null;
            if (r.value != .none and ip.indexToKey(r.value) == .func) break :blk r.value;
            break :blk null;
        },
        else => null,
    };
}

pub fn funcNamespace(zcu: *const Zcu, func_ip: InternPool.Index) ?Zcu.Namespace.Index {
    const ip = &zcu.intern_pool;
    const func_info = zcu.funcInfo(func_ip);
    const nav_obj = ip.getNav(func_info.owner_nav);
    if (nav_obj.analysis) |a| return a.namespace;
    if (func_info.generic_owner != .none) {
        const go_nav = ip.funcDeclInfo(func_info.generic_owner).owner_nav;
        if (ip.getNav(go_nav).analysis) |a| return a.namespace;
    }
    return null;
}

fn lookupNavInNamespaceChain(zcu: *Zcu, start_ns: Zcu.Namespace.Index, name: []const u8) ?InternPool.Nav.Index {
    const ip = &zcu.intern_pool;
    var cur_ns: ?Zcu.Namespace.Index = start_ns;
    var guard: usize = 0;
    while (cur_ns) |ns_idx| : (guard += 1) {
        if (guard >= 32) break;
        const ns = zcu.namespacePtr(ns_idx);
        for (ns.pub_decls.keys()) |nav| {
            if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), name)) return nav;
        }
        for (ns.priv_decls.keys()) |nav| {
            if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), name)) return nav;
        }
        cur_ns = ns.parent.unwrap();
    }
    return null;
}

fn lookupNavInSingleNamespace(zcu: *Zcu, ns_idx: Zcu.Namespace.Index, name: []const u8) ?InternPool.Nav.Index {
    const ip = &zcu.intern_pool;
    const ns = zcu.namespacePtr(ns_idx);
    for (ns.pub_decls.keys()) |nav| {
        if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), name)) return nav;
    }
    for (ns.priv_decls.keys()) |nav| {
        if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), name)) return nav;
    }
    return null;
}

pub const ZirDeclRef = struct {
    file: Zcu.File.Index,
    inst: Zir.Inst.Index,
    parent_scope: *const ScopeRef,
};

pub const DeclTarget = union(enum) {
    nav: InternPool.Nav.Index,
    zir_decl: ZirDeclRef,

    pub fn nameSlice(self: DeclTarget, zcu: *const Zcu) []const u8 {
        const ip = &zcu.intern_pool;
        switch (self) {
            .nav => |nav| return ip.getNav(nav).name.toSlice(ip),
            .zir_decl => |zd| {
                const zir = &zcu.fileByIndex(zd.file).zir.?;
                return zir.nullTerminatedString(zir.getDeclaration(zd.inst).name);
            },
        }
    }
};

pub const ScopeRef = union(enum) {
    zcu_ns: Zcu.Namespace.Index,
    zir_container: struct {
        file: Zcu.File.Index,
        decls: []const Zir.Inst.Index,
        parent: ?*const ScopeRef,
    },
};

fn lookupInZirDecls(zcu: *const Zcu, file_idx: Zcu.File.Index, decls: []const Zir.Inst.Index, name: []const u8) ?Zir.Inst.Index {
    const file = zcu.fileByIndex(file_idx);
    const zir = if (file.zir) |*z| z else return null;
    const tags = zir.instructions.items(.tag);
    for (decls) |di| {
        if (tags[@backingInt(di)] != .declaration) continue;
        const d = zir.getDeclaration(di);
        if (std.mem.eql(u8, zir.nullTerminatedString(d.name), name)) return di;
    }
    return null;
}

pub fn lookupInScopeSingle(zcu: *Zcu, scope: *const ScopeRef, name: []const u8) ?DeclTarget {
    switch (scope.*) {
        .zcu_ns => |ns_idx| {
            if (lookupNavInSingleNamespace(zcu, ns_idx, name)) |nav| {
                return .{ .nav = nav };
            }
            return null;
        },
        .zir_container => |zc| {
            if (lookupInZirDecls(zcu, zc.file, zc.decls, name)) |di| {
                return .{ .zir_decl = .{ .file = zc.file, .inst = di, .parent_scope = scope } };
            }
            return null;
        },
    }
}

pub fn lookupInScopeChain(zcu: *Zcu, scope: *const ScopeRef, name: []const u8) ?DeclTarget {
    var cur: ?*const ScopeRef = scope;
    var guard: usize = 0;
    while (cur) |sc| : (guard += 1) {
        if (guard >= 32) break;
        switch (sc.*) {
            .zcu_ns => |ns_idx| {
                if (lookupNavInNamespaceChain(zcu, ns_idx, name)) |nav| {
                    return .{ .nav = nav };
                }
                return null;
            },
            .zir_container => |zc| {
                if (lookupInZirDecls(zcu, zc.file, zc.decls, name)) |di| {
                    return .{ .zir_decl = .{ .file = zc.file, .inst = di, .parent_scope = sc } };
                }
                cur = zc.parent;
            },
        }
    }
    return null;
}

fn isSyncTypeBaseName(name: []const u8) bool {
    return std.mem.eql(u8, name, "Mutex") or
        std.mem.eql(u8, name, "RwLock") or
        std.mem.eql(u8, name, "Semaphore") or
        std.mem.eql(u8, name, "ResetEvent") or
        std.mem.eql(u8, name, "Condition") or
        std.mem.eql(u8, name, "Futex");
}

fn zirRefLooksSynchronized(zcu: *Zcu, file_idx: Zcu.File.Index, zir: *const Zir, ref: Zir.Inst.Ref, scope: ?*const ScopeRef, depth: u8) bool {
    if (depth >= 8) return false;
    const inst = ref.toIndexAllowNone() orelse return false;
    const tags = zir.instructions.items(.tag);
    const datas = zir.instructions.items(.data);
    const idx = @backingInt(inst);
    const tag = tags[idx];
    const data = datas[idx];
    switch (tag) {
        .as_node, .as_shift_operand => {
            const as_d = zir.extraData(Zir.Inst.As, data.pl_node.payload_index).data;
            return zirRefLooksSynchronized(zcu, file_idx, zir, as_d.dest_type, scope, depth + 1) or
                zirRefLooksSynchronized(zcu, file_idx, zir, as_d.operand, scope, depth + 1);
        },
        .struct_init_empty => return zirRefLooksSynchronized(zcu, file_idx, zir, data.un_node.operand, scope, depth + 1),
        .struct_init, .struct_init_ref => {
            const ex = zir.extraData(Zir.Inst.StructInit, data.pl_node.payload_index);
            if (ex.data.fields_len == 0) return false;
            const item = zir.extraData(Zir.Inst.StructInit.Item, ex.end).data;
            const ft_idx = @backingInt(item.field_type);
            if (tags[ft_idx] == .struct_init_field_type) {
                const ft = zir.extraData(Zir.Inst.FieldType, datas[ft_idx].pl_node.payload_index).data;
                return zirRefLooksSynchronized(zcu, file_idx, zir, ft.container_type, scope, depth + 1);
            }
            return false;
        },
        .field_ptr_load, .field_ptr => {
            const f = zir.extraData(Zir.Inst.Field, data.pl_node.payload_index).data;
            const name = zir.nullTerminatedString(f.field_name_start);
            if (std.mem.eql(u8, name, "Value") or isSyncTypeBaseName(name)) {
                if (f.lhs.toIndexAllowNone()) |li| {
                    const ltag = tags[@backingInt(li)];
                    if (ltag == .field_ptr_load or ltag == .field_ptr) {
                        const lf = zir.extraData(Zir.Inst.Field, datas[@backingInt(li)].pl_node.payload_index).data;
                        const lname = zir.nullTerminatedString(lf.field_name_start);
                        if (std.mem.eql(u8, name, "Value") and std.mem.eql(u8, lname, "atomic")) return true;
                        if (isSyncTypeBaseName(name) and (std.mem.eql(u8, lname, "atomic") or std.mem.eql(u8, lname, "Io") or std.mem.eql(u8, lname, "Thread"))) return true;
                    } else if (ltag == .decl_val or ltag == .decl_ref) {
                        const lname = datas[@backingInt(li)].str_tok.get(zir.*);
                        if (std.mem.eql(u8, name, "Value") and std.mem.eql(u8, lname, "atomic")) return true;
                        if (isSyncTypeBaseName(name) and (std.mem.eql(u8, lname, "atomic") or std.mem.eql(u8, lname, "Io") or std.mem.eql(u8, lname, "Thread"))) return true;
                    }
                }
            }
            if (resolveZirTypeInstTarget(zcu, file_idx, zir, inst, scope, 0)) |target| {
                return targetLooksSynchronized(zcu, target, depth + 1);
            }
            return false;
        },
        .field_call => {
            const fc = zir.extraData(Zir.Inst.FieldCall, data.pl_node.payload_index).data;
            const name = zir.nullTerminatedString(fc.field_name_start);
            if (std.mem.eql(u8, name, "Value")) {
                if (fc.obj_ptr.toIndexAllowNone()) |oi| {
                    if (tags[@backingInt(oi)] == .field_ptr_load or tags[@backingInt(oi)] == .field_ptr) {
                        const lf = zir.extraData(Zir.Inst.Field, datas[@backingInt(oi)].pl_node.payload_index).data;
                        if (std.mem.eql(u8, zir.nullTerminatedString(lf.field_name_start), "atomic")) return true;
                    } else if (tags[@backingInt(oi)] == .decl_val or tags[@backingInt(oi)] == .decl_ref) {
                        if (std.mem.eql(u8, datas[@backingInt(oi)].str_tok.get(zir.*), "atomic")) return true;
                    }
                }
            }
            if (std.mem.eql(u8, name, "init")) {
                return zirRefLooksSynchronized(zcu, file_idx, zir, fc.obj_ptr, scope, depth + 1);
            }
            return false;
        },
        .call => {
            const c = zir.extraData(Zir.Inst.Call, data.pl_node.payload_index).data;
            return zirRefLooksSynchronized(zcu, file_idx, zir, c.callee, scope, depth + 1);
        },
        .block, .block_inline => {
            const ex = zir.extraData(Zir.Inst.Block, data.pl_node.payload_index);
            return zirBlockBreaksLookSynchronized(zcu, file_idx, zir, inst, zir.bodySlice(ex.end, ex.data.body_len), scope, depth + 1);
        },
        .block_comptime => {
            const ex = zir.extraData(Zir.Inst.BlockComptime, data.pl_node.payload_index);
            return zirBlockBreaksLookSynchronized(zcu, file_idx, zir, inst, zir.bodySlice(ex.end, ex.data.body_len), scope, depth + 1);
        },
        .decl_val, .decl_ref => {
            const name = data.str_tok.get(zir.*);
            if (scope) |sc| {
                if (lookupInScopeChain(zcu, sc, name)) |target| {
                    return targetLooksSynchronized(zcu, target, depth + 1);
                }
            }
            return false;
        },
        else => return false,
    }
}

fn zirBlockBreaksLookSynchronized(
    zcu: *Zcu,
    file_idx: Zcu.File.Index,
    zir: *const Zir,
    target_block: Zir.Inst.Index,
    body: []const Zir.Inst.Index,
    scope: ?*const ScopeRef,
    depth: u8,
) bool {
    if (depth >= 8) return false;
    const tags = zir.instructions.items(.tag);
    const datas = zir.instructions.items(.data);
    var saw_any = false;
    for (body) |inst| {
        const idx = @backingInt(inst);
        const tag = tags[idx];
        const data = datas[idx];
        switch (tag) {
            .@"break", .break_inline => {
                const b_target = zir.extraData(Zir.Inst.Break, data.@"break".payload_index).data.block_inst;
                if (b_target == target_block) {
                    if (!zirRefLooksSynchronized(zcu, file_idx, zir, data.@"break".operand, scope, depth + 1)) return false;
                    saw_any = true;
                }
            },
            .condbr, .condbr_inline => {
                const ex = zir.extraData(Zir.Inst.CondBr, data.pl_node.payload_index);
                const tb = zir.bodySlice(ex.end, ex.data.then_body_len);
                const eb = zir.bodySlice(ex.end + tb.len, ex.data.else_body_len);
                if (zirBlockBreaksLookSynchronized(zcu, file_idx, zir, target_block, tb, scope, depth + 1)) saw_any = true else return false;
                if (zirBlockBreaksLookSynchronized(zcu, file_idx, zir, target_block, eb, scope, depth + 1)) saw_any = true else return false;
            },
            else => {},
        }
    }
    return saw_any;
}

fn targetLooksSynchronized(zcu: *Zcu, target: DeclTarget, depth: u8) bool {
    if (depth >= 8) return false;
    const ip = &zcu.intern_pool;
    switch (target) {
        .nav => |tnav| {
            if (ip.getNav(tnav).resolved) |r| {
                if (r.value != .none and r.type == .type_type and !ip.isUndef(r.value)) {
                    return isSynchronizedType(.fromInterned(r.value), zcu, 0);
                }
                const rty: Type = .fromInterned(r.type);
                if (!isPoisonOrNone(rty) and rty.zigTypeTag(zcu) != .type and rty.zigTypeTag(zcu) != .@"fn") {
                    return isSynchronizedType(rty, zcu, 0);
                }
                return false;
            } else if (ip.getNav(tnav).analysis) |ta| {
                if (ta.zir_index.resolveFull(ip)) |tres| {
                    if (zcu.fileByIndex(tres.file).zir) |*tzir| {
                        if (tzir.instructions.items(.tag)[@backingInt(tres.inst)] == .declaration) {
                            const tdecl = tzir.getDeclaration(tres.inst);
                            if (tdecl.kind == .@"const") {
                                const nsc: ScopeRef = .{ .zcu_ns = ta.namespace };
                                if (tdecl.type_body) |ttb| {
                                    return zirBodyLooksSynchronized(zcu, tres.file, tzir, ttb, &nsc, depth + 1);
                                }
                                if (tdecl.value_body) |tvb| {
                                    return zirBodyLooksSynchronized(zcu, tres.file, tzir, tvb, &nsc, depth + 1);
                                }
                            }
                        }
                    }
                }
            }
            return false;
        },
        .zir_decl => |zd| {
            if (zcu.fileByIndex(zd.file).zir) |*tzir| {
                const tdecl = tzir.getDeclaration(zd.inst);
                if (tdecl.kind == .@"const") {
                    if (tdecl.type_body) |ttb| {
                        return zirBodyLooksSynchronized(zcu, zd.file, tzir, ttb, zd.parent_scope, depth + 1);
                    }
                    if (tdecl.value_body) |tvb| {
                        return zirBodyLooksSynchronized(zcu, zd.file, tzir, tvb, zd.parent_scope, depth + 1);
                    }
                }
            }
            return false;
        },
    }
}

pub fn argBodyResultRef(zir: *const Zir, arg_body: []const Zir.Inst.Index) Zir.Inst.Ref {
    if (arg_body.len == 0) return .none;
    const last_inst = arg_body[arg_body.len - 1];
    const tags = zir.instructions.items(.tag);
    const datas = zir.instructions.items(.data);
    if (tags[@backingInt(last_inst)] == .break_inline) {
        return datas[@backingInt(last_inst)].@"break".operand;
    }
    return last_inst.toRef();
}

fn zirBodyLooksSynchronized(zcu: *Zcu, file_idx: Zcu.File.Index, zir: *const Zir, body: []const Zir.Inst.Index, scope: ?*const ScopeRef, depth: u8) bool {
    if (depth >= 8 or body.len == 0) return false;
    const res_ref = argBodyResultRef(zir, body);
    return zirRefLooksSynchronized(zcu, file_idx, zir, res_ref, scope, depth);
}

pub fn targetHasMutablePtrType(zcu: *Zcu, target: DeclTarget, depth: u8) bool {
    if (depth >= 8) return false;
    const ip = &zcu.intern_pool;
    switch (target) {
        .nav => |nav| {
            const nav_obj = ip.getNav(nav);
            if (nav_obj.resolved) |r| {
                if (r.type == .type_type and r.value != .none and !ip.isUndef(r.value)) {
                    return typeHasMutablePtr(zcu, .fromInterned(r.value), depth);
                }
                return false;
            }
            const a = nav_obj.analysis orelse return false;
            const res = a.zir_index.resolveFull(ip) orelse return false;
            const file = zcu.fileByIndex(res.file);
            const zir = if (file.zir) |*z| z else return false;
            if (zir.instructions.items(.tag)[@backingInt(res.inst)] != .declaration) return false;
            const decl = zir.getDeclaration(res.inst);
            if (decl.kind != .@"const") return false;
            const vb = decl.value_body orelse return false;
            const sc: ScopeRef = .{ .zcu_ns = a.namespace };
            return zirBodyHasMutablePtrType(zcu, res.file, zir, vb, &sc, depth);
        },
        .zir_decl => |zd| {
            const file = zcu.fileByIndex(zd.file);
            const zir = if (file.zir) |*z| z else return false;
            if (zir.instructions.items(.tag)[@backingInt(zd.inst)] != .declaration) return false;
            const decl = zir.getDeclaration(zd.inst);
            if (decl.kind != .@"const") return false;
            const vb = decl.value_body orelse return false;
            return zirBodyHasMutablePtrType(zcu, zd.file, zir, vb, zd.parent_scope, depth);
        },
    }
}

fn resolveZirTypeInstTarget(
    zcu: *Zcu,
    file_idx: Zcu.File.Index,
    zir: *const Zir,
    inst: Zir.Inst.Index,
    scope: ?*const ScopeRef,
    depth: u8,
) ?DeclTarget {
    if (depth >= 8) return null;
    const sc = scope orelse return null;
    const tags = zir.instructions.items(.tag);
    const datas = zir.instructions.items(.data);
    const idx = @backingInt(inst);
    switch (tags[idx]) {
        .decl_val, .decl_ref => {
            const name = datas[idx].str_tok.get(zir.*);
            return lookupInScopeChain(zcu, sc, name);
        },
        .field_ptr, .field_ptr_load => {
            const f = zir.extraData(Zir.Inst.Field, datas[idx].pl_node.payload_index).data;
            const lhs_i = f.lhs.toIndexAllowNone() orelse return null;
            const lhs_target = resolveZirTypeInstTarget(zcu, file_idx, zir, lhs_i, scope, depth + 1) orelse return null;
            const ip = &zcu.intern_pool;
            const fname = zir.nullTerminatedString(f.field_name_start);
            switch (lhs_target) {
                .nav => |nav| {
                    const nav_obj = ip.getNav(nav);
                    if (nav_obj.resolved) |r| {
                        if (r.value != .none and r.type == .type_type and !ip.isUndef(r.value)) {
                            if (Type.fromInterned(r.value).getNamespace(zcu).unwrap()) |ns| {
                                const sub_sc: ScopeRef = .{ .zcu_ns = ns };
                                return lookupInScopeSingle(zcu, &sub_sc, fname);
                            }
                        }
                        return null;
                    }
                    const a = nav_obj.analysis orelse return null;
                    const res = a.zir_index.resolveFull(ip) orelse return null;
                    const tz_file = zcu.fileByIndex(res.file);
                    const tzir = if (tz_file.zir) |*z| z else return null;
                    if (tzir.instructions.items(.tag)[@backingInt(res.inst)] != .declaration) return null;
                    const vb = tzir.getDeclaration(res.inst).value_body orelse return null;
                    const ltags = tzir.instructions.items(.tag);
                    const ldatas = tzir.instructions.items(.data);
                    for (vb) |vi| {
                        if (ltags[@backingInt(vi)] == .extended) {
                            const dl: ?[]const Zir.Inst.Index = switch (ldatas[@backingInt(vi)].extended.opcode) {
                                .struct_decl => tzir.getStructDecl(vi).decls,
                                .union_decl => tzir.getUnionDecl(vi).decls,
                                .enum_decl => tzir.getEnumDecl(vi).decls,
                                .opaque_decl => tzir.getOpaqueDecl(vi).decls,
                                else => null,
                            };
                            if (dl) |decls| {
                                if (lookupInZirDecls(zcu, res.file, decls, fname)) |di| {
                                    // Pass namespace scope for parent resolution if needed
                                    return .{ .zir_decl = .{ .file = res.file, .inst = di, .parent_scope = sc } };
                                }
                            }
                        }
                    }
                    return null;
                },
                .zir_decl => |zd| {
                    const tz_file = zcu.fileByIndex(zd.file);
                    const tzir = if (tz_file.zir) |*z| z else return null;
                    if (tzir.instructions.items(.tag)[@backingInt(zd.inst)] != .declaration) return null;
                    const vb = tzir.getDeclaration(zd.inst).value_body orelse return null;
                    const ltags = tzir.instructions.items(.tag);
                    const ldatas = tzir.instructions.items(.data);
                    for (vb) |vi| {
                        if (ltags[@backingInt(vi)] == .extended) {
                            const dl: ?[]const Zir.Inst.Index = switch (ldatas[@backingInt(vi)].extended.opcode) {
                                .struct_decl => tzir.getStructDecl(vi).decls,
                                .union_decl => tzir.getUnionDecl(vi).decls,
                                .enum_decl => tzir.getEnumDecl(vi).decls,
                                .opaque_decl => tzir.getOpaqueDecl(vi).decls,
                                else => null,
                            };
                            if (dl) |decls| {
                                if (lookupInZirDecls(zcu, zd.file, decls, fname)) |di| {
                                    return .{ .zir_decl = .{ .file = zd.file, .inst = di, .parent_scope = zd.parent_scope } };
                                }
                            }
                        }
                    }
                    return null;
                },
            }
        },
        else => return null,
    }
}

fn zirBodyHasMutablePtrType(
    zcu: *Zcu,
    file_idx: Zcu.File.Index,
    zir: *const Zir,
    body: []const Zir.Inst.Index,
    scope: ?*const ScopeRef,
    depth: u8,
) bool {
    if (depth >= 8) return false;
    if (zirBodyLooksSynchronized(zcu, file_idx, zir, body, scope, 0)) return false;
    const tags = zir.instructions.items(.tag);
    const datas = zir.instructions.items(.data);
    for (body) |inst| {
        const idx = @backingInt(inst);
        const tag = tags[idx];
        const data = datas[idx];
        switch (tag) {
            .ptr_type => {
                const pt_d = data.ptr_type;
                if (pt_d.flags.is_mutable) return true;
            },
            .decl_val, .decl_ref => {
                const name = data.str_tok.get(zir.*);
                if (scope) |sc| {
                    if (lookupInScopeChain(zcu, sc, name)) |target| {
                        if (targetHasMutablePtrType(zcu, target, depth + 1)) return true;
                    }
                }
            },
            .field_ptr, .field_ptr_load => {
                if (resolveZirTypeInstTarget(zcu, file_idx, zir, inst, scope, 0)) |target| {
                    if (targetHasMutablePtrType(zcu, target, depth + 1)) return true;
                }
            },
            .extended => {
                const ext = data.extended;
                if (ext.opcode == .struct_decl) {
                    const sd = zir.getStructDecl(inst);
                    const sub_sc: ScopeRef = .{ .zir_container = .{
                        .file = file_idx,
                        .decls = sd.decls,
                        .parent = scope,
                    } };
                    var it = sd.iterateFields();
                    while (it.next()) |field| {
                        if (zirBodyHasMutablePtrType(zcu, file_idx, zir, field.type_body, &sub_sc, depth + 1)) return true;
                    }
                } else if (ext.opcode == .union_decl) {
                    const ud = zir.getUnionDecl(inst);
                    const sub_sc: ScopeRef = .{ .zir_container = .{
                        .file = file_idx,
                        .decls = ud.decls,
                        .parent = scope,
                    } };
                    var it = ud.iterateFields();
                    while (it.next()) |field| {
                        if (field.type_body) |tb| {
                            if (zirBodyHasMutablePtrType(zcu, file_idx, zir, tb, &sub_sc, depth + 1)) return true;
                        }
                    }
                }
            },
            .block, .block_inline => {
                const ex = zir.extraData(Zir.Inst.Block, data.pl_node.payload_index);
                if (zirBodyHasMutablePtrType(zcu, file_idx, zir, zir.bodySlice(ex.end, ex.data.body_len), scope, depth + 1)) return true;
            },
            .block_comptime => {
                const ex = zir.extraData(Zir.Inst.BlockComptime, data.pl_node.payload_index);
                if (zirBodyHasMutablePtrType(zcu, file_idx, zir, zir.bodySlice(ex.end, ex.data.body_len), scope, depth + 1)) return true;
            },
            else => {},
        }
    }
    return false;
}

fn zirBodyRefersUnsyncGlobalRef(zcu: *Zcu, zir: *const Zir, body: []const Zir.Inst.Index, scope: *const ScopeRef) bool {
    const tags = zir.instructions.items(.tag);
    const datas = zir.instructions.items(.data);
    for (body) |inst| {
        if (tags[@backingInt(inst)] == .decl_ref) {
            const name = datas[@backingInt(inst)].str_tok.get(zir.*);
            if (lookupInScopeChain(zcu, scope, name)) |t| {
                if (isTargetUnsyncGlobalVar(zcu, t)) return true;
            }
        }
    }
    return false;
}

pub fn isTargetUnsyncGlobalVar(zcu: *Zcu, target: DeclTarget) bool {
    const ip = &zcu.intern_pool;
    switch (target) {
        .nav => |nav| {
            const nav_obj = ip.getNav(nav);
            if (nav_obj.resolved) |r| {
                if (r.@"const" or r.@"threadlocal") return false;
                const ty: Type = .fromInterned(r.type);
                if (isPoisonOrNone(ty)) return false;
                if (ty.zigTypeTag(zcu) == .@"fn" or ty.zigTypeTag(zcu) == .type) return false;
                if (isSynchronizedType(ty, zcu, 0)) return false;
                return true;
            }
            const a = nav_obj.analysis orelse return false;
            const res = a.zir_index.resolveFull(ip) orelse return false;
            const file = zcu.fileByIndex(res.file);
            const zir = if (file.zir) |*z| z else return false;
            if (zir.instructions.items(.tag)[@backingInt(res.inst)] != .declaration) return false;
            const decl = zir.getDeclaration(res.inst);
            if (decl.kind != .@"var" or decl.is_threadlocal) return false;
            const sc: ScopeRef = .{ .zcu_ns = a.namespace };
            if (decl.type_body) |tb| {
                if (zirBodyLooksSynchronized(zcu, res.file, zir, tb, &sc, 0)) return false;
            } else if (decl.value_body) |vb| {
                if (zirBodyLooksSynchronized(zcu, res.file, zir, vb, &sc, 0)) return false;
            }
            return true;
        },
        .zir_decl => |zd| {
            const file = zcu.fileByIndex(zd.file);
            const zir = if (file.zir) |*z| z else return false;
            if (zir.instructions.items(.tag)[@backingInt(zd.inst)] != .declaration) return false;
            const decl = zir.getDeclaration(zd.inst);
            if (decl.kind != .@"var" or decl.is_threadlocal) return false;
            if (decl.type_body) |tb| {
                if (zirBodyLooksSynchronized(zcu, zd.file, zir, tb, zd.parent_scope, 0)) return false;
            } else if (decl.value_body) |vb| {
                if (zirBodyLooksSynchronized(zcu, zd.file, zir, vb, zd.parent_scope, 0)) return false;
            }
            return true;
        },
    }
}

pub fn isTargetMutableGlobalPtrOrSlice(zcu: *Zcu, target: DeclTarget) bool {
    const ip = &zcu.intern_pool;
    switch (target) {
        .nav => |nav| {
            const nav_obj = ip.getNav(nav);
            if (nav_obj.resolved) |r| {
                if (r.@"threadlocal") return false;
                const ty: Type = .fromInterned(r.type);
                if (isTypedPtrOrSlice(ty, zcu) and isMutablePtrOrSlice(ty, zcu)) {
                    const base_ty = unwrapOptAndErr(ty, zcu);
                    return !isSynchronizedType(base_ty.childType(zcu), zcu, 0);
                }
                return false;
            }
            const a = nav_obj.analysis orelse return false;
            const res = a.zir_index.resolveFull(ip) orelse return false;
            const file = zcu.fileByIndex(res.file);
            const zir = if (file.zir) |*z| z else return false;
            if (zir.instructions.items(.tag)[@backingInt(res.inst)] != .declaration) return false;
            const decl = zir.getDeclaration(res.inst);
            if (decl.is_threadlocal) return false;
            const sc: ScopeRef = .{ .zcu_ns = a.namespace };
            if (decl.type_body) |tb| {
                if (zirBodyLooksSynchronized(zcu, res.file, zir, tb, &sc, 0)) return false;
                if (zirBodyHasMutablePtrType(zcu, res.file, zir, tb, &sc, 0)) return true;
            }
            if (decl.value_body) |vb| {
                if (decl.type_body == null and zirBodyLooksSynchronized(zcu, res.file, zir, vb, &sc, 0)) return false;
                if (decl.kind == .@"const" and zirBodyRefersUnsyncGlobalRef(zcu, zir, vb, &sc)) return true;
            }
            return false;
        },
        .zir_decl => |zd| {
            const file = zcu.fileByIndex(zd.file);
            const zir = if (file.zir) |*z| z else return false;
            if (zir.instructions.items(.tag)[@backingInt(zd.inst)] != .declaration) return false;
            const decl = zir.getDeclaration(zd.inst);
            if (decl.is_threadlocal) return false;
            if (decl.type_body) |tb| {
                if (zirBodyLooksSynchronized(zcu, zd.file, zir, tb, zd.parent_scope, 0)) return false;
                if (zirBodyHasMutablePtrType(zcu, zd.file, zir, tb, zd.parent_scope, 0)) return true;
            }
            if (decl.value_body) |vb| {
                if (decl.type_body == null and zirBodyLooksSynchronized(zcu, zd.file, zir, vb, zd.parent_scope, 0)) return false;
                if (decl.kind == .@"const" and zirBodyRefersUnsyncGlobalRef(zcu, zir, vb, zd.parent_scope)) return true;
            }
            return false;
        },
    }
}

pub fn resolveTargetScope(arena: Allocator, zcu: *Zcu, target: DeclTarget) Allocator.Error!?*const ScopeRef {
    const ip = &zcu.intern_pool;
    switch (target) {
        .nav => |nav| {
            const nav_obj = ip.getNav(nav);
            if (nav_obj.resolved) |r| {
                if (r.value != .none and r.type == .type_type) {
                    if (Type.fromInterned(r.value).getNamespace(zcu).unwrap()) |ns| {
                        const s = try arena.create(ScopeRef);
                        s.* = .{ .zcu_ns = ns };
                        return s;
                    }
                }
                return null;
            }
            const a = nav_obj.analysis orelse return null;
            const res = a.zir_index.resolveFull(ip) orelse return null;
            const file = zcu.fileByIndex(res.file);
            const zir = if (file.zir) |*z| z else return null;
            if (zir.instructions.items(.tag)[@backingInt(res.inst)] != .declaration) return null;
            const decl = zir.getDeclaration(res.inst);
            const vb = decl.value_body orelse return null;
            const parent_s = try arena.create(ScopeRef);
            parent_s.* = .{ .zcu_ns = a.namespace };
            return try containerScopeFromBody(arena, zcu, res.file, zir, vb, parent_s);
        },
        .zir_decl => |zd| {
            const file = zcu.fileByIndex(zd.file);
            const zir = if (file.zir) |*z| z else return null;
            if (zir.instructions.items(.tag)[@backingInt(zd.inst)] != .declaration) return null;
            const decl = zir.getDeclaration(zd.inst);
            const vb = decl.value_body orelse return null;
            return try containerScopeFromBody(arena, zcu, zd.file, zir, vb, zd.parent_scope);
        },
    }
}

fn containerScopeFromBody(
    arena: Allocator,
    zcu: *Zcu,
    file_idx: Zcu.File.Index,
    zir: *const Zir,
    body: []const Zir.Inst.Index,
    parent: *const ScopeRef,
) Allocator.Error!?*const ScopeRef {
    const tags = zir.instructions.items(.tag);
    const datas = zir.instructions.items(.data);
    for (body) |vi| {
        const t = tags[@backingInt(vi)];
        const d = datas[@backingInt(vi)];
        if (t == .extended) {
            const decls: ?[]const Zir.Inst.Index = switch (d.extended.opcode) {
                .struct_decl => zir.getStructDecl(vi).decls,
                .union_decl => zir.getUnionDecl(vi).decls,
                .enum_decl => zir.getEnumDecl(vi).decls,
                .opaque_decl => zir.getOpaqueDecl(vi).decls,
                else => null,
            };
            if (decls) |dl| {
                const s = try arena.create(ScopeRef);
                s.* = .{ .zir_container = .{ .file = file_idx, .decls = dl, .parent = parent } };
                return s;
            }
        } else if (t == .decl_val or t == .decl_ref) {
            const name = d.str_tok.get(zir.*);
            if (lookupInScopeChain(zcu, parent, name)) |alias_t| {
                if (try resolveTargetScope(arena, zcu, alias_t)) |s| return s;
            }
        }
    }
    return null;
}

pub const ZirCalleeTarget = struct {
    key_file: Zcu.File.Index,
    key_inst: Zir.Inst.Index,
    owner_nav: InternPool.Nav.Index,
    func_ip: ?InternPool.Index,
    zir_file: Zcu.File.Index,
    zir_fn_inst: Zir.Inst.Index,
    scope: *const ScopeRef,
};

pub fn resolveTargetToZirFunc(arena: Allocator, zcu: *Zcu, fallback_owner_nav: InternPool.Nav.Index, target: DeclTarget) Allocator.Error!?ZirCalleeTarget {
    return resolveTargetToZirFuncDepth(arena, zcu, fallback_owner_nav, target, 0);
}

fn resolveTargetToZirFuncDepth(arena: Allocator, zcu: *Zcu, fallback_owner_nav: InternPool.Nav.Index, target: DeclTarget, depth: u8) Allocator.Error!?ZirCalleeTarget {
    if (depth >= 8) return null;
    const ip = &zcu.intern_pool;
    switch (target) {
        .nav => |nav| {
            const nav_obj = ip.getNav(nav);
            if (nav_obj.resolved) |r| {
                if (r.value != .none) {
                    if (resolveFuncIp(zcu, r.value)) |fip| {
                        const fi = zcu.funcInfo(fip);
                        const tracked = fi.zirBodyInstUnordered(ip);
                        const res = tracked.resolveFull(ip) orelse return null;
                        const ns = funcNamespace(zcu, fip) orelse return null;
                        const s = try arena.create(ScopeRef);
                        s.* = .{ .zcu_ns = ns };
                        return .{
                            .key_file = res.file,
                            .key_inst = res.inst,
                            .owner_nav = fi.owner_nav,
                            .func_ip = fip,
                            .zir_file = res.file,
                            .zir_fn_inst = res.inst,
                            .scope = s,
                        };
                    }
                }
            }
            const a = nav_obj.analysis orelse return null;
            const res = a.zir_index.resolveFull(ip) orelse return null;
            const file = zcu.fileByIndex(res.file);
            const zir = if (file.zir) |*z| z else return null;
            if (zir.instructions.items(.tag)[@backingInt(res.inst)] != .declaration) return null;
            const decl = zir.getDeclaration(res.inst);
            const vb = decl.value_body orelse return null;
            const tags = zir.instructions.items(.tag);
            for (vb) |vi| {
                const t = tags[@backingInt(vi)];
                if (t == .func or t == .func_inferred or t == .func_fancy) {
                    if (zir.getFnInfo(vi).body.len == 0) return null;
                    const s = try arena.create(ScopeRef);
                    s.* = .{ .zcu_ns = a.namespace };
                    return .{
                        .key_file = res.file,
                        .key_inst = vi,
                        .owner_nav = nav,
                        .func_ip = null,
                        .zir_file = res.file,
                        .zir_fn_inst = vi,
                        .scope = s,
                    };
                }
            }
            const alias_ref = argBodyResultRef(zir, vb);
            if (alias_ref.toIndexAllowNone()) |ai| {
                const sc = try arena.create(ScopeRef);
                sc.* = .{ .zcu_ns = a.namespace };
                if (resolveZirTypeInstTarget(zcu, res.file, zir, ai, sc, 0)) |alias_target| {
                    return resolveTargetToZirFuncDepth(arena, zcu, nav, alias_target, depth + 1);
                }
            }
            return null;
        },
        .zir_decl => |zd| {
            const file = zcu.fileByIndex(zd.file);
            const zir = if (file.zir) |*z| z else return null;
            if (zir.instructions.items(.tag)[@backingInt(zd.inst)] != .declaration) return null;
            const decl = zir.getDeclaration(zd.inst);
            const vb = decl.value_body orelse return null;
            const tags = zir.instructions.items(.tag);
            for (vb) |vi| {
                const t = tags[@backingInt(vi)];
                if (t == .func or t == .func_inferred or t == .func_fancy) {
                    if (zir.getFnInfo(vi).body.len == 0) return null;
                    return .{
                        .key_file = zd.file,
                        .key_inst = vi,
                        .owner_nav = fallback_owner_nav,
                        .func_ip = null,
                        .zir_file = zd.file,
                        .zir_fn_inst = vi,
                        .scope = zd.parent_scope,
                    };
                }
            }
            const alias_ref = argBodyResultRef(zir, vb);
            if (alias_ref.toIndexAllowNone()) |ai| {
                if (resolveZirTypeInstTarget(zcu, zd.file, zir, ai, zd.parent_scope, 0)) |alias_target| {
                    return resolveTargetToZirFuncDepth(arena, zcu, fallback_owner_nav, alias_target, depth + 1);
                }
            }
            return null;
        },
    }
}

fn classifyLockFieldKind(ty: Type, zcu: *const Zcu) ?LockKind {
    if (isPoisonOrNone(ty)) return null;
    const ip = &zcu.intern_pool;
    switch (ty.zigTypeTag(zcu)) {
        .@"enum" => {
            const fqn = ip.loadEnumType(ty.toIntern()).fqn.toSlice(ip);
            if (std.mem.eql(u8, fqn, "atomic.Mutex") or std.mem.endsWith(u8, fqn, ".atomic.Mutex")) {
                return .mutex;
            }
            return null;
        },
        .@"struct" => {
            if (ty.isTuple(zcu)) return null;
            const fqn = structFqn(ty, zcu) orelse return null;
            if (std.mem.eql(u8, fqn, "atomic.Mutex") or std.mem.endsWith(u8, fqn, ".atomic.Mutex") or
                std.mem.eql(u8, fqn, "Io.Mutex") or std.mem.endsWith(u8, fqn, ".Io.Mutex") or
                std.mem.eql(u8, fqn, "Thread.Mutex") or std.mem.endsWith(u8, fqn, ".Thread.Mutex"))
            {
                return .mutex;
            }
            if (std.mem.eql(u8, fqn, "Io.RwLock") or std.mem.endsWith(u8, fqn, ".Io.RwLock") or
                std.mem.eql(u8, fqn, "Thread.RwLock") or std.mem.endsWith(u8, fqn, ".Thread.RwLock"))
            {
                return .rwlock;
            }
            return null;
        },
        else => return null,
    }
}

fn isStdIoHandleType(ty: Type, zcu: *const Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u) or u.zigTypeTag(zcu) != .@"struct") return false;
    const ip = &zcu.intern_pool;
    const st = ip.loadStructType(u.toIntern());
    const fqn = st.fqn.toSlice(ip);
    if (!std.mem.eql(u8, fqn, "Io") and !std.mem.endsWith(u8, fqn, ".Io")) return false;
    const zir_res = st.zir_index.resolveFull(ip) orelse return false;
    return zcu.fileByIndex(zir_res.file).mod == zcu.std_mod;
}

fn isIoLockFieldType(ty: Type, zcu: *const Zcu) bool {
    const fqn = structFqn(ty, zcu) orelse return false;
    return std.mem.eql(u8, fqn, "Io.Mutex") or std.mem.endsWith(u8, fqn, ".Io.Mutex") or
        std.mem.eql(u8, fqn, "Io.RwLock") or std.mem.endsWith(u8, fqn, ".Io.RwLock");
}

fn isAtomicValueLockCandidate(ty: Type, zcu: *const Zcu) bool {
    if (isPoisonOrNone(ty) or ty.zigTypeTag(zcu) != .@"struct" or ty.isTuple(zcu)) return false;
    const fqn = structFqn(ty, zcu) orelse return false;
    if (!fqnMatchesPrefix(fqn, "atomic.Value(")) return false;
    const ip = &zcu.intern_pool;
    const st = ip.loadStructType(ty.toIntern());
    if (!structFieldsAreResolved(st, ip) or st.field_types.len != 1) return false;
    const raw_ty: Type = .fromInterned(st.field_types.get(ip)[0]);
    if (isPoisonOrNone(raw_ty)) return false;
    return switch (raw_ty.zigTypeTag(zcu)) {
        .int, .bool, .@"enum" => true,
        else => false,
    };
}

pub fn verifyLockGuardedStruct(
    arena: Allocator,
    zcu: *Zcu,
    fallback_owner_nav: InternPool.Nav.Index,
    lock_guarded_cache: *std.AutoHashMapUnmanaged(InternPool.Index, ?LockGuardedInfo),
    ty: Type,
) ?LockGuardedInfo {
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u) or u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const u_ip = u.toIntern();
    if (lock_guarded_cache.get(u_ip)) |cached| return cached;

    // Cycle guard before analyzing methods
    lock_guarded_cache.put(arena, u_ip, null) catch return null;

    if (isSynchronizedType(u, zcu, 0)) return null;
    const ip = &zcu.intern_pool;
    const st = ip.loadStructType(u_ip);
    if (st.is_reified or st.layout == .@"packed" or !structFieldsAreResolved(st, ip)) return null;
    const zir_res = st.zir_index.resolveFull(ip) orelse return null;
    const decl_file = zcu.fileByIndex(zir_res.file);
    const decl_zir = if (decl_file.zir) |*z| z else return null;
    if (decl_zir.instructions.items(.tag)[@backingInt(zir_res.inst)] != .extended or
        decl_zir.instructions.items(.data)[@backingInt(zir_res.inst)].extended.opcode != .struct_decl)
    {
        return null;
    }

    const fnames = st.field_names.get(ip);
    const ftypes = st.field_types.get(ip);
    if (fnames.len != ftypes.len or ftypes.len == 0) return null;

    const MutexCand = struct { name: []const u8, idx: u32, kind: LockKind, is_io: bool };
    const AtomicCand = struct { name: []const u8, idx: u32 };
    var mutex_cands: std.ArrayList(MutexCand) = .empty;
    var atomic_cands: std.ArrayList(AtomicCand) = .empty;
    var sync_fields: std.ArrayList([]const u8) = .empty;
    var non_sync_fields: std.ArrayList([]const u8) = .empty;

    for (fnames, ftypes, 0..) |fname_nts, fty_ip, fi| {
        const fname = fname_nts.toSlice(ip);
        const fty: Type = .fromInterned(fty_ip);
        if (ZestCommon.typeCanContainPtrOrSlice(fty, zcu, 0, .{ .allow_opaque = true, .max_depth = 8 })) {
            return null;
        }
        if (typeContainsFnPtr(fty, zcu, 0)) {
            return null;
        }
        if (isNonSendType(fty, zcu, 0) != null) return null;

        if (classifyLockFieldKind(fty, zcu)) |lk| {
            mutex_cands.append(arena, .{
                .name = fname,
                .idx = @intCast(fi),
                .kind = lk,
                .is_io = isIoLockFieldType(fty, zcu),
            }) catch return null;
        }
        if (isAtomicValueLockCandidate(fty, zcu)) {
            atomic_cands.append(arena, .{ .name = fname, .idx = @intCast(fi) }) catch return null;
        }
        if (isSynchronizedType(fty, zcu, 0)) {
            sync_fields.append(arena, fname) catch return null;
        } else {
            non_sync_fields.append(arena, fname) catch return null;
        }
    }

    if (non_sync_fields.items.len == 0) return null;

    const filterSyncFields = struct {
        fn call(alloc: Allocator, all_sync: []const []const u8, lock_name: []const u8) ?[]const []const u8 {
            var out: std.ArrayList([]const u8) = .empty;
            for (all_sync) |sf| {
                if (!std.mem.eql(u8, sf, lock_name)) {
                    out.append(alloc, sf) catch return null;
                }
            }
            return out.items;
        }
    }.call;

    var info: LockGuardedInfo = undefined;
    var lock_field_is_io = false;
    if (mutex_cands.items.len == 1) {
        const non_lock_sync = filterSyncFields(arena, sync_fields.items, mutex_cands.items[0].name) orelse return null;
        info = .{
            .struct_ip = u_ip,
            .namespace = st.namespace,
            .lock_field_name = mutex_cands.items[0].name,
            .lock_field_idx = mutex_cands.items[0].idx,
            .lock_kind = mutex_cands.items[0].kind,
            .sync_fields = non_lock_sync,
            .non_sync_fields = non_sync_fields.items,
        };
        lock_field_is_io = mutex_cands.items[0].is_io;
    } else if (mutex_cands.items.len == 0 and atomic_cands.items.len > 0) {
        const lock_nav = lookupNavInSingleNamespace(zcu, st.namespace, "lock") orelse return null;
        const unlock_nav = lookupNavInSingleNamespace(zcu, st.namespace, "unlock") orelse return null;
        var matched_field: ?[]const u8 = null;
        for (atomic_cands.items) |cand| {
            const non_lock_sync = filterSyncFields(arena, sync_fields.items, cand.name) orelse return null;
            var cand_info: LockGuardedInfo = .{
                .struct_ip = u_ip,
                .namespace = st.namespace,
                .lock_field_name = cand.name,
                .lock_field_idx = cand.idx,
                .lock_kind = .spinlock,
                .lock_fn_name = "lock",
                .unlock_fn_name = "unlock",
                .sync_fields = non_lock_sync,
                .non_sync_fields = non_sync_fields.items,
            };
            var verifier: ZirMethodVerifier = .{
                .arena = arena,
                .zcu = zcu,
                .fallback_owner_nav = fallback_owner_nav,
                .info = cand_info,
                .struct_zir_file = zir_res.file,
                .struct_zir_inst = zir_res.inst,
                .lock_field_is_io = false,
            };
            if (verifier.verifySpinlockPair(lock_nav, unlock_nav)) {
                matched_field = cand.name;
                info = cand_info;
                break;
            }
            _ = &cand_info;
        }
        if (matched_field == null) return null;
    } else {
        return null;
    }

    var verifier: ZirMethodVerifier = .{
        .arena = arena,
        .zcu = zcu,
        .fallback_owner_nav = fallback_owner_nav,
        .info = info,
        .struct_zir_file = zir_res.file,
        .struct_zir_inst = zir_res.inst,
        .lock_field_is_io = lock_field_is_io,
    };
    if (!verifier.verifyAllNamespaceDecls()) return null;

    lock_guarded_cache.put(arena, u_ip, info) catch return null;
    return info;
}

const ZirMethodVerifier = struct {
    arena: Allocator,
    zcu: *Zcu,
    fallback_owner_nav: InternPool.Nav.Index,
    info: LockGuardedInfo,
    struct_zir_file: Zcu.File.Index,
    struct_zir_inst: Zir.Inst.Index,
    lock_field_is_io: bool,
    method_summaries: std.AutoHashMapUnmanaged(InternPool.Nav.Index, MethodSummary) = .empty,

    const LockState = enum {
        unlocked,
        locked_exclusive,
        locked_shared,
        maybe,

        fn join(a: LockState, b: LockState) LockState {
            if (a == b) return a;
            return .maybe;
        }
    };

    const MethodSummary = enum {
        visiting,
        sync_only,
        balanced,
        invalid,
    };

    const MethodEnv = struct {
        held: [4]LockState = .{ .unlocked, .unlocked, .unlocked, .unlocked },
        reachable: bool = true,

        fn eql(a: MethodEnv, b: MethodEnv, n: usize) bool {
            if (a.reachable != b.reachable) return false;
            for (0..n) |i| {
                if (a.held[i] != b.held[i]) return false;
            }
            return true;
        }

        fn joinFrom(dst: *MethodEnv, src: MethodEnv, n: usize) bool {
            if (!src.reachable) return false;
            if (!dst.reachable) {
                dst.* = src;
                return true;
            }
            var changed = false;
            for (0..n) |i| {
                const next = LockState.join(dst.held[i], src.held[i]);
                if (next != dst.held[i]) {
                    dst.held[i] = next;
                    changed = true;
                }
            }
            return changed;
        }
    };

    const TryLockKind = enum {
        boolean,
        opt_cmpxchg,
        swap,
    };

    const InstVal = union(enum) {
        self_ptr: struct { self_idx: u2, is_mut: bool },
        self_field_ptr: struct { self_idx: u2, is_lock_field: bool, is_sync: bool, sub_field: bool },
        anytype_param,
        local_alloc: Zir.Inst.Index,
        may_alias_self,
        try_lock_res: struct {
            self_idx: u2,
            lock_mode: LockState,
            kind: TryLockKind,
            true_means_locked: bool,
        },
        fallible_lock_res: struct {
            self_idx: u2,
            lock_mode: LockState,
        },
    };

    const BlockExitVal = struct {
        set: bool = false,
        val: ?InstVal = null,
    };

    const SpinlockMode = enum {
        none,
        verify_lock,
        verify_unlock,
    };

    const RunContext = struct {
        zir: *const Zir,
        zir_file: Zcu.File.Index,
        scope: *const ScopeRef,
        num_self_params: usize,
        expected_exit: LockState,
        spinlock_mode: SpinlockMode,
        inst_vals: std.AutoHashMapUnmanaged(Zir.Inst.Index, InstVal) = .empty,
        alloc_holding: std.AutoHashMapUnmanaged(Zir.Inst.Index, InstVal) = .empty,
        inst_scope: std.AutoHashMapUnmanaged(Zir.Inst.Index, *const ScopeRef) = .empty,
        inst_decl: std.AutoHashMapUnmanaged(Zir.Inst.Index, DeclTarget) = .empty,
        block_exits: std.AutoHashMapUnmanaged(Zir.Inst.Index, MethodEnv) = .empty,
        block_exit_vals: std.AutoHashMapUnmanaged(Zir.Inst.Index, BlockExitVal) = .empty,
        cur_loop_repeat: ?*MethodEnv = null,
        cur_inline_loop_repeat: ?*MethodEnv = null,
        saw_non_sync: bool = false,
        saw_lock_op: bool = false,
        saw_spinlock_acquire: bool = false,
        saw_spinlock_release: bool = false,
        failed: bool = false,
    };

    fn zirConstU64(zir: *const Zir, ref: Zir.Inst.Ref) ?u64 {
        var cur = ref;
        var guard: usize = 0;
        while (guard < 8) : (guard += 1) {
            switch (cur) {
                .zero, .zero_usize, .zero_u1, .zero_u8 => return 0,
                .one, .one_usize, .one_u1, .one_u8 => return 1,
                .four_u8 => return 4,
                else => {},
            }
            const idx = cur.toIndexAllowNone() orelse return null;
            const tag = zir.instructions.items(.tag)[@backingInt(idx)];
            const data = zir.instructions.items(.data)[@backingInt(idx)];
            switch (tag) {
                .int => return data.int,
                .as_node, .as_shift_operand => {
                    const as_d = zir.extraData(Zir.Inst.As, data.pl_node.payload_index).data;
                    cur = as_d.operand;
                },
                else => return null,
            }
        }
        return null;
    }

    fn zirBoolConst(zir: *const Zir, ref: Zir.Inst.Ref) ?bool {
        var cur = ref;
        var guard: usize = 0;
        while (guard < 8) : (guard += 1) {
            switch (cur) {
                .bool_true => return true,
                .bool_false => return false,
                else => {},
            }
            const idx = cur.toIndexAllowNone() orelse return null;
            const tag = zir.instructions.items(.tag)[@backingInt(idx)];
            const data = zir.instructions.items(.data)[@backingInt(idx)];
            switch (tag) {
                .as_node, .as_shift_operand => {
                    const as_d = zir.extraData(Zir.Inst.As, data.pl_node.payload_index).data;
                    cur = as_d.operand;
                },
                else => return null,
            }
        }
        return null;
    }

    fn zirIsNullConst(zir: *const Zir, ref: Zir.Inst.Ref) bool {
        var cur = ref;
        var guard: usize = 0;
        while (guard < 8) : (guard += 1) {
            if (cur == .null_value) return true;
            const idx = cur.toIndexAllowNone() orelse return false;
            const tag = zir.instructions.items(.tag)[@backingInt(idx)];
            const data = zir.instructions.items(.data)[@backingInt(idx)];
            switch (tag) {
                .as_node, .as_shift_operand => {
                    const as_d = zir.extraData(Zir.Inst.As, data.pl_node.payload_index).data;
                    cur = as_d.operand;
                },
                else => return false,
            }
        }
        return false;
    }

    fn zirEnumLiteralName(zir: *const Zir, ref: Zir.Inst.Ref) ?[]const u8 {
        var cur = ref;
        var guard: usize = 0;
        while (guard < 8) : (guard += 1) {
            const idx = cur.toIndexAllowNone() orelse return null;
            const tag = zir.instructions.items(.tag)[@backingInt(idx)];
            const data = zir.instructions.items(.data)[@backingInt(idx)];
            switch (tag) {
                .enum_literal => return data.str_tok.get(zir.*),
                .decl_literal, .decl_literal_no_coerce => {
                    const f = zir.extraData(Zir.Inst.Field, data.pl_node.payload_index).data;
                    return zir.nullTerminatedString(f.field_name_start);
                },
                .as_node, .as_shift_operand => {
                    const as_d = zir.extraData(Zir.Inst.As, data.pl_node.payload_index).data;
                    cur = as_d.operand;
                },
                else => return null,
            }
        }
        return null;
    }

    fn isUnlockedVal(zir: *const Zir, ref: Zir.Inst.Ref) bool {
        if (zirConstU64(zir, ref)) |v| return v == 0;
        if (zirBoolConst(zir, ref)) |b| return !b;
        if (zirEnumLiteralName(zir, ref)) |ename| return std.mem.eql(u8, ename, "unlocked");
        return false;
    }

    fn isLockedVal(zir: *const Zir, ref: Zir.Inst.Ref) bool {
        if (zirConstU64(zir, ref)) |v| return v == 1;
        if (zirBoolConst(zir, ref)) |b| return b;
        if (zirEnumLiteralName(zir, ref)) |ename| return std.mem.eql(u8, ename, "locked");
        return false;
    }

    fn isAcquireOrder(zir: *const Zir, ref: Zir.Inst.Ref) bool {
        const name = zirEnumLiteralName(zir, ref) orelse return false;
        return std.mem.eql(u8, name, "acquire") or
            std.mem.eql(u8, name, "acq_rel") or
            std.mem.eql(u8, name, "seq_cst");
    }

    fn isReleaseOrder(zir: *const Zir, ref: Zir.Inst.Ref) bool {
        const name = zirEnumLiteralName(zir, ref) orelse return false;
        return std.mem.eql(u8, name, "release") or
            std.mem.eql(u8, name, "acq_rel") or
            std.mem.eql(u8, name, "seq_cst");
    }

    const ParamSelfKind = enum {
        none,
        self_mut_ptr,
        self_const_ptr,
        anytype_param,
        bad_container_ptr,
    };

    fn typeContainsPtrToStruct(ty: Type, target_ip: InternPool.Index, zcu: *const Zcu, depth: u8) bool {
        if (depth >= 8 or isPoisonOrNone(ty)) return false;
        const u = unwrapOptAndErr(ty, zcu);
        if (isPoisonOrNone(u)) return false;
        const ip = &zcu.intern_pool;
        switch (u.zigTypeTag(zcu)) {
            .pointer => {
                const child = unwrapOptAndErr(u.childType(zcu), zcu);
                if (!isPoisonOrNone(child) and child.toIntern() == target_ip) return true;
                return typeContainsPtrToStruct(child, target_ip, zcu, depth + 1);
            },
            .array, .vector => return typeContainsPtrToStruct(u.childType(zcu), target_ip, zcu, depth + 1),
            .@"struct" => {
                if (u.isTuple(zcu)) {
                    const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                    for (tuple.types.get(ip)) |fty| {
                        if (typeContainsPtrToStruct(.fromInterned(fty), target_ip, zcu, depth + 1)) return true;
                    }
                    return false;
                }
                const st = ip.loadStructType(u.toIntern());
                if (!structFieldsAreResolved(st, ip)) return false;
                for (st.field_types.get(ip)) |fty| {
                    if (typeContainsPtrToStruct(.fromInterned(fty), target_ip, zcu, depth + 1)) return true;
                }
                return false;
            },
            .@"union" => {
                const un = ip.loadUnionType(u.toIntern());
                if (!unionFieldsAreResolved(un, ip)) return false;
                for (un.field_types.get(ip)) |fty| {
                    if (typeContainsPtrToStruct(.fromInterned(fty), target_ip, zcu, depth + 1)) return true;
                }
                return false;
            },
            else => return false,
        }
    }

    fn zirBodyProducesStructDecl(
        zir: *const Zir,
        zir_file: Zcu.File.Index,
        body: []const Zir.Inst.Index,
        target_file: Zcu.File.Index,
        target_inst: Zir.Inst.Index,
        depth: u8,
    ) bool {
        if (zir_file != target_file or depth >= 8) return false;
        const tags = zir.instructions.items(.tag);
        const datas = zir.instructions.items(.data);
        for (body) |inst| {
            const idx = @backingInt(inst);
            const tag = tags[idx];
            const data = datas[idx];
            switch (tag) {
                .ret_node => {
                    if (data.un_node.operand.toIndexAllowNone()) |oi| {
                        if (oi == target_inst) return true;
                    }
                },
                .ret_implicit => {
                    if (data.un_tok.operand.toIndexAllowNone()) |oi| {
                        if (oi == target_inst) return true;
                    }
                },
                .store_node, .store_to_inferred_ptr => {
                    const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                    if (bin.rhs.toIndexAllowNone()) |ri| {
                        if (ri == target_inst) return true;
                    }
                },
                .block, .block_inline => {
                    const ex = zir.extraData(Zir.Inst.Block, data.pl_node.payload_index);
                    if (zirBodyProducesStructDecl(zir, zir_file, zir.bodySlice(ex.end, ex.data.body_len), target_file, target_inst, depth + 1)) return true;
                },
                .block_comptime => {
                    const ex = zir.extraData(Zir.Inst.BlockComptime, data.pl_node.payload_index);
                    if (zirBodyProducesStructDecl(zir, zir_file, zir.bodySlice(ex.end, ex.data.body_len), target_file, target_inst, depth + 1)) return true;
                },
                .condbr, .condbr_inline => {
                    const ex = zir.extraData(Zir.Inst.CondBr, data.pl_node.payload_index);
                    const tb = zir.bodySlice(ex.end, ex.data.then_body_len);
                    const eb = zir.bodySlice(ex.end + tb.len, ex.data.else_body_len);
                    if (zirBodyProducesStructDecl(zir, zir_file, tb, target_file, target_inst, depth + 1)) return true;
                    if (zirBodyProducesStructDecl(zir, zir_file, eb, target_file, target_inst, depth + 1)) return true;
                },
                else => {},
            }
        }
        return false;
    }

    fn zirRefResolvesToTargetStruct(
        self: *const ZirMethodVerifier,
        zir: *const Zir,
        zir_file: Zcu.File.Index,
        tb: []const Zir.Inst.Index,
        target_ref: Zir.Inst.Ref,
        depth: u8,
    ) bool {
        if (depth >= 8) return false;
        const zcu = self.zcu;
        const ip = &zcu.intern_pool;
        const tags = zir.instructions.items(.tag);
        const datas = zir.instructions.items(.data);
        const target_inst = target_ref.toIndexAllowNone() orelse return false;
        const idx = @backingInt(target_inst);
        switch (tags[idx]) {
            .extended => {
                if (datas[idx].extended.opcode == .this) {
                    return zir_file == self.struct_zir_file;
                }
                return false;
            },
            .decl_val, .decl_ref => {
                const name = datas[idx].str_tok.get(zir.*);
                const nav = lookupNavInNamespaceChain(zcu, self.info.namespace, name) orelse return false;
                return self.navResolvesToTargetStruct(nav, depth + 1);
            },
            .field_ptr, .field_ptr_load => {
                const sc: ScopeRef = .{ .zcu_ns = self.info.namespace };
                if (resolveZirTypeInstTarget(zcu, zir_file, zir, target_inst, &sc, 0)) |target| {
                    return self.declTargetResolvesToTargetStruct(target, depth + 1);
                }
                return false;
            },
            .call => {
                const c = zir.extraData(Zir.Inst.Call, datas[idx].pl_node.payload_index).data;
                const ci = c.callee.toIndexAllowNone() orelse return false;
                const sc: ScopeRef = .{ .zcu_ns = self.info.namespace };
                const dt = resolveZirTypeInstTarget(zcu, zir_file, zir, ci, &sc, 0) orelse return false;
                const zt = (resolveTargetToZirFunc(self.arena, zcu, self.fallback_owner_nav, dt) catch return false) orelse return false;
                const cz = if (zcu.fileByIndex(zt.zir_file).zir) |*z| z else return false;
                const ctag = cz.instructions.items(.tag)[@backingInt(zt.zir_fn_inst)];
                if (ctag != .func and ctag != .func_inferred and ctag != .func_fancy) return false;
                const cfn = cz.getFnInfo(zt.zir_fn_inst);
                return zirBodyProducesStructDecl(cz, zt.zir_file, cfn.body, self.struct_zir_file, self.struct_zir_inst, 0);
            },
            .field_call => {
                const fc = zir.extraData(Zir.Inst.FieldCall, datas[idx].pl_node.payload_index).data;
                const oi = fc.obj_ptr.toIndexAllowNone() orelse return false;
                const sc: ScopeRef = .{ .zcu_ns = self.info.namespace };
                const base_dt = resolveZirTypeInstTarget(zcu, zir_file, zir, oi, &sc, 0) orelse return false;
                const base_sc = (resolveTargetScope(self.arena, zcu, base_dt) catch return false) orelse return false;
                const fname = zir.nullTerminatedString(fc.field_name_start);
                const dt = lookupInScopeSingle(zcu, base_sc, fname) orelse return false;
                const zt = (resolveTargetToZirFunc(self.arena, zcu, self.fallback_owner_nav, dt) catch return false) orelse return false;
                const cz = if (zcu.fileByIndex(zt.zir_file).zir) |*z| z else return false;
                const ctag = cz.instructions.items(.tag)[@backingInt(zt.zir_fn_inst)];
                if (ctag != .func and ctag != .func_inferred and ctag != .func_fancy) return false;
                const cfn = cz.getFnInfo(zt.zir_fn_inst);
                return zirBodyProducesStructDecl(cz, zt.zir_file, cfn.body, self.struct_zir_file, self.struct_zir_inst, 0);
            },
            .as_node, .as_shift_operand => {
                const as_d = zir.extraData(Zir.Inst.As, datas[idx].pl_node.payload_index).data;
                return self.zirRefResolvesToTargetStruct(zir, zir_file, tb, as_d.operand, depth + 1);
            },
            else => {
                _ = ip;
                return false;
            },
        }
    }

    fn navResolvesToTargetStruct(self: *const ZirMethodVerifier, nav: InternPool.Nav.Index, depth: u8) bool {
        if (depth >= 8) return false;
        const zcu = self.zcu;
        const ip = &zcu.intern_pool;
        const nav_obj = ip.getNav(nav);
        if (nav_obj.resolved) |r| {
            if (r.type == .type_type and r.value != .none and !ip.isUndef(r.value)) {
                const u = unwrapOptAndErr(.fromInterned(r.value), zcu);
                return !isPoisonOrNone(u) and u.toIntern() == self.info.struct_ip;
            }
            return false;
        }
        const a = nav_obj.analysis orelse return false;
        const a_res = a.zir_index.resolveFull(ip) orelse return false;
        const a_zir = if (zcu.fileByIndex(a_res.file).zir) |*z| z else return false;
        if (a_zir.instructions.items(.tag)[@backingInt(a_res.inst)] != .declaration) return false;
        const decl = a_zir.getDeclaration(a_res.inst);
        const vb = decl.value_body orelse return false;
        for (vb) |vi| {
            const vt = a_zir.instructions.items(.tag)[@backingInt(vi)];
            const vd = a_zir.instructions.items(.data)[@backingInt(vi)];
            if (vt == .extended and vd.extended.opcode == .this) {
                return a.namespace == self.info.namespace;
            }
            if (vt == .extended and vd.extended.opcode == .struct_decl) {
                return a_res.file == self.struct_zir_file and vi == self.struct_zir_inst;
            }
        }
        const alias_ref = argBodyResultRef(a_zir, vb);
        return self.zirRefResolvesToTargetStruct(a_zir, a_res.file, vb, alias_ref, depth + 1);
    }

    fn declTargetResolvesToTargetStruct(self: *const ZirMethodVerifier, target: DeclTarget, depth: u8) bool {
        if (depth >= 8) return false;
        switch (target) {
            .nav => |nav| return self.navResolvesToTargetStruct(nav, depth + 1),
            .zir_decl => |zd| {
                const zcu = self.zcu;
                const a_zir = if (zcu.fileByIndex(zd.file).zir) |*z| z else return false;
                if (a_zir.instructions.items(.tag)[@backingInt(zd.inst)] != .declaration) return false;
                const vb = a_zir.getDeclaration(zd.inst).value_body orelse return false;
                for (vb) |vi| {
                    const vt = a_zir.instructions.items(.tag)[@backingInt(vi)];
                    const vd = a_zir.instructions.items(.data)[@backingInt(vi)];
                    if (vt == .extended and vd.extended.opcode == .struct_decl) {
                        return zd.file == self.struct_zir_file and vi == self.struct_zir_inst;
                    }
                }
                const alias_ref = argBodyResultRef(a_zir, vb);
                return self.zirRefResolvesToTargetStruct(a_zir, zd.file, vb, alias_ref, depth + 1);
            },
        }
    }

    fn zirTypeRefDefinitelyDisjointFromStruct(
        self: *const ZirMethodVerifier,
        zir: *const Zir,
        zir_file: Zcu.File.Index,
        scope: ?*const ScopeRef,
        ref: Zir.Inst.Ref,
        depth: u8,
    ) bool {
        if (depth >= 8 or ref == .none) return false;
        const inst = ref.toIndexAllowNone() orelse {
            // Static primitive/builtin ZIR ref (e.g. u8_type, usize_type, bool_type)
            return @backingInt(ref) < @intFromEnum(Zir.Inst.Ref.generic_poison_type);
        };
        const zcu = self.zcu;
        const ip = &zcu.intern_pool;
        const tags = zir.instructions.items(.tag);
        const datas = zir.instructions.items(.data);
        const idx = @backingInt(inst);
        switch (tags[idx]) {
            .int_type, .error_set_decl => return true,
            .optional_type => return self.zirTypeRefDefinitelyDisjointFromStruct(zir, zir_file, scope, datas[idx].un_node.operand, depth + 1),
            .error_union_type => {
                const bin = zir.extraData(Zir.Inst.Bin, datas[idx].pl_node.payload_index).data;
                return self.zirTypeRefDefinitelyDisjointFromStruct(zir, zir_file, scope, bin.rhs, depth + 1);
            },
            .array_type => {
                const bin = zir.extraData(Zir.Inst.Bin, datas[idx].pl_node.payload_index).data;
                return self.zirTypeRefDefinitelyDisjointFromStruct(zir, zir_file, scope, bin.rhs, depth + 1);
            },
            .array_type_sentinel => {
                const ats = zir.extraData(Zir.Inst.ArrayTypeSentinel, datas[idx].pl_node.payload_index).data;
                return self.zirTypeRefDefinitelyDisjointFromStruct(zir, zir_file, scope, ats.elem_type, depth + 1);
            },
            .vector_type => {
                const bin = zir.extraData(Zir.Inst.Bin, datas[idx].pl_node.payload_index).data;
                return self.zirTypeRefDefinitelyDisjointFromStruct(zir, zir_file, scope, bin.rhs, depth + 1);
            },
            .ptr_type => {
                const pt_ex = zir.extraData(Zir.Inst.PtrType, datas[idx].ptr_type.payload_index).data;
                return self.zirTypeRefDefinitelyDisjointFromStruct(zir, zir_file, scope, pt_ex.elem_type, depth + 1);
            },
            .as_node, .as_shift_operand => {
                const as_d = zir.extraData(Zir.Inst.As, datas[idx].pl_node.payload_index).data;
                return self.zirTypeRefDefinitelyDisjointFromStruct(zir, zir_file, scope, as_d.operand, depth + 1);
            },
            .extended => {
                const ext = datas[idx].extended;
                if (ext.opcode == .enum_decl) return true;
                if (ext.opcode == .struct_decl) {
                    if (zir_file == self.struct_zir_file and inst == self.struct_zir_inst) return false;
                    const sd = zir.getStructDecl(inst);
                    const sub_sc: ScopeRef = .{ .zir_container = .{
                        .file = zir_file,
                        .decls = sd.decls,
                        .parent = scope,
                    } };
                    var it = sd.iterateFields();
                    while (it.next()) |field| {
                        const fref = argBodyResultRef(zir, field.type_body);
                        if (!self.zirTypeRefDefinitelyDisjointFromStruct(zir, zir_file, &sub_sc, fref, depth + 1)) return false;
                    }
                    return true;
                }
                if (ext.opcode == .union_decl) {
                    const ud = zir.getUnionDecl(inst);
                    const sub_sc: ScopeRef = .{ .zir_container = .{
                        .file = zir_file,
                        .decls = ud.decls,
                        .parent = scope,
                    } };
                    var it = ud.iterateFields();
                    while (it.next()) |field| {
                        if (field.type_body) |tb| {
                            const fref = argBodyResultRef(zir, tb);
                            if (!self.zirTypeRefDefinitelyDisjointFromStruct(zir, zir_file, &sub_sc, fref, depth + 1)) return false;
                        }
                    }
                    return true;
                }
                return false;
            },
            .decl_val, .decl_ref, .field_ptr, .field_ptr_load => {
                const sc = scope orelse &ScopeRef{ .zcu_ns = self.info.namespace };
                const target = resolveZirTypeInstTarget(zcu, zir_file, zir, inst, sc, 0) orelse return false;
                switch (target) {
                    .nav => |nav| {
                        const nav_obj = ip.getNav(nav);
                        if (nav_obj.resolved) |r| {
                            if (r.type == .type_type and r.value != .none and !ip.isUndef(r.value)) {
                                const ty: Type = .fromInterned(r.value);
                                const u = unwrapOptAndErr(ty, zcu);
                                if (!isPoisonOrNone(u) and u.toIntern() == self.info.struct_ip) return false;
                                if (typeContainsPtrToStruct(ty, self.info.struct_ip, zcu, 0)) return false;
                                if (!isStdIoHandleType(ty, zcu) and typeContainsFnPtr(ty, zcu, 0)) return false;
                                return true;
                            }
                            return false;
                        }
                        const a = nav_obj.analysis orelse return false;
                        const a_res = a.zir_index.resolveFull(ip) orelse return false;
                        const a_file = zcu.fileByIndex(a_res.file);
                        // Types from std / external modules cannot refer to a user-defined struct S
                        if (a_file.mod != zcu.fileByIndex(self.struct_zir_file).mod and isStdModNav(zcu, nav)) {
                            return true;
                        }
                        const a_zir = if (a_file.zir) |*z| z else return false;
                        if (a_zir.instructions.items(.tag)[@backingInt(a_res.inst)] != .declaration) return false;
                        const decl = a_zir.getDeclaration(a_res.inst);
                        if (decl.kind != .@"const") return false;
                        const vb = decl.value_body orelse return false;
                        const sub_sc: ScopeRef = .{ .zcu_ns = a.namespace };
                        return self.zirTypeRefDefinitelyDisjointFromStruct(a_zir, a_res.file, &sub_sc, argBodyResultRef(a_zir, vb), depth + 1);
                    },
                    .zir_decl => |zd| {
                        const z_file = zcu.fileByIndex(zd.file);
                        const z_zir = if (z_file.zir) |*z| z else return false;
                        if (z_zir.instructions.items(.tag)[@backingInt(zd.inst)] != .declaration) return false;
                        const decl = z_zir.getDeclaration(zd.inst);
                        if (decl.kind != .@"const") return false;
                        const vb = decl.value_body orelse return false;
                        return self.zirTypeRefDefinitelyDisjointFromStruct(z_zir, zd.file, zd.parent_scope, argBodyResultRef(z_zir, vb), depth + 1);
                    },
                }
            },
            else => return false,
        }
    }

    fn classifyParamKind(
        self: *const ZirMethodVerifier,
        fn_type_params: ?[]const InternPool.Index,
        fn_comptime_bits: u32,
        zir: *const Zir,
        zir_file: Zcu.File.Index,
        param_inst: Zir.Inst.Index,
        param_idx: usize,
    ) ParamSelfKind {
        const zcu = self.zcu;
        if (fn_type_params) |ptypes| {
            if (param_idx < ptypes.len) {
                if (param_idx < 32 and ((fn_comptime_bits >> @as(u5, @intCast(param_idx))) & 1) != 0) {
                    return .none;
                }
                const pty: Type = .fromInterned(ptypes[param_idx]);
                if (!isPoisonOrNone(pty)) {
                    const u = unwrapOptAndErr(pty, zcu);
                    if (!isPoisonOrNone(u)) {
                        if (u.zigTypeTag(zcu) == .pointer) {
                            const child = unwrapOptAndErr(u.childType(zcu), zcu);
                            if (!isPoisonOrNone(child) and child.toIntern() == self.info.struct_ip) {
                                if (u.ptrInfo(zcu).flags.size == .one) {
                                    return if (u.ptrIsMutable(zcu)) .self_mut_ptr else .self_const_ptr;
                                }
                                return .bad_container_ptr;
                            }
                            if (typeContainsPtrToStruct(child, self.info.struct_ip, zcu, 0) or typeContainsFnPtr(u, zcu, 0)) {
                                return .bad_container_ptr;
                            }
                            return .none;
                        }
                        if (typeContainsPtrToStruct(u, self.info.struct_ip, zcu, 0) or (!isStdIoHandleType(u, zcu) and typeContainsFnPtr(u, zcu, 0))) {
                            return .bad_container_ptr;
                        }
                        return .none;
                    }
                }
            }
        }

        const tags = zir.instructions.items(.tag);
        const datas = zir.instructions.items(.data);
        const ptag = tags[@backingInt(param_inst)];
        if (ptag == .param_comptime or ptag == .param_anytype_comptime) return .none;
        if (ptag == .param_anytype) return .bad_container_ptr;
        if (ptag != .param) return .none;

        const ex = zir.extraData(Zir.Inst.Param, datas[@backingInt(param_inst)].pl_tok.payload_index);
        const tb = zir.bodySlice(ex.end, ex.data.type.body_len);
        if (tb.len == 0) return .none;
        const res_ref = argBodyResultRef(zir, tb);
        const last = res_ref.toIndexAllowNone() orelse {
            return if (@backingInt(res_ref) < @intFromEnum(Zir.Inst.Ref.generic_poison_type)) .none else .bad_container_ptr;
        };
        const ltag = tags[@backingInt(last)];
        if (ltag == .ptr_type) {
            const pt_d = datas[@backingInt(last)].ptr_type;
            const pt_ex = zir.extraData(Zir.Inst.PtrType, pt_d.payload_index).data;
            if (self.zirRefResolvesToTargetStruct(zir, zir_file, tb, pt_ex.elem_type, 0)) {
                if (pt_d.size == .one) {
                    return if (pt_d.flags.is_mutable) .self_mut_ptr else .self_const_ptr;
                }
                return .bad_container_ptr;
            }
            const sc: ScopeRef = .{ .zcu_ns = self.info.namespace };
            if (!self.zirTypeRefDefinitelyDisjointFromStruct(zir, zir_file, &sc, pt_ex.elem_type, 0)) {
                return .bad_container_ptr;
            }
            return .none;
        }
        const sc: ScopeRef = .{ .zcu_ns = self.info.namespace };
        if (!self.zirTypeRefDefinitelyDisjointFromStruct(zir, zir_file, &sc, res_ref, 0)) {
            return .bad_container_ptr;
        }
        return .none;
    }

    fn verifySpinlockPair(
        self: *ZirMethodVerifier,
        lock_nav: InternPool.Nav.Index,
        unlock_nav: InternPool.Nav.Index,
    ) bool {
        const zcu = self.zcu;
        const lock_zt = (resolveTargetToZirFunc(self.arena, zcu, lock_nav, .{ .nav = lock_nav }) catch return false) orelse return false;
        const unlock_zt = (resolveTargetToZirFunc(self.arena, zcu, unlock_nav, .{ .nav = unlock_nav }) catch return false) orelse return false;

        const lock_res = self.verifySingleFunc(lock_zt, .verify_lock) orelse return false;
        if (lock_res == .invalid) return false;
        const unlock_res = self.verifySingleFunc(unlock_zt, .verify_unlock) orelse return false;
        if (unlock_res == .invalid) return false;
        return true;
    }

    fn verifyAllNamespaceDecls(self: *ZirMethodVerifier) bool {
        var visited_ns: std.AutoHashMapUnmanaged(Zcu.Namespace.Index, void) = .empty;
        return self.verifyNamespaceDecls(self.info.namespace, &visited_ns, 0);
    }

    fn verifyNamespaceDecls(
        self: *ZirMethodVerifier,
        ns_idx: Zcu.Namespace.Index,
        visited_ns: *std.AutoHashMapUnmanaged(Zcu.Namespace.Index, void),
        depth: u8,
    ) bool {
        if (depth >= 8) return false;
        if (visited_ns.contains(ns_idx)) return true;
        visited_ns.put(self.arena, ns_idx, {}) catch return false;

        const zcu = self.zcu;
        const ns = zcu.namespacePtr(ns_idx);
        for (ns.pub_decls.keys()) |nav| {
            if (!self.verifyNamespaceNav(nav, visited_ns, depth)) return false;
        }
        for (ns.priv_decls.keys()) |nav| {
            if (!self.verifyNamespaceNav(nav, visited_ns, depth)) return false;
        }
        return true;
    }

    fn verifyZirContainerDecls(
        self: *ZirMethodVerifier,
        file_idx: Zcu.File.Index,
        zir: *const Zir,
        decls: []const Zir.Inst.Index,
        parent_scope: *const ScopeRef,
        depth: u8,
    ) bool {
        if (depth >= 8) return false;
        const zcu = self.zcu;
        const tags = zir.instructions.items(.tag);
        const datas = zir.instructions.items(.data);
        const cur_scope = self.arena.create(ScopeRef) catch return false;
        cur_scope.* = .{ .zir_container = .{ .file = file_idx, .decls = decls, .parent = parent_scope } };

        for (decls) |di| {
            if (tags[@backingInt(di)] != .declaration) return false;
            const dt: DeclTarget = .{ .zir_decl = .{ .file = file_idx, .inst = di, .parent_scope = cur_scope } };
            if (isTargetUnsyncGlobalVar(zcu, dt)) return false;
            const decl = zir.getDeclaration(di);
            const vb = decl.value_body orelse continue;
            var has_fn = false;
            var sub_container: ?[]const Zir.Inst.Index = null;
            for (vb) |vi| {
                const t = tags[@backingInt(vi)];
                if (t == .func or t == .func_inferred or t == .func_fancy) {
                    has_fn = true;
                    break;
                }
                if (t == .extended) {
                    sub_container = switch (datas[@backingInt(vi)].extended.opcode) {
                        .struct_decl => zir.getStructDecl(vi).decls,
                        .union_decl => zir.getUnionDecl(vi).decls,
                        .enum_decl => zir.getEnumDecl(vi).decls,
                        .opaque_decl => zir.getOpaqueDecl(vi).decls,
                        else => null,
                    };
                }
            }
            if (has_fn) {
                const zt = (resolveTargetToZirFunc(self.arena, zcu, self.fallback_owner_nav, dt) catch return false) orelse return false;
                const res = self.verifySingleFunc(zt, .none) orelse return false;
                if (res == .invalid) return false;
            } else if (sub_container) |sub_decls| {
                if (!self.verifyZirContainerDecls(file_idx, zir, sub_decls, cur_scope, depth + 1)) return false;
            } else if (!self.zirValueBodyIsPureData(zir, vb)) {
                if (resolveTargetToZirFunc(self.arena, zcu, self.fallback_owner_nav, dt) catch null) |zt| {
                    const res = self.verifySingleFunc(zt, .none) orelse return false;
                    if (res == .invalid) return false;
                } else {
                    return false;
                }
            }
        }
        return true;
    }

    fn zirValueBodyIsPureData(self: *const ZirMethodVerifier, zir: *const Zir, vb: []const Zir.Inst.Index) bool {
        const tags = zir.instructions.items(.tag);
        const datas = zir.instructions.items(.data);
        const ref = argBodyResultRef(zir, vb);
        const inst = ref.toIndexAllowNone() orelse {
            return @backingInt(ref) < @intFromEnum(Zir.Inst.Ref.generic_poison_type);
        };
        const tag = tags[@backingInt(inst)];
        return switch (tag) {
            .int, .int_big, .float, .float128, .str, .enum_literal, .int_type, .error_set_decl => true,
            .extended => switch (datas[@backingInt(inst)].extended.opcode) {
                .this => self.zcu.fileByIndex(self.struct_zir_file).zir != null,
                .enum_decl => true,
                else => false,
            },
            else => false,
        };
    }

    fn verifyNamespaceNav(
        self: *ZirMethodVerifier,
        nav: InternPool.Nav.Index,
        visited_ns: *std.AutoHashMapUnmanaged(Zcu.Namespace.Index, void),
        depth: u8,
    ) bool {
        const zcu = self.zcu;
        const ip = &zcu.intern_pool;
        const nav_obj = ip.getNav(nav);
        const nav_name = nav_obj.name.toSlice(ip);
        if (self.info.isSpinlockHelperName(nav_name)) return true;

        if (isTargetUnsyncGlobalVar(zcu, .{ .nav = nav })) return false;

        if (nav_obj.resolved) |r| {
            if (r.type == .type_type) {
                if (r.value != .none and !ip.isUndef(r.value)) {
                    const ty: Type = .fromInterned(r.value);
                    if (ty.getNamespace(zcu).unwrap()) |sub_ns| {
                        return self.verifyNamespaceDecls(sub_ns, visited_ns, depth + 1);
                    }
                }
                return true;
            }
            if (r.value != .none and ip.indexToKey(r.value) == .@"extern") {
                const ext_ty: Type = .fromInterned(r.type);
                if (typeContainsPtrToStruct(ext_ty, self.info.struct_ip, zcu, 0) or typeContainsFnPtr(ext_ty, zcu, 0)) return false;
                return true;
            }
            if (resolveFuncIp(zcu, r.value) == null) {
                if (ip.indexToKey(r.type) != .func_type) {
                    const val_ty: Type = .fromInterned(r.type);
                    if (typeContainsFnPtr(val_ty, zcu, 0) or typeContainsPtrToStruct(val_ty, self.info.struct_ip, zcu, 0)) return false;
                    return true;
                }
            }
        } else if (nav_obj.analysis) |a| {
            const res = a.zir_index.resolveFull(ip) orelse return false;
            const file = zcu.fileByIndex(res.file);
            const zir = if (file.zir) |*z| z else return false;
            if (zir.instructions.items(.tag)[@backingInt(res.inst)] != .declaration) return false;
            const decl = zir.getDeclaration(res.inst);
            const vb = decl.value_body orelse return false;
            var has_fn = false;
            var sub_container: ?[]const Zir.Inst.Index = null;
            const tags = zir.instructions.items(.tag);
            const datas = zir.instructions.items(.data);
            for (vb) |vi| {
                const t = tags[@backingInt(vi)];
                if (t == .func or t == .func_inferred or t == .func_fancy) {
                    has_fn = true;
                    break;
                }
                if (t == .extended) {
                    sub_container = switch (datas[@backingInt(vi)].extended.opcode) {
                        .struct_decl => zir.getStructDecl(vi).decls,
                        .union_decl => zir.getUnionDecl(vi).decls,
                        .enum_decl => zir.getEnumDecl(vi).decls,
                        .opaque_decl => zir.getOpaqueDecl(vi).decls,
                        else => null,
                    };
                }
            }
            if (!has_fn) {
                if (sub_container) |sub_decls| {
                    const parent_sc = self.arena.create(ScopeRef) catch return false;
                    parent_sc.* = .{ .zcu_ns = a.namespace };
                    return self.verifyZirContainerDecls(res.file, zir, sub_decls, parent_sc, depth + 1);
                }
                if (self.zirValueBodyIsPureData(zir, vb)) return true;
                const alias_ref = argBodyResultRef(zir, vb);
                const sc: ScopeRef = .{ .zcu_ns = a.namespace };
                if (alias_ref.toIndexAllowNone()) |ai| {
                    if (resolveZirTypeInstTarget(zcu, res.file, zir, ai, &sc, 0)) |target| {
                        if ((resolveTargetToZirFunc(self.arena, zcu, nav, target) catch null) != null) {
                            return self.verifyMethodNav(nav) != .invalid;
                        }
                        if (self.declTargetResolvesToTargetStruct(target, 0)) return true;
                        if (self.zirTypeRefDefinitelyDisjointFromStruct(zir, res.file, &sc, alias_ref, 0)) return true;
                    }
                }
                return false;
            }
        }

        return self.verifyMethodNav(nav) != .invalid;
    }

    fn verifyMethodNav(self: *ZirMethodVerifier, nav: InternPool.Nav.Index) MethodSummary {
        if (self.method_summaries.get(nav)) |cached| {
            if (cached == .visiting) return .invalid;
            return cached;
        }
        self.method_summaries.put(self.arena, nav, .visiting) catch return .invalid;

        const zcu = self.zcu;
        const zt = (resolveTargetToZirFunc(self.arena, zcu, nav, .{ .nav = nav }) catch return .invalid) orelse {
            self.method_summaries.put(self.arena, nav, .invalid) catch {};
            return .invalid;
        };

        const res = self.verifySingleFunc(zt, .none) orelse .invalid;
        self.method_summaries.put(self.arena, nav, res) catch {};
        return res;
    }

    fn verifySingleFunc(
        self: *ZirMethodVerifier,
        zt: ZirCalleeTarget,
        spinlock_mode: SpinlockMode,
    ) ?MethodSummary {
        const zcu = self.zcu;
        const ip = &zcu.intern_pool;
        const file = zcu.fileByIndex(zt.zir_file);
        const zir = if (file.zir) |*z| z else return null;
        const tags = zir.instructions.items(.tag);
        const fn_tag = tags[@backingInt(zt.zir_fn_inst)];
        if (fn_tag != .func and fn_tag != .func_inferred and fn_tag != .func_fancy) return null;
        const fn_info = zir.getFnInfo(zt.zir_fn_inst);

        var fn_type_params: ?[]const InternPool.Index = null;
        var fn_comptime_bits: u32 = 0;
        if (zt.func_ip) |fip| {
            const fty_ip = ip.typeOf(fip);
            if (ip.indexToKey(fty_ip) == .func_type) {
                const ft = ip.indexToKey(fty_ip).func_type;
                fn_type_params = ft.param_types.get(ip);
                fn_comptime_bits = ft.comptime_bits;
            }
        }

        var ctx: RunContext = .{
            .zir = zir,
            .zir_file = zt.zir_file,
            .scope = zt.scope,
            .num_self_params = 0,
            .expected_exit = switch (spinlock_mode) {
                .verify_lock => .locked_exclusive,
                .none, .verify_unlock => .unlocked,
            },
            .spinlock_mode = spinlock_mode,
        };

        var p_idx: usize = 0;
        var first_self_is_mut = false;
        for (fn_info.param_body) |pi| {
            const pt = tags[@backingInt(pi)];
            if (pt != .param and pt != .param_comptime and pt != .param_anytype and pt != .param_anytype_comptime) continue;
            defer p_idx += 1;
            const pkind = self.classifyParamKind(fn_type_params, fn_comptime_bits, zir, zt.zir_file, pi, p_idx);
            switch (pkind) {
                .self_mut_ptr, .self_const_ptr => {
                    if (ctx.num_self_params >= 4) return .invalid;
                    const s_idx: u2 = @intCast(ctx.num_self_params);
                    if (s_idx == 0) first_self_is_mut = (pkind == .self_mut_ptr);
                    ctx.num_self_params += 1;
                    ctx.inst_vals.put(self.arena, pi, .{
                        .self_ptr = .{ .self_idx = s_idx, .is_mut = (pkind == .self_mut_ptr) },
                    }) catch return .invalid;
                },
                .anytype_param => {
                    ctx.inst_vals.put(self.arena, pi, .anytype_param) catch return .invalid;
                },
                .bad_container_ptr => return .invalid,
                .none => {},
            }
        }

        if (spinlock_mode != .none) {
            if (ctx.num_self_params != 1 or !first_self_is_mut) return .invalid;
        }

        var env: MethodEnv = .{};
        if (spinlock_mode == .verify_unlock) {
            env.held[0] = .locked_exclusive;
        }

        self.analyzeMethodBody(&ctx, fn_info.body, &env, false);
        if (ctx.failed) return .invalid;

        if (env.reachable) {
            for (0..ctx.num_self_params) |i| {
                if (env.held[i] != ctx.expected_exit) return .invalid;
            }
        }

        if (spinlock_mode == .verify_lock) {
            if (!ctx.saw_spinlock_acquire or ctx.saw_non_sync or ctx.saw_spinlock_release) return .invalid;
        } else if (spinlock_mode == .verify_unlock) {
            if (!ctx.saw_spinlock_release or ctx.saw_non_sync or ctx.saw_spinlock_acquire) return .invalid;
        }

        if (!ctx.saw_non_sync and !ctx.saw_lock_op) return .sync_only;
        return .balanced;
    }

    fn lookupInstVal(ctx: *const RunContext, ref: Zir.Inst.Ref) ?InstVal {
        const idx = ref.toIndexAllowNone() orelse return null;
        return ctx.inst_vals.get(idx);
    }

    fn isTaintedVal(ctx: *const RunContext, val: InstVal, depth: u8) bool {
        return switch (val) {
            .self_ptr, .self_field_ptr, .may_alias_self, .anytype_param => true,
            .local_alloc => |alloc_inst| {
                if (depth >= 8) return true;
                if (ctx.alloc_holding.get(alloc_inst)) |hv| {
                    return isTaintedVal(ctx, hv, depth + 1);
                }
                return false;
            },
            .try_lock_res, .fallible_lock_res => false,
        };
    }

    fn isValOrRefTainted(ctx: *const RunContext, ref: Zir.Inst.Ref) bool {
        const val = lookupInstVal(ctx, ref) orelse return false;
        return isTaintedVal(ctx, val, 0);
    }

    fn resolveInstValForAccess(ctx: *const RunContext, val: InstVal) InstVal {
        if (val == .local_alloc) {
            const alloc_inst = val.local_alloc;
            if (ctx.zir.instructions.items(.tag)[@backingInt(alloc_inst)] == .ref) {
                if (ctx.alloc_holding.get(alloc_inst)) |hv| return hv;
            }
        }
        return val;
    }

    fn joinInstVal(ctx: *const RunContext, a_opt: ?InstVal, b_opt: ?InstVal) ?InstVal {
        if (a_opt == null and b_opt == null) return null;
        if (a_opt == null) {
            return if (isTaintedVal(ctx, b_opt.?, 0)) .may_alias_self else null;
        }
        if (b_opt == null) {
            return if (isTaintedVal(ctx, a_opt.?, 0)) .may_alias_self else null;
        }
        const a = a_opt.?;
        const b = b_opt.?;
        if (std.meta.eql(a, b)) return a;
        if (a == .try_lock_res or a == .fallible_lock_res or b == .try_lock_res or b == .fallible_lock_res) {
            return null;
        }
        if (a == .self_field_ptr and b == .self_field_ptr) {
            const sa = a.self_field_ptr;
            const sb = b.self_field_ptr;
            if (sa.self_idx == sb.self_idx and !sa.is_lock_field and !sb.is_lock_field) {
                return .{ .self_field_ptr = .{
                    .self_idx = sa.self_idx,
                    .is_lock_field = false,
                    .is_sync = sa.is_sync and sb.is_sync,
                    .sub_field = sa.sub_field or sb.sub_field,
                } };
            }
            return .may_alias_self;
        }
        if (isTaintedVal(ctx, a, 0) or isTaintedVal(ctx, b, 0)) {
            return .may_alias_self;
        }
        return null;
    }

    fn recordBlockExitVal(ctx: *RunContext, target_block: Zir.Inst.Index, val_opt: ?InstVal) void {
        if (ctx.block_exit_vals.getPtr(target_block)) |slot| {
            if (!slot.set) {
                slot.* = .{ .set = true, .val = val_opt };
            } else {
                slot.val = joinInstVal(ctx, slot.val, val_opt);
            }
        }
    }

    fn bodyHasRepeatInline(zir: *const Zir, body: []const Zir.Inst.Index) bool {
        const tags = zir.instructions.items(.tag);
        const datas = zir.instructions.items(.data);
        for (body) |inst| {
            const idx = @backingInt(inst);
            const tag = tags[idx];
            const data = datas[idx];
            switch (tag) {
                .repeat_inline => return true,
                .condbr, .condbr_inline => {
                    const ex = zir.extraData(Zir.Inst.CondBr, data.pl_node.payload_index);
                    const tb = zir.bodySlice(ex.end, ex.data.then_body_len);
                    const eb = zir.bodySlice(ex.end + tb.len, ex.data.else_body_len);
                    if (bodyHasRepeatInline(zir, tb) or bodyHasRepeatInline(zir, eb)) return true;
                },
                .@"try", .try_ptr => {
                    const ex = zir.extraData(Zir.Inst.Try, data.pl_node.payload_index);
                    if (bodyHasRepeatInline(zir, zir.bodySlice(ex.end, ex.data.body_len))) return true;
                },
                .bool_br_and, .bool_br_or => {
                    const ex = zir.extraData(Zir.Inst.BoolBr, data.pl_node.payload_index);
                    if (bodyHasRepeatInline(zir, zir.bodySlice(ex.end, ex.data.body_len))) return true;
                },
                .switch_block, .switch_block_ref, .switch_block_err_union => {
                    const sw = zir.getSwitchBlock(inst);
                    if (sw.non_err_case) |nec| {
                        if (bodyHasRepeatInline(zir, nec.body)) return true;
                    }
                    if (sw.else_case) |ec| {
                        if (bodyHasRepeatInline(zir, ec.body)) return true;
                    }
                    var extra_index = sw.end;
                    var case_it = sw.iterateCases();
                    while (case_it.next()) |case| {
                        const prong_body = zir.bodySlice(extra_index, case.prong_info.body_len);
                        extra_index += prong_body.len;
                        if (bodyHasRepeatInline(zir, prong_body)) return true;
                        for (case.item_infos) |ii| {
                            if (ii.bodyLen()) |bl| extra_index += bl;
                        }
                        for (case.range_infos) |ri| {
                            if (ri[0].bodyLen()) |bl| extra_index += bl;
                            if (ri[1].bodyLen()) |bl| extra_index += bl;
                        }
                    }
                },
                else => {},
            }
        }
        return false;
    }

    fn propagateDeclAndScope(arena: Allocator, ctx: *RunContext, dst: Zir.Inst.Index, src: Zir.Inst.Ref) bool {
        const oi = src.toIndexAllowNone() orelse return true;
        if (ctx.inst_scope.get(oi)) |sc| {
            ctx.inst_scope.put(arena, dst, sc) catch return false;
        }
        if (ctx.inst_decl.get(oi)) |dt| {
            ctx.inst_decl.put(arena, dst, dt) catch return false;
        }
        return true;
    }

    fn isSpinLoopHintTarget(zcu: *Zcu, target: DeclTarget) bool {
        if (target != .nav) return false;
        const ip = &zcu.intern_pool;
        const name = ip.getNav(target.nav).name.toSlice(ip);
        return std.mem.eql(u8, name, "spinLoopHint") and isStdModNav(zcu, target.nav);
    }

    fn isGlobalTarget(zcu: *Zcu, target: DeclTarget) bool {
        return isTargetUnsyncGlobalVar(zcu, target) or isTargetMutableGlobalPtrOrSlice(zcu, target);
    }

    fn refIsGlobalTarget(zcu: *Zcu, ctx: *const RunContext, ref: Zir.Inst.Ref) bool {
        const idx = ref.toIndexAllowNone() orelse return false;
        const dt = ctx.inst_decl.get(idx) orelse return false;
        return isGlobalTarget(zcu, dt);
    }

    fn checkUnhandledInstTaint(ctx: *const RunContext, inst: Zir.Inst.Index) bool {
        const zir = ctx.zir;
        const idx = @backingInt(inst);
        const tag = zir.instructions.items(.tag)[idx];
        const data = zir.instructions.items(.data)[idx];
        const df = Zir.Inst.Tag.data_tags[@intFromEnum(tag)];
        switch (df) {
            .un_node => return isValOrRefTainted(ctx, data.un_node.operand),
            .un_tok => return isValOrRefTainted(ctx, data.un_tok.operand),
            .inst_node => return isValOrRefTainted(ctx, data.inst_node.inst.toRef()),
            .bin => return isValOrRefTainted(ctx, data.bin.lhs) or isValOrRefTainted(ctx, data.bin.rhs),
            .str_op => return isValOrRefTainted(ctx, data.str_op.operand),
            .elem_val_imm => return isValOrRefTainted(ctx, data.elem_val_imm.operand),
            .save_err_ret_index => return isValOrRefTainted(ctx, data.save_err_ret_index.operand),
            .int, .float, .node, .tok, .str, .str_tok, .int_type, .@"unreachable", .dbg_stmt => return false,
            .ptr_type, .declaration, .@"defer", .@"break" => return false,
            .pl_tok => return false,
            .extended => {
                const ext = data.extended;
                switch (ext.opcode) {
                    .branch_hint,
                    .breakpoint,
                    .disable_instrumentation,
                    .disable_intrinsics,
                    .dbg_empty_stmt,
                    .in_comptime,
                    .builtin_src,
                    .ret_addr,
                    .frame_address,
                    .error_return_trace,
                    .restore_err_ret_index,
                    .inplace_arith_result_ty,
                    .std_lang_value,
                    .closure_get,
                    .astgen_error,
                    .c_va_start,
                    .this,
                    => return false,
                    .@"asm", .asm_expr => {
                        const small: Zir.Inst.Asm.Small = @bitCast(ext.small);
                        const ex = zir.extraData(Zir.Inst.Asm, ext.operand);
                        if (ext.opcode == .asm_expr) {
                            const src_ref: Zir.Inst.Ref = @enumFromInt(@intFromEnum(ex.data.asm_source));
                            if (isValOrRefTainted(ctx, src_ref)) return true;
                        }
                        if (isValOrRefTainted(ctx, ex.data.clobbers)) return true;
                        var off = ex.end;
                        var oi: u16 = 0;
                        while (oi < small.outputs_len) : (oi += 1) {
                            const out_ex = zir.extraData(Zir.Inst.Asm.Output, off);
                            off = out_ex.end;
                            if (isValOrRefTainted(ctx, out_ex.data.operand)) return true;
                        }
                        var ii: u16 = 0;
                        while (ii < small.inputs_len) : (ii += 1) {
                            const in_ex = zir.extraData(Zir.Inst.Asm.Input, off);
                            off = in_ex.end;
                            if (isValOrRefTainted(ctx, in_ex.data.operand)) return true;
                        }
                        return false;
                    },
                    .add_with_overflow,
                    .sub_with_overflow,
                    .mul_with_overflow,
                    .shl_with_overflow,
                    .round_op,
                    .wasm_memory_grow,
                    .prefetch,
                    .c_va_arg,
                    .reify_enum_value_slice_ty,
                    => {
                        const bin = zir.extraData(Zir.Inst.BinNode, ext.operand).data;
                        return isValOrRefTainted(ctx, bin.lhs) or isValOrRefTainted(ctx, bin.rhs);
                    },
                    .round_op_ty,
                    .wasm_memory_size,
                    .set_float_mode,
                    .int_from_error,
                    .error_from_int,
                    .reify_slice_arg_ty,
                    .reify_pointer_sentinel_ty,
                    .reify_tuple,
                    .c_va_copy,
                    .c_va_end,
                    .work_item_id,
                    .work_group_size,
                    .work_group_id,
                    .float_op_result_ty,
                    => {
                        const un = zir.extraData(Zir.Inst.UnNode, ext.operand).data;
                        return isValOrRefTainted(ctx, un.operand);
                    },
                    .compile_log, .min_multi, .max_multi => {
                        const nm = zir.extraData(Zir.Inst.NodeMultiOp, ext.operand);
                        const refs = zir.refSlice(nm.end, ext.small);
                        for (refs) |r| {
                            if (isValOrRefTainted(ctx, r)) return true;
                        }
                        return false;
                    },
                    else => return true,
                }
            },
            .pl_node => {
                const pl_idx = data.pl_node.payload_index;
                switch (tag) {
                    .add,
                    .addwrap,
                    .add_sat,
                    .add_unsafe,
                    .sub,
                    .subwrap,
                    .sub_sat,
                    .mul,
                    .mulwrap,
                    .mul_sat,
                    .div,
                    .div_exact,
                    .div_floor,
                    .div_ceil,
                    .div_trunc,
                    .mod,
                    .mod_rem,
                    .rem,
                    .shl,
                    .shl_exact,
                    .shl_sat,
                    .shr,
                    .shr_exact,
                    .bit_and,
                    .bit_or,
                    .xor,
                    .cmp_lt,
                    .cmp_lte,
                    .cmp_eq,
                    .cmp_gte,
                    .cmp_gt,
                    .cmp_neq,
                    .min,
                    .max,
                    .array_cat,
                    .array_type,
                    .vector_type,
                    .error_union_type,
                    .merge_error_sets,
                    .bitcast,
                    .int_cast,
                    .float_cast,
                    .int_from_float,
                    .float_from_int,
                    .ptr_from_int,
                    .enum_from_int,
                    .from_backing_int,
                    .truncate,
                    .splat,
                    .reduce,
                    .has_decl,
                    .has_field,
                    .bit_offset_of,
                    .offset_of,
                    .reify_int,
                    => {
                        const bin = zir.extraData(Zir.Inst.Bin, pl_idx).data;
                        return isValOrRefTainted(ctx, bin.lhs) or isValOrRefTainted(ctx, bin.rhs);
                    },
                    .mul_add => {
                        const ma = zir.extraData(Zir.Inst.MulAdd, pl_idx).data;
                        return isValOrRefTainted(ctx, ma.mulend1) or isValOrRefTainted(ctx, ma.mulend2) or isValOrRefTainted(ctx, ma.addend);
                    },
                    .shuffle => {
                        const sh = zir.extraData(Zir.Inst.Shuffle, pl_idx).data;
                        return isValOrRefTainted(ctx, sh.a) or isValOrRefTainted(ctx, sh.b) or isValOrRefTainted(ctx, sh.mask);
                    },
                    .validate_destructure => {
                        const vd = zir.extraData(Zir.Inst.ValidateDestructure, pl_idx).data;
                        return isValOrRefTainted(ctx, vd.operand);
                    },
                    .array_type_sentinel => {
                        const ats = zir.extraData(Zir.Inst.ArrayTypeSentinel, pl_idx).data;
                        return isValOrRefTainted(ctx, ats.elem_type) or isValOrRefTainted(ctx, ats.len) or isValOrRefTainted(ctx, ats.sentinel);
                    },
                    .decl_literal, .decl_literal_no_coerce => {
                        const f = zir.extraData(Zir.Inst.Field, pl_idx).data;
                        return isValOrRefTainted(ctx, f.lhs);
                    },
                    .struct_init_field_type,
                    .validate_array_init_ty,
                    .validate_array_init_result_ty,
                    .validate_array_init_ref_ty,
                    .validate_ptr_struct_init,
                    .validate_ptr_array_init,
                    .float128,
                    .error_set_decl,
                    => return false,
                    else => return true,
                }
            },
        }
    }

    fn analyzeMethodBody(
        self: *ZirMethodVerifier,
        ctx: *RunContext,
        body: []const Zir.Inst.Index,
        env: *MethodEnv,
        in_defer: bool,
    ) void {
        const zcu = self.zcu;
        const arena = self.arena;
        const zir = ctx.zir;
        const tags = zir.instructions.items(.tag);
        const datas = zir.instructions.items(.data);

        for (body) |inst| {
            if (ctx.failed or !env.reachable) return;
            const idx = @backingInt(inst);
            const tag = tags[idx];
            const data = datas[idx];

            switch (tag) {
                .dbg_stmt,
                .dbg_var_ptr,
                .dbg_var_val,
                .validate_const,
                .validate_ref_ty,
                .validate_struct_init_ty,
                .validate_struct_init_result_ty,
                .ensure_result_used,
                .ensure_result_non_error,
                .ensure_err_union_payload_void,
                .typeof,
                .typeof_builtin,
                .size_of,
                .align_of,
                .bit_size_of,
                .type_info,
                .restore_err_ret_index_unconditional,
                .restore_err_ret_index_fn_entry,
                .struct_init_empty,
                .struct_init_empty_result,
                .struct_init_empty_ref_result,
                => {},
                .alloc,
                .alloc_mut,
                .alloc_inferred,
                .alloc_inferred_mut,
                => {
                    ctx.inst_vals.put(arena, inst, .{ .local_alloc = inst }) catch {
                        ctx.failed = true;
                        return;
                    };
                },
                .ret_ptr => {
                    ctx.inst_vals.put(arena, inst, .{ .local_alloc = inst }) catch {
                        ctx.failed = true;
                        return;
                    };
                },
                .struct_init_field_ptr => {
                    const f = zir.extraData(Zir.Inst.Field, data.pl_node.payload_index).data;
                    if (lookupInstVal(ctx, f.lhs)) |lv| {
                        if (lv == .local_alloc) {
                            ctx.inst_vals.put(arena, inst, lv) catch {
                                ctx.failed = true;
                                return;
                            };
                        } else if (isTaintedVal(ctx, lv, 0)) {
                            ctx.failed = true;
                            return;
                        }
                    }
                },
                .array_init_elem_ptr => {
                    const ep = zir.extraData(Zir.Inst.ElemPtrImm, data.pl_node.payload_index).data;
                    if (lookupInstVal(ctx, ep.ptr)) |pv| {
                        if (pv == .local_alloc) {
                            ctx.inst_vals.put(arena, inst, pv) catch {
                                ctx.failed = true;
                                return;
                            };
                        } else if (isTaintedVal(ctx, pv, 0)) {
                            ctx.failed = true;
                            return;
                        }
                    }
                },
                .resolve_inferred_alloc, .make_ptr_const => {
                    if (lookupInstVal(ctx, data.un_node.operand)) |iv| {
                        ctx.inst_vals.put(arena, inst, iv) catch {
                            ctx.failed = true;
                            return;
                        };
                    }
                    if (!propagateDeclAndScope(arena, ctx, inst, data.un_node.operand)) {
                        ctx.failed = true;
                        return;
                    }
                },
                .decl_ref, .decl_val => {
                    const name = data.str_tok.get(zir.*);
                    if (lookupInScopeChain(zcu, ctx.scope, name)) |target| {
                        if (ctx.spinlock_mode != .none and isGlobalTarget(zcu, target)) {
                            ctx.failed = true;
                            return;
                        }
                        ctx.inst_decl.put(arena, inst, target) catch {
                            ctx.failed = true;
                            return;
                        };
                        if (resolveTargetScope(arena, zcu, target) catch null) |sub_sc| {
                            ctx.inst_scope.put(arena, inst, sub_sc) catch {
                                ctx.failed = true;
                                return;
                            };
                        }
                    }
                },
                .field_ptr, .field_ptr_load => {
                    const f = zir.extraData(Zir.Inst.Field, data.pl_node.payload_index).data;
                    const fname = zir.nullTerminatedString(f.field_name_start);
                    const lhs_inst = f.lhs.toIndexAllowNone() orelse continue;

                    if (ctx.inst_scope.get(lhs_inst)) |sub_sc| {
                        if (lookupInScopeSingle(zcu, sub_sc, fname)) |target| {
                            if (ctx.spinlock_mode != .none and isGlobalTarget(zcu, target)) {
                                ctx.failed = true;
                                return;
                            }
                            ctx.inst_decl.put(arena, inst, target) catch {
                                ctx.failed = true;
                                return;
                            };
                            if (resolveTargetScope(arena, zcu, target) catch null) |next_sc| {
                                ctx.inst_scope.put(arena, inst, next_sc) catch {
                                    ctx.failed = true;
                                    return;
                                };
                            }
                            continue;
                        }
                    }
                    if (ctx.inst_decl.get(lhs_inst)) |dt| {
                        if (tag == .field_ptr_load and isGlobalTarget(zcu, dt)) {
                            ctx.failed = true;
                            return;
                        }
                        ctx.inst_decl.put(arena, inst, dt) catch {
                            ctx.failed = true;
                            return;
                        };
                    }

                    if (ctx.inst_vals.get(lhs_inst)) |raw_lhs_val| {
                        const lhs_val = resolveInstValForAccess(ctx, raw_lhs_val);
                        switch (lhs_val) {
                            .self_ptr => |sp| {
                                if (std.mem.eql(u8, fname, self.info.lock_field_name)) {
                                    if (tag == .field_ptr_load) {
                                        ctx.failed = true;
                                        return;
                                    }
                                    ctx.inst_vals.put(arena, inst, .{ .self_field_ptr = .{
                                        .self_idx = sp.self_idx,
                                        .is_lock_field = true,
                                        .is_sync = false,
                                        .sub_field = false,
                                    } }) catch {
                                        ctx.failed = true;
                                        return;
                                    };
                                } else if (self.info.isSyncField(fname)) {
                                    if (tag == .field_ptr_load) {
                                        ctx.saw_non_sync = true;
                                        if (env.held[sp.self_idx] != .locked_exclusive and env.held[sp.self_idx] != .locked_shared) {
                                            ctx.failed = true;
                                            return;
                                        }
                                    } else {
                                        ctx.inst_vals.put(arena, inst, .{ .self_field_ptr = .{
                                            .self_idx = sp.self_idx,
                                            .is_lock_field = false,
                                            .is_sync = true,
                                            .sub_field = false,
                                        } }) catch {
                                            ctx.failed = true;
                                            return;
                                        };
                                    }
                                } else if (self.info.isNonSyncField(fname)) {
                                    ctx.saw_non_sync = true;
                                    if (env.held[sp.self_idx] != .locked_exclusive and env.held[sp.self_idx] != .locked_shared) {
                                        ctx.failed = true;
                                        return;
                                    }
                                    if (tag == .field_ptr) {
                                        ctx.inst_vals.put(arena, inst, .{ .self_field_ptr = .{
                                            .self_idx = sp.self_idx,
                                            .is_lock_field = false,
                                            .is_sync = false,
                                            .sub_field = false,
                                        } }) catch {
                                            ctx.failed = true;
                                            return;
                                        };
                                    }
                                } else {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .self_field_ptr => |sf| {
                                ctx.saw_non_sync = true;
                                if (env.held[sf.self_idx] != .locked_exclusive and env.held[sf.self_idx] != .locked_shared) {
                                    ctx.failed = true;
                                    return;
                                }
                                if (tag == .field_ptr) {
                                    ctx.inst_vals.put(arena, inst, .{ .self_field_ptr = .{
                                        .self_idx = sf.self_idx,
                                        .is_lock_field = false,
                                        .is_sync = false,
                                        .sub_field = true,
                                    } }) catch {
                                        ctx.failed = true;
                                        return;
                                    };
                                }
                            },
                            .may_alias_self, .anytype_param => {
                                ctx.failed = true;
                                return;
                            },
                            .local_alloc => {
                                if (isTaintedVal(ctx, lhs_val, 0)) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            else => {},
                        }
                    }
                },
                .field_ptr_named, .field_ptr_named_load => {
                    const fn_d = zir.extraData(Zir.Inst.FieldNamed, data.pl_node.payload_index).data;
                    if (isValOrRefTainted(ctx, fn_d.lhs) or isValOrRefTainted(ctx, fn_d.field_name)) {
                        ctx.failed = true;
                        return;
                    }
                    if (refIsGlobalTarget(zcu, ctx, fn_d.lhs)) {
                        ctx.failed = true;
                        return;
                    }
                },
                .elem_ptr, .elem_ptr_node => {
                    const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                    if (isValOrRefTainted(ctx, bin.rhs)) {
                        ctx.failed = true;
                        return;
                    }
                    if (!propagateDeclAndScope(arena, ctx, inst, bin.lhs)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, bin.lhs)) |raw_lv| {
                        const lv = resolveInstValForAccess(ctx, raw_lv);
                        switch (lv) {
                            .self_field_ptr, .self_ptr => {
                                ctx.inst_vals.put(arena, inst, lv) catch {
                                    ctx.failed = true;
                                    return;
                                };
                            },
                            .may_alias_self, .anytype_param => {
                                ctx.failed = true;
                                return;
                            },
                            .local_alloc => {
                                if (isTaintedVal(ctx, lv, 0)) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            else => {},
                        }
                    }
                },
                .elem_ptr_load, .elem_val, .elem_val_imm => {
                    const lhs_ref, const rhs_ref = switch (tag) {
                        .elem_val_imm => .{ data.elem_val_imm.operand, Zir.Inst.Ref.none },
                        else => blk: {
                            const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                            break :blk .{ bin.lhs, bin.rhs };
                        },
                    };
                    if (isValOrRefTainted(ctx, rhs_ref)) {
                        ctx.failed = true;
                        return;
                    }
                    if (refIsGlobalTarget(zcu, ctx, lhs_ref)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, lhs_ref)) |raw_lv| {
                        const lv = resolveInstValForAccess(ctx, raw_lv);
                        switch (lv) {
                            .self_field_ptr => |sf| {
                                ctx.saw_non_sync = true;
                                if (env.held[sf.self_idx] != .locked_exclusive and env.held[sf.self_idx] != .locked_shared) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .self_ptr => |sp| {
                                ctx.saw_non_sync = true;
                                if (env.held[sp.self_idx] != .locked_exclusive and env.held[sp.self_idx] != .locked_shared) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .may_alias_self, .anytype_param => {
                                ctx.failed = true;
                                return;
                            },
                            .local_alloc => {
                                if (isTaintedVal(ctx, lv, 0)) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            else => {},
                        }
                    }
                },
                .for_len => {
                    const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                    if (lookupInstVal(ctx, bin.rhs)) |raw_rv| {
                        const rv = resolveInstValForAccess(ctx, raw_rv);
                        switch (rv) {
                            .self_ptr, .may_alias_self, .anytype_param => {
                                ctx.failed = true;
                                return;
                            },
                            .self_field_ptr => |sf| {
                                if (!sf.is_sync) {
                                    ctx.saw_non_sync = true;
                                    if (env.held[sf.self_idx] != .locked_exclusive and env.held[sf.self_idx] != .locked_shared) {
                                        ctx.failed = true;
                                        return;
                                    }
                                }
                            },
                            .local_alloc => {
                                if (isTaintedVal(ctx, rv, 0)) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            else => {},
                        }
                    }
                },
                .slice_start => {
                    const ss = zir.extraData(Zir.Inst.SliceStart, data.pl_node.payload_index).data;
                    if (isValOrRefTainted(ctx, ss.start)) {
                        ctx.failed = true;
                        return;
                    }
                    if (!propagateDeclAndScope(arena, ctx, inst, ss.lhs)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, ss.lhs)) |raw_lv| {
                        const lv = resolveInstValForAccess(ctx, raw_lv);
                        if (lv == .may_alias_self or lv == .anytype_param or (lv == .local_alloc and isTaintedVal(ctx, lv, 0))) {
                            ctx.failed = true;
                            return;
                        }
                        ctx.inst_vals.put(arena, inst, lv) catch {
                            ctx.failed = true;
                            return;
                        };
                    }
                },
                .slice_end => {
                    const se = zir.extraData(Zir.Inst.SliceEnd, data.pl_node.payload_index).data;
                    if (isValOrRefTainted(ctx, se.start) or isValOrRefTainted(ctx, se.end)) {
                        ctx.failed = true;
                        return;
                    }
                    if (!propagateDeclAndScope(arena, ctx, inst, se.lhs)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, se.lhs)) |raw_lv| {
                        const lv = resolveInstValForAccess(ctx, raw_lv);
                        if (lv == .may_alias_self or lv == .anytype_param or (lv == .local_alloc and isTaintedVal(ctx, lv, 0))) {
                            ctx.failed = true;
                            return;
                        }
                        ctx.inst_vals.put(arena, inst, lv) catch {
                            ctx.failed = true;
                            return;
                        };
                    }
                },
                .slice_sentinel => {
                    const ss = zir.extraData(Zir.Inst.SliceSentinel, data.pl_node.payload_index).data;
                    if (isValOrRefTainted(ctx, ss.start) or isValOrRefTainted(ctx, ss.end) or isValOrRefTainted(ctx, ss.sentinel)) {
                        ctx.failed = true;
                        return;
                    }
                    if (!propagateDeclAndScope(arena, ctx, inst, ss.lhs)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, ss.lhs)) |raw_lv| {
                        const lv = resolveInstValForAccess(ctx, raw_lv);
                        if (lv == .may_alias_self or lv == .anytype_param or (lv == .local_alloc and isTaintedVal(ctx, lv, 0))) {
                            ctx.failed = true;
                            return;
                        }
                        ctx.inst_vals.put(arena, inst, lv) catch {
                            ctx.failed = true;
                            return;
                        };
                    }
                },
                .slice_length => {
                    const sl = zir.extraData(Zir.Inst.SliceLength, data.pl_node.payload_index).data;
                    if (isValOrRefTainted(ctx, sl.start) or isValOrRefTainted(ctx, sl.len) or isValOrRefTainted(ctx, sl.sentinel)) {
                        ctx.failed = true;
                        return;
                    }
                    if (!propagateDeclAndScope(arena, ctx, inst, sl.lhs)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, sl.lhs)) |raw_lv| {
                        const lv = resolveInstValForAccess(ctx, raw_lv);
                        if (lv == .may_alias_self or lv == .anytype_param or (lv == .local_alloc and isTaintedVal(ctx, lv, 0))) {
                            ctx.failed = true;
                            return;
                        }
                        ctx.inst_vals.put(arena, inst, lv) catch {
                            ctx.failed = true;
                            return;
                        };
                    }
                },
                .ptr_cast, .coerce_ptr_elem_ty => {
                    const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                    if (!propagateDeclAndScope(arena, ctx, inst, bin.rhs)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, bin.rhs)) |rv| {
                        ctx.inst_vals.put(arena, inst, rv) catch {
                            ctx.failed = true;
                            return;
                        };
                    }
                },
                .as_node, .as_shift_operand => {
                    const as_d = zir.extraData(Zir.Inst.As, data.pl_node.payload_index).data;
                    if (lookupInstVal(ctx, as_d.operand)) |ov| {
                        ctx.inst_vals.put(arena, inst, ov) catch {
                            ctx.failed = true;
                            return;
                        };
                    }
                    if (!propagateDeclAndScope(arena, ctx, inst, as_d.operand)) {
                        ctx.failed = true;
                        return;
                    }
                },
                .ref => {
                    if (!propagateDeclAndScope(arena, ctx, inst, data.un_tok.operand)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, data.un_tok.operand)) |ov| {
                        if (ov == .local_alloc or isTaintedVal(ctx, ov, 0)) {
                            ctx.inst_vals.put(arena, inst, .{ .local_alloc = inst }) catch {
                                ctx.failed = true;
                                return;
                            };
                            ctx.alloc_holding.put(arena, inst, ov) catch {
                                ctx.failed = true;
                                return;
                            };
                        }
                    }
                },
                .ref_deref,
                .optional_payload_safe_ptr,
                .optional_payload_unsafe_ptr,
                .err_union_payload_unsafe_ptr,
                .optional_payload_safe,
                .optional_payload_unsafe,
                .err_union_payload_unsafe,
                => {
                    if (!propagateDeclAndScope(arena, ctx, inst, data.un_node.operand)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, data.un_node.operand)) |ov| {
                        if (ov != .fallible_lock_res and ov != .try_lock_res) {
                            ctx.inst_vals.put(arena, inst, ov) catch {
                                ctx.failed = true;
                                return;
                            };
                        }
                    }
                },
                .load, .deref => {
                    if (refIsGlobalTarget(zcu, ctx, data.un_node.operand)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, data.un_node.operand)) |ov| {
                        switch (ov) {
                            .local_alloc => |alloc_inst| {
                                if (ctx.alloc_holding.get(alloc_inst)) |hv| {
                                    ctx.inst_vals.put(arena, inst, hv) catch {
                                        ctx.failed = true;
                                        return;
                                    };
                                }
                            },
                            .self_ptr => |sp| {
                                ctx.saw_non_sync = true;
                                if (env.held[sp.self_idx] != .locked_exclusive and env.held[sp.self_idx] != .locked_shared) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .self_field_ptr => |sf| {
                                ctx.saw_non_sync = true;
                                if (env.held[sf.self_idx] != .locked_exclusive and env.held[sf.self_idx] != .locked_shared) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .may_alias_self, .anytype_param => {
                                ctx.failed = true;
                                return;
                            },
                            else => {},
                        }
                    }
                },
                .store_node, .store_to_inferred_ptr => {
                    const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                    const lhs_val_opt = lookupInstVal(ctx, bin.lhs);
                    const rhs_val_opt = lookupInstVal(ctx, bin.rhs);
                    if (lhs_val_opt) |lv| {
                        switch (lv) {
                            .self_ptr => |sp| {
                                ctx.saw_non_sync = true;
                                if (env.held[sp.self_idx] != .locked_exclusive) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .self_field_ptr => |sf| {
                                ctx.saw_non_sync = true;
                                if (env.held[sf.self_idx] != .locked_exclusive) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .may_alias_self, .anytype_param => {
                                ctx.failed = true;
                                return;
                            },
                            .local_alloc => |alloc_inst| {
                                const existing = ctx.alloc_holding.get(alloc_inst);
                                if (existing) |ev| {
                                    const joined = joinInstVal(ctx, ev, rhs_val_opt);
                                    if (joined) |jv| {
                                        ctx.alloc_holding.put(arena, alloc_inst, jv) catch {
                                            ctx.failed = true;
                                            return;
                                        };
                                    } else {
                                        _ = ctx.alloc_holding.remove(alloc_inst);
                                    }
                                } else if (rhs_val_opt) |rv| {
                                    if (rv == .local_alloc or isTaintedVal(ctx, rv, 0)) {
                                        ctx.alloc_holding.put(arena, alloc_inst, rv) catch {
                                            ctx.failed = true;
                                            return;
                                        };
                                    }
                                }
                            },
                            else => {},
                        }
                    }
                    if (refIsGlobalTarget(zcu, ctx, bin.lhs)) {
                        ctx.failed = true;
                        return;
                    }
                    if (rhs_val_opt) |rv| {
                        if (isTaintedVal(ctx, rv, 0)) {
                            const is_local_target = if (lhs_val_opt) |lv| (lv == .local_alloc) else false;
                            if (!is_local_target) {
                                ctx.failed = true;
                                return;
                            }
                        }
                    }
                },
                .memcpy, .memmove => {
                    const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                    if (refIsGlobalTarget(zcu, ctx, bin.lhs)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, bin.lhs)) |raw_lv| {
                        const lv = resolveInstValForAccess(ctx, raw_lv);
                        switch (lv) {
                            .self_ptr => |sp| {
                                ctx.saw_non_sync = true;
                                if (env.held[sp.self_idx] != .locked_exclusive) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .self_field_ptr => |sf| {
                                ctx.saw_non_sync = true;
                                if (env.held[sf.self_idx] != .locked_exclusive) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .may_alias_self, .anytype_param => {
                                ctx.failed = true;
                                return;
                            },
                            .local_alloc => {
                                if (isTaintedVal(ctx, lv, 0)) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            else => {},
                        }
                    }
                    if (lookupInstVal(ctx, bin.rhs)) |rv| {
                        switch (rv) {
                            .self_ptr => |sp| {
                                ctx.saw_non_sync = true;
                                if (env.held[sp.self_idx] != .locked_exclusive and env.held[sp.self_idx] != .locked_shared) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .self_field_ptr => |sf| {
                                ctx.saw_non_sync = true;
                                if (env.held[sf.self_idx] != .locked_exclusive and env.held[sf.self_idx] != .locked_shared) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .may_alias_self, .anytype_param => {
                                ctx.failed = true;
                                return;
                            },
                            .local_alloc => {
                                if (isTaintedVal(ctx, rv, 0)) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            else => {},
                        }
                    }
                },
                .memset => {
                    const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                    if (refIsGlobalTarget(zcu, ctx, bin.lhs)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, bin.lhs)) |raw_lv| {
                        const lv = resolveInstValForAccess(ctx, raw_lv);
                        switch (lv) {
                            .self_ptr => |sp| {
                                ctx.saw_non_sync = true;
                                if (env.held[sp.self_idx] != .locked_exclusive) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .self_field_ptr => |sf| {
                                ctx.saw_non_sync = true;
                                if (env.held[sf.self_idx] != .locked_exclusive) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .may_alias_self, .anytype_param => {
                                ctx.failed = true;
                                return;
                            },
                            .local_alloc => {
                                if (isTaintedVal(ctx, lv, 0)) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            else => {},
                        }
                    }
                    if (isValOrRefTainted(ctx, bin.rhs)) {
                        ctx.failed = true;
                        return;
                    }
                },
                .atomic_load => {
                    const al = zir.extraData(Zir.Inst.AtomicLoad, data.pl_node.payload_index).data;
                    if (isValOrRefTainted(ctx, al.ptr) or refIsGlobalTarget(zcu, ctx, al.ptr)) {
                        ctx.failed = true;
                        return;
                    }
                },
                .atomic_store => {
                    const as_d = zir.extraData(Zir.Inst.AtomicStore, data.pl_node.payload_index).data;
                    if (isValOrRefTainted(ctx, as_d.ptr) or isValOrRefTainted(ctx, as_d.operand) or refIsGlobalTarget(zcu, ctx, as_d.ptr)) {
                        ctx.failed = true;
                        return;
                    }
                },
                .atomic_rmw => {
                    const rmw = zir.extraData(Zir.Inst.AtomicRmw, data.pl_node.payload_index).data;
                    if (isValOrRefTainted(ctx, rmw.ptr) or isValOrRefTainted(ctx, rmw.operand) or refIsGlobalTarget(zcu, ctx, rmw.ptr)) {
                        ctx.failed = true;
                        return;
                    }
                },
                .struct_init, .struct_init_ref => {
                    const ex = zir.extraData(Zir.Inst.StructInit, data.pl_node.payload_index);
                    var item_idx: usize = ex.end;
                    var fi: u32 = 0;
                    while (fi < ex.data.fields_len) : (fi += 1) {
                        const item = zir.extraData(Zir.Inst.StructInit.Item, item_idx);
                        item_idx = item.end;
                        if (isValOrRefTainted(ctx, item.data.init)) {
                            ctx.inst_vals.put(arena, inst, .may_alias_self) catch {
                                ctx.failed = true;
                                return;
                            };
                        }
                    }
                },
                .struct_init_anon => {
                    const ex = zir.extraData(Zir.Inst.StructInitAnon, data.pl_node.payload_index);
                    var item_idx: usize = ex.end;
                    var fi: u32 = 0;
                    while (fi < ex.data.fields_len) : (fi += 1) {
                        const item = zir.extraData(Zir.Inst.StructInitAnon.Item, item_idx);
                        item_idx = item.end;
                        if (isValOrRefTainted(ctx, item.data.init)) {
                            ctx.inst_vals.put(arena, inst, .may_alias_self) catch {
                                ctx.failed = true;
                                return;
                            };
                        }
                    }
                },
                .array_init_anon, .array_init, .array_init_ref => {
                    const ex = zir.extraData(Zir.Inst.MultiOp, data.pl_node.payload_index);
                    const ops = zir.refSlice(ex.end, ex.data.operands_len);
                    const elem_ops = if (tag == .array_init_anon) ops else if (ops.len > 1) ops[1..] else &.{};
                    for (elem_ops) |op_ref| {
                        if (isValOrRefTainted(ctx, op_ref)) {
                            ctx.inst_vals.put(arena, inst, .may_alias_self) catch {
                                ctx.failed = true;
                                return;
                            };
                            break;
                        }
                    }
                },
                .union_init => {
                    const ui = zir.extraData(Zir.Inst.UnionInit, data.pl_node.payload_index).data;
                    if (isValOrRefTainted(ctx, ui.init)) {
                        ctx.inst_vals.put(arena, inst, .may_alias_self) catch {
                            ctx.failed = true;
                            return;
                        };
                    }
                },
                .bool_not => {
                    if (lookupInstVal(ctx, data.un_node.operand)) |ov| {
                        if (ov == .try_lock_res and ov.try_lock_res.kind == .boolean) {
                            var next = ov.try_lock_res;
                            next.true_means_locked = !next.true_means_locked;
                            ctx.inst_vals.put(arena, inst, .{ .try_lock_res = next }) catch {
                                ctx.failed = true;
                                return;
                            };
                        } else if (isTaintedVal(ctx, ov, 0)) {
                            ctx.failed = true;
                            return;
                        }
                    }
                },
                .is_non_null, .is_non_err => {
                    if (lookupInstVal(ctx, data.un_node.operand)) |ov| {
                        if (ov == .try_lock_res and ov.try_lock_res.kind == .opt_cmpxchg) {
                            ctx.inst_vals.put(arena, inst, .{ .try_lock_res = .{
                                .self_idx = ov.try_lock_res.self_idx,
                                .lock_mode = ov.try_lock_res.lock_mode,
                                .kind = .boolean,
                                .true_means_locked = false,
                            } }) catch {
                                ctx.failed = true;
                                return;
                            };
                        }
                        // Testing nullness/errorness of a pointer/optional does not dereference or escape it
                    }
                },
                .is_non_null_ptr, .is_non_err_ptr => {
                    if (lookupInstVal(ctx, data.un_node.operand)) |ov| {
                        switch (ov) {
                            .self_ptr => |sp| {
                                ctx.saw_non_sync = true;
                                if (env.held[sp.self_idx] != .locked_exclusive and env.held[sp.self_idx] != .locked_shared) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .self_field_ptr => |sf| {
                                ctx.saw_non_sync = true;
                                if (env.held[sf.self_idx] != .locked_exclusive and env.held[sf.self_idx] != .locked_shared) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            .may_alias_self, .anytype_param => {
                                ctx.failed = true;
                                return;
                            },
                            .local_alloc => {
                                if (isTaintedVal(ctx, ov, 0)) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            else => {},
                        }
                    }
                },
                .cmp_eq, .cmp_neq => {
                    const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                    const is_eq = (tag == .cmp_eq);
                    const lhs_v = lookupInstVal(ctx, bin.lhs);
                    const rhs_v = lookupInstVal(ctx, bin.rhs);
                    const tl_opt, const other_ref = if (lhs_v != null and lhs_v.? == .try_lock_res)
                        .{ lhs_v.?.try_lock_res, bin.rhs }
                    else if (rhs_v != null and rhs_v.? == .try_lock_res)
                        .{ rhs_v.?.try_lock_res, bin.lhs }
                    else
                        .{ null, .none };
                    if (tl_opt) |tl| {
                        var new_true_means_locked: ?bool = null;
                        switch (tl.kind) {
                            .boolean => {
                                if (zirBoolConst(zir, other_ref)) |b| {
                                    new_true_means_locked = if (b == is_eq) tl.true_means_locked else !tl.true_means_locked;
                                }
                            },
                            .opt_cmpxchg => {
                                if (zirIsNullConst(zir, other_ref)) {
                                    new_true_means_locked = is_eq;
                                }
                            },
                            .swap => {
                                if (isUnlockedVal(zir, other_ref)) {
                                    new_true_means_locked = is_eq;
                                } else if (isLockedVal(zir, other_ref)) {
                                    new_true_means_locked = !is_eq;
                                }
                            },
                        }
                        if (new_true_means_locked) |tml| {
                            ctx.inst_vals.put(arena, inst, .{ .try_lock_res = .{
                                .self_idx = tl.self_idx,
                                .lock_mode = tl.lock_mode,
                                .kind = .boolean,
                                .true_means_locked = tml,
                            } }) catch {
                                ctx.failed = true;
                                return;
                            };
                        }
                    } else if (isValOrRefTainted(ctx, bin.lhs) or isValOrRefTainted(ctx, bin.rhs)) {
                        ctx.failed = true;
                        return;
                    }
                },
                .int_from_ptr => {
                    if (isValOrRefTainted(ctx, data.un_node.operand)) {
                        ctx.failed = true;
                        return;
                    }
                },
                .builtin_call => {
                    if (ctx.spinlock_mode != .none) {
                        ctx.failed = true;
                        return;
                    }
                    const bc = zir.extraData(Zir.Inst.BuiltinCall, data.pl_node.payload_index).data;
                    if (isValOrRefTainted(ctx, bc.args) or isValOrRefTainted(ctx, bc.callee) or isValOrRefTainted(ctx, bc.modifier)) {
                        ctx.failed = true;
                        return;
                    }
                },
                .field_call => {
                    const pl = data.pl_node;
                    const fc = zir.extraData(Zir.Inst.FieldCall, pl.payload_index);
                    const fname = zir.nullTerminatedString(fc.data.field_name_start);
                    const args_len = fc.data.flags.args_len;
                    var arg_refs: std.ArrayList(Zir.Inst.Ref) = .empty;
                    if (args_len > 0) {
                        var arg_i: u32 = 0;
                        var prev_off: u32 = args_len;
                        while (arg_i < args_len) : (arg_i += 1) {
                            const end_off = zir.extra[fc.end + arg_i];
                            const arg_body = zir.bodySlice(fc.end + prev_off, end_off - prev_off);
                            prev_off = end_off;
                            self.analyzeMethodBody(ctx, arg_body, env, in_defer);
                            if (ctx.failed or !env.reachable) return;
                            arg_refs.append(arena, argBodyResultRef(zir, arg_body)) catch {
                                ctx.failed = true;
                                return;
                            };
                        }
                    }
                    const args_slice = arg_refs.items;

                    if (refIsGlobalTarget(zcu, ctx, fc.data.obj_ptr)) {
                        ctx.failed = true;
                        return;
                    }
                    for (args_slice) |ar| {
                        if (refIsGlobalTarget(zcu, ctx, ar)) {
                            ctx.failed = true;
                            return;
                        }
                    }

                    const recv_val_opt = lookupInstVal(ctx, fc.data.obj_ptr);
                    if (recv_val_opt) |raw_rv| {
                        const rv = resolveInstValForAccess(ctx, raw_rv);
                        switch (rv) {
                            .self_field_ptr => |sf| {
                                if (sf.is_lock_field and !sf.sub_field) {
                                    self.handleLockFieldCall(ctx, inst, sf.self_idx, fname, args_slice, env);
                                } else if (sf.is_sync and !sf.sub_field and ctx.spinlock_mode == .none) {
                                    for (args_slice) |ar| {
                                        if (isValOrRefTainted(ctx, ar)) {
                                            ctx.failed = true;
                                            return;
                                        }
                                    }
                                } else {
                                    if (ctx.spinlock_mode != .none) {
                                        ctx.failed = true;
                                        return;
                                    }
                                    ctx.saw_non_sync = true;
                                    if (env.held[sf.self_idx] != .locked_exclusive) {
                                        ctx.failed = true;
                                        return;
                                    }
                                    ctx.inst_vals.put(arena, inst, .may_alias_self) catch {
                                        ctx.failed = true;
                                        return;
                                    };
                                }
                                continue;
                            },
                            .self_ptr => |sp| {
                                if (ctx.spinlock_mode != .none) {
                                    ctx.failed = true;
                                    return;
                                }
                                self.handleSelfMethodCall(ctx, sp.self_idx, fname, args_slice, env);
                                continue;
                            },
                            .anytype_param, .may_alias_self => {
                                ctx.failed = true;
                                return;
                            },
                            .local_alloc => {
                                if (isTaintedVal(ctx, rv, 0)) {
                                    ctx.failed = true;
                                    return;
                                }
                            },
                            else => {},
                        }
                    }

                    if (ctx.spinlock_mode != .none) {
                        const is_spin_hint = if (args_slice.len == 0) blk: {
                            const oi = fc.data.obj_ptr.toIndexAllowNone() orelse break :blk false;
                            const sc = ctx.inst_scope.get(oi) orelse break :blk false;
                            const target = lookupInScopeSingle(zcu, sc, fname) orelse break :blk false;
                            break :blk isSpinLoopHintTarget(zcu, target);
                        } else false;
                        if (!is_spin_hint) {
                            ctx.failed = true;
                            return;
                        }
                        continue;
                    }
                    for (args_slice) |ar| {
                        if (isValOrRefTainted(ctx, ar)) {
                            ctx.failed = true;
                            return;
                        }
                    }
                },
                .call => {
                    const pl = data.pl_node;
                    const c = zir.extraData(Zir.Inst.Call, pl.payload_index);
                    const args_len = c.data.flags.args_len;
                    var arg_refs: std.ArrayList(Zir.Inst.Ref) = .empty;
                    if (args_len > 0) {
                        var arg_i: u32 = 0;
                        var prev_off: u32 = args_len;
                        while (arg_i < args_len) : (arg_i += 1) {
                            const end_off = zir.extra[c.end + arg_i];
                            const arg_body = zir.bodySlice(c.end + prev_off, end_off - prev_off);
                            prev_off = end_off;
                            self.analyzeMethodBody(ctx, arg_body, env, in_defer);
                            if (ctx.failed or !env.reachable) return;
                            arg_refs.append(arena, argBodyResultRef(zir, arg_body)) catch {
                                ctx.failed = true;
                                return;
                            };
                        }
                    }
                    const args_slice = arg_refs.items;

                    if (isValOrRefTainted(ctx, c.data.callee) or refIsGlobalTarget(zcu, ctx, c.data.callee)) {
                        ctx.failed = true;
                        return;
                    }
                    if (ctx.spinlock_mode != .none) {
                        const is_spin_hint = if (c.data.callee.toIndexAllowNone()) |ci| blk: {
                            const dt = ctx.inst_decl.get(ci) orelse break :blk false;
                            break :blk args_slice.len == 0 and isSpinLoopHintTarget(zcu, dt);
                        } else false;
                        if (!is_spin_hint) {
                            ctx.failed = true;
                            return;
                        }
                        continue;
                    }

                    var handled_self_ns_call = false;
                    if (c.data.callee.toIndexAllowNone()) |ci| {
                        if (ctx.inst_decl.get(ci)) |dt| {
                            if (dt == .nav) {
                                const nav = dt.nav;
                                const nav_obj = zcu.intern_pool.getNav(nav);
                                const in_s_ns = if (nav_obj.analysis) |a| a.namespace == self.info.namespace else false;
                                if (in_s_ns and args_slice.len > 0) {
                                    if (lookupInstVal(ctx, args_slice[0])) |av0| {
                                        if (av0 == .self_ptr) {
                                            const fname = nav_obj.name.toSlice(&zcu.intern_pool);
                                            self.handleSelfMethodCall(ctx, av0.self_ptr.self_idx, fname, args_slice[1..], env);
                                            handled_self_ns_call = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (!handled_self_ns_call) {
                        for (args_slice) |ar| {
                            if (isValOrRefTainted(ctx, ar) or refIsGlobalTarget(zcu, ctx, ar)) {
                                ctx.failed = true;
                                return;
                            }
                        }
                    }
                },
                .extended => {
                    const ext = data.extended;
                    switch (ext.opcode) {
                        .alloc => {
                            ctx.inst_vals.put(arena, inst, .{ .local_alloc = inst }) catch {
                                ctx.failed = true;
                                return;
                            };
                        },
                        .ptr_cast_full, .error_cast => {
                            const bin = zir.extraData(Zir.Inst.BinNode, ext.operand).data;
                            if (!propagateDeclAndScope(arena, ctx, inst, bin.rhs)) {
                                ctx.failed = true;
                                return;
                            }
                            if (lookupInstVal(ctx, bin.rhs)) |rv| {
                                ctx.inst_vals.put(arena, inst, rv) catch {
                                    ctx.failed = true;
                                    return;
                                };
                            }
                        },
                        .ptr_cast_no_dest => {
                            const un = zir.extraData(Zir.Inst.UnNode, ext.operand).data;
                            if (!propagateDeclAndScope(arena, ctx, inst, un.operand)) {
                                ctx.failed = true;
                                return;
                            }
                            if (lookupInstVal(ctx, un.operand)) |ov| {
                                ctx.inst_vals.put(arena, inst, ov) catch {
                                    ctx.failed = true;
                                    return;
                                };
                            }
                        },
                        .select => {
                            const sel = zir.extraData(Zir.Inst.Select, ext.operand).data;
                            if (isValOrRefTainted(ctx, sel.pred)) {
                                ctx.failed = true;
                                return;
                            }
                            if (joinInstVal(ctx, lookupInstVal(ctx, sel.a), lookupInstVal(ctx, sel.b))) |jv| {
                                ctx.inst_vals.put(arena, inst, jv) catch {
                                    ctx.failed = true;
                                    return;
                                };
                            }
                        },
                        .cmpxchg => {
                            const cx = zir.extraData(Zir.Inst.Cmpxchg, ext.operand).data;
                            if (isValOrRefTainted(ctx, cx.ptr) or
                                isValOrRefTainted(ctx, cx.expected_value) or
                                isValOrRefTainted(ctx, cx.new_value) or
                                refIsGlobalTarget(zcu, ctx, cx.ptr))
                            {
                                ctx.failed = true;
                                return;
                            }
                        },
                        .field_parent_ptr => {
                            ctx.failed = true;
                            return;
                        },
                        else => {
                            if (checkUnhandledInstTaint(ctx, inst)) {
                                ctx.failed = true;
                                return;
                            }
                        },
                    }
                },

                // Exits
                .ret_node => {
                    if (isValOrRefTainted(ctx, data.un_node.operand)) {
                        ctx.failed = true;
                        return;
                    }
                    for (0..ctx.num_self_params) |i| {
                        if (env.held[i] != ctx.expected_exit) {
                            ctx.failed = true;
                            return;
                        }
                    }
                    env.reachable = false;
                },
                .ret_implicit => {
                    if (isValOrRefTainted(ctx, data.un_tok.operand)) {
                        ctx.failed = true;
                        return;
                    }
                    for (0..ctx.num_self_params) |i| {
                        if (env.held[i] != ctx.expected_exit) {
                            ctx.failed = true;
                            return;
                        }
                    }
                    env.reachable = false;
                },
                .ret_load => {
                    if (isValOrRefTainted(ctx, data.un_node.operand)) {
                        ctx.failed = true;
                        return;
                    }
                    for (0..ctx.num_self_params) |i| {
                        if (env.held[i] != ctx.expected_exit) {
                            ctx.failed = true;
                            return;
                        }
                    }
                    env.reachable = false;
                },
                .ret_err_value => {
                    for (0..ctx.num_self_params) |i| {
                        if (env.held[i] != ctx.expected_exit) {
                            ctx.failed = true;
                            return;
                        }
                    }
                    env.reachable = false;
                },
                .@"unreachable", .trap => {
                    env.reachable = false;
                },

                // Control flow
                .@"defer" => {
                    const d = data.@"defer";
                    const sub = zir.bodySlice(d.index, d.len);
                    self.analyzeMethodBody(ctx, sub, env, true);
                },
                .@"break", .break_inline => {
                    const br = zir.extraData(Zir.Inst.Break, data.@"break".payload_index).data;
                    const target_block = br.block_inst;
                    if (in_defer and target_block == @as(Zir.Inst.Index, @enumFromInt(0))) {
                        return;
                    }
                    if (ctx.block_exits.getPtr(target_block)) |exit_slot| {
                        _ = MethodEnv.joinFrom(exit_slot, env.*, ctx.num_self_params);
                        recordBlockExitVal(ctx, target_block, lookupInstVal(ctx, data.@"break".operand));
                        env.reachable = false;
                    } else if (tag == .break_inline) {
                        return;
                    } else {
                        ctx.failed = true;
                        return;
                    }
                },
                .repeat => {
                    if (ctx.cur_loop_repeat) |slot| {
                        _ = MethodEnv.joinFrom(slot, env.*, ctx.num_self_params);
                    } else {
                        ctx.failed = true;
                        return;
                    }
                    env.reachable = false;
                },
                .repeat_inline => {
                    if (ctx.cur_inline_loop_repeat) |slot| {
                        _ = MethodEnv.joinFrom(slot, env.*, ctx.num_self_params);
                    } else {
                        ctx.failed = true;
                        return;
                    }
                    env.reachable = false;
                },
                .block, .block_inline => {
                    const ex = zir.extraData(Zir.Inst.Block, data.pl_node.payload_index);
                    const sub = zir.bodySlice(ex.end, ex.data.body_len);
                    if (tag == .block_inline and bodyHasRepeatInline(zir, sub)) {
                        var header_env = env.*;
                        var exit_acc: MethodEnv = .{ .reachable = false };
                        var exit_val_acc: BlockExitVal = .{};
                        const saved_inline_repeat = ctx.cur_inline_loop_repeat;
                        defer ctx.cur_inline_loop_repeat = saved_inline_repeat;

                        var iter: usize = 0;
                        while (iter < 6) : (iter += 1) {
                            ctx.block_exits.put(arena, inst, .{ .reachable = false }) catch {
                                ctx.failed = true;
                                return;
                            };
                            ctx.block_exit_vals.put(arena, inst, .{}) catch {
                                ctx.failed = true;
                                return;
                            };
                            var rep_env: MethodEnv = .{ .reachable = false };
                            ctx.cur_inline_loop_repeat = &rep_env;
                            var iter_env = header_env;
                            self.analyzeMethodBody(ctx, sub, &iter_env, in_defer);
                            if (ctx.failed) {
                                _ = ctx.block_exits.fetchRemove(inst);
                                _ = ctx.block_exit_vals.fetchRemove(inst);
                                return;
                            }
                            if (iter_env.reachable) {
                                if (ctx.block_exits.getPtr(inst)) |es| {
                                    _ = MethodEnv.joinFrom(es, iter_env, ctx.num_self_params);
                                }
                            }
                            const iter_exit = if (ctx.block_exits.fetchRemove(inst)) |kv| kv.value else MethodEnv{ .reachable = false };
                            _ = MethodEnv.joinFrom(&exit_acc, iter_exit, ctx.num_self_params);
                            if (ctx.block_exit_vals.fetchRemove(inst)) |ev_kv| {
                                if (ev_kv.value.set) {
                                    if (!exit_val_acc.set) {
                                        exit_val_acc = ev_kv.value;
                                    } else {
                                        exit_val_acc.val = joinInstVal(ctx, exit_val_acc.val, ev_kv.value.val);
                                    }
                                }
                            }
                            if (!rep_env.reachable) break;
                            if (!MethodEnv.joinFrom(&header_env, rep_env, ctx.num_self_params)) break;
                        }
                        env.* = exit_acc;
                        if (exit_val_acc.set) {
                            if (exit_val_acc.val) |ev| {
                                ctx.inst_vals.put(arena, inst, ev) catch {
                                    ctx.failed = true;
                                    return;
                                };
                            }
                        }
                    } else {
                        ctx.block_exits.put(arena, inst, .{ .reachable = false }) catch {
                            ctx.failed = true;
                            return;
                        };
                        ctx.block_exit_vals.put(arena, inst, .{}) catch {
                            ctx.failed = true;
                            return;
                        };
                        self.analyzeMethodBody(ctx, sub, env, in_defer);
                        if (ctx.failed) {
                            _ = ctx.block_exits.fetchRemove(inst);
                            _ = ctx.block_exit_vals.fetchRemove(inst);
                            return;
                        }
                        if (env.reachable) {
                            if (ctx.block_exits.getPtr(inst)) |exit_slot| {
                                _ = MethodEnv.joinFrom(exit_slot, env.*, ctx.num_self_params);
                            }
                        }
                        const exit_env = if (ctx.block_exits.fetchRemove(inst)) |kv| kv.value else MethodEnv{ .reachable = false };
                        env.* = exit_env;
                        if (ctx.block_exit_vals.fetchRemove(inst)) |ev_kv| {
                            if (ev_kv.value.set) {
                                if (ev_kv.value.val) |ev| {
                                    ctx.inst_vals.put(arena, inst, ev) catch {
                                        ctx.failed = true;
                                        return;
                                    };
                                }
                            }
                        }
                    }
                },
                .loop => {
                    const ex = zir.extraData(Zir.Inst.Block, data.pl_node.payload_index);
                    const sub = zir.bodySlice(ex.end, ex.data.body_len);
                    var header_env = env.*;
                    var exit_acc: MethodEnv = .{ .reachable = false };
                    var exit_val_acc: BlockExitVal = .{};
                    const saved_repeat = ctx.cur_loop_repeat;
                    defer ctx.cur_loop_repeat = saved_repeat;

                    var iter: usize = 0;
                    while (iter < 6) : (iter += 1) {
                        ctx.block_exits.put(arena, inst, .{ .reachable = false }) catch {
                            ctx.failed = true;
                            return;
                        };
                        ctx.block_exit_vals.put(arena, inst, .{}) catch {
                            ctx.failed = true;
                            return;
                        };
                        var rep_env: MethodEnv = .{ .reachable = false };
                        ctx.cur_loop_repeat = &rep_env;
                        var iter_env = header_env;
                        self.analyzeMethodBody(ctx, sub, &iter_env, in_defer);
                        if (ctx.failed) {
                            _ = ctx.block_exits.fetchRemove(inst);
                            _ = ctx.block_exit_vals.fetchRemove(inst);
                            return;
                        }
                        if (iter_env.reachable) {
                            if (ctx.block_exits.getPtr(inst)) |es| {
                                _ = MethodEnv.joinFrom(es, iter_env, ctx.num_self_params);
                            }
                        }
                        const iter_exit = if (ctx.block_exits.fetchRemove(inst)) |kv| kv.value else MethodEnv{ .reachable = false };
                        _ = MethodEnv.joinFrom(&exit_acc, iter_exit, ctx.num_self_params);
                        if (ctx.block_exit_vals.fetchRemove(inst)) |ev_kv| {
                            if (ev_kv.value.set) {
                                if (!exit_val_acc.set) {
                                    exit_val_acc = ev_kv.value;
                                } else {
                                    exit_val_acc.val = joinInstVal(ctx, exit_val_acc.val, ev_kv.value.val);
                                }
                            }
                        }
                        if (!rep_env.reachable) break;
                        if (!MethodEnv.joinFrom(&header_env, rep_env, ctx.num_self_params)) break;
                    }
                    env.* = exit_acc;
                    if (exit_val_acc.set) {
                        if (exit_val_acc.val) |ev| {
                            ctx.inst_vals.put(arena, inst, ev) catch {
                                ctx.failed = true;
                                return;
                            };
                        }
                    }
                },
                .condbr, .condbr_inline => {
                    const ex = zir.extraData(Zir.Inst.CondBr, data.pl_node.payload_index);
                    const then_b = zir.bodySlice(ex.end, ex.data.then_body_len);
                    const else_b = zir.bodySlice(ex.end + then_b.len, ex.data.else_body_len);

                    var then_env = env.*;
                    var else_env = env.*;
                    if (lookupInstVal(ctx, ex.data.condition)) |cv| {
                        if (cv == .try_lock_res and cv.try_lock_res.kind == .boolean) {
                            const tl = cv.try_lock_res;
                            if (tl.true_means_locked) {
                                if (then_env.held[tl.self_idx] == .unlocked) {
                                    then_env.held[tl.self_idx] = tl.lock_mode;
                                } else {
                                    then_env.held[tl.self_idx] = .maybe;
                                }
                                if (else_env.held[tl.self_idx] != .unlocked) {
                                    else_env.held[tl.self_idx] = .maybe;
                                }
                            } else {
                                if (then_env.held[tl.self_idx] != .unlocked) {
                                    then_env.held[tl.self_idx] = .maybe;
                                }
                                if (else_env.held[tl.self_idx] == .unlocked) {
                                    else_env.held[tl.self_idx] = tl.lock_mode;
                                } else {
                                    else_env.held[tl.self_idx] = .maybe;
                                }
                            }
                        } else if (isTaintedVal(ctx, cv, 0)) {
                            ctx.failed = true;
                            return;
                        }
                    }

                    self.analyzeMethodBody(ctx, then_b, &then_env, in_defer);
                    if (ctx.failed) return;
                    self.analyzeMethodBody(ctx, else_b, &else_env, in_defer);
                    if (ctx.failed) return;

                    var joined: MethodEnv = .{ .reachable = false };
                    _ = MethodEnv.joinFrom(&joined, then_env, ctx.num_self_params);
                    _ = MethodEnv.joinFrom(&joined, else_env, ctx.num_self_params);
                    env.* = joined;
                },
                .@"try", .try_ptr => {
                    const ex = zir.extraData(Zir.Inst.Try, data.pl_node.payload_index);
                    const err_b = zir.bodySlice(ex.end, ex.data.body_len);
                    var err_env = env.*;
                    self.analyzeMethodBody(ctx, err_b, &err_env, in_defer);
                    if (ctx.failed) return;
                    if (err_env.reachable) {
                        _ = MethodEnv.joinFrom(env, err_env, ctx.num_self_params);
                    }

                    if (!propagateDeclAndScope(arena, ctx, inst, ex.data.operand)) {
                        ctx.failed = true;
                        return;
                    }
                    if (lookupInstVal(ctx, ex.data.operand)) |ov| {
                        if (ov == .fallible_lock_res) {
                            const fl = ov.fallible_lock_res;
                            if (env.held[fl.self_idx] == .unlocked) {
                                env.held[fl.self_idx] = fl.lock_mode;
                            } else {
                                env.held[fl.self_idx] = .maybe;
                            }
                        } else if (ov != .try_lock_res) {
                            ctx.inst_vals.put(arena, inst, ov) catch {
                                ctx.failed = true;
                                return;
                            };
                        }
                    }
                },
                .switch_block, .switch_block_ref, .switch_block_err_union => {
                    const sw = zir.getSwitchBlock(inst);
                    if (sw.has_continue) {
                        ctx.failed = true;
                        return;
                    }
                    ctx.block_exits.put(arena, inst, .{ .reachable = false }) catch {
                        ctx.failed = true;
                        return;
                    };
                    ctx.block_exit_vals.put(arena, inst, .{}) catch {
                        ctx.failed = true;
                        return;
                    };
                    const fallible_opt = if (tag == .switch_block_err_union) blk: {
                        if (lookupInstVal(ctx, sw.main_operand)) |ov| {
                            if (ov == .fallible_lock_res) break :blk ov.fallible_lock_res;
                        }
                        break :blk null;
                    } else null;

                    if (sw.payload_capture_placeholder.unwrap()) |ph| {
                        _ = propagateDeclAndScope(arena, ctx, ph, sw.main_operand);
                        if (lookupInstVal(ctx, sw.main_operand)) |ov| {
                            if (ov != .fallible_lock_res and ov != .try_lock_res) {
                                ctx.inst_vals.put(arena, ph, ov) catch {
                                    ctx.failed = true;
                                    return;
                                };
                            }
                        }
                    }

                    if (sw.non_err_case) |nec| {
                        var case_env = env.*;
                        if (fallible_opt) |fl| {
                            if (case_env.held[fl.self_idx] == .unlocked) {
                                case_env.held[fl.self_idx] = fl.lock_mode;
                            } else {
                                case_env.held[fl.self_idx] = .maybe;
                            }
                        }
                        self.analyzeMethodBody(ctx, nec.body, &case_env, in_defer);
                        if (ctx.failed) {
                            _ = ctx.block_exits.fetchRemove(inst);
                            _ = ctx.block_exit_vals.fetchRemove(inst);
                            return;
                        }
                        if (case_env.reachable) {
                            if (ctx.block_exits.getPtr(inst)) |es| _ = MethodEnv.joinFrom(es, case_env, ctx.num_self_params);
                        }
                    }
                    if (sw.else_case) |ec| {
                        var case_env = env.*;
                        self.analyzeMethodBody(ctx, ec.body, &case_env, in_defer);
                        if (ctx.failed) {
                            _ = ctx.block_exits.fetchRemove(inst);
                            _ = ctx.block_exit_vals.fetchRemove(inst);
                            return;
                        }
                        if (case_env.reachable) {
                            if (ctx.block_exits.getPtr(inst)) |es| _ = MethodEnv.joinFrom(es, case_env, ctx.num_self_params);
                        }
                    }
                    var extra_index = sw.end;
                    var case_it = sw.iterateCases();
                    while (case_it.next()) |case| {
                        const prong_body = zir.bodySlice(extra_index, case.prong_info.body_len);
                        extra_index += prong_body.len;
                        var case_env = env.*;
                        self.analyzeMethodBody(ctx, prong_body, &case_env, in_defer);
                        if (ctx.failed) {
                            _ = ctx.block_exits.fetchRemove(inst);
                            _ = ctx.block_exit_vals.fetchRemove(inst);
                            return;
                        }
                        if (case_env.reachable) {
                            if (ctx.block_exits.getPtr(inst)) |es| _ = MethodEnv.joinFrom(es, case_env, ctx.num_self_params);
                        }
                        for (case.item_infos) |ii| {
                            if (ii.bodyLen()) |bl| extra_index += bl;
                        }
                        for (case.range_infos) |ri| {
                            if (ri[0].bodyLen()) |bl| extra_index += bl;
                            if (ri[1].bodyLen()) |bl| extra_index += bl;
                        }
                    }
                    const exit_env = if (ctx.block_exits.fetchRemove(inst)) |kv| kv.value else MethodEnv{ .reachable = false };
                    env.* = exit_env;
                    if (ctx.block_exit_vals.fetchRemove(inst)) |ev_kv| {
                        if (ev_kv.value.set) {
                            if (ev_kv.value.val) |ev| {
                                ctx.inst_vals.put(arena, inst, ev) catch {
                                    ctx.failed = true;
                                    return;
                                };
                            }
                        }
                    }
                },
                .bool_br_and, .bool_br_or => {
                    const ex = zir.extraData(Zir.Inst.BoolBr, data.pl_node.payload_index);
                    if (isValOrRefTainted(ctx, ex.data.lhs)) {
                        ctx.failed = true;
                        return;
                    }
                    const sub = zir.bodySlice(ex.end, ex.data.body_len);
                    var sub_env = env.*;
                    self.analyzeMethodBody(ctx, sub, &sub_env, in_defer);
                    if (ctx.failed) return;
                    _ = MethodEnv.joinFrom(env, sub_env, ctx.num_self_params);
                },
                .block_comptime => {
                    const ex = zir.extraData(Zir.Inst.BlockComptime, data.pl_node.payload_index);
                    const sub = zir.bodySlice(ex.end, ex.data.body_len);
                    self.analyzeMethodBody(ctx, sub, env, in_defer);
                },
                else => {
                    if (checkUnhandledInstTaint(ctx, inst)) {
                        ctx.failed = true;
                        return;
                    }
                },
            }
        }
    }

    fn handleLockFieldCall(
        self: *ZirMethodVerifier,
        ctx: *RunContext,
        inst: Zir.Inst.Index,
        self_idx: u2,
        fname: []const u8,
        args: []const Zir.Inst.Ref,
        env: *MethodEnv,
    ) void {
        const arena = self.arena;
        const zir = ctx.zir;
        switch (self.info.lock_kind) {
            .mutex, .rwlock => {
                ctx.saw_lock_op = true;
                if (std.mem.eql(u8, fname, "lock")) {
                    if (self.lock_field_is_io) {
                        ctx.inst_vals.put(arena, inst, .{ .fallible_lock_res = .{
                            .self_idx = self_idx,
                            .lock_mode = .locked_exclusive,
                        } }) catch {
                            ctx.failed = true;
                        };
                    } else {
                        if (env.held[self_idx] == .unlocked) {
                            env.held[self_idx] = .locked_exclusive;
                        } else {
                            ctx.failed = true;
                        }
                    }
                    return;
                }
                if (std.mem.eql(u8, fname, "lockUncancelable")) {
                    if (env.held[self_idx] == .unlocked) {
                        env.held[self_idx] = .locked_exclusive;
                    } else {
                        ctx.failed = true;
                    }
                    return;
                }
                if (std.mem.eql(u8, fname, "tryLock")) {
                    ctx.inst_vals.put(arena, inst, .{ .try_lock_res = .{
                        .self_idx = self_idx,
                        .lock_mode = .locked_exclusive,
                        .kind = .boolean,
                        .true_means_locked = true,
                    } }) catch {
                        ctx.failed = true;
                    };
                    return;
                }
                if (std.mem.eql(u8, fname, "unlock")) {
                    if (env.held[self_idx] != .locked_exclusive) {
                        ctx.failed = true;
                        return;
                    }
                    env.held[self_idx] = .unlocked;
                    return;
                }
                if (self.info.lock_kind == .rwlock) {
                    if (std.mem.eql(u8, fname, "lockShared")) {
                        if (self.lock_field_is_io) {
                            ctx.inst_vals.put(arena, inst, .{ .fallible_lock_res = .{
                                .self_idx = self_idx,
                                .lock_mode = .locked_shared,
                            } }) catch {
                                ctx.failed = true;
                            };
                        } else if (env.held[self_idx] == .unlocked) {
                            env.held[self_idx] = .locked_shared;
                        } else {
                            ctx.failed = true;
                        }
                        return;
                    }
                    if (std.mem.eql(u8, fname, "lockSharedUncancelable")) {
                        if (env.held[self_idx] == .unlocked) {
                            env.held[self_idx] = .locked_shared;
                        } else {
                            ctx.failed = true;
                        }
                        return;
                    }
                    if (std.mem.eql(u8, fname, "tryLockShared")) {
                        ctx.inst_vals.put(arena, inst, .{ .try_lock_res = .{
                            .self_idx = self_idx,
                            .lock_mode = .locked_shared,
                            .kind = .boolean,
                            .true_means_locked = true,
                        } }) catch {
                            ctx.failed = true;
                        };
                        return;
                    }
                    if (std.mem.eql(u8, fname, "unlockShared")) {
                        if (env.held[self_idx] != .locked_shared) {
                            ctx.failed = true;
                            return;
                        }
                        env.held[self_idx] = .unlocked;
                        return;
                    }
                }
                ctx.failed = true;
            },
            .spinlock => {
                if (ctx.spinlock_mode == .verify_lock) {
                    if (std.mem.eql(u8, fname, "load")) return;
                    if ((std.mem.eql(u8, fname, "cmpxchgWeak") or std.mem.eql(u8, fname, "cmpxchgStrong")) and args.len >= 3) {
                        if (isUnlockedVal(zir, args[0]) and isLockedVal(zir, args[1]) and isAcquireOrder(zir, args[2])) {
                            ctx.saw_spinlock_acquire = true;
                            ctx.inst_vals.put(arena, inst, .{ .try_lock_res = .{
                                .self_idx = self_idx,
                                .lock_mode = .locked_exclusive,
                                .kind = .opt_cmpxchg,
                                .true_means_locked = false,
                            } }) catch {
                                ctx.failed = true;
                            };
                            return;
                        }
                    } else if (std.mem.eql(u8, fname, "swap") and args.len >= 2) {
                        if (isLockedVal(zir, args[0]) and isAcquireOrder(zir, args[1])) {
                            ctx.saw_spinlock_acquire = true;
                            ctx.inst_vals.put(arena, inst, .{ .try_lock_res = .{
                                .self_idx = self_idx,
                                .lock_mode = .locked_exclusive,
                                .kind = .swap,
                                .true_means_locked = false,
                            } }) catch {
                                ctx.failed = true;
                            };
                            return;
                        }
                    }
                    ctx.failed = true;
                    return;
                }
                if (ctx.spinlock_mode == .verify_unlock) {
                    if ((std.mem.eql(u8, fname, "store") or std.mem.eql(u8, fname, "swap")) and args.len >= 2) {
                        if (isUnlockedVal(zir, args[0]) and isReleaseOrder(zir, args[1])) {
                            if (env.held[self_idx] != .locked_exclusive) {
                                ctx.failed = true;
                                return;
                            }
                            ctx.saw_spinlock_release = true;
                            env.held[self_idx] = .unlocked;
                            return;
                        }
                    }
                    ctx.failed = true;
                    return;
                }
                // Normal method touching spinlock field directly: allow read-only .load(), forbid direct lock state mutation
                if (std.mem.eql(u8, fname, "load")) return;
                ctx.failed = true;
            },
        }
    }

    fn handleSelfMethodCall(
        self: *ZirMethodVerifier,
        ctx: *RunContext,
        self_idx: u2,
        fname: []const u8,
        args: []const Zir.Inst.Ref,
        env: *MethodEnv,
    ) void {
        for (args) |ar| {
            if (isValOrRefTainted(ctx, ar)) {
                ctx.failed = true;
                return;
            }
        }
        if (self.info.lock_kind == .spinlock) {
            if (self.info.lock_fn_name) |lfn| {
                if (std.mem.eql(u8, fname, lfn)) {
                    if (ctx.spinlock_mode != .none or env.held[self_idx] != .unlocked) {
                        ctx.failed = true;
                        return;
                    }
                    ctx.saw_lock_op = true;
                    env.held[self_idx] = .locked_exclusive;
                    return;
                }
            }
            if (self.info.unlock_fn_name) |ufn| {
                if (std.mem.eql(u8, fname, ufn)) {
                    if (ctx.spinlock_mode != .none or env.held[self_idx] != .locked_exclusive) {
                        ctx.failed = true;
                        return;
                    }
                    ctx.saw_lock_op = true;
                    env.held[self_idx] = .unlocked;
                    return;
                }
            }
        }
        const zcu = self.zcu;
        const callee_nav = lookupNavInSingleNamespace(zcu, self.info.namespace, fname) orelse {
            ctx.failed = true;
            return;
        };
        const summary = self.verifyMethodNav(callee_nav);
        switch (summary) {
            .sync_only => {},
            .balanced => {
                if (ctx.spinlock_mode != .none or env.held[self_idx] != .unlocked) {
                    ctx.failed = true;
                    return;
                }
                ctx.saw_non_sync = true;
            },
            .visiting, .invalid => {
                ctx.failed = true;
            },
        }
    }
};
