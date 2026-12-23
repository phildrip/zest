//! Thin unsafe substrate for Core `.zest` Go-style structural interfaces.
//!
//! Why: Keeps all type-erased `*anyopaque` / `@ptrCast` / `@alignCast` / `@constCast`
//! operations isolated inside `std_mod` so Core `.zest` user code never touches raw
//! pointers while achieving zero-allocation fat-pointer dynamic dispatch, default
//! virtual methods, O(1) upcasting, zero-cost pointer-equality downcasting, and safe
//! identity equality/hashing.
//!
//! How:
//! - `makeThunk`: comptime arity-dispatched (0..16 extra params) thunk generator
//!   whose signature matches the erased vtable function pointer (`*anyopaque` /
//!   `*const anyopaque` receiver) and delegates directly to `@field(Concrete, method_name)`.
//!   Zig Sema automatically verifies parameter compatibility, `*const Concrete`
//!   satisfying `*Self`, and error-set subset widening (`T` / `SubErr!T` -> `SuperErr!T`).
//! - `makeDefaultThunk`: comptime arity-dispatched thunk for default virtual methods
//!   when `Concrete` omits an override. Reconstructs the `Iface` View lazily inside
//!   the thunk body using `Iface.vtableFor(Concrete)` (zero comptime cycle with VTable
//!   construction!) and invokes the interface's private `__zest_default_<name>` helper.
//! - `make`, `makeComptime`, `makeComptimeOpt`, `upcast`, `upcastOpt`, `downcast`,
//!   `eql`, `neq`, `hash`: `inline fn`s invoked by Sema-generated coercions, upcasts,
//!   downcasts, equality operators, `std.zest.interfaceHash`, and `std.zest.Box(I)`.

const std = @import("../std.zig");

/// Generates a type-erased static thunk function pointer matching `FnPtr` that
/// casts param 0 (`*anyopaque` or `*const anyopaque`) back to `*Concrete` or
/// `*const Concrete` and invokes `@field(Concrete, method_name)(self, args...)`.
pub fn makeThunk(
    comptime Concrete: type,
    comptime method_name: []const u8,
    comptime FnPtr: type,
) FnPtr {
    const fn_info = @typeInfo(@typeInfo(FnPtr).pointer.child).@"fn";
    const param_types = fn_info.param_types;
    const SelfRawPtr = param_types[0].?;
    const is_const_method = @typeInfo(SelfRawPtr).pointer.attrs.@"const";
    const ConcretePtr = if (is_const_method) *const Concrete else *Concrete;
    const Ret = fn_info.return_type.?;

    if (!@hasDecl(Concrete, method_name)) {
        @compileError("type '" ++ @typeName(Concrete) ++ "' does not implement required interface method '" ++ method_name ++ "'");
    }

    const method = @field(Concrete, method_name);
    const method_ty_info = @typeInfo(@TypeOf(method));
    if (method_ty_info != .@"fn") {
        @compileError("type '" ++ @typeName(Concrete) ++ "' declaration '" ++ method_name ++ "' is not a function");
    }
    const method_fn = method_ty_info.@"fn";
    if (method_fn.param_types.len != param_types.len) {
        @compileError("type '" ++ @typeName(Concrete) ++ "' method '" ++ method_name ++ "' has wrong parameter count for interface");
    }
    if (method_fn.param_types[0]) |p0_ty| {
        const p0_info = @typeInfo(p0_ty);
        if (p0_info != .pointer or p0_info.pointer.size != .one or p0_info.pointer.child != Concrete) {
            @compileError("type '" ++ @typeName(Concrete) ++ "' method '" ++ method_name ++ "' receiver must be '*" ++ @typeName(Concrete) ++ "' or '*const " ++ @typeName(Concrete) ++ "'");
        }
        const p0_ptr = p0_info.pointer;
        if (p0_ptr.attrs.@"volatile" or p0_ptr.attrs.@"allowzero" or
            (p0_ptr.attrs.@"addrspace" != null and p0_ptr.attrs.@"addrspace".? != .generic))
        {
            @compileError("type '" ++ @typeName(Concrete) ++ "' method '" ++ method_name ++ "' receiver cannot use volatile, allowzero, or non-generic address space qualifiers");
        }
        if (p0_ptr.attrs.@"align") |req_align| {
            if (req_align > @alignOf(Concrete)) {
                @compileError("type '" ++ @typeName(Concrete) ++ "' method '" ++ method_name ++ "' receiver requires stricter alignment than '@alignOf(" ++ @typeName(Concrete) ++ ")'");
            }
        }
        if (is_const_method and !p0_ptr.attrs.@"const") {
            @compileError("type '" ++ @typeName(Concrete) ++ "' method '" ++ method_name ++ "' takes mutable '*" ++ @typeName(Concrete) ++ "' but interface requires '*const Self'");
        }
    }

    const extra_arity = param_types.len - 1;
    return switch (extra_arity) {
        0 => &struct {
            fn thunk(raw: SelfRawPtr) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self);
            }
        }.thunk,
        1 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0);
            }
        }.thunk,
        2 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1);
            }
        }.thunk,
        3 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2);
            }
        }.thunk,
        4 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3);
            }
        }.thunk,
        5 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4);
            }
        }.thunk,
        6 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4, a5);
            }
        }.thunk,
        7 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4, a5, a6);
            }
        }.thunk,
        8 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4, a5, a6, a7);
            }
        }.thunk,
        9 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4, a5, a6, a7, a8);
            }
        }.thunk,
        10 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9);
            }
        }.thunk,
        11 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10);
            }
        }.thunk,
        12 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?, a11: param_types[12].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11);
            }
        }.thunk,
        13 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?, a11: param_types[12].?, a12: param_types[13].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12);
            }
        }.thunk,
        14 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?, a11: param_types[12].?, a12: param_types[13].?, a13: param_types[14].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13);
            }
        }.thunk,
        15 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?, a11: param_types[12].?, a12: param_types[13].?, a13: param_types[14].?, a14: param_types[15].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14);
            }
        }.thunk,
        16 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?, a11: param_types[12].?, a12: param_types[13].?, a13: param_types[14].?, a14: param_types[15].?, a15: param_types[16].?) Ret {
                const self: ConcretePtr = @ptrCast(@alignCast(raw));
                return method(self, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15);
            }
        }.thunk,
        else => @compileError("interface methods support at most 16 parameters beyond 'self'"),
    };
}

/// Generates a type-erased static thunk function pointer matching `FnPtr` for a
/// default virtual method declared on `Iface` when `Concrete` omits an override.
///
/// Why zero comptime cycle: taking `&thunk` only needs `thunk`'s signature while
/// `Iface.vtableFor(Concrete)` inside `thunk`'s body is analyzed lazily AFTER
/// `getOrCreateInterfaceVtable` has registered `(Iface, Concrete)` in the cache.
///
/// Constness safety: if `Iface` is mutable (`Iface.__zest_is_mut`) and this default
/// method takes `*const Self` (`SelfRawPtr == *const anyopaque`), `@constCast` is
/// used strictly to pack the `Iface` View header; Core `.zest` statically marks
/// param 0 of `__zest_default_<name>` as `readonly_view = true`, forbidding any
/// mutating call, mutable escape, or mutable downcast inside `default_fn`.
pub fn makeDefaultThunk(
    comptime Iface: type,
    comptime Concrete: type,
    comptime default_fn: anytype,
    comptime FnPtr: type,
) FnPtr {
    const fn_info = @typeInfo(@typeInfo(FnPtr).pointer.child).@"fn";
    const param_types = fn_info.param_types;
    const SelfRawPtr = param_types[0].?;
    const raw_is_const = @typeInfo(SelfRawPtr).pointer.attrs.@"const";
    const IfaceRawPtr = if (Iface.__zest_is_mut) *anyopaque else *const anyopaque;
    const Ret = fn_info.return_type.?;

    const Helper = struct {
        inline fn packSelf(raw: SelfRawPtr) Iface {
            const p: IfaceRawPtr = if (Iface.__zest_is_mut and raw_is_const) @constCast(raw) else raw;
            return .{
                .ptr = p,
                .vtable = Iface.vtableFor(Concrete),
            };
        }
    };

    const extra_arity = param_types.len - 1;
    return switch (extra_arity) {
        0 => &struct {
            fn thunk(raw: SelfRawPtr) Ret {
                return default_fn(Helper.packSelf(raw));
            }
        }.thunk,
        1 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?) Ret {
                return default_fn(Helper.packSelf(raw), a0);
            }
        }.thunk,
        2 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1);
            }
        }.thunk,
        3 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2);
            }
        }.thunk,
        4 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3);
            }
        }.thunk,
        5 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4);
            }
        }.thunk,
        6 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4, a5);
            }
        }.thunk,
        7 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4, a5, a6);
            }
        }.thunk,
        8 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4, a5, a6, a7);
            }
        }.thunk,
        9 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4, a5, a6, a7, a8);
            }
        }.thunk,
        10 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4, a5, a6, a7, a8, a9);
            }
        }.thunk,
        11 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10);
            }
        }.thunk,
        12 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?, a11: param_types[12].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11);
            }
        }.thunk,
        13 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?, a11: param_types[12].?, a12: param_types[13].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12);
            }
        }.thunk,
        14 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?, a11: param_types[12].?, a12: param_types[13].?, a13: param_types[14].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13);
            }
        }.thunk,
        15 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?, a11: param_types[12].?, a12: param_types[13].?, a13: param_types[14].?, a14: param_types[15].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14);
            }
        }.thunk,
        16 => &struct {
            fn thunk(raw: SelfRawPtr, a0: param_types[1].?, a1: param_types[2].?, a2: param_types[3].?, a3: param_types[4].?, a4: param_types[5].?, a5: param_types[6].?, a6: param_types[7].?, a7: param_types[8].?, a8: param_types[9].?, a9: param_types[10].?, a10: param_types[11].?, a11: param_types[12].?, a12: param_types[13].?, a13: param_types[14].?, a14: param_types[15].?, a15: param_types[16].?) Ret {
                return default_fn(Helper.packSelf(raw), a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15);
            }
        }.thunk,
        else => @compileError("interface methods support at most 16 parameters beyond 'self'"),
    };
}

/// Packs a concrete pointer and canonical static VTable pointer into interface `I`.
pub inline fn make(comptime I: type, ptr: anytype, vtable: *const I.VTable) I {
    const RawPtr = if (I.__zest_is_mut) *anyopaque else *const anyopaque;
    return .{
        .ptr = @as(RawPtr, @ptrCast(ptr)),
        .vtable = vtable,
    };
}

/// Comptime-vtable variant used by Sema pointer-to-interface coercions so the
/// static `*const I.VTable` pointer is erased at comptime and never appears as a
/// runtime AIR call argument in Core `.zest`.
pub inline fn makeComptime(comptime I: type, ptr: anytype, comptime vtable: *const I.VTable) I {
    return make(I, ptr, vtable);
}

/// Optional pointer coercion `?*Concrete` / `?*const Concrete` -> `?I`.
pub inline fn makeComptimeOpt(comptime I: type, opt_ptr: anytype, comptime vtable: *const I.VTable) ?I {
    const ptr = opt_ptr orelse return null;
    return make(I, ptr, vtable);
}

/// Projects a mutable interface value `iface` (`I`) to its read-only projection
/// `ConstIface` (`I.Const`) in O(1) with zero overhead, preserving `(ptr, vtable)`.
pub inline fn toConst(comptime ConstIface: type, iface: anytype) ConstIface {
    return .{
        .ptr = @as(*const anyopaque, @ptrCast(iface.ptr)),
        .vtable = iface.vtable,
    };
}

/// Optional read-only projection `?I` -> `?I.Const` in O(1).
pub inline fn toConstOpt(comptime ConstIface: type, opt_iface: anytype) ?ConstIface {
    const iface = opt_iface orelse return null;
    return toConst(ConstIface, iface);
}

/// Upcasts sub-interface `sub` to embedded super-interface `Super` in O(1),
/// preserving `&VTable(Super, Concrete)` identity so `.as(Concrete)` remains exact.
pub inline fn upcast(comptime Super: type, sub: anytype, comptime embed_field: []const u8) Super {
    const RawPtr = if (Super.__zest_is_mut) *anyopaque else *const anyopaque;
    return .{
        .ptr = @as(RawPtr, @ptrCast(sub.ptr)),
        .vtable = @field(sub.vtable.*, embed_field),
    };
}

/// Extracts the canonical `*const Super.VTable` embedded inside `sub_vt: *const Sub.VTable`
/// in O(1), supporting both direct and transitive embedded super-interfaces.
///
/// Why: Used by `std.zest.Rc(Sub).upcast(Super)` to convert a polymorphic reference-counted
/// handle with zero allocation while preserving exact canonical VTable pointer identity
/// so `rc_super.as(Concrete)` and `rc_super.view().as(Concrete)` remain exact.
///
/// How: Sema flattens and deduplicates every direct and transitive embedded super-interface
/// into `__embed_k: *const Super.VTable` fields on `Sub.VTable`, so a comptime scan finds
/// the unique field name and loads the canonical super-vtable pointer in one dereference.
pub inline fn upcastVTable(
    comptime Sub: type,
    comptime Super: type,
    sub_vt: *const Sub.VTable,
) *const Super.VTable {
    comptime {
        if (!@hasDecl(Sub, "__zest_is_interface")) {
            @compileError("std.zest.interface.upcastVTable: source type '" ++ @typeName(Sub) ++ "' is not a Core .zest interface");
        }
        if (!@hasDecl(Super, "__zest_is_interface")) {
            @compileError("std.zest.interface.upcastVTable: target type '" ++ @typeName(Super) ++ "' is not a Core .zest interface");
        }
        if (!Sub.__zest_is_mut and Super.__zest_is_mut) {
            @compileError("std.zest.interface.upcastVTable: cannot upcast read-only interface '" ++ @typeName(Sub) ++ "' to mutable interface '" ++ @typeName(Super) ++ "'");
        }
    }
    if (comptime Sub == Super or (!Super.__zest_is_mut and Sub.Const == Super)) return sub_vt;
    const embed_field = comptime blk: {
        const vt_info = @typeInfo(Sub.VTable).@"struct";
        var found: ?[]const u8 = null;
        for (vt_info.field_names, vt_info.field_types) |fname, fty| {
            if (std.mem.startsWith(u8, fname, "__embed_") and fty == *const Super.VTable) {
                if (found != null) {
                    @compileError("std.zest.interface.upcastVTable: ambiguous embedded super-interface '" ++ @typeName(Super) ++ "' in '" ++ @typeName(Sub) ++ "'");
                }
                found = fname;
            }
        }
        if (found) |f| break :blk f;
        @compileError("interface '" ++ @typeName(Sub) ++ "' does not embed interface '" ++ @typeName(Super) ++ "'");
    };
    return @field(sub_vt.*, embed_field);
}

/// Optional sub-interface upcast `?Sub` -> `?Super` in O(1).
pub inline fn upcastOpt(comptime Super: type, opt_sub: anytype, comptime embed_field: []const u8) ?Super {
    const sub = opt_sub orelse return null;
    return upcast(Super, sub, embed_field);
}

/// Zero-cost downcast of interface `iface` to `?*Concrete` (mutable `I`) or
/// `?*const Concrete` (read-only `I`) via canonical static VTable pointer equality.
pub inline fn downcast(
    comptime I: type,
    comptime Concrete: type,
    iface: I,
    comptime expected_vtable: *const I.VTable,
) if (I.__zest_is_mut) ?*Concrete else ?*const Concrete {
    if (iface.vtable != expected_vtable) return null;
    const TargetPtr = if (I.__zest_is_mut) *Concrete else *const Concrete;
    return @as(TargetPtr, @ptrCast(@alignCast(iface.ptr)));
}

fn eqlNested(a: anytype, b: @TypeOf(a)) bool {
    const T = @TypeOf(a);
    if (@typeInfo(T) == .optional) {
        const av = a orelse return b == null;
        const bv = b orelse return false;
        return eqlNested(av, bv);
    }
    return a.ptr == b.ptr and a.vtable == b.vtable;
}

/// Identity equality for structural interfaces (and arbitrarily nested optionals
/// thereof): equal iff both values share `(ptr, vtable)` (or both are `null`).
pub inline fn eql(a: anytype, b: @TypeOf(a)) bool {
    const T = @TypeOf(a);
    if (@typeInfo(T) == .optional) {
        const Child = @typeInfo(T).optional.child;
        if (@typeInfo(Child) == .optional) {
            return eqlNested(a, b);
        }
        const av = a orelse return b == null;
        const bv = b orelse return false;
        return av.ptr == bv.ptr and av.vtable == bv.vtable;
    }
    return a.ptr == b.ptr and a.vtable == b.vtable;
}

/// Identity inequality for structural interfaces (and optionals thereof).
pub inline fn neq(a: anytype, b: @TypeOf(a)) bool {
    return !eql(a, b);
}

fn hashNested(hasher: anytype, val: anytype) void {
    const T = @TypeOf(val);
    if (@typeInfo(T) == .optional) {
        if (val) |inner| {
            const tag: u8 = 1;
            hasher.update(&.{tag});
            hashNested(hasher, inner);
        } else {
            const tag: u8 = 0;
            hasher.update(&.{tag});
        }
        return;
    }
    const pair: [2]usize = .{ @intFromPtr(val.ptr), @intFromPtr(val.vtable) };
    hasher.update(std.mem.asBytes(&pair));
}

/// Identity hash for structural interfaces (and optionals thereof), feeding a
/// presence tag (for optionals) and `(@intFromPtr(val.ptr), @intFromPtr(val.vtable))`
/// into `hasher` without exposing raw pointer casts to Core `.zest`.
pub inline fn hash(hasher: anytype, val: anytype) void {
    const T = @TypeOf(val);
    if (@typeInfo(T) == .optional) {
        const Child = @typeInfo(T).optional.child;
        if (@typeInfo(Child) == .optional) {
            hashNested(hasher, val);
            return;
        }
        if (val) |inner| {
            const tag: u8 = 1;
            hasher.update(&.{tag});
            const pair: [2]usize = .{ @intFromPtr(inner.ptr), @intFromPtr(inner.vtable) };
            hasher.update(std.mem.asBytes(&pair));
        } else {
            const tag: u8 = 0;
            hasher.update(&.{tag});
        }
        return;
    }
    const pair: [2]usize = .{ @intFromPtr(val.ptr), @intFromPtr(val.vtable) };
    hasher.update(std.mem.asBytes(&pair));
}
