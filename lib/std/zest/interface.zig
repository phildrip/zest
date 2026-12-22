//! Thin unsafe substrate for Core `.zest` Go-style structural interfaces.
//!
//! Why: Keeps all type-erased `*anyopaque` / `@ptrCast` / `@alignCast` operations
//! isolated inside `std_mod` so Core `.zest` user code never touches raw pointers
//! while achieving zero-allocation fat-pointer dynamic dispatch, O(1) upcasting,
//! and zero-cost pointer-equality downcasting.
//!
//! How:
//! - `makeThunk`: comptime arity-dispatched (0..16 extra params) thunk generator
//!   whose signature matches the erased vtable function pointer (`*anyopaque` /
//!   `*const anyopaque` receiver) and delegates directly to `@field(Concrete, method_name)`.
//!   Zig Sema automatically verifies parameter compatibility, `*const Concrete`
//!   satisfying `*Self`, and error-set subset widening (`T` / `SubErr!T` -> `SuperErr!T`).
//! - `make`, `upcast`, `downcast`: `inline fn`s invoked by Sema-generated coercions,
//!   upcasts, downcasts, and `std.zest.Box(I).view()`.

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

/// Upcasts sub-interface `sub` to embedded super-interface `Super` in O(1),
/// preserving `&VTable(Super, Concrete)` identity so `.as(Concrete)` remains exact.
pub inline fn upcast(comptime Super: type, sub: anytype, comptime embed_field: []const u8) Super {
    const RawPtr = if (Super.__zest_is_mut) *anyopaque else *const anyopaque;
    return .{
        .ptr = @as(RawPtr, @ptrCast(sub.ptr)),
        .vtable = @field(sub.vtable.*, embed_field),
    };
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
