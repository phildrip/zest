//! Pure-Zig, zero-LLVM `ZestSSA -> Apple Metal Shading Language (MSL 2.4+)` compute emitter.
//!
//! Why: Shares the exact same Core Zest (`-fzest`) frontend, `lower_air`, SSA middle-end,
//! `gpu_cfg_norm`, and `gpu_uniformity` analysis as `emit_spv` (Vulkan SPIR-V 1.6),
//! `emit_amdgcn` (AMD `gfx90c`), and `emit_ptx` (NVIDIA PTX 7.8), so a single safe `.zest`
//! kernel targets Apple Silicon GPUs with zero LLVM and zero macOS/Metal SDK required at
//! compile time.
//!
//! How:
//! 1. Validates target options, sanitizes the entry kernel identifier, checks `workgroup_size`
//!    bounds without overflow (each dim <= 1024, total <= 1024), validates `push_const_size`
//!    (4-byte aligned, <= 4096), and lays out threadgroup shared memory (`<= 32768` bytes,
//!    power-of-two alignment).
//! 2. Normalizes structured control flow via `gpu_cfg_norm.normalize` and verifies static
//!    4-point uniformity via `gpu_uniformity.verifyWithPostDom` so divergent workgroup
//!    barriers and divergent SIMD collectives are rejected at compile time.
//! 3. Computes fixed-point `.shared` vs `.global` pointer provenance. Because MSL 2.4 forbids
//!    casting `threadgroup*` pointers to integers, `.shared` SSA pointers hold `ulong` byte
//!    offsets into `__zest_smem`, while `.global` SSA pointers hold 64-bit `device` buffer
//!    addresses cast at memory ops via `reinterpret_cast<device T*>(addr)`.
//! 4. Rejects unsupported MSL 2.4 constructs fail-closed (notably `f64`/`double`, float
//!    atomics, 64-bit atomics, 64-bit SIMD reductions, and `ptr_to_int` on shared pointers).
//! 5. Emits ZERO `goto` statements (MSL strictly forbids `goto`): single-block kernels emit
//!    straight-line code; multi-block CFGs declare typed SSA locals at function top and run a
//!    canonical `while (true) { switch (__bb) { ... } }` state machine with temp-buffered
//!    parallel copies on block-parameter edges to preserve cyclic swaps (`a, b = b, a`).

const std = @import("std");
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const gpu_uniformity = @import("../../gpu_uniformity.zig");
const gpu_cfg_norm = @import("../../gpu_cfg_norm.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const GpuBuiltin = ir.GpuBuiltin;
const GpuSubgroupOp = ir.GpuSubgroupOp;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;

/// Errors returned when lowering a `ZestSSA` kernel to Apple MSL 2.4+ fails.
pub const EmitError = error{
    Unsupported,
    InvalidPushConstantOffset,
} || gpu_uniformity.UniformityError;

/// Internal error union including writer failures (mapped to `OutOfMemory`).
const InternalError = EmitError || error{WriteFailed};

/// Target and kernel launch metadata governing emitted MSL 2.4+ source text.
pub const EmitOptions = struct {
    /// Fixed threadgroup dimensions validated against Apple Silicon limits (total <= 1024).
    workgroup_size: [3]u32,
    /// Size in bytes of the `constant uchar* __zest_pc [[buffer(0)]]` block (multiple of 4).
    push_const_size: u32,
    /// Kernel entry symbol name (sanitized to a valid non-keyword MSL identifier).
    entry_name: []const u8 = "main",
    /// Enables static 4-point uniformity verification before emitting barriers/SIMD ops.
    check_uniformity: bool = true,
    /// Optional diagnostic output receiving a static reason string on failure.
    why_out: ?*?[]const u8 = null,
};

/// Owned MSL source text paired with static resource and feature telemetry.
pub const EmitStats = struct {
    /// Owned UTF-8 Metal Shading Language source text.
    msl: []u8,
    sanitized_entry: []u8,
    shared_bytes: u32,
    blocks: u32,
    ssa_vars: u32,
    has_barrier: bool,
    has_simd_ops: bool,

    /// Releases the owned MSL source and sanitized entry name buffers.
    pub fn deinit(self: *EmitStats, gpa: Allocator) void {
        gpa.free(self.msl);
        gpa.free(self.sanitized_entry);
        self.* = undefined;
    }
};

// Conservative Apple Silicon MSL 2.4 threadgroup memory and parameter block limits.
const max_shared_bytes: u32 = 32768;
const max_param_bytes: u32 = 4096;

/// Tracks which MSL entry attributes the kernel actually references so unused
/// attributes are omitted (cleaner shaders and zero `-Wunused-parameter` warnings).
const UsedBuiltins = packed struct(u16) {
    pc: bool = false,
    gid: bool = false,
    lid: bool = false,
    tgid: bool = false,
    tgsz: bool = false,
    ntg: bool = false,
    lane: bool = false,
    sgsz: bool = false,
    sgid: bool = false,
    nsg: bool = false,
    _pad: u6 = 0,
};

/// Tracks which small inline helper functions are required by emitted instructions.
const UsedHelpers = packed struct(u8) {
    mulhi_u64: bool = false,
    mulhi_s64: bool = false,
    bswap64: bool = false,
    _pad: u5 = 0,
};

/// Precomputed byte offsets inside `threadgroup uchar __zest_smem[total_bytes]`.
const SharedLayout = struct {
    slot_offsets: []u32,
    total_bytes: u32,
    max_align: u32 = 16,

    fn deinit(self: *SharedLayout, gpa: Allocator) void {
        gpa.free(self.slot_offsets);
        self.* = undefined;
    }
};

/// Records an optional static failure reason string and returns `err`.
fn failWhy(opts: EmitOptions, err: EmitError, reason: []const u8) EmitError {
    if (opts.why_out) |out| out.* = reason;
    return err;
}

/// Returns true if `name` collides with a C++14 or MSL 2.4 reserved keyword, type,
/// or forbidden kernel entry name (`main`, prohibited by MSL §1.5.4).
fn isReservedMslKeyword(name: []const u8) bool {
    const keywords = [_][]const u8{
        "main",                   "kernel",       "vertex",           "fragment",    "device",       "constant",
        "threadgroup",            "thread",       "void",             "bool",        "char",         "uchar",
        "short",                  "ushort",       "int",              "uint",        "long",         "ulong",
        "float",                  "half",         "double",           "bfloat",      "return",       "switch",
        "case",                   "default",      "while",            "for",         "do",           "if",
        "else",                   "break",        "continue",         "goto",        "struct",       "union",
        "enum",                   "class",        "public",           "private",     "protected",    "namespace",
        "using",                  "true",         "false",            "const",       "volatile",     "static",
        "inline",                 "extern",       "signed",           "unsigned",    "new",          "delete",
        "this",                   "try",          "catch",            "throw",       "constexpr",    "decltype",
        "noexcept",               "virtual",      "friend",           "mutable",     "explicit",     "export",
        "static_assert",          "thread_local", "dynamic_cast",     "typeid",      "asm",          "and",
        "or",                     "not",          "xor",              "bitand",      "bitor",        "compl",
        "and_eq",                 "or_eq",        "xor_eq",           "not_eq",      "sizeof",       "alignas",
        "alignof",                "static_cast",  "reinterpret_cast", "const_cast",  "as_type",      "template",
        "typename",               "operator",     "auto",             "register",    "typedef",      "nullptr",
        "metal",                  "atomic_int",   "atomic_uint",      "atomic_bool", "atomic_float", "size_t",
        "ptrdiff_t",              "object",       "mesh",             "visible",     "stitchable",   "ray_data",
        "threadgroup_imageblock",
    };
    for (keywords) |kw| {
        if (std.mem.eql(u8, name, kw)) return true;
    }
    return false;
}

/// Sanitizes an arbitrary non-empty kernel name into a valid, non-keyword MSL identifier.
/// Replaces `$` and non-`[A-Za-z0-9_]` characters with `_`, prefixes `_k_` if starting with
/// a digit, prefixes `k_` if starting with `__` (avoiding C++ reserved names and `__zest_*`
/// collisions), and suffixes `_k` if the sanitized name collides with a keyword or `main`.
fn sanitizeMslIdent(gpa: Allocator, name: []const u8) (Allocator.Error || EmitError)![]u8 {
    if (name.len == 0) return error.Unsupported;
    var raw = std.ArrayListUnmanaged(u8).empty;
    defer raw.deinit(gpa);
    for (name) |c| {
        if (std.ascii.isAlphanumeric(c) or c == '_') {
            try raw.append(gpa, c);
        } else {
            try raw.append(gpa, '_');
        }
    }

    var buf = std.ArrayListUnmanaged(u8).empty;
    errdefer buf.deinit(gpa);
    if (std.ascii.isDigit(raw.items[0])) {
        try buf.appendSlice(gpa, "_k_");
    } else if (std.mem.startsWith(u8, raw.items, "__")) {
        try buf.appendSlice(gpa, "k_");
    }
    try buf.appendSlice(gpa, raw.items);
    if (isReservedMslKeyword(buf.items)) {
        try buf.appendSlice(gpa, "_k");
    }
    return try buf.toOwnedSlice(gpa);
}

/// Compiles `func` into owned MSL 2.4+ compute shader source text.
pub fn emitMsl(gpa: Allocator, func: *const Func, opts: EmitOptions) EmitError![]u8 {
    const stats = try emitMslWithStats(gpa, func, opts);
    gpa.free(stats.sanitized_entry);
    return stats.msl;
}

/// Compiles `func` into owned MSL 2.4+ compute shader source text plus static telemetry.
pub fn emitMslWithStats(gpa: Allocator, func_in: *const Func, opts: EmitOptions) EmitError!EmitStats {
    if (func_in.ret_types.items.len != 0 or func_in.blocks.items.len == 0) {
        return failWhy(opts, error.Unsupported, "kernel must return void with >= 1 block");
    }
    if (func_in.blocks.items[0].params.items.len != 0) {
        return failWhy(opts, error.Unsupported, "kernel entry block must have no parameters");
    }
    const sanitized = sanitizeMslIdent(gpa, opts.entry_name) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return failWhy(opts, error.Unsupported, "invalid MSL entry identifier"),
    };
    errdefer gpa.free(sanitized);

    // Check each dimension <= 1024 before multiplying so total product can never overflow.
    const wg = opts.workgroup_size;
    if (wg[0] == 0 or wg[1] == 0 or wg[2] == 0) {
        return failWhy(opts, error.Unsupported, "workgroup_size dimensions must be non-zero");
    }
    if (wg[0] > 1024 or wg[1] > 1024 or wg[2] > 1024) {
        return failWhy(opts, error.Unsupported, "workgroup_size dimension exceeds Metal limit of 1024");
    }
    const wg_total: u64 = @as(u64, wg[0]) * @as(u64, wg[1]) * @as(u64, wg[2]);
    if (wg_total > 1024) {
        return failWhy(opts, error.Unsupported, "workgroup_size total exceeds Metal limit of 1024 threads");
    }
    if ((opts.push_const_size % 4) != 0 or opts.push_const_size > max_param_bytes) {
        return failWhy(opts, error.InvalidPushConstantOffset, "push_const_size must be 4-byte aligned and <= 4096");
    }
    if (func_in.target.ptr_bits != 64) {
        return failWhy(opts, error.Unsupported, "MSL backend requires 64-bit pointers");
    }

    // Normalize CFG (single exit, lower same-target `br_if`, canonicalize multi-exit loops).
    var norm = gpu_cfg_norm.normalize(gpa, func_in, .{
        .allow_shared_ptr_select = true,
        .split_param_merges = false,
        .allow_ptr_undef = true,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => return failWhy(opts, error.Unsupported, "irreducible or unsupported GPU CFG"),
    };
    defer norm.deinit(gpa);

    const func = norm.activeFunc(func_in);
    const cfg = &norm.cfg;

    // Guard against OOB `.gpu_mma` ExtraRange before `gpu_uniformity` walks operands.
    for (cfg.rpo) |bb| {
        for (func.blockConst(bb).insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.op == .gpu_mma) {
                const range = inst.data.gpu_mma.args;
                if (@as(u64, range.start) + @as(u64, range.len) > func.extra.items.len or range.len != 10) {
                    return failWhy(opts, error.Unsupported, "gpu_mma m16n8k16 requires valid 10-operand ExtraRange");
                }
            }
        }
    }

    if (opts.check_uniformity) {
        try gpu_uniformity.verifyWithPostDom(gpa, func, cfg, norm.ipdom);
    }

    var shared = try layoutSharedSlots(gpa, func, opts);
    defer shared.deinit(gpa);

    const is_shared = try analyzePtrProvenance(gpa, func, cfg, &shared, opts);
    defer gpa.free(is_shared);

    const is_used = try computeUsedValues(gpa, func, cfg);
    defer gpa.free(is_used);

    var em = Emitter.init(gpa, func, cfg, opts, sanitized, &shared, is_shared, is_used);
    defer em.deinit();

    try em.validateTypesAndBuiltins();
    em.emitBody() catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        else => |e| return e,
    };

    const msl_bytes = em.finalizeModule() catch return error.OutOfMemory;
    // Include per-simdgroup MMA staging arrays (`half[256] + half[128] + float[128]` = 1280 B/sg)
    // and the 4-byte `workgroupAtomicAdd` broadcast slot so callers observe the true footprint.
    const total_shared_bytes: u32 = shared.total_bytes +
        (if (em.has_mma) em.mma_max_sg * 1280 else 0) +
        (if (em.has_wg_atomic) @as(u32, 4) else 0);
    return .{
        .msl = msl_bytes,
        .sanitized_entry = sanitized,
        .shared_bytes = total_shared_bytes,
        .blocks = @intCast(cfg.rpo.len),
        .ssa_vars = em.declared_vars,
        .has_barrier = em.has_barrier,
        .has_simd_ops = em.has_simd_ops,
    };
}

/// Lays out all `func.gpu_shared_slots` sequentially in `__zest_smem`, enforcing power-of-two
/// alignment and Metal's 32 KiB (`max_shared_bytes`) threadgroup memory limit with overflow checks.
fn layoutSharedSlots(gpa: Allocator, func: *const Func, opts: EmitOptions) EmitError!SharedLayout {
    const n = func.gpu_shared_slots.items.len;
    const offsets = try gpa.alloc(u32, n);
    errdefer gpa.free(offsets);

    if (n == 0) {
        return .{ .slot_offsets = offsets, .total_bytes = 0, .max_align = 16 };
    }

    var cursor: u64 = 0;
    var max_align: u64 = 16;
    for (func.gpu_shared_slots.items, 0..) |slot, i| {
        if (slot.len == 0) {
            return failWhy(opts, error.Unsupported, "shared memory slot length must be non-zero");
        }
        const elem_bytes: u64 = switch (slot.elem_ty) {
            .i8, .i16, .i32, .i64, .f32, .ptr => slot.elem_ty.byteSize(func.target),
            else => return failWhy(opts, error.Unsupported, "unsupported MSL shared memory element type"),
        };
        const raw_align: u64 = if (slot.alignment == 0) 4 else slot.alignment;
        if (!std.math.isPowerOfTwo(raw_align)) {
            return failWhy(opts, error.Unsupported, "shared memory alignment must be power of two");
        }
        const eff_align: u64 = @max(@as(u64, 4), @max(raw_align, elem_bytes));
        if (eff_align > max_shared_bytes) {
            return failWhy(opts, error.Unsupported, "shared memory alignment exceeds 32 KiB Metal limit");
        }
        if (eff_align > max_align) max_align = eff_align;
        const base = std.mem.alignForward(u64, cursor, eff_align);
        const bytes = std.math.mul(u64, slot.len, elem_bytes) catch {
            return failWhy(opts, error.Unsupported, "shared memory size overflow");
        };
        const end = std.math.add(u64, base, bytes) catch {
            return failWhy(opts, error.Unsupported, "shared memory size overflow");
        };
        if (end > max_shared_bytes) {
            return failWhy(opts, error.Unsupported, "shared memory exceeds 32 KiB Metal threadgroup limit");
        }
        offsets[i] = @intCast(base);
        cursor = end;
    }
    const total = std.mem.alignForward(u64, cursor, max_align);
    if (total > max_shared_bytes) {
        return failWhy(opts, error.Unsupported, "shared memory exceeds 32 KiB Metal threadgroup limit");
    }
    return .{
        .slot_offsets = offsets,
        .total_bytes = @intCast(total),
        .max_align = @intCast(max_align),
    };
}

/// Computes fixed-point `.shared` vs `.global` pointer provenance for every SSA value.
///
/// Why: MSL 2.4 forbids casting `threadgroup*` pointers to integers, so `.shared` SSA
/// values store `ulong` byte offsets into `__zest_smem`, while `.global` SSA values store
/// 64-bit `device` addresses. Rejecting mixed provenance ensures every memory instruction
/// unambiguously targets the exact right address space.
fn analyzePtrProvenance(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    shared: *const SharedLayout,
    opts: EmitOptions,
) EmitError![]bool {
    const n_i = func.insts.items.len;
    const is_shared = try gpa.alloc(bool, n_i);
    errdefer gpa.free(is_shared);
    @memset(is_shared, false);

    const is_global = try gpa.alloc(bool, n_i);
    defer gpa.free(is_global);
    @memset(is_global, false);

    for (cfg.rpo) |bb| {
        for (func.blockConst(bb).insts.items) |iid| {
            const inst = func.instConst(iid);
            switch (inst.op) {
                .gpu_shared_ptr => {
                    const so = inst.data.slot_off;
                    if (so.slot.index() >= shared.slot_offsets.len) {
                        return failWhy(opts, error.Unsupported, "gpu_shared_ptr slot out of range");
                    }
                    const end = std.math.add(u64, shared.slot_offsets[so.slot.index()], so.off) catch {
                        return failWhy(opts, error.Unsupported, "gpu_shared_ptr offset overflow");
                    };
                    if (end > shared.total_bytes) {
                        return failWhy(opts, error.Unsupported, "gpu_shared_ptr offset exceeds allocated shared memory");
                    }
                    is_shared[iid.index()] = true;
                },
                .gpu_push_const => if (inst.ty == .ptr) {
                    is_global[iid.index()] = true;
                },
                .int_to_ptr => is_global[iid.index()] = true,
                .bitcast => if (inst.ty == .ptr) {
                    is_global[iid.index()] = true;
                },
                .load => if (inst.ty == .ptr) {
                    is_global[iid.index()] = true;
                },
                else => {},
            }
        }
    }

    var changed = true;
    var guard: usize = 0;
    while (changed and guard < n_i + 8) : (guard += 1) {
        changed = false;
        for (cfg.rpo) |bb| {
            for (func.blockConst(bb).insts.items) |iid| {
                const inst = func.instConst(iid);
                switch (inst.op) {
                    .ptr_add => {
                        const base = inst.data.bin.a.index();
                        if (is_shared[base] and !is_shared[iid.index()]) {
                            is_shared[iid.index()] = true;
                            changed = true;
                        }
                        if (is_global[base] and !is_global[iid.index()]) {
                            is_global[iid.index()] = true;
                            changed = true;
                        }
                    },
                    .select => if (inst.ty == .ptr) {
                        const t = inst.data.select.t.index();
                        const f = inst.data.select.f.index();
                        if ((is_shared[t] or is_shared[f]) and !is_shared[iid.index()]) {
                            is_shared[iid.index()] = true;
                            changed = true;
                        }
                        if ((is_global[t] or is_global[f]) and !is_global[iid.index()]) {
                            is_global[iid.index()] = true;
                            changed = true;
                        }
                    },
                    else => {},
                }
            }
            const term_id = func.blockConst(bb).terminator() orelse continue;
            const term = func.instConst(term_id);
            const PCtx = struct { func: *const Func, is_sh: []bool, is_gl: []bool, changed: *bool };
            var pcx: PCtx = .{ .func = func, .is_sh = is_shared, .is_gl = is_global, .changed = &changed };
            try func.forEachSuccEdge(term, &pcx, error{}, struct {
                fn cb(x: *PCtx, tgt: BlockId, args_r: ExtraRange) error{}!void {
                    const args = x.func.extraInsts(args_r);
                    const params = x.func.blockConst(tgt).params.items;
                    for (params, args) |pid, aid| {
                        if (x.func.instConst(pid).ty != .ptr) continue;
                        if (x.is_sh[aid.index()] and !x.is_sh[pid.index()]) {
                            x.is_sh[pid.index()] = true;
                            x.changed.* = true;
                        }
                        if (x.is_gl[aid.index()] and !x.is_gl[pid.index()]) {
                            x.is_gl[pid.index()] = true;
                            x.changed.* = true;
                        }
                    }
                }
            }.cb);
        }
    }

    for (0..n_i) |idx| {
        if (is_shared[idx] and is_global[idx]) {
            return failWhy(opts, error.Unsupported, "mixed global and shared pointer provenance");
        }
    }
    return is_shared;
}

/// Marks every SSA value referenced as an operand or branch argument in reachable blocks.
/// Keeps emitted MSL free of dead declarations and `-Wunused-but-set-variable` warnings.
fn computeUsedValues(gpa: Allocator, func: *const Func, cfg: *const Cfg) Allocator.Error![]bool {
    const used = try gpa.alloc(bool, func.insts.items.len);
    @memset(used, false);
    for (cfg.rpo) |bb| {
        for (func.blockConst(bb).insts.items) |iid| {
            const inst = func.instConst(iid);
            switch (inst.op) {
                .block_param, .iconst, .fconst, .undef, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_cp_async_ctl, .ret, .trap, .unreach => {},
                .neg, .bit_not, .clz, .ctz, .popcnt, .bswap, .bit_reverse, .fneg, .fabs, .fsqrt, .ffloor, .fceil, .ftrunc, .fround, .fround_even, .fexp, .zext, .sext, .trunc, .bitcast, .int_to_float_s, .int_to_float_u, .f16_to_f32, .float_to_int_s, .float_to_int_u, .float_cast, .ptr_to_int, .int_to_ptr => {
                    used[inst.data.un.a.index()] = true;
                },
                .ptr_add, .add, .sub, .mul, .mul_hi_u, .mul_hi_s, .div_u, .div_s, .rem_u, .rem_s, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s, .rotl, .rotr, .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax, .gpu_pack_f16x2 => {
                    used[inst.data.bin.a.index()] = true;
                    used[inst.data.bin.b.index()] = true;
                },
                .fma, .gpu_pk_fma_f16 => {
                    used[inst.data.fma.a.index()] = true;
                    used[inst.data.fma.b.index()] = true;
                    used[inst.data.fma.c.index()] = true;
                },
                .icmp => {
                    used[inst.data.icmp.a.index()] = true;
                    used[inst.data.icmp.b.index()] = true;
                },
                .fcmp => {
                    used[inst.data.fcmp.a.index()] = true;
                    used[inst.data.fcmp.b.index()] = true;
                },
                .select => {
                    used[inst.data.select.cond.index()] = true;
                    used[inst.data.select.t.index()] = true;
                    used[inst.data.select.f.index()] = true;
                },
                .load => used[inst.data.load.ptr.index()] = true,
                .store => {
                    used[inst.data.store.ptr.index()] = true;
                    used[inst.data.store.val.index()] = true;
                },
                .gpu_subgroup => used[inst.data.gpu_subgroup.a.index()] = true,
                .gpu_mma => {
                    const range = inst.data.gpu_mma.args;
                    const end = @as(u64, range.start) + @as(u64, range.len);
                    if (end <= func.extra.items.len) {
                        for (func.extraInsts(range)) |aid| {
                            if (aid != .none and aid.index() < used.len) used[aid.index()] = true;
                        }
                    }
                },
                .gpu_mma_extract => {
                    const mma_id = inst.data.gpu_mma_extract.mma;
                    if (mma_id != .none and mma_id.index() < used.len) used[mma_id.index()] = true;
                },
                .gpu_cp_async => {
                    used[inst.data.gpu_cp_async.dst_shared.index()] = true;
                    used[inst.data.gpu_cp_async.src_global.index()] = true;
                },
                .gpu_ldmatrix => used[inst.data.gpu_ldmatrix.ptr.index()] = true,
                .gpu_ldmatrix_extract => used[inst.data.gpu_ldmatrix_extract.tok.index()] = true,
                .gpu_atomic => {
                    used[inst.data.gpu_atomic.ptr.index()] = true;
                    used[inst.data.gpu_atomic.val.index()] = true;
                },
                .atomic_rmw => {
                    used[inst.data.atomic_rmw.ptr.index()] = true;
                    used[inst.data.atomic_rmw.val.index()] = true;
                },
                .atomic_cmpxchg => {
                    used[inst.data.atomic_cmpxchg.ptr.index()] = true;
                    used[inst.data.atomic_cmpxchg.expected.index()] = true;
                    used[inst.data.atomic_cmpxchg.new_val.index()] = true;
                },
                .jmp => {
                    for (func.extraInsts(inst.data.jmp.args)) |aid| used[aid.index()] = true;
                },
                .br_if => {
                    used[inst.data.br_if.cond.index()] = true;
                    const br = func.getBrIf(inst.data.br_if.payload);
                    for (func.extraInsts(br.then_args)) |aid| used[aid.index()] = true;
                    for (func.extraInsts(br.else_args)) |aid| used[aid.index()] = true;
                },
                .br_table => {
                    used[inst.data.br_table.val.index()] = true;
                    const bt = func.getBrTable(inst.data.br_table.payload);
                    var ci: u32 = 0;
                    while (ci < bt.case_count) : (ci += 1) {
                        for (func.extraInsts(bt.caseAt(func, ci).args)) |aid| used[aid.index()] = true;
                    }
                    for (func.extraInsts(bt.default_args)) |aid| used[aid.index()] = true;
                },
                else => {},
            }
        }
    }
    return used;
}

/// Maps a ZestSSA scalar type to its canonical MSL 2.4+ local variable type.
/// Narrow integers (`i8`, `i16`) live in unsigned 32-bit `uint` masked on write to match
/// GPU registers and avoid C++ integer promotion surprises. `f64` is rejected fail-closed.
fn mslLocalType(ty: ScalarType) ?[]const u8 {
    return switch (ty) {
        .i1 => "bool",
        .i8, .i16, .i32 => "uint",
        .i64, .ptr => "ulong",
        .f32 => "float",
        else => null,
    };
}

/// Zero literal matching `mslLocalType(ty)`.
fn mslZeroLit(ty: ScalarType) []const u8 {
    return switch (ty) {
        .i1 => "false",
        .i8, .i16, .i32 => "0u",
        .i64, .ptr => "0ul",
        .f32 => "0.0f",
        else => unreachable,
    };
}

/// Typed memory element name for loads and stores.
fn mslMemType(ty: ScalarType) []const u8 {
    return switch (ty) {
        .i1, .i8 => "uchar",
        .i16 => "ushort",
        .i32 => "uint",
        .i64, .ptr => "ulong",
        .f32 => "float",
        else => unreachable,
    };
}

fn intMask(ty: ScalarType) u64 {
    return switch (ty) {
        .i1 => 1,
        .i8 => 0xff,
        .i16 => 0xffff,
        .i32 => 0xffff_ffff,
        .i64, .ptr => std.math.maxInt(u64),
        else => unreachable,
    };
}

/// Stateful MSL 2.4+ emitter buffering kernel body text so headers, helpers, and exact
/// used `[[...]]` parameters can be prepended during `finalizeModule`.
const Emitter = struct {
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    opts: EmitOptions,
    sanitized_entry: []const u8,
    shared: *const SharedLayout,
    is_shared: []const bool,
    is_used: []const bool,

    single_block: bool,
    used_builtins: UsedBuiltins = .{},
    used_helpers: UsedHelpers = .{},
    has_barrier: bool = false,
    has_wg_atomic: bool = false,
    has_simd_ops: bool = false,
    has_mma: bool = false,
    mma_max_sg: u32 = 0,
    declared_vars: u32 = 0,
    next_tmp: u32 = 0,

    decls: std.Io.Writer.Allocating,
    body: std.Io.Writer.Allocating,

    fn init(
        gpa: Allocator,
        func: *const Func,
        cfg: *const Cfg,
        opts: EmitOptions,
        sanitized_entry: []const u8,
        shared: *const SharedLayout,
        is_shared: []const bool,
        is_used: []const bool,
    ) Emitter {
        const single_block = if (cfg.rpo.len == 1) blk: {
            const term_id = func.blockConst(cfg.rpo[0]).terminator() orelse break :blk false;
            break :blk switch (func.instConst(term_id).op) {
                .ret, .trap, .unreach => true,
                else => false,
            };
        } else false;
        return .{
            .gpa = gpa,
            .func = func,
            .cfg = cfg,
            .opts = opts,
            .sanitized_entry = sanitized_entry,
            .shared = shared,
            .is_shared = is_shared,
            .is_used = is_used,
            .single_block = single_block,
            .decls = std.Io.Writer.Allocating.init(gpa),
            .body = std.Io.Writer.Allocating.init(gpa),
        };
    }

    fn deinit(self: *Emitter) void {
        self.decls.deinit();
        self.body.deinit();
    }

    /// Validates every reachable opcode, scalar type, push-constant offset, bitcast pair,
    /// subgroup op/type match, and pointer provenance rule (even for dead pure instructions),
    /// and collects the exact set of Metal entry attributes needed.
    fn validateTypesAndBuiltins(self: *Emitter) EmitError!void {
        for (self.cfg.rpo) |bb| {
            const blk = self.func.blockConst(bb);
            for (blk.params.items) |pid| {
                const ty = self.func.instConst(pid).ty;
                if (mslLocalType(ty) == null) {
                    return failWhy(self.opts, error.Unsupported, "unsupported block param type for MSL 2.4 (e.g. f64/vector)");
                }
            }
            for (blk.insts.items) |iid| {
                const inst = self.func.instConst(iid);
                if (!inst.op.isTerminator() and inst.ty != .void and mslLocalType(inst.ty) == null) {
                    return failWhy(self.opts, error.Unsupported, "unsupported instruction type for MSL 2.4 (e.g. f64/vector)");
                }
                switch (inst.op) {
                    .iconst,
                    .fconst,
                    .undef,
                    .gpu_shared_ptr,
                    .gpu_barrier,
                    .atomic_rmw,
                    .atomic_cmpxchg,
                    .ptr_add,
                    .load,
                    .store,
                    .add,
                    .sub,
                    .mul,
                    .mul_hi_u,
                    .mul_hi_s,
                    .div_u,
                    .div_s,
                    .rem_u,
                    .rem_s,
                    .bit_and,
                    .bit_or,
                    .bit_xor,
                    .shl,
                    .shr_u,
                    .shr_s,
                    .rotl,
                    .rotr,
                    .neg,
                    .bit_not,
                    .clz,
                    .ctz,
                    .popcnt,
                    .bswap,
                    .bit_reverse,
                    .fadd,
                    .fsub,
                    .fmul,
                    .fdiv,
                    .fmin,
                    .fmax,
                    .fma,
                    .fneg,
                    .fabs,
                    .fsqrt,
                    .ffloor,
                    .fceil,
                    .ftrunc,
                    .fround,
                    .fround_even,
                    .fexp,
                    .fcmp,
                    .select,
                    .zext,
                    .sext,
                    .trunc,
                    .int_to_float_s,
                    .int_to_float_u,
                    .float_to_int_s,
                    .float_to_int_u,
                    .int_to_ptr,
                    .jmp,
                    .br_if,
                    .br_table,
                    .ret,
                    .trap,
                    .unreach,
                    => {},
                    .gpu_atomic => {
                        const at = inst.data.gpu_atomic;
                        if (at.flags.is_wg_uniform) {
                            if (at.op != .add or inst.ty != .i32 or self.func.instConst(at.val).ty != .i32) {
                                return failWhy(self.opts, error.Unsupported, "workgroup-uniform gpu_atomic only supports .add on .i32");
                            }
                            if (at.flags.addr_space == .shared or self.is_shared[at.ptr.index()]) {
                                return failWhy(self.opts, error.Unsupported, "workgroup-uniform gpu_atomic requires global pointer");
                            }
                            self.has_wg_atomic = true;
                            self.has_barrier = true;
                            self.used_builtins.lid = true;
                        }
                    },
                    .gpu_pk_fma_f16 => {
                        if (inst.ty != .i32 or
                            self.func.instConst(inst.data.fma.a).ty != .i32 or
                            self.func.instConst(inst.data.fma.b).ty != .i32 or
                            self.func.instConst(inst.data.fma.c).ty != .i32)
                        {
                            return failWhy(self.opts, error.Unsupported, "MSL gpu_pk_fma_f16 requires (i32, i32, i32) -> i32");
                        }
                    },
                    .gpu_push_const => {
                        const elem_bytes = inst.ty.byteSize(self.func.target);
                        const byte_off = inst.data.gpu_push_const;
                        if ((byte_off % 4) != 0 or elem_bytes > self.opts.push_const_size or byte_off > self.opts.push_const_size - elem_bytes) {
                            return failWhy(self.opts, error.InvalidPushConstantOffset, "gpu_push_const offset out of bounds or unaligned");
                        }
                        if (self.is_used[iid.index()]) self.used_builtins.pc = true;
                    },
                    .ptr_to_int => {
                        if (self.is_shared[inst.data.un.a.index()]) {
                            return failWhy(self.opts, error.Unsupported, "MSL 2.4 forbids ptr_to_int on threadgroup shared pointers");
                        }
                    },
                    .bitcast => {
                        const src_ty = self.func.instConst(inst.data.un.a).ty;
                        const ok = (src_ty == .i32 and inst.ty == .f32) or (src_ty == .f32 and inst.ty == .i32);
                        if (!ok) {
                            return failWhy(self.opts, error.Unsupported, "MSL 2.4 bitcast only supports i32<->f32");
                        }
                    },
                    .gpu_subgroup => {
                        try self.validateSubgroupType(inst.data.gpu_subgroup.op, inst.ty);
                    },
                    .f16_to_f32 => {
                        const src_ty = self.func.instConst(inst.data.un.a).ty;
                        if (inst.ty != .f32 or (src_ty != .i16 and src_ty != .i32)) {
                            return failWhy(self.opts, error.Unsupported, "MSL f16_to_f32 requires i16/i32 -> f32");
                        }
                    },
                    .gpu_mma => {
                        if (inst.ty != .i64) {
                            return failWhy(self.opts, error.Unsupported, "gpu_mma result must be opaque i64 token");
                        }
                        const range = inst.data.gpu_mma.args;
                        const end = @as(u64, range.start) + @as(u64, range.len);
                        if (end > self.func.extra.items.len or range.len != 10) {
                            return failWhy(self.opts, error.Unsupported, "gpu_mma m16n8k16 requires valid 10-operand ExtraRange");
                        }
                        const args = self.func.extraInsts(range);
                        for (args[0..6]) |aid| {
                            if (self.func.instConst(aid).ty != .i32) {
                                return failWhy(self.opts, error.Unsupported, "gpu_mma matrix operands must be i32");
                            }
                        }
                        for (args[6..10]) |cid| {
                            if (self.func.instConst(cid).ty != .f32) {
                                return failWhy(self.opts, error.Unsupported, "gpu_mma accumulator operands must be f32");
                            }
                        }
                        const wg = self.opts.workgroup_size;
                        const wg_total: u64 = @as(u64, wg[0]) * @as(u64, wg[1]) * @as(u64, wg[2]);
                        if (wg_total == 0 or (wg_total % 32) != 0) {
                            return failWhy(self.opts, error.Unsupported, "MSL simdgroup MMA requires workgroup_size divisible by 32");
                        }
                        const max_sg: u32 = @intCast(wg_total / 32);
                        self.has_mma = true;
                        self.mma_max_sg = max_sg;
                        self.has_simd_ops = true;
                        self.used_builtins.lane = true;
                        self.used_builtins.sgid = true;
                    },
                    .gpu_mma_extract => {
                        const ex = inst.data.gpu_mma_extract;
                        if (inst.ty != .f32 or ex.lane >= 4 or self.func.instConst(ex.mma).op != .gpu_mma) {
                            return failWhy(self.opts, error.Unsupported, "invalid gpu_mma_extract in MSL emitter");
                        }
                    },
                    .icmp => {
                        const a_id = inst.data.icmp.a;
                        const b_id = inst.data.icmp.b;
                        if (self.func.instConst(a_id).ty == .ptr and self.is_shared[a_id.index()] != self.is_shared[b_id.index()]) {
                            return failWhy(self.opts, error.Unsupported, "MSL 2.4 forbids comparing threadgroup shared pointer with global pointer");
                        }
                    },
                    .gpu_builtin => if (self.is_used[iid.index()]) {
                        switch (inst.data.gpu_builtin) {
                            .global_id_x, .global_id_y, .global_id_z => self.used_builtins.gid = true,
                            .local_id_x, .local_id_y, .local_id_z => self.used_builtins.lid = true,
                            .group_id_x, .group_id_y, .group_id_z => self.used_builtins.tgid = true,
                            .workgroup_size_x, .workgroup_size_y, .workgroup_size_z => self.used_builtins.tgsz = true,
                            .num_workgroups_x, .num_workgroups_y, .num_workgroups_z => self.used_builtins.ntg = true,
                            .subgroup_lane_id => self.used_builtins.lane = true,
                            .subgroup_size => self.used_builtins.sgsz = true,
                            .subgroup_id => self.used_builtins.sgid = true,
                            .num_subgroups => self.used_builtins.nsg = true,
                        }
                    },
                    else => return failWhy(self.opts, error.Unsupported, "unsupported opcode for MSL backend"),
                }
                // Defense in depth for unverified IR: reject escaping opaque `.gpu_mma` tokens.
                const UseCheck = struct { func: *const Func, opts: EmitOptions, use_op: ir.Opcode };
                var uctx: UseCheck = .{ .func = self.func, .opts = self.opts, .use_op = inst.op };
                try self.func.forEachOperand(inst, &uctx, EmitError, struct {
                    fn cb(c: *UseCheck, op_id: InstId) EmitError!void {
                        if (op_id == .none or op_id.index() >= c.func.insts.items.len) {
                            return failWhy(c.opts, error.Unsupported, "invalid operand ref in MSL emitter");
                        }
                        if (c.func.instConst(op_id).op == .gpu_mma and c.use_op != .gpu_mma_extract) {
                            return failWhy(c.opts, error.Unsupported, "gpu_mma opaque token may only be consumed by gpu_mma_extract");
                        }
                    }
                }.cb);
                if (inst.op.isTerminator()) {
                    const EdgeCheck = struct { func: *const Func, opts: EmitOptions };
                    var ectx: EdgeCheck = .{ .func = self.func, .opts = self.opts };
                    try self.func.forEachSuccEdge(inst, &ectx, EmitError, struct {
                        fn cb(c: *EdgeCheck, _: BlockId, args_r: ExtraRange) EmitError!void {
                            for (c.func.extraInsts(args_r)) |aid| {
                                if (c.func.instConst(aid).op == .gpu_mma) {
                                    return failWhy(c.opts, error.Unsupported, "gpu_mma opaque token cannot escape across block edges");
                                }
                            }
                        }
                    }.cb);
                }
            }
        }
        // Unified post-scan Metal 32 KiB threadgroup memory check including MMA staging
        // and the 4-byte `workgroupAtomicAdd` broadcast slot.
        const mma_stage_bytes: u64 = if (self.has_mma) @as(u64, self.mma_max_sg) * 1280 else 0;
        const wg_atomic_bytes: u64 = if (self.has_wg_atomic) 4 else 0;
        if (@as(u64, self.shared.total_bytes) + mma_stage_bytes + wg_atomic_bytes > max_shared_bytes) {
            return failWhy(self.opts, error.Unsupported, "MSL threadgroup memory exceeds 32 KiB limit");
        }
    }

    fn validateSubgroupType(self: *const Emitter, op: GpuSubgroupOp, ty: ScalarType) EmitError!void {
        const ok = switch (op) {
            .fadd, .fmin, .fmax => ty == .f32,
            .quad_add, .quad_max => false,
            .iadd, .smax, .umax => ty == .i8 or ty == .i16 or ty == .i32,
            .broadcast_first => ty == .i8 or ty == .i16 or ty == .i32 or ty == .f32,
        };
        if (!ok) {
            return failWhy(self.opts, error.Unsupported, "MSL 2.4 SIMD collective op/type mismatch");
        }
    }

    /// Resolves and strictly validates `.shared` vs `.global` address space for memory ops.
    fn resolveAddrSpace(self: *const Emitter, addr_space: ir.AddrSpace, ptr_id: InstId) EmitError!bool {
        const ptr_sh = self.is_shared[ptr_id.index()];
        return switch (addr_space) {
            .shared => {
                if (!ptr_sh or self.shared.total_bytes == 0) {
                    return failWhy(self.opts, error.Unsupported, "shared addr_space requires proven shared pointer and non-empty shared memory");
                }
                return true;
            },
            .global => {
                if (ptr_sh) {
                    return failWhy(self.opts, error.Unsupported, "global addr_space cannot access a threadgroup shared pointer");
                }
                return false;
            },
            .generic => {
                if (ptr_sh and self.shared.total_bytes == 0) {
                    return failWhy(self.opts, error.Unsupported, "shared pointer access with empty shared memory");
                }
                return ptr_sh;
            },
            .push_constant, .private => failWhy(self.opts, error.Unsupported, "push_constant/private addr_space unsupported on MSL memory op"),
        };
    }

    fn emitBody(self: *Emitter) InternalError!void {
        const w = &self.body.writer;
        if (self.single_block) {
            const bb = self.cfg.rpo[0];
            for (self.func.blockConst(bb).insts.items) |iid| {
                try self.emitInst(w, iid, "    ");
            }
            return;
        }

        // Multi-block CFG: declare every used SSA value and block param at function top so
        // values defined in one `case` remain visible in dominated `case`s with zero shadowing.
        const dw = &self.decls.writer;
        for (self.cfg.rpo) |bb| {
            const blk = self.func.blockConst(bb);
            for (blk.params.items) |pid| {
                const ty = self.func.instConst(pid).ty;
                try dw.print("    {s} v{d} = {s};\n", .{ mslLocalType(ty).?, pid.index(), mslZeroLit(ty) });
                self.declared_vars += 1;
            }
            for (blk.insts.items) |iid| {
                const inst = self.func.instConst(iid);
                if (inst.op.isTerminator() or inst.ty == .void) continue;
                // `.gpu_mma` has side effects and is always emitted even with 0 extract consumers,
                // so declare its 4 output locals regardless of `self.is_used`.
                if (inst.op == .gpu_mma) {
                    try dw.print("    float _zest_mma_d{d}_0 = 0.0f, _zest_mma_d{d}_1 = 0.0f, _zest_mma_d{d}_2 = 0.0f, _zest_mma_d{d}_3 = 0.0f;\n", .{
                        iid.index(), iid.index(), iid.index(), iid.index(),
                    });
                    self.declared_vars += 4;
                    continue;
                }
                if (!self.is_used[iid.index()]) continue;
                try dw.print("    {s} v{d} = {s};\n", .{ mslLocalType(inst.ty).?, iid.index(), mslZeroLit(inst.ty) });
                self.declared_vars += 1;
            }
        }

        const entry_bb = self.cfg.rpo[0];
        try w.print("    uint __bb = {d}u;\n", .{entry_bb.index()});
        try w.print("    while (true) {{\n", .{});
        try w.print("        switch (__bb) {{\n", .{});
        for (self.cfg.rpo) |bb| {
            try w.print("        case {d}u: {{\n", .{bb.index()});
            for (self.func.blockConst(bb).insts.items) |iid| {
                try self.emitInst(w, iid, "            ");
            }
            try w.print("        }}\n", .{});
        }
        try w.print("        default:\n", .{});
        try w.print("            return;\n", .{});
        try w.print("        }}\n", .{});
        try w.print("    }}\n", .{});
    }

    fn finalizeModule(self: *Emitter) (Allocator.Error || error{WriteFailed})![]u8 {
        var out = std.Io.Writer.Allocating.init(self.gpa);
        errdefer out.deinit();
        const w = &out.writer;

        try w.print("// Generated by ZestSSA zero-LLVM MSL backend\n", .{});
        try w.print("// workgroup_size: {d}, {d}, {d}\n", .{
            self.opts.workgroup_size[0],
            self.opts.workgroup_size[1],
            self.opts.workgroup_size[2],
        });
        try w.print("#include <metal_stdlib>\n", .{});
        try w.print("using namespace metal;\n\n", .{});

        if (self.used_helpers.mulhi_u64) {
            try w.writeAll(
                \\static inline ulong __zest_mulhi_u64(ulong a, ulong b) {
                \\    const ulong a_lo = a & 0xfffffffful;
                \\    const ulong a_hi = a >> 32u;
                \\    const ulong b_lo = b & 0xfffffffful;
                \\    const ulong b_hi = b >> 32u;
                \\    const ulong p0 = a_lo * b_lo;
                \\    const ulong p1 = a_lo * b_hi;
                \\    const ulong p2 = a_hi * b_lo;
                \\    const ulong p3 = a_hi * b_hi;
                \\    const ulong mid = (p0 >> 32u) + (p1 & 0xfffffffful) + (p2 & 0xfffffffful);
                \\    return p3 + (p1 >> 32u) + (p2 >> 32u) + (mid >> 32u);
                \\}
                \\
                \\
            );
        }
        if (self.used_helpers.mulhi_s64) {
            try w.writeAll(
                \\static inline ulong __zest_mulhi_s64(ulong a, ulong b) {
                \\    const ulong hi = __zest_mulhi_u64(a, b);
                \\    const ulong t1 = ((static_cast<long>(a) < 0) ? b : 0ul);
                \\    const ulong t2 = ((static_cast<long>(b) < 0) ? a : 0ul);
                \\    return hi - t1 - t2;
                \\}
                \\
                \\
            );
        }
        if (self.used_helpers.bswap64) {
            try w.writeAll(
                \\static inline ulong __zest_bswap64(ulong x) {
                \\    return ((x & 0x00000000000000fful) << 56u) |
                \\           ((x & 0x000000000000ff00ul) << 40u) |
                \\           ((x & 0x0000000000ff0000ul) << 24u) |
                \\           ((x & 0x00000000ff000000ul) << 8u)  |
                \\           ((x & 0x000000ff00000000ul) >> 8u)  |
                \\           ((x & 0x0000ff0000000000ul) >> 24u) |
                \\           ((x & 0x00ff000000000000ul) >> 40u) |
                \\           ((x & 0xff00000000000000ul) >> 56u);
                \\}
                \\
                \\
            );
        }
        if (self.has_mma) {
            // Stages PTX m16n8k16 fragments through per-simdgroup threadgroup tiles and
            // executes 4 native Apple Silicon `simdgroup_multiply_accumulate` 8x8 ops.
            // Trailing simdgroup_barrier prevents WAR races between consecutive MMAs.
            try w.writeAll(
                \\static inline void __zest_mma_m16n8k16_f16_f32(
                \\    threadgroup half* smem_a,
                \\    threadgroup half* smem_b,
                \\    threadgroup float* smem_d,
                \\    uint lane,
                \\    uint a0, uint a1, uint a2, uint a3,
                \\    uint b0, uint b1,
                \\    float c0, float c1, float c2, float c3,
                \\    thread float& d0, thread float& d1, thread float& d2, thread float& d3
                \\) {
                \\    const uint grp = lane >> 2u;
                \\    const uint tid = lane & 3u;
                \\    const uint k_lo = tid << 1u;
                \\    const uint k_hi = k_lo + 8u;
                \\    const uint r_lo = grp;
                \\    const uint r_hi = grp + 8u;
                \\    smem_a[r_lo * 16u + k_lo]      = as_type<half>(static_cast<ushort>(a0 & 0xffffu));
                \\    smem_a[r_lo * 16u + k_lo + 1u] = as_type<half>(static_cast<ushort>(a0 >> 16u));
                \\    smem_a[r_hi * 16u + k_lo]      = as_type<half>(static_cast<ushort>(a1 & 0xffffu));
                \\    smem_a[r_hi * 16u + k_lo + 1u] = as_type<half>(static_cast<ushort>(a1 >> 16u));
                \\    smem_a[r_lo * 16u + k_hi]      = as_type<half>(static_cast<ushort>(a2 & 0xffffu));
                \\    smem_a[r_lo * 16u + k_hi + 1u] = as_type<half>(static_cast<ushort>(a2 >> 16u));
                \\    smem_a[r_hi * 16u + k_hi]      = as_type<half>(static_cast<ushort>(a3 & 0xffffu));
                \\    smem_a[r_hi * 16u + k_hi + 1u] = as_type<half>(static_cast<ushort>(a3 >> 16u));
                \\    smem_b[k_lo * 8u + grp]        = as_type<half>(static_cast<ushort>(b0 & 0xffffu));
                \\    smem_b[(k_lo + 1u) * 8u + grp] = as_type<half>(static_cast<ushort>(b0 >> 16u));
                \\    smem_b[k_hi * 8u + grp]        = as_type<half>(static_cast<ushort>(b1 & 0xffffu));
                \\    smem_b[(k_hi + 1u) * 8u + grp] = as_type<half>(static_cast<ushort>(b1 >> 16u));
                \\    const uint c_col = tid << 1u;
                \\    smem_d[r_lo * 8u + c_col]      = c0;
                \\    smem_d[r_lo * 8u + c_col + 1u] = c1;
                \\    smem_d[r_hi * 8u + c_col]      = c2;
                \\    smem_d[r_hi * 8u + c_col + 1u] = c3;
                \\    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                \\    metal::simdgroup_half8x8 a_t0, a_t1, a_b0, a_b1, b_0, b_1;
                \\    metal::simdgroup_float8x8 d_t, d_b;
                \\    metal::simdgroup_load(a_t0, smem_a + 0u, 16u);
                \\    metal::simdgroup_load(a_t1, smem_a + 8u, 16u);
                \\    metal::simdgroup_load(a_b0, smem_a + 128u, 16u);
                \\    metal::simdgroup_load(a_b1, smem_a + 136u, 16u);
                \\    metal::simdgroup_load(b_0, smem_b + 0u, 8u);
                \\    metal::simdgroup_load(b_1, smem_b + 64u, 8u);
                \\    metal::simdgroup_load(d_t, smem_d + 0u, 8u);
                \\    metal::simdgroup_load(d_b, smem_d + 64u, 8u);
                \\    metal::simdgroup_multiply_accumulate(d_t, a_t0, b_0, d_t);
                \\    metal::simdgroup_multiply_accumulate(d_t, a_t1, b_1, d_t);
                \\    metal::simdgroup_multiply_accumulate(d_b, a_b0, b_0, d_b);
                \\    metal::simdgroup_multiply_accumulate(d_b, a_b1, b_1, d_b);
                \\    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                \\    metal::simdgroup_store(d_t, smem_d + 0u, 8u);
                \\    metal::simdgroup_store(d_b, smem_d + 64u, 8u);
                \\    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                \\    d0 = smem_d[r_lo * 8u + c_col];
                \\    d1 = smem_d[r_lo * 8u + c_col + 1u];
                \\    d2 = smem_d[r_hi * 8u + c_col];
                \\    d3 = smem_d[r_hi * 8u + c_col + 1u];
                \\    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                \\}
                \\
                \\
            );
        }

        try w.print("kernel void {s}(", .{self.sanitized_entry});
        var first_param = true;
        const ub = self.used_builtins;
        const params = [_]struct { show: bool, text: []const u8 }{
            .{ .show = ub.pc, .text = "constant uchar* __zest_pc [[buffer(0)]]" },
            .{ .show = ub.gid, .text = "uint3 __zest_gid [[thread_position_in_grid]]" },
            .{ .show = ub.lid, .text = "uint3 __zest_lid [[thread_position_in_threadgroup]]" },
            .{ .show = ub.tgid, .text = "uint3 __zest_tgid [[threadgroup_position_in_grid]]" },
            .{ .show = ub.tgsz, .text = "uint3 __zest_tgsz [[threads_per_threadgroup]]" },
            .{ .show = ub.ntg, .text = "uint3 __zest_ntg [[threadgroups_per_grid]]" },
            .{ .show = ub.lane, .text = "uint __zest_lane [[thread_index_in_simdgroup]]" },
            .{ .show = ub.sgsz, .text = "uint __zest_sgsz [[threads_per_simdgroup]]" },
            .{ .show = ub.sgid, .text = "uint __zest_sgid [[simdgroup_index_in_threadgroup]]" },
            .{ .show = ub.nsg, .text = "uint __zest_nsg [[simdgroups_per_threadgroup]]" },
        };
        for (params) |p| {
            if (!p.show) continue;
            if (first_param) {
                try w.print("\n    {s}", .{p.text});
                first_param = false;
            } else {
                try w.print(",\n    {s}", .{p.text});
            }
        }
        if (!first_param) try w.print("\n", .{});
        try w.print(") {{\n", .{});

        if (self.shared.total_bytes > 0) {
            try w.print("    alignas({d}) threadgroup uchar __zest_smem[{d}];\n", .{
                self.shared.max_align,
                self.shared.total_bytes,
            });
        }
        if (self.has_wg_atomic) {
            try w.writeAll("    threadgroup uint __zest_wg_atomic_slot;\n");
        }
        if (self.has_mma) {
            try w.print("    threadgroup half _zest_mma_a[{d}][256];\n", .{self.mma_max_sg});
            try w.print("    threadgroup half _zest_mma_b[{d}][128];\n", .{self.mma_max_sg});
            try w.print("    threadgroup float _zest_mma_d[{d}][128];\n", .{self.mma_max_sg});
        }
        if (self.decls.written().len > 0) {
            try w.writeAll(self.decls.written());
        }
        if (self.body.written().len > 0) {
            try w.writeAll(self.body.written());
        }
        try w.print("}}\n", .{});

        return try out.toOwnedSlice();
    }

    // --- LHS / formatting helpers ---

    /// Writes `vN = ` (multi-block) or `const T vN = ` (single-block) before an RHS expression.
    fn beginAssign(self: *Emitter, w: *std.Io.Writer, indent: []const u8, iid: InstId, ty: ScalarType) !void {
        if (self.single_block) {
            try w.print("{s}const {s} v{d} = ", .{ indent, mslLocalType(ty).?, iid.index() });
            self.declared_vars += 1;
        } else {
            try w.print("{s}v{d} = ", .{ indent, iid.index() });
        }
    }

    fn writeMaskSuffix(w: *std.Io.Writer, ty: ScalarType) !void {
        if (ty == .i8) {
            try w.writeAll(" & 0xffu");
        } else if (ty == .i16) {
            try w.writeAll(" & 0xffffu");
        }
    }

    /// Writes a signed C++ expression for `id` (sign-extending narrow `i8`/`i16`/`i1` to `int`).
    fn writeSignedExpr(self: *const Emitter, w: *std.Io.Writer, id: InstId) !void {
        const ty = self.func.instConst(id).ty;
        switch (ty) {
            .i1 => try w.print("(v{d} ? -1 : 0)", .{id.index()}),
            .i8 => try w.print("static_cast<int>(static_cast<char>(v{d} & 0xffu))", .{id.index()}),
            .i16 => try w.print("static_cast<int>(static_cast<short>(v{d} & 0xffffu))", .{id.index()}),
            .i32 => try w.print("static_cast<int>(v{d})", .{id.index()}),
            .i64, .ptr => try w.print("static_cast<long>(v{d})", .{id.index()}),
            else => unreachable,
        }
    }

    /// Writes an unsigned C++ expression for `id`, masking narrow integers cleanly.
    fn writeUnsignedExpr(self: *const Emitter, w: *std.Io.Writer, id: InstId) !void {
        const ty = self.func.instConst(id).ty;
        switch (ty) {
            .i1 => try w.print("(v{d} ? 1u : 0u)", .{id.index()}),
            .i8 => try w.print("(v{d} & 0xffu)", .{id.index()}),
            .i16 => try w.print("(v{d} & 0xffffu)", .{id.index()}),
            .i32, .i64, .ptr => try w.print("v{d}", .{id.index()}),
            else => unreachable,
        }
    }

    /// Writes the exact typed `device` or `threadgroup` pointer expression for a memory op,
    /// taking an `i64` byte offset so `INT32_MAX + byte_index` cannot overflow.
    fn writeTypedPtr(
        w: *std.Io.Writer,
        ptr_id: InstId,
        off: i64,
        is_sh: bool,
        qual: []const u8,
        elem_ty_name: []const u8,
    ) !void {
        const space = if (is_sh) "threadgroup" else "device";
        if (is_sh) {
            // `__zest_smem` offset arithmetic in `long` avoids unsigned underflow on negative `off`.
            try w.print("reinterpret_cast<{s} {s}{s}*>(__zest_smem + static_cast<long>(v{d})", .{ space, qual, elem_ty_name, ptr_id.index() });
            if (off != 0) {
                try w.print(" + {d}l", .{off});
            }
            try w.writeAll(")");
        } else {
            try w.print("reinterpret_cast<{s} {s}{s}*>(v{d}", .{ space, qual, elem_ty_name, ptr_id.index() });
            if (off != 0) {
                try w.print(" + static_cast<ulong>({d}l)", .{off});
            }
            try w.writeAll(")");
        }
    }

    /// Emits cycle-safe simultaneous assignments `tgt.params[i] <- args[i]` using block-scoped
    /// temporaries so cyclic swaps (`a, b = b, a`) never clobber live source values.
    fn emitParallelCopies(
        self: *Emitter,
        w: *std.Io.Writer,
        indent: []const u8,
        tgt_bb: BlockId,
        args_range: ExtraRange,
    ) !void {
        const params = self.func.blockConst(tgt_bb).params.items;
        const args = self.func.extraInsts(args_range);
        if (params.len == 0) return;
        std.debug.assert(params.len == args.len);

        var count: usize = 0;
        for (params, args) |pid, aid| {
            if (pid.index() != aid.index()) count += 1;
        }
        if (count == 0) return;
        if (count == 1) {
            for (params, args) |pid, aid| {
                if (pid.index() == aid.index()) continue;
                try w.print("{s}v{d} = v{d};\n", .{ indent, pid.index(), aid.index() });
            }
            return;
        }

        const base_tmp = self.next_tmp;
        self.next_tmp += @intCast(count);
        var ti: u32 = 0;
        for (params, args) |pid, aid| {
            if (pid.index() == aid.index()) continue;
            const ty = self.func.instConst(pid).ty;
            try w.print("{s}const {s} __phi_t{d} = v{d};\n", .{ indent, mslLocalType(ty).?, base_tmp + ti, aid.index() });
            ti += 1;
        }
        ti = 0;
        for (params, args) |pid, aid| {
            if (pid.index() == aid.index()) continue;
            try w.print("{s}v{d} = __phi_t{d};\n", .{ indent, pid.index(), base_tmp + ti });
            ti += 1;
        }
    }

    // --- Instruction lowering ---

    fn emitInst(self: *Emitter, w: *std.Io.Writer, iid: InstId, indent: []const u8) InternalError!void {
        const inst = self.func.instConst(iid);
        // Skip pure dead instructions so generated MSL stays compact and warning-free.
        if (!inst.op.isTerminator() and inst.ty != .void and !self.is_used[iid.index()] and inst.op.isPure()) {
            return;
        }

        switch (inst.op) {
            .block_param => unreachable,
            .iconst => {
                const imm = inst.data.imm64 & intMask(inst.ty);
                try self.beginAssign(w, indent, iid, inst.ty);
                switch (inst.ty) {
                    .i1 => try w.print("{s};\n", .{if (imm != 0) "true" else "false"}),
                    .i8, .i16, .i32 => try w.print("{d}u;\n", .{imm}),
                    .i64 => try w.print("{d}ul;\n", .{imm}),
                    else => return failWhy(self.opts, error.Unsupported, "unsupported MSL iconst type"),
                }
            },
            .fconst => {
                if (inst.ty != .f32) return failWhy(self.opts, error.Unsupported, "MSL only supports f32 float constants");
                const bits: u32 = @truncate(inst.data.imm64);
                try self.beginAssign(w, indent, iid, .f32);
                try w.print("as_type<float>(0x{X:0>8}u);\n", .{bits});
            },
            .undef => {
                try self.beginAssign(w, indent, iid, inst.ty);
                try w.print("{s};\n", .{mslZeroLit(inst.ty)});
            },
            .gpu_builtin => {
                try self.beginAssign(w, indent, iid, inst.ty);
                try self.emitGpuBuiltin(w, inst.data.gpu_builtin);
                try w.writeAll(";\n");
            },
            .gpu_push_const => {
                try self.beginAssign(w, indent, iid, inst.ty);
                try self.emitPushConst(w, inst.ty, inst.data.gpu_push_const);
                try w.writeAll(";\n");
            },
            .gpu_shared_ptr => {
                const so = inst.data.slot_off;
                const total_off: u64 = @as(u64, self.shared.slot_offsets[so.slot.index()]) + @as(u64, so.off);
                try self.beginAssign(w, indent, iid, .ptr);
                try w.print("{d}ul;\n", .{total_off});
            },
            .gpu_barrier => {
                self.has_barrier = true;
                switch (inst.data.gpu_barrier) {
                    .workgroup => try w.print("{s}threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n", .{indent}),
                    .subgroup => try w.print("{s}simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n", .{indent}),
                }
            },
            .gpu_subgroup => {
                self.has_simd_ops = true;
                try self.emitSubgroup(w, indent, iid, inst.ty, inst.data.gpu_subgroup.op, inst.data.gpu_subgroup.a);
            },
            .gpu_mma => {
                const args = self.func.extraInsts(inst.data.gpu_mma.args);
                if (self.single_block) {
                    try w.print("{s}float _zest_mma_d{d}_0 = 0.0f, _zest_mma_d{d}_1 = 0.0f, _zest_mma_d{d}_2 = 0.0f, _zest_mma_d{d}_3 = 0.0f;\n", .{
                        indent, iid.index(), iid.index(), iid.index(), iid.index(),
                    });
                }
                try w.print(
                    "{s}__zest_mma_m16n8k16_f16_f32(_zest_mma_a[__zest_sgid], _zest_mma_b[__zest_sgid], _zest_mma_d[__zest_sgid], __zest_lane, v{d}, v{d}, v{d}, v{d}, v{d}, v{d}, v{d}, v{d}, v{d}, v{d}, _zest_mma_d{d}_0, _zest_mma_d{d}_1, _zest_mma_d{d}_2, _zest_mma_d{d}_3);\n",
                    .{
                        indent,
                        args[0].index(),
                        args[1].index(),
                        args[2].index(),
                        args[3].index(),
                        args[4].index(),
                        args[5].index(),
                        args[6].index(),
                        args[7].index(),
                        args[8].index(),
                        args[9].index(),
                        iid.index(),
                        iid.index(),
                        iid.index(),
                        iid.index(),
                    },
                );
            },
            .gpu_mma_extract => {
                const ex = inst.data.gpu_mma_extract;
                try self.beginAssign(w, indent, iid, .f32);
                try w.print("_zest_mma_d{d}_{d};\n", .{ ex.mma.index(), ex.lane });
            },
            .gpu_atomic => try self.emitGpuAtomic(w, indent, iid, inst.ty, inst.data.gpu_atomic),
            .atomic_rmw => try self.emitAtomicRmw(w, indent, iid, inst.ty, inst.data.atomic_rmw),
            .atomic_cmpxchg => try self.emitAtomicCmpXchg(w, indent, iid, inst.ty, inst.data.atomic_cmpxchg),
            .ptr_add => {
                const off_id = inst.data.bin.b;
                try self.beginAssign(w, indent, iid, .ptr);
                try w.print("v{d} + static_cast<ulong>(", .{inst.data.bin.a.index()});
                if (self.func.instConst(off_id).ty == .i64 or self.func.instConst(off_id).ty == .ptr) {
                    try w.print("v{d}", .{off_id.index()});
                } else {
                    try self.writeSignedExpr(w, off_id);
                }
                try w.writeAll(");\n");
            },
            .load => try self.emitLoad(w, indent, iid, inst.ty, inst.data.load),
            .store => try self.emitStore(w, indent, inst.data.store),
            .add, .sub, .mul, .mul_hi_u, .mul_hi_s, .div_u, .div_s, .rem_u, .rem_s, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s, .rotl, .rotr => {
                try self.emitIntBin(w, indent, iid, inst.op, inst.ty, inst.data.bin.a, inst.data.bin.b);
            },
            .neg => {
                const a = inst.data.un.a;
                try self.beginAssign(w, indent, iid, inst.ty);
                switch (inst.ty) {
                    .i1 => try w.print("v{d};\n", .{a.index()}),
                    .i8, .i16, .i32 => {
                        try w.print("(0u - v{d})", .{a.index()});
                        try writeMaskSuffix(w, inst.ty);
                        try w.writeAll(";\n");
                    },
                    .i64 => try w.print("(0ul - v{d});\n", .{a.index()}),
                    else => return failWhy(self.opts, error.Unsupported, "unsupported neg type"),
                }
            },
            .bit_not => {
                const a = inst.data.un.a;
                try self.beginAssign(w, indent, iid, inst.ty);
                switch (inst.ty) {
                    .i1 => try w.print("(!v{d});\n", .{a.index()}),
                    .i8, .i16, .i32 => {
                        try w.print("(~v{d})", .{a.index()});
                        try writeMaskSuffix(w, inst.ty);
                        try w.writeAll(";\n");
                    },
                    .i64 => try w.print("(~v{d});\n", .{a.index()}),
                    else => return failWhy(self.opts, error.Unsupported, "unsupported bit_not type"),
                }
            },
            .clz, .ctz, .popcnt, .bswap, .bit_reverse => {
                try self.emitIntBitUnary(w, indent, iid, inst.op, inst.ty, inst.data.un.a);
            },
            .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax => {
                if (inst.ty != .f32) return failWhy(self.opts, error.Unsupported, "MSL only supports f32 float ops");
                const a = inst.data.bin.a.index();
                const b = inst.data.bin.b.index();
                try self.beginAssign(w, indent, iid, .f32);
                switch (inst.op) {
                    .fadd => try w.print("v{d} + v{d};\n", .{ a, b }),
                    .fsub => try w.print("v{d} - v{d};\n", .{ a, b }),
                    .fmul => try w.print("v{d} * v{d};\n", .{ a, b }),
                    .fdiv => try w.print("v{d} / v{d};\n", .{ a, b }),
                    .fmin => try w.print("metal::fmin(v{d}, v{d});\n", .{ a, b }),
                    .fmax => try w.print("metal::fmax(v{d}, v{d});\n", .{ a, b }),
                    else => unreachable,
                }
            },
            .fma => {
                if (inst.ty != .f32) return failWhy(self.opts, error.Unsupported, "MSL only supports f32 fma");
                try self.beginAssign(w, indent, iid, .f32);
                try w.print("metal::fma(v{d}, v{d}, v{d});\n", .{
                    inst.data.fma.a.index(),
                    inst.data.fma.b.index(),
                    inst.data.fma.c.index(),
                });
            },
            .gpu_pk_fma_f16 => {
                try self.beginAssign(w, indent, iid, .i32);
                try w.print("as_type<uint>(metal::fma(as_type<half2>(v{d}), as_type<half2>(v{d}), as_type<half2>(v{d})));\n", .{
                    inst.data.fma.a.index(),
                    inst.data.fma.b.index(),
                    inst.data.fma.c.index(),
                });
            },
            .fneg, .fabs, .fsqrt, .ffloor, .fceil, .ftrunc, .fround, .fround_even, .fexp => {
                if (inst.ty != .f32) return failWhy(self.opts, error.Unsupported, "MSL only supports f32 float math");
                const a = inst.data.un.a.index();
                try self.beginAssign(w, indent, iid, .f32);
                switch (inst.op) {
                    .fneg => try w.print("-v{d};\n", .{a}),
                    .fabs => try w.print("metal::fabs(v{d});\n", .{a}),
                    .fsqrt => try w.print("metal::sqrt(v{d});\n", .{a}),
                    .ffloor => try w.print("metal::floor(v{d});\n", .{a}),
                    .fceil => try w.print("metal::ceil(v{d});\n", .{a}),
                    .ftrunc => try w.print("metal::trunc(v{d});\n", .{a}),
                    .fround => try w.print("metal::round(v{d});\n", .{a}),
                    .fround_even => try w.print("metal::rint(v{d});\n", .{a}),
                    .fexp => try w.print("metal::exp(v{d});\n", .{a}),
                    else => unreachable,
                }
            },
            .icmp => try self.emitICmp(w, indent, iid, inst.data.icmp.cond, inst.data.icmp.a, inst.data.icmp.b),
            .fcmp => try self.emitFCmp(w, indent, iid, inst.data.fcmp.cond, inst.data.fcmp.a, inst.data.fcmp.b),
            .select => {
                const sel = inst.data.select;
                try self.beginAssign(w, indent, iid, inst.ty);
                try w.print("(v{d} ? v{d} : v{d});\n", .{ sel.cond.index(), sel.t.index(), sel.f.index() });
            },
            .zext, .sext, .trunc, .bitcast, .int_to_float_s, .int_to_float_u, .f16_to_f32, .float_to_int_s, .float_to_int_u, .float_cast, .ptr_to_int, .int_to_ptr => {
                try self.emitCast(w, indent, iid, inst.op, inst.ty, inst.data.un.a);
            },
            .jmp => {
                const tgt = inst.data.jmp.target;
                try self.emitParallelCopies(w, indent, tgt, inst.data.jmp.args);
                try w.print("{s}__bb = {d}u;\n", .{ indent, tgt.index() });
                try w.print("{s}break;\n", .{indent});
            },
            .br_if => {
                const br = self.func.getBrIf(inst.data.br_if.payload);
                var sub_buf: [64]u8 = undefined;
                const sub_indent = std.fmt.bufPrint(&sub_buf, "{s}    ", .{indent}) catch "                ";
                try w.print("{s}if (v{d}) {{\n", .{ indent, inst.data.br_if.cond.index() });
                try self.emitParallelCopies(w, sub_indent, br.then_bb, br.then_args);
                try w.print("{s}__bb = {d}u;\n", .{ sub_indent, br.then_bb.index() });
                try w.print("{s}break;\n", .{sub_indent});
                try w.print("{s}}} else {{\n", .{indent});
                try self.emitParallelCopies(w, sub_indent, br.else_bb, br.else_args);
                try w.print("{s}__bb = {d}u;\n", .{ sub_indent, br.else_bb.index() });
                try w.print("{s}break;\n", .{sub_indent});
                try w.print("{s}}}\n", .{indent});
            },
            .br_table => {
                const bt_val = inst.data.br_table.val;
                const bt_ty = self.func.instConst(bt_val).ty;
                const bt_info = self.func.getBrTable(inst.data.br_table.payload);
                const lit_suf: []const u8 = if (bt_ty == .i64) "ul" else "u";
                var sub_buf: [64]u8 = undefined;
                const sub_indent = std.fmt.bufPrint(&sub_buf, "{s}    ", .{indent}) catch "                ";
                var ci: u32 = 0;
                while (ci < bt_info.case_count) : (ci += 1) {
                    const sc = bt_info.caseAt(self.func, ci);
                    if (ci == 0) {
                        try w.print("{s}if (", .{indent});
                    } else {
                        try w.print("{s}}} else if (", .{indent});
                    }
                    if (sc.lo == sc.hi) {
                        try self.writeUnsignedExpr(w, bt_val);
                        try w.print(" == {d}{s}) {{\n", .{ sc.lo, lit_suf });
                    } else {
                        try w.writeAll("(");
                        try self.writeUnsignedExpr(w, bt_val);
                        try w.print(" >= {d}{s}) && (", .{ sc.lo, lit_suf });
                        try self.writeUnsignedExpr(w, bt_val);
                        try w.print(" <= {d}{s})) {{\n", .{ sc.hi, lit_suf });
                    }
                    try self.emitParallelCopies(w, sub_indent, sc.target, sc.args);
                    try w.print("{s}__bb = {d}u;\n", .{ sub_indent, sc.target.index() });
                    try w.print("{s}break;\n", .{sub_indent});
                }
                if (bt_info.case_count > 0) {
                    try w.print("{s}}} else {{\n", .{indent});
                    try self.emitParallelCopies(w, sub_indent, bt_info.default_bb, bt_info.default_args);
                    try w.print("{s}__bb = {d}u;\n", .{ sub_indent, bt_info.default_bb.index() });
                    try w.print("{s}break;\n", .{sub_indent});
                    try w.print("{s}}}\n", .{indent});
                } else {
                    try self.emitParallelCopies(w, indent, bt_info.default_bb, bt_info.default_args);
                    try w.print("{s}__bb = {d}u;\n", .{ indent, bt_info.default_bb.index() });
                    try w.print("{s}break;\n", .{indent});
                }
            },
            .ret => try w.print("{s}return;\n", .{indent}),
            .trap, .unreach => try w.print("{s}return; // trap/unreachable\n", .{indent}),
            else => return failWhy(self.opts, error.Unsupported, "unsupported opcode for MSL backend"),
        }
    }

    fn emitGpuBuiltin(self: *const Emitter, w: *std.Io.Writer, b: GpuBuiltin) !void {
        _ = self;
        switch (b) {
            .global_id_x => try w.writeAll("__zest_gid.x"),
            .global_id_y => try w.writeAll("__zest_gid.y"),
            .global_id_z => try w.writeAll("__zest_gid.z"),
            .local_id_x => try w.writeAll("__zest_lid.x"),
            .local_id_y => try w.writeAll("__zest_lid.y"),
            .local_id_z => try w.writeAll("__zest_lid.z"),
            .group_id_x => try w.writeAll("__zest_tgid.x"),
            .group_id_y => try w.writeAll("__zest_tgid.y"),
            .group_id_z => try w.writeAll("__zest_tgid.z"),
            .workgroup_size_x => try w.writeAll("__zest_tgsz.x"),
            .workgroup_size_y => try w.writeAll("__zest_tgsz.y"),
            .workgroup_size_z => try w.writeAll("__zest_tgsz.z"),
            .num_workgroups_x => try w.writeAll("__zest_ntg.x"),
            .num_workgroups_y => try w.writeAll("__zest_ntg.y"),
            .num_workgroups_z => try w.writeAll("__zest_ntg.z"),
            .subgroup_lane_id => try w.writeAll("__zest_lane"),
            .subgroup_size => try w.writeAll("__zest_sgsz"),
            .subgroup_id => try w.writeAll("__zest_sgid"),
            .num_subgroups => try w.writeAll("__zest_nsg"),
        }
    }

    fn emitPushConst(self: *const Emitter, w: *std.Io.Writer, ty: ScalarType, byte_off: u32) InternalError!void {
        const elem_bytes = ty.byteSize(self.func.target);
        if ((byte_off % 4) != 0 or elem_bytes > self.opts.push_const_size or byte_off > self.opts.push_const_size - elem_bytes) {
            return error.InvalidPushConstantOffset;
        }
        switch (ty) {
            .i1 => try w.print("((*reinterpret_cast<constant uchar*>(__zest_pc + {d}u)) != 0u)", .{byte_off}),
            .i8 => try w.print("static_cast<uint>(*reinterpret_cast<constant uchar*>(__zest_pc + {d}u))", .{byte_off}),
            .i16 => try w.print("static_cast<uint>(*reinterpret_cast<constant ushort*>(__zest_pc + {d}u))", .{byte_off}),
            .i32 => try w.print("*reinterpret_cast<constant uint*>(__zest_pc + {d}u)", .{byte_off}),
            .f32 => try w.print("*reinterpret_cast<constant float*>(__zest_pc + {d}u)", .{byte_off}),
            .i64, .ptr => {
                if ((byte_off % 8) == 0) {
                    try w.print("*reinterpret_cast<constant ulong*>(__zest_pc + {d}u)", .{byte_off});
                } else {
                    // Reassemble 4-byte-aligned 64-bit little-endian push constant from two `uint` words.
                    try w.print("(static_cast<ulong>(*reinterpret_cast<constant uint*>(__zest_pc + {d}u)) | (static_cast<ulong>(*reinterpret_cast<constant uint*>(__zest_pc + {d}u)) << 32u))", .{ byte_off, byte_off + 4 });
                }
            },
            else => return failWhy(self.opts, error.Unsupported, "unsupported MSL push constant type"),
        }
    }

    fn emitLoad(self: *Emitter, w: *std.Io.Writer, indent: []const u8, iid: InstId, ty: ScalarType, ld: anytype) InternalError!void {
        if (ld.flags.is_atomic) return failWhy(self.opts, error.Unsupported, "atomic load not yet supported in MSL");
        const is_sh = try self.resolveAddrSpace(ld.flags.addr_space, ld.ptr);
        const elem_bytes = ty.byteSize(self.func.target);
        const is_unaligned = elem_bytes > 1 and ld.flags.alignment() < elem_bytes;
        if (is_unaligned and ld.flags.is_volatile) {
            return failWhy(self.opts, error.Unsupported, "unaligned volatile load unsupported in MSL");
        }
        const qual = if (ld.flags.is_volatile) "const volatile " else "const ";
        if (self.is_used[iid.index()]) {
            try self.beginAssign(w, indent, iid, ty);
        } else {
            try w.print("{s}(void)(", .{indent});
        }
        if (is_unaligned) {
            // Reassemble little-endian bytes safely via `uchar` reads to avoid misaligned access UB.
            const is64 = ty == .i64 or ty == .ptr;
            const out_int = if (is64) "ulong" else "uint";
            if (ty == .f32) try w.writeAll("as_type<float>(");
            try w.writeAll("(");
            var bi: u32 = 0;
            while (bi < elem_bytes) : (bi += 1) {
                if (bi > 0) try w.writeAll(" | (");
                try w.print("static_cast<{s}>(*", .{out_int});
                try writeTypedPtr(w, ld.ptr, @as(i64, ld.off) + @as(i64, bi), is_sh, qual, "uchar");
                try w.writeAll(")");
                if (bi > 0) try w.print(" << {d}u)", .{bi * 8});
            }
            try w.writeAll(")");
            if (ty == .f32) try w.writeAll(")");
        } else switch (ty) {
            .i1 => {
                try w.writeAll("(*");
                try writeTypedPtr(w, ld.ptr, ld.off, is_sh, qual, "uchar");
                try w.writeAll(" != 0u)");
            },
            .i8, .i16 => {
                try w.writeAll("static_cast<uint>(*");
                try writeTypedPtr(w, ld.ptr, ld.off, is_sh, qual, mslMemType(ty));
                try w.writeAll(")");
            },
            .i32, .i64, .ptr, .f32 => {
                try w.writeAll("*");
                try writeTypedPtr(w, ld.ptr, ld.off, is_sh, qual, mslMemType(ty));
            },
            else => return failWhy(self.opts, error.Unsupported, "unsupported MSL load type"),
        }
        if (!self.is_used[iid.index()]) try w.writeAll(")");
        try w.writeAll(";\n");
    }

    fn emitStore(self: *Emitter, w: *std.Io.Writer, indent: []const u8, st: anytype) InternalError!void {
        if (st.flags.is_atomic) return failWhy(self.opts, error.Unsupported, "atomic store not yet supported in MSL");
        if (self.is_shared[st.val.index()]) {
            return failWhy(self.opts, error.Unsupported, "MSL 2.4 forbids storing threadgroup shared pointers");
        }
        const val_ty = self.func.instConst(st.val).ty;
        const is_sh = try self.resolveAddrSpace(st.flags.addr_space, st.ptr);
        const elem_bytes = val_ty.byteSize(self.func.target);
        const is_unaligned = elem_bytes > 1 and st.flags.alignment() < elem_bytes;
        if (is_unaligned and st.flags.is_volatile) {
            return failWhy(self.opts, error.Unsupported, "unaligned volatile store unsupported in MSL");
        }
        if (is_unaligned) {
            const is64 = val_ty == .i64 or val_ty == .ptr;
            const raw_ty = if (is64) "ulong" else "uint";
            const tmp_id = self.next_tmp;
            self.next_tmp += 1;
            if (val_ty == .f32) {
                try w.print("{s}const uint __ua_v{d} = as_type<uint>(v{d});\n", .{ indent, tmp_id, st.val.index() });
            } else {
                try w.print("{s}const {s} __ua_v{d} = v{d};\n", .{ indent, raw_ty, tmp_id, st.val.index() });
            }
            var bi: u32 = 0;
            while (bi < elem_bytes) : (bi += 1) {
                try w.print("{s}*", .{indent});
                try writeTypedPtr(w, st.ptr, @as(i64, st.off) + @as(i64, bi), is_sh, "", "uchar");
                if (bi == 0) {
                    try w.print(" = static_cast<uchar>(__ua_v{d} & 0xffu);\n", .{tmp_id});
                } else {
                    try w.print(" = static_cast<uchar>((__ua_v{d} >> {d}u) & 0xffu);\n", .{ tmp_id, bi * 8 });
                }
            }
            return;
        }
        const qual = if (st.flags.is_volatile) "volatile " else "";
        try w.print("{s}*", .{indent});
        try writeTypedPtr(w, st.ptr, st.off, is_sh, qual, mslMemType(val_ty));
        try w.writeAll(" = ");
        switch (val_ty) {
            .i1 => try w.print("static_cast<uchar>(v{d} ? 1u : 0u);\n", .{st.val.index()}),
            .i8 => try w.print("static_cast<uchar>(v{d} & 0xffu);\n", .{st.val.index()}),
            .i16 => try w.print("static_cast<ushort>(v{d} & 0xffffu);\n", .{st.val.index()}),
            .i32, .i64, .ptr, .f32 => try w.print("v{d};\n", .{st.val.index()}),
            else => return failWhy(self.opts, error.Unsupported, "unsupported MSL store type"),
        }
    }

    fn emitSubgroup(
        self: *Emitter,
        w: *std.Io.Writer,
        indent: []const u8,
        iid: InstId,
        ty: ScalarType,
        op: GpuSubgroupOp,
        src_id: InstId,
    ) InternalError!void {
        // MSL 2.4 SIMD collectives support 8/16/32-bit integers and f32/half (not 64-bit).
        try self.validateSubgroupType(op, ty);
        if (self.is_used[iid.index()]) {
            try self.beginAssign(w, indent, iid, ty);
        } else {
            try w.print("{s}(void)(", .{indent});
        }
        switch (op) {
            .fadd, .iadd => {
                try w.print("simd_sum(v{d})", .{src_id.index()});
                if (ty == .i8 or ty == .i16) try writeMaskSuffix(w, ty);
            },
            .fmin => try w.print("simd_min(v{d})", .{src_id.index()}),
            .fmax => try w.print("simd_max(v{d})", .{src_id.index()}),
            .smax => {
                try w.writeAll("static_cast<uint>(simd_max(");
                try self.writeSignedExpr(w, src_id);
                try w.writeAll("))");
                if (ty == .i8 or ty == .i16) try writeMaskSuffix(w, ty);
            },
            .umax => {
                try w.writeAll("simd_max(");
                try self.writeUnsignedExpr(w, src_id);
                try w.writeAll(")");
                if (ty == .i8 or ty == .i16) try writeMaskSuffix(w, ty);
            },
            .broadcast_first => try w.print("simd_broadcast_first(v{d})", .{src_id.index()}),
            .quad_add, .quad_max => return failWhy(self.opts, error.Unsupported, "quad_add/quad_max are PTX-only"),
        }
        if (!self.is_used[iid.index()]) try w.writeAll(")");
        try w.writeAll(";\n");
    }

    fn emitGpuAtomic(self: *Emitter, w: *std.Io.Writer, indent: []const u8, iid: InstId, ty: ScalarType, at: anytype) InternalError!void {
        if (at.flags.is_wg_uniform) {
            if (at.op != .add or ty != .i32 or self.func.instConst(at.val).ty != .i32) {
                return failWhy(self.opts, error.Unsupported, "workgroup-uniform gpu_atomic only supports .add on .i32");
            }
            const is_sh = try self.resolveAddrSpace(at.flags.addr_space, at.ptr);
            if (is_sh) {
                return failWhy(self.opts, error.Unsupported, "workgroup-uniform gpu_atomic requires global pointer");
            }
            // Leading barrier orders prior device/threadgroup accesses and protects slot reuse.
            try w.print("{s}threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n", .{indent});
            try w.print("{s}if (__zest_lid.x == 0u && __zest_lid.y == 0u && __zest_lid.z == 0u) {{\n", .{indent});
            try w.print("{s}    __zest_wg_atomic_slot = atomic_fetch_add_explicit(", .{indent});
            try writeTypedPtr(w, at.ptr, 0, false, "", "atomic_uint");
            try w.print(", v{d}, memory_order_relaxed);\n", .{at.val.index()});
            try w.print("{s}}}\n", .{indent});
            try w.print("{s}threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n", .{indent});
            if (self.is_used[iid.index()]) {
                try self.beginAssign(w, indent, iid, .i32);
                try w.writeAll("__zest_wg_atomic_slot;\n");
            }
            // Trailing barrier guarantees every thread has read the broadcast value before slot reuse.
            try w.print("{s}threadgroup_barrier(mem_flags::mem_threadgroup);\n", .{indent});
            return;
        }
        // Fail closed on float and 64-bit atomics for MSL 2.4 compatibility.
        if (ty != .i32) {
            return failWhy(self.opts, error.Unsupported, "MSL 2.4 atomics only support i32 (float/i64 atomics rejected)");
        }
        const is_sh = try self.resolveAddrSpace(at.flags.addr_space, at.ptr);
        const fn_name: []const u8 = switch (at.op) {
            .add => "atomic_fetch_add_explicit",
            .min => "atomic_fetch_min_explicit",
            .max => "atomic_fetch_max_explicit",
            .xchg => "atomic_exchange_explicit",
        };
        if (self.is_used[iid.index()]) {
            try self.beginAssign(w, indent, iid, .i32);
        } else {
            try w.print("{s}(void)(", .{indent});
        }
        try w.print("{s}(", .{fn_name});
        try writeTypedPtr(w, at.ptr, 0, is_sh, "", "atomic_uint");
        try w.print(", v{d}, memory_order_relaxed)", .{at.val.index()});
        if (!self.is_used[iid.index()]) try w.writeAll(")");
        try w.writeAll(";\n");
    }

    fn emitAtomicRmw(self: *Emitter, w: *std.Io.Writer, indent: []const u8, iid: InstId, ty: ScalarType, at: anytype) InternalError!void {
        if (ty != .i32) {
            return failWhy(self.opts, error.Unsupported, "MSL 2.4 atomic_rmw only supports i32");
        }
        const is_sh = try self.resolveAddrSpace(at.flags.addr_space, at.ptr);
        const is_signed = at.op == .min_s or at.op == .max_s;
        const fn_name: []const u8 = switch (at.op) {
            .xchg => "atomic_exchange_explicit",
            .add => "atomic_fetch_add_explicit",
            .sub => "atomic_fetch_sub_explicit",
            .bit_and => "atomic_fetch_and_explicit",
            .bit_or => "atomic_fetch_or_explicit",
            .bit_xor => "atomic_fetch_xor_explicit",
            .min_u, .min_s => "atomic_fetch_min_explicit",
            .max_u, .max_s => "atomic_fetch_max_explicit",
            .bit_nand => return failWhy(self.opts, error.Unsupported, "atomic_rmw bit_nand not supported in MSL 2.4"),
        };
        if (self.is_used[iid.index()]) {
            try self.beginAssign(w, indent, iid, .i32);
        } else {
            try w.print("{s}(void)(", .{indent});
        }
        if (is_signed) {
            try w.print("static_cast<uint>({s}(", .{fn_name});
            try writeTypedPtr(w, at.ptr, 0, is_sh, "", "atomic_int");
            try w.print(", static_cast<int>(v{d}), memory_order_relaxed))", .{at.val.index()});
        } else {
            try w.print("{s}(", .{fn_name});
            try writeTypedPtr(w, at.ptr, 0, is_sh, "", "atomic_uint");
            try w.print(", v{d}, memory_order_relaxed)", .{at.val.index()});
        }
        if (!self.is_used[iid.index()]) try w.writeAll(")");
        try w.writeAll(";\n");
    }

    fn emitAtomicCmpXchg(self: *Emitter, w: *std.Io.Writer, indent: []const u8, iid: InstId, ty: ScalarType, at: anytype) InternalError!void {
        if (ty != .i32) {
            return failWhy(self.opts, error.Unsupported, "MSL 2.4 atomic_cmpxchg only supports i32");
        }
        const is_sh = try self.resolveAddrSpace(at.flags.addr_space, at.ptr);
        const tmp_id = self.next_tmp;
        self.next_tmp += 1;
        // Always retry weak CAS on spurious failure while observed value still equals `expected`,
        // avoiding silent lost updates and matching both weak and strong semantics cleanly.
        try w.print("{s}uint __cas_exp{d} = v{d};\n", .{ indent, tmp_id, at.expected.index() });
        try w.print("{s}while (!atomic_compare_exchange_weak_explicit(", .{indent});
        try writeTypedPtr(w, at.ptr, 0, is_sh, "", "atomic_uint");
        try w.print(", &__cas_exp{d}, v{d}, memory_order_relaxed, memory_order_relaxed) && __cas_exp{d} == v{d}) {{}}\n", .{
            tmp_id,
            at.new_val.index(),
            tmp_id,
            at.expected.index(),
        });
        if (self.is_used[iid.index()]) {
            try self.beginAssign(w, indent, iid, .i32);
            try w.print("__cas_exp{d};\n", .{tmp_id});
        }
    }

    fn emitIntBin(
        self: *Emitter,
        w: *std.Io.Writer,
        indent: []const u8,
        iid: InstId,
        op: ir.Opcode,
        ty: ScalarType,
        a_id: InstId,
        b_id: InstId,
    ) InternalError!void {
        if (self.is_used[iid.index()]) {
            try self.beginAssign(w, indent, iid, ty);
        } else {
            try w.print("{s}(void)(", .{indent});
        }
        const a = a_id.index();
        const b = b_id.index();

        if (ty == .i1) {
            switch (op) {
                .bit_and, .mul => try w.print("(v{d} && v{d})", .{ a, b }),
                .bit_or => try w.print("(v{d} || v{d})", .{ a, b }),
                .bit_xor, .add, .sub => try w.print("(v{d} != v{d})", .{ a, b }),
                else => return failWhy(self.opts, error.Unsupported, "unsupported i1 binary op"),
            }
        } else {
            const is64 = ty == .i64;
            const bits: u32 = ty.bitSize(self.func.target);
            const mask_lit = bits - 1;
            const suf: []const u8 = if (is64) "ul" else "u";
            switch (op) {
                .add => try w.print("(v{d} + v{d})", .{ a, b }),
                .sub => try w.print("(v{d} - v{d})", .{ a, b }),
                .mul => try w.print("(v{d} * v{d})", .{ a, b }),
                .bit_and => try w.print("(v{d} & v{d})", .{ a, b }),
                .bit_or => try w.print("(v{d} | v{d})", .{ a, b }),
                .bit_xor => try w.print("(v{d} ^ v{d})", .{ a, b }),
                .shl => try w.print("(v{d} << (static_cast<uint>(v{d}) & {d}u))", .{ a, b, mask_lit }),
                .shr_u => {
                    try w.writeAll("(");
                    try self.writeUnsignedExpr(w, a_id);
                    try w.print(" >> (static_cast<uint>(v{d}) & {d}u))", .{ b, mask_lit });
                },
                .shr_s => {
                    const ut = if (is64) "ulong" else "uint";
                    try w.print("static_cast<{s}>(", .{ut});
                    try self.writeSignedExpr(w, a_id);
                    try w.print(" >> (static_cast<uint>(v{d}) & {d}u))", .{ b, mask_lit });
                },
                .rotl => {
                    try w.print("((v{d} << (static_cast<uint>(v{d}) & {d}u)) | (", .{ a, b, mask_lit });
                    try self.writeUnsignedExpr(w, a_id);
                    try w.print(" >> (({d}u - (static_cast<uint>(v{d}) & {d}u)) & {d}u)))", .{ bits, b, mask_lit, mask_lit });
                },
                .rotr => {
                    try w.writeAll("((");
                    try self.writeUnsignedExpr(w, a_id);
                    try w.print(" >> (static_cast<uint>(v{d}) & {d}u)) | (v{d} << (({d}u - (static_cast<uint>(v{d}) & {d}u)) & {d}u)))", .{ b, mask_lit, a, bits, b, mask_lit, mask_lit });
                },
                .mul_hi_u => {
                    if (ty == .i32) {
                        try w.print("metal::mulhi(v{d}, v{d})", .{ a, b });
                    } else if (ty == .i64) {
                        self.used_helpers.mulhi_u64 = true;
                        try w.print("__zest_mulhi_u64(v{d}, v{d})", .{ a, b });
                    } else {
                        try w.writeAll("((");
                        try self.writeUnsignedExpr(w, a_id);
                        try w.writeAll(" * ");
                        try self.writeUnsignedExpr(w, b_id);
                        try w.print(") >> {d}u)", .{bits});
                    }
                },
                .mul_hi_s => {
                    if (ty == .i32) {
                        try w.print("static_cast<uint>(metal::mulhi(static_cast<int>(v{d}), static_cast<int>(v{d})))", .{ a, b });
                    } else if (ty == .i64) {
                        self.used_helpers.mulhi_u64 = true;
                        self.used_helpers.mulhi_s64 = true;
                        try w.print("__zest_mulhi_s64(v{d}, v{d})", .{ a, b });
                    } else {
                        try w.writeAll("static_cast<uint>((");
                        try self.writeSignedExpr(w, a_id);
                        try w.writeAll(" * ");
                        try self.writeSignedExpr(w, b_id);
                        try w.print(") >> {d}u)", .{bits});
                    }
                },
                .div_u => {
                    try w.writeAll("(");
                    try self.writeUnsignedExpr(w, b_id);
                    try w.print(" != 0{s} ? (", .{suf});
                    try self.writeUnsignedExpr(w, a_id);
                    try w.writeAll(" / ");
                    try self.writeUnsignedExpr(w, b_id);
                    try w.print(") : 0{s})", .{suf});
                },
                .rem_u => {
                    try w.writeAll("(");
                    try self.writeUnsignedExpr(w, b_id);
                    try w.print(" != 0{s} ? (", .{suf});
                    try self.writeUnsignedExpr(w, a_id);
                    try w.writeAll(" % ");
                    try self.writeUnsignedExpr(w, b_id);
                    try w.print(") : 0{s})", .{suf});
                },
                .div_s => {
                    const ut = if (is64) "ulong" else "uint";
                    const min_hex = if (is64) "0x8000000000000000ul" else "0x80000000u";
                    try w.writeAll("(");
                    try self.writeSignedExpr(w, b_id);
                    try w.print(" == 0 ? 0{s} : ((v{d} == {s} && ", .{ suf, a, min_hex });
                    try self.writeSignedExpr(w, b_id);
                    try w.print(" == -1) ? {s} : static_cast<{s}>(", .{ min_hex, ut });
                    try self.writeSignedExpr(w, a_id);
                    try w.writeAll(" / ");
                    try self.writeSignedExpr(w, b_id);
                    try w.print(")))", .{});
                },
                .rem_s => {
                    const ut = if (is64) "ulong" else "uint";
                    const min_hex = if (is64) "0x8000000000000000ul" else "0x80000000u";
                    try w.writeAll("(");
                    try self.writeSignedExpr(w, b_id);
                    try w.print(" == 0 ? 0{s} : ((v{d} == {s} && ", .{ suf, a, min_hex });
                    try self.writeSignedExpr(w, b_id);
                    try w.print(" == -1) ? 0{s} : static_cast<{s}>(", .{ suf, ut });
                    try self.writeSignedExpr(w, a_id);
                    try w.writeAll(" % ");
                    try self.writeSignedExpr(w, b_id);
                    try w.writeAll(")))");
                },
                else => unreachable,
            }
            try writeMaskSuffix(w, ty);
        }

        if (!self.is_used[iid.index()]) try w.writeAll(")");
        try w.writeAll(";\n");
    }

    fn emitIntBitUnary(
        self: *Emitter,
        w: *std.Io.Writer,
        indent: []const u8,
        iid: InstId,
        op: ir.Opcode,
        ty: ScalarType,
        a_id: InstId,
    ) InternalError!void {
        if (ty == .i1) return failWhy(self.opts, error.Unsupported, "bit unary op on i1 unsupported");
        const a = a_id.index();
        const is64 = ty == .i64;
        const bits: u32 = ty.bitSize(self.func.target);

        try self.beginAssign(w, indent, iid, ty);
        switch (op) {
            .clz => {
                if (is64) {
                    try w.print("static_cast<ulong>((v{d} >> 32u) != 0ul ? metal::clz(static_cast<uint>(v{d} >> 32u)) : (32u + metal::clz(static_cast<uint>(v{d}))))", .{ a, a, a });
                } else {
                    try w.writeAll("metal::clz(");
                    try self.writeUnsignedExpr(w, a_id);
                    try w.writeAll(")");
                    if (bits < 32) try w.print(" - {d}u", .{32 - bits});
                }
            },
            .ctz => {
                if (is64) {
                    try w.print("static_cast<ulong>(static_cast<uint>(v{d}) != 0u ? metal::ctz(static_cast<uint>(v{d})) : (32u + metal::ctz(static_cast<uint>(v{d} >> 32u))))", .{ a, a, a });
                } else {
                    if (bits < 32) {
                        try w.writeAll("metal::min(metal::ctz(");
                        try self.writeUnsignedExpr(w, a_id);
                        try w.print("), {d}u)", .{bits});
                    } else {
                        try w.print("metal::ctz(v{d})", .{a});
                    }
                }
            },
            .popcnt => {
                if (is64) {
                    try w.print("static_cast<ulong>(metal::popcount(static_cast<uint>(v{d})) + metal::popcount(static_cast<uint>(v{d} >> 32u)))", .{ a, a });
                } else {
                    try w.writeAll("metal::popcount(");
                    try self.writeUnsignedExpr(w, a_id);
                    try w.writeAll(")");
                }
            },
            .bit_reverse => {
                if (is64) {
                    try w.print("((static_cast<ulong>(metal::reverse_bits(static_cast<uint>(v{d}))) << 32u) | static_cast<ulong>(metal::reverse_bits(static_cast<uint>(v{d} >> 32u))))", .{ a, a });
                } else {
                    try w.print("metal::reverse_bits(v{d})", .{a});
                    if (bits < 32) try w.print(" >> {d}u", .{32 - bits});
                }
            },
            .bswap => switch (ty) {
                .i8 => try w.print("(v{d} & 0xffu)", .{a}),
                .i16 => try w.print("(((v{d} & 0x00ffu) << 8u) | ((v{d} & 0xff00u) >> 8u))", .{ a, a }),
                .i32 => try w.print("(((v{d} & 0x000000ffu) << 24u) | ((v{d} & 0x0000ff00u) << 8u) | ((v{d} & 0x00ff0000u) >> 8u) | ((v{d} & 0xff000000u) >> 24u))", .{ a, a, a, a }),
                .i64 => {
                    self.used_helpers.bswap64 = true;
                    try w.print("__zest_bswap64(v{d})", .{a});
                },
                else => unreachable,
            },
            else => unreachable,
        }
        try w.writeAll(";\n");
    }

    fn emitICmp(self: *Emitter, w: *std.Io.Writer, indent: []const u8, iid: InstId, cond: ICmpCond, a_id: InstId, b_id: InstId) !void {
        if (self.func.instConst(a_id).ty == .ptr and self.is_shared[a_id.index()] != self.is_shared[b_id.index()]) {
            return failWhy(self.opts, error.Unsupported, "MSL 2.4 forbids comparing threadgroup shared pointer with global pointer");
        }
        const is_signed = switch (cond) {
            .slt, .sle, .sgt, .sge => true,
            else => false,
        };
        const op_str: []const u8 = switch (cond) {
            .eq => "==",
            .ne => "!=",
            .slt, .ult => "<",
            .sle, .ule => "<=",
            .sgt, .ugt => ">",
            .sge, .uge => ">=",
        };
        try self.beginAssign(w, indent, iid, .i1);
        try w.writeAll("(");
        if (is_signed) {
            try self.writeSignedExpr(w, a_id);
        } else if (self.func.instConst(a_id).ty == .i1) {
            try w.print("v{d}", .{a_id.index()});
        } else {
            try self.writeUnsignedExpr(w, a_id);
        }
        try w.print(" {s} ", .{op_str});
        if (is_signed) {
            try self.writeSignedExpr(w, b_id);
        } else if (self.func.instConst(b_id).ty == .i1) {
            try w.print("v{d}", .{b_id.index()});
        } else {
            try self.writeUnsignedExpr(w, b_id);
        }
        try w.writeAll(");\n");
    }

    /// Emits all 14 IEEE-754 `FCmpCond` predicates with exact NaN ordering semantics.
    fn emitFCmp(self: *Emitter, w: *std.Io.Writer, indent: []const u8, iid: InstId, cond: FCmpCond, a_id: InstId, b_id: InstId) !void {
        const a = a_id.index();
        const b = b_id.index();
        try self.beginAssign(w, indent, iid, .i1);
        switch (cond) {
            .oeq => try w.print("(v{d} == v{d});\n", .{ a, b }),
            .one => try w.print("((v{d} == v{d}) && (v{d} == v{d}) && (v{d} != v{d}));\n", .{ a, a, b, b, a, b }),
            .olt => try w.print("(v{d} < v{d});\n", .{ a, b }),
            .ole => try w.print("(v{d} <= v{d});\n", .{ a, b }),
            .ogt => try w.print("(v{d} > v{d});\n", .{ a, b }),
            .oge => try w.print("(v{d} >= v{d});\n", .{ a, b }),
            .ord => try w.print("((v{d} == v{d}) && (v{d} == v{d}));\n", .{ a, a, b, b }),
            .ueq => try w.print("((v{d} == v{d}) || (v{d} != v{d}) || (v{d} != v{d}));\n", .{ a, b, a, a, b, b }),
            .une => try w.print("(v{d} != v{d});\n", .{ a, b }),
            .ult => try w.print("(!(v{d} >= v{d}));\n", .{ a, b }),
            .ule => try w.print("(!(v{d} > v{d}));\n", .{ a, b }),
            .ugt => try w.print("(!(v{d} <= v{d}));\n", .{ a, b }),
            .uge => try w.print("(!(v{d} < v{d}));\n", .{ a, b }),
            .uno => try w.print("((v{d} != v{d}) || (v{d} != v{d}));\n", .{ a, a, b, b }),
        }
    }

    fn emitCast(
        self: *Emitter,
        w: *std.Io.Writer,
        indent: []const u8,
        iid: InstId,
        op: ir.Opcode,
        dst_ty: ScalarType,
        src_id: InstId,
    ) InternalError!void {
        const src_ty = self.func.instConst(src_id).ty;
        const src = src_id.index();

        if (op == .ptr_to_int and self.is_shared[src]) {
            return failWhy(self.opts, error.Unsupported, "MSL 2.4 forbids ptr_to_int on threadgroup shared pointers");
        }
        if (op == .float_cast) {
            return failWhy(self.opts, error.Unsupported, "MSL 2.4 does not support f64 float_cast");
        }

        try self.beginAssign(w, indent, iid, dst_ty);
        switch (op) {
            .zext => {
                if (dst_ty == .i64) {
                    try w.writeAll("static_cast<ulong>(");
                    try self.writeUnsignedExpr(w, src_id);
                    try w.writeAll(");\n");
                } else {
                    try self.writeUnsignedExpr(w, src_id);
                    try w.writeAll(";\n");
                }
            },
            .sext => {
                if (dst_ty == .i64) {
                    try w.writeAll("static_cast<ulong>(static_cast<long>(");
                    try self.writeSignedExpr(w, src_id);
                    try w.writeAll("));\n");
                } else {
                    try w.writeAll("static_cast<uint>(");
                    try self.writeSignedExpr(w, src_id);
                    try w.writeAll(")");
                    try writeMaskSuffix(w, dst_ty);
                    try w.writeAll(";\n");
                }
            },
            .trunc => {
                if (dst_ty == .i1) {
                    try w.print("((v{d} & 1u) != 0u);\n", .{src});
                } else {
                    try w.print("static_cast<uint>(v{d})", .{src});
                    try writeMaskSuffix(w, dst_ty);
                    try w.writeAll(";\n");
                }
            },
            .bitcast => {
                const ok = (src_ty == .i32 and dst_ty == .f32) or (src_ty == .f32 and dst_ty == .i32);
                if (!ok) {
                    return failWhy(self.opts, error.Unsupported, "MSL 2.4 bitcast only supports i32<->f32");
                }
                const dst_name = mslLocalType(dst_ty).?;
                try w.print("as_type<{s}>(v{d});\n", .{ dst_name, src });
            },
            .int_to_float_s => {
                if (dst_ty != .f32) return failWhy(self.opts, error.Unsupported, "MSL only supports f32 int_to_float");
                try w.writeAll("static_cast<float>(");
                try self.writeSignedExpr(w, src_id);
                try w.writeAll(");\n");
            },
            .int_to_float_u => {
                if (dst_ty != .f32) return failWhy(self.opts, error.Unsupported, "MSL only supports f32 int_to_float");
                try w.writeAll("static_cast<float>(");
                try self.writeUnsignedExpr(w, src_id);
                try w.writeAll(");\n");
            },
            .f16_to_f32 => {
                if (dst_ty != .f32) return failWhy(self.opts, error.Unsupported, "MSL f16_to_f32 requires f32 destination");
                try w.print("static_cast<float>(as_type<half>(static_cast<ushort>(v{d} & 0xffffu)));\n", .{src});
            },
            .float_to_int_s => {
                if (dst_ty == .i1) return failWhy(self.opts, error.Unsupported, "float_to_int to i1 unsupported");
                if (dst_ty == .i64) {
                    try w.print("static_cast<ulong>(static_cast<long>(v{d}));\n", .{src});
                } else {
                    try w.print("static_cast<uint>(static_cast<int>(v{d}))", .{src});
                    try writeMaskSuffix(w, dst_ty);
                    try w.writeAll(";\n");
                }
            },
            .float_to_int_u => {
                if (dst_ty == .i1) return failWhy(self.opts, error.Unsupported, "float_to_int to i1 unsupported");
                if (dst_ty == .i64) {
                    try w.print("static_cast<ulong>(v{d});\n", .{src});
                } else {
                    try w.print("static_cast<uint>(v{d})", .{src});
                    try writeMaskSuffix(w, dst_ty);
                    try w.writeAll(";\n");
                }
            },
            .ptr_to_int => {
                if (dst_ty == .i64) {
                    try w.print("v{d};\n", .{src});
                } else if (dst_ty == .i1) {
                    try w.print("((v{d} & 1ul) != 0ul);\n", .{src});
                } else {
                    try w.print("static_cast<uint>(v{d})", .{src});
                    try writeMaskSuffix(w, dst_ty);
                    try w.writeAll(";\n");
                }
            },
            .int_to_ptr => {
                if (src_ty == .i64 or src_ty == .ptr) {
                    try w.print("v{d};\n", .{src});
                } else {
                    try w.writeAll("static_cast<ulong>(");
                    try self.writeUnsignedExpr(w, src_id);
                    try w.writeAll(");\n");
                }
            },
            else => unreachable,
        }
    }
};
