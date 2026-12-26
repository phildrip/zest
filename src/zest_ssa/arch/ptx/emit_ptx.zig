//! Pure-Zig, zero-LLVM `ZestSSA -> NVIDIA PTX 7.8 (sm_75+)` compute kernel emitter.
//!
//! Why: Shares the exact same Core Zest (`-fzest`) frontend, `lower_air`, SSA middle-end,
//! `gpu_cfg_norm`, and `gpu_uniformity` analysis as `emit_spv` (Vulkan SPIR-V 1.6) and
//! `emit_amdgcn` (AMD `gfx90c` `.hsaco`), so a single safe `.zest` kernel targets Vulkan,
//! AMD, and NVIDIA Turing/Ampere/Ada/Hopper (`sm_75`+) with zero LLVM and zero CUDA headers.
//!
//! How:
//! 1. Validates target options, entry symbol name, push-constant byte span, and shared
//!    memory layout (`<= 48 KiB` default static `.shared` limit on `sm_75`+).
//! 2. Normalizes structured control flow via `gpu_cfg_norm.normalize` and enforces static
//!    4-point uniformity via `gpu_uniformity.verifyWithPostDom` so divergent workgroup
//!    barriers (`bar.sync 0;`) and divergent warp collectives (`shfl.sync`) are rejected
//!    at compile time.
//! 3. Computes fixed-point `.shared` vs `.global` pointer provenance so generic 64-bit
//!    pointers stay uniform across `ptr_add`/`select`/block params while memory ops select
//!    hardware-direct `ld.shared`/`st.shared`/`atom.shared` (via `cvta.to.shared.u64`) or
//!    `ld.global`/`st.global`/`atom.global`.
//! 4. Assigns every live SSA value in `cfg.rpo` a dense typed virtual register in one of
//!    five PTX classes (`.pred`, `.b32`, `.b64`, `.f32`, `.f64`), reserving scratch registers
//!    lazily from the same counters so emitted `.reg` declarations are exact and tight.
//! 5. Lowers block-parameter edges with cycle-safe parallel copies (breaking swap cycles
//!    via a dedicated per-class temporary register) using inline copies on `jmp`/fallthrough
//!    arms and tiny edge-trampoline blocks for conditional arms carrying arguments.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const gpu_uniformity = @import("../../gpu_uniformity.zig");
const gpu_cfg_norm = @import("../../gpu_cfg_norm.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const GpuBuiltin = ir.GpuBuiltin;
const GpuSubgroupOp = ir.GpuSubgroupOp;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;

/// Errors returned when lowering a `ZestSSA` kernel to NVIDIA PTX 7.8 fails.
pub const EmitError = error{
    Unsupported,
    InvalidPushConstantOffset,
} || gpu_uniformity.UniformityError;

/// Internal error union including `std.Io.Writer.Allocating`'s `WriteFailed` (mapped to `OutOfMemory`).
const InternalError = EmitError || error{WriteFailed};

/// Target ISA and kernel launch metadata governing emitted PTX text.
pub const EmitOptions = struct {
    /// Fixed workgroup/CTA dimensions emitted in `.reqntid x, y, z`.
    workgroup_size: [3]u32,
    /// Size in bytes of the kernel parameter block backing `gpu_push_const` (multiple of 4).
    push_const_size: u32,
    /// Bare UTF-8 kernel entry symbol name (must be a valid PTX identifier).
    entry_name: []const u8 = "main",
    /// Target SM architecture emitted in `.target` (default `sm_75` for Turing+ GPUs).
    target_sm: []const u8 = "sm_75",
    /// PTX ISA version emitted in `.version` (default `7.8`).
    ptx_version: []const u8 = "7.8",
    /// Enables static 4-point uniformity verification before emitting barriers/warp ops.
    check_uniformity: bool = true,
    /// Optional diagnostic output receiving a static reason string on failure.
    why_out: ?*?[]const u8 = null,
};

/// Shared-memory linkage mode emitted for `__zest_smem`.
///
/// `.static` emits kernel-scoped `.shared .align A .b8 __zest_smem[N];` (`<= 48 KiB`, zero
/// launch-time dynamic shared memory required). `.dynamic` emits module-scoped
/// `.extern .shared .align A .b8 __zest_smem[];` (`> 48 KiB` up to `99 KiB` opt-in limit on
/// Ampere/Ada, requiring `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)` at launch).
pub const SharedMemMode = enum(u8) {
    static,
    dynamic,
};

/// Owned PTX module text paired with static virtual register and resource telemetry.
pub const EmitStats = struct {
    /// Owned UTF-8 PTX assembly text.
    ptx: []u8,
    pred_regs: u32,
    b32_regs: u32,
    b64_regs: u32,
    f32_regs: u32,
    f64_regs: u32,
    shared_bytes: u32,
    shared_mode: SharedMemMode,
    blocks: u32,
    has_barrier: bool,
    has_warp_ops: bool,

    /// Releases the owned PTX text buffer.
    pub fn deinit(self: *EmitStats, gpa: Allocator) void {
        gpa.free(self.ptx);
        self.* = undefined;
    }
};

// Default static `.shared` limit (48 KiB) and opt-in dynamic `.extern .shared` limit (99 KiB) on sm_80+/sm_89.
const max_static_shared_bytes: u32 = 49152;
const max_dynamic_shared_bytes: u32 = 101376;
const max_param_bytes: u32 = 4096; // Universal CUDA kernel parameter bank limit on sm_75

/// PTX virtual register classes matching hardware register files.
const RegClass = enum(u3) {
    pred = 0, // .pred %p<N>  (i1)
    b32 = 1, //  .b32  %r<N>  (i8, i16, i32)
    b64 = 2, //  .b64  %rd<N> (i64, ptr)
    f32 = 3, //  .f32  %f<N>  (f32)
    f64 = 4, //  .f64  %fd<N> (f64)
    b16 = 5, //  .b16  %h<N>  (scratch for cvt.f32.f16)

    fn prefix(self: RegClass) []const u8 {
        return switch (self) {
            .pred => "%p",
            .b32 => "%r",
            .b64 => "%rd",
            .f32 => "%f",
            .f64 => "%fd",
            .b16 => "%h",
        };
    }

    fn declName(self: RegClass) []const u8 {
        return switch (self) {
            .pred => ".pred",
            .b32 => ".b32",
            .b64 => ".b64",
            .f32 => ".f32",
            .f64 => ".f64",
            .b16 => ".b16",
        };
    }

    fn movOp(self: RegClass) []const u8 {
        return switch (self) {
            .pred => "mov.pred",
            .b32 => "mov.b32",
            .b64 => "mov.b64",
            .f32 => "mov.f32",
            .f64 => "mov.f64",
            .b16 => "mov.b16",
        };
    }

    fn fromScalar(ty: ScalarType) ?RegClass {
        return switch (ty) {
            .i1 => .pred,
            .i8, .i16, .i32 => .b32,
            .i64, .ptr => .b64,
            .f32 => .f32,
            .f64 => .f64,
            else => null,
        };
    }
};

/// Dense handle for an assigned PTX virtual register.
const VReg = struct {
    class: RegClass,
    idx: u32,

    const none: VReg = .{ .class = .b32, .idx = std.math.maxInt(u32) };

    inline fn isValid(self: VReg) bool {
        return self.idx != std.math.maxInt(u32);
    }
};

/// Precomputed byte offsets inside `__zest_smem` for `func.gpu_shared_slots`.
const SharedLayout = struct {
    slot_offsets: []u32,
    total_bytes: u32,
    max_align: u32 = 16,
    mode: SharedMemMode = .static,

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

/// Validates that `name` is a valid PTX identifier (`[A-Za-z][A-Za-z0-9_$]*` or `[_$][A-Za-z0-9_$]+`).
fn isValidPtxIdent(name: []const u8) bool {
    if (name.len == 0) return false;
    const c0 = name[0];
    if (!std.ascii.isAlphabetic(c0) and c0 != '_' and c0 != '$') return false;
    if (name.len == 1 and (c0 == '_' or c0 == '$')) return false;
    for (name[1..]) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '$') return false;
    }
    return true;
}

/// Compiles `func` into owned PTX 7.8 assembly text targeting `opts.target_sm`.
pub fn emitPtx(gpa: Allocator, func: *const Func, opts: EmitOptions) EmitError![]u8 {
    const stats = try emitPtxWithStats(gpa, func, opts);
    return stats.ptx;
}

/// Compiles `func` into owned PTX 7.8 assembly text plus static register/resource telemetry.
pub fn emitPtxWithStats(gpa: Allocator, func_in: *const Func, opts: EmitOptions) EmitError!EmitStats {
    if (func_in.ret_types.items.len != 0 or func_in.blocks.items.len == 0) {
        return failWhy(opts, error.Unsupported, "kernel must return void with >= 1 block");
    }
    if (!isValidPtxIdent(opts.entry_name)) {
        return failWhy(opts, error.Unsupported, "invalid PTX entry identifier");
    }
    if (opts.workgroup_size[0] == 0 or opts.workgroup_size[1] == 0 or opts.workgroup_size[2] == 0) {
        return failWhy(opts, error.Unsupported, "workgroup_size dimensions must be non-zero");
    }
    const wg_total: u64 = @as(u64, opts.workgroup_size[0]) *
        @as(u64, opts.workgroup_size[1]) *
        @as(u64, opts.workgroup_size[2]);
    if (opts.workgroup_size[0] > 1024 or opts.workgroup_size[1] > 1024 or opts.workgroup_size[2] > 64 or wg_total > 1024) {
        return failWhy(opts, error.Unsupported, "workgroup_size exceeds sm_75 .reqntid limits (1024x1024x64, total <= 1024)");
    }
    if ((opts.push_const_size % 4) != 0 or opts.push_const_size > max_param_bytes) {
        return failWhy(opts, error.InvalidPushConstantOffset, "push_const_size must be 4-byte aligned and <= 4096");
    }
    // Reject non-`sm_*` target strings so `.target` always names a valid SM arch.
    if (!std.mem.startsWith(u8, opts.target_sm, "sm_") or opts.target_sm.len < 5) {
        return failWhy(opts, error.Unsupported, "invalid PTX target_sm");
    }
    for (opts.target_sm[3..]) |c| {
        if (!std.ascii.isDigit(c)) return failWhy(opts, error.Unsupported, "invalid PTX target_sm");
    }
    if (func_in.target.ptr_bits != 64) {
        return failWhy(opts, error.Unsupported, "PTX backend requires 64-bit pointers");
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

    var has_wg_atomic = false;
    for (cfg.rpo) |bb| {
        for (func.blockConst(bb).insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.op == .gpu_atomic and inst.data.gpu_atomic.flags.is_wg_uniform) {
                has_wg_atomic = true;
                break;
            }
        }
        if (has_wg_atomic) break;
    }
    const extra_static_bytes: u32 = if (has_wg_atomic) 4 else 0;

    var shared = try layoutSharedSlots(gpa, func, opts, extra_static_bytes);
    defer shared.deinit(gpa);

    const is_shared = try analyzePtrProvenance(gpa, func, cfg, &shared, opts);
    defer gpa.free(is_shared);

    var em = Emitter.init(gpa, func, cfg, opts, &shared, is_shared);
    defer em.deinit();

    try em.assignValueRegs();
    em.emitAllBlocks() catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        else => |e| return e,
    };

    const ptx_bytes = em.finalizeModule() catch return error.OutOfMemory;
    return .{
        .ptx = ptx_bytes,
        .pred_regs = em.reg_counts[@backingInt(RegClass.pred)],
        .b32_regs = em.reg_counts[@backingInt(RegClass.b32)],
        .b64_regs = em.reg_counts[@backingInt(RegClass.b64)],
        .f32_regs = em.reg_counts[@backingInt(RegClass.f32)],
        .f64_regs = em.reg_counts[@backingInt(RegClass.f64)],
        .shared_bytes = shared.total_bytes + extra_static_bytes,
        .shared_mode = shared.mode,
        .blocks = @intCast(cfg.rpo.len),
        .has_barrier = em.has_barrier,
        .has_warp_ops = em.has_warp_ops,
    };
}

/// Lays out all `func.gpu_shared_slots` sequentially in `__zest_smem`, aligning the base
/// and final byte size to `max(16, largest slot alignment)` and accounting for any
/// emitter-reserved static `.shared` bytes (`extra_static_bytes`, e.g. `__zest_wg_atomic_slot`).
fn layoutSharedSlots(gpa: Allocator, func: *const Func, opts: EmitOptions, extra_static_bytes: u32) EmitError!SharedLayout {
    const n = func.gpu_shared_slots.items.len;
    const offsets = try gpa.alloc(u32, n);
    errdefer gpa.free(offsets);

    if (n == 0) {
        return .{ .slot_offsets = offsets, .total_bytes = 0, .max_align = 16 };
    }

    var cursor: u64 = 0;
    var max_align: u64 = 16;
    for (func.gpu_shared_slots.items, 0..) |slot, i| {
        const elem_bytes: u64 = switch (slot.elem_ty) {
            .i8, .i16, .i32, .i64, .f32, .f64, .ptr => slot.elem_ty.byteSize(func.target),
            else => return failWhy(opts, error.Unsupported, "unsupported shared memory element type"),
        };
        const raw_align: u64 = if (slot.alignment == 0) 4 else slot.alignment;
        if (!std.math.isPowerOfTwo(raw_align)) {
            return failWhy(opts, error.Unsupported, "shared memory alignment must be power of two");
        }
        const eff_align: u64 = @max(@as(u64, 4), @max(raw_align, elem_bytes));
        if (eff_align > max_align) max_align = eff_align;
        const base = std.mem.alignForward(u64, cursor, eff_align);
        const bytes = std.math.mul(u64, slot.len, elem_bytes) catch {
            return failWhy(opts, error.Unsupported, "shared memory size overflow");
        };
        const end = std.math.add(u64, base, bytes) catch {
            return failWhy(opts, error.Unsupported, "shared memory size overflow");
        };
        if (end > max_dynamic_shared_bytes) {
            return failWhy(opts, error.Unsupported, "shared memory exceeds 99 KiB opt-in limit");
        }
        offsets[i] = @intCast(base);
        cursor = end;
    }
    const total = std.mem.alignForward(u64, cursor, max_align);
    const total_with_extra = std.math.add(u64, total, extra_static_bytes) catch {
        return failWhy(opts, error.Unsupported, "shared memory size overflow");
    };
    if (total_with_extra > max_dynamic_shared_bytes) {
        return failWhy(opts, error.Unsupported, "shared memory exceeds 99 KiB opt-in limit");
    }
    return .{
        .slot_offsets = offsets,
        .total_bytes = @intCast(total),
        .max_align = @intCast(max_align),
        .mode = if (total_with_extra > max_static_shared_bytes) .dynamic else .static,
    };
}

/// Computes fixed-point `.shared` vs `.global` pointer provenance for every SSA value.
///
/// Why: PTX generic pointers work for `ptr_add`/`select`/phis, but hardware-direct
/// `ld.shared`/`st.shared`/`atom.shared` require `cvta.to.shared.u64`, which is UB on a
/// global address. Rejecting mixed provenance guarantees every memory op picks one exact
/// state space.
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
                    if (end > max_dynamic_shared_bytes) {
                        return failWhy(opts, error.Unsupported, "gpu_shared_ptr offset exceeds shared limit");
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

/// Stateful PTX 7.8 emitter writing instructions into `body` and edge-split copies into
/// `edges`, then prepending exact `.reg`/`.shared` declarations during `finalizeModule`.
const Emitter = struct {
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    opts: EmitOptions,
    shared: *const SharedLayout,
    is_shared: []const bool,

    val_regs: []VReg,
    /// Four freshly allocated `.f32` destination registers per `.gpu_mma` instruction so
    /// `.gpu_mma_extract` lowers to a zero-move alias and live `c0..c3` inputs are never clobbered.
    mma_out_regs: [][4]VReg = &.{},
    /// Freshly allocated `.b32` destination registers (2 or 4) per `.gpu_ldmatrix` instruction
    /// so `.gpu_ldmatrix_extract` lowers to a zero-move virtual-register alias.
    ldmatrix_out_regs: [][4]VReg = &.{},
    reg_counts: [6]u32 = @splat(0),
    next_edge_id: u32 = 0,
    has_barrier: bool = false,
    has_warp_ops: bool = false,
    has_mma: bool = false,
    has_cp_async: bool = false,
    has_ldmatrix: bool = false,
    has_pack_f16x2: bool = false,
    has_pk_fma_f16: bool = false,
    has_wg_atomic: bool = false,

    body: std.Io.Writer.Allocating,
    edges: std.Io.Writer.Allocating,

    fn init(
        gpa: Allocator,
        func: *const Func,
        cfg: *const Cfg,
        opts: EmitOptions,
        shared: *const SharedLayout,
        is_shared: []const bool,
    ) Emitter {
        return .{
            .gpa = gpa,
            .func = func,
            .cfg = cfg,
            .opts = opts,
            .shared = shared,
            .is_shared = is_shared,
            .val_regs = &.{},
            .body = std.Io.Writer.Allocating.init(gpa),
            .edges = std.Io.Writer.Allocating.init(gpa),
        };
    }

    fn deinit(self: *Emitter) void {
        if (self.val_regs.len > 0) self.gpa.free(self.val_regs);
        if (self.mma_out_regs.len > 0) self.gpa.free(self.mma_out_regs);
        if (self.ldmatrix_out_regs.len > 0) self.gpa.free(self.ldmatrix_out_regs);
        self.body.deinit();
        self.edges.deinit();
    }

    fn allocReg(self: *Emitter, class: RegClass) VReg {
        const idx = self.reg_counts[@backingInt(class)];
        self.reg_counts[@backingInt(class)] = idx + 1;
        return .{ .class = class, .idx = idx };
    }

    fn regOf(self: *const Emitter, id: InstId) VReg {
        const vr = self.val_regs[id.index()];
        assert(vr.isValid());
        return vr;
    }

    fn assignValueRegs(self: *Emitter) EmitError!void {
        const n = self.func.insts.items.len;
        self.val_regs = try self.gpa.alloc(VReg, n);
        @memset(self.val_regs, VReg.none);
        self.mma_out_regs = try self.gpa.alloc([4]VReg, n);
        @memset(self.mma_out_regs, .{ VReg.none, VReg.none, VReg.none, VReg.none });
        self.ldmatrix_out_regs = try self.gpa.alloc([4]VReg, n);
        @memset(self.ldmatrix_out_regs, .{ VReg.none, VReg.none, VReg.none, VReg.none });

        for (self.cfg.rpo) |bb| {
            const blk = self.func.blockConst(bb);
            for (blk.params.items) |pid| {
                const ty = self.func.instConst(pid).ty;
                const rc = RegClass.fromScalar(ty) orelse {
                    return failWhy(self.opts, error.Unsupported, "unsupported block param scalar type for PTX");
                };
                self.val_regs[pid.index()] = self.allocReg(rc);
            }
            for (blk.insts.items) |iid| {
                const inst = self.func.instConst(iid);
                if (inst.op == .gpu_cp_async or inst.op == .gpu_cp_async_ctl) {
                    self.has_cp_async = true;
                }
                if (inst.op.isTerminator() or inst.ty == .void) continue;
                if (inst.op == .gpu_mma) {
                    self.has_mma = true;
                    const range = inst.data.gpu_mma.args;
                    const end = @as(u64, range.start) + @as(u64, range.len);
                    if (end > self.func.extra.items.len or range.len != 10) {
                        return failWhy(self.opts, error.Unsupported, "gpu_mma m16n8k16 requires valid 10-operand ExtraRange");
                    }
                    // Allocate 4 brand-new `.f32` destination registers per MMA so outputs
                    // never clobber live input accumulators (`ptxas` coalesces in SASS).
                    self.mma_out_regs[iid.index()] = .{
                        self.allocReg(.f32),
                        self.allocReg(.f32),
                        self.allocReg(.f32),
                        self.allocReg(.f32),
                    };
                    continue;
                }
                if (inst.op == .gpu_mma_extract) {
                    const ex = inst.data.gpu_mma_extract;
                    if (ex.lane >= 4 or self.func.instConst(ex.mma).op != .gpu_mma) {
                        return failWhy(self.opts, error.Unsupported, "invalid gpu_mma_extract");
                    }
                    const src = self.mma_out_regs[ex.mma.index()][ex.lane];
                    if (!src.isValid()) {
                        return failWhy(self.opts, error.Unsupported, "gpu_mma_extract precedes gpu_mma def");
                    }
                    // Zero-move alias directly onto the MMA output register.
                    self.val_regs[iid.index()] = src;
                    continue;
                }
                if (inst.op == .gpu_ldmatrix) {
                    self.has_ldmatrix = true;
                    if (inst.ty != .i64) {
                        return failWhy(self.opts, error.Unsupported, "gpu_ldmatrix result must be opaque i64 token");
                    }
                    const num_regs = inst.data.gpu_ldmatrix.kind.numRegs();
                    var regs: [4]VReg = .{ VReg.none, VReg.none, VReg.none, VReg.none };
                    for (0..num_regs) |ri| regs[ri] = self.allocReg(.b32);
                    self.ldmatrix_out_regs[iid.index()] = regs;
                    continue;
                }
                if (inst.op == .gpu_ldmatrix_extract) {
                    const ex = inst.data.gpu_ldmatrix_extract;
                    if (inst.ty != .i32 or ex.tok == .none or ex.tok.index() >= n) {
                        return failWhy(self.opts, error.Unsupported, "invalid gpu_ldmatrix_extract");
                    }
                    const tok_inst = self.func.instConst(ex.tok);
                    if (tok_inst.op != .gpu_ldmatrix or ex.lane >= tok_inst.data.gpu_ldmatrix.kind.numRegs()) {
                        return failWhy(self.opts, error.Unsupported, "invalid gpu_ldmatrix_extract");
                    }
                    const src = self.ldmatrix_out_regs[ex.tok.index()][ex.lane];
                    if (!src.isValid()) {
                        return failWhy(self.opts, error.Unsupported, "gpu_ldmatrix_extract precedes gpu_ldmatrix def");
                    }
                    // Zero-move alias directly onto the ldmatrix `.b32` output register.
                    self.val_regs[iid.index()] = src;
                    continue;
                }
                const rc = RegClass.fromScalar(inst.ty) orelse {
                    return failWhy(self.opts, error.Unsupported, "unsupported instruction scalar type for PTX");
                };
                self.val_regs[iid.index()] = self.allocReg(rc);
            }
        }
        // Defense in depth for unverified IR: reject escaping opaque `.gpu_mma` / `.gpu_ldmatrix`
        // tokens before `emitInst` calls `regOf` (which asserts a valid virtual register).
        for (self.cfg.rpo) |bb| {
            const blk = self.func.blockConst(bb);
            for (blk.insts.items) |iid| {
                const inst = self.func.instConst(iid);
                const UseCheck = struct { func: *const Func, opts: EmitOptions, use_op: ir.Opcode };
                var uctx: UseCheck = .{ .func = self.func, .opts = self.opts, .use_op = inst.op };
                try self.func.forEachOperand(inst, &uctx, EmitError, struct {
                    fn cb(c: *UseCheck, op_id: InstId) EmitError!void {
                        if (op_id == .none or op_id.index() >= c.func.insts.items.len) {
                            return failWhy(c.opts, error.Unsupported, "invalid operand ref in PTX emitter");
                        }
                        const op_def = c.func.instConst(op_id).op;
                        if (op_def == .gpu_mma and c.use_op != .gpu_mma_extract) {
                            return failWhy(c.opts, error.Unsupported, "gpu_mma opaque token may only be consumed by gpu_mma_extract");
                        }
                        if (op_def == .gpu_ldmatrix and c.use_op != .gpu_ldmatrix_extract) {
                            return failWhy(c.opts, error.Unsupported, "gpu_ldmatrix opaque token may only be consumed by gpu_ldmatrix_extract");
                        }
                    }
                }.cb);
                if (inst.op.isTerminator()) {
                    const EdgeCheck = struct { func: *const Func, opts: EmitOptions };
                    var ectx: EdgeCheck = .{ .func = self.func, .opts = self.opts };
                    try self.func.forEachSuccEdge(inst, &ectx, EmitError, struct {
                        fn cb(c: *EdgeCheck, _: BlockId, args_r: ExtraRange) EmitError!void {
                            for (c.func.extraInsts(args_r)) |aid| {
                                const arg_op = c.func.instConst(aid).op;
                                if (arg_op == .gpu_mma or arg_op == .gpu_ldmatrix) {
                                    return failWhy(c.opts, error.Unsupported, "opaque GPU token cannot escape across block edges");
                                }
                            }
                        }
                    }.cb);
                }
            }
        }
    }

    fn emitAllBlocks(self: *Emitter) InternalError!void {
        const w = &self.body.writer;
        for (self.cfg.rpo) |bb| {
            try w.print("BB_{d}:\n", .{bb.index()});
            const blk = self.func.blockConst(bb);
            for (blk.insts.items) |iid| {
                try self.emitInst(iid);
            }
        }
    }

    fn finalizeModule(self: *Emitter) (Allocator.Error || error{WriteFailed})![]u8 {
        var out = std.Io.Writer.Allocating.init(self.gpa);
        errdefer out.deinit();
        const w = &out.writer;

        try w.print("// Generated by ZestSSA zero-LLVM PTX backend\n", .{});
        try w.print(".version {s}\n", .{self.opts.ptx_version});
        // Feature-minimum SM floors:
        // - `mma.sync.aligned.m16n8k16`, `cp.async.*`, and `cvt.rn.f16x2.f32`: sm_80+
        // - `atom.acq_rel.sys.global.add.u32` (memory ordering + system scope): sm_70+
        // - `fma.rn.f16x2`: sm_53+
        const req_sm = std.fmt.parseInt(u32, self.opts.target_sm[3..], 10) catch 75;
        const needs_sm80 = self.has_mma or self.has_cp_async or self.has_pack_f16x2;
        const min_sm: u32 = if (needs_sm80) 80 else if (self.has_wg_atomic) 70 else if (self.has_pk_fma_f16) 53 else 0;
        const effective_sm = if (req_sm < min_sm)
            switch (min_sm) {
                80 => "sm_80",
                70 => "sm_70",
                53 => "sm_53",
                else => self.opts.target_sm,
            }
        else
            self.opts.target_sm;
        try w.print(".target {s}\n", .{effective_sm});
        try w.print(".address_size 64\n\n", .{});

        if (self.shared.total_bytes > 0 and self.shared.mode == .dynamic) {
            try w.print(".extern .shared .align {d} .b8 __zest_smem[];\n\n", .{self.shared.max_align});
        }

        try w.print(".visible .entry {s}(\n", .{self.opts.entry_name});
        if (self.opts.push_const_size > 0) {
            try w.print("    .param .align 8 .b8 __zest_pc[{d}]\n", .{self.opts.push_const_size});
        }
        try w.print(")\n", .{});
        try w.print(".reqntid {d}, {d}, {d}\n", .{
            self.opts.workgroup_size[0],
            self.opts.workgroup_size[1],
            self.opts.workgroup_size[2],
        });
        try w.print("{{\n", .{});

        inline for (std.meta.tags(RegClass)) |rc| {
            const cnt = self.reg_counts[@backingInt(rc)];
            if (cnt > 0) {
                try w.print("    .reg {s} {s}<{d}>;\n", .{ rc.declName(), rc.prefix(), cnt });
            }
        }
        if (self.shared.total_bytes > 0 and self.shared.mode == .static) {
            try w.print("    .shared .align {d} .b8 __zest_smem[{d}];\n", .{ self.shared.max_align, self.shared.total_bytes });
        }
        if (self.has_wg_atomic) {
            try w.print("    .shared .align 4 .b32 __zest_wg_atomic_slot;\n", .{});
        }
        try w.print("\n", .{});
        try w.writeAll(self.body.written());
        if (self.edges.written().len > 0) {
            try w.print("\n", .{});
            try w.writeAll(self.edges.written());
        }
        try w.print("}}\n", .{});

        return try out.toOwnedSlice();
    }

    // --- Small formatting helpers ---

    fn writeAddrOff(w: *std.Io.Writer, base: VReg, off: i32) std.Io.Writer.Error!void {
        if (off == 0) {
            try w.print("[{s}{d}]", .{ base.class.prefix(), base.idx });
        } else if (off > 0) {
            try w.print("[{s}{d}+{d}]", .{ base.class.prefix(), base.idx, off });
        } else {
            const wide: i64 = off;
            try w.print("[{s}{d}{d}]", .{ base.class.prefix(), base.idx, wide });
        }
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

    fn maybeMaskNarrow(w: *std.Io.Writer, dst: VReg, ty: ScalarType) !void {
        if (ty == .i8 or ty == .i16) {
            try w.print("    and.b32 {s}{d}, {s}{d}, {d};\n", .{
                dst.class.prefix(), dst.idx, dst.class.prefix(), dst.idx, intMask(ty),
            });
        }
    }

    /// Returns a `.b32` register holding `src` sign-extended to 32 bits when `src_ty` is `i8`/`i16`.
    fn signExtendTo32(self: *Emitter, w: *std.Io.Writer, src: VReg, src_ty: ScalarType) !VReg {
        if (src_ty == .i32) return src;
        if (src_ty == .i1) {
            const tmp = self.allocReg(.b32);
            try w.print("    selp.s32 {s}{d}, -1, 0, {s}{d};\n", .{
                tmp.class.prefix(), tmp.idx, src.class.prefix(), src.idx,
            });
            return tmp;
        }
        const shift: u32 = if (src_ty == .i8) 24 else 16;
        const tmp = self.allocReg(.b32);
        try w.print("    shl.b32 {s}{d}, {s}{d}, {d};\n", .{
            tmp.class.prefix(), tmp.idx, src.class.prefix(), src.idx, shift,
        });
        try w.print("    shr.s32 {s}{d}, {s}{d}, {d};\n", .{
            tmp.class.prefix(), tmp.idx, tmp.class.prefix(), tmp.idx, shift,
        });
        return tmp;
    }

    /// Returns a `.b32` register holding `src` canonically zero-extended to 32 bits.
    fn zeroExtendTo32(self: *Emitter, w: *std.Io.Writer, src: VReg, src_ty: ScalarType) !VReg {
        if (src_ty == .i32) return src;
        if (src_ty == .i1) {
            const tmp = self.allocReg(.b32);
            try w.print("    selp.u32 {s}{d}, 1, 0, {s}{d};\n", .{
                tmp.class.prefix(), tmp.idx, src.class.prefix(), src.idx,
            });
            return tmp;
        }
        const tmp = self.allocReg(.b32);
        try w.print("    and.b32 {s}{d}, {s}{d}, {d};\n", .{
            tmp.class.prefix(), tmp.idx, src.class.prefix(), src.idx, intMask(src_ty),
        });
        return tmp;
    }

    /// Converts a shift count register to `.b32` when shifting 64-bit values (PTX requires `.u32`).
    fn shiftCountU32(self: *Emitter, w: *std.Io.Writer, cnt: VReg, cnt_ty: ScalarType) !VReg {
        if (cnt_ty == .i64 or cnt_ty == .ptr) {
            const tmp = self.allocReg(.b32);
            try w.print("    cvt.u32.u64 {s}{d}, {s}{d};\n", .{
                tmp.class.prefix(), tmp.idx, cnt.class.prefix(), cnt.idx,
            });
            return tmp;
        }
        return self.zeroExtendTo32(w, cnt, cnt_ty);
    }

    fn ptxICmpOp(cond: ICmpCond) struct { op: []const u8, signed: bool } {
        return switch (cond) {
            .eq => .{ .op = "eq", .signed = false },
            .ne => .{ .op = "ne", .signed = false },
            .slt => .{ .op = "lt", .signed = true },
            .sle => .{ .op = "le", .signed = true },
            .sgt => .{ .op = "gt", .signed = true },
            .sge => .{ .op = "ge", .signed = true },
            .ult => .{ .op = "lt", .signed = false },
            .ule => .{ .op = "le", .signed = false },
            .ugt => .{ .op = "gt", .signed = false },
            .uge => .{ .op = "ge", .signed = false },
        };
    }

    /// Maps all 14 ZestSSA `FCmpCond` values to exact PTX `setp` operators.
    fn ptxFCmpOp(cond: FCmpCond) []const u8 {
        return switch (cond) {
            .oeq => "eq",
            .one => "ne",
            .olt => "lt",
            .ole => "le",
            .ogt => "gt",
            .oge => "ge",
            .ord => "num",
            .ueq => "equ",
            .une => "neu",
            .ult => "ltu",
            .ule => "leu",
            .ugt => "gtu",
            .uge => "geu",
            .uno => "nan",
        };
    }

    /// Converts a PTX generic pointer register to a `.shared` state-space address.
    fn toSharedAddr(self: *Emitter, w: *std.Io.Writer, generic_ptr: VReg) !VReg {
        const sh = self.allocReg(.b64);
        try w.print("    cvta.to.shared.u64 {s}{d}, {s}{d};\n", .{
            sh.class.prefix(), sh.idx, generic_ptr.class.prefix(), generic_ptr.idx,
        });
        return sh;
    }

    fn ptxMemType(ty: ScalarType) []const u8 {
        return switch (ty) {
            .i1, .i8 => "u8",
            .i16 => "u16",
            .i32 => "b32",
            .i64, .ptr => "b64",
            .f32 => "f32",
            .f64 => "f64",
            else => unreachable,
        };
    }

    // --- Cycle-safe parallel copy lowering for block-parameter edges ---

    /// Emits simultaneous assignments `dst_params[i] <- src_args[i]` into `w`.
    ///
    /// Groups copies by register class (classes never alias in PTX), drops self-copies,
    /// drains any copy whose destination is not read by another pending copy, and breaks
    /// permutation cycles (e.g., `a, b = b, a`) through a single scratch register.
    fn emitParallelCopies(
        self: *Emitter,
        w: *std.Io.Writer,
        tgt_bb: BlockId,
        args_range: ExtraRange,
    ) !void {
        const params = self.func.blockConst(tgt_bb).params.items;
        const args = self.func.extraInsts(args_range);
        if (params.len == 0) return;
        assert(params.len == args.len);

        const Copy = struct { dst: VReg, src: VReg };
        var pending: std.ArrayListUnmanaged(Copy) = .empty;
        defer pending.deinit(self.gpa);

        inline for (std.meta.tags(RegClass)) |rc| {
            pending.clearRetainingCapacity();
            for (params, args) |pid, aid| {
                const dst = self.regOf(pid);
                if (dst.class != rc) continue;
                const src = self.regOf(aid);
                assert(src.class == rc);
                if (dst.idx == src.idx) continue;
                try pending.append(self.gpa, .{ .dst = dst, .src = src });
            }

            while (pending.items.len > 0) {
                var emitted_idx: ?usize = null;
                for (pending.items, 0..) |c, i| {
                    var dst_is_read = false;
                    for (pending.items, 0..) |other, j| {
                        if (i == j) continue;
                        if (other.src.idx == c.dst.idx) {
                            dst_is_read = true;
                            break;
                        }
                    }
                    if (!dst_is_read) {
                        emitted_idx = i;
                        break;
                    }
                }

                if (emitted_idx) |i| {
                    const c = pending.orderedRemove(i);
                    try w.print("    {s} {s}{d}, {s}{d};\n", .{
                        rc.movOp(),
                        c.dst.class.prefix(),
                        c.dst.idx,
                        c.src.class.prefix(),
                        c.src.idx,
                    });
                } else {
                    // Pure cycle: save pending[0].dst into a fresh scratch register and
                    // rewrite every reader of pending[0].dst to read from that scratch.
                    const save_reg = pending.items[0].dst;
                    const tmp = self.allocReg(rc);
                    try w.print("    {s} {s}{d}, {s}{d};\n", .{
                        rc.movOp(),
                        tmp.class.prefix(),
                        tmp.idx,
                        save_reg.class.prefix(),
                        save_reg.idx,
                    });
                    for (pending.items) |*c| {
                        if (c.src.idx == save_reg.idx) c.src = tmp;
                    }
                }
            }
        }
    }

    /// Creates an edge-trampoline label in `self.edges` that runs parallel copies before
    /// jumping to `tgt_bb`. Used only on conditional branch arms that pass block arguments.
    fn emitEdgeTrampoline(self: *Emitter, tgt_bb: BlockId, args_range: ExtraRange) !u32 {
        const edge_id = self.next_edge_id;
        self.next_edge_id += 1;
        const ew = &self.edges.writer;
        try ew.print("BB_e{d}:\n", .{edge_id});
        try self.emitParallelCopies(ew, tgt_bb, args_range);
        try ew.print("    bra BB_{d};\n", .{tgt_bb.index()});
        return edge_id;
    }

    // --- Instruction lowering ---

    fn emitInst(self: *Emitter, iid: InstId) InternalError!void {
        const inst = self.func.instConst(iid);
        const w = &self.body.writer;
        const dst: VReg = if (!inst.op.isTerminator() and inst.ty != .void and inst.op != .gpu_mma and inst.op != .gpu_ldmatrix)
            self.regOf(iid)
        else
            VReg.none;

        switch (inst.op) {
            .block_param => unreachable,
            .iconst => {
                const imm = inst.data.imm64 & intMask(inst.ty);
                switch (inst.ty) {
                    .i1 => {
                        // PTX forbids two immediate source operands on `setp.*`.
                        const tmp = self.allocReg(.b32);
                        try w.print("    mov.u32 {s}{d}, {d};\n", .{ tmp.class.prefix(), tmp.idx, @intFromBool(imm != 0) });
                        try w.print("    setp.ne.u32 {s}{d}, {s}{d}, 0;\n", .{
                            dst.class.prefix(), dst.idx, tmp.class.prefix(), tmp.idx,
                        });
                    },
                    .i8, .i16, .i32 => try w.print("    mov.u32 {s}{d}, {d};\n", .{
                        dst.class.prefix(), dst.idx, imm,
                    }),
                    .i64 => try w.print("    mov.u64 {s}{d}, {d};\n", .{
                        dst.class.prefix(), dst.idx, imm,
                    }),
                    else => return failWhy(self.opts, error.Unsupported, "unsupported iconst type"),
                }
            },
            .fconst => switch (inst.ty) {
                .f32 => {
                    const bits: u32 = @truncate(inst.data.imm64);
                    try w.print("    mov.f32 {s}{d}, 0f{X:0>8};\n", .{
                        dst.class.prefix(), dst.idx, bits,
                    });
                },
                .f64 => {
                    try w.print("    mov.f64 {s}{d}, 0d{X:0>16};\n", .{
                        dst.class.prefix(), dst.idx, inst.data.imm64,
                    });
                },
                else => return failWhy(self.opts, error.Unsupported, "unsupported fconst type"),
            },
            .undef => switch (dst.class) {
                .pred => {
                    // PTX forbids two immediate source operands on `setp.*`.
                    const tmp = self.allocReg(.b32);
                    try w.print("    mov.u32 {s}{d}, 0;\n", .{ tmp.class.prefix(), tmp.idx });
                    try w.print("    setp.ne.u32 {s}{d}, {s}{d}, 0;\n", .{
                        dst.class.prefix(), dst.idx, tmp.class.prefix(), tmp.idx,
                    });
                },
                .b32 => try w.print("    mov.u32 {s}{d}, 0;\n", .{ dst.class.prefix(), dst.idx }),
                .b64 => try w.print("    mov.u64 {s}{d}, 0;\n", .{ dst.class.prefix(), dst.idx }),
                .f32 => try w.print("    mov.f32 {s}{d}, 0f00000000;\n", .{ dst.class.prefix(), dst.idx }),
                .f64 => try w.print("    mov.f64 {s}{d}, 0d0000000000000000;\n", .{ dst.class.prefix(), dst.idx }),
                .b16 => unreachable,
            },
            .gpu_builtin => try self.emitGpuBuiltin(w, dst, inst.data.gpu_builtin),
            .gpu_push_const => try self.emitPushConst(w, dst, inst.ty, inst.data.gpu_push_const),
            .gpu_shared_ptr => {
                const so = inst.data.slot_off;
                const total_off: u64 = @as(u64, self.shared.slot_offsets[so.slot.index()]) + @as(u64, so.off);
                // PTX forbids `mov.u64 %rd, __zest_smem;` on `.shared` symbols; convert via `cvta.shared.u64`.
                try w.print("    cvta.shared.u64 {s}{d}, __zest_smem;\n", .{ dst.class.prefix(), dst.idx });
                if (total_off > 0) {
                    try w.print("    add.u64 {s}{d}, {s}{d}, {d};\n", .{
                        dst.class.prefix(), dst.idx, dst.class.prefix(), dst.idx, total_off,
                    });
                }
            },
            .gpu_barrier => {
                self.has_barrier = true;
                switch (inst.data.gpu_barrier) {
                    .workgroup => try w.print("    bar.sync 0;\n", .{}),
                    .subgroup => {
                        const wg_total: u64 = @as(u64, self.opts.workgroup_size[0]) *
                            @as(u64, self.opts.workgroup_size[1]) *
                            @as(u64, self.opts.workgroup_size[2]);
                        if ((wg_total % 32) != 0) {
                            return failWhy(self.opts, error.Unsupported, "bar.warp.sync 0xffffffff requires workgroup_size divisible by 32");
                        }
                        try w.print("    bar.warp.sync 0xffffffff;\n", .{});
                    },
                }
            },
            .gpu_subgroup => {
                self.has_warp_ops = true;
                try self.emitSubgroup(w, dst, inst.ty, inst.data.gpu_subgroup.op, inst.data.gpu_subgroup.a);
            },
            .gpu_mma => {
                self.has_warp_ops = true;
                const wg_total: u64 = @as(u64, self.opts.workgroup_size[0]) *
                    @as(u64, self.opts.workgroup_size[1]) *
                    @as(u64, self.opts.workgroup_size[2]);
                if ((wg_total % 32) != 0) {
                    return failWhy(self.opts, error.Unsupported, "mma.sync.aligned.m16n8k16 requires workgroup_size divisible by 32");
                }
                const args = self.func.extraInsts(inst.data.gpu_mma.args);
                if (args.len != 10) {
                    return failWhy(self.opts, error.Unsupported, "gpu_mma m16n8k16 requires 10 operands");
                }
                for (args[0..6]) |aid| {
                    if (self.regOf(aid).class != .b32) {
                        return failWhy(self.opts, error.Unsupported, "gpu_mma m16n8k16 matrix operands must be .b32");
                    }
                }
                for (args[6..10]) |cid| {
                    if (self.regOf(cid).class != .f32) {
                        return failWhy(self.opts, error.Unsupported, "gpu_mma m16n8k16 accumulator operands must be .f32");
                    }
                }
                const d = self.mma_out_regs[iid.index()];
                const a0 = self.regOf(args[0]);
                const a1 = self.regOf(args[1]);
                const a2 = self.regOf(args[2]);
                const a3 = self.regOf(args[3]);
                const b0 = self.regOf(args[4]);
                const b1 = self.regOf(args[5]);
                const c0 = self.regOf(args[6]);
                const c1 = self.regOf(args[7]);
                const c2 = self.regOf(args[8]);
                const c3 = self.regOf(args[9]);
                try w.print(
                    "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{{s}{d}, {s}{d}, {s}{d}, {s}{d}}}, {{{s}{d}, {s}{d}, {s}{d}, {s}{d}}}, {{{s}{d}, {s}{d}}}, {{{s}{d}, {s}{d}, {s}{d}, {s}{d}}};\n",
                    .{
                        d[0].class.prefix(), d[0].idx,
                        d[1].class.prefix(), d[1].idx,
                        d[2].class.prefix(), d[2].idx,
                        d[3].class.prefix(), d[3].idx,
                        a0.class.prefix(),   a0.idx,
                        a1.class.prefix(),   a1.idx,
                        a2.class.prefix(),   a2.idx,
                        a3.class.prefix(),   a3.idx,
                        b0.class.prefix(),   b0.idx,
                        b1.class.prefix(),   b1.idx,
                        c0.class.prefix(),   c0.idx,
                        c1.class.prefix(),   c1.idx,
                        c2.class.prefix(),   c2.idx,
                        c3.class.prefix(),   c3.idx,
                    },
                );
            },
            .gpu_mma_extract => {},
            .gpu_cp_async => {
                const cp = inst.data.gpu_cp_async;
                if (!self.is_shared[cp.dst_shared.index()]) {
                    return failWhy(self.opts, error.Unsupported, "gpu_cp_async destination must have .shared provenance");
                }
                if (self.is_shared[cp.src_global.index()]) {
                    return failWhy(self.opts, error.Unsupported, "gpu_cp_async source must have .global provenance");
                }
                const dst_gen = self.regOf(cp.dst_shared);
                const src_gl = self.regOf(cp.src_global);
                if (dst_gen.class != .b64 or src_gl.class != .b64) {
                    return failWhy(self.opts, error.Unsupported, "gpu_cp_async pointers must be .b64");
                }
                const dst_sh = try self.toSharedAddr(w, dst_gen);
                switch (cp.mode) {
                    .cg_16_l2_128b => try w.print("    cp.async.cg.shared.global.L2::128B [{s}{d}], [{s}{d}], 16;\n", .{
                        dst_sh.class.prefix(), dst_sh.idx, src_gl.class.prefix(), src_gl.idx,
                    }),
                }
            },
            .gpu_cp_async_ctl => {
                const ctl = inst.data.gpu_cp_async_ctl;
                switch (ctl.op) {
                    .commit_group => {
                        if (ctl.count != 0) {
                            return failWhy(self.opts, error.Unsupported, "cp.async.commit_group requires count == 0");
                        }
                        try w.print("    cp.async.commit_group;\n", .{});
                    },
                    .wait_group => try w.print("    cp.async.wait_group {d};\n", .{ctl.count}),
                }
            },
            .gpu_ldmatrix => {
                self.has_warp_ops = true;
                const wg_total: u64 = @as(u64, self.opts.workgroup_size[0]) *
                    @as(u64, self.opts.workgroup_size[1]) *
                    @as(u64, self.opts.workgroup_size[2]);
                if ((wg_total % 32) != 0) {
                    return failWhy(self.opts, error.Unsupported, "ldmatrix.sync.aligned requires workgroup_size divisible by 32");
                }
                const lm = inst.data.gpu_ldmatrix;
                if (!self.is_shared[lm.ptr.index()]) {
                    return failWhy(self.opts, error.Unsupported, "gpu_ldmatrix pointer must have .shared provenance");
                }
                const ptr_gen = self.regOf(lm.ptr);
                if (ptr_gen.class != .b64) {
                    return failWhy(self.opts, error.Unsupported, "gpu_ldmatrix pointer must be .b64");
                }
                const sh_addr = try self.toSharedAddr(w, ptr_gen);
                const d = self.ldmatrix_out_regs[iid.index()];
                switch (lm.kind) {
                    .m8n8_x4 => try w.print(
                        "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{s}{d}, {s}{d}, {s}{d}, {s}{d}}}, [{s}{d}];\n",
                        .{
                            d[0].class.prefix(),    d[0].idx,
                            d[1].class.prefix(),    d[1].idx,
                            d[2].class.prefix(),    d[2].idx,
                            d[3].class.prefix(),    d[3].idx,
                            sh_addr.class.prefix(), sh_addr.idx,
                        },
                    ),
                    .m8n8_x4_trans => try w.print(
                        "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{s}{d}, {s}{d}, {s}{d}, {s}{d}}}, [{s}{d}];\n",
                        .{
                            d[0].class.prefix(),    d[0].idx,
                            d[1].class.prefix(),    d[1].idx,
                            d[2].class.prefix(),    d[2].idx,
                            d[3].class.prefix(),    d[3].idx,
                            sh_addr.class.prefix(), sh_addr.idx,
                        },
                    ),
                    .m8n8_x2 => try w.print(
                        "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{s}{d}, {s}{d}}}, [{s}{d}];\n",
                        .{
                            d[0].class.prefix(),    d[0].idx,
                            d[1].class.prefix(),    d[1].idx,
                            sh_addr.class.prefix(), sh_addr.idx,
                        },
                    ),
                    .m8n8_x2_trans => try w.print(
                        "    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{{s}{d}, {s}{d}}}, [{s}{d}];\n",
                        .{
                            d[0].class.prefix(),    d[0].idx,
                            d[1].class.prefix(),    d[1].idx,
                            sh_addr.class.prefix(), sh_addr.idx,
                        },
                    ),
                }
            },
            .gpu_ldmatrix_extract => {},
            .gpu_atomic => try self.emitGpuAtomic(w, dst, inst.ty, inst.data.gpu_atomic),
            .ptr_add => {
                const base = self.regOf(inst.data.bin.a);
                const off = self.regOf(inst.data.bin.b);
                const off_ty = self.func.instConst(inst.data.bin.b).ty;
                const off64 = if (off_ty == .i64 or off_ty == .ptr) off else blk: {
                    const tmp = self.allocReg(.b64);
                    try w.print("    cvt.s64.s32 {s}{d}, {s}{d};\n", .{
                        tmp.class.prefix(), tmp.idx, off.class.prefix(), off.idx,
                    });
                    break :blk tmp;
                };
                try w.print("    add.u64 {s}{d}, {s}{d}, {s}{d};\n", .{
                    dst.class.prefix(), dst.idx, base.class.prefix(), base.idx, off64.class.prefix(), off64.idx,
                });
            },
            .load => try self.emitLoad(w, dst, inst.ty, inst.data.load),
            .store => try self.emitStore(w, inst.data.store),
            .add, .sub, .mul, .mul_hi_u, .mul_hi_s, .div_u, .div_s, .rem_u, .rem_s, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s, .rotl, .rotr => {
                try self.emitIntBin(w, dst, inst.op, inst.ty, inst.data.bin.a, inst.data.bin.b);
            },
            .neg => {
                const a = self.regOf(inst.data.un.a);
                switch (inst.ty) {
                    .i1 => try w.print("    mov.pred {s}{d}, {s}{d};\n", .{
                        dst.class.prefix(), dst.idx, a.class.prefix(), a.idx,
                    }),
                    .i8, .i16, .i32 => {
                        try w.print("    neg.s32 {s}{d}, {s}{d};\n", .{
                            dst.class.prefix(), dst.idx, a.class.prefix(), a.idx,
                        });
                        try maybeMaskNarrow(w, dst, inst.ty);
                    },
                    .i64 => try w.print("    neg.s64 {s}{d}, {s}{d};\n", .{
                        dst.class.prefix(), dst.idx, a.class.prefix(), a.idx,
                    }),
                    else => return failWhy(self.opts, error.Unsupported, "unsupported neg type"),
                }
            },
            .bit_not => {
                const a = self.regOf(inst.data.un.a);
                switch (inst.ty) {
                    .i1 => try w.print("    not.pred {s}{d}, {s}{d};\n", .{
                        dst.class.prefix(), dst.idx, a.class.prefix(), a.idx,
                    }),
                    .i8, .i16, .i32 => {
                        try w.print("    not.b32 {s}{d}, {s}{d};\n", .{
                            dst.class.prefix(), dst.idx, a.class.prefix(), a.idx,
                        });
                        try maybeMaskNarrow(w, dst, inst.ty);
                    },
                    .i64 => try w.print("    not.b64 {s}{d}, {s}{d};\n", .{
                        dst.class.prefix(), dst.idx, a.class.prefix(), a.idx,
                    }),
                    else => return failWhy(self.opts, error.Unsupported, "unsupported bit_not type"),
                }
            },
            .clz, .ctz, .popcnt, .bswap, .bit_reverse => {
                try self.emitIntBitUnary(w, dst, inst.op, inst.ty, inst.data.un.a);
            },
            .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax => {
                const a = self.regOf(inst.data.bin.a);
                const b = self.regOf(inst.data.bin.b);
                const fty = if (inst.ty == .f64) "f64" else "f32";
                const op_name: []const u8 = switch (inst.op) {
                    .fadd => "add",
                    .fsub => "sub",
                    .fmul => "mul",
                    .fdiv => "div.rn",
                    .fmin => "min",
                    .fmax => "max",
                    else => unreachable,
                };
                try w.print("    {s}.{s} {s}{d}, {s}{d}, {s}{d};\n", .{
                    op_name, fty, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx, b.class.prefix(), b.idx,
                });
            },
            .fma => {
                const a = self.regOf(inst.data.fma.a);
                const b = self.regOf(inst.data.fma.b);
                const c = self.regOf(inst.data.fma.c);
                const fty = if (inst.ty == .f64) "f64" else "f32";
                try w.print("    fma.rn.{s} {s}{d}, {s}{d}, {s}{d}, {s}{d};\n", .{
                    fty,
                    dst.class.prefix(),
                    dst.idx,
                    a.class.prefix(),
                    a.idx,
                    b.class.prefix(),
                    b.idx,
                    c.class.prefix(),
                    c.idx,
                });
            },
            .gpu_pk_fma_f16 => {
                if (inst.ty != .i32 or
                    self.func.instConst(inst.data.fma.a).ty != .i32 or
                    self.func.instConst(inst.data.fma.b).ty != .i32 or
                    self.func.instConst(inst.data.fma.c).ty != .i32)
                {
                    return failWhy(self.opts, error.Unsupported, "gpu_pk_fma_f16 requires (i32, i32, i32) -> i32");
                }
                const a = self.regOf(inst.data.fma.a);
                const b = self.regOf(inst.data.fma.b);
                const c = self.regOf(inst.data.fma.c);
                self.has_pk_fma_f16 = true;
                try w.print("    fma.rn.f16x2 {s}{d}, {s}{d}, {s}{d}, {s}{d};\n", .{
                    dst.class.prefix(),
                    dst.idx,
                    a.class.prefix(),
                    a.idx,
                    b.class.prefix(),
                    b.idx,
                    c.class.prefix(),
                    c.idx,
                });
            },
            .fneg, .fabs, .fsqrt, .ffloor, .fceil, .ftrunc, .fround_even => {
                const a = self.regOf(inst.data.un.a);
                const fty = if (inst.ty == .f64) "f64" else "f32";
                switch (inst.op) {
                    .fneg => try w.print("    neg.{s} {s}{d}, {s}{d};\n", .{ fty, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx }),
                    .fabs => try w.print("    abs.{s} {s}{d}, {s}{d};\n", .{ fty, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx }),
                    .fsqrt => try w.print("    sqrt.rn.{s} {s}{d}, {s}{d};\n", .{ fty, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx }),
                    .ffloor => try w.print("    cvt.rmi.{s}.{s} {s}{d}, {s}{d};\n", .{ fty, fty, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx }),
                    .fceil => try w.print("    cvt.rpi.{s}.{s} {s}{d}, {s}{d};\n", .{ fty, fty, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx }),
                    .ftrunc => try w.print("    cvt.rzi.{s}.{s} {s}{d}, {s}{d};\n", .{ fty, fty, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx }),
                    .fround_even => try w.print("    cvt.rni.{s}.{s} {s}{d}, {s}{d};\n", .{ fty, fty, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx }),
                    else => unreachable,
                }
            },
            .fround => {
                // Round half away from zero: copysign(floor(abs(x) + 0.5), x).
                // Note PTX operand order: `copysign d, a, b` takes sign from `a` and magnitude from `b`.
                const a = self.regOf(inst.data.un.a);
                const fty = if (inst.ty == .f64) "f64" else "f32";
                const half = if (inst.ty == .f64) "0d3FE0000000000000" else "0f3F000000";
                const t0 = self.allocReg(dst.class);
                const t1 = self.allocReg(dst.class);
                try w.print("    abs.{s} {s}{d}, {s}{d};\n", .{ fty, t0.class.prefix(), t0.idx, a.class.prefix(), a.idx });
                try w.print("    add.{s} {s}{d}, {s}{d}, {s};\n", .{ fty, t0.class.prefix(), t0.idx, t0.class.prefix(), t0.idx, half });
                try w.print("    cvt.rmi.{s}.{s} {s}{d}, {s}{d};\n", .{ fty, fty, t1.class.prefix(), t1.idx, t0.class.prefix(), t0.idx });
                try w.print("    copysign.{s} {s}{d}, {s}{d}, {s}{d};\n", .{ fty, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx, t1.class.prefix(), t1.idx });
            },
            .fexp => {
                if (inst.ty != .f32) {
                    return failWhy(self.opts, error.Unsupported, "PTX ex2.approx only supports f32 on sm_75");
                }
                const a = self.regOf(inst.data.un.a);
                const scaled = self.allocReg(.f32);
                // e^x = 2^(x * log2(e)), exact IEEE-754 f32 log2(e) = 0x3FB8AA3B.
                try w.print("    mul.f32 {s}{d}, {s}{d}, 0f3FB8AA3B;\n", .{
                    scaled.class.prefix(), scaled.idx, a.class.prefix(), a.idx,
                });
                try w.print("    ex2.approx.f32 {s}{d}, {s}{d};\n", .{
                    dst.class.prefix(), dst.idx, scaled.class.prefix(), scaled.idx,
                });
            },
            .icmp => try self.emitICmp(w, dst, inst.data.icmp.cond, inst.data.icmp.a, inst.data.icmp.b),
            .fcmp => {
                const fc = inst.data.fcmp;
                const a = self.regOf(fc.a);
                const b = self.regOf(fc.b);
                const fty = if (self.func.instConst(fc.a).ty == .f64) "f64" else "f32";
                try w.print("    setp.{s}.{s} {s}{d}, {s}{d}, {s}{d};\n", .{
                    ptxFCmpOp(fc.cond), fty, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx, b.class.prefix(), b.idx,
                });
            },
            .select => {
                const sel = inst.data.select;
                const c = self.regOf(sel.cond);
                const t = self.regOf(sel.t);
                const f = self.regOf(sel.f);
                if (dst.class == .pred) {
                    // PTX has no `selp.pred` and forbids `!%p` on `and.pred` operands; synthesize with `not.pred`.
                    const not_c = self.allocReg(.pred);
                    const t0 = self.allocReg(.pred);
                    const t1 = self.allocReg(.pred);
                    try w.print("    and.pred {s}{d}, {s}{d}, {s}{d};\n", .{
                        t0.class.prefix(), t0.idx, c.class.prefix(), c.idx, t.class.prefix(), t.idx,
                    });
                    try w.print("    not.pred {s}{d}, {s}{d};\n", .{
                        not_c.class.prefix(), not_c.idx, c.class.prefix(), c.idx,
                    });
                    try w.print("    and.pred {s}{d}, {s}{d}, {s}{d};\n", .{
                        t1.class.prefix(), t1.idx, not_c.class.prefix(), not_c.idx, f.class.prefix(), f.idx,
                    });
                    try w.print("    or.pred {s}{d}, {s}{d}, {s}{d};\n", .{
                        dst.class.prefix(), dst.idx, t0.class.prefix(), t0.idx, t1.class.prefix(), t1.idx,
                    });
                } else {
                    const sty = switch (dst.class) {
                        .b32 => "b32",
                        .b64 => "b64",
                        .f32 => "f32",
                        .f64 => "f64",
                        .pred, .b16 => unreachable,
                    };
                    try w.print("    selp.{s} {s}{d}, {s}{d}, {s}{d}, {s}{d};\n", .{
                        sty,
                        dst.class.prefix(),
                        dst.idx,
                        t.class.prefix(),
                        t.idx,
                        f.class.prefix(),
                        f.idx,
                        c.class.prefix(),
                        c.idx,
                    });
                }
            },
            .zext, .sext, .trunc, .bitcast, .int_to_float_s, .int_to_float_u, .f16_to_f32, .float_to_int_s, .float_to_int_u, .float_cast, .ptr_to_int, .int_to_ptr => {
                try self.emitCast(w, dst, inst.op, inst.ty, inst.data.un.a);
            },
            .gpu_pack_f16x2 => {
                self.has_pack_f16x2 = true;
                if (inst.ty != .i32 or
                    self.func.instConst(inst.data.bin.a).ty != .f32 or
                    self.func.instConst(inst.data.bin.b).ty != .f32)
                {
                    return failWhy(self.opts, error.Unsupported, "gpu_pack_f16x2 requires (f32, f32) -> i32");
                }
                const r_lo = self.regOf(inst.data.bin.a);
                const r_hi = self.regOf(inst.data.bin.b);
                // PTX ISA: `cvt.rn.f16x2.f32 d, a, b` places `a` in high 16 bits and `b` in low 16 bits.
                try w.print("    cvt.rn.f16x2.f32 {s}{d}, {s}{d}, {s}{d};\n", .{
                    dst.class.prefix(),
                    dst.idx,
                    r_hi.class.prefix(),
                    r_hi.idx,
                    r_lo.class.prefix(),
                    r_lo.idx,
                });
            },
            .jmp => {
                const target = inst.data.jmp.target;
                try self.emitParallelCopies(w, target, inst.data.jmp.args);
                try w.print("    bra BB_{d};\n", .{target.index()});
            },
            .br_if => {
                const br = self.func.getBrIf(inst.data.br_if.payload);
                const cond = self.regOf(inst.data.br_if.cond);
                const then_args = self.func.extraInsts(br.then_args);
                if (then_args.len == 0) {
                    try w.print("    @{s}{d} bra BB_{d};\n", .{ cond.class.prefix(), cond.idx, br.then_bb.index() });
                } else {
                    const edge_id = try self.emitEdgeTrampoline(br.then_bb, br.then_args);
                    try w.print("    @{s}{d} bra BB_e{d};\n", .{ cond.class.prefix(), cond.idx, edge_id });
                }
                try self.emitParallelCopies(w, br.else_bb, br.else_args);
                try w.print("    bra BB_{d};\n", .{br.else_bb.index()});
            },
            .br_table => {
                const bt_val = self.regOf(inst.data.br_table.val);
                const bt_ty = self.func.instConst(inst.data.br_table.val).ty;
                const bt_info = self.func.getBrTable(inst.data.br_table.payload);
                const cmp_ty: []const u8 = if (bt_ty == .i64) "u64" else "u32";
                const cmp_reg = if (bt_ty == .i64 or bt_ty == .i32) bt_val else try self.zeroExtendTo32(w, bt_val, bt_ty);

                var ci: u32 = 0;
                while (ci < bt_info.case_count) : (ci += 1) {
                    const sc = bt_info.caseAt(self.func, ci);
                    const p_hit = self.allocReg(.pred);
                    if (sc.lo == sc.hi) {
                        try w.print("    setp.eq.{s} {s}{d}, {s}{d}, {d};\n", .{
                            cmp_ty, p_hit.class.prefix(), p_hit.idx, cmp_reg.class.prefix(), cmp_reg.idx, sc.lo,
                        });
                    } else {
                        const p_lo = self.allocReg(.pred);
                        const p_hi = self.allocReg(.pred);
                        try w.print("    setp.ge.{s} {s}{d}, {s}{d}, {d};\n", .{
                            cmp_ty, p_lo.class.prefix(), p_lo.idx, cmp_reg.class.prefix(), cmp_reg.idx, sc.lo,
                        });
                        try w.print("    setp.le.{s} {s}{d}, {s}{d}, {d};\n", .{
                            cmp_ty, p_hi.class.prefix(), p_hi.idx, cmp_reg.class.prefix(), cmp_reg.idx, sc.hi,
                        });
                        try w.print("    and.pred {s}{d}, {s}{d}, {s}{d};\n", .{
                            p_hit.class.prefix(), p_hit.idx, p_lo.class.prefix(), p_lo.idx, p_hi.class.prefix(), p_hi.idx,
                        });
                    }
                    const sc_args = self.func.extraInsts(sc.args);
                    if (sc_args.len == 0) {
                        try w.print("    @{s}{d} bra BB_{d};\n", .{ p_hit.class.prefix(), p_hit.idx, sc.target.index() });
                    } else {
                        const edge_id = try self.emitEdgeTrampoline(sc.target, sc.args);
                        try w.print("    @{s}{d} bra BB_e{d};\n", .{ p_hit.class.prefix(), p_hit.idx, edge_id });
                    }
                }
                try self.emitParallelCopies(w, bt_info.default_bb, bt_info.default_args);
                try w.print("    bra BB_{d};\n", .{bt_info.default_bb.index()});
            },
            .ret => try w.print("    ret;\n", .{}),
            .trap, .unreach => try w.print("    trap;\n", .{}),
            else => return failWhy(self.opts, error.Unsupported, "unsupported opcode for PTX backend"),
        }
    }

    fn emitGpuBuiltin(self: *Emitter, w: *std.Io.Writer, dst: VReg, b: GpuBuiltin) !void {
        switch (b) {
            .local_id_x => try w.print("    mov.u32 {s}{d}, %tid.x;\n", .{ dst.class.prefix(), dst.idx }),
            .local_id_y => try w.print("    mov.u32 {s}{d}, %tid.y;\n", .{ dst.class.prefix(), dst.idx }),
            .local_id_z => try w.print("    mov.u32 {s}{d}, %tid.z;\n", .{ dst.class.prefix(), dst.idx }),
            .workgroup_size_x => try w.print("    mov.u32 {s}{d}, %ntid.x;\n", .{ dst.class.prefix(), dst.idx }),
            .workgroup_size_y => try w.print("    mov.u32 {s}{d}, %ntid.y;\n", .{ dst.class.prefix(), dst.idx }),
            .workgroup_size_z => try w.print("    mov.u32 {s}{d}, %ntid.z;\n", .{ dst.class.prefix(), dst.idx }),
            .group_id_x => try w.print("    mov.u32 {s}{d}, %ctaid.x;\n", .{ dst.class.prefix(), dst.idx }),
            .group_id_y => try w.print("    mov.u32 {s}{d}, %ctaid.y;\n", .{ dst.class.prefix(), dst.idx }),
            .group_id_z => try w.print("    mov.u32 {s}{d}, %ctaid.z;\n", .{ dst.class.prefix(), dst.idx }),
            .num_workgroups_x => try w.print("    mov.u32 {s}{d}, %nctaid.x;\n", .{ dst.class.prefix(), dst.idx }),
            .num_workgroups_y => try w.print("    mov.u32 {s}{d}, %nctaid.y;\n", .{ dst.class.prefix(), dst.idx }),
            .num_workgroups_z => try w.print("    mov.u32 {s}{d}, %nctaid.z;\n", .{ dst.class.prefix(), dst.idx }),
            .global_id_x, .global_id_y, .global_id_z => {
                const axis: u8 = switch (b) {
                    .global_id_x => 'x',
                    .global_id_y => 'y',
                    .global_id_z => 'z',
                    else => unreachable,
                };
                // Move special registers into GPRs before arithmetic (`ptxas` forbids direct special-reg ops).
                const r_cta = self.allocReg(.b32);
                const r_ntid = self.allocReg(.b32);
                const r_tid = self.allocReg(.b32);
                try w.print("    mov.u32 {s}{d}, %ctaid.{c};\n", .{ r_cta.class.prefix(), r_cta.idx, axis });
                try w.print("    mov.u32 {s}{d}, %ntid.{c};\n", .{ r_ntid.class.prefix(), r_ntid.idx, axis });
                try w.print("    mov.u32 {s}{d}, %tid.{c};\n", .{ r_tid.class.prefix(), r_tid.idx, axis });
                try w.print("    mad.lo.u32 {s}{d}, {s}{d}, {s}{d}, {s}{d};\n", .{
                    dst.class.prefix(),
                    dst.idx,
                    r_cta.class.prefix(),
                    r_cta.idx,
                    r_ntid.class.prefix(),
                    r_ntid.idx,
                    r_tid.class.prefix(),
                    r_tid.idx,
                });
            },
            .subgroup_lane_id => try w.print("    mov.u32 {s}{d}, %laneid;\n", .{ dst.class.prefix(), dst.idx }),
            .subgroup_size => try w.print("    mov.u32 {s}{d}, 32;\n", .{ dst.class.prefix(), dst.idx }),
            .subgroup_id => {
                const r_tx = self.allocReg(.b32);
                try w.print("    mov.u32 {s}{d}, %tid.x;\n", .{ r_tx.class.prefix(), r_tx.idx });
                if (self.opts.workgroup_size[1] == 1 and self.opts.workgroup_size[2] == 1) {
                    try w.print("    shr.u32 {s}{d}, {s}{d}, 5;\n", .{
                        dst.class.prefix(), dst.idx, r_tx.class.prefix(), r_tx.idx,
                    });
                } else {
                    const r_ty = self.allocReg(.b32);
                    const r_tz = self.allocReg(.b32);
                    const r_nx = self.allocReg(.b32);
                    const r_ny = self.allocReg(.b32);
                    const r_lin = self.allocReg(.b32);
                    try w.print("    mov.u32 {s}{d}, %tid.y;\n", .{ r_ty.class.prefix(), r_ty.idx });
                    try w.print("    mov.u32 {s}{d}, %tid.z;\n", .{ r_tz.class.prefix(), r_tz.idx });
                    try w.print("    mov.u32 {s}{d}, %ntid.x;\n", .{ r_nx.class.prefix(), r_nx.idx });
                    try w.print("    mov.u32 {s}{d}, %ntid.y;\n", .{ r_ny.class.prefix(), r_ny.idx });
                    try w.print("    mad.lo.u32 {s}{d}, {s}{d}, {s}{d}, {s}{d};\n", .{
                        r_lin.class.prefix(), r_lin.idx, r_tz.class.prefix(), r_tz.idx, r_ny.class.prefix(), r_ny.idx, r_ty.class.prefix(), r_ty.idx,
                    });
                    try w.print("    mad.lo.u32 {s}{d}, {s}{d}, {s}{d}, {s}{d};\n", .{
                        r_lin.class.prefix(), r_lin.idx, r_lin.class.prefix(), r_lin.idx, r_nx.class.prefix(), r_nx.idx, r_tx.class.prefix(), r_tx.idx,
                    });
                    try w.print("    shr.u32 {s}{d}, {s}{d}, 5;\n", .{
                        dst.class.prefix(), dst.idx, r_lin.class.prefix(), r_lin.idx,
                    });
                }
            },
            .num_subgroups => {
                const total: u64 = @as(u64, self.opts.workgroup_size[0]) *
                    @as(u64, self.opts.workgroup_size[1]) *
                    @as(u64, self.opts.workgroup_size[2]);
                const n_sg: u64 = (total + 31) / 32;
                try w.print("    mov.u32 {s}{d}, {d};\n", .{ dst.class.prefix(), dst.idx, n_sg });
            },
        }
    }

    fn emitPushConst(self: *Emitter, w: *std.Io.Writer, dst: VReg, ty: ScalarType, byte_off: u32) InternalError!void {
        const elem_bytes = ty.byteSize(self.func.target);
        if ((byte_off % 4) != 0 or elem_bytes > self.opts.push_const_size or byte_off > self.opts.push_const_size - elem_bytes) {
            return error.InvalidPushConstantOffset;
        }
        switch (ty) {
            .i1 => {
                const raw = self.allocReg(.b32);
                try w.print("    ld.param.u32 {s}{d}, [__zest_pc+{d}];\n", .{ raw.class.prefix(), raw.idx, byte_off });
                try w.print("    and.b32 {s}{d}, {s}{d}, 255;\n", .{ raw.class.prefix(), raw.idx, raw.class.prefix(), raw.idx });
                try w.print("    setp.ne.u32 {s}{d}, {s}{d}, 0;\n", .{ dst.class.prefix(), dst.idx, raw.class.prefix(), raw.idx });
            },
            .i8 => {
                try w.print("    ld.param.u32 {s}{d}, [__zest_pc+{d}];\n", .{ dst.class.prefix(), dst.idx, byte_off });
                try w.print("    and.b32 {s}{d}, {s}{d}, 255;\n", .{ dst.class.prefix(), dst.idx, dst.class.prefix(), dst.idx });
            },
            .i16 => {
                try w.print("    ld.param.u32 {s}{d}, [__zest_pc+{d}];\n", .{ dst.class.prefix(), dst.idx, byte_off });
                try w.print("    and.b32 {s}{d}, {s}{d}, 65535;\n", .{ dst.class.prefix(), dst.idx, dst.class.prefix(), dst.idx });
            },
            .i32 => try w.print("    ld.param.u32 {s}{d}, [__zest_pc+{d}];\n", .{ dst.class.prefix(), dst.idx, byte_off }),
            .f32 => try w.print("    ld.param.f32 {s}{d}, [__zest_pc+{d}];\n", .{ dst.class.prefix(), dst.idx, byte_off }),
            .i64, .ptr => {
                if ((byte_off % 8) == 0) {
                    try w.print("    ld.param.u64 {s}{d}, [__zest_pc+{d}];\n", .{ dst.class.prefix(), dst.idx, byte_off });
                } else {
                    const lo = self.allocReg(.b32);
                    const hi = self.allocReg(.b32);
                    try w.print("    ld.param.u32 {s}{d}, [__zest_pc+{d}];\n", .{ lo.class.prefix(), lo.idx, byte_off });
                    try w.print("    ld.param.u32 {s}{d}, [__zest_pc+{d}];\n", .{ hi.class.prefix(), hi.idx, byte_off + 4 });
                    try w.print("    mov.b64 {s}{d}, {{{s}{d}, {s}{d}}};\n", .{
                        dst.class.prefix(), dst.idx, lo.class.prefix(), lo.idx, hi.class.prefix(), hi.idx,
                    });
                }
            },
            .f64 => {
                if ((byte_off % 8) == 0) {
                    try w.print("    ld.param.f64 {s}{d}, [__zest_pc+{d}];\n", .{ dst.class.prefix(), dst.idx, byte_off });
                } else {
                    const lo = self.allocReg(.b32);
                    const hi = self.allocReg(.b32);
                    const raw64 = self.allocReg(.b64);
                    try w.print("    ld.param.u32 {s}{d}, [__zest_pc+{d}];\n", .{ lo.class.prefix(), lo.idx, byte_off });
                    try w.print("    ld.param.u32 {s}{d}, [__zest_pc+{d}];\n", .{ hi.class.prefix(), hi.idx, byte_off + 4 });
                    try w.print("    mov.b64 {s}{d}, {{{s}{d}, {s}{d}}};\n", .{
                        raw64.class.prefix(), raw64.idx, lo.class.prefix(), lo.idx, hi.class.prefix(), hi.idx,
                    });
                    try w.print("    mov.b64 {s}{d}, {s}{d};\n", .{
                        dst.class.prefix(), dst.idx, raw64.class.prefix(), raw64.idx,
                    });
                }
            },
            else => return failWhy(self.opts, error.Unsupported, "unsupported push constant type"),
        }
    }

    fn emitLoad(self: *Emitter, w: *std.Io.Writer, dst: VReg, ty: ScalarType, ld: anytype) InternalError!void {
        if (ld.flags.is_atomic) return failWhy(self.opts, error.Unsupported, "atomic load not yet supported in PTX");
        const ptr_reg = self.regOf(ld.ptr);
        const is_sh = ld.flags.addr_space == .shared or self.is_shared[ld.ptr.index()];
        const addr = if (is_sh) try self.toSharedAddr(w, ptr_reg) else ptr_reg;
        const space = if (is_sh) "shared" else "global";
        const vol = if (ld.flags.is_volatile) ".volatile" else "";

        if (ty == .i1) {
            const tmp = self.allocReg(.b32);
            // PTX 7.8 places `.volatile` BEFORE the state space (`ld.volatile.global.*`).
            try w.print("    ld{s}.{s}.u8 {s}{d}, ", .{ vol, space, tmp.class.prefix(), tmp.idx });
            try writeAddrOff(w, addr, ld.off);
            try w.print(";\n", .{});
            try w.print("    and.b32 {s}{d}, {s}{d}, 1;\n", .{ tmp.class.prefix(), tmp.idx, tmp.class.prefix(), tmp.idx });
            try w.print("    setp.ne.u32 {s}{d}, {s}{d}, 0;\n", .{ dst.class.prefix(), dst.idx, tmp.class.prefix(), tmp.idx });
            return;
        }
        try w.print("    ld{s}.{s}.{s} {s}{d}, ", .{ vol, space, ptxMemType(ty), dst.class.prefix(), dst.idx });
        try writeAddrOff(w, addr, ld.off);
        try w.print(";\n", .{});
    }

    fn emitStore(self: *Emitter, w: *std.Io.Writer, st: anytype) InternalError!void {
        if (st.flags.is_atomic) return failWhy(self.opts, error.Unsupported, "atomic store not yet supported in PTX");
        const ptr_reg = self.regOf(st.ptr);
        const val_reg = self.regOf(st.val);
        const val_ty = self.func.instConst(st.val).ty;
        const is_sh = st.flags.addr_space == .shared or self.is_shared[st.ptr.index()];
        const addr = if (is_sh) try self.toSharedAddr(w, ptr_reg) else ptr_reg;
        const space = if (is_sh) "shared" else "global";
        const vol = if (st.flags.is_volatile) ".volatile" else "";

        const src = if (val_ty == .i1) blk: {
            const tmp = self.allocReg(.b32);
            try w.print("    selp.u32 {s}{d}, 1, 0, {s}{d};\n", .{
                tmp.class.prefix(), tmp.idx, val_reg.class.prefix(), val_reg.idx,
            });
            break :blk tmp;
        } else val_reg;

        // PTX 7.8 places `.volatile` BEFORE the state space (`st.volatile.global.*`).
        try w.print("    st{s}.{s}.{s} ", .{ vol, space, ptxMemType(val_ty) });
        try writeAddrOff(w, addr, st.off);
        try w.print(", {s}{d};\n", .{ src.class.prefix(), src.idx });
    }

    fn emitGpuAtomic(self: *Emitter, w: *std.Io.Writer, dst: VReg, ty: ScalarType, at: anytype) InternalError!void {
        const is_sh = at.flags.addr_space == .shared or self.is_shared[at.ptr.index()];
        if (at.flags.is_wg_uniform) {
            if (at.op != .add or ty != .i32 or self.func.instConst(at.val).ty != .i32) {
                return failWhy(self.opts, error.Unsupported, "workgroup-uniform gpu_atomic only supports .add on .i32");
            }
            if (is_sh) {
                return failWhy(self.opts, error.Unsupported, "workgroup-uniform gpu_atomic requires global pointer");
            }
            self.has_wg_atomic = true;
            self.has_barrier = true;
            const ptr_reg = self.regOf(at.ptr);
            const val_reg = self.regOf(at.val);
            const r_tid = self.allocReg(.b32);
            const r_tmp = self.allocReg(.b32);
            const r_old = self.allocReg(.b32);
            const p_zero = self.allocReg(.pred);
            const skip_id = self.next_edge_id;
            self.next_edge_id += 1;

            // Leading barrier protects __zest_wg_atomic_slot from prior iteration readers.
            try w.writeAll("    bar.sync 0;\n");
            // Collapse 3D thread ID into a single zero check so 1D/2D/3D workgroups elect thread (0,0,0).
            try w.print("    mov.u32 {s}{d}, %tid.x;\n", .{ r_tid.class.prefix(), r_tid.idx });
            try w.print("    mov.u32 {s}{d}, %tid.y;\n", .{ r_tmp.class.prefix(), r_tmp.idx });
            try w.print("    or.b32 {s}{d}, {s}{d}, {s}{d};\n", .{ r_tid.class.prefix(), r_tid.idx, r_tid.class.prefix(), r_tid.idx, r_tmp.class.prefix(), r_tmp.idx });
            try w.print("    mov.u32 {s}{d}, %tid.z;\n", .{ r_tmp.class.prefix(), r_tmp.idx });
            try w.print("    or.b32 {s}{d}, {s}{d}, {s}{d};\n", .{ r_tid.class.prefix(), r_tid.idx, r_tid.class.prefix(), r_tid.idx, r_tmp.class.prefix(), r_tmp.idx });
            try w.print("    setp.eq.u32 {s}{d}, {s}{d}, 0;\n", .{ p_zero.class.prefix(), p_zero.idx, r_tid.class.prefix(), r_tid.idx });
            try w.print("    @!{s}{d} bra BB_wga{d};\n", .{ p_zero.class.prefix(), p_zero.idx, skip_id });
            // System-scope acquire-release atomic ensures CPU<->GPU coherence on work-stealing counters.
            try w.print("    atom.acq_rel.sys.global.add.u32 {s}{d}, [{s}{d}], {s}{d};\n", .{
                r_old.class.prefix(),
                r_old.idx,
                ptr_reg.class.prefix(),
                ptr_reg.idx,
                val_reg.class.prefix(),
                val_reg.idx,
            });
            try w.print("    st.shared.u32 [__zest_wg_atomic_slot], {s}{d};\n", .{ r_old.class.prefix(), r_old.idx });
            try w.print("BB_wga{d}:\n", .{skip_id});
            try w.writeAll("    bar.sync 0;\n");
            try w.print("    ld.shared.u32 {s}{d}, [__zest_wg_atomic_slot];\n", .{ dst.class.prefix(), dst.idx });
            // Trailing barrier guarantees every thread has read the broadcast value before slot reuse.
            try w.writeAll("    bar.sync 0;\n");
            return;
        }
        const ptr_reg = self.regOf(at.ptr);
        const val_reg = self.regOf(at.val);
        const addr = if (is_sh) try self.toSharedAddr(w, ptr_reg) else ptr_reg;
        const space = if (is_sh) "shared" else "global";

        const op_name: []const u8 = switch (at.op) {
            .add => "add",
            .min => "min",
            .max => "max",
            .xchg => "exch",
        };
        const ptx_ty: []const u8 = switch (at.op) {
            // PTX requires `.b32`/`.b64` on `atom.*.exch` (never `.u32`/`.u64`).
            .xchg => switch (ty) {
                .i32, .f32 => "b32",
                .i64, .f64, .ptr => "b64",
                else => return failWhy(self.opts, error.Unsupported, "unsupported atomic exch type"),
            },
            .add => switch (ty) {
                .i32 => "u32",
                .i64 => "u64",
                .f32 => "f32",
                else => return failWhy(self.opts, error.Unsupported, "unsupported atomic add type"),
            },
            .min, .max => switch (ty) {
                .i32 => "u32",
                .i64 => "u64",
                else => return failWhy(self.opts, error.Unsupported, "unsupported atomic min/max type"),
            },
        };
        // `atom.*.exch.{b32,b64}` requires bit-typed registers; bitcast FP values through temps.
        if (at.op == .xchg and (ty == .f32 or ty == .f64)) {
            const is64 = ty == .f64;
            const rc: RegClass = if (is64) .b64 else .b32;
            const bits_ty = if (is64) "b64" else "b32";
            const in_b = self.allocReg(rc);
            const out_b = self.allocReg(rc);
            try w.print("    mov.{s} {s}{d}, {s}{d};\n", .{ bits_ty, in_b.class.prefix(), in_b.idx, val_reg.class.prefix(), val_reg.idx });
            try w.print("    atom.{s}.exch.{s} {s}{d}, [{s}{d}], {s}{d};\n", .{
                space,
                bits_ty,
                out_b.class.prefix(),
                out_b.idx,
                addr.class.prefix(),
                addr.idx,
                in_b.class.prefix(),
                in_b.idx,
            });
            try w.print("    mov.{s} {s}{d}, {s}{d};\n", .{ bits_ty, dst.class.prefix(), dst.idx, out_b.class.prefix(), out_b.idx });
            return;
        }
        try w.print("    atom.{s}.{s}.{s} {s}{d}, [{s}{d}], {s}{d};\n", .{
            space,
            op_name,
            ptx_ty,
            dst.class.prefix(),
            dst.idx,
            addr.class.prefix(),
            addr.idx,
            val_reg.class.prefix(),
            val_reg.idx,
        });
    }

    fn emitSubgroup(
        self: *Emitter,
        w: *std.Io.Writer,
        dst: VReg,
        ty: ScalarType,
        op: GpuSubgroupOp,
        src_id: InstId,
    ) InternalError!void {
        const src = self.regOf(src_id);

        if (op == .broadcast_first) {
            // Broadcast from the lowest active lane using `activemask + brev + clz` (CTZ).
            const r_act = self.allocReg(.b32);
            const r_rev = self.allocReg(.b32);
            const r_lead = self.allocReg(.b32);
            try w.print("    activemask.b32 {s}{d};\n", .{ r_act.class.prefix(), r_act.idx });
            try w.print("    brev.b32 {s}{d}, {s}{d};\n", .{ r_rev.class.prefix(), r_rev.idx, r_act.class.prefix(), r_act.idx });
            try w.print("    clz.b32 {s}{d}, {s}{d};\n", .{ r_lead.class.prefix(), r_lead.idx, r_rev.class.prefix(), r_rev.idx });

            switch (ty) {
                .i8, .i16, .i32 => try w.print("    shfl.sync.idx.b32 {s}{d}, {s}{d}, {s}{d}, 0x1f, {s}{d};\n", .{
                    dst.class.prefix(), dst.idx, src.class.prefix(), src.idx, r_lead.class.prefix(), r_lead.idx, r_act.class.prefix(), r_act.idx,
                }),
                .f32 => {
                    const r_in = self.allocReg(.b32);
                    const r_out = self.allocReg(.b32);
                    try w.print("    mov.b32 {s}{d}, {s}{d};\n", .{ r_in.class.prefix(), r_in.idx, src.class.prefix(), src.idx });
                    try w.print("    shfl.sync.idx.b32 {s}{d}, {s}{d}, {s}{d}, 0x1f, {s}{d};\n", .{
                        r_out.class.prefix(), r_out.idx, r_in.class.prefix(), r_in.idx, r_lead.class.prefix(), r_lead.idx, r_act.class.prefix(), r_act.idx,
                    });
                    try w.print("    mov.b32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, r_out.class.prefix(), r_out.idx });
                },
                .i64, .ptr, .f64 => {
                    const lo = self.allocReg(.b32);
                    const hi = self.allocReg(.b32);
                    const lo2 = self.allocReg(.b32);
                    const hi2 = self.allocReg(.b32);
                    const raw64 = if (ty == .f64) self.allocReg(.b64) else src;
                    if (ty == .f64) {
                        try w.print("    mov.b64 {s}{d}, {s}{d};\n", .{ raw64.class.prefix(), raw64.idx, src.class.prefix(), src.idx });
                    }
                    try w.print("    mov.b64 {{{s}{d}, {s}{d}}}, {s}{d};\n", .{ lo.class.prefix(), lo.idx, hi.class.prefix(), hi.idx, raw64.class.prefix(), raw64.idx });
                    try w.print("    shfl.sync.idx.b32 {s}{d}, {s}{d}, {s}{d}, 0x1f, {s}{d};\n", .{ lo2.class.prefix(), lo2.idx, lo.class.prefix(), lo.idx, r_lead.class.prefix(), r_lead.idx, r_act.class.prefix(), r_act.idx });
                    try w.print("    shfl.sync.idx.b32 {s}{d}, {s}{d}, {s}{d}, 0x1f, {s}{d};\n", .{ hi2.class.prefix(), hi2.idx, hi.class.prefix(), hi.idx, r_lead.class.prefix(), r_lead.idx, r_act.class.prefix(), r_act.idx });
                    if (ty == .f64) {
                        const out64 = self.allocReg(.b64);
                        try w.print("    mov.b64 {s}{d}, {{{s}{d}, {s}{d}}};\n", .{ out64.class.prefix(), out64.idx, lo2.class.prefix(), lo2.idx, hi2.class.prefix(), hi2.idx });
                        try w.print("    mov.b64 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, out64.class.prefix(), out64.idx });
                    } else {
                        try w.print("    mov.b64 {s}{d}, {{{s}{d}, {s}{d}}};\n", .{ dst.class.prefix(), dst.idx, lo2.class.prefix(), lo2.idx, hi2.class.prefix(), hi2.idx });
                    }
                },
                else => return failWhy(self.opts, error.Unsupported, "unsupported broadcast_first type"),
            }
            return;
        }

        // Full-warp butterfly reduction using `shfl.sync.bfly.b32` with `0xffffffff` mask.
        // Reject partial warps because `0xffffffff` is UB on `sm_70+` when fewer than 32 lanes participate.
        const wg_total: u64 = @as(u64, self.opts.workgroup_size[0]) *
            @as(u64, self.opts.workgroup_size[1]) *
            @as(u64, self.opts.workgroup_size[2]);
        if ((wg_total % 32) != 0) {
            return failWhy(self.opts, error.Unsupported, "full-warp shfl.sync reduction requires workgroup_size divisible by 32");
        }
        const is_quad = op == .quad_add or op == .quad_max;
        if (is_quad and ty != .f32) {
            return failWhy(self.opts, error.Unsupported, "quad_add/quad_max require f32");
        }
        const full_deltas = [_]u32{ 16, 8, 4, 2, 1 };
        const quad_deltas = [_]u32{ 2, 1 };
        const deltas: []const u32 = if (is_quad) &quad_deltas else &full_deltas;
        const is_f32 = ty == .f32;
        const is_f64 = ty == .f64;
        const is_32 = ty == .i32 or ty == .f32 or ty == .i8 or ty == .i16;
        if (!is_32 and ty != .i64 and !is_f64) {
            return failWhy(self.opts, error.Unsupported, "unsupported warp reduction type");
        }

        const acc = self.allocReg(dst.class);
        if (op == .smax and (ty == .i8 or ty == .i16)) {
            const ext = try self.signExtendTo32(w, src, ty);
            try w.print("    mov.b32 {s}{d}, {s}{d};\n", .{ acc.class.prefix(), acc.idx, ext.class.prefix(), ext.idx });
        } else {
            try w.print("    {s} {s}{d}, {s}{d};\n", .{ acc.class.movOp(), acc.class.prefix(), acc.idx, src.class.prefix(), src.idx });
        }

        const red_op: []const u8 = switch (op) {
            .fadd => if (is_f64) "add.f64" else "add.f32",
            .quad_add => "add.f32",
            .fmax => if (is_f64) "max.f64" else "max.f32",
            .quad_max => "max.f32",
            .fmin => if (is_f64) "min.f64" else "min.f32",
            .iadd => if (ty == .i64) "add.u64" else "add.u32",
            .smax => if (ty == .i64) "max.s64" else "max.s32",
            .umax => if (ty == .i64) "max.u64" else "max.u32",
            .broadcast_first => unreachable,
        };

        for (deltas) |d| {
            if (is_f32) {
                // `shfl.sync.bfly.b32` requires `.b32` operands, not `.f32`.
                const r_in = self.allocReg(.b32);
                const r_out = self.allocReg(.b32);
                const f_shfl = self.allocReg(.f32);
                try w.print("    mov.b32 {s}{d}, {s}{d};\n", .{ r_in.class.prefix(), r_in.idx, acc.class.prefix(), acc.idx });
                try w.print("    shfl.sync.bfly.b32 {s}{d}, {s}{d}, {d}, 0x1f, 0xffffffff;\n", .{
                    r_out.class.prefix(), r_out.idx, r_in.class.prefix(), r_in.idx, d,
                });
                try w.print("    mov.b32 {s}{d}, {s}{d};\n", .{ f_shfl.class.prefix(), f_shfl.idx, r_out.class.prefix(), r_out.idx });
                try w.print("    {s} {s}{d}, {s}{d}, {s}{d};\n", .{
                    red_op, acc.class.prefix(), acc.idx, acc.class.prefix(), acc.idx, f_shfl.class.prefix(), f_shfl.idx,
                });
            } else if (is_32) {
                const r_shfl = self.allocReg(.b32);
                try w.print("    shfl.sync.bfly.b32 {s}{d}, {s}{d}, {d}, 0x1f, 0xffffffff;\n", .{
                    r_shfl.class.prefix(), r_shfl.idx, acc.class.prefix(), acc.idx, d,
                });
                try w.print("    {s} {s}{d}, {s}{d}, {s}{d};\n", .{
                    red_op, acc.class.prefix(), acc.idx, acc.class.prefix(), acc.idx, r_shfl.class.prefix(), r_shfl.idx,
                });
            } else {
                const lo = self.allocReg(.b32);
                const hi = self.allocReg(.b32);
                const lo2 = self.allocReg(.b32);
                const hi2 = self.allocReg(.b32);
                const raw64 = if (is_f64) self.allocReg(.b64) else acc;
                if (is_f64) {
                    try w.print("    mov.b64 {s}{d}, {s}{d};\n", .{ raw64.class.prefix(), raw64.idx, acc.class.prefix(), acc.idx });
                }
                try w.print("    mov.b64 {{{s}{d}, {s}{d}}}, {s}{d};\n", .{ lo.class.prefix(), lo.idx, hi.class.prefix(), hi.idx, raw64.class.prefix(), raw64.idx });
                try w.print("    shfl.sync.bfly.b32 {s}{d}, {s}{d}, {d}, 0x1f, 0xffffffff;\n", .{ lo2.class.prefix(), lo2.idx, lo.class.prefix(), lo.idx, d });
                try w.print("    shfl.sync.bfly.b32 {s}{d}, {s}{d}, {d}, 0x1f, 0xffffffff;\n", .{ hi2.class.prefix(), hi2.idx, hi.class.prefix(), hi.idx, d });
                const shfl64 = self.allocReg(dst.class);
                if (is_f64) {
                    const tmp64 = self.allocReg(.b64);
                    try w.print("    mov.b64 {s}{d}, {{{s}{d}, {s}{d}}};\n", .{ tmp64.class.prefix(), tmp64.idx, lo2.class.prefix(), lo2.idx, hi2.class.prefix(), hi2.idx });
                    try w.print("    mov.b64 {s}{d}, {s}{d};\n", .{ shfl64.class.prefix(), shfl64.idx, tmp64.class.prefix(), tmp64.idx });
                } else {
                    try w.print("    mov.b64 {s}{d}, {{{s}{d}, {s}{d}}};\n", .{ shfl64.class.prefix(), shfl64.idx, lo2.class.prefix(), lo2.idx, hi2.class.prefix(), hi2.idx });
                }
                try w.print("    {s} {s}{d}, {s}{d}, {s}{d};\n", .{
                    red_op, acc.class.prefix(), acc.idx, acc.class.prefix(), acc.idx, shfl64.class.prefix(), shfl64.idx,
                });
            }
        }
        try w.print("    {s} {s}{d}, {s}{d};\n", .{ dst.class.movOp(), dst.class.prefix(), dst.idx, acc.class.prefix(), acc.idx });
        try maybeMaskNarrow(w, dst, ty);
    }

    fn emitIntBin(
        self: *Emitter,
        w: *std.Io.Writer,
        dst: VReg,
        op: ir.Opcode,
        ty: ScalarType,
        a_id: InstId,
        b_id: InstId,
    ) InternalError!void {
        const a = self.regOf(a_id);
        const b = self.regOf(b_id);

        if (ty == .i1) {
            const p_op: []const u8 = switch (op) {
                .bit_and, .mul => "and.pred",
                .bit_or => "or.pred",
                .bit_xor, .add, .sub => "xor.pred",
                else => return failWhy(self.opts, error.Unsupported, "unsupported i1 binary op"),
            };
            try w.print("    {s} {s}{d}, {s}{d}, {s}{d};\n", .{
                p_op, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx, b.class.prefix(), b.idx,
            });
            return;
        }

        const is64 = ty == .i64;
        const w_suffix: []const u8 = if (is64) "64" else "32";

        if (op == .shl or op == .shr_u or op == .shr_s) {
            const cnt = try self.shiftCountU32(w, b, self.func.instConst(b_id).ty);
            const src = if (op == .shr_s and (ty == .i8 or ty == .i16))
                try self.signExtendTo32(w, a, ty)
            else if (op == .shr_u and (ty == .i8 or ty == .i16))
                try self.zeroExtendTo32(w, a, ty)
            else
                a;
            const sh_op: []const u8 = switch (op) {
                .shl => if (is64) "shl.b64" else "shl.b32",
                .shr_u => if (is64) "shr.u64" else "shr.u32",
                .shr_s => if (is64) "shr.s64" else "shr.s32",
                else => unreachable,
            };
            try w.print("    {s} {s}{d}, {s}{d}, {s}{d};\n", .{
                sh_op, dst.class.prefix(), dst.idx, src.class.prefix(), src.idx, cnt.class.prefix(), cnt.idx,
            });
            try maybeMaskNarrow(w, dst, ty);
            return;
        }

        if (op == .rotl or op == .rotr) {
            const cnt = try self.shiftCountU32(w, b, self.func.instConst(b_id).ty);
            if (ty == .i32) {
                const m = self.allocReg(.b32);
                const dir = if (op == .rotl) "l" else "r";
                try w.print("    and.b32 {s}{d}, {s}{d}, 31;\n", .{ m.class.prefix(), m.idx, cnt.class.prefix(), cnt.idx });
                try w.print("    shf.{s}.wrap.b32 {s}{d}, {s}{d}, {s}{d}, {s}{d};\n", .{
                    dir, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx, a.class.prefix(), a.idx, m.class.prefix(), m.idx,
                });
                return;
            }
            const bits: u32 = ty.bitSize(self.func.target);
            const m = self.allocReg(.b32);
            const inv = self.allocReg(.b32);
            const p1 = self.allocReg(dst.class);
            const p2 = self.allocReg(dst.class);
            const st_b = if (is64) "b64" else "b32";
            const st_u = if (is64) "u64" else "u32";
            try w.print("    and.b32 {s}{d}, {s}{d}, {d};\n", .{ m.class.prefix(), m.idx, cnt.class.prefix(), cnt.idx, bits - 1 });
            try w.print("    sub.u32 {s}{d}, {d}, {s}{d};\n", .{ inv.class.prefix(), inv.idx, bits, m.class.prefix(), m.idx });
            if (op == .rotl) {
                try w.print("    shl.{s} {s}{d}, {s}{d}, {s}{d};\n", .{ st_b, p1.class.prefix(), p1.idx, a.class.prefix(), a.idx, m.class.prefix(), m.idx });
                try w.print("    shr.{s} {s}{d}, {s}{d}, {s}{d};\n", .{ st_u, p2.class.prefix(), p2.idx, a.class.prefix(), a.idx, inv.class.prefix(), inv.idx });
            } else {
                try w.print("    shr.{s} {s}{d}, {s}{d}, {s}{d};\n", .{ st_u, p1.class.prefix(), p1.idx, a.class.prefix(), a.idx, m.class.prefix(), m.idx });
                try w.print("    shl.{s} {s}{d}, {s}{d}, {s}{d};\n", .{ st_b, p2.class.prefix(), p2.idx, a.class.prefix(), a.idx, inv.class.prefix(), inv.idx });
            }
            try w.print("    or.{s} {s}{d}, {s}{d}, {s}{d};\n", .{ st_b, dst.class.prefix(), dst.idx, p1.class.prefix(), p1.idx, p2.class.prefix(), p2.idx });
            try maybeMaskNarrow(w, dst, ty);
            return;
        }

        // Narrow `i8`/`i16` `mul_hi` must widen to 32-bit `mul.lo`, shift right by width, and mask.
        if ((op == .mul_hi_u or op == .mul_hi_s) and (ty == .i8 or ty == .i16)) {
            const signed_mul = op == .mul_hi_s;
            const lhs = if (signed_mul) try self.signExtendTo32(w, a, ty) else try self.zeroExtendTo32(w, a, ty);
            const rhs = if (signed_mul) try self.signExtendTo32(w, b, ty) else try self.zeroExtendTo32(w, b, ty);
            const shift: u32 = if (ty == .i8) 8 else 16;
            const mul_op = if (signed_mul) "mul.lo.s32" else "mul.lo.u32";
            try w.print("    {s} {s}{d}, {s}{d}, {s}{d};\n", .{
                mul_op, dst.class.prefix(), dst.idx, lhs.class.prefix(), lhs.idx, rhs.class.prefix(), rhs.idx,
            });
            try w.print("    shr.u32 {s}{d}, {s}{d}, {d};\n", .{
                dst.class.prefix(), dst.idx, dst.class.prefix(), dst.idx, shift,
            });
            try maybeMaskNarrow(w, dst, ty);
            return;
        }

        const is_signed_op = op == .div_s or op == .rem_s or op == .mul_hi_s;
        const lhs = if (is_signed_op and (ty == .i8 or ty == .i16)) try self.signExtendTo32(w, a, ty) else a;
        const rhs = if (is_signed_op and (ty == .i8 or ty == .i16)) try self.signExtendTo32(w, b, ty) else b;

        const mnem: []const u8 = switch (op) {
            .add => "add.u",
            .sub => "sub.u",
            .mul => "mul.lo.u",
            .mul_hi_u => "mul.hi.u",
            .mul_hi_s => "mul.hi.s",
            .div_u => "div.u",
            .div_s => "div.s",
            .rem_u => "rem.u",
            .rem_s => "rem.s",
            .bit_and => "and.b",
            .bit_or => "or.b",
            .bit_xor => "xor.b",
            else => unreachable,
        };
        try w.print("    {s}{s} {s}{d}, {s}{d}, {s}{d};\n", .{
            mnem, w_suffix, dst.class.prefix(), dst.idx, lhs.class.prefix(), lhs.idx, rhs.class.prefix(), rhs.idx,
        });
        try maybeMaskNarrow(w, dst, ty);
    }

    fn emitIntBitUnary(
        self: *Emitter,
        w: *std.Io.Writer,
        dst: VReg,
        op: ir.Opcode,
        ty: ScalarType,
        a_id: InstId,
    ) InternalError!void {
        const a = self.regOf(a_id);
        const is64 = ty == .i64;
        const bits: u32 = ty.bitSize(self.func.target);
        if (ty == .i1) {
            return failWhy(self.opts, error.Unsupported, "bit unary op on i1 unsupported");
        }
        switch (op) {
            .clz => {
                if (is64) {
                    const c = self.allocReg(.b32);
                    try w.print("    clz.b64 {s}{d}, {s}{d};\n", .{ c.class.prefix(), c.idx, a.class.prefix(), a.idx });
                    try w.print("    cvt.u64.u32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, c.class.prefix(), c.idx });
                } else {
                    const ext = try self.zeroExtendTo32(w, a, ty);
                    try w.print("    clz.b32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, ext.class.prefix(), ext.idx });
                    if (bits < 32) {
                        try w.print("    sub.u32 {s}{d}, {s}{d}, {d};\n", .{ dst.class.prefix(), dst.idx, dst.class.prefix(), dst.idx, 32 - bits });
                    }
                }
            },
            .ctz => {
                if (is64) {
                    const rev = self.allocReg(.b64);
                    const c = self.allocReg(.b32);
                    try w.print("    brev.b64 {s}{d}, {s}{d};\n", .{ rev.class.prefix(), rev.idx, a.class.prefix(), a.idx });
                    try w.print("    clz.b64 {s}{d}, {s}{d};\n", .{ c.class.prefix(), c.idx, rev.class.prefix(), rev.idx });
                    try w.print("    cvt.u64.u32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, c.class.prefix(), c.idx });
                } else {
                    const ext = try self.zeroExtendTo32(w, a, ty);
                    const rev = self.allocReg(.b32);
                    try w.print("    brev.b32 {s}{d}, {s}{d};\n", .{ rev.class.prefix(), rev.idx, ext.class.prefix(), ext.idx });
                    try w.print("    clz.b32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, rev.class.prefix(), rev.idx });
                    if (bits < 32) {
                        try w.print("    min.u32 {s}{d}, {s}{d}, {d};\n", .{ dst.class.prefix(), dst.idx, dst.class.prefix(), dst.idx, bits });
                    }
                }
            },
            .popcnt => {
                if (is64) {
                    const c = self.allocReg(.b32);
                    try w.print("    popc.b64 {s}{d}, {s}{d};\n", .{ c.class.prefix(), c.idx, a.class.prefix(), a.idx });
                    try w.print("    cvt.u64.u32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, c.class.prefix(), c.idx });
                } else {
                    const ext = try self.zeroExtendTo32(w, a, ty);
                    try w.print("    popc.b32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, ext.class.prefix(), ext.idx });
                }
            },
            .bit_reverse => {
                if (is64) {
                    try w.print("    brev.b64 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, a.class.prefix(), a.idx });
                } else {
                    try w.print("    brev.b32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, a.class.prefix(), a.idx });
                    if (bits < 32) {
                        try w.print("    shr.u32 {s}{d}, {s}{d}, {d};\n", .{ dst.class.prefix(), dst.idx, dst.class.prefix(), dst.idx, 32 - bits });
                    }
                }
            },
            .bswap => switch (ty) {
                .i8 => try w.print("    and.b32 {s}{d}, {s}{d}, 255;\n", .{ dst.class.prefix(), dst.idx, a.class.prefix(), a.idx }),
                .i16 => try w.print("    prmt.b32 {s}{d}, {s}{d}, 0, 0x4401;\n", .{ dst.class.prefix(), dst.idx, a.class.prefix(), a.idx }),
                .i32 => try w.print("    prmt.b32 {s}{d}, {s}{d}, 0, 0x0123;\n", .{ dst.class.prefix(), dst.idx, a.class.prefix(), a.idx }),
                .i64 => {
                    const lo = self.allocReg(.b32);
                    const hi = self.allocReg(.b32);
                    const lo_sw = self.allocReg(.b32);
                    const hi_sw = self.allocReg(.b32);
                    try w.print("    mov.b64 {{{s}{d}, {s}{d}}}, {s}{d};\n", .{ lo.class.prefix(), lo.idx, hi.class.prefix(), hi.idx, a.class.prefix(), a.idx });
                    try w.print("    prmt.b32 {s}{d}, {s}{d}, 0, 0x0123;\n", .{ lo_sw.class.prefix(), lo_sw.idx, lo.class.prefix(), lo.idx });
                    try w.print("    prmt.b32 {s}{d}, {s}{d}, 0, 0x0123;\n", .{ hi_sw.class.prefix(), hi_sw.idx, hi.class.prefix(), hi.idx });
                    try w.print("    mov.b64 {s}{d}, {{{s}{d}, {s}{d}}};\n", .{ dst.class.prefix(), dst.idx, hi_sw.class.prefix(), hi_sw.idx, lo_sw.class.prefix(), lo_sw.idx });
                },
                else => unreachable,
            },
            else => unreachable,
        }
    }

    fn emitICmp(self: *Emitter, w: *std.Io.Writer, dst: VReg, cond: ICmpCond, a_id: InstId, b_id: InstId) !void {
        const aty = self.func.instConst(a_id).ty;
        const a = self.regOf(a_id);
        const b = self.regOf(b_id);
        const info = ptxICmpOp(cond);

        if (aty == .i64 or aty == .ptr) {
            const cmp_ty = if (info.signed) "s64" else "u64";
            try w.print("    setp.{s}.{s} {s}{d}, {s}{d}, {s}{d};\n", .{
                info.op, cmp_ty, dst.class.prefix(), dst.idx, a.class.prefix(), a.idx, b.class.prefix(), b.idx,
            });
            return;
        }
        const lhs = if (info.signed) try self.signExtendTo32(w, a, aty) else try self.zeroExtendTo32(w, a, aty);
        const rhs = if (info.signed) try self.signExtendTo32(w, b, aty) else try self.zeroExtendTo32(w, b, aty);
        const cmp_ty = if (info.signed) "s32" else "u32";
        try w.print("    setp.{s}.{s} {s}{d}, {s}{d}, {s}{d};\n", .{
            info.op, cmp_ty, dst.class.prefix(), dst.idx, lhs.class.prefix(), lhs.idx, rhs.class.prefix(), rhs.idx,
        });
    }

    fn emitCast(
        self: *Emitter,
        w: *std.Io.Writer,
        dst: VReg,
        op: ir.Opcode,
        dst_ty: ScalarType,
        src_id: InstId,
    ) InternalError!void {
        const src_ty = self.func.instConst(src_id).ty;
        const src = self.regOf(src_id);

        switch (op) {
            .zext => {
                if (dst_ty == .i64) {
                    const s32 = try self.zeroExtendTo32(w, src, src_ty);
                    try w.print("    cvt.u64.u32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, s32.class.prefix(), s32.idx });
                } else {
                    const s32 = try self.zeroExtendTo32(w, src, src_ty);
                    try w.print("    mov.b32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, s32.class.prefix(), s32.idx });
                }
            },
            .sext => {
                if (dst_ty == .i64) {
                    const s32 = try self.signExtendTo32(w, src, src_ty);
                    try w.print("    cvt.s64.s32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, s32.class.prefix(), s32.idx });
                } else {
                    const s32 = try self.signExtendTo32(w, src, src_ty);
                    try w.print("    mov.b32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, s32.class.prefix(), s32.idx });
                    try maybeMaskNarrow(w, dst, dst_ty);
                }
            },
            .trunc => {
                const s32 = if (src_ty == .i64 or src_ty == .ptr) blk: {
                    const t = self.allocReg(.b32);
                    try w.print("    cvt.u32.u64 {s}{d}, {s}{d};\n", .{ t.class.prefix(), t.idx, src.class.prefix(), src.idx });
                    break :blk t;
                } else src;
                if (dst_ty == .i1) {
                    const masked = self.allocReg(.b32);
                    try w.print("    and.b32 {s}{d}, {s}{d}, 1;\n", .{ masked.class.prefix(), masked.idx, s32.class.prefix(), s32.idx });
                    try w.print("    setp.ne.u32 {s}{d}, {s}{d}, 0;\n", .{ dst.class.prefix(), dst.idx, masked.class.prefix(), masked.idx });
                } else {
                    try w.print("    mov.b32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, s32.class.prefix(), s32.idx });
                    try maybeMaskNarrow(w, dst, dst_ty);
                }
            },
            .bitcast => {
                const is64 = dst_ty.byteSize(self.func.target) == 8;
                try w.print("    mov.{s} {s}{d}, {s}{d};\n", .{
                    if (is64) "b64" else "b32", dst.class.prefix(), dst.idx, src.class.prefix(), src.idx,
                });
            },
            .int_to_float_s, .int_to_float_u => {
                const signed = op == .int_to_float_s;
                const fty = if (dst_ty == .f64) "f64" else "f32";
                if (src_ty == .i1) {
                    const t_lit = if (dst_ty == .f64)
                        (if (signed) "0dBFF0000000000000" else "0d3FF0000000000000")
                    else
                        (if (signed) "0fBF800000" else "0f3F800000");
                    const f_lit = if (dst_ty == .f64) "0d0000000000000000" else "0f00000000";
                    try w.print("    selp.{s} {s}{d}, {s}, {s}, {s}{d};\n", .{
                        fty, dst.class.prefix(), dst.idx, t_lit, f_lit, src.class.prefix(), src.idx,
                    });
                } else if (src_ty == .i64) {
                    const ity = if (signed) "s64" else "u64";
                    try w.print("    cvt.rn.{s}.{s} {s}{d}, {s}{d};\n", .{
                        fty, ity, dst.class.prefix(), dst.idx, src.class.prefix(), src.idx,
                    });
                } else {
                    const s32 = if (signed) try self.signExtendTo32(w, src, src_ty) else try self.zeroExtendTo32(w, src, src_ty);
                    const ity = if (signed) "s32" else "u32";
                    try w.print("    cvt.rn.{s}.{s} {s}{d}, {s}{d};\n", .{
                        fty, ity, dst.class.prefix(), dst.idx, s32.class.prefix(), s32.idx,
                    });
                }
            },
            .f16_to_f32 => {
                if (dst_ty != .f32 or (src_ty != .i16 and src_ty != .i32)) {
                    return failWhy(self.opts, error.Unsupported, "f16_to_f32 requires i16/i32 -> f32");
                }
                const h = self.allocReg(.b16);
                try w.print("    cvt.u16.u32 {s}{d}, {s}{d};\n", .{ h.class.prefix(), h.idx, src.class.prefix(), src.idx });
                try w.print("    cvt.f32.f16 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, h.class.prefix(), h.idx });
            },
            .float_to_int_s, .float_to_int_u => {
                if (dst_ty == .i1) return failWhy(self.opts, error.Unsupported, "float_to_int to i1 unsupported");
                const signed = op == .float_to_int_s;
                const fty = if (src_ty == .f64) "f64" else "f32";
                const ity = if (dst_ty == .i64)
                    (if (signed) "s64" else "u64")
                else
                    (if (signed) "s32" else "u32");
                try w.print("    cvt.rzi.{s}.{s} {s}{d}, {s}{d};\n", .{
                    ity, fty, dst.class.prefix(), dst.idx, src.class.prefix(), src.idx,
                });
                try maybeMaskNarrow(w, dst, dst_ty);
            },
            .float_cast => {
                if (src_ty == .f32 and dst_ty == .f64) {
                    try w.print("    cvt.f64.f32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, src.class.prefix(), src.idx });
                } else if (src_ty == .f64 and dst_ty == .f32) {
                    try w.print("    cvt.rn.f32.f64 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, src.class.prefix(), src.idx });
                } else {
                    return failWhy(self.opts, error.Unsupported, "unsupported float_cast pair");
                }
            },
            .ptr_to_int => {
                if (dst_ty == .i64) {
                    try w.print("    mov.b64 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, src.class.prefix(), src.idx });
                } else if (dst_ty == .i1) {
                    const lo = self.allocReg(.b32);
                    try w.print("    cvt.u32.u64 {s}{d}, {s}{d};\n", .{ lo.class.prefix(), lo.idx, src.class.prefix(), src.idx });
                    try w.print("    and.b32 {s}{d}, {s}{d}, 1;\n", .{ lo.class.prefix(), lo.idx, lo.class.prefix(), lo.idx });
                    try w.print("    setp.ne.u32 {s}{d}, {s}{d}, 0;\n", .{ dst.class.prefix(), dst.idx, lo.class.prefix(), lo.idx });
                } else {
                    try w.print("    cvt.u32.u64 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, src.class.prefix(), src.idx });
                    try maybeMaskNarrow(w, dst, dst_ty);
                }
            },
            .int_to_ptr => {
                if (src_ty == .i64) {
                    try w.print("    mov.b64 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, src.class.prefix(), src.idx });
                } else {
                    const s32 = try self.zeroExtendTo32(w, src, src_ty);
                    try w.print("    cvt.u64.u32 {s}{d}, {s}{d};\n", .{ dst.class.prefix(), dst.idx, s32.class.prefix(), s32.idx });
                }
            },
            else => unreachable,
        }
    }
};
