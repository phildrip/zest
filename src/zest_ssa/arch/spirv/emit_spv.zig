//! Pure-Zig, zero-LLVM `ZestSSA -> SPIR-V 1.6` (`PhysicalStorageBuffer64`) compute emitter.
//!
//! Why: Lowers target-independent ZestSSA compute kernels directly into valid Vulkan 1.2+
//! descriptor-free SPIR-V 1.6 binary words (`0x07230203`, `0x00010600`) that execute
//! straight on `std.zest.gpu` (`PhysicalStorageBuffer64` 64-bit device pointers + a single
//! push-constant root block), with zero C headers, zero LLVM, and zero external toolchains.
//!
//! How:
//! - Uses separate flat `u32` section buffers (`decorations`, `types`, `body`) so types,
//!   constants, interface variables, `GLSL.std.450` imports, and optional capabilities
//!   (`Float64`, `Int8`, `Int16`, `StorageBuffer8BitAccess`, `StorageBuffer16BitAccess`,
//!   `GroupNonUniform`, `GroupNonUniformArithmetic`, `GroupNonUniformBallot`) are interned
//!   lazily in a single lowering pass and emitted only when actually used.
//! - Global (`.global` / `.generic`) pointers lower to plain `u64` values and materialize
//!   `Block`-decorated single-field `PhysicalStorageBuffer` structs on load/store/atomic
//!   with explicit `Aligned` memory access operands.
//! - Workgroup-shared pointers (`.shared`) track `{ slot_idx, byte_off_u32_id }` provenance
//!   across `gpu_shared_ptr` and `ptr_add` and lower directly to typed `Workgroup` array
//!   `OpAccessChain`s with no `ArrayStride` decoration (so explicit-layout extensions are
//!   not required).
//! - Structured control flow computes reverse-CFG post-dominators (`ipdom`) plus natural
//!   loops from `cfg.Cfg`, splitting header blocks / inserting continue trampolines when
//!   needed so `OpLoopMerge`, `OpSelectionMerge`, and `OpPhi` satisfy SPIR-V 1.6 rules.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const gpu_uniformity = @import("../../gpu_uniformity.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const GpuBuiltin = ir.GpuBuiltin;
const GpuBarrierKind = ir.GpuBarrierKind;
const GpuSubgroupOp = ir.GpuSubgroupOp;
const GpuAtomicOp = ir.GpuAtomicOp;
const Cfg = cfg_mod.Cfg;
const LoopId = cfg_mod.LoopId;

/// Errors returned when lowering a ZestSSA function to SPIR-V 1.6 fails.
pub const EmitError = error{
    Unsupported,
    InvalidPushConstantOffset,
} || gpu_uniformity.UniformityError;

/// Compute pipeline metadata governing the emitted SPIR-V 1.6 entry point.
pub const EmitOptions = struct {
    /// Workgroup dimensions emitted in `OpExecutionMode LocalSize`.
    workgroup_size: [3]u32,
    /// Size in bytes of the push-constant root block (must be a multiple of 4 when > 0).
    push_const_size: u32,
    /// UTF-8 entry point name emitted in `OpEntryPoint`.
    entry_name: []const u8 = "main",
    /// Enables static 3-point uniformity checking before emitting SPIR-V.
    check_uniformity: bool = true,
    /// Optional diagnostic output receiving a static reason string on `error.Unsupported`.
    why_out: ?*?[]const u8 = null,
};

// SPIR-V 1.6 binary constants (cross-checked against `src/codegen/spirv/spec.zig`).
const spv_magic: u32 = 0x07230203;
const spv_version_1_6: u32 = 0x00010600;
const spv_generator: u32 = 0x00000000;

const Op = enum(u16) {
    undef = 1,
    ext_inst_import = 11,
    ext_inst = 12,
    memory_model = 14,
    entry_point = 15,
    execution_mode = 16,
    capability = 17,
    type_void = 19,
    type_bool = 20,
    type_int = 21,
    type_float = 22,
    type_vector = 23,
    type_array = 28,
    type_struct = 30,
    type_pointer = 32,
    type_function = 33,
    constant_true = 41,
    constant_false = 42,
    constant = 43,
    function = 54,
    function_end = 56,
    variable = 59,
    load = 61,
    store = 62,
    access_chain = 65,
    decorate = 71,
    member_decorate = 72,
    copy_object = 83,
    convert_f_to_u = 109,
    convert_f_to_s = 110,
    convert_s_to_f = 111,
    convert_u_to_f = 112,
    u_convert = 113,
    s_convert = 114,
    f_convert = 115,
    convert_u_to_ptr = 120,
    bitcast = 124,
    s_negate = 126,
    f_negate = 127,
    i_add = 128,
    f_add = 129,
    i_sub = 130,
    f_sub = 131,
    i_mul = 132,
    f_mul = 133,
    u_div = 134,
    s_div = 135,
    f_div = 136,
    u_mod = 137,
    s_rem = 138,
    ordered = 162,
    unordered = 163,
    logical_equal = 164,
    logical_not_equal = 165,
    logical_or = 166,
    logical_and = 167,
    logical_not = 168,
    select = 169,
    i_equal = 170,
    i_not_equal = 171,
    u_greater_than = 172,
    s_greater_than = 173,
    u_greater_than_equal = 174,
    s_greater_than_equal = 175,
    u_less_than = 176,
    s_less_than = 177,
    u_less_than_equal = 178,
    s_less_than_equal = 179,
    f_ord_equal = 180,
    f_unord_equal = 181,
    f_ord_not_equal = 182,
    f_unord_not_equal = 183,
    f_ord_less_than = 184,
    f_unord_less_than = 185,
    f_ord_greater_than = 186,
    f_unord_greater_than = 187,
    f_ord_less_than_equal = 188,
    f_unord_less_than_equal = 189,
    f_ord_greater_than_equal = 190,
    f_unord_greater_than_equal = 191,
    shift_right_logical = 194,
    shift_right_arithmetic = 195,
    shift_left_logical = 196,
    bitwise_or = 197,
    bitwise_xor = 198,
    bitwise_and = 199,
    bit_not = 200,
    control_barrier = 224,
    atomic_exchange = 229,
    atomic_i_add = 234,
    atomic_u_min = 237,
    atomic_u_max = 239,
    phi = 245,
    loop_merge = 246,
    selection_merge = 247,
    label = 248,
    branch = 249,
    branch_conditional = 250,
    @"switch" = 251,
    @"return" = 253,
    @"unreachable" = 255,
    group_non_uniform_broadcast_first = 338,
    group_non_uniform_i_add = 349,
    group_non_uniform_f_add = 350,
    group_non_uniform_f_min = 355,
    group_non_uniform_s_max = 356,
    group_non_uniform_u_max = 357,
    group_non_uniform_f_max = 358,
};

const Cap = struct {
    const shader: u32 = 1;
    const float64: u32 = 10;
    const int64: u32 = 11;
    const int64_atomics: u32 = 12;
    const int16: u32 = 22;
    const int8: u32 = 39;
    const group_non_uniform: u32 = 61;
    const group_non_uniform_arithmetic: u32 = 63;
    const group_non_uniform_ballot: u32 = 64;
    const storage_buffer_16bit_access: u32 = 4433;
    const storage_buffer_8bit_access: u32 = 4448;
    const physical_storage_buffer_addresses: u32 = 5347;
};

const StorageClass = struct {
    const input: u32 = 1;
    const workgroup: u32 = 4;
    const push_constant: u32 = 9;
    const physical_storage_buffer: u32 = 5349;
};

const Decoration = struct {
    const block: u32 = 2;
    const array_stride: u32 = 6;
    const built_in: u32 = 11;
    const offset: u32 = 35;
};

const BuiltIn = struct {
    const num_workgroups: u32 = 24;
    const workgroup_size: u32 = 25;
    const workgroup_id: u32 = 26;
    const local_invocation_id: u32 = 27;
    const global_invocation_id: u32 = 28;
    const subgroup_size: u32 = 36;
    const num_subgroups: u32 = 38;
    const subgroup_id: u32 = 40;
    const subgroup_local_invocation_id: u32 = 41;
};

const Scope = struct {
    const device: u32 = 1;
    const workgroup: u32 = 2;
    const subgroup: u32 = 3;
};

const MemSem = struct {
    const none: u32 = 0;
    const acquire_release: u32 = 0x08;
    const subgroup_memory: u32 = 0x80;
    const workgroup_memory: u32 = 0x100;
};

const MemAccess = struct {
    const @"volatile": u32 = 0x01;
    const aligned: u32 = 0x02;
};

const GlslOp = struct {
    const f_abs: u32 = 4;
    const exp: u32 = 27;
    const sqrt: u32 = 31;
    const f_min: u32 = 37;
    const f_max: u32 = 40;
    const fma: u32 = 50;
};

const execution_model_gl_compute: u32 = 5;
const addressing_model_psb64: u32 = 5348;
const memory_model_glsl450: u32 = 1;
const execution_mode_local_size: u32 = 17;
const group_op_reduce: u32 = 0;

/// Provenance attached to every `.ptr` SSA value so loads/stores/atomics choose the
/// right SPIR-V storage class without storing `Workgroup` pointers in `u64`.
const PtrOrigin = union(enum) {
    none,
    global,
    shared: struct {
        slot_idx: u32,
        byte_off_id: u32,
    },
};

const PtrTypeKey = struct {
    storage_class: u32,
    pointee_ty: u32,
};

const ConstKey = struct {
    ty_id: u32,
    bits: u64,
};

const BuiltinVecKind = enum(u8) {
    global_id,
    group_id,
    local_id,
    workgroup_size,
    num_workgroups,
};

const BuiltinScalarKind = enum(u8) {
    subgroup_lane_id,
    subgroup_size,
    subgroup_id,
    num_subgroups,
};

const PsbStructIds = struct {
    struct_ty: u32,
    ptr_struct_ty: u32,
    ptr_elem_ty: u32,
};

const SharedSlotVars = struct {
    var_id: u32,
    elem_ty: ScalarType,
    elem_spv_ty: u32,
    elem_bytes: u32,
    ptr_wg_elem_ty: u32,
};

const LoopEmitInfo = struct {
    merge_bb: BlockId,
    /// Block ID listed in `OpLoopMerge`'s Continue Target operand.
    cont_spv_label: u32,
    /// Latch block whose backedge jumps to `header`.
    latch_bb: BlockId,
    /// True when the loop header's terminator does not exit to `merge_bb`, so we split
    /// the header into a pure `OpLoopMerge; OpBranch %body_label` block followed by `%body_label`.
    split_header: bool,
    header_body_label: u32,
    /// Synthetic continue trampoline block emitted immediately after `latch_bb` (0 if none).
    cont_tramp_label: u32,
};

const PhiEdge = struct {
    pred_label: u32,
    val_inst: InstId,
};

/// Internal builder holding flat SPIR-V section buffers and deduplicated type/constant caches.
const Emitter = struct {
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    opts: EmitOptions,

    next_id: u32 = 1,

    // Output section buffers (concatenated at assembly time).
    decorations: std.ArrayListUnmanaged(u32) = .empty,
    types: std.ArrayListUnmanaged(u32) = .empty,
    body: std.ArrayListUnmanaged(u32) = .empty,
    interface_vars: std.ArrayListUnmanaged(u32) = .empty,

    // Lazy capability flags (mandatory: Shader, Int64, PhysicalStorageBufferAddresses).
    need_float64: bool = false,
    need_int8: bool = false,
    need_int16: bool = false,
    need_int64_atomics: bool = false,
    need_sb8: bool = false,
    need_sb16: bool = false,
    need_gnu: bool = false,
    need_gnu_arith: bool = false,
    need_gnu_ballot: bool = false,
    glsl_ext_id: u32 = 0,

    // Cached core types.
    ty_void: u32 = 0,
    ty_bool: u32 = 0,
    ty_i8: u32 = 0,
    ty_i16: u32 = 0,
    ty_i32: u32 = 0,
    ty_i64: u32 = 0,
    ty_f32: u32 = 0,
    ty_f64: u32 = 0,
    ty_v3u32: u32 = 0,
    ty_fn_void: u32 = 0,

    // Cached interface variables.
    pc_var: u32 = 0,
    pc_ptr_u32: u32 = 0,
    builtin_vec_vars: [5]u32 = @splat(0),
    builtin_scalar_vars: [4]u32 = @splat(0),

    ptr_types: std.AutoHashMapUnmanaged(PtrTypeKey, u32) = .empty,
    consts: std.AutoHashMapUnmanaged(ConstKey, u32) = .empty,
    psb_structs: std.AutoHashMapUnmanaged(u32, PsbStructIds) = .empty,
    shared_vars: []SharedSlotVars = &.{},

    // Pre-allocated IDs and provenance tables indexed by ZestSSA `InstId` / `BlockId`.
    val_ids: []u32 = &.{},
    ptr_origins: []PtrOrigin = &.{},
    block_labels: []u32 = &.{},
    ipdom: []u32 = &.{},
    loop_info: []LoopEmitInfo = &.{},
    claimed_merge_blocks: []bool = &.{},

    // Per-block incoming phi edges for ZestSSA block parameters (flat table of lists).
    phi_edges: []std.ArrayListUnmanaged(PhiEdge) = &.{},

    fn deinit(self: *Emitter) void {
        self.decorations.deinit(self.gpa);
        self.types.deinit(self.gpa);
        self.body.deinit(self.gpa);
        self.interface_vars.deinit(self.gpa);
        self.ptr_types.deinit(self.gpa);
        self.consts.deinit(self.gpa);
        self.psb_structs.deinit(self.gpa);
        if (self.shared_vars.len > 0) self.gpa.free(self.shared_vars);
        if (self.val_ids.len > 0) self.gpa.free(self.val_ids);
        if (self.ptr_origins.len > 0) self.gpa.free(self.ptr_origins);
        if (self.block_labels.len > 0) self.gpa.free(self.block_labels);
        if (self.ipdom.len > 0) self.gpa.free(self.ipdom);
        if (self.loop_info.len > 0) self.gpa.free(self.loop_info);
        if (self.claimed_merge_blocks.len > 0) self.gpa.free(self.claimed_merge_blocks);
        for (self.phi_edges) |*list| list.deinit(self.gpa);
        if (self.phi_edges.len > 0) self.gpa.free(self.phi_edges);
    }

    fn allocId(self: *Emitter) u32 {
        const id = self.next_id;
        self.next_id += 1;
        return id;
    }

    fn emitOp(self: *Emitter, buf: *std.ArrayListUnmanaged(u32), op: Op, ops: []const u32) Allocator.Error!void {
        const wc: u32 = @intCast(ops.len + 1);
        try buf.ensureUnusedCapacity(self.gpa, wc);
        buf.appendAssumeCapacity((wc << 16) | @intFromEnum(op));
        buf.appendSliceAssumeCapacity(ops);
    }

    fn emitOpStr(self: *Emitter, buf: *std.ArrayListUnmanaged(u32), op: Op, prefix: []const u32, text: []const u8, suffix: []const u32) Allocator.Error!void {
        const str_words = (text.len + 4) / 4;
        const wc: u32 = @intCast(1 + prefix.len + str_words + suffix.len);
        try buf.ensureUnusedCapacity(self.gpa, wc);
        buf.appendAssumeCapacity((wc << 16) | @intFromEnum(op));
        buf.appendSliceAssumeCapacity(prefix);
        var w_idx: usize = 0;
        while (w_idx < str_words) : (w_idx += 1) {
            var word: u32 = 0;
            const base = w_idx * 4;
            for (0..4) |b| {
                const pos = base + b;
                if (pos < text.len) {
                    word |= @as(u32, text[pos]) << @intCast(b * 8);
                }
            }
            buf.appendAssumeCapacity(word);
        }
        buf.appendSliceAssumeCapacity(suffix);
    }

    fn ensureGlslExt(self: *Emitter) u32 {
        if (self.glsl_ext_id == 0) {
            self.glsl_ext_id = self.allocId();
        }
        return self.glsl_ext_id;
    }

    fn getVoidType(self: *Emitter) Allocator.Error!u32 {
        if (self.ty_void == 0) {
            self.ty_void = self.allocId();
            try self.emitOp(&self.types, .type_void, &.{self.ty_void});
        }
        return self.ty_void;
    }

    fn getBoolType(self: *Emitter) Allocator.Error!u32 {
        if (self.ty_bool == 0) {
            self.ty_bool = self.allocId();
            try self.emitOp(&self.types, .type_bool, &.{self.ty_bool});
        }
        return self.ty_bool;
    }

    fn getIntType(self: *Emitter, bits: u16) EmitError!u32 {
        return switch (bits) {
            8 => blk: {
                if (self.ty_i8 == 0) {
                    self.need_int8 = true;
                    self.ty_i8 = self.allocId();
                    try self.emitOp(&self.types, .type_int, &.{ self.ty_i8, 8, 0 });
                }
                break :blk self.ty_i8;
            },
            16 => blk: {
                if (self.ty_i16 == 0) {
                    self.need_int16 = true;
                    self.ty_i16 = self.allocId();
                    try self.emitOp(&self.types, .type_int, &.{ self.ty_i16, 16, 0 });
                }
                break :blk self.ty_i16;
            },
            32 => blk: {
                if (self.ty_i32 == 0) {
                    self.ty_i32 = self.allocId();
                    try self.emitOp(&self.types, .type_int, &.{ self.ty_i32, 32, 0 });
                }
                break :blk self.ty_i32;
            },
            64 => blk: {
                if (self.ty_i64 == 0) {
                    self.ty_i64 = self.allocId();
                    try self.emitOp(&self.types, .type_int, &.{ self.ty_i64, 64, 0 });
                }
                break :blk self.ty_i64;
            },
            else => error.Unsupported,
        };
    }

    fn getFloatType(self: *Emitter, bits: u16) EmitError!u32 {
        return switch (bits) {
            32 => blk: {
                if (self.ty_f32 == 0) {
                    self.ty_f32 = self.allocId();
                    try self.emitOp(&self.types, .type_float, &.{ self.ty_f32, 32 });
                }
                break :blk self.ty_f32;
            },
            64 => blk: {
                if (self.ty_f64 == 0) {
                    self.need_float64 = true;
                    self.ty_f64 = self.allocId();
                    try self.emitOp(&self.types, .type_float, &.{ self.ty_f64, 64 });
                }
                break :blk self.ty_f64;
            },
            else => error.Unsupported,
        };
    }

    fn getScalarType(self: *Emitter, ty: ScalarType) EmitError!u32 {
        return switch (ty) {
            .void => try self.getVoidType(),
            .i1 => try self.getBoolType(),
            .i8 => try self.getIntType(8),
            .i16 => try self.getIntType(16),
            .i32 => try self.getIntType(32),
            .i64, .ptr => try self.getIntType(64),
            .f32 => try self.getFloatType(32),
            .f64 => try self.getFloatType(64),
            .i128, .v128, .v256 => error.Unsupported,
        };
    }

    fn getVec3U32Type(self: *Emitter) EmitError!u32 {
        if (self.ty_v3u32 == 0) {
            const u32_ty = try self.getIntType(32);
            self.ty_v3u32 = self.allocId();
            try self.emitOp(&self.types, .type_vector, &.{ self.ty_v3u32, u32_ty, 3 });
        }
        return self.ty_v3u32;
    }

    fn getVoidFnType(self: *Emitter) Allocator.Error!u32 {
        if (self.ty_fn_void == 0) {
            const v = try self.getVoidType();
            self.ty_fn_void = self.allocId();
            try self.emitOp(&self.types, .type_function, &.{ self.ty_fn_void, v });
        }
        return self.ty_fn_void;
    }

    fn getPtrType(self: *Emitter, storage_class: u32, pointee_ty: u32) Allocator.Error!u32 {
        const key: PtrTypeKey = .{ .storage_class = storage_class, .pointee_ty = pointee_ty };
        if (self.ptr_types.get(key)) |id| return id;
        const id = self.allocId();
        try self.emitOp(&self.types, .type_pointer, &.{ id, storage_class, pointee_ty });
        try self.ptr_types.put(self.gpa, key, id);
        return id;
    }

    fn getConstBool(self: *Emitter, val: bool) Allocator.Error!u32 {
        const ty_id = try self.getBoolType();
        const bits: u64 = @intFromBool(val);
        const key: ConstKey = .{ .ty_id = ty_id, .bits = bits };
        if (self.consts.get(key)) |id| return id;
        const id = self.allocId();
        try self.emitOp(&self.types, if (val) .constant_true else .constant_false, &.{ ty_id, id });
        try self.consts.put(self.gpa, key, id);
        return id;
    }

    fn getConstU32(self: *Emitter, val: u32) EmitError!u32 {
        const ty_id = try self.getIntType(32);
        return self.getConstScalarBits(ty_id, 32, val);
    }

    fn getConstU64(self: *Emitter, val: u64) EmitError!u32 {
        const ty_id = try self.getIntType(64);
        return self.getConstScalarBits(ty_id, 64, val);
    }

    fn getConstScalarBits(self: *Emitter, ty_id: u32, bits: u16, raw: u64) Allocator.Error!u32 {
        const masked: u64 = if (bits >= 64) raw else raw & ((@as(u64, 1) << @intCast(bits)) - 1);
        const key: ConstKey = .{ .ty_id = ty_id, .bits = masked };
        if (self.consts.get(key)) |id| return id;
        const id = self.allocId();
        if (bits > 32) {
            try self.emitOp(&self.types, .constant, &.{ ty_id, id, @truncate(masked), @truncate(masked >> 32) });
        } else {
            try self.emitOp(&self.types, .constant, &.{ ty_id, id, @truncate(masked) });
        }
        try self.consts.put(self.gpa, key, id);
        return id;
    }

    fn getConstForType(self: *Emitter, ty: ScalarType, raw: u64) EmitError!u32 {
        if (ty == .i1) return self.getConstBool((raw & 1) != 0);
        const ty_id = try self.getScalarType(ty);
        const bits = ty.bitSize(self.func.target);
        return self.getConstScalarBits(ty_id, bits, raw);
    }

    /// Returns a `Block`-decorated single-member `PhysicalStorageBuffer` struct `{ elem_ty }`
    /// so every `OpConvertUToPtr` satisfies Vulkan's `PhysicalStorageBuffer64` layout rule.
    fn getPsbStruct(self: *Emitter, elem_ty: ScalarType) EmitError!PsbStructIds {
        const mem_ty: ScalarType = if (elem_ty == .i1) .i8 else if (elem_ty == .ptr) .i64 else elem_ty;
        if (mem_ty == .i8) self.need_sb8 = true;
        if (mem_ty == .i16) self.need_sb16 = true;
        const elem_spv_ty = try self.getScalarType(mem_ty);
        if (self.psb_structs.get(elem_spv_ty)) |cached| return cached;

        const struct_ty = self.allocId();
        try self.emitOp(&self.types, .type_struct, &.{ struct_ty, elem_spv_ty });
        try self.emitOp(&self.decorations, .decorate, &.{ struct_ty, Decoration.block });
        try self.emitOp(&self.decorations, .member_decorate, &.{ struct_ty, 0, Decoration.offset, 0 });
        const ptr_struct_ty = try self.getPtrType(StorageClass.physical_storage_buffer, struct_ty);
        const ptr_elem_ty = try self.getPtrType(StorageClass.physical_storage_buffer, elem_spv_ty);
        const ids: PsbStructIds = .{
            .struct_ty = struct_ty,
            .ptr_struct_ty = ptr_struct_ty,
            .ptr_elem_ty = ptr_elem_ty,
        };
        try self.psb_structs.put(self.gpa, elem_spv_ty, ids);
        return ids;
    }

    fn ensurePushConstVar(self: *Emitter) EmitError!void {
        if (self.pc_var != 0) return;
        if (self.opts.push_const_size == 0 or (self.opts.push_const_size % 4) != 0) {
            return error.InvalidPushConstantOffset;
        }
        const u32_ty = try self.getIntType(32);
        const arr_len = try self.getConstU32(self.opts.push_const_size / 4);
        const arr_ty = self.allocId();
        try self.emitOp(&self.types, .type_array, &.{ arr_ty, u32_ty, arr_len });
        try self.emitOp(&self.decorations, .decorate, &.{ arr_ty, Decoration.array_stride, 4 });

        const struct_ty = self.allocId();
        try self.emitOp(&self.types, .type_struct, &.{ struct_ty, arr_ty });
        try self.emitOp(&self.decorations, .decorate, &.{ struct_ty, Decoration.block });
        try self.emitOp(&self.decorations, .member_decorate, &.{ struct_ty, 0, Decoration.offset, 0 });

        const ptr_struct = try self.getPtrType(StorageClass.push_constant, struct_ty);
        self.pc_ptr_u32 = try self.getPtrType(StorageClass.push_constant, u32_ty);
        self.pc_var = self.allocId();
        try self.emitOp(&self.types, .variable, &.{ ptr_struct, self.pc_var, StorageClass.push_constant });
        try self.interface_vars.append(self.gpa, self.pc_var);
    }

    fn loadPushConstU32Into(self: *Emitter, word_idx: u32, dst_id: u32) EmitError!void {
        try self.ensurePushConstVar();
        const u32_ty = try self.getIntType(32);
        const c0 = try self.getConstU32(0);
        const c_idx = try self.getConstU32(word_idx);
        const ptr_id = self.allocId();
        try self.emitOp(&self.body, .access_chain, &.{ self.pc_ptr_u32, ptr_id, self.pc_var, c0, c_idx });
        try self.emitOp(&self.body, .load, &.{ u32_ty, dst_id, ptr_id });
    }

    fn loadPushConstU32(self: *Emitter, word_idx: u32) EmitError!u32 {
        const val_id = self.allocId();
        try self.loadPushConstU32Into(word_idx, val_id);
        return val_id;
    }

    fn ensureBuiltinVecVar(self: *Emitter, kind: BuiltinVecKind, built_in: u32) EmitError!u32 {
        const idx = @intFromEnum(kind);
        if (self.builtin_vec_vars[idx] != 0) return self.builtin_vec_vars[idx];
        const v3_ty = try self.getVec3U32Type();
        const ptr_v3 = try self.getPtrType(StorageClass.input, v3_ty);
        const var_id = self.allocId();
        try self.emitOp(&self.decorations, .decorate, &.{ var_id, Decoration.built_in, built_in });
        try self.emitOp(&self.types, .variable, &.{ ptr_v3, var_id, StorageClass.input });
        try self.interface_vars.append(self.gpa, var_id);
        self.builtin_vec_vars[idx] = var_id;
        return var_id;
    }

    fn ensureBuiltinScalarVar(self: *Emitter, kind: BuiltinScalarKind, built_in: u32) EmitError!u32 {
        const idx = @intFromEnum(kind);
        if (self.builtin_scalar_vars[idx] != 0) return self.builtin_scalar_vars[idx];
        const u32_ty = try self.getIntType(32);
        const ptr_u32 = try self.getPtrType(StorageClass.input, u32_ty);
        const var_id = self.allocId();
        try self.emitOp(&self.decorations, .decorate, &.{ var_id, Decoration.built_in, built_in });
        try self.emitOp(&self.types, .variable, &.{ ptr_u32, var_id, StorageClass.input });
        try self.interface_vars.append(self.gpa, var_id);
        self.builtin_scalar_vars[idx] = var_id;
        return var_id;
    }

    fn ensureSharedVar(self: *Emitter, slot_idx: u32) EmitError!SharedSlotVars {
        if (self.shared_vars[slot_idx].var_id != 0) return self.shared_vars[slot_idx];
        const slot = self.func.gpu_shared_slots.items[slot_idx];
        const store_ty: ScalarType = switch (slot.elem_ty) {
            .i8, .i16, .i32, .i64, .f32, .f64 => slot.elem_ty,
            .ptr => .i64,
            else => return self.fail("emit_inst_op"),
        };
        const elem_spv_ty = try self.getScalarType(store_ty);
        const arr_len = try self.getConstU32(slot.len);
        const arr_ty = self.allocId();
        // Deliberately omit `ArrayStride`: Vulkan forbids it on `Workgroup` arrays without
        // `VK_KHR_workgroup_memory_explicit_layout`.
        try self.emitOp(&self.types, .type_array, &.{ arr_ty, elem_spv_ty, arr_len });
        const ptr_wg_arr = try self.getPtrType(StorageClass.workgroup, arr_ty);
        const ptr_wg_elem = try self.getPtrType(StorageClass.workgroup, elem_spv_ty);
        const var_id = self.allocId();
        try self.emitOp(&self.types, .variable, &.{ ptr_wg_arr, var_id, StorageClass.workgroup });
        try self.interface_vars.append(self.gpa, var_id);

        const info: SharedSlotVars = .{
            .var_id = var_id,
            .elem_ty = store_ty,
            .elem_spv_ty = elem_spv_ty,
            .elem_bytes = store_ty.byteSize(self.func.target),
            .ptr_wg_elem_ty = ptr_wg_elem,
        };
        self.shared_vars[slot_idx] = info;
        return info;
    }

    /// Computes `Workgroup` array element pointer from a byte offset.
    /// Callers (`lower_air.zig` and direct IR builders) must keep `byte_off_id` aligned
    /// to `info.elem_bytes`; `imm_off` alignment is verified directly here.
    fn emitSharedElemPtr(self: *Emitter, slot_idx: u32, byte_off_id: u32, imm_off: i32) EmitError!struct { ptr_id: u32, info: SharedSlotVars } {
        const info = try self.ensureSharedVar(slot_idx);
        if (imm_off != 0 and @rem(@as(i64, imm_off), @as(i64, info.elem_bytes)) != 0) {
            return error.Unsupported;
        }
        const u32_ty = try self.getIntType(32);
        var eff_off = byte_off_id;
        if (imm_off != 0) {
            const c_off = try self.getConstU32(@bitCast(imm_off));
            eff_off = self.allocId();
            try self.emitOp(&self.body, .i_add, &.{ u32_ty, eff_off, byte_off_id, c_off });
        }
        var idx_id = eff_off;
        if (info.elem_bytes > 1) {
            assert(std.math.isPowerOfTwo(info.elem_bytes));
            const shift = try self.getConstU32(@ctz(info.elem_bytes));
            idx_id = self.allocId();
            try self.emitOp(&self.body, .shift_right_logical, &.{ u32_ty, idx_id, eff_off, shift });
        }
        const ptr_id = self.allocId();
        try self.emitOp(&self.body, .access_chain, &.{ info.ptr_wg_elem_ty, ptr_id, info.var_id, idx_id });
        return .{ .ptr_id = ptr_id, .info = info };
    }

    fn emitPsbElemPtr(self: *Emitter, ptr_inst: InstId, imm_off: i32, elem_ty: ScalarType) EmitError!struct { ptr_id: u32, psb: PsbStructIds } {
        const psb = try self.getPsbStruct(elem_ty);
        var addr_id = self.val_ids[ptr_inst.index()];
        if (imm_off != 0) {
            const u64_ty = try self.getIntType(64);
            const c_off = try self.getConstU64(@bitCast(@as(i64, imm_off)));
            const sum = self.allocId();
            try self.emitOp(&self.body, .i_add, &.{ u64_ty, sum, addr_id, c_off });
            addr_id = sum;
        }
        const blk_ptr = self.allocId();
        try self.emitOp(&self.body, .convert_u_to_ptr, &.{ psb.ptr_struct_ty, blk_ptr, addr_id });
        const c0 = try self.getConstU32(0);
        const elem_ptr = self.allocId();
        try self.emitOp(&self.body, .access_chain, &.{ psb.ptr_elem_ty, elem_ptr, blk_ptr, c0 });
        return .{ .ptr_id = elem_ptr, .psb = psb };
    }

    fn emitBoolToIntInto(self: *Emitter, dst_ty: ScalarType, src_id: u32, signed: bool, dst_id: u32) EmitError!void {
        const dst_spv = try self.getScalarType(dst_ty);
        const bits = dst_ty.bitSize(self.func.target);
        const one_bits: u64 = if (signed) std.math.maxInt(u64) else 1;
        const c_true = try self.getConstScalarBits(dst_spv, bits, one_bits);
        const c_false = try self.getConstScalarBits(dst_spv, bits, 0);
        try self.emitOp(&self.body, .select, &.{ dst_spv, dst_id, src_id, c_true, c_false });
    }

    fn emitBoolToInt(self: *Emitter, dst_ty: ScalarType, src_id: u32, signed: bool) EmitError!u32 {
        const res = self.allocId();
        try self.emitBoolToIntInto(dst_ty, src_id, signed, res);
        return res;
    }

    fn emitInst(self: *Emitter, iid: InstId, cur_bb: BlockId, loop_of_hdr: ?*const LoopEmitInfo) EmitError!void {
        const inst = self.func.instConst(iid);
        const dst_id = self.val_ids[iid.index()];
        switch (inst.op) {
            .block_param => unreachable,
            .iconst => {
                // Constants are already materialized in `types` and bound directly in `val_ids`.
            },
            .fconst => {},
            .undef => {
                const ty_id = try self.getScalarType(inst.ty);
                try self.emitOp(&self.body, .undef, &.{ ty_id, dst_id });
            },
            .gpu_builtin => {
                const u32_ty = try self.getIntType(32);
                const b = inst.data.gpu_builtin;
                switch (b) {
                    .subgroup_lane_id => {
                        self.need_gnu = true;
                        const v = try self.ensureBuiltinScalarVar(.subgroup_lane_id, BuiltIn.subgroup_local_invocation_id);
                        try self.emitOp(&self.body, .load, &.{ u32_ty, dst_id, v });
                    },
                    .subgroup_size => {
                        self.need_gnu = true;
                        const v = try self.ensureBuiltinScalarVar(.subgroup_size, BuiltIn.subgroup_size);
                        try self.emitOp(&self.body, .load, &.{ u32_ty, dst_id, v });
                    },
                    .subgroup_id => {
                        self.need_gnu = true;
                        const v = try self.ensureBuiltinScalarVar(.subgroup_id, BuiltIn.subgroup_id);
                        try self.emitOp(&self.body, .load, &.{ u32_ty, dst_id, v });
                    },
                    .num_subgroups => {
                        self.need_gnu = true;
                        const v = try self.ensureBuiltinScalarVar(.num_subgroups, BuiltIn.num_subgroups);
                        try self.emitOp(&self.body, .load, &.{ u32_ty, dst_id, v });
                    },
                    else => {
                        const info: struct { kind: BuiltinVecKind, bi: u32, comp: u32 } = switch (b) {
                            .global_id_x => .{ .kind = .global_id, .bi = BuiltIn.global_invocation_id, .comp = 0 },
                            .global_id_y => .{ .kind = .global_id, .bi = BuiltIn.global_invocation_id, .comp = 1 },
                            .global_id_z => .{ .kind = .global_id, .bi = BuiltIn.global_invocation_id, .comp = 2 },
                            .group_id_x => .{ .kind = .group_id, .bi = BuiltIn.workgroup_id, .comp = 0 },
                            .group_id_y => .{ .kind = .group_id, .bi = BuiltIn.workgroup_id, .comp = 1 },
                            .group_id_z => .{ .kind = .group_id, .bi = BuiltIn.workgroup_id, .comp = 2 },
                            .local_id_x => .{ .kind = .local_id, .bi = BuiltIn.local_invocation_id, .comp = 0 },
                            .local_id_y => .{ .kind = .local_id, .bi = BuiltIn.local_invocation_id, .comp = 1 },
                            .local_id_z => .{ .kind = .local_id, .bi = BuiltIn.local_invocation_id, .comp = 2 },
                            .workgroup_size_x => .{ .kind = .workgroup_size, .bi = BuiltIn.workgroup_size, .comp = 0 },
                            .workgroup_size_y => .{ .kind = .workgroup_size, .bi = BuiltIn.workgroup_size, .comp = 1 },
                            .workgroup_size_z => .{ .kind = .workgroup_size, .bi = BuiltIn.workgroup_size, .comp = 2 },
                            .num_workgroups_x => .{ .kind = .num_workgroups, .bi = BuiltIn.num_workgroups, .comp = 0 },
                            .num_workgroups_y => .{ .kind = .num_workgroups, .bi = BuiltIn.num_workgroups, .comp = 1 },
                            .num_workgroups_z => .{ .kind = .num_workgroups, .bi = BuiltIn.num_workgroups, .comp = 2 },
                            else => unreachable,
                        };
                        const vec_var = try self.ensureBuiltinVecVar(info.kind, info.bi);
                        const ptr_u32 = try self.getPtrType(StorageClass.input, u32_ty);
                        const c_comp = try self.getConstU32(info.comp);
                        const comp_ptr = self.allocId();
                        try self.emitOp(&self.body, .access_chain, &.{ ptr_u32, comp_ptr, vec_var, c_comp });
                        try self.emitOp(&self.body, .load, &.{ u32_ty, dst_id, comp_ptr });
                    },
                }
            },
            .gpu_push_const => {
                const byte_off = inst.data.gpu_push_const;
                const elem_bytes = inst.ty.byteSize(self.func.target);
                if ((byte_off % 4) != 0 or elem_bytes > self.opts.push_const_size or byte_off > self.opts.push_const_size - elem_bytes) {
                    return error.InvalidPushConstantOffset;
                }
                const w0 = byte_off / 4;
                switch (inst.ty) {
                    .i32 => try self.loadPushConstU32Into(w0, dst_id),
                    .f32 => {
                        const raw = try self.loadPushConstU32(w0);
                        const f32_ty = try self.getFloatType(32);
                        try self.emitOp(&self.body, .bitcast, &.{ f32_ty, dst_id, raw });
                    },
                    .i64, .ptr, .f64 => {
                        const u64_ty = try self.getIntType(64);
                        const lo = try self.loadPushConstU32(w0);
                        const hi = try self.loadPushConstU32(w0 + 1);
                        const lo64 = self.allocId();
                        const hi64 = self.allocId();
                        const c32 = try self.getConstU32(32);
                        const hi_sh = self.allocId();
                        try self.emitOp(&self.body, .u_convert, &.{ u64_ty, lo64, lo });
                        try self.emitOp(&self.body, .u_convert, &.{ u64_ty, hi64, hi });
                        try self.emitOp(&self.body, .shift_left_logical, &.{ u64_ty, hi_sh, hi64, c32 });
                        if (inst.ty == .f64) {
                            const bits = self.allocId();
                            try self.emitOp(&self.body, .bitwise_or, &.{ u64_ty, bits, lo64, hi_sh });
                            const f64_ty = try self.getFloatType(64);
                            try self.emitOp(&self.body, .bitcast, &.{ f64_ty, dst_id, bits });
                        } else {
                            try self.emitOp(&self.body, .bitwise_or, &.{ u64_ty, dst_id, lo64, hi_sh });
                            if (inst.ty == .ptr) self.ptr_origins[iid.index()] = .global;
                        }
                    },
                    .i1 => {
                        // Mask to the low byte so adjacent push-constant fields sharing the 32-bit
                        // word can never flip a false `.i1` load to true.
                        const raw = try self.loadPushConstU32(w0);
                        const u32_ty = try self.getIntType(32);
                        const mask_ff = try self.getConstU32(0xFF);
                        const low_byte = self.allocId();
                        try self.emitOp(&self.body, .bitwise_and, &.{ u32_ty, low_byte, raw, mask_ff });
                        const bool_ty = try self.getBoolType();
                        const c0 = try self.getConstU32(0);
                        try self.emitOp(&self.body, .i_not_equal, &.{ bool_ty, dst_id, low_byte, c0 });
                    },
                    .i8, .i16 => {
                        const raw = try self.loadPushConstU32(w0);
                        const target_ty = try self.getScalarType(inst.ty);
                        try self.emitOp(&self.body, .u_convert, &.{ target_ty, dst_id, raw });
                    },
                    else => return self.fail("emit_inst_op"),
                }
            },
            .gpu_shared_ptr => {
                const slot_idx = inst.data.slot_off.slot.index();
                const info = try self.ensureSharedVar(slot_idx);
                if ((inst.data.slot_off.off % info.elem_bytes) != 0) return error.Unsupported;
                const off_id = try self.getConstU32(inst.data.slot_off.off);
                self.ptr_origins[iid.index()] = .{
                    .shared = .{ .slot_idx = slot_idx, .byte_off_id = off_id },
                };
            },
            .ptr_add => {
                const base_origin = self.ptr_origins[inst.data.bin.a.index()];
                switch (base_origin) {
                    .shared => |sh| {
                        const u32_ty = try self.getIntType(32);
                        const delta_id = self.val_ids[inst.data.bin.b.index()];
                        const delta_ty = self.func.instConst(inst.data.bin.b).ty;
                        const delta_u32 = if (delta_ty == .i32) delta_id else blk: {
                            const t = self.allocId();
                            try self.emitOp(&self.body, .u_convert, &.{ u32_ty, t, delta_id });
                            break :blk t;
                        };
                        const sum_off = self.allocId();
                        try self.emitOp(&self.body, .i_add, &.{ u32_ty, sum_off, sh.byte_off_id, delta_u32 });
                        self.ptr_origins[iid.index()] = .{
                            .shared = .{ .slot_idx = sh.slot_idx, .byte_off_id = sum_off },
                        };
                    },
                    .global, .none => {
                        const u64_ty = try self.getIntType(64);
                        try self.emitOp(&self.body, .i_add, &.{
                            u64_ty,
                            dst_id,
                            self.val_ids[inst.data.bin.a.index()],
                            self.val_ids[inst.data.bin.b.index()],
                        });
                        self.ptr_origins[iid.index()] = .global;
                    },
                }
            },
            .load => {
                const ld = inst.data.load;
                if (ld.flags.is_atomic) return error.Unsupported;
                const origin = self.ptr_origins[ld.ptr.index()];
                const is_shared = ld.flags.addr_space == .shared or origin == .shared;
                if (is_shared) {
                    if (origin != .shared) return self.fail("ld_shared_origin");
                    const sh = origin.shared;
                    const ep = try self.emitSharedElemPtr(sh.slot_idx, sh.byte_off_id, ld.off);
                    if (inst.ty == .i1) {
                        if (ep.info.elem_bytes != 1) return error.Unsupported;
                        const tmp = self.allocId();
                        if (ld.flags.is_volatile) {
                            try self.emitOp(&self.body, .load, &.{ ep.info.elem_spv_ty, tmp, ep.ptr_id, MemAccess.@"volatile" });
                        } else {
                            try self.emitOp(&self.body, .load, &.{ ep.info.elem_spv_ty, tmp, ep.ptr_id });
                        }
                        const c0 = try self.getConstScalarBits(ep.info.elem_spv_ty, 8, 0);
                        try self.emitOp(&self.body, .i_not_equal, &.{ try self.getBoolType(), dst_id, tmp, c0 });
                    } else if (inst.ty == ep.info.elem_ty or (inst.ty == .ptr and ep.info.elem_ty == .i64)) {
                        if (ld.flags.is_volatile) {
                            try self.emitOp(&self.body, .load, &.{ ep.info.elem_spv_ty, dst_id, ep.ptr_id, MemAccess.@"volatile" });
                        } else {
                            try self.emitOp(&self.body, .load, &.{ ep.info.elem_spv_ty, dst_id, ep.ptr_id });
                        }
                        if (inst.ty == .ptr) self.ptr_origins[iid.index()] = .global;
                    } else if (inst.ty.byteSize(self.func.target) == ep.info.elem_bytes) {
                        const tmp = self.allocId();
                        if (ld.flags.is_volatile) {
                            try self.emitOp(&self.body, .load, &.{ ep.info.elem_spv_ty, tmp, ep.ptr_id, MemAccess.@"volatile" });
                        } else {
                            try self.emitOp(&self.body, .load, &.{ ep.info.elem_spv_ty, tmp, ep.ptr_id });
                        }
                        const dst_ty = try self.getScalarType(inst.ty);
                        try self.emitOp(&self.body, .bitcast, &.{ dst_ty, dst_id, tmp });
                    } else {
                        return self.fail("ld_shared_ty");
                    }
                } else {
                    const ep = try self.emitPsbElemPtr(ld.ptr, ld.off, inst.ty);
                    var access: u32 = MemAccess.aligned;
                    if (ld.flags.is_volatile) access |= MemAccess.@"volatile";
                    const align_bytes = ld.flags.alignment();
                    if (inst.ty == .i1) {
                        const i8_ty = try self.getIntType(8);
                        const tmp = self.allocId();
                        try self.emitOp(&self.body, .load, &.{ i8_ty, tmp, ep.ptr_id, access, align_bytes });
                        const c0 = try self.getConstScalarBits(i8_ty, 8, 0);
                        try self.emitOp(&self.body, .i_not_equal, &.{ try self.getBoolType(), dst_id, tmp, c0 });
                    } else {
                        const dst_ty = try self.getScalarType(inst.ty);
                        try self.emitOp(&self.body, .load, &.{ dst_ty, dst_id, ep.ptr_id, access, align_bytes });
                        if (inst.ty == .ptr) self.ptr_origins[iid.index()] = .global;
                    }
                }
            },
            .store => {
                const st = inst.data.store;
                if (st.flags.is_atomic) return error.Unsupported;
                if (self.ptr_origins[st.val.index()] == .shared) return self.fail("st_val_shared");
                const val_ty = self.func.instConst(st.val).ty;
                const val_id = self.val_ids[st.val.index()];
                const origin = self.ptr_origins[st.ptr.index()];
                const is_shared = st.flags.addr_space == .shared or origin == .shared;
                if (is_shared) {
                    if (origin != .shared) return self.fail("st_shared_origin");
                    const sh = origin.shared;
                    const ep = try self.emitSharedElemPtr(sh.slot_idx, sh.byte_off_id, st.off);
                    var store_val = val_id;
                    if (val_ty == .i1) {
                        if (ep.info.elem_bytes != 1) return error.Unsupported;
                        store_val = try self.emitBoolToInt(.i8, val_id, false);
                    } else if (val_ty != ep.info.elem_ty and !(val_ty == .ptr and ep.info.elem_ty == .i64)) {
                        if (val_ty.byteSize(self.func.target) != ep.info.elem_bytes) return self.fail("st_shared_sz");
                        store_val = self.allocId();
                        try self.emitOp(&self.body, .bitcast, &.{ ep.info.elem_spv_ty, store_val, val_id });
                    }
                    if (st.flags.is_volatile) {
                        try self.emitOp(&self.body, .store, &.{ ep.ptr_id, store_val, MemAccess.@"volatile" });
                    } else {
                        try self.emitOp(&self.body, .store, &.{ ep.ptr_id, store_val });
                    }
                } else {
                    const ep = try self.emitPsbElemPtr(st.ptr, st.off, val_ty);
                    var access: u32 = MemAccess.aligned;
                    if (st.flags.is_volatile) access |= MemAccess.@"volatile";
                    const align_bytes = st.flags.alignment();
                    const store_val = if (val_ty == .i1)
                        try self.emitBoolToInt(.i8, val_id, false)
                    else
                        val_id;
                    try self.emitOp(&self.body, .store, &.{ ep.ptr_id, store_val, access, align_bytes });
                }
            },
            .gpu_barrier => {
                const kind: GpuBarrierKind = inst.data.gpu_barrier;
                const exec_scope = try self.getConstU32(switch (kind) {
                    .workgroup => Scope.workgroup,
                    .subgroup => Scope.subgroup,
                });
                const mem_scope = exec_scope;
                const sem = try self.getConstU32(switch (kind) {
                    .workgroup => MemSem.acquire_release | MemSem.workgroup_memory,
                    .subgroup => MemSem.acquire_release | MemSem.subgroup_memory,
                });
                try self.emitOp(&self.body, .control_barrier, &.{ exec_scope, mem_scope, sem });
            },
            .gpu_subgroup => {
                const sg = inst.data.gpu_subgroup;
                const ty_id = try self.getScalarType(inst.ty);
                const sg_scope = try self.getConstU32(Scope.subgroup);
                const src_id = self.val_ids[sg.a.index()];
                self.need_gnu = true;
                switch (sg.op) {
                    .broadcast_first => {
                        self.need_gnu_ballot = true;
                        try self.emitOp(&self.body, .group_non_uniform_broadcast_first, &.{ ty_id, dst_id, sg_scope, src_id });
                    },
                    .fadd, .iadd, .fmax, .fmin, .smax, .umax => {
                        self.need_gnu_arith = true;
                        const op: Op = switch (sg.op) {
                            .fadd => .group_non_uniform_f_add,
                            .iadd => .group_non_uniform_i_add,
                            .fmax => .group_non_uniform_f_max,
                            .fmin => .group_non_uniform_f_min,
                            .smax => .group_non_uniform_s_max,
                            .umax => .group_non_uniform_u_max,
                            .broadcast_first => unreachable,
                        };
                        try self.emitOp(&self.body, op, &.{ ty_id, dst_id, sg_scope, group_op_reduce, src_id });
                    },
                }
            },
            .gpu_atomic => {
                const at = inst.data.gpu_atomic;
                if (inst.ty == .i64) self.need_int64_atomics = true;
                const ty_id = try self.getScalarType(inst.ty);
                const val_id = self.val_ids[at.val.index()];
                const origin = self.ptr_origins[at.ptr.index()];
                const is_shared = at.flags.addr_space == .shared or origin == .shared;
                const ptr_id = if (is_shared) blk: {
                    if (origin != .shared) return error.Unsupported;
                    const ep = try self.emitSharedElemPtr(origin.shared.slot_idx, origin.shared.byte_off_id, 0);
                    if (ep.info.elem_ty != inst.ty) return error.Unsupported;
                    break :blk ep.ptr_id;
                } else (try self.emitPsbElemPtr(at.ptr, 0, inst.ty)).ptr_id;
                const mem_scope = try self.getConstU32(if (is_shared) Scope.workgroup else Scope.device);
                const sem = try self.getConstU32(MemSem.none);
                const spv_op: Op = switch (at.op) {
                    .add => .atomic_i_add,
                    .min => .atomic_u_min,
                    .max => .atomic_u_max,
                    .xchg => .atomic_exchange,
                };
                try self.emitOp(&self.body, spv_op, &.{ ty_id, dst_id, ptr_id, mem_scope, sem, val_id });
            },
            .add, .sub, .mul, .div_u, .div_s, .rem_u, .rem_s, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s, .fadd, .fsub, .fmul, .fdiv => {
                const ty_id = try self.getScalarType(inst.ty);
                const a_id = self.val_ids[inst.data.bin.a.index()];
                const b_id = self.val_ids[inst.data.bin.b.index()];
                if (inst.ty == .i1) {
                    const op: Op = switch (inst.op) {
                        .bit_and => .logical_and,
                        .bit_or => .logical_or,
                        .bit_xor, .add, .sub => .logical_not_equal,
                        .mul => .logical_and,
                        else => return self.fail("emit_inst_op"),
                    };
                    try self.emitOp(&self.body, op, &.{ ty_id, dst_id, a_id, b_id });
                } else {
                    const op: Op = switch (inst.op) {
                        .add => .i_add,
                        .sub => .i_sub,
                        .mul => .i_mul,
                        .div_u => .u_div,
                        .div_s => .s_div,
                        .rem_u => .u_mod,
                        .rem_s => .s_rem,
                        .bit_and => .bitwise_and,
                        .bit_or => .bitwise_or,
                        .bit_xor => .bitwise_xor,
                        .shl => .shift_left_logical,
                        .shr_u => .shift_right_logical,
                        .shr_s => .shift_right_arithmetic,
                        .fadd => .f_add,
                        .fsub => .f_sub,
                        .fmul => .f_mul,
                        .fdiv => .f_div,
                        else => unreachable,
                    };
                    try self.emitOp(&self.body, op, &.{ ty_id, dst_id, a_id, b_id });
                }
            },
            .neg => {
                const ty_id = try self.getScalarType(inst.ty);
                const a_id = self.val_ids[inst.data.un.a.index()];
                if (inst.ty == .i1) {
                    try self.emitOp(&self.body, .copy_object, &.{ ty_id, dst_id, a_id });
                } else {
                    try self.emitOp(&self.body, .s_negate, &.{ ty_id, dst_id, a_id });
                }
            },
            .bit_not => {
                const ty_id = try self.getScalarType(inst.ty);
                const a_id = self.val_ids[inst.data.un.a.index()];
                try self.emitOp(&self.body, if (inst.ty == .i1) .logical_not else .bit_not, &.{ ty_id, dst_id, a_id });
            },
            .fneg => {
                const ty_id = try self.getScalarType(inst.ty);
                try self.emitOp(&self.body, .f_negate, &.{ ty_id, dst_id, self.val_ids[inst.data.un.a.index()] });
            },
            .fabs, .fsqrt, .fexp, .fmin, .fmax, .fma => {
                const ext_id = self.ensureGlslExt();
                const ty_id = try self.getScalarType(inst.ty);
                switch (inst.op) {
                    .fabs => try self.emitOp(&self.body, .ext_inst, &.{ ty_id, dst_id, ext_id, GlslOp.f_abs, self.val_ids[inst.data.un.a.index()] }),
                    .fexp => {
                        if (inst.ty != .f32) return error.Unsupported;
                        try self.emitOp(&self.body, .ext_inst, &.{ ty_id, dst_id, ext_id, GlslOp.exp, self.val_ids[inst.data.un.a.index()] });
                    },
                    .fsqrt => try self.emitOp(&self.body, .ext_inst, &.{ ty_id, dst_id, ext_id, GlslOp.sqrt, self.val_ids[inst.data.un.a.index()] }),
                    .fmin => try self.emitOp(&self.body, .ext_inst, &.{ ty_id, dst_id, ext_id, GlslOp.f_min, self.val_ids[inst.data.bin.a.index()], self.val_ids[inst.data.bin.b.index()] }),
                    .fmax => try self.emitOp(&self.body, .ext_inst, &.{ ty_id, dst_id, ext_id, GlslOp.f_max, self.val_ids[inst.data.bin.a.index()], self.val_ids[inst.data.bin.b.index()] }),
                    .fma => try self.emitOp(&self.body, .ext_inst, &.{ ty_id, dst_id, ext_id, GlslOp.fma, self.val_ids[inst.data.fma.a.index()], self.val_ids[inst.data.fma.b.index()], self.val_ids[inst.data.fma.c.index()] }),
                    else => unreachable,
                }
            },
            .icmp => {
                const ic = inst.data.icmp;
                const bool_ty = try self.getBoolType();
                const aty = self.func.instConst(ic.a).ty;
                var a_id = self.val_ids[ic.a.index()];
                var b_id = self.val_ids[ic.b.index()];
                if (aty == .i1) {
                    if (ic.cond == .eq or ic.cond == .ne) {
                        try self.emitOp(&self.body, if (ic.cond == .eq) .logical_equal else .logical_not_equal, &.{ bool_ty, dst_id, a_id, b_id });
                        return;
                    }
                    // Signed 1-bit integers treat `true` as `-1` and `false` as `0`.
                    const is_signed = ic.cond == .slt or ic.cond == .sle or ic.cond == .sgt or ic.cond == .sge;
                    a_id = try self.emitBoolToInt(.i32, a_id, is_signed);
                    b_id = try self.emitBoolToInt(.i32, b_id, is_signed);
                }
                if (aty == .ptr and (self.ptr_origins[ic.a.index()] == .shared or self.ptr_origins[ic.b.index()] == .shared)) {
                    return error.Unsupported;
                }
                const op: Op = switch (ic.cond) {
                    .eq => .i_equal,
                    .ne => .i_not_equal,
                    .slt => .s_less_than,
                    .sle => .s_less_than_equal,
                    .sgt => .s_greater_than,
                    .sge => .s_greater_than_equal,
                    .ult => .u_less_than,
                    .ule => .u_less_than_equal,
                    .ugt => .u_greater_than,
                    .uge => .u_greater_than_equal,
                };
                try self.emitOp(&self.body, op, &.{ bool_ty, dst_id, a_id, b_id });
            },
            .fcmp => {
                const fc = inst.data.fcmp;
                const bool_ty = try self.getBoolType();
                const op: Op = switch (fc.cond) {
                    .oeq => .f_ord_equal,
                    .one => .f_ord_not_equal,
                    .olt => .f_ord_less_than,
                    .ole => .f_ord_less_than_equal,
                    .ogt => .f_ord_greater_than,
                    .oge => .f_ord_greater_than_equal,
                    .ord => .ordered,
                    .ueq => .f_unord_equal,
                    .une => .f_unord_not_equal,
                    .ult => .f_unord_less_than,
                    .ule => .f_unord_less_than_equal,
                    .ugt => .f_unord_greater_than,
                    .uge => .f_unord_greater_than_equal,
                    .uno => .unordered,
                };
                try self.emitOp(&self.body, op, &.{ bool_ty, dst_id, self.val_ids[fc.a.index()], self.val_ids[fc.b.index()] });
            },
            .select => {
                const sel = inst.data.select;
                if (inst.ty == .ptr and (self.ptr_origins[sel.t.index()] == .shared or self.ptr_origins[sel.f.index()] == .shared)) {
                    return self.fail("sel_shared_ptr");
                }
                const ty_id = try self.getScalarType(inst.ty);
                try self.emitOp(&self.body, .select, &.{
                    ty_id,
                    dst_id,
                    self.val_ids[sel.cond.index()],
                    self.val_ids[sel.t.index()],
                    self.val_ids[sel.f.index()],
                });
                if (inst.ty == .ptr) self.ptr_origins[iid.index()] = .global;
            },
            .zext => {
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_id = self.val_ids[inst.data.un.a.index()];
                if (src_ty == .i1) {
                    try self.emitBoolToIntInto(inst.ty, src_id, false, dst_id);
                } else {
                    const ty_id = try self.getScalarType(inst.ty);
                    try self.emitOp(&self.body, .u_convert, &.{ ty_id, dst_id, src_id });
                }
            },
            .sext => {
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_id = self.val_ids[inst.data.un.a.index()];
                if (src_ty == .i1) {
                    try self.emitBoolToIntInto(inst.ty, src_id, true, dst_id);
                } else {
                    const ty_id = try self.getScalarType(inst.ty);
                    try self.emitOp(&self.body, .s_convert, &.{ ty_id, dst_id, src_id });
                }
            },
            .trunc => {
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_id = self.val_ids[inst.data.un.a.index()];
                if (inst.ty == .i1) {
                    const src_spv = try self.getScalarType(src_ty);
                    const bits = src_ty.bitSize(self.func.target);
                    const c1 = try self.getConstScalarBits(src_spv, bits, 1);
                    const c0 = try self.getConstScalarBits(src_spv, bits, 0);
                    const masked = self.allocId();
                    try self.emitOp(&self.body, .bitwise_and, &.{ src_spv, masked, src_id, c1 });
                    try self.emitOp(&self.body, .i_not_equal, &.{ try self.getBoolType(), dst_id, masked, c0 });
                } else {
                    const ty_id = try self.getScalarType(inst.ty);
                    try self.emitOp(&self.body, .u_convert, &.{ ty_id, dst_id, src_id });
                }
            },
            .bitcast => {
                const ty_id = try self.getScalarType(inst.ty);
                try self.emitOp(&self.body, .bitcast, &.{ ty_id, dst_id, self.val_ids[inst.data.un.a.index()] });
            },
            .int_to_float_s => {
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_id = self.val_ids[inst.data.un.a.index()];
                const ty_id = try self.getScalarType(inst.ty);
                if (src_ty == .i1) {
                    const neg_one_bits: u64 = if (inst.ty == .f64) @bitCast(@as(f64, -1.0)) else @as(u32, @bitCast(@as(f32, -1.0)));
                    const c_t = try self.getConstForType(inst.ty, neg_one_bits);
                    const c_f = try self.getConstForType(inst.ty, 0);
                    try self.emitOp(&self.body, .select, &.{ ty_id, dst_id, src_id, c_t, c_f });
                } else {
                    try self.emitOp(&self.body, .convert_s_to_f, &.{ ty_id, dst_id, src_id });
                }
            },
            .int_to_float_u => {
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_id = self.val_ids[inst.data.un.a.index()];
                const ty_id = try self.getScalarType(inst.ty);
                if (src_ty == .i1) {
                    const one_bits: u64 = if (inst.ty == .f64) @bitCast(@as(f64, 1.0)) else @as(u32, @bitCast(@as(f32, 1.0)));
                    const c_t = try self.getConstForType(inst.ty, one_bits);
                    const c_f = try self.getConstForType(inst.ty, 0);
                    try self.emitOp(&self.body, .select, &.{ ty_id, dst_id, src_id, c_t, c_f });
                } else {
                    try self.emitOp(&self.body, .convert_u_to_f, &.{ ty_id, dst_id, src_id });
                }
            },
            .float_to_int_s => {
                if (inst.ty == .i1) return error.Unsupported;
                const ty_id = try self.getScalarType(inst.ty);
                try self.emitOp(&self.body, .convert_f_to_s, &.{ ty_id, dst_id, self.val_ids[inst.data.un.a.index()] });
            },
            .float_to_int_u => {
                if (inst.ty == .i1) return error.Unsupported;
                const ty_id = try self.getScalarType(inst.ty);
                try self.emitOp(&self.body, .convert_f_to_u, &.{ ty_id, dst_id, self.val_ids[inst.data.un.a.index()] });
            },
            .float_cast => {
                const ty_id = try self.getScalarType(inst.ty);
                try self.emitOp(&self.body, .f_convert, &.{ ty_id, dst_id, self.val_ids[inst.data.un.a.index()] });
            },
            .ptr_to_int => {
                if (self.ptr_origins[inst.data.un.a.index()] == .shared) return error.Unsupported;
                const src_id = self.val_ids[inst.data.un.a.index()];
                if (inst.ty == .i1) {
                    const u64_ty = try self.getIntType(64);
                    const c1 = try self.getConstU64(1);
                    const c0 = try self.getConstU64(0);
                    const masked = self.allocId();
                    try self.emitOp(&self.body, .bitwise_and, &.{ u64_ty, masked, src_id, c1 });
                    try self.emitOp(&self.body, .i_not_equal, &.{ try self.getBoolType(), dst_id, masked, c0 });
                } else if (inst.ty == .i64) {
                    const u64_ty = try self.getIntType(64);
                    try self.emitOp(&self.body, .copy_object, &.{ u64_ty, dst_id, src_id });
                } else {
                    const ty_id = try self.getScalarType(inst.ty);
                    try self.emitOp(&self.body, .u_convert, &.{ ty_id, dst_id, src_id });
                }
            },
            .int_to_ptr => {
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_id = self.val_ids[inst.data.un.a.index()];
                const u64_ty = try self.getIntType(64);
                if (src_ty == .i1) {
                    try self.emitBoolToIntInto(.i64, src_id, false, dst_id);
                } else if (src_ty == .i64) {
                    try self.emitOp(&self.body, .copy_object, &.{ u64_ty, dst_id, src_id });
                } else {
                    try self.emitOp(&self.body, .u_convert, &.{ u64_ty, dst_id, src_id });
                }
                self.ptr_origins[iid.index()] = .global;
            },
            .jmp => {
                const target = inst.data.jmp.target;
                const tgt_label = self.resolveBranchTarget(cur_bb, target, loop_of_hdr);
                try self.emitOp(&self.body, .branch, &.{tgt_label});
            },
            .br_if => {
                const br = self.func.getBrIf(inst.data.br_if.payload);
                const cond_id = self.val_ids[inst.data.br_if.cond.index()];
                const then_label = self.resolveBranchTarget(cur_bb, br.then_bb, loop_of_hdr);
                const else_label = self.resolveBranchTarget(cur_bb, br.else_bb, loop_of_hdr);
                if (loop_of_hdr) |li| {
                    if (!li.split_header) {
                        const merge_label = self.block_labels[li.merge_bb.index()];
                        try self.emitOp(&self.body, .loop_merge, &.{ merge_label, li.cont_spv_label, 0 });
                        if (then_label == else_label) {
                            try self.emitOp(&self.body, .branch, &.{then_label});
                        } else {
                            try self.emitOp(&self.body, .branch_conditional, &.{ cond_id, then_label, else_label });
                        }
                        return;
                    }
                }
                if (then_label == else_label) {
                    try self.emitOp(&self.body, .branch, &.{then_label});
                    return;
                }
                if (try self.selectMergeLabel(cur_bb, br.then_bb, br.else_bb)) |merge_label| {
                    try self.emitOp(&self.body, .selection_merge, &.{ merge_label, 0 });
                }
                try self.emitOp(&self.body, .branch_conditional, &.{ cond_id, then_label, else_label });
            },
            .ret => {
                try self.emitOp(&self.body, .@"return", &.{});
            },
            .trap, .unreach => {
                try self.emitOp(&self.body, .@"unreachable", &.{});
            },
            else => return self.fail("emit_inst_op"),
        }
    }

    fn resolveBranchTarget(self: *const Emitter, from_bb: BlockId, to_bb: BlockId, _: ?*const LoopEmitInfo) u32 {
        // Walk the full enclosing loop chain so a block that latches an outer loop
        // (even when nested inside an inner loop) still routes through the outer continue trampoline.
        var lid = self.cfg.block_loop[from_bb.index()];
        while (lid != .none) : (lid = self.cfg.loops[lid.index()].parent) {
            const li = &self.loop_info[lid.index()];
            const header = self.cfg.loops[lid.index()].header;
            if (from_bb == li.latch_bb and to_bb == header and li.cont_tramp_label != 0) {
                return li.cont_tramp_label;
            }
        }
        return self.block_labels[to_bb.index()];
    }

    fn fail(self: *const Emitter, reason: []const u8) EmitError {
        if (self.opts.why_out) |out| {
            if (out.* == null) out.* = reason;
        }
        return error.Unsupported;
    }

    fn selectMergeLabel(self: *Emitter, cur_bb: BlockId, then_bb: BlockId, else_bb: BlockId) EmitError!?u32 {
        var merge_bb_opt: ?BlockId = null;
        const lid = self.cfg.block_loop[cur_bb.index()];
        if (lid != .none) {
            const li = &self.loop_info[lid.index()];
            const loop_merge = li.merge_bb;
            const header = self.cfg.loops[lid.index()].header;
            const is_then_ctrl = (then_bb == loop_merge) or (then_bb == header) or (then_bb == li.latch_bb and li.cont_tramp_label == 0 and self.block_labels[then_bb.index()] == li.cont_spv_label);
            const is_else_ctrl = (else_bb == loop_merge) or (else_bb == header) or (else_bb == li.latch_bb and li.cont_tramp_label == 0 and self.block_labels[else_bb.index()] == li.cont_spv_label);
            if (is_then_ctrl and is_else_ctrl) return null;
            if (is_then_ctrl) {
                merge_bb_opt = else_bb;
            } else if (is_else_ctrl) {
                merge_bb_opt = then_bb;
            }
        }
        if (merge_bb_opt == null) {
            const ip = self.ipdom[cur_bb.index()];
            const v_exit = self.func.blocks.items.len;
            if (ip == v_exit or ip == std.math.maxInt(u32)) return self.fail("sel_ipdom_exit");
            merge_bb_opt = BlockId.fromIndex(ip);
        }
        const merge_bb = merge_bb_opt.?;
        // SPIR-V requires every selection merge block to be strictly dominated by its header
        // and claimed by at most one structured `OpSelectionMerge` / `OpLoopMerge`.
        if (!self.cfg.strictlyDominates(cur_bb, merge_bb)) return self.fail("sel_not_dom");
        if (self.claimed_merge_blocks[merge_bb.index()]) return self.fail("sel_merge_claimed");
        self.claimed_merge_blocks[merge_bb.index()] = true;
        return self.block_labels[merge_bb.index()];
    }
};

/// Computes block emission order where selection arms precede their merge block and loop
/// blocks sit contiguously between header and loop merge.
fn computeEmitOrder(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    ipdom: []const u32,
    loop_info: []const LoopEmitInfo,
) EmitError![]BlockId {
    const n = func.blocks.items.len;
    const state = try gpa.alloc(u8, n);
    defer gpa.free(state);
    @memset(state, 0);

    var postorder: std.ArrayListUnmanaged(BlockId) = .empty;
    defer postorder.deinit(gpa);
    var child_buf: std.ArrayListUnmanaged(BlockId) = .empty;
    defer child_buf.deinit(gpa);

    // Precompute DFS push order per block: push merge/exit FIRST so postorder visits it first,
    // which places it LAST in reversed postorder (after arms / loop body).
    const succ_off = try gpa.alloc(u32, n + 1);
    defer gpa.free(succ_off);
    for (0..n) |bi| {
        succ_off[bi] = @intCast(child_buf.items.len);
        const bb = BlockId.fromIndex(@intCast(bi));
        if (!cfg.isReachable(bb)) continue;
        const term = func.instConst(func.blockConst(bb).terminator().?);
        const lid = cfg.block_loop[bi];
        const is_hdr = lid != .none and cfg.loops[lid.index()].header == bb;
        switch (term.op) {
            .jmp => try child_buf.append(gpa, term.data.jmp.target),
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                const merge_bb: ?BlockId = if (is_hdr)
                    loop_info[lid.index()].merge_bb
                else blk: {
                    const ip = ipdom[bi];
                    break :blk if (ip < n) BlockId.fromIndex(ip) else null;
                };
                if (merge_bb) |m| {
                    if (br.then_bb == m) {
                        try child_buf.append(gpa, br.then_bb);
                        try child_buf.append(gpa, br.else_bb);
                    } else if (br.else_bb == m) {
                        try child_buf.append(gpa, br.else_bb);
                        try child_buf.append(gpa, br.then_bb);
                    } else {
                        try child_buf.append(gpa, m);
                        try child_buf.append(gpa, br.else_bb);
                        try child_buf.append(gpa, br.then_bb);
                    }
                } else {
                    try child_buf.append(gpa, br.else_bb);
                    try child_buf.append(gpa, br.then_bb);
                }
            },
            else => {},
        }
    }
    succ_off[n] = @intCast(child_buf.items.len);

    const Frame = struct { bb: BlockId, next_i: u32 };
    var stack: std.ArrayListUnmanaged(Frame) = .empty;
    defer stack.deinit(gpa);
    state[0] = 1;
    try stack.append(gpa, .{ .bb = BlockId.fromIndex(0), .next_i = succ_off[0] });

    while (stack.items.len > 0) {
        const top = &stack.items[stack.items.len - 1];
        const bi = top.bb.index();
        if (top.next_i < succ_off[bi + 1]) {
            const nxt = child_buf.items[top.next_i];
            top.next_i += 1;
            if (state[nxt.index()] == 0) {
                state[nxt.index()] = 1;
                try stack.append(gpa, .{ .bb = nxt, .next_i = succ_off[nxt.index()] });
            }
        } else {
            state[bi] = 2;
            try postorder.append(gpa, top.bb);
            _ = stack.pop();
        }
    }

    const order = try gpa.alloc(BlockId, postorder.items.len);
    for (0..postorder.items.len) |i| {
        order[i] = postorder.items[postorder.items.len - 1 - i];
    }
    return order;
}

/// Returns a deep copy of `func` so SPIR-V CFG legalization can rewrite terminators
/// or insert synthetic exit/trampoline blocks without mutating the caller's IR.
fn cloneFunc(gpa: Allocator, func: *const Func) Allocator.Error!Func {
    var cloned = Func.init(func.name, func.target);
    errdefer cloned.deinit(gpa);
    cloned.abi_cc = func.abi_cc;
    cloned.zest_verified = func.zest_verified;
    cloned.param_const_ro_mask = func.param_const_ro_mask;
    cloned.param_mut_noalias_mask = func.param_mut_noalias_mask;
    cloned.param_deref = func.param_deref;
    cloned.param_slice_len = func.param_slice_len;
    cloned.call_stack_bytes = func.call_stack_bytes;
    cloned.call_stack_align = func.call_stack_align;

    try cloned.ret_types.appendSlice(gpa, func.ret_types.items);
    try cloned.slots.appendSlice(gpa, func.slots.items);
    try cloned.gpu_shared_slots.appendSlice(gpa, func.gpu_shared_slots.items);
    try cloned.uavs.appendSlice(gpa, func.uavs.items);
    try cloned.insts.appendSlice(gpa, func.insts.items);
    try cloned.extra.appendSlice(gpa, func.extra.items);

    try cloned.blocks.ensureTotalCapacity(gpa, func.blocks.items.len + 2);
    for (func.blocks.items) |*blk| {
        var b: ir.Block = .{};
        errdefer b.deinit(gpa);
        try b.params.appendSlice(gpa, blk.params.items);
        try b.insts.appendSlice(gpa, blk.insts.items);
        cloned.blocks.appendAssumeCapacity(b);
    }
    return cloned;
}

/// Returns true iff `func` contains a same-target `br_if` whose two arms pass distinct
/// non-pointer arguments (lowerable to `OpSelect` + `OpBranch`).
fn hasSameTargetMuxBrIf(func: *const Func) bool {
    for (func.blocks.items) |*blk| {
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        if (term.op != .br_if) continue;
        const br = func.getBrIf(term.data.br_if.payload);
        if (br.then_bb != br.else_bb) continue;
        const ta = func.extraInsts(br.then_args);
        const ea = func.extraInsts(br.else_args);
        if (ta.len != ea.len) return false;
        for (ta, ea) |a, b| {
            if (a != b) {
                if (func.instConst(a).ty == .ptr and func.gpu_shared_slots.items.len > 0) return false;
                return true;
            }
        }
    }
    return false;
}

/// Rewrites `br_if cond, T(a...), T(b...)` into per-argument `select` + `jmp T(r...)`
/// so SPIR-V emits valid `OpSelect` + `OpBranch` instead of colliding identical edge labels.
fn lowerSameTargetBrIf(gpa: Allocator, func: *Func) EmitError!void {
    var ta_copy: std.ArrayListUnmanaged(InstId) = .empty;
    defer ta_copy.deinit(gpa);
    var ea_copy: std.ArrayListUnmanaged(InstId) = .empty;
    defer ea_copy.deinit(gpa);
    var merged: std.ArrayListUnmanaged(InstId) = .empty;
    defer merged.deinit(gpa);

    for (0..func.blocks.items.len) |bi| {
        const tid = func.blocks.items[bi].terminator() orelse continue;
        const term = func.instConst(tid);
        if (term.op != .br_if) continue;
        const br = func.getBrIf(term.data.br_if.payload);
        if (br.then_bb != br.else_bb) continue;
        const cond = term.data.br_if.cond;
        const target = br.then_bb;

        ta_copy.clearRetainingCapacity();
        ea_copy.clearRetainingCapacity();
        merged.clearRetainingCapacity();
        try ta_copy.appendSlice(gpa, func.extraInsts(br.then_args));
        try ea_copy.appendSlice(gpa, func.extraInsts(br.else_args));
        if (ta_copy.items.len != ea_copy.items.len) return error.Unsupported;

        var has_diff = false;
        for (ta_copy.items, ea_copy.items) |a, b| {
            if (a != b) {
                if (func.instConst(a).ty == .ptr and func.gpu_shared_slots.items.len > 0) {
                    return error.Unsupported;
                }
                if (func.instConst(a).ty != func.instConst(b).ty) return error.Unsupported;
                has_diff = true;
            }
        }
        if (!has_diff) continue;

        const bb = BlockId.fromIndex(@intCast(bi));
        _ = func.blocks.items[bi].insts.pop();
        for (ta_copy.items, ea_copy.items) |a, b| {
            if (a == b) {
                try merged.append(gpa, a);
            } else {
                const ty = func.instConst(a).ty;
                const sel = try func.appendInst(gpa, bb, .select, ty, .{
                    .select = .{ .cond = cond, .t = a, .f = b },
                });
                try merged.append(gpa, sel);
            }
        }
        _ = try func.addJmp(gpa, bb, target, merged.items);
    }
}

/// Returns true iff `target` belongs to `loop_id` or one of its nested child loops.
fn blockInLoop(cfg: *const Cfg, target: BlockId, loop_id: LoopId) bool {
    var cur = cfg.block_loop[target.index()];
    while (cur != .none) {
        if (cur == loop_id) return true;
        cur = cfg.loops[cur.index()].parent;
    }
    return false;
}

/// Inserts a dedicated forwarding exit trampoline whenever a natural loop exits into a
/// block that also has reachable predecessors outside the loop (e.g. an enclosing
/// `if (n >= 4) { loop }` merging straight into a tail loop header or post-loop join).
///
/// Why: SPIR-V 1.6 forbids an `OpLoopMerge` target from colliding with an enclosing
/// `OpSelectionMerge` target; redirecting the loop's exit edges through a single-pred
/// trampoline keeps every structured merge block unique and strictly dominated.
fn splitSharedLoopExits(
    gpa: Allocator,
    func_in: *const Func,
    cloned_opt: *?Func,
    cfg: *const Cfg,
) EmitError!bool {
    var changed = false;
    var param_tys: std.ArrayListUnmanaged(ScalarType) = .empty;
    defer param_tys.deinit(gpa);
    var tramp_params: std.ArrayListUnmanaged(InstId) = .empty;
    defer tramp_params.deinit(gpa);

    for (cfg.loops, 0..) |loop, li| {
        const lid = LoopId.fromIndex(@intCast(li));
        const lblocks = cfg.loopBlocks(lid);
        var merge_bb: ?BlockId = null;
        var bad_exit = false;
        const cur_func: *const Func = if (cloned_opt.*) |*nf| nf else func_in;
        for (lblocks) |lb| {
            const term = cur_func.instConst(cur_func.blockConst(lb).terminator().?);
            const Ctx = struct { cfg: *const Cfg, lid: LoopId, merge: *?BlockId, bad: *bool };
            var ctx: Ctx = .{ .cfg = cfg, .lid = lid, .merge = &merge_bb, .bad = &bad_exit };
            try cur_func.forEachSuccEdge(term, &ctx, error{}, struct {
                fn cb(c: *Ctx, target: BlockId, _: ir.ExtraRange) error{}!void {
                    if (blockInLoop(c.cfg, target, c.lid)) return;
                    if (c.merge.*) |existing| {
                        if (existing != target) c.bad.* = true;
                    } else {
                        c.merge.* = target;
                    }
                }
            }.cb);
            if (bad_exit) break;
        }
        if (bad_exit) continue;
        const m_bb = merge_bb orelse continue;
        // A loop exiting into a sibling tail-loop header sees `block_loop[m_bb] == sibling_lid`,
        // so compare against the sibling loop's parent rather than `block_loop[m_bb]` directly.
        const m_lid = cfg.block_loop[m_bb.index()];
        const m_parent = if (m_lid != .none and cfg.loops[m_lid.index()].header == m_bb)
            cfg.loops[m_lid.index()].parent
        else
            m_lid;
        if (m_parent != loop.parent) continue;

        var has_ext_pred = false;
        for (cfg.preds(m_bb)) |p| {
            if (cfg.isReachable(p) and !blockInLoop(cfg, p, lid)) {
                has_ext_pred = true;
                break;
            }
        }
        if (!has_ext_pred) continue;

        if (cloned_opt.* == null) {
            cloned_opt.* = try cloneFunc(gpa, func_in);
        }
        const nf = &cloned_opt.*.?;

        param_tys.clearRetainingCapacity();
        tramp_params.clearRetainingCapacity();
        for (nf.blockConst(m_bb).params.items) |pid| {
            try param_tys.append(gpa, nf.instConst(pid).ty);
        }
        const tramp = try nf.addBlock(gpa);
        for (param_tys.items) |pty| {
            try tramp_params.append(gpa, try nf.addBlockParam(gpa, tramp, pty));
        }
        _ = try nf.addJmp(gpa, tramp, m_bb, tramp_params.items);

        for (lblocks) |lb| {
            const tid = nf.blocks.items[lb.index()].terminator().?;
            const term = nf.instPtr(tid);
            switch (term.op) {
                .jmp => {
                    if (term.data.jmp.target == m_bb) term.data.jmp.target = tramp;
                },
                .br_if => {
                    const p = term.data.br_if.payload;
                    if (nf.extra.items[p] == @backingInt(m_bb)) nf.extra.items[p] = @backingInt(tramp);
                    if (nf.extra.items[p + 3] == @backingInt(m_bb)) nf.extra.items[p + 3] = @backingInt(tramp);
                },
                else => {},
            }
        }
        changed = true;
    }
    return changed;
}

/// Nests sequential zero-parameter selection merges (such as `if (c1) return; if (c2) return;`)
/// by introducing a dedicated forwarding trampoline block for the inner branch.
///
/// Why: After `cloneWithSingleExit` unifies every `.ret` into one exit block, consecutive
/// early-return guards share that exit block as their immediate post-dominator; Vulkan/SPIR-V
/// requires each `OpSelectionMerge` target to be claimed by at most one header block.
fn splitSharedZeroParamMerges(
    gpa: Allocator,
    func_in: *const Func,
    cloned_opt: *?Func,
    cfg: *const Cfg,
    ipdom: []const u32,
) EmitError!bool {
    const cur_func: *const Func = if (cloned_opt.*) |*nf| nf else func_in;
    const n = cur_func.blocks.items.len;
    const owner = try gpa.alloc(u32, n);
    defer gpa.free(owner);
    @memset(owner, std.math.maxInt(u32));

    var changed = false;
    for (cfg.rpo) |bb| {
        const bi = bb.index();
        const lid = cfg.block_loop[bi];
        if (lid != .none and cfg.loops[lid.index()].header == bb) continue;
        const term = cur_func.instConst(cur_func.blockConst(bb).terminator().?);
        if (term.op != .br_if) continue;
        const br = cur_func.getBrIf(term.data.br_if.payload);
        if (br.then_bb == br.else_bb) continue;
        if (lid != .none) {
            const header = cfg.loops[lid.index()].header;
            var exit_bb: ?BlockId = null;
            for (cfg.loopBlocks(lid)) |lb| {
                const lt = cur_func.instConst(cur_func.blockConst(lb).terminator().?);
                if (lt.op == .jmp and !blockInLoop(cfg, lt.data.jmp.target, lid)) {
                    exit_bb = lt.data.jmp.target;
                } else if (lt.op == .br_if) {
                    const lbr = cur_func.getBrIf(lt.data.br_if.payload);
                    if (!blockInLoop(cfg, lbr.then_bb, lid)) exit_bb = lbr.then_bb;
                    if (!blockInLoop(cfg, lbr.else_bb, lid)) exit_bb = lbr.else_bb;
                }
            }
            if (exit_bb) |m| {
                if (br.then_bb == m or br.else_bb == m or br.then_bb == header or br.else_bb == header) continue;
            }
        }
        const ip = ipdom[bi];
        if (ip >= n) continue;
        const m_bb = BlockId.fromIndex(ip);
        if (owner[ip] == std.math.maxInt(u32)) {
            owner[ip] = bi;
            continue;
        }
        if (cur_func.blockConst(m_bb).params.items.len != 0) continue;
        const prev_owner = BlockId.fromIndex(owner[ip]);
        if (!cfg.strictlyDominates(prev_owner, bb)) continue;
        if (cfg.block_loop[m_bb.index()] != lid) continue;

        // Only split when every path leaving `dom(bb)` converges at `m_bb` and at least
        // one edge inside `dom(bb)` actually targets `m_bb`. Otherwise redirecting `dom(bb)`
        // edges would leave `ipdom[bb] == m_bb` and allocate unreachable orphan trampolines.
        const in_dom = try gpa.alloc(bool, n);
        defer gpa.free(in_dom);
        @memset(in_dom, false);
        for (cfg.rpo) |cand| {
            if (cand == bb or cfg.strictlyDominates(bb, cand)) {
                in_dom[cand.index()] = true;
            }
        }
        var has_edge_to_merge = false;
        var escapes_dom = false;
        for (cfg.rpo) |cand| {
            if (!in_dom[cand.index()]) continue;
            const ctid = cur_func.blockConst(cand).terminator().?;
            const cterm = cur_func.instConst(ctid);
            switch (cterm.op) {
                .jmp => {
                    const tgt = cterm.data.jmp.target;
                    if (tgt == m_bb) {
                        has_edge_to_merge = true;
                    } else if (!in_dom[tgt.index()]) {
                        escapes_dom = true;
                        break;
                    }
                },
                .br_if => {
                    const cbr = cur_func.getBrIf(cterm.data.br_if.payload);
                    if (cbr.then_bb == m_bb) {
                        has_edge_to_merge = true;
                    } else if (!in_dom[cbr.then_bb.index()]) {
                        escapes_dom = true;
                        break;
                    }
                    if (cbr.else_bb == m_bb) {
                        has_edge_to_merge = true;
                    } else if (!in_dom[cbr.else_bb.index()]) {
                        escapes_dom = true;
                        break;
                    }
                },
                else => {
                    escapes_dom = true;
                    break;
                },
            }
        }
        if (!has_edge_to_merge or escapes_dom) continue;

        if (cloned_opt.* == null) {
            cloned_opt.* = try cloneFunc(gpa, func_in);
        }
        const nf = &cloned_opt.*.?;
        const tramp = try nf.addBlock(gpa);
        _ = try nf.addJmp(gpa, tramp, m_bb, &.{});

        for (cfg.rpo) |cand| {
            if (!in_dom[cand.index()]) continue;
            const ctid = nf.blocks.items[cand.index()].terminator().?;
            const cterm = nf.instPtr(ctid);
            switch (cterm.op) {
                .jmp => {
                    if (cterm.data.jmp.target == m_bb) cterm.data.jmp.target = tramp;
                },
                .br_if => {
                    const p = cterm.data.br_if.payload;
                    if (nf.extra.items[p] == @backingInt(m_bb)) nf.extra.items[p] = @backingInt(tramp);
                    if (nf.extra.items[p + 3] == @backingInt(m_bb)) nf.extra.items[p + 3] = @backingInt(tramp);
                },
                else => {},
            }
        }
        changed = true;
        break;
    }
    return changed;
}

/// Clones `func` when it has multiple `.ret` blocks, redirecting every `.ret` to a single
/// synthetic exit block so early-return branches acquire a valid `OpSelectionMerge` target.
///
/// Why: SPIR-V requires every non-loop `OpBranchConditional` to be preceded by
/// `OpSelectionMerge`; without a unified exit block, `if (idx >= n) return; ...; return;`
/// post-dominates at virtual `v_exit` and triggers driver crashes (e.g. RADV ACO).
/// Returns `null` when `func` already has `<= 1` `.ret` blocks (zero allocation).
fn cloneWithSingleExit(gpa: Allocator, func: *const Func) Allocator.Error!?Func {
    var ret_count: usize = 0;
    for (func.blocks.items) |*blk| {
        const tid = blk.terminator() orelse continue;
        if (func.instConst(tid).op == .ret) ret_count += 1;
    }
    if (ret_count <= 1) return null;

    var cloned = try cloneFunc(gpa, func);
    errdefer cloned.deinit(gpa);

    const exit_bb = try cloned.addBlock(gpa);
    _ = try cloned.addRet(gpa, exit_bb, &.{});
    for (cloned.blocks.items[0..func.blocks.items.len]) |*blk| {
        const tid = blk.terminator() orelse continue;
        const inst = cloned.instPtr(tid);
        if (inst.op == .ret) {
            inst.op = .jmp;
            inst.data = .{ .jmp = .{ .target = exit_bb, .args = .empty } };
        }
    }
    return cloned;
}

/// Lowers a verified ZestSSA compute kernel into a self-contained SPIR-V 1.6 word slice.
///
/// Caller owns the returned slice and must free it with `gpa.free(words)`.
/// Rejects irreducible CFGs, non-void return types, non-64-bit little-endian targets,
/// unmodeled opcodes/types, and `.shared` pointers carried across block parameters.
pub fn emit(gpa: Allocator, func_in: *const Func, opts: EmitOptions) EmitError![]u32 {
    if (func_in.target.ptr_bits != 64 or func_in.target.endian != .little) return error.Unsupported;
    if (func_in.blocks.items.len == 0 or func_in.ret_types.items.len != 0) return error.Unsupported;
    if (func_in.blocks.items[0].params.items.len != 0) return error.Unsupported;
    if (opts.workgroup_size[0] == 0 or opts.workgroup_size[1] == 0 or opts.workgroup_size[2] == 0) {
        return error.Unsupported;
    }

    var normalized_opt = try cloneWithSingleExit(gpa, func_in);
    defer if (normalized_opt) |*nf| nf.deinit(gpa);
    if (hasSameTargetMuxBrIf(if (normalized_opt) |*nf| nf else func_in)) {
        if (normalized_opt == null) {
            normalized_opt = try cloneFunc(gpa, func_in);
        }
        try lowerSameTargetBrIf(gpa, &normalized_opt.?);
    }
    var func: *const Func = if (normalized_opt) |*nf| nf else func_in;

    var cfg = try Cfg.compute(gpa, func);
    var cfg_live = true;
    defer if (cfg_live) cfg.deinit(gpa);
    if (cfg.is_irreducible) return error.Unsupported;

    if (try splitSharedLoopExits(gpa, func_in, &normalized_opt, &cfg)) {
        func = &normalized_opt.?;
        cfg.deinit(gpa);
        cfg_live = false;
        cfg = try Cfg.compute(gpa, func);
        cfg_live = true;
        if (cfg.is_irreducible) return error.Unsupported;
    }

    var ipdom_owned: ?[]u32 = try cfg_mod.computePostDom(gpa, func, &cfg);
    errdefer if (ipdom_owned) |sl| gpa.free(sl);
    var split_rounds: usize = 0;
    while (split_rounds < 16) : (split_rounds += 1) {
        if (!try splitSharedZeroParamMerges(gpa, func_in, &normalized_opt, &cfg, ipdom_owned.?)) break;
        gpa.free(ipdom_owned.?);
        ipdom_owned = null;
        func = &normalized_opt.?;
        cfg.deinit(gpa);
        cfg_live = false;
        cfg = try Cfg.compute(gpa, func);
        cfg_live = true;
        if (cfg.is_irreducible) return error.Unsupported;
        ipdom_owned = try cfg_mod.computePostDom(gpa, func, &cfg);
    }

    var em: Emitter = .{
        .gpa = gpa,
        .func = func,
        .cfg = &cfg,
        .opts = opts,
    };
    defer em.deinit();
    // Hand post-dominator ownership to `em` so `em.deinit()` frees it on all paths.
    em.ipdom = ipdom_owned.?;
    ipdom_owned = null;
    if (opts.check_uniformity) {
        try gpu_uniformity.verifyWithPostDom(gpa, func, &cfg, em.ipdom);
    }

    const num_blocks = func.blocks.items.len;
    const num_insts = func.insts.items.len;

    em.shared_vars = try gpa.alloc(SharedSlotVars, func.gpu_shared_slots.items.len);
    @memset(em.shared_vars, .{ .var_id = 0, .elem_ty = .void, .elem_spv_ty = 0, .elem_bytes = 0, .ptr_wg_elem_ty = 0 });

    em.val_ids = try gpa.alloc(u32, num_insts);
    @memset(em.val_ids, 0);
    em.ptr_origins = try gpa.alloc(PtrOrigin, num_insts);
    @memset(em.ptr_origins, .none);
    em.block_labels = try gpa.alloc(u32, num_blocks);
    for (0..num_blocks) |bi| em.block_labels[bi] = em.allocId();

    em.claimed_merge_blocks = try gpa.alloc(bool, num_blocks);
    @memset(em.claimed_merge_blocks, false);

    // Validate and plan structured loop emission metadata for every natural loop.
    em.loop_info = try gpa.alloc(LoopEmitInfo, cfg.loops.len);
    for (cfg.loops, 0..) |loop, li| {
        const latches = cfg.loopLatches(LoopId.fromIndex(@intCast(li)));
        if (latches.len != 1) return em.fail("loop_multi_latch");
        const latch = latches[0];

        const lblocks = cfg.loopBlocks(LoopId.fromIndex(@intCast(li)));
        var merge_bb: ?BlockId = null;
        for (lblocks) |lb| {
            const term = func.instConst(func.blockConst(lb).terminator().?);
            const ExitCtx = struct {
                cfg: *const Cfg,
                loop_id: LoopId,
                merge: *?BlockId,
                err: *bool,
            };
            var bad_exit = false;
            var ectx: ExitCtx = .{
                .cfg = &cfg,
                .loop_id = LoopId.fromIndex(@intCast(li)),
                .merge = &merge_bb,
                .err = &bad_exit,
            };
            try func.forEachSuccEdge(term, &ectx, error{}, struct {
                fn cb(c: *ExitCtx, target: BlockId, _: ir.ExtraRange) error{}!void {
                    // Check if target lies outside this loop by walking parent chain.
                    var cur = c.cfg.block_loop[target.index()];
                    while (cur != .none) {
                        if (cur == c.loop_id) return;
                        cur = c.cfg.loops[cur.index()].parent;
                    }
                    if (c.merge.*) |existing| {
                        if (existing != target) c.err.* = true;
                    } else {
                        c.merge.* = target;
                    }
                }
            }.cb);
            if (bad_exit) return em.fail("loop_multi_exit");
        }
        const m_bb = merge_bb orelse return em.fail("loop_no_exit");
        if (!cfg.dominates(loop.header, m_bb)) return em.fail("loop_exit_not_dom");
        if (em.claimed_merge_blocks[m_bb.index()]) return em.fail("loop_merge_claimed");
        em.claimed_merge_blocks[m_bb.index()] = true;

        const hdr_term = func.instConst(func.blockConst(loop.header).terminator().?);
        const split_header = if (hdr_term.op == .br_if) blk: {
            const br = func.getBrIf(hdr_term.data.br_if.payload);
            break :blk br.then_bb != m_bb and br.else_bb != m_bb;
        } else true;
        // Always allocate a dedicated continue trampoline so neither a single-block self-loop
        // nor an inner selection rejoining at `latch` can collide with `OpLoopMerge`'s Continue Target.
        const cont_tramp = em.allocId();
        const header_body = if (split_header) em.allocId() else 0;

        em.loop_info[li] = .{
            .merge_bb = m_bb,
            .cont_spv_label = cont_tramp,
            .latch_bb = latch,
            .split_header = split_header,
            .header_body_label = header_body,
            .cont_tramp_label = cont_tramp,
        };
    }

    // Pre-allocate SPIR-V IDs for all constants, block params, and non-void instructions.
    // Doing this up front lets `OpPhi` reference loop-carried values defined later in the body.
    em.phi_edges = try gpa.alloc(std.ArrayListUnmanaged(PhiEdge), num_insts);
    @memset(em.phi_edges, .empty);

    for (cfg.rpo) |bb| {
        const blk = func.blockConst(bb);
        for (blk.params.items) |pid| {
            const p = func.instConst(pid);
            if (p.ty == .ptr) em.ptr_origins[pid.index()] = .global;
            em.val_ids[pid.index()] = em.allocId();
        }
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            switch (inst.op) {
                .iconst => em.val_ids[iid.index()] = try em.getConstForType(inst.ty, inst.data.imm64),
                .fconst => em.val_ids[iid.index()] = try em.getConstForType(inst.ty, inst.data.imm64),
                .gpu_shared_ptr => {},
                else => {
                    if (inst.ty != .void) {
                        em.val_ids[iid.index()] = em.allocId();
                        if (inst.ty == .ptr) em.ptr_origins[iid.index()] = .global;
                    }
                },
            }
        }
    }

    // Collect `OpPhi` incoming edges using actual emitted predecessor labels (including
    // split loop headers and continue trampolines across nested enclosing loops).
    for (cfg.rpo) |bb| {
        const term = func.instConst(func.blockConst(bb).terminator().?);
        if (term.op == .br_if) {
            const br = func.getBrIf(term.data.br_if.payload);
            if (br.then_bb == br.else_bb) {
                const ta = func.extraInsts(br.then_args);
                const ea = func.extraInsts(br.else_args);
                if (ta.len != ea.len) return em.fail("phi_same_tgt_len");
                for (ta, ea) |a, b| {
                    if (a != b) return em.fail("phi_same_tgt_diff");
                }
            }
        }
        const PhiCtx = struct {
            em: *Emitter,
            from_bb: BlockId,
            dedup_target: BlockId = .none,
            dedup_seen: bool = false,
            err: ?EmitError = null,
        };
        const dedup_tgt: BlockId = if (term.op == .br_if) blk: {
            const br = func.getBrIf(term.data.br_if.payload);
            break :blk if (br.then_bb == br.else_bb) br.then_bb else .none;
        } else .none;
        var pctx: PhiCtx = .{ .em = &em, .from_bb = bb, .dedup_target = dedup_tgt };
        try func.forEachSuccEdge(term, &pctx, error{}, struct {
            fn cb(c: *PhiCtx, target: BlockId, args_range: ir.ExtraRange) error{}!void {
                if (c.err != null) return;
                if (c.dedup_target != .none and target == c.dedup_target) {
                    if (c.dedup_seen) return;
                    c.dedup_seen = true;
                }
                const args = c.em.func.extraInsts(args_range);
                const params = c.em.func.blockConst(target).params.items;
                var pred_label = c.em.block_labels[c.from_bb.index()];
                var lid = c.em.cfg.block_loop[c.from_bb.index()];
                while (lid != .none) : (lid = c.em.cfg.loops[lid.index()].parent) {
                    const li = &c.em.loop_info[lid.index()];
                    const header = c.em.cfg.loops[lid.index()].header;
                    if (c.from_bb == li.latch_bb and target == header and li.cont_tramp_label != 0) {
                        pred_label = li.cont_tramp_label;
                        break;
                    }
                    if (c.from_bb == header and li.split_header and pred_label == c.em.block_labels[c.from_bb.index()]) {
                        pred_label = li.header_body_label;
                    }
                }
                for (params, args) |pid, aid| {
                    if (c.em.func.instConst(aid).op == .gpu_shared_ptr) {
                        c.err = c.em.fail("phi_gpu_shared_ptr");
                        return;
                    }
                    c.em.phi_edges[pid.index()].append(c.em.gpa, .{
                        .pred_label = pred_label,
                        .val_inst = aid,
                    }) catch |e| {
                        c.err = e;
                        return;
                    };
                }
            }
        }.cb);
        if (pctx.err) |e| return e;
    }

    // Seed `.gpu_shared_ptr` origins before propagating to a fixed point through `ptr_add`
    // so derived shared pointers passed into block arguments are always rejected cleanly.
    for (cfg.rpo) |bb| {
        const blk = func.blockConst(bb);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.op == .gpu_shared_ptr) {
                em.ptr_origins[iid.index()] = .{ .shared = .{ .slot_idx = 0, .byte_off_id = 0 } };
            }
        }
    }
    var prop_changed = true;
    while (prop_changed) {
        prop_changed = false;
        for (cfg.rpo) |bb| {
            const blk = func.blockConst(bb);
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                if (inst.op == .ptr_add and em.ptr_origins[iid.index()] != .shared) {
                    if (em.ptr_origins[inst.data.bin.a.index()] == .shared) {
                        em.ptr_origins[iid.index()] = .{ .shared = .{ .slot_idx = 0, .byte_off_id = 0 } };
                        prop_changed = true;
                    }
                }
            }
        }
    }
    for (cfg.rpo) |bb| {
        for (func.blockConst(bb).params.items) |pid| {
            for (em.phi_edges[pid.index()].items) |edge| {
                if (em.ptr_origins[edge.val_inst.index()] == .shared) return em.fail("phi_shared_ptr");
            }
        }
    }
    // Reset temporary `.shared` markers before real emission so `.gpu_shared_ptr` / `.ptr_add`
    // recompute exact `(slot_idx, byte_off_id)` tuples in emission order.
    for (cfg.rpo) |bb| {
        for (func.blockConst(bb).insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.op == .ptr_add or inst.op == .gpu_shared_ptr) em.ptr_origins[iid.index()] = .none;
        }
    }

    // Emit function body in structured block order.
    const emit_order = try computeEmitOrder(gpa, func, &cfg, em.ipdom, em.loop_info);
    defer gpa.free(emit_order);

    const fn_id = em.allocId();
    const void_ty = try em.getVoidType();
    const fn_ty = try em.getVoidFnType();
    try em.emitOp(&em.body, .function, &.{ void_ty, fn_id, 0, fn_ty });

    for (emit_order) |bb| {
        const bi = bb.index();
        const blk = func.blockConst(bb);
        const lid = cfg.block_loop[bi];
        const loop_of_hdr: ?*const LoopEmitInfo = if (lid != .none and cfg.loops[lid.index()].header == bb)
            &em.loop_info[lid.index()]
        else
            null;

        try em.emitOp(&em.body, .label, &.{em.block_labels[bi]});

        // All `OpPhi` instructions must appear immediately after `OpLabel`.
        for (blk.params.items) |pid| {
            const p = func.instConst(pid);
            const p_ty = try em.getScalarType(p.ty);
            const edges = em.phi_edges[pid.index()].items;
            var phi_ops: std.ArrayListUnmanaged(u32) = .empty;
            defer phi_ops.deinit(gpa);
            try phi_ops.ensureTotalCapacity(gpa, 2 + edges.len * 2);
            phi_ops.appendAssumeCapacity(p_ty);
            phi_ops.appendAssumeCapacity(em.val_ids[pid.index()]);
            for (edges) |edge| {
                phi_ops.appendAssumeCapacity(em.val_ids[edge.val_inst.index()]);
                phi_ops.appendAssumeCapacity(edge.pred_label);
            }
            try em.emitOp(&em.body, .phi, phi_ops.items);
        }

        if (loop_of_hdr) |li| {
            if (li.split_header) {
                // Keep loop header dedicated to `OpLoopMerge; OpBranch %body` so inner
                // `OpSelectionMerge`s never collide with the loop's header/continue block.
                try em.emitOp(&em.body, .loop_merge, &.{ em.block_labels[li.merge_bb.index()], li.cont_spv_label, 0 });
                try em.emitOp(&em.body, .branch, &.{li.header_body_label});
                try em.emitOp(&em.body, .label, &.{li.header_body_label});
            }
        }

        for (blk.insts.items) |iid| {
            try em.emitInst(iid, bb, loop_of_hdr);
        }

        // Emit synthetic continue trampolines for every loop (inner or enclosing outer) latched by `bb`.
        var tramp_lid = lid;
        while (tramp_lid != .none) : (tramp_lid = cfg.loops[tramp_lid.index()].parent) {
            const li = &em.loop_info[tramp_lid.index()];
            if (li.latch_bb == bb and li.cont_tramp_label != 0) {
                const header = cfg.loops[tramp_lid.index()].header;
                try em.emitOp(&em.body, .label, &.{li.cont_tramp_label});
                try em.emitOp(&em.body, .branch, &.{em.block_labels[header.index()]});
            }
        }
    }

    try em.emitOp(&em.body, .function_end, &.{});

    // Assemble final SPIR-V 1.6 word stream in strict logical module layout order.
    var out: std.ArrayListUnmanaged(u32) = .empty;
    errdefer out.deinit(gpa);

    // 1. Header (bound patched after all sections are emitted).
    try out.appendSlice(gpa, &.{
        spv_magic,
        spv_version_1_6,
        spv_generator,
        em.next_id,
        0,
    });

    // 2. Capabilities (only emit optional caps that were actually used).
    try em.emitOp(&out, .capability, &.{Cap.shader});
    try em.emitOp(&out, .capability, &.{Cap.int64});
    try em.emitOp(&out, .capability, &.{Cap.physical_storage_buffer_addresses});
    if (em.need_float64) try em.emitOp(&out, .capability, &.{Cap.float64});
    if (em.need_int16) try em.emitOp(&out, .capability, &.{Cap.int16});
    if (em.need_int8) try em.emitOp(&out, .capability, &.{Cap.int8});
    if (em.need_int64_atomics) try em.emitOp(&out, .capability, &.{Cap.int64_atomics});
    if (em.need_sb16) try em.emitOp(&out, .capability, &.{Cap.storage_buffer_16bit_access});
    if (em.need_sb8) try em.emitOp(&out, .capability, &.{Cap.storage_buffer_8bit_access});
    if (em.need_gnu) try em.emitOp(&out, .capability, &.{Cap.group_non_uniform});
    if (em.need_gnu_arith) try em.emitOp(&out, .capability, &.{Cap.group_non_uniform_arithmetic});
    if (em.need_gnu_ballot) try em.emitOp(&out, .capability, &.{Cap.group_non_uniform_ballot});

    // 3. ExtInstImport (only when `fabs`/`fexp`/`fsqrt`/`fmin`/`fmax`/`fma` was emitted).
    if (em.glsl_ext_id != 0) {
        try em.emitOpStr(&out, .ext_inst_import, &.{em.glsl_ext_id}, "GLSL.std.450", &.{});
    }

    // 4. Memory model.
    try em.emitOp(&out, .memory_model, &.{ addressing_model_psb64, memory_model_glsl450 });

    // 5. Entry point (in SPIR-V 1.4+, lists all referenced Input, PushConstant, and Workgroup vars).
    try em.emitOpStr(&out, .entry_point, &.{ execution_model_gl_compute, fn_id }, opts.entry_name, em.interface_vars.items);

    // 6. Execution mode.
    try em.emitOp(&out, .execution_mode, &.{ fn_id, execution_mode_local_size, opts.workgroup_size[0], opts.workgroup_size[1], opts.workgroup_size[2] });

    // 7. Decorations, 8. Types/Constants/Globals, 9. Function Body.
    try out.appendSlice(gpa, em.decorations.items);
    try out.appendSlice(gpa, em.types.items);
    try out.appendSlice(gpa, em.body.items);

    out.items[3] = em.next_id;
    return out.toOwnedSlice(gpa);
}
