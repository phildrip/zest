//! Target-independent machine-level IR (`VFunc`, `VInst`, `TargetDesc`) for ZestSSA.
//!
//! Keeps 100% of x86_64 / AArch64 / RISC-V encoding details outside the shared
//! register allocator and MachineLICM passes. Architecture backends define a
//! `TargetDesc`, emit `VInst`s with opaque `arch_op: u16` tags and explicit
//! `RegConstraint`s (`any`, `fixed`, `tied`), run `regalloc.allocate`, and lower
//! the allocated `VInst`s + `Edit`s to target MIR.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

pub const RegClass = enum(u2) {
    gp,
    fp,
};

/// Opaque per-class physical register identifier (`0..63`), or `.none`.
/// Register numbers are scoped to `RegClass` (e.g. GP 0 and FP 0 are distinct banks).
pub const PhysReg = enum(u8) {
    none = 0xff,
    _,

    pub inline fn fromIndex(idx: u6) PhysReg {
        return @fromBackingInt(@intCast(idx));
    }

    pub inline fn isValid(self: PhysReg) bool {
        return @backingInt(self) < 64;
    }

    pub inline fn index(self: PhysReg) u6 {
        assert(self.isValid());
        return @intCast(@backingInt(self));
    }

    pub inline fn mask(self: PhysReg) u64 {
        return @as(u64, 1) << self.index();
    }
};

pub const VReg = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    pub inline fn fromIndex(idx: u32) VReg {
        assert(idx != std.math.maxInt(u32));
        return @fromBackingInt(@intCast(idx));
    }

    pub inline fn index(self: VReg) u32 {
        assert(self != .none);
        return @backingInt(self);
    }
};

pub const MBlockId = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    pub inline fn fromIndex(idx: u32) MBlockId {
        assert(idx != std.math.maxInt(u32));
        return @fromBackingInt(@intCast(idx));
    }

    pub inline fn index(self: MBlockId) u32 {
        assert(self != .none);
        return @backingInt(self);
    }
};

pub const VInstId = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    pub inline fn fromIndex(idx: u32) VInstId {
        assert(idx != std.math.maxInt(u32));
        return @fromBackingInt(@intCast(idx));
    }

    pub inline fn index(self: VInstId) u32 {
        assert(self != .none);
        return @backingInt(self);
    }
};

pub const SpillSlot = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    pub inline fn fromIndex(idx: u32) SpillSlot {
        assert(idx != std.math.maxInt(u32));
        return @fromBackingInt(@intCast(idx));
    }

    pub inline fn index(self: SpillSlot) u32 {
        assert(self != .none);
        return @backingInt(self);
    }
};

pub const ExtraRange = struct {
    start: u32 = 0,
    len: u32 = 0,
};

pub const TargetError = error{
    InvalidTargetDesc,
};

/// Target-independent register file description passed into `regalloc`.
pub const TargetDesc = struct {
    /// Bitmask of allocatable general-purpose registers (bits 0..63).
    gp_allocatable: u64,
    /// Bitmask of allocatable floating-point / vector registers (bits 0..63).
    fp_allocatable: u64,
    /// Caller-saved subset of `gp_allocatable`.
    gp_caller_saved: u64,
    /// Callee-saved subset of `gp_allocatable`.
    gp_callee_saved: u64,
    /// Caller-saved subset of `fp_allocatable`.
    fp_caller_saved: u64,
    /// Callee-saved subset of `fp_allocatable`.
    fp_callee_saved: u64,
    /// Extra FP registers clobbered across calls only for wide vector values
    /// (`byte_size > 8`, e.g. `v8..v15` on AAPCS64 where callees preserve only
    /// the lower 64 bits `d8..d15`). Applied to live-across-call spilling and
    /// reload-cache invalidation without polluting `used_callee_saved_fp`.
    fp_call_clobbers_wide: u64 = 0,
    /// Reserved GP scratch register (NOT in `gp_allocatable`) used exclusively
    /// by `regalloc` for parallel-copy cycle breaking and spill-to-spill transfers.
    scratch_gp: PhysReg,
    /// Reserved FP scratch register (NOT in `fp_allocatable`) used exclusively
    /// by `regalloc` for parallel-copy cycle breaking and spill-to-spill transfers.
    scratch_fp: PhysReg,

    pub inline fn allocatableMask(self: TargetDesc, rc: RegClass) u64 {
        return switch (rc) {
            .gp => self.gp_allocatable,
            .fp => self.fp_allocatable,
        };
    }

    pub inline fn callerSavedMask(self: TargetDesc, rc: RegClass) u64 {
        return switch (rc) {
            .gp => self.gp_caller_saved,
            .fp => self.fp_caller_saved,
        };
    }

    pub inline fn calleeSavedMask(self: TargetDesc, rc: RegClass) u64 {
        return switch (rc) {
            .gp => self.gp_callee_saved,
            .fp => self.fp_callee_saved,
        };
    }

    pub inline fn scratchReg(self: TargetDesc, rc: RegClass) PhysReg {
        return switch (rc) {
            .gp => self.scratch_gp,
            .fp => self.scratch_fp,
        };
    }

    pub fn validate(self: TargetDesc) TargetError!void {
        if (self.gp_allocatable == 0 or self.fp_allocatable == 0) return error.InvalidTargetDesc;
        if ((self.gp_caller_saved & self.gp_callee_saved) != 0) return error.InvalidTargetDesc;
        if ((self.gp_caller_saved | self.gp_callee_saved) != self.gp_allocatable) return error.InvalidTargetDesc;
        if ((self.fp_caller_saved & self.fp_callee_saved) != 0) return error.InvalidTargetDesc;
        if ((self.fp_caller_saved | self.fp_callee_saved) != self.fp_allocatable) return error.InvalidTargetDesc;
        if ((self.fp_call_clobbers_wide & ~self.fp_allocatable) != 0) return error.InvalidTargetDesc;
        if (!self.scratch_gp.isValid() or !self.scratch_fp.isValid()) return error.InvalidTargetDesc;
        if ((self.gp_allocatable & self.scratch_gp.mask()) != 0) return error.InvalidTargetDesc;
        if ((self.fp_allocatable & self.scratch_fp.mask()) != 0) return error.InvalidTargetDesc;
    }
};

pub const RegConstraint = union(enum) {
    /// Any allocatable register in the operand's `RegClass`.
    any,
    /// Exact physical register in the operand's `RegClass`.
    fixed: PhysReg,
    /// Valid only on `.def` operands: must share the exact physical register
    /// assigned to operand index `tied` (which must be a `.use` of the same
    /// instruction and same `RegClass`). Used for two-address ISAs (e.g. x86).
    tied: u8,
};

pub const OperandKind = enum(u2) {
    /// Read at instruction entry (`pos`).
    use,
    /// Written at instruction exit (`pos + 1`); may reuse a dying `.use` reg.
    def,
    /// Written before inputs finish reading (`pos..pos + 1`); must not alias any `.use`.
    early_def,
};

pub const Operand = struct {
    vreg: VReg,
    kind: OperandKind,
    constraint: RegConstraint = .any,
};

pub const VRegInfo = struct {
    class: RegClass,
    byte_size: u8 = 8,
};

pub const VInstFlags = packed struct(u8) {
    is_call: bool = false,
    is_terminator: bool = false,
    is_move: bool = false,
    is_ret: bool = false,
    is_hoistable: bool = false,
    /// Pure, zero-use, zero-clobber, scratch-free single-def op that RA may rematerialize instead of spilling.
    is_remat: bool = false,
    /// Target explicitly guarantees that emitting this instruction NEVER reads or clobbers
    /// `target.scratch_gp` internally, so `legalizeInst` may use `target.scratch_gp` as a
    /// single temporary GP operand register before emergency-spilling a live-through GP register.
    allow_scratch_gp_temp: bool = false,
    _pad: u1 = 0,
};

/// Generic virtual machine instruction.
pub const VInst = struct {
    /// Architecture-specific opcode (opaque to shared `mach` / `regalloc` code).
    arch_op: u16,
    flags: VInstFlags = .{},
    /// Architecture-specific payload / immediate index (opaque to shared code).
    payload: u32 = 0,
    /// Slice of `Operand`s in `VFunc.operands`.
    operands: ExtraRange = .{},
    /// Physical GP registers clobbered during this instruction (e.g. call ABI or implicit outputs).
    clobbers_gp: u64 = 0,
    /// Physical FP registers clobbered during this instruction.
    clobbers_fp: u64 = 0,

    pub inline fn clobbersMask(self: VInst, rc: RegClass) u64 {
        return switch (rc) {
            .gp => self.clobbers_gp,
            .fp => self.clobbers_fp,
        };
    }
};

pub const MEdge = struct {
    target: MBlockId,
    /// Slice of `VReg`s in `VFunc.edge_args` passed to `target`'s block params.
    args: ExtraRange = .{},
};

pub const MBlock = struct {
    params: std.ArrayListUnmanaged(VReg) = .empty,
    insts: std.ArrayListUnmanaged(VInstId) = .empty,
    succs: std.ArrayListUnmanaged(MEdge) = .empty,
    loop_depth: u16 = 0,
    is_cold: bool = false,
    is_trampoline: bool = false,

    pub fn deinit(self: *MBlock, gpa: Allocator) void {
        self.params.deinit(gpa);
        self.insts.deinit(gpa);
        self.succs.deinit(gpa);
    }
};

pub const VFunc = struct {
    name: []const u8,
    target: TargetDesc,
    vregs: std.ArrayListUnmanaged(VRegInfo) = .empty,
    insts: std.ArrayListUnmanaged(VInst) = .empty,
    operands: std.ArrayListUnmanaged(Operand) = .empty,
    blocks: std.ArrayListUnmanaged(MBlock) = .empty,
    edge_args: std.ArrayListUnmanaged(VReg) = .empty,

    pub fn init(name: []const u8, target: TargetDesc) VFunc {
        return .{
            .name = name,
            .target = target,
        };
    }

    pub fn deinit(self: *VFunc, gpa: Allocator) void {
        for (self.blocks.items) |*b| b.deinit(gpa);
        self.blocks.deinit(gpa);
        self.vregs.deinit(gpa);
        self.insts.deinit(gpa);
        self.operands.deinit(gpa);
        self.edge_args.deinit(gpa);
    }

    pub fn addVReg(self: *VFunc, gpa: Allocator, class: RegClass, byte_size: u8) Allocator.Error!VReg {
        assert(byte_size > 0);
        const id = VReg.fromIndex(@intCast(self.vregs.items.len));
        try self.vregs.append(gpa, .{ .class = class, .byte_size = byte_size });
        return id;
    }

    pub fn vregInfo(self: *const VFunc, v: VReg) VRegInfo {
        return self.vregs.items[v.index()];
    }

    pub fn addBlock(self: *VFunc, gpa: Allocator) Allocator.Error!MBlockId {
        const id = MBlockId.fromIndex(@intCast(self.blocks.items.len));
        try self.blocks.append(gpa, .{});
        return id;
    }

    pub fn block(self: *VFunc, b: MBlockId) *MBlock {
        return &self.blocks.items[b.index()];
    }

    pub fn blockConst(self: *const VFunc, b: MBlockId) *const MBlock {
        return &self.blocks.items[b.index()];
    }

    pub fn addBlockParam(self: *VFunc, gpa: Allocator, b: MBlockId, class: RegClass, byte_size: u8) Allocator.Error!VReg {
        const v = try self.addVReg(gpa, class, byte_size);
        try self.blocks.items[b.index()].params.append(gpa, v);
        return v;
    }

    pub fn appendInst(
        self: *VFunc,
        gpa: Allocator,
        b: MBlockId,
        arch_op: u16,
        ops: []const Operand,
        opts: struct {
            flags: VInstFlags = .{},
            payload: u32 = 0,
            clobbers_gp: u64 = 0,
            clobbers_fp: u64 = 0,
        },
    ) Allocator.Error!VInstId {
        const start: u32 = @intCast(self.operands.items.len);
        try self.operands.appendSlice(gpa, ops);
        const id = VInstId.fromIndex(@intCast(self.insts.items.len));
        try self.insts.append(gpa, .{
            .arch_op = arch_op,
            .flags = opts.flags,
            .payload = opts.payload,
            .operands = .{ .start = start, .len = @intCast(ops.len) },
            .clobbers_gp = opts.clobbers_gp,
            .clobbers_fp = opts.clobbers_fp,
        });
        try self.blocks.items[b.index()].insts.append(gpa, id);
        return id;
    }

    pub fn addEdge(self: *VFunc, gpa: Allocator, from: MBlockId, target: MBlockId, args: []const VReg) Allocator.Error!void {
        const start: u32 = @intCast(self.edge_args.items.len);
        try self.edge_args.appendSlice(gpa, args);
        try self.blocks.items[from.index()].succs.append(gpa, .{
            .target = target,
            .args = .{ .start = start, .len = @intCast(args.len) },
        });
    }

    pub fn instOperands(self: *const VFunc, id: VInstId) []const Operand {
        const r = self.insts.items[id.index()].operands;
        return self.operands.items[r.start .. r.start + r.len];
    }

    pub fn edgeArgs(self: *const VFunc, edge: MEdge) []const VReg {
        return self.edge_args.items[edge.args.start .. edge.args.start + edge.args.len];
    }
};

/// Splits every critical edge `u -> v` (where `u.succs.len > 1` AND `v` has
/// `in_edge_count > 1`, counting duplicate edges and the implicit function-entry
/// edge into `bb0`), and also splits any 1-successor edge with arguments whose
/// source block ends in a terminator with `.use` operands (so edge edits never
/// clobber terminator inputs).
///
/// After this pass, every edge with arguments satisfies either:
/// - `u.succs.len == 1` with no terminator `.use` operands (place parallel-copy
///   edits at end of `u` before jump), or
/// - `in_edge_count[v] == 1` and `v != bb0` (place parallel-copy edits at entry of `v`).
pub fn splitCriticalEdges(gpa: Allocator, vfunc: *VFunc) Allocator.Error!u32 {
    const orig_n = vfunc.blocks.items.len;
    if (orig_n == 0) return 0;

    const in_edges = try gpa.alloc(u32, orig_n);
    defer gpa.free(in_edges);
    @memset(in_edges, 0);
    // Implicit function-entry predecessor into `bb0`.
    in_edges[0] = 1;

    for (vfunc.blocks.items) |*blk| {
        for (blk.succs.items) |edge| {
            in_edges[edge.target.index()] += 1;
        }
    }

    var split_count: u32 = 0;
    for (0..orig_n) |ui| {
        const num_succs = vfunc.blocks.items[ui].succs.items.len;
        if (num_succs == 0) continue;

        if (num_succs == 1) {
            const orig_edge = vfunc.blocks.items[ui].succs.items[0];
            const blk_insts = vfunc.blocks.items[ui].insts.items;
            if (blk_insts.len == 0) continue;
            const last_iid = blk_insts[blk_insts.len - 1];
            const last_inst = vfunc.insts.items[last_iid.index()];
            if (!last_inst.flags.is_terminator) continue;
            var has_use = false;
            for (vfunc.instOperands(last_iid)) |op| {
                if (op.kind == .use) {
                    has_use = true;
                    break;
                }
            }
            if (!has_use) continue;

            const vi = orig_edge.target.index();
            const u_depth = vfunc.blocks.items[ui].loop_depth;
            const v_depth = vfunc.blocks.items[vi].loop_depth;
            const u_cold = vfunc.blocks.items[ui].is_cold;
            const v_cold = vfunc.blocks.items[vi].is_cold;

            const tramp_id = try vfunc.addBlock(gpa);
            const tramp = vfunc.block(tramp_id);
            tramp.loop_depth = @min(u_depth, v_depth);
            tramp.is_cold = u_cold or v_cold;
            tramp.is_trampoline = true;
            try tramp.succs.append(gpa, orig_edge);

            vfunc.blocks.items[ui].succs.items[0] = .{
                .target = tramp_id,
                .args = .{},
            };
            split_count += 1;
            continue;
        }

        for (0..num_succs) |si| {
            const orig_edge = vfunc.blocks.items[ui].succs.items[si];
            const vi = orig_edge.target.index();
            if (in_edges[vi] <= 1) continue;

            const u_depth = vfunc.blocks.items[ui].loop_depth;
            const v_depth = vfunc.blocks.items[vi].loop_depth;
            const u_cold = vfunc.blocks.items[ui].is_cold;
            const v_cold = vfunc.blocks.items[vi].is_cold;

            const tramp_id = try vfunc.addBlock(gpa);
            const tramp = vfunc.block(tramp_id);
            tramp.loop_depth = @min(u_depth, v_depth);
            tramp.is_cold = u_cold or v_cold;
            tramp.is_trampoline = true;
            try tramp.succs.append(gpa, orig_edge);

            vfunc.blocks.items[ui].succs.items[si] = .{
                .target = tramp_id,
                .args = .{},
            };
            split_count += 1;
        }
    }
    return split_count;
}
