//! Flat data-oriented lazy `ComputeGraph` (`UOp` arena + hash-consing CSE), zero-copy
//! `rangeify` view lowering, single-pass `redomap` fusion, and `BEAM`-lite live GPU
//! autotuner with BLAKE3 schedule caching.
//!
//! Why: Separates tensor DAG construction and schedule exploration from backend code
//! emission so arbitrary elementwise, view (`reshape`, `transpose2d`, `broadcast_row`,
//! `broadcast_col`), and row-reduction expressions fuse directly into ONE descriptor-free
//! SPIR-V 1.6 kernel via `ZestSSA -> verify -> gvn -> licm -> gpu_uniformity -> emit_spv`
//! with zero intermediate DRAM allocations.
//!
//! How:
//! - Nodes live in a dense `ArrayListUnmanaged(UOp)` (24 bytes/node, zero implicit padding)
//!   indexed by `UOpId`. An open-addressed linear-probing table deduplicates structurally
//!   identical nodes on insertion (automatic CSE).
//! - Views lower purely by coordinate transformation (`rangeify`): `transpose2d` swaps
//!   `(r, c) -> (c, r)`, `broadcast_row` maps `(r, c) -> (0, c)`, `broadcast_col` maps
//!   `(r, c) -> (0, r)`, and `reshape` flattens then unflattens via `div_u`/`rem_u` (or
//!   shifts/masks for power-of-two widths).
//! - `redomap` fuses any upstream elementwise/view DAG directly into the per-thread loop
//!   of a single-pass workgroup reduction combining portable `subgroup_id`/`num_subgroups`
//!   subgroup collectives with a race-free shared-memory binary tree reduction.
//! - `beamTune` computes a canonical 32-byte BLAKE3 key over the reachable subgraph
//!   topology/ops and `(vendor_id, device_id)`, returning cached winners in nanoseconds or
//!   benchmarking candidates live on `std.zest.gpu.Device`.
//! - Floating-point `max`/`min` emit `GLSL.std.450 FMax`/`FMin` (finite/non-NaN operands
//!   assumed for cross-vendor determinism; `reduceMaxRow` uses `OpGroupNonUniformFMax`).

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const gpu = std.zest.gpu;
const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const verify_mod = @import("verify.zig");
const gvn = @import("gvn.zig");
const licm = @import("licm.zig");
const gpu_uniformity = @import("gpu_uniformity.zig");
const emit_spv = @import("arch/spirv/emit_spv.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const MemFlags = ir.MemFlags;
const Cfg = cfg_mod.Cfg;

const gpu_target: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

/// Push-constant root layout: `out_ptr(8) + dim0(4) + dim1(4) + input_ptrs[0..N](8*N)`.
/// Fits up to 14 distinct input buffers inside Vulkan's guaranteed 128-byte minimum.
pub const max_push_const_bytes: usize = 128;
pub const max_inputs: usize = (max_push_const_bytes - 16) / 8;

/// Errors returned by graph construction, lowering, push-constant encoding, and autotuning.
pub const GraphError = error{
    InvalidShape,
    ShapeMismatch,
    InvalidUOpId,
    InvalidSchedule,
    UnsupportedFusion,
    TooManyInputs,
    BufferTooSmall,
    MissingInputBuffer,
    NullDevicePointer,
    AliasedBuffer,
    EmptyCandidates,
    PushConstantLimitExceeded,
} || verify_mod.VerifyError || emit_spv.EmitError || Allocator.Error;

/// Dense handle into `ComputeGraph.nodes`.
///
/// Using a 32-bit index keeps `UOp` records compact (24 bytes) and avoids heap pointers.
pub const UOpId = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    /// Returns the dense array slot backing this handle.
    pub inline fn index(self: UOpId) u32 {
        assert(self != .none);
        return @backingInt(self);
    }

    /// Wraps a dense array slot into a `UOpId` handle.
    pub inline fn fromIndex(i: u32) UOpId {
        assert(i != std.math.maxInt(u32));
        return @fromBackingInt(i);
    }
};

/// Logical tensor shape supporting scalars (`rank == 0`), 1D (`[n]`), and 2D (`[rows, cols]`).
pub const Shape = struct {
    rank: u8,
    dims: [2]u32,

    /// Returns the scalar broadcast shape (`rank == 0`).
    pub fn scalar() Shape {
        return .{ .rank = 0, .dims = .{ 1, 1 } };
    }

    /// Returns a 1D tensor shape `[n]`.
    pub fn d1(n: u32) Shape {
        return .{ .rank = 1, .dims = .{ n, 1 } };
    }

    /// Returns a 2D row-major tensor shape `[rows, cols]`.
    pub fn d2(rows: u32, cols: u32) Shape {
        return .{ .rank = 2, .dims = .{ rows, cols } };
    }

    /// Returns `true` when both shapes have identical rank and active dimensions.
    pub fn eql(a: Shape, b: Shape) bool {
        if (a.rank != b.rank) return false;
        return switch (a.rank) {
            0 => true,
            1 => a.dims[0] == b.dims[0],
            2 => a.dims[0] == b.dims[0] and a.dims[1] == b.dims[1],
            else => false,
        };
    }

    /// Returns total element count widened to `u64` to avoid 32-bit overflow during checks.
    pub fn numel(self: Shape) u64 {
        return switch (self.rank) {
            0 => 1,
            1 => self.dims[0],
            2 => @as(u64, self.dims[0]) * @as(u64, self.dims[1]),
            else => 0,
        };
    }

    /// Ensures tensor rank is 1 or 2, all active dimensions are non-zero, and `numel <= maxInt(u32)`.
    pub fn validateTensor(self: Shape) GraphError!void {
        if (self.rank != 1 and self.rank != 2) return error.InvalidShape;
        if (self.dims[0] == 0) return error.InvalidShape;
        if (self.rank == 2 and self.dims[1] == 0) return error.InvalidShape;
        if (self.numel() > std.math.maxInt(u32)) return error.InvalidShape;
    }
};

/// Operation tag stored in each flat `UOp` node.
pub const UOpKind = enum(u8) {
    input,
    const_f32,
    neg,
    abs,
    sqrt,
    exp,
    silu,
    recip,
    add,
    sub,
    mul,
    div,
    max,
    min,
    reshape,
    transpose2d,
    broadcast_row,
    broadcast_col,
    reduce_sum_row,
    reduce_max_row,

    /// Returns `true` for row-wise reduction ops that anchor a `redomap` kernel.
    pub fn isReduce(self: UOpKind) bool {
        return self == .reduce_sum_row or self == .reduce_max_row;
    }
};

/// Compact 24-byte flat graph node with zero implicit padding.
///
/// Field ordering places `op`/`rank`/`_pad` together before 32-bit fields so 2.66 nodes
/// fit per 64-byte cache line and byte-level hashing touches initialized fields only.
pub const UOp = struct {
    op: UOpKind,
    rank: u8,
    _pad: u16 = 0,
    dim0: u32,
    dim1: u32,
    src0: UOpId = .none,
    src1: UOpId = .none,
    /// Input buffer index for `.input`, IEEE-754 `f32` bits for `.const_f32`, else `0`.
    imm: u32 = 0,

    /// Extracts the normalized `Shape` represented by this node.
    pub fn shape(self: UOp) Shape {
        return .{ .rank = self.rank, .dims = .{ self.dim0, self.dim1 } };
    }

    /// Structural equality across every field so hash-consing never merges distinct ops,
    /// operand orders, shapes, buffer indices, or IEEE-754 bit patterns (e.g. `-0.0` vs `+0.0`).
    fn eql(a: UOp, b: UOp) bool {
        return a.op == b.op and
            a.rank == b.rank and
            a.dim0 == b.dim0 and
            a.dim1 == b.dim1 and
            a.src0 == b.src0 and
            a.src1 == b.src1 and
            a.imm == b.imm;
    }
};

comptime {
    assert(@sizeOf(UOp) == 24);
}

/// Computes a fast 64-bit hash over all initialized fields of a `UOp`.
fn hashUOp(u: UOp) u64 {
    return std.hash.Wyhash.hash(0x5E57_69A0, std.mem.asBytes(&u));
}

/// Lazy compute graph storing deduplicated `UOp` nodes in a flat arena.
///
/// Calling any builder twice with identical opcode, shape, operands, and immediate returns
/// the exact same `UOpId` via open-addressed hash-consing (automatic CSE).
pub const ComputeGraph = struct {
    nodes: std.ArrayListUnmanaged(UOp) = .empty,
    table: []UOpId = &.{},

    /// Returns an empty `ComputeGraph` with zero heap allocations.
    pub fn init() ComputeGraph {
        return .{};
    }

    /// Releases the flat node arena and hash-consing table.
    pub fn deinit(self: *ComputeGraph, gpa: Allocator) void {
        self.nodes.deinit(gpa);
        if (self.table.len != 0) gpa.free(self.table);
        self.* = undefined;
    }

    /// Validates that `id` refers to an existing node in this graph and returns its pointer.
    fn getNode(self: *const ComputeGraph, id: UOpId) GraphError!*const UOp {
        if (id == .none or id.index() >= self.nodes.items.len) return error.InvalidUOpId;
        return &self.nodes.items[id.index()];
    }

    /// Returns the logical `Shape` of `id`.
    pub fn shapeOf(self: *const ComputeGraph, id: UOpId) Shape {
        return self.nodes.items[id.index()].shape();
    }

    /// Rebuilds the open-addressed hash table at `new_cap` (must be a power of two).
    fn rehash(self: *ComputeGraph, gpa: Allocator, new_cap: usize) Allocator.Error!void {
        assert(std.math.isPowerOfTwo(new_cap));
        const new_tbl = try gpa.alloc(UOpId, new_cap);
        @memset(new_tbl, .none);
        const mask = new_cap - 1;
        for (self.nodes.items, 0..) |node, idx| {
            var slot = @as(usize, @truncate(hashUOp(node))) & mask;
            while (new_tbl[slot] != .none) {
                slot = (slot + 1) & mask;
            }
            new_tbl[slot] = UOpId.fromIndex(@intCast(idx));
        }
        if (self.table.len != 0) gpa.free(self.table);
        self.table = new_tbl;
    }

    /// Returns the canonical `UOpId` for `u`, probing before rehashing so CSE hits at the
    /// 75% load-factor threshold never trigger unnecessary table growth.
    fn intern(self: *ComputeGraph, gpa: Allocator, u: UOp) Allocator.Error!UOpId {
        if (self.table.len != 0) {
            const mask = self.table.len - 1;
            var slot = @as(usize, @truncate(hashUOp(u))) & mask;
            while (true) {
                const existing = self.table[slot];
                if (existing == .none) break;
                if (UOp.eql(self.nodes.items[existing.index()], u)) return existing;
                slot = (slot + 1) & mask;
            }
            if ((self.nodes.items.len + 1) * 4 <= self.table.len * 3) {
                const id = UOpId.fromIndex(@intCast(self.nodes.items.len));
                try self.nodes.append(gpa, u);
                self.table[slot] = id;
                return id;
            }
            try self.rehash(gpa, self.table.len * 2);
        } else {
            try self.rehash(gpa, 16);
        }
        const mask = self.table.len - 1;
        var slot = @as(usize, @truncate(hashUOp(u))) & mask;
        while (self.table[slot] != .none) {
            slot = (slot + 1) & mask;
        }
        const id = UOpId.fromIndex(@intCast(self.nodes.items.len));
        try self.nodes.append(gpa, u);
        self.table[slot] = id;
        return id;
    }

    /// Declares an `f32` tensor input bound to runtime buffer index `buf_idx`.
    pub fn input(self: *ComputeGraph, gpa: Allocator, buf_idx: u32, shape: Shape) GraphError!UOpId {
        try shape.validateTensor();
        const norm_d1: u32 = if (shape.rank == 1) 1 else shape.dims[1];
        return self.intern(gpa, .{
            .op = .input,
            .rank = shape.rank,
            .dim0 = shape.dims[0],
            .dim1 = norm_d1,
            .imm = buf_idx,
        });
    }

    /// Declares a scalar `f32` constant hashed by exact IEEE-754 bit representation.
    pub fn constF32(self: *ComputeGraph, gpa: Allocator, val: f32) GraphError!UOpId {
        return self.intern(gpa, .{
            .op = .const_f32,
            .rank = 0,
            .dim0 = 1,
            .dim1 = 1,
            .imm = @bitCast(val),
        });
    }

    /// Validates and interns a unary elementwise op preserving `src`'s shape.
    fn unary(self: *ComputeGraph, gpa: Allocator, op: UOpKind, src: UOpId) GraphError!UOpId {
        const s = (try self.getNode(src)).shape();
        return self.intern(gpa, .{
            .op = op,
            .rank = s.rank,
            .dim0 = s.dims[0],
            .dim1 = s.dims[1],
            .src0 = src,
        });
    }

    /// Validates shape compatibility (exact match or scalar broadcast) and interns a binary op.
    fn binary(self: *ComputeGraph, gpa: Allocator, op: UOpKind, a: UOpId, b: UOpId) GraphError!UOpId {
        const sa = (try self.getNode(a)).shape();
        const sb = (try self.getNode(b)).shape();
        const out_shape = if (sa.rank == 0)
            sb
        else if (sb.rank == 0)
            sa
        else if (sa.eql(sb))
            sa
        else
            return error.ShapeMismatch;
        return self.intern(gpa, .{
            .op = op,
            .rank = out_shape.rank,
            .dim0 = out_shape.dims[0],
            .dim1 = out_shape.dims[1],
            .src0 = a,
            .src1 = b,
        });
    }

    pub fn neg(self: *ComputeGraph, gpa: Allocator, x: UOpId) GraphError!UOpId {
        return self.unary(gpa, .neg, x);
    }

    pub fn abs(self: *ComputeGraph, gpa: Allocator, x: UOpId) GraphError!UOpId {
        return self.unary(gpa, .abs, x);
    }

    pub fn sqrt(self: *ComputeGraph, gpa: Allocator, x: UOpId) GraphError!UOpId {
        return self.unary(gpa, .sqrt, x);
    }

    pub fn exp(self: *ComputeGraph, gpa: Allocator, x: UOpId) GraphError!UOpId {
        return self.unary(gpa, .exp, x);
    }

    pub fn silu(self: *ComputeGraph, gpa: Allocator, x: UOpId) GraphError!UOpId {
        return self.unary(gpa, .silu, x);
    }

    pub fn recip(self: *ComputeGraph, gpa: Allocator, x: UOpId) GraphError!UOpId {
        return self.unary(gpa, .recip, x);
    }

    pub fn add(self: *ComputeGraph, gpa: Allocator, a: UOpId, b: UOpId) GraphError!UOpId {
        return self.binary(gpa, .add, a, b);
    }

    pub fn sub(self: *ComputeGraph, gpa: Allocator, a: UOpId, b: UOpId) GraphError!UOpId {
        return self.binary(gpa, .sub, a, b);
    }

    pub fn mul(self: *ComputeGraph, gpa: Allocator, a: UOpId, b: UOpId) GraphError!UOpId {
        return self.binary(gpa, .mul, a, b);
    }

    pub fn div(self: *ComputeGraph, gpa: Allocator, a: UOpId, b: UOpId) GraphError!UOpId {
        return self.binary(gpa, .div, a, b);
    }

    /// Elementwise maximum (assumes finite/non-NaN operands for cross-vendor determinism).
    pub fn max(self: *ComputeGraph, gpa: Allocator, a: UOpId, b: UOpId) GraphError!UOpId {
        return self.binary(gpa, .max, a, b);
    }

    /// Elementwise minimum (assumes finite/non-NaN operands for cross-vendor determinism).
    pub fn min(self: *ComputeGraph, gpa: Allocator, a: UOpId, b: UOpId) GraphError!UOpId {
        return self.binary(gpa, .min, a, b);
    }

    /// Zero-copy view reinterpreting `src` as `new_shape` with equal element count.
    pub fn reshape(self: *ComputeGraph, gpa: Allocator, src: UOpId, new_shape: Shape) GraphError!UOpId {
        const s = (try self.getNode(src)).shape();
        if (s.rank == 0) return error.InvalidShape;
        try new_shape.validateTensor();
        if (s.numel() != new_shape.numel()) return error.InvalidShape;
        const norm_d1: u32 = if (new_shape.rank == 1) 1 else new_shape.dims[1];
        return self.intern(gpa, .{
            .op = .reshape,
            .rank = new_shape.rank,
            .dim0 = new_shape.dims[0],
            .dim1 = norm_d1,
            .src0 = src,
        });
    }

    /// Zero-copy 2D transpose mapping output `(r, c)` to source `(c, r)`.
    pub fn transpose2d(self: *ComputeGraph, gpa: Allocator, src: UOpId) GraphError!UOpId {
        const s = (try self.getNode(src)).shape();
        if (s.rank != 2) return error.InvalidShape;
        return self.intern(gpa, .{
            .op = .transpose2d,
            .rank = 2,
            .dim0 = s.dims[1],
            .dim1 = s.dims[0],
            .src0 = src,
        });
    }

    /// Zero-copy broadcast of a 1D vector `[cols]` across `rows`, producing `[rows, cols]`.
    pub fn broadcastRow(self: *ComputeGraph, gpa: Allocator, src_1d: UOpId, rows: u32) GraphError!UOpId {
        const s = (try self.getNode(src_1d)).shape();
        if (s.rank != 1 or rows == 0) return error.InvalidShape;
        if (@as(u64, rows) * @as(u64, s.dims[0]) > std.math.maxInt(u32)) return error.InvalidShape;
        return self.intern(gpa, .{
            .op = .broadcast_row,
            .rank = 2,
            .dim0 = rows,
            .dim1 = s.dims[0],
            .src0 = src_1d,
        });
    }

    /// Zero-copy broadcast of a 1D vector `[rows]` across `cols`, producing `[rows, cols]`.
    pub fn broadcastCol(self: *ComputeGraph, gpa: Allocator, src_1d: UOpId, cols: u32) GraphError!UOpId {
        const s = (try self.getNode(src_1d)).shape();
        if (s.rank != 1 or cols == 0) return error.InvalidShape;
        if (@as(u64, s.dims[0]) * @as(u64, cols) > std.math.maxInt(u32)) return error.InvalidShape;
        return self.intern(gpa, .{
            .op = .broadcast_col,
            .rank = 2,
            .dim0 = s.dims[0],
            .dim1 = cols,
            .src0 = src_1d,
        });
    }

    /// Row-wise sum reduction mapping 2D `[rows, cols]` to 1D `[rows]`.
    pub fn reduceSumRow(self: *ComputeGraph, gpa: Allocator, src_2d: UOpId) GraphError!UOpId {
        const s = (try self.getNode(src_2d)).shape();
        if (s.rank != 2) return error.InvalidShape;
        return self.intern(gpa, .{
            .op = .reduce_sum_row,
            .rank = 1,
            .dim0 = s.dims[0],
            .dim1 = 1,
            .src0 = src_2d,
        });
    }

    /// Row-wise max reduction mapping 2D `[rows, cols]` to 1D `[rows]` (finite/-inf inputs).
    pub fn reduceMaxRow(self: *ComputeGraph, gpa: Allocator, src_2d: UOpId) GraphError!UOpId {
        const s = (try self.getNode(src_2d)).shape();
        if (s.rank != 2) return error.InvalidShape;
        return self.intern(gpa, .{
            .op = .reduce_max_row,
            .rank = 1,
            .dim0 = s.dims[0],
            .dim1 = 1,
            .src0 = src_2d,
        });
    }
};

/// Kernel execution schedule explored by `compileToSpirv` and `beamTune`.
pub const Schedule = struct {
    /// Local X workgroup size (supported: `64`, `128`, `256`).
    workgroup_size: u32 = 64,
    /// Contiguous elements processed per thread in elementwise kernels (supported: `1`, `2`, `4`).
    unroll_x: u32 = 1,

    /// Validates that schedule dimensions fall within supported SPIR-V lowering families.
    pub fn validate(self: Schedule) GraphError!void {
        if (self.workgroup_size != 64 and self.workgroup_size != 128 and self.workgroup_size != 256) {
            return error.InvalidSchedule;
        }
        if (self.unroll_x != 1 and self.unroll_x != 2 and self.unroll_x != 4) {
            return error.InvalidSchedule;
        }
    }
};

/// Lowering strategy selected from the sink `UOp`.
pub const KernelMode = enum(u8) {
    elementwise,
    row_reduce,
};

/// Runtime dispatch and push-constant metadata describing a compiled SPIR-V kernel.
pub const KernelMeta = struct {
    mode: KernelMode,
    num_inputs: u32,
    /// Sorted unique graph `buf_idx` bound to each contiguous push-constant slot `0..num_inputs`.
    input_buf_indices: [max_inputs]u32 = @splat(0),
    push_const_size: u32,
    workgroup_size: u32,
    unroll_x: u32,
    out_shape: Shape,
    compile_us: f64,

    /// Computes the Vulkan compute dispatch grid covering `out_shape` for this schedule.
    pub fn dispatchGrid(self: KernelMeta) gpu.DispatchDims {
        return switch (self.mode) {
            .elementwise => blk: {
                const total: u64 = self.out_shape.numel();
                const elems_per_wg: u64 = @as(u64, self.workgroup_size) * @as(u64, self.unroll_x);
                const gx: u32 = @intCast(@divCeil(total, elems_per_wg));
                break :blk gpu.DispatchDims.linear(@max(gx, 1));
            },
            .row_reduce => gpu.DispatchDims.linear(self.out_shape.dims[0]),
        };
    }

    /// Encodes `out_ptr`, geometry dims, and reachable `input_ptrs[buf_idx]` into `out_buf`.
    ///
    /// Callers must ensure `out_ptr` does not overlap any reachable input buffer (especially
    /// for multi-element views like `transpose2d`). Returns the exact `push_const_size`-byte
    /// slice ready for `CmdBuf.dispatchBytes`.
    pub fn writePushConstants(
        self: KernelMeta,
        out_buf: []u8,
        input_ptrs: []const gpu.DevicePtr(f32),
        out_ptr: gpu.DevicePtr(f32),
    ) GraphError![]const u8 {
        if (out_buf.len < self.push_const_size) return error.BufferTooSmall;
        if (out_ptr.isNull()) return error.NullDevicePointer;
        const slice = out_buf[0..self.push_const_size];
        std.mem.writeInt(u64, slice[0..8], out_ptr.addr, .little);
        const d0: u32 = switch (self.mode) {
            .elementwise => @intCast(self.out_shape.numel()),
            .row_reduce => self.out_shape.dims[0],
        };
        const d1: u32 = switch (self.mode) {
            .elementwise => if (self.out_shape.rank == 2) self.out_shape.dims[1] else 1,
            .row_reduce => self.out_shape.dims[1],
        };
        std.mem.writeInt(u32, slice[8..12], d0, .little);
        std.mem.writeInt(u32, slice[12..16], d1, .little);
        for (0..self.num_inputs) |slot| {
            const buf_idx = self.input_buf_indices[slot];
            if (buf_idx >= input_ptrs.len) return error.MissingInputBuffer;
            const ptr = input_ptrs[buf_idx];
            if (ptr.isNull()) return error.NullDevicePointer;
            const off = 16 + slot * 8;
            std.mem.writeInt(u64, slice[off..][0..8], ptr.addr, .little);
        }
        return slice;
    }
};

/// Owned SPIR-V 1.6 word slice paired with its runtime dispatch metadata.
pub const CompiledKernel = struct {
    words: []u32,
    meta: KernelMeta,

    /// Releases the compiled SPIR-V binary word buffer.
    pub fn deinit(self: *CompiledKernel, gpa: Allocator) void {
        gpa.free(self.words);
        self.* = undefined;
    }
};

/// In-memory schedule cache keyed by 32-byte canonical subgraph + device BLAKE3 digests.
pub const BeamCache = struct {
    entries: std.AutoHashMapUnmanaged([32]u8, Schedule) = .empty,

    /// Returns an empty cache with no allocations.
    pub fn init() BeamCache {
        return .{};
    }

    /// Releases cache storage.
    pub fn deinit(self: *BeamCache, gpa: Allocator) void {
        self.entries.deinit(gpa);
        self.* = undefined;
    }

    /// Looks up a previously tuned winning `Schedule` by BLAKE3 key.
    pub fn get(self: *const BeamCache, key: [32]u8) ?Schedule {
        return self.entries.get(key);
    }

    /// Inserts or replaces the winning `Schedule` for `key`.
    pub fn put(self: *BeamCache, gpa: Allocator, key: [32]u8, sched: Schedule) Allocator.Error!void {
        try self.entries.put(gpa, key, sched);
    }

    /// Returns the number of cached schedules.
    pub fn count(self: *const BeamCache) usize {
        return self.entries.count();
    }
};

/// Result returned by `beamTune`, owning the per-candidate latency slice on cache misses.
pub const BeamResult = struct {
    winner: Schedule,
    timings_us: []f64,
    cache_hit: bool,
    key: [32]u8,

    /// Releases `timings_us` (safe no-op on cache hits where `timings_us.len == 0`).
    pub fn deinit(self: *BeamResult, gpa: Allocator) void {
        if (self.timings_us.len != 0) gpa.free(self.timings_us);
        self.* = undefined;
    }
};

/// Key identifying a lowered expression evaluated at SSA coordinates `(r, c)`.
///
/// Memoizing within a single basic block prevents exponential expansion on diamond DAGs
/// without violating SSA dominance across distinct branch arms.
const ExprKey = struct {
    uop: UOpId,
    r: InstId,
    c: InstId,
};

/// Holds the collected graph metadata needed to lower a single fused kernel.
const ReachInfo = struct {
    num_inputs: u32,
    input_buf_indices: [max_inputs]u32,
    input_buf_shapes: [max_inputs]Shape,
    push_const_size: u32,

    /// Returns the push-constant slot index assigned to graph buffer index `buf_idx`.
    fn slotForBuf(self: *const ReachInfo, buf_idx: u32) u32 {
        for (0..self.num_inputs) |slot| {
            if (self.input_buf_indices[slot] == buf_idx) return @intCast(slot);
        }
        unreachable;
    }
};

/// Walks the subgraph reachable from `sink_id` iteratively, rejecting multi-stage
/// reductions and conflicting shapes on the same `buf_idx`, and sorting unique input
/// buffer indices into contiguous push-constant slots.
fn collectReachable(gpa: Allocator, graph: *const ComputeGraph, sink_id: UOpId) GraphError!ReachInfo {
    const num_nodes = graph.nodes.items.len;
    const visited = try gpa.alloc(bool, num_nodes);
    defer gpa.free(visited);
    @memset(visited, false);

    var stack: std.ArrayListUnmanaged(UOpId) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, sink_id);

    var bufs: [max_inputs]u32 = undefined;
    var shapes: [max_inputs]Shape = undefined;
    var num_bufs: usize = 0;

    while (stack.items.len > 0) {
        const id = stack.pop().?;
        const idx = id.index();
        if (visited[idx]) continue;
        visited[idx] = true;

        const node = graph.nodes.items[idx];
        if (id != sink_id and node.op.isReduce()) {
            return error.UnsupportedFusion;
        }
        if (node.op == .input) {
            const node_shape = node.shape();
            var found = false;
            for (bufs[0..num_bufs], shapes[0..num_bufs]) |b, s| {
                if (b == node.imm) {
                    if (!s.eql(node_shape)) return error.ShapeMismatch;
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (num_bufs >= max_inputs) return error.TooManyInputs;
                bufs[num_bufs] = node.imm;
                shapes[num_bufs] = node_shape;
                num_bufs += 1;
            }
        }
        if (node.src0 != .none) try stack.append(gpa, node.src0);
        if (node.src1 != .none) try stack.append(gpa, node.src1);
    }

    // Insertion sort keeps `bufs` and `shapes` paired with zero allocations (`num_bufs <= 14`).
    if (num_bufs > 1) {
        for (1..num_bufs) |i| {
            const kb = bufs[i];
            const ks = shapes[i];
            var j = i;
            while (j > 0 and bufs[j - 1] > kb) : (j -= 1) {
                bufs[j] = bufs[j - 1];
                shapes[j] = shapes[j - 1];
            }
            bufs[j] = kb;
            shapes[j] = ks;
        }
    }

    var info: ReachInfo = .{
        .num_inputs = @intCast(num_bufs),
        .input_buf_indices = @splat(0),
        .input_buf_shapes = @splat(Shape.scalar()),
        .push_const_size = @intCast(16 + num_bufs * 8),
    };
    @memcpy(info.input_buf_indices[0..num_bufs], bufs[0..num_bufs]);
    @memcpy(info.input_buf_shapes[0..num_bufs], shapes[0..num_bufs]);
    return info;
}

/// Returns monotonic wall time in nanoseconds on Linux (fallback `0` elsewhere).
fn nowNs() u64 {
    if (builtin.os.tag == .linux) {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
    }
    return 0;
}

fn globalMemFlags(align_bytes: u32) MemFlags {
    var flags = MemFlags.fromAlign(align_bytes);
    flags.addr_space = .global;
    return flags;
}

fn sharedMemFlags(align_bytes: u32) MemFlags {
    var flags = MemFlags.fromAlign(align_bytes);
    flags.addr_space = .shared;
    return flags;
}

/// Iterative lowering context translating `ComputeGraph` nodes into ZestSSA instructions.
const LowerCtx = struct {
    const Frame = struct {
        key: ExprKey,
        k0: ExprKey = undefined,
        k1: ExprKey = undefined,
        expanded: bool = false,
    };

    gpa: Allocator,
    graph: *const ComputeGraph,
    func: *Func,
    reach: *const ReachInfo,
    input_ptrs: [max_inputs]InstId,
    c0_i32: InstId,
    c4_i64: InstId,
    c1_f: InstId,
    gflags: MemFlags,
    memo: std.AutoHashMapUnmanaged(ExprKey, InstId) = .empty,
    /// Reusable DFS work stack avoiding repeated allocations across unrolled lanes.
    stack: std.ArrayListUnmanaged(Frame) = .empty,

    fn deinit(self: *LowerCtx) void {
        self.memo.deinit(self.gpa);
        self.stack.deinit(self.gpa);
    }

    const DivMod = struct { q: InstId, r: InstId };

    /// Emits `idx / divisor` and `idx % divisor`, using shift/mask when `divisor` is a power of two.
    fn emitDivModConst(self: *LowerCtx, bb: BlockId, idx: InstId, divisor: u32) Allocator.Error!DivMod {
        if (divisor == 1) {
            return .{ .q = idx, .r = self.c0_i32 };
        }
        if (std.math.isPowerOfTwo(divisor)) {
            const shift_amt: u64 = @intCast(@ctz(divisor));
            const c_shift = try self.func.addIconst(self.gpa, bb, .i32, shift_amt);
            const c_mask = try self.func.addIconst(self.gpa, bb, .i32, divisor - 1);
            const q = try self.func.appendInst(self.gpa, bb, .shr_u, .i32, .{ .bin = .{ .a = idx, .b = c_shift } });
            const r = try self.func.appendInst(self.gpa, bb, .bit_and, .i32, .{ .bin = .{ .a = idx, .b = c_mask } });
            return .{ .q = q, .r = r };
        }
        const c_div = try self.func.addIconst(self.gpa, bb, .i32, divisor);
        const q = try self.func.appendInst(self.gpa, bb, .div_u, .i32, .{ .bin = .{ .a = idx, .b = c_div } });
        const r = try self.func.appendInst(self.gpa, bb, .rem_u, .i32, .{ .bin = .{ .a = idx, .b = c_div } });
        return .{ .q = q, .r = r };
    }

    /// Converts 2D coordinates `(r, c)` within `shape` into a row-major linear `i32` index.
    fn emitLinearIdx(self: *LowerCtx, bb: BlockId, shape: Shape, r: InstId, c: InstId) Allocator.Error!InstId {
        if (shape.rank == 1 or shape.dims[1] == 1) {
            return if (shape.rank == 1) c else r;
        }
        const c_cols = try self.func.addIconst(self.gpa, bb, .i32, shape.dims[1]);
        const row_off = try self.func.appendInst(self.gpa, bb, .mul, .i32, .{ .bin = .{ .a = r, .b = c_cols } });
        return self.func.appendInst(self.gpa, bb, .add, .i32, .{ .bin = .{ .a = row_off, .b = c } });
    }

    /// Emits a bounds-free `f32` global load from `base_ptr[linear_idx]` using `i64` byte offsets.
    fn emitGlobalLoad(self: *LowerCtx, bb: BlockId, base_ptr: InstId, linear_idx: InstId) Allocator.Error!InstId {
        const idx64 = try self.func.appendInst(self.gpa, bb, .zext, .i64, .{ .un = .{ .a = linear_idx } });
        const off = try self.func.appendInst(self.gpa, bb, .mul, .i64, .{ .bin = .{ .a = idx64, .b = self.c4_i64 } });
        const ptr = try self.func.appendInst(self.gpa, bb, .ptr_add, .ptr, .{ .bin = .{ .a = base_ptr, .b = off } });
        return self.func.appendInst(self.gpa, bb, .load, .f32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = self.gflags } });
    }

    /// Computes child coordinates `(r, c)` for `node` according to `rangeify` view rules.
    ///
    /// Note that scalar (`rank == 0`) and 1D (`rank == 1`) nodes normalize `r` to `c0_i32`
    /// so hash keys in `memo` match regardless of the caller's outer row coordinate.
    fn childCoords(
        self: *LowerCtx,
        bb: BlockId,
        node: UOp,
        r: InstId,
        c: InstId,
    ) Allocator.Error!struct { r0: InstId, c0: InstId, r1: InstId, c1: InstId } {
        const out_shape = node.shape();
        switch (node.op) {
            .transpose2d => return .{ .r0 = c, .c0 = r, .r1 = self.c0_i32, .c1 = self.c0_i32 },
            .broadcast_row => return .{ .r0 = self.c0_i32, .c0 = c, .r1 = self.c0_i32, .c1 = self.c0_i32 },
            .broadcast_col => return .{ .r0 = self.c0_i32, .c0 = r, .r1 = self.c0_i32, .c1 = self.c0_i32 },
            .reshape => {
                const src_shape = self.graph.shapeOf(node.src0);
                // Short-circuit identity reshapes to avoid redundant mul/add/div/rem arithmetic.
                if (src_shape.eql(out_shape)) {
                    const norm_r: InstId = if (src_shape.rank == 1) self.c0_i32 else r;
                    return .{ .r0 = norm_r, .c0 = c, .r1 = self.c0_i32, .c1 = self.c0_i32 };
                }
                const flat = try self.emitLinearIdx(bb, out_shape, r, c);
                if (src_shape.rank == 1) {
                    return .{ .r0 = self.c0_i32, .c0 = flat, .r1 = self.c0_i32, .c1 = self.c0_i32 };
                }
                const dm = try self.emitDivModConst(bb, flat, src_shape.dims[1]);
                return .{ .r0 = dm.q, .c0 = dm.r, .r1 = self.c0_i32, .c1 = self.c0_i32 };
            },
            else => {
                var r0 = r;
                var c0 = c;
                var r1 = r;
                var c1 = c;
                if (node.src0 != .none) {
                    const s0 = self.graph.shapeOf(node.src0);
                    if (s0.rank == 0) {
                        r0 = self.c0_i32;
                        c0 = self.c0_i32;
                    } else if (s0.rank == 1) {
                        r0 = self.c0_i32;
                    }
                }
                if (node.src1 != .none) {
                    const s1 = self.graph.shapeOf(node.src1);
                    if (s1.rank == 0) {
                        r1 = self.c0_i32;
                        c1 = self.c0_i32;
                    } else if (s1.rank == 1) {
                        r1 = self.c0_i32;
                    }
                }
                return .{ .r0 = r0, .c0 = c0, .r1 = r1, .c1 = c1 };
            },
        }
    }

    /// Iteratively evaluates `root_id` at `(root_r, root_c)` inside `bb` with block-local memoization.
    ///
    /// Using an explicit stack guarantees arbitrary DAG depth never overflows the host stack.
    fn emitValue(self: *LowerCtx, bb: BlockId, root_id: UOpId, root_r: InstId, root_c: InstId) Allocator.Error!InstId {
        const root_shape = self.graph.shapeOf(root_id);
        const norm_r: InstId = if (root_shape.rank <= 1) self.c0_i32 else root_r;
        const norm_c: InstId = if (root_shape.rank == 0) self.c0_i32 else root_c;
        const root_key: ExprKey = .{ .uop = root_id, .r = norm_r, .c = norm_c };
        if (self.memo.get(root_key)) |cached| return cached;

        self.stack.clearRetainingCapacity();
        try self.stack.append(self.gpa, .{ .key = root_key });

        while (self.stack.items.len > 0) {
            var frame = self.stack.pop().?;
            if (self.memo.contains(frame.key)) continue;

            const node = self.graph.nodes.items[frame.key.uop.index()];
            if (!frame.expanded) {
                switch (node.op) {
                    .input => {
                        const slot = self.reach.slotForBuf(node.imm);
                        const lin = try self.emitLinearIdx(bb, node.shape(), frame.key.r, frame.key.c);
                        const val = try self.emitGlobalLoad(bb, self.input_ptrs[slot], lin);
                        try self.memo.put(self.gpa, frame.key, val);
                        continue;
                    },
                    .const_f32 => {
                        const val = try self.func.addFconst(self.gpa, bb, .f32, node.imm);
                        try self.memo.put(self.gpa, frame.key, val);
                        continue;
                    },
                    .reduce_sum_row, .reduce_max_row => unreachable,
                    else => {},
                }

                const cc = try self.childCoords(bb, node, frame.key.r, frame.key.c);
                frame.k0 = .{ .uop = node.src0, .r = cc.r0, .c = cc.c0 };
                frame.k1 = .{ .uop = node.src1, .r = cc.r1, .c = cc.c1 };
                frame.expanded = true;
                try self.stack.append(self.gpa, frame);
                if (node.src1 != .none and !self.memo.contains(frame.k1)) {
                    try self.stack.append(self.gpa, .{ .key = frame.k1 });
                }
                if (node.src0 != .none and !self.memo.contains(frame.k0)) {
                    try self.stack.append(self.gpa, .{ .key = frame.k0 });
                }
                continue;
            }

            const v0 = self.memo.get(frame.k0).?;
            const out_id: InstId = switch (node.op) {
                .reshape, .transpose2d, .broadcast_row, .broadcast_col => v0,
                .neg => try self.func.appendInst(self.gpa, bb, .fneg, .f32, .{ .un = .{ .a = v0 } }),
                .abs => try self.func.appendInst(self.gpa, bb, .fabs, .f32, .{ .un = .{ .a = v0 } }),
                .sqrt => try self.func.appendInst(self.gpa, bb, .fsqrt, .f32, .{ .un = .{ .a = v0 } }),
                .exp => try self.func.appendInst(self.gpa, bb, .fexp, .f32, .{ .un = .{ .a = v0 } }),
                .recip => try self.func.appendInst(self.gpa, bb, .fdiv, .f32, .{ .bin = .{ .a = self.c1_f, .b = v0 } }),
                .silu => blk: {
                    const neg_x = try self.func.appendInst(self.gpa, bb, .fneg, .f32, .{ .un = .{ .a = v0 } });
                    const exp_nx = try self.func.appendInst(self.gpa, bb, .fexp, .f32, .{ .un = .{ .a = neg_x } });
                    const denom = try self.func.appendInst(self.gpa, bb, .fadd, .f32, .{ .bin = .{ .a = self.c1_f, .b = exp_nx } });
                    break :blk try self.func.appendInst(self.gpa, bb, .fdiv, .f32, .{ .bin = .{ .a = v0, .b = denom } });
                },
                .add, .sub, .mul, .div, .max, .min => blk: {
                    const v1 = self.memo.get(frame.k1).?;
                    const ir_op: ir.Opcode = switch (node.op) {
                        .add => .fadd,
                        .sub => .fsub,
                        .mul => .fmul,
                        .div => .fdiv,
                        .max => .fmax,
                        .min => .fmin,
                        else => unreachable,
                    };
                    break :blk try self.func.appendInst(self.gpa, bb, ir_op, .f32, .{ .bin = .{ .a = v0, .b = v1 } });
                },
                else => unreachable,
            };
            try self.memo.put(self.gpa, frame.key, out_id);
        }

        return self.memo.get(root_key).?;
    }
};

/// Emits a fused elementwise/view kernel with contiguous `unroll_x` ILP per thread.
///
/// For `unroll_x > 1`, the fast branch computes all `unroll_x` values before emitting any
/// store so the GPU can overlap global loads without store-to-load aliasing stalls.
fn emitElementwiseKernel(
    gpa: Allocator,
    graph: *const ComputeGraph,
    sink_id: UOpId,
    reach: *const ReachInfo,
    sched: Schedule,
) Allocator.Error!Func {
    var f = Func.init("gpu_graph_ewise", gpu_target);
    errdefer f.deinit(gpa);

    const out_shape = graph.shapeOf(sink_id);
    const total: u64 = out_shape.numel();

    const bb_entry = try f.addBlock(gpa);
    const gid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    const n_i32 = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const out_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });

    var in_ptrs: [max_inputs]InstId = undefined;
    for (0..reach.num_inputs) |slot| {
        in_ptrs[slot] = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @intCast(16 + slot * 8) });
    }
    const c0_i32 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c4_i64 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const c1_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 1.0))));
    const gflags = globalMemFlags(4);

    var ctx: LowerCtx = .{
        .gpa = gpa,
        .graph = graph,
        .func = &f,
        .reach = reach,
        .input_ptrs = in_ptrs,
        .c0_i32 = c0_i32,
        .c4_i64 = c4_i64,
        .c1_f = c1_f,
        .gflags = gflags,
    };
    defer ctx.deinit();

    const bb_exit = try f.addBlock(gpa);
    if (sched.unroll_x == 1) {
        const bb_body = try f.addBlock(gpa);
        const in_bounds = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = gid, .b = n_i32 } });
        _ = try f.addBrIf(gpa, bb_entry, in_bounds, bb_body, &.{}, bb_exit, &.{});

        const coords: LowerCtx.DivMod = if (out_shape.rank == 2)
            try ctx.emitDivModConst(bb_body, gid, out_shape.dims[1])
        else
            .{ .q = c0_i32, .r = gid };
        const val = try ctx.emitValue(bb_body, sink_id, coords.q, coords.r);
        const gid64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = gid } });
        const off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = gid64, .b = c4_i64 } });
        const dst_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = dst_ptr, .val = val, .off = 0, .flags = gflags } });
        _ = try f.addJmp(gpa, bb_body, bb_exit, &.{});
    } else {
        const bb_fast = try f.addBlock(gpa);
        const has_tail = (total % sched.unroll_x) != 0;
        const bb_tail_first = if (has_tail) try f.addBlock(gpa) else bb_exit;

        const c_unroll_i64 = try f.addIconst(gpa, bb_entry, .i64, sched.unroll_x);
        const gid64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = gid } });
        const n64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = n_i32 } });
        const base64 = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = gid64, .b = c_unroll_i64 } });
        const end64 = try f.appendInst(gpa, bb_entry, .add, .i64, .{ .bin = .{ .a = base64, .b = c_unroll_i64 } });
        const can_fast = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = end64, .b = n64 } });
        _ = try f.addBrIf(gpa, bb_entry, can_fast, bb_fast, &.{}, bb_tail_first, &.{});

        // Fast path: evaluate all `unroll_x` values first to expose load-level parallelism.
        var vals: [4]InstId = undefined;
        var ptrs: [4]InstId = undefined;
        for (0..sched.unroll_x) |u| {
            const c_u64 = try f.addIconst(gpa, bb_fast, .i64, u);
            const idx64 = if (u == 0) base64 else try f.appendInst(gpa, bb_fast, .add, .i64, .{ .bin = .{ .a = base64, .b = c_u64 } });
            const idx32 = try f.appendInst(gpa, bb_fast, .trunc, .i32, .{ .un = .{ .a = idx64 } });
            const coords: LowerCtx.DivMod = if (out_shape.rank == 2)
                try ctx.emitDivModConst(bb_fast, idx32, out_shape.dims[1])
            else
                .{ .q = c0_i32, .r = idx32 };
            vals[u] = try ctx.emitValue(bb_fast, sink_id, coords.q, coords.r);
            const off = try f.appendInst(gpa, bb_fast, .mul, .i64, .{ .bin = .{ .a = idx64, .b = c4_i64 } });
            ptrs[u] = try f.appendInst(gpa, bb_fast, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off } });
        }
        for (0..sched.unroll_x) |u| {
            _ = try f.appendInst(gpa, bb_fast, .store, .void, .{ .store = .{ .ptr = ptrs[u], .val = vals[u], .off = 0, .flags = gflags } });
        }
        _ = try f.addJmp(gpa, bb_fast, bb_exit, &.{});

        if (has_tail) {
            // Dedicated merge block ensures the final tail `br_if` never shares `bb_exit`
            // as an `OpSelectionMerge` target with the outer `can_fast` branch in `bb_entry`.
            const bb_tail_done = try f.addBlock(gpa);
            // Because `base64 + unroll_x > n64` on the tail path, slot `unroll_x - 1` is always OOB.
            const tail_lanes = sched.unroll_x - 1;
            var cur_check = bb_tail_first;
            for (0..tail_lanes) |u| {
                ctx.memo.clearRetainingCapacity();
                const bb_store = try f.addBlock(gpa);
                const next_check = if (u + 1 < tail_lanes) try f.addBlock(gpa) else bb_tail_done;
                const c_u64 = try f.addIconst(gpa, cur_check, .i64, u);
                const idx64 = if (u == 0) base64 else try f.appendInst(gpa, cur_check, .add, .i64, .{ .bin = .{ .a = base64, .b = c_u64 } });
                const in_b = try f.appendInst(gpa, cur_check, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx64, .b = n64 } });
                _ = try f.addBrIf(gpa, cur_check, in_b, bb_store, &.{}, next_check, &.{});

                const idx32 = try f.appendInst(gpa, bb_store, .trunc, .i32, .{ .un = .{ .a = idx64 } });
                const coords: LowerCtx.DivMod = if (out_shape.rank == 2)
                    try ctx.emitDivModConst(bb_store, idx32, out_shape.dims[1])
                else
                    .{ .q = c0_i32, .r = idx32 };
                const val = try ctx.emitValue(bb_store, sink_id, coords.q, coords.r);
                const off = try f.appendInst(gpa, bb_store, .mul, .i64, .{ .bin = .{ .a = idx64, .b = c4_i64 } });
                const dst_ptr = try f.appendInst(gpa, bb_store, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off } });
                _ = try f.appendInst(gpa, bb_store, .store, .void, .{ .store = .{ .ptr = dst_ptr, .val = val, .off = 0, .flags = gflags } });
                _ = try f.addJmp(gpa, bb_store, next_check, &.{});
                cur_check = next_check;
            }
            _ = try f.addJmp(gpa, bb_tail_done, bb_exit, &.{});
        }
    }

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

/// Emits a fused single-pass `redomap` kernel (`1` workgroup per output row).
///
/// Combines arbitrary upstream elementwise/view DAGs directly inside the strided column
/// loop, reduces within each subgroup via `gpu_subgroup`, then reduces across subgroups
/// with a race-free shared-memory binary tree (`half = ceil(active / 2)`, disjoint read
/// and write halves, zero extra barriers when `num_sg == 1` on Wave64).
fn emitRowReduceKernel(
    gpa: Allocator,
    graph: *const ComputeGraph,
    sink_id: UOpId,
    reach: *const ReachInfo,
    sched: Schedule,
) Allocator.Error!Func {
    const sink_node = graph.nodes.items[sink_id.index()];
    const src_id = sink_node.src0;
    const is_max = sink_node.op == .reduce_max_row;
    const cols: u32 = graph.shapeOf(src_id).dims[1];

    var f = Func.init("gpu_graph_redomap", gpu_target);
    errdefer f.deinit(gpa);

    // Sized to full workgroup_size so any subgroup_size >= 1 fits safely.
    const sh_slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = sched.workgroup_size, .alignment = 4 });

    const bb_entry = try f.addBlock(gpa);
    const bb_loop = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_sg_red = try f.addBlock(gpa);
    const bb_sh_store = try f.addBlock(gpa);
    const bb_barrier = try f.addBlock(gpa);
    const bb_tree_hdr = try f.addBlock(gpa);
    const bb_tree_body = try f.addBlock(gpa);
    const bb_tree_update = try f.addBlock(gpa);
    const bb_tree_sync = try f.addBlock(gpa);
    const bb_write_check = try f.addBlock(gpa);
    const bb_write = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const row = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_x });
    const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const wg_size = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .workgroup_size_x });
    const lane = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_lane_id });
    const sg_id = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_id });
    const num_sg = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .num_subgroups });
    const out_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const sh_base = try f.appendInst(gpa, bb_entry, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = sh_slot, .off = 0 } });

    var in_ptrs: [max_inputs]InstId = undefined;
    for (0..reach.num_inputs) |slot| {
        in_ptrs[slot] = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @intCast(16 + slot * 8) });
    }

    const c0_i32 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c1_i32 = try f.addIconst(gpa, bb_entry, .i32, 1);
    const cols_i64 = try f.addIconst(gpa, bb_entry, .i64, cols);
    const tid64_init = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = tid } });
    const wg_i64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = wg_size } });
    const c4_i64 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const c1_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 1.0))));
    const ident_val: f32 = if (is_max) -std.math.inf(f32) else 0.0;
    const ident_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(ident_val)));
    const gflags = globalMemFlags(4);
    const sflags = sharedMemFlags(4);
    const reduce_ir_op: ir.Opcode = if (is_max) .fmax else .fadd;
    const sg_op: ir.GpuSubgroupOp = if (is_max) .fmax else .fadd;

    var ctx: LowerCtx = .{
        .gpa = gpa,
        .graph = graph,
        .func = &f,
        .reach = reach,
        .input_ptrs = in_ptrs,
        .c0_i32 = c0_i32,
        .c4_i64 = c4_i64,
        .c1_f = c1_f,
        .gflags = gflags,
    };
    defer ctx.deinit();

    _ = try f.addJmp(gpa, bb_entry, bb_loop, &.{ tid64_init, ident_f });

    // Phase 1: per-thread fused map+reduce across the row using i64 induction to prevent u32 wraparound.
    const col64 = try f.addBlockParam(gpa, bb_loop, .i64);
    const acc = try f.addBlockParam(gpa, bb_loop, .f32);
    const more = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = col64, .b = cols_i64 } });
    _ = try f.addBrIf(gpa, bb_loop, more, bb_body, &.{}, bb_sg_red, &.{});

    const col = try f.appendInst(gpa, bb_body, .trunc, .i32, .{ .un = .{ .a = col64 } });
    const mapped = try ctx.emitValue(bb_body, src_id, row, col);
    const next_acc = try f.appendInst(gpa, bb_body, reduce_ir_op, .f32, .{ .bin = .{ .a = acc, .b = mapped } });
    const next_col64 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = col64, .b = wg_i64 } });
    _ = try f.addJmp(gpa, bb_body, bb_loop, &.{ next_col64, next_acc });

    // Phase 2: subgroup collective reduction; lane 0 publishes each subgroup partial via hardware SubgroupId.
    const sg_val = try f.appendInst(gpa, bb_sg_red, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = sg_op, .a = acc } });
    const is_sg_lane0 = try f.appendInst(gpa, bb_sg_red, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = lane, .b = c0_i32 } });
    _ = try f.addBrIf(gpa, bb_sg_red, is_sg_lane0, bb_sh_store, &.{}, bb_barrier, &.{});

    const sg_id64 = try f.appendInst(gpa, bb_sh_store, .zext, .i64, .{ .un = .{ .a = sg_id } });
    const sh_w_off = try f.appendInst(gpa, bb_sh_store, .mul, .i64, .{ .bin = .{ .a = sg_id64, .b = c4_i64 } });
    const sh_w_ptr = try f.appendInst(gpa, bb_sh_store, .ptr_add, .ptr, .{ .bin = .{ .a = sh_base, .b = sh_w_off } });
    _ = try f.appendInst(gpa, bb_sh_store, .store, .void, .{ .store = .{ .ptr = sh_w_ptr, .val = sg_val, .off = 0, .flags = sflags } });
    _ = try f.addJmp(gpa, bb_sh_store, bb_barrier, &.{});

    // Phase 3: uniform barrier + shared-memory binary tree over hardware `NumSubgroups` partials.
    _ = try f.appendInst(gpa, bb_barrier, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    _ = try f.addJmp(gpa, bb_barrier, bb_tree_hdr, &.{num_sg});

    const active = try f.addBlockParam(gpa, bb_tree_hdr, .i32);
    const keep_going = try f.appendInst(gpa, bb_tree_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = active, .b = c1_i32 } });
    _ = try f.addBrIf(gpa, bb_tree_hdr, keep_going, bb_tree_body, &.{}, bb_write_check, &.{});

    const active_p1 = try f.appendInst(gpa, bb_tree_body, .add, .i32, .{ .bin = .{ .a = active, .b = c1_i32 } });
    const half = try f.appendInst(gpa, bb_tree_body, .shr_u, .i32, .{ .bin = .{ .a = active_p1, .b = c1_i32 } });
    const limit = try f.appendInst(gpa, bb_tree_body, .sub, .i32, .{ .bin = .{ .a = active, .b = half } });
    const participates = try f.appendInst(gpa, bb_tree_body, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = limit } });
    _ = try f.addBrIf(gpa, bb_tree_body, participates, bb_tree_update, &.{}, bb_tree_sync, &.{});

    // Disjoint halves `[0, active - half)` and `[half, active)` allow in-place update without double buffering.
    const tid64 = try f.appendInst(gpa, bb_tree_update, .zext, .i64, .{ .un = .{ .a = tid } });
    const a_off = try f.appendInst(gpa, bb_tree_update, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4_i64 } });
    const a_ptr = try f.appendInst(gpa, bb_tree_update, .ptr_add, .ptr, .{ .bin = .{ .a = sh_base, .b = a_off } });
    const b_idx = try f.appendInst(gpa, bb_tree_update, .add, .i32, .{ .bin = .{ .a = tid, .b = half } });
    const b_idx64 = try f.appendInst(gpa, bb_tree_update, .zext, .i64, .{ .un = .{ .a = b_idx } });
    const b_off = try f.appendInst(gpa, bb_tree_update, .mul, .i64, .{ .bin = .{ .a = b_idx64, .b = c4_i64 } });
    const b_ptr = try f.appendInst(gpa, bb_tree_update, .ptr_add, .ptr, .{ .bin = .{ .a = sh_base, .b = b_off } });
    const va = try f.appendInst(gpa, bb_tree_update, .load, .f32, .{ .load = .{ .ptr = a_ptr, .off = 0, .flags = sflags } });
    const vb = try f.appendInst(gpa, bb_tree_update, .load, .f32, .{ .load = .{ .ptr = b_ptr, .off = 0, .flags = sflags } });
    const comb = try f.appendInst(gpa, bb_tree_update, reduce_ir_op, .f32, .{ .bin = .{ .a = va, .b = vb } });
    _ = try f.appendInst(gpa, bb_tree_update, .store, .void, .{ .store = .{ .ptr = a_ptr, .val = comb, .off = 0, .flags = sflags } });
    _ = try f.addJmp(gpa, bb_tree_update, bb_tree_sync, &.{});

    _ = try f.appendInst(gpa, bb_tree_sync, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    _ = try f.addJmp(gpa, bb_tree_sync, bb_tree_hdr, &.{half});

    // Phase 4: thread 0 commits the reduced scalar for this row.
    const is_tid0 = try f.appendInst(gpa, bb_write_check, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0_i32 } });
    _ = try f.addBrIf(gpa, bb_write_check, is_tid0, bb_write, &.{}, bb_exit, &.{});

    const total = try f.appendInst(gpa, bb_write, .load, .f32, .{ .load = .{ .ptr = sh_base, .off = 0, .flags = sflags } });
    const row64 = try f.appendInst(gpa, bb_write, .zext, .i64, .{ .un = .{ .a = row } });
    const out_off = try f.appendInst(gpa, bb_write, .mul, .i64, .{ .bin = .{ .a = row64, .b = c4_i64 } });
    const out_ptr = try f.appendInst(gpa, bb_write, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = out_off } });
    _ = try f.appendInst(gpa, bb_write, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = total, .off = 0, .flags = gflags } });
    _ = try f.addJmp(gpa, bb_write, bb_exit, &.{});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

/// Lowers `sink_id` from `graph` into a verified ZestSSA `ir.Func` without running SPIR-V emission.
///
/// Useful for IR inspection and unit tests that verify loop structure and lowering invariants.
pub fn lowerToIr(
    gpa: Allocator,
    graph: *const ComputeGraph,
    sink_id: UOpId,
    sched: Schedule,
) GraphError!Func {
    _ = try graph.getNode(sink_id);
    try sched.validate();
    const reach = try collectReachable(gpa, graph, sink_id);
    const sink_node = graph.nodes.items[sink_id.index()];
    const mode: KernelMode = if (sink_node.op.isReduce()) .row_reduce else .elementwise;
    var func = switch (mode) {
        .elementwise => try emitElementwiseKernel(gpa, graph, sink_id, &reach, sched),
        .row_reduce => try emitRowReduceKernel(gpa, graph, sink_id, &reach, sched),
    };
    errdefer func.deinit(gpa);
    try verify_mod.verify(gpa, &func);
    return func;
}

/// Lowers `sink_id` from `graph` into a verified, GVN/LICM-optimized, uniformity-checked
/// SPIR-V 1.6 compute kernel for `sched`.
pub fn compileToSpirv(
    gpa: Allocator,
    graph: *const ComputeGraph,
    sink_id: UOpId,
    sched: Schedule,
) GraphError!CompiledKernel {
    const t0 = nowNs();
    _ = try graph.getNode(sink_id);
    try sched.validate();

    const reach = try collectReachable(gpa, graph, sink_id);
    const sink_node = graph.nodes.items[sink_id.index()];
    const mode: KernelMode = if (sink_node.op.isReduce()) .row_reduce else .elementwise;

    var func = switch (mode) {
        .elementwise => try emitElementwiseKernel(gpa, graph, sink_id, &reach, sched),
        .row_reduce => try emitRowReduceKernel(gpa, graph, sink_id, &reach, sched),
    };
    defer func.deinit(gpa);

    try verify_mod.verify(gpa, &func);
    var cfg1 = try Cfg.compute(gpa, &func);
    defer cfg1.deinit(gpa);
    _ = try gvn.run(gpa, &func, &cfg1);

    var cfg2 = try Cfg.compute(gpa, &func);
    defer cfg2.deinit(gpa);
    _ = try licm.run(gpa, &func, &cfg2);

    try verify_mod.verify(gpa, &func);
    var cfg3 = try Cfg.compute(gpa, &func);
    defer cfg3.deinit(gpa);
    try gpu_uniformity.verify(gpa, &func, &cfg3);

    // Uniformity already passed above, so skip redundant analysis inside `emit_spv.emit`.
    const words = try emit_spv.emit(gpa, &func, .{
        .workgroup_size = .{ sched.workgroup_size, 1, 1 },
        .push_const_size = reach.push_const_size,
        .check_uniformity = false,
    });
    const compile_us = @as(f64, @floatFromInt(nowNs() - t0)) / 1000.0;

    return .{
        .words = words,
        .meta = .{
            .mode = mode,
            .num_inputs = reach.num_inputs,
            .input_buf_indices = reach.input_buf_indices,
            .push_const_size = reach.push_const_size,
            .workgroup_size = sched.workgroup_size,
            .unroll_x = sched.unroll_x,
            .out_shape = sink_node.shape(),
            .compile_us = compile_us,
        },
    };
}

/// Computes a deterministic 32-byte BLAKE3 cache key over the canonical reachable subgraph
/// topology/ops rooted at `sink_id` and target GPU identity `(vendor_id, device_id)`.
///
/// Assigning local dense post-order IDs makes the digest invariant to unrelated nodes
/// inserted earlier into the arena while remaining sensitive to every op, shape, operand
/// order, buffer index, IEEE-754 constant bit pattern, and device ID.
pub fn computeCacheKey(
    gpa: Allocator,
    graph: *const ComputeGraph,
    sink_id: UOpId,
    vendor_id: u32,
    device_id: u32,
) GraphError![32]u8 {
    _ = try graph.getNode(sink_id);
    const num_nodes = graph.nodes.items.len;
    const local_ids = try gpa.alloc(u32, num_nodes);
    defer gpa.free(local_ids);
    @memset(local_ids, std.math.maxInt(u32));

    const Frame = struct { id: UOpId, post: bool };
    var stack: std.ArrayListUnmanaged(Frame) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, .{ .id = sink_id, .post = false });

    var hasher = std.crypto.hash.Blake3.init(.{});
    hasher.update("zest-gpu-graph-beam-v1");
    var hdr: [8]u8 = undefined;
    std.mem.writeInt(u32, hdr[0..4], vendor_id, .little);
    std.mem.writeInt(u32, hdr[4..8], device_id, .little);
    hasher.update(&hdr);

    var next_local: u32 = 0;
    while (stack.items.len > 0) {
        const frame = stack.pop().?;
        const idx = frame.id.index();
        if (local_ids[idx] != std.math.maxInt(u32)) continue;

        const node = graph.nodes.items[idx];
        if (!frame.post) {
            try stack.append(gpa, .{ .id = frame.id, .post = true });
            if (node.src1 != .none and local_ids[node.src1.index()] == std.math.maxInt(u32)) {
                try stack.append(gpa, .{ .id = node.src1, .post = false });
            }
            if (node.src0 != .none and local_ids[node.src0.index()] == std.math.maxInt(u32)) {
                try stack.append(gpa, .{ .id = node.src0, .post = false });
            }
            continue;
        }

        const lid = next_local;
        next_local += 1;
        local_ids[idx] = lid;

        const ls0: u32 = if (node.src0 == .none) std.math.maxInt(u32) else local_ids[node.src0.index()];
        const ls1: u32 = if (node.src1 == .none) std.math.maxInt(u32) else local_ids[node.src1.index()];
        var rec: [22]u8 = undefined;
        rec[0] = @backingInt(node.op);
        rec[1] = node.rank;
        std.mem.writeInt(u32, rec[2..6], node.dim0, .little);
        std.mem.writeInt(u32, rec[6..10], node.dim1, .little);
        std.mem.writeInt(u32, rec[10..14], ls0, .little);
        std.mem.writeInt(u32, rec[14..18], ls1, .little);
        std.mem.writeInt(u32, rec[18..22], node.imm, .little);
        hasher.update(&rec);
    }

    var trailer: [8]u8 = undefined;
    std.mem.writeInt(u32, trailer[0..4], next_local, .little);
    std.mem.writeInt(u32, trailer[4..8], local_ids[sink_id.index()], .little);
    hasher.update(&trailer);

    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

/// Tunes `sink_id` live across `candidates` on `dev`, caching the lowest-latency winner in `cache`.
///
/// Validates every candidate schedule before cache lookup. On cache hit returns immediately
/// without compiling SPIR-V, submitting GPU work, or modifying `out_ptr`. On cache miss
/// validates push-constant limits, non-null pointers, and non-overlapping `out_ptr` vs all
/// reachable input ranges before compiling/benchmarking any candidate, so invalid calls
/// never mutate GPU memory.
pub fn beamTune(
    gpa: Allocator,
    dev: *gpu.Device,
    cache: *BeamCache,
    graph: *const ComputeGraph,
    sink_id: UOpId,
    input_ptrs: []const gpu.DevicePtr(f32),
    out_ptr: gpu.DevicePtr(f32),
    candidates: []const Schedule,
) !BeamResult {
    if (candidates.len == 0) return error.EmptyCandidates;
    for (candidates) |cand| try cand.validate();

    const info = dev.deviceInfo();
    const key = try computeCacheKey(gpa, graph, sink_id, info.vendor_id, info.device_id);
    if (cache.get(key)) |winner| {
        return .{
            .winner = winner,
            .timings_us = &.{},
            .cache_hit = true,
            .key = key,
        };
    }

    // Pre-flight validation ensures no GPU dispatch or output mutation occurs if any guard fails.
    const reach = try collectReachable(gpa, graph, sink_id);
    if (reach.push_const_size > info.max_push_constant_size) {
        return error.PushConstantLimitExceeded;
    }
    if (out_ptr.isNull()) return error.NullDevicePointer;
    const out_shape = graph.shapeOf(sink_id);
    const out_start = out_ptr.addr;
    const out_end = out_start +| (out_shape.numel() * @sizeOf(f32));
    for (0..reach.num_inputs) |slot| {
        const buf_idx = reach.input_buf_indices[slot];
        if (buf_idx >= input_ptrs.len) return error.MissingInputBuffer;
        const in_ptr = input_ptrs[buf_idx];
        if (in_ptr.isNull()) return error.NullDevicePointer;
        const in_start = in_ptr.addr;
        const in_end = in_start +| (reach.input_buf_shapes[slot].numel() * @sizeOf(f32));
        if (out_start < in_end and in_start < out_end) return error.AliasedBuffer;
    }

    const timings_us = try gpa.alloc(f64, candidates.len);
    errdefer gpa.free(timings_us);

    const warmup: usize = 3;
    const iters: usize = 10;
    var best_idx: usize = 0;
    var best_us: f64 = std.math.inf(f64);
    var pc_buf: [max_push_const_bytes]u8 = undefined;

    for (candidates, 0..) |cand, i| {
        var kernel = try compileToSpirv(gpa, graph, sink_id, cand);
        defer kernel.deinit(gpa);

        const pc_bytes = try kernel.meta.writePushConstants(&pc_buf, input_ptrs, out_ptr);
        const grid = kernel.meta.dispatchGrid();

        var pipe = try dev.createComputePipeline(.{
            .spirv = .{
                .words = kernel.words,
                .entry_point = "main",
                .push_const_size = kernel.meta.push_const_size,
            },
        });
        defer dev.destroyPipeline(&pipe);

        for (0..warmup) |_| {
            var cmd = try dev.beginCmd();
            try cmd.dispatchBytes(pipe, grid, pc_bytes);
            try dev.endCmd(&cmd);
            try dev.awaitTimeline(try dev.submit(&cmd));
        }
        const t0 = nowNs();
        for (0..iters) |_| {
            var cmd = try dev.beginCmd();
            try cmd.dispatchBytes(pipe, grid, pc_bytes);
            try dev.endCmd(&cmd);
            try dev.awaitTimeline(try dev.submit(&cmd));
        }
        const avg_us = @as(f64, @floatFromInt(nowNs() - t0)) / (@as(f64, @floatFromInt(iters)) * 1000.0);
        timings_us[i] = avg_us;
        if (avg_us < best_us) {
            best_us = avg_us;
            best_idx = i;
        }
    }

    const winner = candidates[best_idx];
    try cache.put(gpa, key, winner);
    return .{
        .winner = winner,
        .timings_us = timings_us,
        .cache_hit = false,
        .key = key,
    };
}
