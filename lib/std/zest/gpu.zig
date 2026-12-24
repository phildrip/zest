//! Zest Layer 0 ("No Graphics API") GPU runtime primitives.
//!
//! Exposes a minimal, descriptor-free compute abstraction over two backends:
//! - `sim_gpu`: deterministic CPU simulator with intra-workgroup shared-memory
//!   RAW/WAR/WAW race detection, divergent-barrier detection, cross-dispatch
//!   barrier enforcement, bounds/UAF checking, and reproducible trace hashing.
//! - `vulkan`: pure-Zig dynamic Vulkan 1.2/1.3/1.4 loader (`libvulkan.so.1`)
//!   built exclusively on `PhysicalStorageBuffer64` (`bufferDeviceAddress`),
//!   a single push-constant root struct per pipeline, and timeline semaphores.
//!
//! Using a tagged union instead of vtables keeps dispatch direct and keeps the
//! API free of C headers, link-time library dependencies, and descriptor pools.

const std = @import("../std.zig");
const zest = @import("../zest.zig");
const assert = std.debug.assert;

/// Pure-Zig `comptime` CuTe/Mojo-style `Layout`, `Swizzle`, and `Tile` algebra.
pub const layout = @import("gpu/layout.zig");

/// Thin GPU barrier, subgroup collective, and subgroup built-in intrinsics lowered by ZestSSA.
pub const intrinsics = @import("gpu/intrinsics.zig");

/// Safe Core Zest (`.zest` / `-fzest`) GPU kernel substrate wrappers.
pub const kernel = @import("gpu/kernel.zig");

/// Deterministic CPU simulator backend implementing Layer 0 semantics and hazard checks.
pub const sim_gpu = @import("gpu/sim_gpu.zig");

/// Pure-Zig dynamic Vulkan 1.2/1.3/1.4 `bufferDeviceAddress` + push-constant backend.
pub const vulkan = @import("gpu/vulkan.zig");

/// Pure-Zig bare-metal AMD `/dev/kfd` userspace compute runtime (zero ROCm/HIP/libc).
pub const kfd = @import("gpu/kfd.zig");

/// Pure-Zig dynamic NVIDIA CUDA Driver API (`libcuda.so.1`) runtime (zero CUDA SDK).
pub const cuda = @import("gpu/cuda.zig");

/// Zero-sync unified CPU+GPU dispatch and Wave64 hardware execution tracer (Core Zest).
pub const trace = @import("gpu/trace.zest");

/// Hardware capability descriptors and analytical GEMM schedule ranker (Core Zest).
pub const schedule = @import("gpu/schedule.zest");

/// Lazy compute-graph op-fusion optimizer and static 256-byte GpuArena lifetime planner (Core Zest).
pub const graph = @import("gpu/graph.zest");

/// Disk-cached portable GPU kernel auto-tuner with atomic cache writes.
pub const autotune = @import("gpu/autotune.zig");

/// Multi-threaded portable SIMD CPU compute executor and heterogeneous CPU+GPU split coordinator.
pub const cpu_exec = @import("gpu/cpu_exec.zig");

/// Backend-neutral allocation metadata returned by raw buffer allocators.
pub const RawBuffer = struct {
    /// Generational backend registry handle used to release or validate the allocation.
    handle: u64,
    /// 64-bit GPU virtual address (`PhysicalStorageBuffer64`) for byte `0` of the buffer.
    device_addr: u64,
    /// Persistent host mapping covering the allocation when `host_visible` was requested.
    mapped: ?[]u8,
};

/// Active Layer 0 runtime backend discriminant.
pub const BackendKind = enum(u8) {
    sim,
    vulkan,
};

/// Physical device class reported by the backend, mirroring Vulkan device types.
pub const DeviceType = enum(u8) {
    other = 0,
    integrated_gpu = 1,
    discrete_gpu = 2,
    virtual_gpu = 3,
    cpu = 4,
};

/// Strongly typed 64-bit GPU virtual address (`PhysicalStorageBuffer64` pointer).
///
/// Stored as an `extern struct` wrapping a single `u64` so push-constant root
/// structs match SPIR-V/GLSL `buffer_reference` layout verbatim on 64-bit hosts.
pub fn DevicePtr(comptime T: type) type {
    return extern struct {
        const Self = @This();

        /// Element type addressed by this device pointer.
        pub const Pointee = T;

        /// Raw 64-bit GPU virtual address (`0` represents the null device pointer).
        addr: u64,

        /// Canonical null device pointer sentinel.
        pub const null_ptr: Self = .{ .addr = 0 };

        comptime {
            assert(@sizeOf(Self) == 8);
            assert(@alignOf(Self) == 8);
        }

        /// Returns `true` when this pointer holds the null address `0`.
        pub inline fn isNull(self: Self) bool {
            return self.addr == 0;
        }

        /// Returns a pointer advanced by `count` elements of type `T`.
        ///
        /// Traps on null pointer advancement (`count > 0`) or arithmetic overflow in safe builds;
        /// `count == 0` returns `self`.
        pub inline fn offset(self: Self, count: usize) Self {
            assert(!self.isNull() or count == 0);
            const elem_size: u64 = @sizeOf(T);
            const byte_off = std.math.mul(u64, @intCast(count), elem_size) catch {
                @panic("DevicePtr.offset byte multiplication overflow");
            };
            const next_addr = std.math.add(u64, self.addr, byte_off) catch {
                @panic("DevicePtr.offset address addition overflow");
            };
            return .{ .addr = next_addr };
        }

        /// Reinterprets the raw 64-bit address as a pointer to `U` without altering bits.
        pub inline fn cast(self: Self, comptime U: type) DevicePtr(U) {
            return .{ .addr = self.addr };
        }
    };
}

/// Bitmask controlling how a `Buffer` is allocated and mapped.
pub const BufferUsage = packed struct(u32) {
    storage: bool = true,
    transfer_src: bool = true,
    transfer_dst: bool = true,
    host_visible: bool = true,
    host_coherent: bool = true,
    device_local: bool = false,
    /// Prefer `HOST_CACHED` unified memory (e.g. GTT on APUs) when `host_visible`
    /// and `host_coherent` are set, avoiding slow write-combining CPU reads on
    /// buffers read heavily by both CPU and GPU.
    host_cached: bool = false,
    _reserved: u25 = 0,
};

/// Affine owner for a GPU buffer allocation exposing its 64-bit device pointer
/// and optional persistent host mapping.
///
/// Always release via `dev.freeBuffer(T, &buf)` or `buf.deinit(&dev)`, which
/// resets `ptr` to null and clears `mapped` to catch accidental double-use.
pub fn Buffer(comptime T: type) type {
    return struct {
        const Self = @This();

        /// Element type stored in this buffer.
        pub const Element = T;

        ptr: DevicePtr(T) = .null_ptr,
        mapped: ?[]T = null,
        len: usize = 0,
        byte_size: usize = 0,
        backend_handle: u64 = 0,
        backend: BackendKind = .sim,

        /// Returns the 64-bit `PhysicalStorageBuffer64` device address of element `0`.
        pub inline fn devicePtr(self: *const Self) DevicePtr(T) {
            return self.ptr;
        }

        /// Returns the persistent host-mapped slice for CPU reads and writes.
        ///
        /// Panics if the buffer was allocated without `host_visible` mapping.
        pub inline fn mappedSlice(self: *const Self) []T {
            return self.mapped orelse @panic("gpu.Buffer is not host-mapped");
        }

        /// Returns the total byte capacity of the underlying allocation.
        pub inline fn byteSize(self: *const Self) usize {
            return self.byte_size;
        }

        /// Releases the buffer back to `dev` and invalidates this owner handle.
        pub inline fn deinit(self: *Self, dev: *Device) void {
            dev.freeBuffer(T, self);
        }
    };
}

/// Deprecated alias for `Buffer`; preserved for backwards compatibility with v0.2 callers.
pub const GpuBuffer = Buffer;

/// Typed suballocation carved out of an `Arena` slab.
pub fn ArenaSlice(comptime T: type) type {
    return struct {
        /// 64-bit GPU device pointer aligned for `T`.
        ptr: DevicePtr(T),
        /// Host-mapped slice backing this range (empty when `count == 0` or unmapped).
        host: []T,
    };
}

/// O(1) bump suballocator layered over a single pre-allocated `Buffer(u8)` slab.
///
/// Eliminates per-tensor driver allocations and memory fragmentation by handing
/// out naturally aligned `(DevicePtr(T), []T)` slices with a single cursor bump.
/// Call `reset()` once all queued GPU work referencing prior slices has completed.
pub const Arena = struct {
    slab: Buffer(u8),
    offset: usize = 0,

    /// Wraps an existing byte buffer slab starting at cursor offset `0`.
    pub fn init(slab: Buffer(u8)) Arena {
        return .{ .slab = slab, .offset = 0 };
    }

    /// Allocates a slab with explicit `slab_align` alignment and wraps it in an `Arena`.
    pub fn initAlloc(
        dev: *Device,
        capacity_bytes: usize,
        slab_align: usize,
        usage: BufferUsage,
    ) !Arena {
        const slab = try dev.allocBufferAligned(u8, capacity_bytes, slab_align, usage);
        return .{ .slab = slab, .offset = 0 };
    }

    /// Frees the underlying slab back to `dev` and resets the cursor to `0`.
    pub fn deinit(self: *Arena, dev: *Device) void {
        dev.freeBuffer(u8, &self.slab);
        self.offset = 0;
    }

    /// Suballocates `count` elements of `T` aligned to `@alignOf(T)`.
    ///
    /// Returns `error.OutOfMemory` without modifying `self.offset` if the aligned
    /// range would overflow `usize` or exceed `slab.byteSize()`.
    pub fn alloc(
        self: *Arena,
        comptime T: type,
        count: usize,
    ) error{OutOfMemory}!ArenaSlice(T) {
        return self.allocAligned(T, count, @max(@alignOf(T), 1));
    }

    /// Suballocates `count` elements of `T` aligned to an explicit power-of-two `alignment`.
    ///
    /// Zero-sized types and `count == 0` return immediately without advancing `offset`
    /// or consuming alignment padding, so zero-count requests succeed even at capacity.
    pub fn allocAligned(
        self: *Arena,
        comptime T: type,
        count: usize,
        alignment: usize,
    ) error{OutOfMemory}!ArenaSlice(T) {
        assert(alignment > 0);
        assert(std.math.isPowerOfTwo(alignment));
        assert(alignment >= @alignOf(T));

        const elem_size = @sizeOf(T);
        if (count == 0 or elem_size == 0) {
            const dev_addr = if (self.slab.ptr.isNull())
                DevicePtr(T).null_ptr
            else
                self.slab.ptr.offset(self.offset).cast(T);
            return .{ .ptr = dev_addr, .host = &.{} };
        }

        const cap = self.slab.byteSize();
        assert(self.offset <= cap);

        const align_mask = alignment - 1;
        if (self.offset > std.math.maxInt(usize) - align_mask) return error.OutOfMemory;
        const aligned = (self.offset + align_mask) & ~align_mask;
        if (aligned > cap) return error.OutOfMemory;
        if (count > (cap - aligned) / elem_size) return error.OutOfMemory;
        const bytes = count * elem_size;

        if (!self.slab.ptr.isNull()) {
            assert(self.slab.ptr.addr % alignment == 0);
        }
        if (self.slab.mapped) |raw| {
            assert(@intFromPtr(raw.ptr) % alignment == 0);
        }

        self.offset = aligned + bytes;
        assert(self.offset <= cap);

        const dev_addr = if (self.slab.ptr.isNull())
            DevicePtr(T).null_ptr
        else
            self.slab.ptr.offset(aligned).cast(T);

        const host: []T = if (self.slab.mapped) |raw| blk: {
            const sub = raw[aligned .. aligned + bytes];
            const ptr: [*]T = @ptrCast(@alignCast(sub.ptr));
            break :blk ptr[0..count];
        } else &.{};

        return .{ .ptr = dev_addr, .host = host };
    }

    /// Rewinds the bump cursor to `0` so the entire slab can be reused.
    pub inline fn reset(self: *Arena) void {
        self.offset = 0;
    }

    /// Returns bytes consumed so far including alignment padding.
    pub inline fn bytesUsed(self: *const Arena) usize {
        return self.offset;
    }

    /// Returns bytes remaining before the end of the slab.
    pub inline fn bytesRemaining(self: *const Arena) usize {
        return self.slab.byteSize() - self.offset;
    }

    /// Returns total capacity of the backing slab in bytes.
    pub inline fn capacity(self: *const Arena) usize {
        return self.slab.byteSize();
    }
};

/// Deprecated alias for `Arena`; preserved for backwards compatibility with v0.2 callers.
pub const GpuArena = Arena;

/// 3D dispatch grid or workgroup dimension tuple.
pub const DispatchDims = extern struct {
    x: u32 = 1,
    y: u32 = 1,
    z: u32 = 1,

    /// Constructs a 3D dimension tuple.
    pub inline fn init(x: u32, y: u32, z: u32) DispatchDims {
        return .{ .x = x, .y = y, .z = z };
    }

    /// Constructs a 1D linear dimension tuple `(x, 1, 1)`.
    pub inline fn linear(x: u32) DispatchDims {
        return .{ .x = x, .y = 1, .z = 1 };
    }
};

/// Execution and memory visibility barrier scope between recorded GPU commands.
pub const BarrierScope = enum(u8) {
    compute_to_compute,
    transfer_to_compute,
    compute_to_transfer,
    transfer_to_transfer,
    compute_to_host,
    host_to_compute,
    all,
};

/// Monotonic submission ticket backed by a timeline semaphore counter.
///
/// Value `0` represents an empty submission that is always already complete.
pub const TimelineTicket = struct {
    value: u64 = 0,
};

/// Static capability and identity metadata describing a Layer 0 `Device`.
pub const DeviceInfo = struct {
    name_buf: [256]u8 = @splat(0),
    name_len: u16 = 0,
    backend: BackendKind,
    device_type: DeviceType = .other,
    api_version: u32 = 0,
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    max_push_constant_size: u32 = 128,
    supports_buffer_device_address: bool = false,
    supports_timeline_semaphore: bool = false,
    /// `true` when the backend can import caller-owned page-aligned host RAM
    /// directly without staging copies (`VK_EXT_external_memory_host` on Vulkan).
    has_external_memory_host: bool = false,
    /// Required power-of-two byte alignment for both host pointer and byte length
    /// when calling `Device.importHostBuffer` (`0` when unsupported).
    min_host_import_align: u64 = 0,

    /// Returns the UTF-8 device name slice without trailing NUL padding.
    pub fn name(self: *const DeviceInfo) []const u8 {
        return self.name_buf[0..self.name_len];
    }
};

/// Backend-specific description used to compile or register a compute pipeline.
pub const PipelineDesc = union(enum) {
    spirv: struct {
        words: []const u32,
        entry_point: [:0]const u8 = "main",
        push_const_size: u32 = 0,
    },
    sim: struct {
        kernel: sim_gpu.KernelFn,
        workgroup_dim: DispatchDims,
        shared_bytes: usize = 0,
        push_const_size: u32 = 0,
    },
};

/// Opaque handle to a compiled compute pipeline with a single push-constant range.
pub const Pipeline = struct {
    backend: BackendKind,
    handle: u64,
    push_const_size: u32,
};

/// Unified Layer 0 command buffer recording dispatches, barriers, and copies.
pub const CmdBuf = union(BackendKind) {
    sim: sim_gpu.CmdBuf,
    vulkan: vulkan.CmdBuf,

    /// Records a compute dispatch passing `push` (a padding-free POD/`extern struct`
    /// or scalar value) verbatim as push constants.
    pub fn dispatch(
        self: *CmdBuf,
        pipe: Pipeline,
        grid: DispatchDims,
        push: anytype,
    ) !void {
        comptime {
            if (!zest.pod.isPod(@TypeOf(push))) {
                @compileError("CmdBuf.dispatch requires a POD push-constant type with no padding");
            }
        }
        const bytes = std.mem.asBytes(&push);
        return self.dispatchBytes(pipe, grid, bytes);
    }

    /// Records a compute dispatch with raw push-constant bytes.
    pub fn dispatchBytes(
        self: *CmdBuf,
        pipe: Pipeline,
        grid: DispatchDims,
        push_bytes: []const u8,
    ) !void {
        switch (self.*) {
            .sim => |*c| {
                if (pipe.backend != .sim) return error.BackendMismatch;
                try c.cmdDispatch(pipe.handle, grid, push_bytes);
            },
            .vulkan => |*c| {
                if (pipe.backend != .vulkan) return error.BackendMismatch;
                try c.cmdDispatch(pipe.handle, grid, push_bytes);
            },
        }
    }

    /// Records an execution and memory barrier covering `scope`.
    pub fn barrier(self: *CmdBuf, scope: BarrierScope) !void {
        switch (self.*) {
            .sim => |*c| try c.cmdBarrier(scope),
            .vulkan => |*c| try c.cmdBarrier(scope),
        }
    }

    /// Records a device-to-device copy of `byte_len` bytes between live buffers.
    pub fn copyBytes(
        self: *CmdBuf,
        dst: DevicePtr(u8),
        src: DevicePtr(u8),
        byte_len: usize,
    ) !void {
        switch (self.*) {
            .sim => |*c| try c.cmdCopyBytes(dst, src, byte_len),
            .vulkan => |*c| try c.cmdCopyBytes(dst, src, byte_len),
        }
    }

    /// Releases any unsubmitted command-buffer state back to `dev`.
    pub fn deinit(self: *CmdBuf, dev: *Device) void {
        switch (self.*) {
            .sim => |*c| c.deinit(dev.sim.allocator),
            .vulkan => |*c| c.deinit(&dev.vulkan),
        }
    }
};

/// Unified Layer 0 compute device dispatching directly to `SimGpu` or `VulkanDevice`.
pub const Device = union(BackendKind) {
    sim: sim_gpu.SimGpu,
    vulkan: vulkan.VulkanDevice,

    /// Initializes a deterministic CPU simulation device.
    pub fn initSim(allocator: std.mem.Allocator, opts: sim_gpu.Options) !Device {
        return .{ .sim = try sim_gpu.SimGpu.init(allocator, opts) };
    }

    /// Dynamically loads `libvulkan.so.1` and opens a hardware Vulkan compute device.
    pub fn initVulkan(allocator: std.mem.Allocator, opts: vulkan.Options) !Device {
        return .{ .vulkan = try vulkan.VulkanDevice.init(allocator, opts) };
    }

    /// Releases all backend resources owned by this device.
    pub fn deinit(self: *Device) void {
        switch (self.*) {
            .sim => |*s| s.deinit(),
            .vulkan => |*v| v.deinit(),
        }
    }

    /// Returns device identity and feature flags.
    pub fn deviceInfo(self: *const Device) DeviceInfo {
        return switch (self.*) {
            .sim => |*s| s.deviceInfo(),
            .vulkan => |*v| v.deviceInfo(),
        };
    }

    /// Returns portable hardware capability limits for scheduling and auto-tuning.
    pub fn deviceCaps(self: *const Device) schedule.DeviceCaps {
        return switch (self.*) {
            .sim => |*s| s.deviceCaps(),
            .vulkan => |*v| v.deviceCaps(),
        };
    }

    /// Allocates a buffer of `count` elements of `T` naturally aligned to `@alignOf(T)`.
    pub fn allocBuffer(
        self: *Device,
        comptime T: type,
        count: usize,
        usage: BufferUsage,
    ) !Buffer(T) {
        return self.allocBufferAligned(T, count, @max(@alignOf(T), 1), usage);
    }

    /// Allocates a buffer of `count` elements of `T` aligned to at least `min_align` bytes
    /// on both the GPU device address and (when mapped) the host virtual address.
    pub fn allocBufferAligned(
        self: *Device,
        comptime T: type,
        count: usize,
        min_align: usize,
        usage: BufferUsage,
    ) !Buffer(T) {
        if (min_align == 0 or !std.math.isPowerOfTwo(min_align) or min_align < @alignOf(T)) {
            return error.UnsupportedAlignment;
        }
        if (usage.host_visible and !usage.host_coherent) {
            return error.UnsupportedNonCoherentMapping;
        }
        const byte_size = std.math.mul(usize, count, @sizeOf(T)) catch {
            return error.OutOfMemory;
        };
        const kind: BackendKind = self.*;
        if (byte_size == 0) {
            return .{
                .ptr = .null_ptr,
                .mapped = if (usage.host_visible) &.{} else null,
                .len = count,
                .byte_size = 0,
                .backend_handle = 0,
                .backend = kind,
            };
        }

        const raw: RawBuffer = switch (self.*) {
            .sim => |*s| try s.allocBufferBytes(byte_size, min_align, usage),
            .vulkan => |*v| try v.allocBufferBytes(byte_size, min_align, usage),
        };

        const mapped: ?[]T = if (raw.mapped) |bytes| blk: {
            const aligned_ptr: [*]T = @ptrCast(@alignCast(bytes.ptr));
            break :blk aligned_ptr[0..count];
        } else null;

        return .{
            .ptr = .{ .addr = raw.device_addr },
            .mapped = mapped,
            .len = count,
            .byte_size = byte_size,
            .backend_handle = raw.handle,
            .backend = kind,
        };
    }

    /// Imports caller-owned, page-aligned cached host RAM directly into GPU address
    /// space without copying or write-combining overhead.
    ///
    /// Both `@intFromPtr(host_slice.ptr)` and `host_slice.len * @sizeOf(T)` must be
    /// aligned to `deviceInfo().min_host_import_align` (4096 bytes on AMD RADV), and
    /// `usage` must set both `host_visible = true` and `host_coherent = true`.
    /// The caller retains ownership of `host_slice` and must keep it mapped and
    /// alive until after `freeBuffer` completes; freeing the `Buffer` only
    /// releases the backend handle and never unmaps or frees the host slice.
    ///
    /// Performance caveat: on Linux AMD RADV with `bufferDeviceAddress`, every live
    /// `VK_EXT_external_memory_host` (`USERPTR`) buffer is re-validated on every
    /// `vkQueueSubmit` (~8.8 ms/GiB measured on Renoir: 124.7 ms for an empty barrier
    /// submit with 14.22 GiB resident). Best for fast load/CPU-sharing or rare
    /// submits rather than per-token multi-submit decode over multi-GiB weights.
    pub fn importHostBuffer(
        self: *Device,
        comptime T: type,
        host_slice: []T,
        usage: BufferUsage,
    ) !Buffer(T) {
        if (!usage.host_visible) return error.UnsupportedHostImportUsage;
        if (!usage.host_coherent) return error.UnsupportedNonCoherentMapping;
        const byte_size = std.math.mul(usize, host_slice.len, @sizeOf(T)) catch {
            return error.OutOfMemory;
        };
        const kind: BackendKind = self.*;
        if (byte_size == 0) {
            return .{
                .ptr = .null_ptr,
                .mapped = host_slice,
                .len = host_slice.len,
                .byte_size = 0,
                .backend_handle = 0,
                .backend = kind,
            };
        }

        const min_dev_align: usize = @max(@alignOf(T), 1);
        const raw_bytes: []u8 = std.mem.sliceAsBytes(host_slice);
        const raw: RawBuffer = switch (self.*) {
            .sim => |*s| try s.importHostBufferBytes(raw_bytes, min_dev_align, usage),
            .vulkan => |*v| try v.importHostBufferBytes(raw_bytes, min_dev_align, usage),
        };

        return .{
            .ptr = .{ .addr = raw.device_addr },
            .mapped = host_slice,
            .len = host_slice.len,
            .byte_size = byte_size,
            .backend_handle = raw.handle,
            .backend = kind,
        };
    }

    /// Releases `buf` back to the owning backend and clears all fields in `buf`.
    pub fn freeBuffer(self: *Device, comptime T: type, buf: *Buffer(T)) void {
        if (buf.backend_handle != 0) {
            assert(buf.backend == @as(BackendKind, self.*));
            switch (self.*) {
                .sim => |*s| s.freeBufferHandle(buf.backend_handle),
                .vulkan => |*v| v.freeBufferHandle(buf.backend_handle),
            }
        }
        buf.* = .{};
    }

    /// Creates a descriptor-free compute pipeline with a single push-constant block.
    pub fn createComputePipeline(self: *Device, desc: PipelineDesc) !Pipeline {
        return switch (self.*) {
            .sim => |*s| switch (desc) {
                .sim => |d| .{
                    .backend = .sim,
                    .handle = try s.createComputePipeline(
                        d.kernel,
                        d.workgroup_dim,
                        d.shared_bytes,
                        d.push_const_size,
                    ),
                    .push_const_size = d.push_const_size,
                },
                .spirv => error.UnsupportedPipelineKind,
            },
            .vulkan => |*v| switch (desc) {
                .spirv => |d| .{
                    .backend = .vulkan,
                    .handle = try v.createComputePipeline(
                        d.words,
                        d.entry_point,
                        d.push_const_size,
                    ),
                    .push_const_size = d.push_const_size,
                },
                .sim => error.UnsupportedPipelineKind,
            },
        };
    }

    /// Destroys a compute pipeline handle and zeroes it.
    pub fn destroyPipeline(self: *Device, pipe: *Pipeline) void {
        if (pipe.handle == 0) return;
        switch (self.*) {
            .sim => |*s| {
                assert(pipe.backend == .sim);
                s.destroyPipeline(pipe.handle);
            },
            .vulkan => |*v| {
                assert(pipe.backend == .vulkan);
                v.destroyPipeline(pipe.handle);
            },
        }
        pipe.handle = 0;
    }

    /// Begins recording a new command buffer.
    pub fn beginCmd(self: *Device) !CmdBuf {
        return switch (self.*) {
            .sim => |*s| .{ .sim = try s.beginCmd() },
            .vulkan => |*v| .{ .vulkan = try v.beginCmd() },
        };
    }

    /// Finalizes recording on `cmd` so it is ready for `submit`.
    pub fn endCmd(self: *Device, cmd: *CmdBuf) !void {
        switch (self.*) {
            .sim => |*s| try s.endCmd(&cmd.sim),
            .vulkan => |*v| try v.endCmd(&cmd.vulkan),
        }
    }

    /// Submits a finalized command buffer and returns its timeline ticket.
    pub fn submit(self: *Device, cmd: *CmdBuf) !TimelineTicket {
        return switch (self.*) {
            .sim => |*s| try s.submit(&cmd.sim),
            .vulkan => |*v| try v.submit(&cmd.vulkan),
        };
    }

    /// Non-blocking check returning `true` when `ticket` has completed on the device.
    pub fn pollTimeline(self: *Device, ticket: TimelineTicket) !bool {
        return switch (self.*) {
            .sim => |*s| s.pollTimeline(ticket),
            .vulkan => |*v| try v.pollTimeline(ticket),
        };
    }

    /// Blocks until `ticket` has completed on the device.
    ///
    /// Returns `error.InvalidTimelineTicket` if `ticket.value` exceeds the latest
    /// ticket issued by this device, preventing indefinite waits on forged tickets.
    pub fn awaitTimeline(self: *Device, ticket: TimelineTicket) !void {
        switch (self.*) {
            .sim => |*s| try s.awaitTimeline(ticket),
            .vulkan => |*v| try v.awaitTimeline(ticket),
        }
    }
};
