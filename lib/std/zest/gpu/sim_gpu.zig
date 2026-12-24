//! Deterministic CPU simulator for Zest Layer 0 (`SimGpu`).
//!
//! Models GPU global memory, per-workgroup shared memory, push constants,
//! barriers, and command-buffer submissions on a single host thread with zero
//! OS thread nondeterminism. Uses replay-gated phase execution so arbitrary
//! Zig kernel functions can call `try d.groupBarrier()` inside loops or
//! branches without platform-specific fiber assembly.
//!
//! Enforced hazards:
//! - `error.GpuOutOfBounds`: null/unknown device address, partial-tail spill, or
//!   out-of-bounds shared-memory access.
//! - `error.GpuUseAfterFree`: read, write, or copy touching a freed allocation.
//! - `error.SharedMemoryDataRace`: intra-workgroup RAW/WAR/WAW race between
//!   distinct threads in the same barrier phase (tracked per byte).
//! - `error.DivergentBarrier`: only a proper subset of threads in a workgroup
//!   invokes `groupBarrier()` in the current phase.
//! - `error.MissingDispatchBarrier`: cross-dispatch or transfer/compute RAW,
//!   WAR, or WAW access without an intervening barrier covering that scope.

const std = @import("../../std.zig");
const assert = std.debug.assert;
const gpu = @import("../gpu.zig");

const DevicePtr = gpu.DevicePtr;
const BufferUsage = gpu.BufferUsage;
const DispatchDims = gpu.DispatchDims;
const BarrierScope = gpu.BarrierScope;
const TimelineTicket = gpu.TimelineTicket;
const DeviceInfo = gpu.DeviceInfo;
const schedule = @import("schedule.zest");

/// Workgroup and intra-workgroup thread execution ordering policy.
pub const ScheduleStrategy = union(enum) {
    fifo,
    lifo,
    random: u64,
};

/// Configuration knobs for `SimGpu.init`.
pub const Options = struct {
    strategy: ScheduleStrategy = .fifo,
    subgroup_size: u32 = 32,
};

/// Signature for simulated GPU compute kernels.
pub const KernelFn = *const fn (d: *SimDispatch) anyerror!void;

/// Raw buffer allocation metadata returned to `gpu.Device`.
pub const RawBuffer = gpu.RawBuffer;

/// Internal error union including the phase-yield unwind sentinel.
///
/// The workgroup runner always intercepts `error.SimYield` and never leaks it
/// out of `submit`.
pub const SimError = error{
    GpuOutOfBounds,
    GpuUseAfterFree,
    SharedMemoryDataRace,
    DivergentBarrier,
    MissingDispatchBarrier,
    MissingTransferUsage,
    InvalidPushConstantSize,
    InvalidPipelineHandle,
    InvalidTimelineTicket,
    CommandBufferNotEnded,
    CommandBufferAlreadyEnded,
    CommandBufferAlreadySubmitted,
    CommandBufferOwnerMismatch,
    UnsupportedAlignment,
    UnsupportedNonCoherentMapping,
    UnsupportedHostImportUsage,
    DispatchOverflow,
    OverlappingCopy,
    OutOfMemory,
    SimYield,
};

const max_push_bytes: usize = 128;
const guard_gap_bytes: u64 = 4096;
const initial_base_addr: u64 = 0x0001_0000_0000;
/// Alignment enforced by `SimGpu.importHostBufferBytes` to match `VK_EXT_external_memory_host`
/// on typical 4 KiB-page Linux GPUs such as AMD RADV.
pub const min_host_import_align: u64 = 4096;
const multi_reader_sentinel: u32 = std.math.maxInt(u32);
const unset_phase_sentinel: u32 = std.math.maxInt(u32);

const HazardBits = packed struct(u8) {
    c_write_vis_to_c: bool = false,
    c_read_vis_to_c: bool = false,
    c_write_vis_to_t: bool = false,
    c_read_vis_to_t: bool = false,
    t_write_vis_to_c: bool = false,
    t_read_vis_to_c: bool = false,
    t_write_vis_to_t: bool = false,
    t_read_vis_to_t: bool = false,
};

const StagedHazardBits = packed struct(u8) {
    compute_write: bool = false,
    compute_read: bool = false,
    transfer_write: bool = false,
    transfer_read: bool = false,
    _pad: u4 = 0,
};

/// Per-allocation tracking record. Freed entries stay in the registry with
/// `alive = false` and never have their synthetic virtual address range reused,
/// guaranteeing exact `GpuUseAfterFree` detection and keeping `base_addr` sorted
/// strictly increasing for O(log N) binary-search lookup.
const BufferSlot = struct {
    base_addr: u64,
    byte_len: usize,
    data: []u8,
    alignment: std.mem.Alignment,
    generation: u32,
    alive: bool,
    /// `true` when `data` is caller-owned RAM imported via `importHostBufferBytes`;
    /// `freeBufferHandle` and `deinit` must never free `data` in that case.
    is_host_imported: bool = false,
    transfer_src: bool,
    transfer_dst: bool,
    touched: bool = false,
    // Directed cross-command hazard state inside the currently executing CmdBuf.
    hazards: HazardBits = .{},
    // Staged flags for the active dispatch/copy; committed once it finishes so
    // a single dispatch reading and writing its own disjoint lanes is legal.
    staged: StagedHazardBits = .{},
};

const PipelineSlot = struct {
    kernel: KernelFn,
    workgroup_dim: DispatchDims,
    shared_bytes: usize,
    push_const_size: u32,
    generation: u32,
    alive: bool,
};

const CommandTag = enum(u8) {
    dispatch,
    barrier,
    copy,
};

const Command = struct {
    tag: CommandTag,
    pipeline_handle: u64 = 0,
    grid: DispatchDims = .{},
    push_len: u8 = 0,
    push_data: [max_push_bytes]u8 = @splat(0),
    barrier_scope: BarrierScope = .all,
    dst_addr: u64 = 0,
    src_addr: u64 = 0,
    copy_len: usize = 0,
};

/// Command buffer recorded sequentially against a `SimGpu` device.
pub const CmdBuf = struct {
    commands: std.ArrayList(Command) = .empty,
    owner: *SimGpu,
    ended: bool = false,
    submitted: bool = false,
    allocator: std.mem.Allocator,

    /// Appends a compute dispatch command with a copied snapshot of push constants.
    pub fn cmdDispatch(
        self: *CmdBuf,
        pipeline_handle: u64,
        grid: DispatchDims,
        push_bytes: []const u8,
    ) SimError!void {
        if (self.submitted) return error.CommandBufferAlreadySubmitted;
        if (self.ended) return error.CommandBufferAlreadyEnded;
        if (push_bytes.len > max_push_bytes) return error.InvalidPushConstantSize;

        var cmd: Command = .{
            .tag = .dispatch,
            .pipeline_handle = pipeline_handle,
            .grid = grid,
            .push_len = @intCast(push_bytes.len),
        };
        if (push_bytes.len > 0) {
            @memcpy(cmd.push_data[0..push_bytes.len], push_bytes);
        }
        try self.commands.append(self.allocator, cmd);
    }

    /// Appends an execution/memory barrier command covering `scope`.
    pub fn cmdBarrier(self: *CmdBuf, scope: BarrierScope) SimError!void {
        if (self.submitted) return error.CommandBufferAlreadySubmitted;
        if (self.ended) return error.CommandBufferAlreadyEnded;
        try self.commands.append(self.allocator, .{
            .tag = .barrier,
            .barrier_scope = scope,
        });
    }

    /// Appends a device-to-device byte copy command.
    pub fn cmdCopyBytes(
        self: *CmdBuf,
        dst: DevicePtr(u8),
        src: DevicePtr(u8),
        byte_len: usize,
    ) SimError!void {
        if (self.submitted) return error.CommandBufferAlreadySubmitted;
        if (self.ended) return error.CommandBufferAlreadyEnded;
        try self.commands.append(self.allocator, .{
            .tag = .copy,
            .dst_addr = dst.addr,
            .src_addr = src.addr,
            .copy_len = byte_len,
        });
    }

    /// Releases recorded commands if the buffer was not submitted.
    pub fn deinit(self: *CmdBuf, allocator: std.mem.Allocator) void {
        self.commands.deinit(allocator);
        self.commands = .empty;
        self.ended = false;
        self.submitted = false;
    }
};

/// Per-thread replay log storing raw bytes returned by `read` and `sharedRead`
/// in earlier barrier phases so replaying phases `0..p-1` reconstructs the
/// exact local control flow and variables of thread `t` at phase `p`.
const ThreadReplayState = struct {
    global_read_bytes: std.ArrayList(u8) = .empty,
    shared_read_bytes: std.ArrayList(u8) = .empty,

    fn deinit(self: *ThreadReplayState, allocator: std.mem.Allocator) void {
        self.global_read_bytes.deinit(allocator);
        self.shared_read_bytes.deinit(allocator);
    }
};

/// Per-byte intra-workgroup shared-memory access metadata packed into a single
/// contiguous SoA allocation for cache locality, fewer allocator calls, and O(1)
/// barrier-epoch advancement without clearing between phases.
const SharedHazardTable = struct {
    backing: []u32,
    last_write_phase: []u32,
    last_writer: []u32,
    last_read_phase: []u32,
    last_reader: []u32,

    fn init(allocator: std.mem.Allocator, byte_len: usize) !SharedHazardTable {
        if (byte_len == 0) {
            return .{
                .backing = &.{},
                .last_write_phase = &.{},
                .last_writer = &.{},
                .last_read_phase = &.{},
                .last_reader = &.{},
            };
        }
        const total_words = std.math.mul(usize, byte_len, 4) catch return error.OutOfMemory;
        const backing = try allocator.alloc(u32, total_words);
        const lw_phase = backing[0..byte_len];
        const lw_tid = backing[byte_len .. byte_len * 2];
        const lr_phase = backing[byte_len * 2 .. byte_len * 3];
        const lr_tid = backing[byte_len * 3 .. total_words];

        @memset(lw_phase, unset_phase_sentinel);
        @memset(lw_tid, 0);
        @memset(lr_phase, unset_phase_sentinel);
        @memset(lr_tid, 0);

        return .{
            .backing = backing,
            .last_write_phase = lw_phase,
            .last_writer = lw_tid,
            .last_read_phase = lr_phase,
            .last_reader = lr_tid,
        };
    }

    fn deinit(self: *SharedHazardTable, allocator: std.mem.Allocator) void {
        if (self.backing.len > 0) {
            allocator.free(self.backing);
        }
        self.* = .{
            .backing = &.{},
            .last_write_phase = &.{},
            .last_writer = &.{},
            .last_read_phase = &.{},
            .last_reader = &.{},
        };
    }

    fn checkAndRecordRead(
        self: *SharedHazardTable,
        byte_offset: usize,
        byte_len: usize,
        thread_idx: u32,
        phase: u32,
    ) SimError!void {
        const end = byte_offset + byte_len;
        for (byte_offset..end) |i| {
            // RAW: another thread wrote this byte in the current unsynchronized phase.
            if (self.last_write_phase[i] == phase and self.last_writer[i] != thread_idx) {
                return error.SharedMemoryDataRace;
            }
            if (self.last_read_phase[i] != phase) {
                self.last_read_phase[i] = phase;
                self.last_reader[i] = thread_idx;
            } else if (self.last_reader[i] != thread_idx) {
                self.last_reader[i] = multi_reader_sentinel;
            }
        }
    }

    fn checkAndRecordWrite(
        self: *SharedHazardTable,
        byte_offset: usize,
        byte_len: usize,
        thread_idx: u32,
        phase: u32,
    ) SimError!void {
        const end = byte_offset + byte_len;
        for (byte_offset..end) |i| {
            // WAW: another thread wrote this byte in the current phase.
            if (self.last_write_phase[i] == phase and self.last_writer[i] != thread_idx) {
                return error.SharedMemoryDataRace;
            }
            // WAR: one or more other threads read this byte in the current phase.
            if (self.last_read_phase[i] == phase and self.last_reader[i] != thread_idx) {
                return error.SharedMemoryDataRace;
            }
            self.last_write_phase[i] = phase;
            self.last_writer[i] = thread_idx;
        }
    }
};

/// Execution context handed to each simulated shader invocation.
///
/// Tracks the thread's coordinates, push constants, live shared memory, replay
/// cursor for phases prior to `active_phase`, and hazard hooks into `SimGpu`.
pub const SimDispatch = struct {
    sim: *SimGpu,
    group_id: DispatchDims,
    local_id: DispatchDims,
    group_dim: DispatchDims,
    num_groups: DispatchDims,
    local_linear_id: u32,
    push_data: []const u8,
    shared_mem: []u8,
    shared_hazards: *SharedHazardTable,
    replay: *ThreadReplayState,
    active_phase: u32,
    barrier_count: u32 = 0,
    global_read_cursor: usize = 0,
    shared_read_cursor: usize = 0,
    hit_barrier: bool = false,
    barrier_site: usize = 0,

    /// Returns the 3D global invocation coordinate (`group_id * group_dim + local_id`).
    pub inline fn globalId(self: *const SimDispatch) DispatchDims {
        return .{
            .x = self.group_id.x * self.group_dim.x + self.local_id.x,
            .y = self.group_id.y * self.group_dim.y + self.local_id.y,
            .z = self.group_id.z * self.group_dim.z + self.local_id.z,
        };
    }

    /// Returns the 3D workgroup coordinate inside the dispatch grid.
    pub inline fn groupId(self: *const SimDispatch) DispatchDims {
        return self.group_id;
    }

    /// Returns the 3D thread coordinate inside the current workgroup.
    pub inline fn localId(self: *const SimDispatch) DispatchDims {
        return self.local_id;
    }

    /// Returns the subgroup lane index for this thread (`local_linear_id % subgroup_size`).
    pub inline fn laneId(self: *const SimDispatch) u32 {
        return self.local_linear_id % self.sim.subgroup_size;
    }

    /// Returns the 3D workgroup dimensions.
    pub inline fn groupDim(self: *const SimDispatch) DispatchDims {
        return self.group_dim;
    }

    /// Returns the 3D dispatch grid dimensions in workgroups.
    pub inline fn numGroups(self: *const SimDispatch) DispatchDims {
        return self.num_groups;
    }

    /// Returns the raw push-constant byte slice passed to this dispatch.
    pub inline fn pushBytes(self: *const SimDispatch) []const u8 {
        return self.push_data;
    }

    /// Reads the push-constant block as a POD/extern struct value `T`.
    pub fn pushAs(self: *const SimDispatch, comptime T: type) T {
        assert(self.push_data.len >= @sizeOf(T));
        var val: T = undefined;
        @memcpy(std.mem.asBytes(&val), self.push_data[0..@sizeOf(T)]);
        return val;
    }

    /// Reads one value of `T` from global GPU memory with bounds, UAF, and
    /// cross-dispatch barrier checks.
    pub fn read(self: *SimDispatch, comptime T: type, ptr: DevicePtr(T)) SimError!T {
        const byte_len = @sizeOf(T);
        if (self.barrier_count < self.active_phase) {
            var val: T = undefined;
            const end = self.global_read_cursor + byte_len;
            assert(end <= self.replay.global_read_bytes.items.len);
            @memcpy(
                std.mem.asBytes(&val),
                self.replay.global_read_bytes.items[self.global_read_cursor..end],
            );
            self.global_read_cursor = end;
            return val;
        }

        const resolved = try self.sim.resolveGlobalRange(ptr.addr, byte_len);
        try self.sim.markSlotTouched(resolved.slot_idx);
        const slot = &self.sim.buffers.items[resolved.slot_idx];
        // Cross-dispatch RAW check: a prior dispatch or transfer wrote without a barrier
        // covering visibility to compute shaders.
        if (slot.hazards.c_write_vis_to_c or slot.hazards.t_write_vis_to_c) {
            return error.MissingDispatchBarrier;
        }
        slot.staged.compute_read = true;

        var val: T = undefined;
        const src_bytes = slot.data[resolved.offset .. resolved.offset + byte_len];
        @memcpy(std.mem.asBytes(&val), src_bytes);
        if (byte_len > 0) {
            try self.replay.global_read_bytes.appendSlice(self.sim.allocator, src_bytes);
        }
        self.sim.mixTrace(0x5244, ptr.addr);
        self.sim.mixTrace(self.local_linear_id, self.active_phase);
        return val;
    }

    /// Writes one value of `T` to global GPU memory with bounds, UAF, and
    /// cross-dispatch barrier checks.
    pub fn write(self: *SimDispatch, comptime T: type, ptr: DevicePtr(T), val: T) SimError!void {
        if (self.barrier_count < self.active_phase) return;

        const byte_len = @sizeOf(T);
        const resolved = try self.sim.resolveGlobalRange(ptr.addr, byte_len);
        try self.sim.markSlotTouched(resolved.slot_idx);
        const slot = &self.sim.buffers.items[resolved.slot_idx];
        // Cross-dispatch WAW/WAR check across unsynchronized dispatches or transfers.
        if (slot.hazards.c_write_vis_to_c or
            slot.hazards.c_read_vis_to_c or
            slot.hazards.t_write_vis_to_c or
            slot.hazards.t_read_vis_to_c)
        {
            return error.MissingDispatchBarrier;
        }
        slot.staged.compute_write = true;

        const dst_bytes = slot.data[resolved.offset .. resolved.offset + byte_len];
        @memcpy(dst_bytes, std.mem.asBytes(&val));
        self.sim.mixTrace(0x5752, ptr.addr);
        self.sim.mixTraceBytes(dst_bytes);
    }

    /// Reads element `elem_index` of type `T` from workgroup shared memory while
    /// enforcing bounds and per-byte intra-workgroup RAW race checks.
    pub fn sharedRead(self: *SimDispatch, comptime T: type, elem_index: usize) SimError!T {
        const byte_len = @sizeOf(T);
        if (self.barrier_count < self.active_phase) {
            var val: T = undefined;
            const end = self.shared_read_cursor + byte_len;
            assert(end <= self.replay.shared_read_bytes.items.len);
            @memcpy(
                std.mem.asBytes(&val),
                self.replay.shared_read_bytes.items[self.shared_read_cursor..end],
            );
            self.shared_read_cursor = end;
            return val;
        }

        const byte_off = std.math.mul(usize, elem_index, byte_len) catch {
            return error.GpuOutOfBounds;
        };
        if (byte_off > self.shared_mem.len or self.shared_mem.len - byte_off < byte_len) {
            return error.GpuOutOfBounds;
        }

        try self.shared_hazards.checkAndRecordRead(
            byte_off,
            byte_len,
            self.local_linear_id,
            self.active_phase,
        );

        var val: T = undefined;
        const src_bytes = self.shared_mem[byte_off .. byte_off + byte_len];
        @memcpy(std.mem.asBytes(&val), src_bytes);
        if (byte_len > 0) {
            try self.replay.shared_read_bytes.appendSlice(self.sim.allocator, src_bytes);
        }
        self.sim.mixTrace(0x5352, byte_off);
        self.sim.mixTrace(self.local_linear_id, self.active_phase);
        return val;
    }

    /// Writes element `elem_index` of type `T` into workgroup shared memory while
    /// enforcing bounds and per-byte intra-workgroup WAR/WAW race checks.
    pub fn sharedWrite(
        self: *SimDispatch,
        comptime T: type,
        elem_index: usize,
        val: T,
    ) SimError!void {
        if (self.barrier_count < self.active_phase) return;

        const byte_len = @sizeOf(T);
        const byte_off = std.math.mul(usize, elem_index, byte_len) catch {
            return error.GpuOutOfBounds;
        };
        if (byte_off > self.shared_mem.len or self.shared_mem.len - byte_off < byte_len) {
            return error.GpuOutOfBounds;
        }

        try self.shared_hazards.checkAndRecordWrite(
            byte_off,
            byte_len,
            self.local_linear_id,
            self.active_phase,
        );

        const dst_bytes = self.shared_mem[byte_off .. byte_off + byte_len];
        @memcpy(dst_bytes, std.mem.asBytes(&val));
        self.sim.mixTrace(0x5357, byte_off);
        self.sim.mixTraceBytes(dst_bytes);
    }

    /// Synchronizes all invocations in the current workgroup.
    ///
    /// Marked `noinline` so `@returnAddress()` uniquely identifies each static
    /// barrier call site, allowing the runner to catch textually divergent barriers
    /// (e.g., `if (tid == 0) try d.groupBarrier() else try d.groupBarrier()`).
    /// During replay of earlier phases this increments `barrier_count` and returns
    /// immediately; at the active phase it yields back to the workgroup scheduler.
    pub noinline fn groupBarrier(self: *SimDispatch) SimError!void {
        if (self.barrier_count < self.active_phase) {
            self.barrier_count += 1;
            return;
        }
        self.hit_barrier = true;
        self.barrier_site = @returnAddress();
        self.sim.mixTrace(0x42415252, (@as(u64, self.active_phase) << 32) | self.local_linear_id);
        return error.SimYield;
    }
};

/// Deterministic CPU GPU runtime mirroring Zest Layer 0 semantics.
pub const SimGpu = struct {
    allocator: std.mem.Allocator,
    strategy: ScheduleStrategy,
    subgroup_size: u32,
    next_addr: u64 = initial_base_addr,
    timeline_value: u64 = 0,
    dispatch_counter: u64 = 0,
    trace_hash: u64 = 0xcbf29ce484222325, // FNV-1a 64-bit offset basis
    buffers: std.ArrayList(BufferSlot) = .empty,
    pipelines: std.ArrayList(PipelineSlot) = .empty,
    touched_slots: std.ArrayList(u32) = .empty,

    /// Initializes an empty `SimGpu` instance with the given schedule strategy.
    pub fn init(allocator: std.mem.Allocator, opts: Options) !SimGpu {
        assert(opts.subgroup_size > 0);
        return .{
            .allocator = allocator,
            .strategy = opts.strategy,
            .subgroup_size = opts.subgroup_size,
        };
    }

    /// Frees all backing memory for live allocations and internal registries.
    pub fn deinit(self: *SimGpu) void {
        for (self.buffers.items) |*slot| {
            if (slot.alive and slot.data.len > 0) {
                if (!slot.is_host_imported) {
                    self.allocator.rawFree(slot.data, slot.alignment, @returnAddress());
                }
                slot.data = &.{};
                slot.alive = false;
                slot.is_host_imported = false;
            }
        }
        self.buffers.deinit(self.allocator);
        self.pipelines.deinit(self.allocator);
        self.touched_slots.deinit(self.allocator);
        self.* = undefined;
    }

    /// Returns hardware capabilities describing this simulated GPU (`subgroup_size`
    /// honors `Options.subgroup_size`).
    pub fn deviceCaps(self: *const SimGpu) schedule.DeviceCaps {
        var caps = schedule.DeviceCaps.simDefault();
        caps.subgroup_size = self.subgroup_size;
        return caps;
    }

    /// Returns synthetic device metadata declaring full Layer 0 capability parity.
    pub fn deviceInfo(self: *const SimGpu) DeviceInfo {
        _ = self;
        var info: DeviceInfo = .{
            .backend = .sim,
            .device_type = .cpu,
            .api_version = (1 << 22) | (4 << 12),
            .max_push_constant_size = max_push_bytes,
            .supports_buffer_device_address = true,
            .supports_timeline_semaphore = true,
            .has_external_memory_host = true,
            .min_host_import_align = min_host_import_align,
        };
        const label = "Zest SimGpu Deterministic CPU Simulator";
        @memcpy(info.name_buf[0..label.len], label);
        info.name_len = @intCast(label.len);
        return info;
    }

    /// Returns the rolling 64-bit trace hash over every executed access and barrier.
    ///
    /// Two runs with the same inputs and `ScheduleStrategy` seed always produce
    /// the identical `traceHash()`.
    pub inline fn traceHash(self: *const SimGpu) u64 {
        return self.trace_hash;
    }

    /// Allocates a host-backed buffer mapped to a unique, non-reused 64-bit range
    /// honoring `min_align` on both the host slice and synthetic device address.
    pub fn allocBufferBytes(
        self: *SimGpu,
        byte_size: usize,
        min_align: usize,
        usage: BufferUsage,
    ) !RawBuffer {
        assert(byte_size > 0);
        if (min_align == 0 or !std.math.isPowerOfTwo(min_align)) {
            return error.UnsupportedAlignment;
        }
        if (usage.host_visible and !usage.host_coherent) {
            return error.UnsupportedNonCoherentMapping;
        }

        const alignment = std.mem.Alignment.fromByteUnits(min_align);
        const raw_ptr = self.allocator.rawAlloc(byte_size, alignment, @returnAddress()) orelse {
            return error.OutOfMemory;
        };
        const data = raw_ptr[0..byte_size];
        errdefer self.allocator.rawFree(data, alignment, @returnAddress());
        @memset(data, 0);

        // Keep every synthetic allocation aligned to at least guard_gap_bytes and
        // min_align with a trailing guard gap so overflows never hit the next buffer.
        const addr_align = @max(guard_gap_bytes, @as(u64, min_align));
        const base = std.mem.alignForward(u64, self.next_addr, addr_align);
        const span = std.mem.alignForward(u64, @intCast(byte_size), guard_gap_bytes);
        self.next_addr = base + span + guard_gap_bytes;

        const idx: u32 = @intCast(self.buffers.items.len);
        const gen: u32 = 1;
        try self.buffers.append(self.allocator, .{
            .base_addr = base,
            .byte_len = byte_size,
            .data = data,
            .alignment = alignment,
            .generation = gen,
            .alive = true,
            .transfer_src = usage.transfer_src,
            .transfer_dst = usage.transfer_dst,
        });

        const handle = (@as(u64, gen) << 32) | idx;
        return .{
            .handle = handle,
            .device_addr = base,
            .mapped = if (usage.host_visible) data else null,
        };
    }

    /// Imports a caller-owned host byte slice into the simulator's synthetic GPU
    /// address space with the same alignment rules, `host_visible`/`host_coherent`
    /// requirement, and lifetime contract as `VulkanDevice.importHostBufferBytes`.
    /// Does not zero or free `host_slice`.
    pub fn importHostBufferBytes(
        self: *SimGpu,
        host_slice: []u8,
        min_dev_align: usize,
        usage: BufferUsage,
    ) !RawBuffer {
        assert(host_slice.len > 0);
        if (!usage.host_visible) return error.UnsupportedHostImportUsage;
        if (!usage.host_coherent) return error.UnsupportedNonCoherentMapping;
        if (min_dev_align == 0 or !std.math.isPowerOfTwo(min_dev_align)) {
            return error.UnsupportedAlignment;
        }
        const host_addr = @intFromPtr(host_slice.ptr);
        if (host_addr == 0 or
            host_addr % min_host_import_align != 0 or
            host_slice.len % min_host_import_align != 0)
        {
            return error.UnsupportedAlignment;
        }

        // Preserve non-reused address ranges with guard gaps and overflow guards so
        // bounds, `@alignOf(T)`, and UAF checks match live GPU semantics.
        const addr_align = @max(@max(guard_gap_bytes, min_host_import_align), @as(u64, min_dev_align));
        const align_mask = addr_align - 1;
        if (self.next_addr > std.math.maxInt(u64) - align_mask) return error.OutOfMemory;
        const base = (self.next_addr + align_mask) & ~align_mask;

        const gap_mask = guard_gap_bytes - 1;
        const slice_len_u64: u64 = @intCast(host_slice.len);
        if (slice_len_u64 > std.math.maxInt(u64) - gap_mask) return error.OutOfMemory;
        const span = (slice_len_u64 + gap_mask) & ~gap_mask;
        const next_after_span = std.math.add(u64, base, span) catch return error.OutOfMemory;
        const next_addr = std.math.add(u64, next_after_span, guard_gap_bytes) catch return error.OutOfMemory;

        const idx: u32 = @intCast(self.buffers.items.len);
        const gen: u32 = 1;
        try self.buffers.append(self.allocator, .{
            .base_addr = base,
            .byte_len = host_slice.len,
            .data = host_slice,
            .alignment = .@"1",
            .generation = gen,
            .alive = true,
            .is_host_imported = true,
            .transfer_src = usage.transfer_src,
            .transfer_dst = usage.transfer_dst,
        });
        self.next_addr = next_addr;

        const handle = (@as(u64, gen) << 32) | idx;
        return .{
            .handle = handle,
            .device_addr = base,
            .mapped = host_slice,
        };
    }

    /// Frees a buffer allocation while retaining its address tombstone for UAF checks.
    ///
    /// Leaves caller-owned host slices untouched when `is_host_imported` is set.
    /// Retires the slot generation to `0` if `maxInt(u32)` is reached to prevent ABA.
    pub fn freeBufferHandle(self: *SimGpu, handle: u64) void {
        const idx: usize = @intCast(handle & 0xffff_ffff);
        const gen: u32 = @intCast(handle >> 32);
        if (gen == 0 or idx >= self.buffers.items.len) return;

        const slot = &self.buffers.items[idx];
        if (!slot.alive or slot.generation != gen) return;

        if (!slot.is_host_imported) {
            self.allocator.rawFree(slot.data, slot.alignment, @returnAddress());
        }
        slot.data = &.{};
        slot.alive = false;
        slot.is_host_imported = false;
        slot.transfer_src = false;
        slot.transfer_dst = false;
        slot.generation = if (slot.generation == std.math.maxInt(u32))
            0
        else
            slot.generation + 1;
    }

    /// Registers a simulated compute kernel pipeline.
    pub fn createComputePipeline(
        self: *SimGpu,
        kernel: KernelFn,
        workgroup_dim: DispatchDims,
        shared_bytes: usize,
        push_const_size: u32,
    ) !u64 {
        if (push_const_size > max_push_bytes) return error.InvalidPushConstantSize;
        if (push_const_size % 4 != 0) return error.InvalidPushConstantSize;
        assert(workgroup_dim.x > 0);
        assert(workgroup_dim.y > 0);
        assert(workgroup_dim.z > 0);

        const idx: u32 = @intCast(self.pipelines.items.len);
        const gen: u32 = 1;
        try self.pipelines.append(self.allocator, .{
            .kernel = kernel,
            .workgroup_dim = workgroup_dim,
            .shared_bytes = shared_bytes,
            .push_const_size = push_const_size,
            .generation = gen,
            .alive = true,
        });
        return (@as(u64, gen) << 32) | idx;
    }

    /// Invalidates a registered pipeline handle.
    ///
    /// Retires the slot generation to `0` if `maxInt(u32)` is reached to prevent ABA.
    pub fn destroyPipeline(self: *SimGpu, handle: u64) void {
        const idx: usize = @intCast(handle & 0xffff_ffff);
        const gen: u32 = @intCast(handle >> 32);
        if (gen == 0 or idx >= self.pipelines.items.len) return;

        const slot = &self.pipelines.items[idx];
        if (!slot.alive or slot.generation != gen) return;
        slot.alive = false;
        slot.generation = if (slot.generation == std.math.maxInt(u32))
            0
        else
            slot.generation + 1;
    }

    /// Begins recording a new `SimGpu` command buffer.
    pub fn beginCmd(self: *SimGpu) !CmdBuf {
        return .{ .allocator = self.allocator, .owner = self };
    }

    /// Finalizes a command buffer for submission.
    pub fn endCmd(self: *SimGpu, cmd: *CmdBuf) !void {
        if (cmd.owner != self) return error.CommandBufferOwnerMismatch;
        if (cmd.submitted) return error.CommandBufferAlreadySubmitted;
        if (cmd.ended) return error.CommandBufferAlreadyEnded;
        cmd.ended = true;
    }

    /// Deterministically executes every recorded command and advances the timeline.
    ///
    /// Validation errors (`owner`, `submitted`, `ended`) leave `cmd` intact so the
    /// caller can inspect or end it cleanly; once execution begins, recorded commands
    /// are freed on exit while `ended` and `submitted` remain set to reject reuse.
    pub fn submit(self: *SimGpu, cmd: *CmdBuf) !TimelineTicket {
        if (cmd.owner != self) return error.CommandBufferOwnerMismatch;
        if (cmd.submitted) return error.CommandBufferAlreadySubmitted;
        if (!cmd.ended) return error.CommandBufferNotEnded;
        defer {
            cmd.commands.deinit(self.allocator);
            cmd.commands = .empty;
            cmd.submitted = true;
            cmd.ended = true;
        }

        self.resetHazardTracking();

        for (cmd.commands.items) |command| {
            switch (command.tag) {
                .dispatch => {
                    const pipe = try self.lookupPipeline(command.pipeline_handle);
                    if (command.push_len != pipe.push_const_size) {
                        return error.InvalidPushConstantSize;
                    }
                    try self.executeDispatch(
                        pipe,
                        command.grid,
                        command.push_data[0..command.push_len],
                    );
                    self.commitStagedHazards();
                },
                .barrier => {
                    self.applyBarrier(command.barrier_scope);
                    self.mixTrace(0x43424152, @backingInt(command.barrier_scope));
                },
                .copy => {
                    try self.executeCopy(command.dst_addr, command.src_addr, command.copy_len);
                    self.commitStagedHazards();
                },
            }
        }

        self.timeline_value += 1;
        return .{ .value = self.timeline_value };
    }

    /// Simulation submissions execute eagerly, so tickets <= `timeline_value` are done.
    pub fn pollTimeline(self: *const SimGpu, ticket: TimelineTicket) bool {
        return ticket.value <= self.timeline_value;
    }

    /// Validates that `ticket` was issued by this device, matching `VulkanDevice.awaitTimeline`.
    pub fn awaitTimeline(self: *const SimGpu, ticket: TimelineTicket) SimError!void {
        if (ticket.value > self.timeline_value) return error.InvalidTimelineTicket;
    }

    fn markSlotTouched(self: *SimGpu, slot_idx: usize) SimError!void {
        const slot = &self.buffers.items[slot_idx];
        if (!slot.touched) {
            try self.touched_slots.append(self.allocator, @intCast(slot_idx));
            slot.touched = true;
        }
    }

    fn resetHazardTracking(self: *SimGpu) void {
        for (self.touched_slots.items) |slot_idx| {
            const slot = &self.buffers.items[slot_idx];
            slot.hazards = .{};
            slot.staged = .{};
            slot.touched = false;
        }
        self.touched_slots.clearRetainingCapacity();
    }

    fn commitStagedHazards(self: *SimGpu) void {
        for (self.touched_slots.items) |slot_idx| {
            const slot = &self.buffers.items[slot_idx];
            if (slot.staged.compute_write) {
                slot.hazards.c_write_vis_to_c = true;
                slot.hazards.c_write_vis_to_t = true;
            }
            if (slot.staged.compute_read) {
                slot.hazards.c_read_vis_to_c = true;
                slot.hazards.c_read_vis_to_t = true;
            }
            if (slot.staged.transfer_write) {
                slot.hazards.t_write_vis_to_c = true;
                slot.hazards.t_write_vis_to_t = true;
            }
            if (slot.staged.transfer_read) {
                slot.hazards.t_read_vis_to_c = true;
                slot.hazards.t_read_vis_to_t = true;
            }
            slot.staged = .{};
        }
    }

    fn applyBarrier(self: *SimGpu, scope: BarrierScope) void {
        for (self.touched_slots.items) |slot_idx| {
            const slot = &self.buffers.items[slot_idx];
            switch (scope) {
                .compute_to_compute => {
                    slot.hazards.c_write_vis_to_c = false;
                    slot.hazards.c_read_vis_to_c = false;
                },
                .transfer_to_compute => {
                    slot.hazards.t_write_vis_to_c = false;
                    slot.hazards.t_read_vis_to_c = false;
                },
                .compute_to_transfer => {
                    slot.hazards.c_write_vis_to_t = false;
                    slot.hazards.c_read_vis_to_t = false;
                },
                .transfer_to_transfer => {
                    slot.hazards.t_write_vis_to_t = false;
                    slot.hazards.t_read_vis_to_t = false;
                },
                .compute_to_host, .host_to_compute => {
                    // Host visibility barriers do not synchronize device-side compute/transfer pairs.
                },
                .all => {
                    slot.hazards = .{};
                },
            }
        }
    }

    fn lookupPipeline(self: *const SimGpu, handle: u64) SimError!*const PipelineSlot {
        const idx: usize = @intCast(handle & 0xffff_ffff);
        const gen: u32 = @intCast(handle >> 32);
        if (idx >= self.pipelines.items.len) return error.InvalidPipelineHandle;
        const slot = &self.pipelines.items[idx];
        if (!slot.alive or slot.generation != gen) return error.InvalidPipelineHandle;
        return slot;
    }

    const ResolvedRange = struct {
        slot_idx: usize,
        offset: usize,
    };

    fn resolveGlobalRange(self: *const SimGpu, addr: u64, byte_len: usize) SimError!ResolvedRange {
        if (addr == 0) return error.GpuOutOfBounds;
        const end_addr = std.math.add(u64, addr, @intCast(byte_len)) catch {
            return error.GpuOutOfBounds;
        };

        // Binary search works in O(log N) because synthetic base_addr ranges are
        // strictly increasing and tombstones are never removed or reordered.
        const items = self.buffers.items;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const slot = &items[mid];
            const slot_end = slot.base_addr + @as(u64, @intCast(slot.byte_len));
            if (addr < slot.base_addr) {
                hi = mid;
            } else if (addr >= slot_end) {
                lo = mid + 1;
            } else {
                if (!slot.alive) return error.GpuUseAfterFree;
                if (end_addr > slot_end) return error.GpuOutOfBounds;
                return .{
                    .slot_idx = mid,
                    .offset = @intCast(addr - slot.base_addr),
                };
            }
        }
        return error.GpuOutOfBounds;
    }

    fn executeCopy(self: *SimGpu, dst_addr: u64, src_addr: u64, byte_len: usize) SimError!void {
        if (byte_len == 0) return;
        const src = try self.resolveGlobalRange(src_addr, byte_len);
        const dst = try self.resolveGlobalRange(dst_addr, byte_len);
        try self.markSlotTouched(src.slot_idx);
        try self.markSlotTouched(dst.slot_idx);

        const src_slot = &self.buffers.items[src.slot_idx];
        const dst_slot = &self.buffers.items[dst.slot_idx];

        if (!src_slot.transfer_src or !dst_slot.transfer_dst) {
            return error.MissingTransferUsage;
        }

        if (src_slot.hazards.c_write_vis_to_t or src_slot.hazards.t_write_vis_to_t) {
            return error.MissingDispatchBarrier;
        }
        if (dst_slot.hazards.c_write_vis_to_t or
            dst_slot.hazards.c_read_vis_to_t or
            dst_slot.hazards.t_write_vis_to_t or
            dst_slot.hazards.t_read_vis_to_t)
        {
            return error.MissingDispatchBarrier;
        }

        if (src.slot_idx == dst.slot_idx) {
            const src_end = src.offset + byte_len;
            const dst_end = dst.offset + byte_len;
            if (src.offset < dst_end and dst.offset < src_end) return error.OverlappingCopy;
            @memmove(
                dst_slot.data[dst.offset..dst_end],
                dst_slot.data[src.offset..src_end],
            );
        } else {
            @memcpy(
                dst_slot.data[dst.offset .. dst.offset + byte_len],
                src_slot.data[src.offset .. src.offset + byte_len],
            );
        }

        src_slot.staged.transfer_read = true;
        dst_slot.staged.transfer_write = true;
        self.mixTrace(0x434f5059, dst_addr);
        self.mixTrace(0x5352435f, src_addr);
    }

    fn executeDispatch(
        self: *SimGpu,
        pipe: *const PipelineSlot,
        grid: DispatchDims,
        push_bytes: []const u8,
    ) !void {
        const grid_xy = std.math.mul(u64, grid.x, grid.y) catch return error.DispatchOverflow;
        const total_groups_u64 = std.math.mul(u64, grid_xy, grid.z) catch {
            return error.DispatchOverflow;
        };
        const dim_xy = std.math.mul(u64, pipe.workgroup_dim.x, pipe.workgroup_dim.y) catch {
            return error.DispatchOverflow;
        };
        const total_threads_u64 = std.math.mul(u64, dim_xy, pipe.workgroup_dim.z) catch {
            return error.DispatchOverflow;
        };
        if (total_groups_u64 == 0 or total_threads_u64 == 0) return;
        if (total_groups_u64 > std.math.maxInt(u32) or
            total_threads_u64 > std.math.maxInt(u32))
        {
            return error.DispatchOverflow;
        }

        const num_groups: usize = @intCast(total_groups_u64);
        const threads_per_group: usize = @intCast(total_threads_u64);
        const dispatch_id = self.dispatch_counter;
        self.dispatch_counter += 1;

        const group_order = try self.buildScheduleOrder(num_groups, dispatch_id, 0, 0);
        defer self.allocator.free(group_order);

        const shared_mem: []u8 = if (pipe.shared_bytes > 0)
            try self.allocator.alloc(u8, pipe.shared_bytes)
        else
            &.{};
        defer if (shared_mem.len > 0) self.allocator.free(shared_mem);

        var shared_hazards = try SharedHazardTable.init(self.allocator, pipe.shared_bytes);
        defer shared_hazards.deinit(self.allocator);

        const thread_states = try self.allocator.alloc(ThreadReplayState, threads_per_group);
        for (thread_states) |*ts| ts.* = .{};
        defer {
            for (thread_states) |*ts| ts.deinit(self.allocator);
            self.allocator.free(thread_states);
        }

        const thread_order = try self.allocator.alloc(u32, threads_per_group);
        defer self.allocator.free(thread_order);

        for (group_order, 0..) |group_linear, group_iter| {
            const gx = group_linear % grid.x;
            const gy = (group_linear / grid.x) % grid.y;
            const gz: u32 = @intCast(@as(u64, group_linear) / grid_xy);
            const group_id: DispatchDims = .{ .x = gx, .y = gy, .z = gz };

            if (shared_mem.len > 0) @memset(shared_mem, 0);
            for (thread_states) |*ts| {
                ts.global_read_bytes.clearRetainingCapacity();
                ts.shared_read_bytes.clearRetainingCapacity();
            }

            // Workgroup 0 inherits fresh unset_phase_sentinel arrays from SharedHazardTable.init;
            // subsequent workgroups reset them so phase 0 never collides with prior workgroup epochs.
            if (pipe.shared_bytes > 0 and group_iter > 0) {
                @memset(shared_hazards.last_write_phase, unset_phase_sentinel);
                @memset(shared_hazards.last_read_phase, unset_phase_sentinel);
            }

            var phase: u32 = 0;
            while (true) : (phase += 1) {
                // `unset_phase_sentinel` (maxInt(u32)) is reserved for untouched bytes, so
                // reset the table and wrap to 0 if a workgroup ever hits 2^32 - 1 barriers.
                if (phase == unset_phase_sentinel) {
                    if (pipe.shared_bytes > 0) {
                        @memset(shared_hazards.last_write_phase, unset_phase_sentinel);
                        @memset(shared_hazards.last_read_phase, unset_phase_sentinel);
                    }
                    phase = 0;
                }

                self.fillScheduleOrder(thread_order, dispatch_id, group_linear, phase);

                var hit_barrier_count: usize = 0;
                var phase_barrier_site: ?usize = null;
                for (thread_order) |tid| {
                    const lx = tid % pipe.workgroup_dim.x;
                    const ly = (tid / pipe.workgroup_dim.x) % pipe.workgroup_dim.y;
                    const lz: u32 = @intCast(@as(u64, tid) / dim_xy);

                    var ctx: SimDispatch = .{
                        .sim = self,
                        .group_id = group_id,
                        .local_id = .{ .x = lx, .y = ly, .z = lz },
                        .group_dim = pipe.workgroup_dim,
                        .num_groups = grid,
                        .local_linear_id = tid,
                        .push_data = push_bytes,
                        .shared_mem = shared_mem,
                        .shared_hazards = &shared_hazards,
                        .replay = &thread_states[tid],
                        .active_phase = phase,
                    };

                    pipe.kernel(&ctx) catch |err| switch (err) {
                        error.SimYield => {},
                        else => return err,
                    };

                    if (ctx.hit_barrier) {
                        if (phase_barrier_site) |expected_site| {
                            if (ctx.barrier_site != expected_site) {
                                return error.DivergentBarrier;
                            }
                        } else {
                            phase_barrier_site = ctx.barrier_site;
                        }
                        hit_barrier_count += 1;
                    }
                }

                if (hit_barrier_count == 0) break;
                if (hit_barrier_count != threads_per_group) return error.DivergentBarrier;
            }
        }
    }

    fn buildScheduleOrder(
        self: *const SimGpu,
        count: usize,
        dispatch_id: u64,
        group_id: u64,
        phase: u32,
    ) ![]u32 {
        const order = try self.allocator.alloc(u32, count);
        self.fillScheduleOrder(order, dispatch_id, group_id, phase);
        return order;
    }

    fn fillScheduleOrder(
        self: *const SimGpu,
        order: []u32,
        dispatch_id: u64,
        group_id: u64,
        phase: u32,
    ) void {
        const count = order.len;
        switch (self.strategy) {
            .fifo => {
                for (order, 0..) |*slot, i| slot.* = @intCast(i);
            },
            .lifo => {
                for (order, 0..) |*slot, i| slot.* = @intCast(count - 1 - i);
            },
            .random => |seed| {
                for (order, 0..) |*slot, i| slot.* = @intCast(i);
                var state = splitMix64(seed ^ (dispatch_id *% 0x9e3779b97f4a7c15));
                state = splitMix64(state ^ (group_id *% 0xbf58476d1ce4e5b9));
                state = splitMix64(state ^ phase);
                var i: usize = count;
                while (i > 1) {
                    i -= 1;
                    state = splitMix64(state);
                    const j: usize = @intCast(state % (i + 1));
                    std.mem.swap(u32, &order[i], &order[j]);
                }
            },
        }
    }

    inline fn mixTrace(self: *SimGpu, tag: u64, val: u64) void {
        var h = self.trace_hash;
        h ^= tag;
        h *%= 0x100000001b3;
        h ^= val;
        h *%= 0x100000001b3;
        self.trace_hash = h;
    }

    inline fn mixTraceBytes(self: *SimGpu, bytes: []const u8) void {
        var h = self.trace_hash;
        for (bytes) |b| {
            h ^= b;
            h *%= 0x100000001b3;
        }
        self.trace_hash = h;
    }
};

inline fn splitMix64(x: u64) u64 {
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}
