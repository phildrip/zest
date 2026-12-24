//! Pure-Zig, zero-ROCm, zero-HIP, zero-libc bare-metal AMD `/dev/kfd` userspace
//! compute runtime for Zest Layer 0.
//!
//! Talks directly to the Linux kernel `amdkfd` and `amdgpu` DRM render node via
//! raw syscalls (`std.os.linux`), with no C headers, no dynamic libraries, and
//! no glibc `malloc` dependency.
//!
//! Capabilities:
//! - Sysfs KFD topology discovery (`/sys/class/kfd/kfd/topology/nodes/*`).
//! - Hardware AQL compute queue setup (`ACQUIRE_VM`, `RUNTIME_ENABLE`,
//!   `CREATE_QUEUE`, MMIO doorbell `mmap`) and PASID-safe teardown order.
//! - Zero-copy GTT buffers (CPU+GPU identical VA) and `USERPTR` registration
//!   for existing page-aligned cached host RAM (true zero-copy cached UMA).
//! - Bounds-checked ELF64 `.hsaco` `PT_LOAD` loader and AMDGPU Code Object
//!   `.kd` kernel descriptor parser (pre-parsed into a flat cache-friendly table).
//! - Multi-packet AQL ring batching with optional `AQL_HEADER_BARRIER`, two-phase
//!   release-ordered header publish, single-doorbell commit, and timeout-guarded
//!   atomic `amd_signal_t` completion polling.
//!
//! Thread-safety & AMD KFD PASID rules:
//! - `KfdDevice` is single-threaded / externally synchronized; callers must not
//!   race `enqueue`, `ringDoorbell`, `allocSignal`, `freeBuffer`, or `deinit`.
//! - On `amdgpu`/`gfx90c`, calling `munmap()` while the process PASID owns an
//!   active compute queue fires `mmu_notifier_invalidate_range_start`, causing
//!   CWSR wave preemption and UTCL2 invalidations. `KfdDevice` pre-allocates its
//!   internal ring, kernarg slab, signal slab, and 64-entry tracking table at
//!   `init()`, avoiding `munmap()` during normal active GPU work, and tears down
//!   strictly in order: destroy queue -> unmap doorbell -> unmap/free GPU BOs
//!   -> close fds -> free host tracking metadata. Note that growing `tracked`
//!   beyond 64 entries or calling `loadHsaco()` with an `munmap`-backed allocator
//!   (like `page_allocator`/`SafeAllocator`) may trigger `munmap()` if done while
//!   waves are active; load `.hsaco` modules before heavy GPU dispatch or pass an
//!   arena/non-`munmap`ing allocator.
//! - `waitRingSpace()` observes CP MEC's `read_dispatch_id`, which advances at
//!   packet launch rather than wave retirement. For overlapping *non-barrier*
//!   dispatches exceeding `ring_capacity` (1024), callers must wait on a signal
//!   or insert a barrier before reusing slots so active waves do not read
//!   overwritten kernarg slots.

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const assert = std.debug.assert;
const schedule = @import("schedule.zest");

// --- Linux ioctl encoding helpers matching <asm-generic/ioctl.h> ---

const ioc_write: u32 = 1;
const ioc_read: u32 = 2;
const amdkfd_ioctl_base: u32 = 'K';

/// Encodes a Linux `_IOC(dir, type, nr, size)` request number at comptime.
fn kfdIoc(dir: u32, nr: u32, comptime Args: type) u32 {
    const size: u32 = @sizeOf(Args);
    return (dir << 30) | (size << 16) | (amdkfd_ioctl_base << 8) | nr;
}

// --- Exact LP64 Linux <linux/kfd_ioctl.h> ABI structs ---

/// `struct kfd_ioctl_acquire_vm_args` binding a DRM render node VM to KFD.
pub const KfdAcquireVmArgs = extern struct {
    drm_fd: u32,
    gpu_id: u32,
};

/// `struct kfd_ioctl_runtime_enable_args` enabling userspace AQL runtime state.
pub const KfdRuntimeEnableArgs = extern struct {
    r_debug: u64 = 0,
    mode_mask: u32 = 0,
    capabilities_mask: u32 = 0,
};

/// `struct kfd_ioctl_alloc_memory_of_gpu_args` for VRAM, GTT, and USERPTR BOs.
///
/// For `USERPTR`, `mmap_offset` is overloaded by the kernel to carry the host
/// virtual address matching `va_addr`.
pub const KfdAllocMemoryArgs = extern struct {
    va_addr: u64,
    size: u64,
    handle: u64 = 0,
    mmap_offset: u64 = 0,
    gpu_id: u32,
    flags: u32,
};

/// `struct kfd_ioctl_free_memory_of_gpu_args` releasing a KFD BO handle.
pub const KfdFreeMemoryArgs = extern struct {
    handle: u64,
};

/// `struct kfd_ioctl_map_memory_to_gpu_args` mapping a BO into GPU page tables.
pub const KfdMapMemoryArgs = extern struct {
    handle: u64,
    device_ids_array_ptr: u64,
    n_devices: u32,
    n_success: u32 = 0,
};

/// `struct kfd_ioctl_unmap_memory_from_gpu_args` removing GPU page table entries.
pub const KfdUnmapMemoryArgs = extern struct {
    handle: u64,
    device_ids_array_ptr: u64,
    n_devices: u32,
    n_success: u32 = 0,
};

/// `struct kfd_ioctl_create_queue_args` registering an AQL compute ring with MEC.
pub const KfdCreateQueueArgs = extern struct {
    ring_base_address: u64,
    write_pointer_address: u64,
    read_pointer_address: u64,
    doorbell_offset: u64 = 0,
    ring_size: u32,
    gpu_id: u32,
    queue_type: u32,
    queue_percentage: u32,
    queue_priority: u32,
    queue_id: u32 = 0,
    eop_buffer_address: u64,
    eop_buffer_size: u64,
    ctx_save_restore_address: u64,
    ctx_save_restore_size: u32,
    ctl_stack_size: u32,
    sdma_engine_id: u32 = 0,
    metadata_ring_size: u32 = 0,
};

/// `struct kfd_ioctl_destroy_queue_args` halting and removing a hardware queue.
pub const KfdDestroyQueueArgs = extern struct {
    queue_id: u32,
    pad: u32 = 0,
};

/// AMDKFD ioctl request numbers verified against `/usr/include/linux/kfd_ioctl.h`.
pub const Ioctl = struct {
    pub const create_queue: u32 = kfdIoc(ioc_read | ioc_write, 0x02, KfdCreateQueueArgs);
    pub const destroy_queue: u32 = kfdIoc(ioc_read | ioc_write, 0x03, KfdDestroyQueueArgs);
    pub const acquire_vm: u32 = kfdIoc(ioc_write, 0x15, KfdAcquireVmArgs);
    pub const alloc_memory_of_gpu: u32 = kfdIoc(ioc_read | ioc_write, 0x16, KfdAllocMemoryArgs);
    pub const free_memory_of_gpu: u32 = kfdIoc(ioc_write, 0x17, KfdFreeMemoryArgs);
    pub const map_memory_to_gpu: u32 = kfdIoc(ioc_read | ioc_write, 0x18, KfdMapMemoryArgs);
    pub const unmap_memory_from_gpu: u32 = kfdIoc(ioc_read | ioc_write, 0x19, KfdUnmapMemoryArgs);
    pub const runtime_enable: u32 = kfdIoc(ioc_read | ioc_write, 0x25, KfdRuntimeEnableArgs);
};

/// `KFD_IOC_ALLOC_MEM_FLAGS_*` bit definitions from `<linux/kfd_ioctl.h>`.
pub const MemFlags = struct {
    pub const vram: u32 = 1 << 0;
    pub const gtt: u32 = 1 << 1;
    pub const userptr: u32 = 1 << 2;
    pub const writable: u32 = 1 << 31;
    pub const executable: u32 = 1 << 30;
    pub const public: u32 = 1 << 29;
    pub const no_substitute: u32 = 1 << 28;
    pub const coherent: u32 = 1 << 26;
    pub const uncached: u32 = 1 << 25;

    pub const default_gtt: u32 = writable | executable | no_substitute | gtt | public;
    pub const control_gtt: u32 = writable | executable | no_substitute | gtt | coherent | uncached | public;
    pub const default_vram: u32 = writable | executable | no_substitute | vram;
    pub const default_userptr: u32 = writable | executable | no_substitute | userptr | coherent;
    /// GPU L1/L2-cached (`MTYPE_NC`) `USERPTR` for read-only weights or buffers synchronized
    /// via explicit AQL `.system` acquire/release fences (eliminates per-line coherent bypass).
    pub const noncoherent_userptr: u32 = writable | no_substitute | userptr;
};

/// HSA `hsa_kernel_dispatch_packet_t` (64 bytes, 64-byte aligned in AQL ring).
pub const AqlDispatchPacket = extern struct {
    header: u16,
    setup: u16,
    workgroup_size_x: u16,
    workgroup_size_y: u16,
    workgroup_size_z: u16,
    reserved0: u16 = 0,
    grid_size_x: u32,
    grid_size_y: u32,
    grid_size_z: u32,
    private_segment_size: u32,
    group_segment_size: u32,
    kernel_object: u64,
    kernarg_address: u64,
    reserved2: u64 = 0,
    completion_signal: u64,
};

/// AMD HSA `amd_signal_t` (64 bytes, one cache line per completion signal).
///
/// For queue completion signals, `kind = amd_signal_kind_user (1)` and `value`
/// is initialized to `1`; CP MEC atomically decrements `value` to `0` upon
/// packet completion after applying the packet's release memory fence.
pub const AmdSignal = extern struct {
    kind: i64 = 0,
    value: i64 = 0,
    event_mailbox_ptr: u64 = 0,
    event_id: u32 = 0,
    reserved1: u32 = 0,
    start_ts: u64 = 0,
    end_ts: u64 = 0,
    queue_ptr: u64 = 0,
    reserved3: [2]u32 = .{ 0, 0 },
};

pub const amd_signal_kind_invalid: i64 = -1;
pub const amd_signal_kind_user: i64 = 1;

/// `KFD_IOC_QUEUE_TYPE_COMPUTE_AQL`.
const kfd_queue_type_compute_aql: u32 = 2;

/// HSA AQL packet memory fence scope (HSA Platform System Architecture spec 2.11).
///
/// - `.none` (`0`): no cache acquire/release fence.
/// - `.agent` (`1`): GPU-agent coherent (L1 <-> L2 visibility within the GPU,
///   avoiding unnecessary system-memory flush/invalidate on intra-GPU chains).
/// - `.system` (`2`): system-wide coherent (GPU <-> CPU host memory visibility).
pub const FenceScope = enum(u2) {
    none = 0,
    agent = 1,
    system = 2,
};

/// Builds a 16-bit HSA `KERNEL_DISPATCH` AQL packet header for the given barrier flag
/// and acquire/release fence scopes (`bits[7:0]=type(2)`, `bit[8]=barrier`,
/// `bits[10:9]=acquire`, `bits[12:11]=release`).
pub inline fn aqlKernelHeader(barrier: bool, acquire: FenceScope, release: FenceScope) u16 {
    return 2 |
        (@as(u16, @intFromBool(barrier)) << 8) |
        (@as(u16, @backingInt(acquire)) << 9) |
        (@as(u16, @backingInt(release)) << 11);
}

/// AQL packet header constants (HSA Platform System Architecture spec 2.11):
/// `type = 2 (KERNEL_DISPATCH)`, `acquire = 2 (SYSTEM)`, `release = 2 (SYSTEM)`.
pub const aql_header_invalid: u16 = 1;
pub const aql_header_barrier: u16 = aqlKernelHeader(true, .system, .system); // 5378
pub const aql_header_no_barrier: u16 = aqlKernelHeader(false, .system, .system); // 5122

/// Ring, kernarg slab, and signal slab geometry matching `kfd_gpu.mojo`.
pub const ring_capacity: usize = 1024;
const ring_mask: u64 = ring_capacity - 1;
const ring_byte_size: usize = ring_capacity * @sizeOf(AqlDispatchPacket); // 64 KiB
const kernarg_slot_bytes: usize = 512;
const kernarg_slab_bytes: usize = ring_capacity * kernarg_slot_bytes; // 512 KiB
const signal_slot_bytes: usize = 64;
const signal_slab_bytes: usize = ring_capacity * signal_slot_bytes; // 64 KiB
const doorbell_page_size: usize = 0x2000;
const doorbell_align_mask: u64 = ~@as(u64, doorbell_page_size - 1);
const page_size: usize = 4096;
const default_timeout_ns: u64 = 5_000_000_000;
const max_map_retries: u32 = 1024;
const max_wait_spins: u32 = 500_000;
const clock_fallback_max_iters: u64 = 50_000_000;

comptime {
    assert(@sizeOf(KfdAcquireVmArgs) == 8);
    assert(@sizeOf(KfdRuntimeEnableArgs) == 16);
    assert(@sizeOf(KfdAllocMemoryArgs) == 40);
    assert(@sizeOf(KfdFreeMemoryArgs) == 8);
    assert(@sizeOf(KfdMapMemoryArgs) == 24);
    assert(@sizeOf(KfdUnmapMemoryArgs) == 24);
    assert(@sizeOf(KfdCreateQueueArgs) == 96);
    assert(@sizeOf(KfdDestroyQueueArgs) == 8);
    assert(@sizeOf(AqlDispatchPacket) == 64);
    assert(@sizeOf(AmdSignal) == 64);
    assert(@offsetOf(AmdSignal, "value") == 8);
    assert(@offsetOf(AmdSignal, "queue_ptr") == 48);
    assert(@offsetOf(AqlDispatchPacket, "completion_signal") == 56);

    assert(Ioctl.create_queue == 0xC0604B02);
    assert(Ioctl.destroy_queue == 0xC0084B03);
    assert(Ioctl.acquire_vm == 0x40084B15);
    assert(Ioctl.alloc_memory_of_gpu == 0xC0284B16);
    assert(Ioctl.free_memory_of_gpu == 0x40084B17);
    assert(Ioctl.map_memory_to_gpu == 0xC0184B18);
    assert(Ioctl.unmap_memory_from_gpu == 0xC0184B19);
    assert(Ioctl.runtime_enable == 0xC0104B25);

    assert(aql_header_barrier == 5378);
    assert(aql_header_no_barrier == 5122);
    assert(std.math.isPowerOfTwo(ring_capacity));
}

/// Errors returned by the pure-Zig KFD compute runtime.
pub const KfdError = error{
    UnsupportedPlatform,
    DeviceOpenFailed,
    TopologyNotFound,
    InvalidTopology,
    AcquireVmFailed,
    RuntimeEnableFailed,
    AllocMemoryFailed,
    MmapFailed,
    MapMemoryFailed,
    CreateQueueFailed,
    DoorbellMmapFailed,
    InvalidSize,
    UnalignedBuffer,
    InvalidHsaco,
    KernelNotFound,
    InvalidKernel,
    UnsupportedPrivateSegment,
    InvalidDispatchDims,
    InvalidKernargSize,
    KernargTooLarge,
    SignalPoolExhausted,
    GpuTimeout,
    OutOfMemory,
};

/// Backing memory ownership class for a `KfdBuffer`.
pub const BufferKind = enum(u8) {
    gtt,
    vram,
    userptr,
};

/// Owned GPU-mapped buffer handle allocated via GTT/VRAM or registered via `USERPTR`.
///
/// For `userptr` buffers, the caller owns the underlying host memory and must
/// release this `KfdBuffer` via `dev.freeBuffer(&buf)` before unmapping or
/// freeing the host pages.
pub const KfdBuffer = struct {
    /// 64-bit virtual address visible to the GPU (identical to CPU VA for GTT/USERPTR).
    va_addr: u64 = 0,
    /// Aligned buffer size in bytes mapped into the GPU page table.
    byte_size: usize = 0,
    /// Kernel KFD buffer object handle.
    handle: u64 = 0,
    /// CPU virtual address (`0` for non-CPU-mapped VRAM buffers).
    cpu_addr: u64 = 0,
    /// True when backed by caller-owned cached host RAM registered via `USERPTR`.
    is_userptr: bool = false,
    /// Memory backing kind used to select safe teardown behavior.
    kind: BufferKind = .gtt,

    /// Returns the CPU-accessible byte slice backing this buffer.
    ///
    /// Panics if the buffer is not CPU-mapped (e.g. internal VRAM or freed handle).
    pub inline fn hostSlice(self: *const KfdBuffer) []u8 {
        assert(self.cpu_addr != 0 and self.byte_size > 0);
        const ptr: [*]u8 = @ptrFromInt(@as(usize, @intCast(self.cpu_addr)));
        return ptr[0..self.byte_size];
    }
};

/// Tracked allocation slot kept in a flat pre-allocated table inside `KfdDevice`
/// so `deinit()` can unmap/free everything safely and `freeBuffer()` rejects
/// stale, copied, or cross-device handles without double-`munmap`.
const TrackedBuffer = struct {
    va_addr: u64 = 0,
    byte_size: usize = 0,
    handle: u64 = 0,
    kind: BufferKind = .gtt,
    active: bool = false,
};

/// Hardware metadata parsed from `/sys/class/kfd/kfd/topology/nodes/<id>/properties`.
pub const TopologyInfo = struct {
    node_id: u32 = 0,
    gpu_id: u32 = 0,
    gfx_target_version: u32 = 0,
    simd_count: u32 = 0,
    cu_per_simd_array: u32 = 0,
    simd_per_cu: u32 = 0,
    array_count: u32 = 0,
    simd_arrays_per_engine: u32 = 0,
    max_waves_per_simd: u32 = 0,
    lds_size_in_kb: u32 = 0,
    wave_front_size: u32 = 0,
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    drm_render_minor: u32 = 128,
    cwsr_size: u32 = 0,
    ctl_stack_size: u32 = 0,
    max_engine_clk_fcompute: u32 = 0,

    /// Computes total compute units (`simd_count / simd_per_cu` when available,
    /// falling back to `array_count * cu_per_simd_array`).
    pub fn cuCount(self: TopologyInfo) u32 {
        if (self.simd_per_cu > 0 and self.simd_count > 0) {
            return self.simd_count / self.simd_per_cu;
        }
        return self.array_count * self.cu_per_simd_array;
    }

    /// Formats `gfx_target_version` (e.g. `90012`) into `"gfx90c"` inside `out`.
    pub fn gfxTargetName(self: TopologyInfo, out: *[16]u8) []const u8 {
        const major = self.gfx_target_version / 10000;
        const minor = (self.gfx_target_version / 100) % 100;
        const step = self.gfx_target_version % 100;
        return std.fmt.bufPrint(out, "gfx{d}{d}{x}", .{ major, minor, step }) catch "gfx???";
    }

    /// Converts parsed KFD sysfs topology properties into portable `schedule.DeviceCaps`.
    pub fn deviceCaps(self: TopologyInfo) schedule.DeviceCaps {
        const lds_bytes: u32 = if (self.lds_size_in_kb > 0) self.lds_size_in_kb *| 1024 else 64 * 1024;
        const wave: u32 = if (self.wave_front_size > 0) self.wave_front_size else 64;
        const cus: u32 = self.cuCount();
        // Vega/GCN/CDNA expose 256 VGPRs/SIMD (wave64); RDNA exposes 1024 VGPRs/SIMD (wave32).
        const vgprs_per_simd: u32 = if (wave == 32) 1024 else 256;
        const computed_regs: u32 = if (self.simd_per_cu > 0 and wave > 0)
            self.simd_per_cu *| vgprs_per_simd *| wave
        else
            65536;
        const regs_per_cu: u32 = @max(computed_regs, 65536);
        const gfx_ver = self.gfx_target_version;
        const gfx_major = gfx_ver / 10000;
        const is_cdna = gfx_ver == 90008 or gfx_ver == 90010 or
            (gfx_ver >= 90400 and gfx_ver < 90500);
        const is_rdna34 = gfx_major == 11 or gfx_major == 12;
        const matrix_unit: schedule.MatrixUnitKind = if (is_cdna)
            .amd_mfma_m16n16k16_f16
        else if (is_rdna34)
            .amd_wmma_m16n16k16_f16
        else
            .none;
        const is_known_apu = gfx_ver == 0 or
            gfx_ver == 90002 or
            gfx_ver == 90009 or
            gfx_ver == 90012 or
            gfx_ver == 100303 or
            gfx_ver == 100305 or
            gfx_ver == 110003 or
            (gfx_ver >= 110500 and gfx_ver < 110600);
        const is_discrete = !is_known_apu and (is_cdna or cus >= 16);
        return .{
            .backend = .kfd,
            .arch_id = gfx_ver,
            .subgroup_size = wave,
            .cu_count = if (cus > 0) cus else 1,
            .max_shared_mem_per_wg = lds_bytes,
            .max_threads_per_wg = 1024,
            .regs_per_cu = regs_per_cu,
            .l2_cache_bytes = 1024 * 1024,
            .matrix_unit = matrix_unit,
            .memory_topology = if (is_discrete) .discrete_pcie else .unified_shared_bus,
            .memory_domain_id = if (is_discrete) 1 else 0,
        };
    }
};

/// Resolved AMDGPU kernel descriptor metadata from an ELF64 `.hsaco` object.
pub const HsacoKernel = struct {
    /// GPU virtual address of the 64-byte `.kd` kernel descriptor (passed as `kernel_object`).
    kd_va_addr: u64,
    /// Byte offset of `.kd` from the start of the mapped `.hsaco` GTT image.
    kd_offset: usize,
    /// Fixed LDS (group segment) allocation size in bytes.
    group_segment_size: u32,
    /// Fixed scratch (private segment) size per work-item in bytes.
    private_segment_size: u32,
    /// Declared kernarg segment size in bytes from the `.kd` descriptor (ABI v4+).
    kernarg_size: u32,
    /// Signed byte offset from `.kd` to the first executable instruction.
    entry_byte_offset: i64,
};

/// Compact flat symbol entry stored inside `HsacoModule`.
pub const KernelEntry = struct {
    name_offset: u32,
    name_len: u32,
    kernel: HsacoKernel,
};

/// Validated `PT_LOAD` segment descriptor extracted from an ELF64 `.hsaco`.
pub const PtLoadSegment = struct {
    p_offset: usize,
    p_vaddr: usize,
    p_filesz: usize,
    p_memsz: usize,
    p_flags: u32,
};

/// Pure parsed ELF64 `.hsaco` metadata produced before allocating GPU memory.
pub const ParsedHsaco = struct {
    segments: []PtLoadSegment,
    kernels: []KernelEntry,
    name_slab: []u8,
    map_size: usize,

    /// Frees all host arrays owned by this parsed representation.
    pub fn deinit(self: *ParsedHsaco, allocator: std.mem.Allocator) void {
        allocator.free(self.segments);
        allocator.free(self.kernels);
        allocator.free(self.name_slab);
        self.* = undefined;
    }
};

/// Loaded ELF64 `.hsaco` code object mapped into executable GPU GTT memory.
///
/// All `*.kd` kernel descriptors are validated and pre-parsed at `loadHsaco()`
/// time into flat arrays (`kernels` + `name_slab`), so the caller's `elf_bytes`
/// buffer does not need to stay alive and `getKernel()` never re-parses ELF headers.
pub const HsacoModule = struct {
    gpu_buf: KfdBuffer = .{},
    kernels: []KernelEntry = &.{},
    name_slab: []u8 = &.{},
    allocator: std.mem.Allocator = undefined,
    has_metadata: bool = false,

    /// Looks up a pre-parsed kernel by bare name (e.g. `"saxpy"`, without `".kd"`).
    pub fn getKernel(self: *const HsacoModule, kernel_name: []const u8) KfdError!HsacoKernel {
        for (self.kernels) |entry| {
            const name = self.name_slab[entry.name_offset .. entry.name_offset + entry.name_len];
            if (std.mem.eql(u8, name, kernel_name)) return entry.kernel;
        }
        return error.KernelNotFound;
    }

    /// Releases the module's GPU GTT mapping and host kernel-metadata arrays.
    /// Safe to call even after `dev.deinit()`.
    pub fn deinit(self: *HsacoModule, dev: *KfdDevice) void {
        if (self.gpu_buf.handle != 0) {
            dev.freeBuffer(&self.gpu_buf);
        }
        if (self.has_metadata) {
            self.allocator.free(self.kernels);
            self.allocator.free(self.name_slab);
            self.kernels = &.{};
            self.name_slab = &.{};
            self.has_metadata = false;
        }
    }
};

/// Completion signal handle pointing into the device's pre-allocated `AmdSignal` slab.
pub const KfdSignal = struct {
    /// Signal slot index within `KfdDevice.signal_buf` (`0..ring_capacity - 1`).
    slot: u32,
    /// CPU-mapped pointer to the 64-byte aligned `AmdSignal`.
    cpu_ptr: *align(64) AmdSignal,
    /// GPU virtual address written to `AqlDispatchPacket.completion_signal`.
    va_addr: u64,
};

/// Pure-Zig bare-metal AMD `/dev/kfd` compute device owning one hardware AQL queue.
///
/// Single-threaded / externally synchronized: do not invoke mutating methods
/// concurrently from multiple host threads without external locking.
pub const KfdDevice = struct {
    allocator: std.mem.Allocator,
    kfd_fd: linux.fd_t = -1,
    drm_fd: linux.fd_t = -1,
    topology: TopologyInfo = .{},
    queue_id: u32 = 0,
    /// True once `AMDKFD_IOC_CREATE_QUEUE` succeeds (`queue_id` may validly be `0`).
    has_queue: bool = false,
    doorbell_mmap_addr: usize = 0,
    doorbell_reg_addr: usize = 0,

    // Pre-allocated internal queue buffers kept live for the entire PASID lifetime.
    ring_buf: KfdBuffer = .{},
    gart_buf: KfdBuffer = .{},
    cwsr_buf: KfdBuffer = .{},
    eop_buf: KfdBuffer = .{},
    kernarg_buf: KfdBuffer = .{},
    signal_buf: KfdBuffer = .{},

    /// Monotonically increasing AQL packet sequence number (`wptr` written to GART).
    packet_idx: u64 = 0,
    /// Circular allocator cursor for `signal_buf` slots.
    signal_cursor: u32 = 0,
    /// Set whenever `enqueue` publishes packets that have not yet rung the doorbell.
    pending_doorbell: bool = false,
    /// Total hardware MMIO doorbell writes issued (useful for verifying batching).
    doorbell_count: u64 = 0,
    /// Flat pre-allocated table of caller-visible GTT/VRAM/USERPTR allocations.
    tracked: std.ArrayList(TrackedBuffer) = .empty,

    /// Opens `/dev/kfd` and the discovered DRM render node, binds the VM, enables
    /// runtime state, initializes the AQL queue control block, and maps the doorbell.
    pub fn init(allocator: std.mem.Allocator) KfdError!KfdDevice {
        if (builtin.target.os.tag != .linux) return error.UnsupportedPlatform;

        var self: KfdDevice = .{ .allocator = allocator };
        // Pre-reserve tracking slots before activating the KFD PASID so normal
        // workloads never allocate or munmap host pages while a queue is live.
        self.tracked = std.ArrayList(TrackedBuffer).initCapacity(allocator, 64) catch {
            return error.OutOfMemory;
        };
        errdefer self.tracked.deinit(allocator);

        self.topology = try discoverGpuTopology();
        if (self.topology.gpu_id == 0 or self.topology.cwsr_size == 0 or self.topology.ctl_stack_size == 0) {
            return error.InvalidTopology;
        }

        const kfd_rc = linux.open("/dev/kfd", .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(kfd_rc) != .SUCCESS) return error.DeviceOpenFailed;
        self.kfd_fd = @intCast(kfd_rc);
        errdefer {
            _ = linux.close(self.kfd_fd);
            self.kfd_fd = -1;
        }

        var drm_path_buf: [64]u8 = undefined;
        const drm_path = std.fmt.bufPrintSentinel(
            &drm_path_buf,
            "/dev/dri/renderD{d}",
            .{self.topology.drm_render_minor},
            0,
        ) catch return error.InvalidTopology;
        const drm_rc = linux.open(drm_path.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(drm_rc) != .SUCCESS) return error.DeviceOpenFailed;
        self.drm_fd = @intCast(drm_rc);
        errdefer {
            _ = linux.close(self.drm_fd);
            self.drm_fd = -1;
        }

        // 1. Bind DRM render node VM to this KFD process.
        var acq: KfdAcquireVmArgs = .{
            .drm_fd = @intCast(self.drm_fd),
            .gpu_id = self.topology.gpu_id,
        };
        if (ioctlRetry(self.kfd_fd, Ioctl.acquire_vm, @intFromPtr(&acq)) != .SUCCESS) {
            return error.AcquireVmFailed;
        }

        // 2. Enable userspace runtime state on KFD.
        var rt: KfdRuntimeEnableArgs = .{};
        if (ioctlRetry(self.kfd_fd, Ioctl.runtime_enable, @intFromPtr(&rt)) != .SUCCESS) {
            return error.RuntimeEnableFailed;
        }

        // 3. Allocate queue control, ring, CWSR, and EOP buffers.
        const cwsr_total = std.math.add(
            usize,
            std.math.add(usize, self.topology.cwsr_size, self.topology.ctl_stack_size) catch {
                return error.InvalidTopology;
            },
            8192,
        ) catch return error.InvalidTopology;
        const cwsr_alloc_size = try alignUp4096(cwsr_total);

        self.ring_buf = try self.allocGpuBufferRaw(ring_byte_size, MemFlags.control_gtt, true, .gtt);
        errdefer self.freeGpuBufferRaw(&self.ring_buf);

        self.gart_buf = try self.allocGpuBufferRaw(page_size, MemFlags.control_gtt, true, .gtt);
        errdefer self.freeGpuBufferRaw(&self.gart_buf);

        self.cwsr_buf = try self.allocGpuBufferRaw(cwsr_alloc_size, MemFlags.default_vram, false, .vram);
        errdefer self.freeGpuBufferRaw(&self.cwsr_buf);

        self.eop_buf = try self.allocGpuBufferRaw(page_size, MemFlags.default_vram, false, .vram);
        errdefer self.freeGpuBufferRaw(&self.eop_buf);

        self.kernarg_buf = try self.allocGpuBufferRaw(kernarg_slab_bytes, MemFlags.control_gtt, true, .gtt);
        errdefer self.freeGpuBufferRaw(&self.kernarg_buf);

        self.signal_buf = try self.allocGpuBufferRaw(signal_slab_bytes, MemFlags.control_gtt, true, .gtt);
        errdefer self.freeGpuBufferRaw(&self.signal_buf);

        @memset(self.ring_buf.hostSlice(), 0);
        @memset(self.gart_buf.hostSlice(), 0);
        @memset(self.kernarg_buf.hostSlice(), 0);
        @memset(self.signal_buf.hostSlice(), 0);

        // Initialize embedded queue doorbell signal at `gart_buf + 512`.
        const gart_cpu: usize = @intCast(self.gart_buf.cpu_addr);
        const sig_cpu: usize = gart_cpu + 512;
        const sig_va: u64 = self.gart_buf.va_addr + 512;
        const q_sig: *align(64) AmdSignal = @ptrFromInt(sig_cpu);
        q_sig.* = .{
            .kind = amd_signal_kind_invalid,
            .value = 0,
            .queue_ptr = self.gart_buf.va_addr,
        };

        // Populate `amd_queue_t` control fields matching gfx90c MEC expectations.
        const max_cu_id: u32 = if (self.topology.cuCount() > 0) self.topology.cuCount() - 1 else 7;
        const max_wave_id: u32 = if (self.topology.max_waves_per_simd > 0 and self.topology.simd_per_cu > 0)
            self.topology.max_waves_per_simd * self.topology.simd_per_cu - 1
        else
            39;
        writeU32At(gart_cpu + 0, kfd_queue_type_compute_aql);
        writeU32At(gart_cpu + 4, 1); // features
        writeU64At(gart_cpu + 8, self.ring_buf.va_addr);
        writeU64At(gart_cpu + 16, sig_va);
        writeU32At(gart_cpu + 24, @intCast(ring_capacity));
        writeU32At(gart_cpu + 72, max_cu_id);
        writeU32At(gart_cpu + 76, max_wave_id);
        writeU32At(gart_cpu + 136, 128);
        writeU32At(gart_cpu + 180, 10);

        flushCacheRange(self.ring_buf.cpu_addr, self.ring_buf.byte_size);
        flushCacheRange(self.gart_buf.cpu_addr, self.gart_buf.byte_size);
        flushCacheRange(self.kernarg_buf.cpu_addr, self.kernarg_buf.byte_size);
        flushCacheRange(self.signal_buf.cpu_addr, self.signal_buf.byte_size);

        // 4. Create the hardware AQL compute queue in KFD.
        var create_args: KfdCreateQueueArgs = .{
            .ring_base_address = self.ring_buf.va_addr,
            .write_pointer_address = self.gart_buf.va_addr + 56,
            .read_pointer_address = self.gart_buf.va_addr + 128,
            .ring_size = @intCast(ring_byte_size),
            .gpu_id = self.topology.gpu_id,
            .queue_type = kfd_queue_type_compute_aql,
            .queue_percentage = 100,
            .queue_priority = 7,
            .eop_buffer_address = self.eop_buf.va_addr,
            .eop_buffer_size = self.eop_buf.byte_size,
            .ctx_save_restore_address = self.cwsr_buf.va_addr,
            .ctx_save_restore_size = self.topology.cwsr_size,
            .ctl_stack_size = self.topology.ctl_stack_size,
        };
        if (ioctlRetry(self.kfd_fd, Ioctl.create_queue, @intFromPtr(&create_args)) != .SUCCESS) {
            return error.CreateQueueFailed;
        }
        self.queue_id = create_args.queue_id;
        self.has_queue = true;
        errdefer self.destroyQueueAndDoorbell();

        // 5. Map the hardware MMIO doorbell aperture (8 KiB aligned on gfx90c).
        const doorbell_offset = create_args.doorbell_offset;
        const doorbell_base = doorbell_offset & doorbell_align_mask;
        const delta = doorbell_offset - doorbell_base;
        if (delta > doorbell_page_size - @sizeOf(u64) or (delta & (@sizeOf(u64) - 1)) != 0) {
            return error.DoorbellMmapFailed;
        }
        // KFD encodes mmap cookies in `u64` (bit 63 may be set); preserve all bits.
        const mmap_off: linux.off_t = @bitCast(doorbell_base);

        const db_rc = linux.mmap(
            null,
            doorbell_page_size,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .SHARED },
            self.kfd_fd,
            mmap_off,
        );
        if (linux.errno(db_rc) != .SUCCESS or db_rc == 0) return error.DoorbellMmapFailed;
        self.doorbell_mmap_addr = db_rc;
        self.doorbell_reg_addr = db_rc + @as(usize, @intCast(delta));

        q_sig.value = @intCast(self.doorbell_reg_addr);
        clflush(sig_cpu);
        sfence();

        return self;
    }

    /// Idempotently destroys the AQL queue, unmaps the doorbell page, unmaps and
    /// frees all tracked user/module and internal GPU allocations in PASID-safe
    /// order, closes file descriptors, and finally frees host tracking metadata.
    pub fn deinit(self: *KfdDevice) void {
        if (builtin.target.os.tag != .linux) return;

        // 1-2. Halt hardware queue and release MMIO doorbell first.
        self.destroyQueueAndDoorbell();

        // 3. Release any user/module allocations still live (reverse order).
        var i = self.tracked.items.len;
        while (i > 0) {
            i -= 1;
            const entry = self.tracked.items[i];
            if (!entry.active) continue;
            var tmp: KfdBuffer = .{
                .va_addr = entry.va_addr,
                .byte_size = entry.byte_size,
                .handle = entry.handle,
                .cpu_addr = if (entry.kind == .vram) 0 else entry.va_addr,
                .is_userptr = entry.kind == .userptr,
                .kind = entry.kind,
            };
            self.freeGpuBufferRaw(&tmp);
            self.tracked.items[i].active = false;
        }

        // 4. Release internal queue control buffers in reverse allocation order.
        self.freeGpuBufferRaw(&self.signal_buf);
        self.freeGpuBufferRaw(&self.kernarg_buf);
        self.freeGpuBufferRaw(&self.eop_buf);
        self.freeGpuBufferRaw(&self.cwsr_buf);
        self.freeGpuBufferRaw(&self.gart_buf);
        self.freeGpuBufferRaw(&self.ring_buf);

        // 5. Close device descriptors while no KFD queue or mapping remains.
        if (self.kfd_fd >= 0) {
            _ = linux.close(self.kfd_fd);
            self.kfd_fd = -1;
        }
        if (self.drm_fd >= 0) {
            _ = linux.close(self.drm_fd);
            self.drm_fd = -1;
        }

        // 6. Only after the PASID is fully torn down may host metadata munmap.
        self.tracked.deinit(self.allocator);
        self.tracked = .empty;
    }

    /// Allocates GPU GTT memory mapped at identical CPU and GPU virtual addresses.
    pub fn allocGtt(self: *KfdDevice, byte_size: usize) KfdError!KfdBuffer {
        if (byte_size == 0) return error.InvalidSize;
        const aligned = try alignUp4096(byte_size);
        const buf = try self.allocGpuBufferRaw(aligned, MemFlags.default_gtt, true, .gtt);
        errdefer {
            var tmp = buf;
            self.freeGpuBufferRaw(&tmp);
        }
        try self.trackBuffer(buf);
        return buf;
    }

    /// Registers an existing page-aligned slice of cached host RAM directly with
    /// the GPU via `KFD_IOC_ALLOC_MEM_FLAGS_USERPTR` (zero-copy cached UMA).
    ///
    /// Both pointer address and byte length must be non-zero multiples of 4096.
    /// The caller retains ownership of `host_slice` and must call `freeBuffer`
    /// before freeing or unmapping those pages.
    pub fn registerUserPtr(self: *KfdDevice, host_slice: []u8) KfdError!KfdBuffer {
        return self.registerUserPtrWithFlags(host_slice, MemFlags.default_userptr);
    }

    /// Registers an existing page-aligned slice of cached host RAM as GPU-cached
    /// non-coherent `USERPTR` (`MTYPE_NC`, omitting `KFD_IOC_ALLOC_MEM_FLAGS_COHERENT`).
    ///
    /// Why: On AMD `gfx90c` APUs, `COHERENT` forces `MTYPE_UC` / cache-bypass snoop traffic
    /// on GPU reads, throttling weight/activation streaming to ~30 GB/s. Non-coherent
    /// `USERPTR` enables full GPU L1/L2 caching (`40+ GB/s`) for read-only model weights and
    /// activation slabs whose host boundaries use explicit AQL `.system` acquire/release fences.
    pub fn registerUserPtrNonCoherent(self: *KfdDevice, host_slice: []u8) KfdError!KfdBuffer {
        return self.registerUserPtrWithFlags(host_slice, MemFlags.noncoherent_userptr);
    }

    fn registerUserPtrWithFlags(self: *KfdDevice, host_slice: []u8, flags: u32) KfdError!KfdBuffer {
        if (host_slice.len == 0) return error.InvalidSize;
        const addr = @intFromPtr(host_slice.ptr);
        if ((addr & (page_size - 1)) != 0 or (host_slice.len & (page_size - 1)) != 0) {
            return error.UnalignedBuffer;
        }

        const va_addr: u64 = @intCast(addr);
        var alloc_args: KfdAllocMemoryArgs = .{
            .va_addr = va_addr,
            .size = @intCast(host_slice.len),
            .mmap_offset = va_addr,
            .gpu_id = self.topology.gpu_id,
            .flags = flags,
        };
        if (ioctlRetry(self.kfd_fd, Ioctl.alloc_memory_of_gpu, @intFromPtr(&alloc_args)) != .SUCCESS) {
            return error.AllocMemoryFailed;
        }
        const handle = alloc_args.handle;
        errdefer {
            var free_args: KfdFreeMemoryArgs = .{ .handle = handle };
            _ = ioctlRetry(self.kfd_fd, Ioctl.free_memory_of_gpu, @intFromPtr(&free_args));
        }

        try self.mapMemoryToGpu(handle);
        errdefer self.unmapMemoryFromGpu(handle);

        const buf: KfdBuffer = .{
            .va_addr = va_addr,
            .byte_size = host_slice.len,
            .handle = handle,
            .cpu_addr = va_addr,
            .is_userptr = true,
            .kind = .userptr,
        };
        try self.trackBuffer(buf);
        return buf;
    }

    /// Unmaps `buf` from the GPU, unmaps CPU pages only for KFD-owned BOs
    /// (never for `USERPTR`), frees the KFD handle, and clears `buf`.
    ///
    /// Safe no-op on already-freed, copied, foreign-device, or post-`deinit` handles.
    pub fn freeBuffer(self: *KfdDevice, buf: *KfdBuffer) void {
        if (buf.handle == 0 or !self.untrackHandle(buf.handle)) {
            buf.* = .{};
            return;
        }
        self.freeGpuBufferRaw(buf);
    }

    /// Parses and validates an ELF64 `.hsaco` image, maps all `PT_LOAD` segments
    /// into executable GPU GTT memory, flushes CPU cache lines, and exposes the
    /// pre-parsed `*.kd` kernel descriptors without retaining `elf_bytes`.
    pub fn loadHsaco(self: *KfdDevice, elf_bytes: []const u8) KfdError!HsacoModule {
        var parsed = try parseHsaco(self.allocator, elf_bytes);
        errdefer parsed.deinit(self.allocator);

        var gpu_buf = try self.allocGtt(parsed.map_size);
        errdefer self.freeBuffer(&gpu_buf);

        const dst = gpu_buf.hostSlice();
        @memset(dst, 0);
        for (parsed.segments) |seg| {
            if (seg.p_filesz == 0) continue;
            @memcpy(dst[seg.p_vaddr .. seg.p_vaddr + seg.p_filesz], elf_bytes[seg.p_offset .. seg.p_offset + seg.p_filesz]);
        }

        // Flush code and `.kd` descriptors before the GPU instruction cache fetches them.
        flushCacheRange(gpu_buf.cpu_addr, gpu_buf.byte_size);

        // Relocate each pre-parsed kernel descriptor offset into the mapped GPU VA.
        for (parsed.kernels) |*entry| {
            entry.kernel.kd_va_addr = gpu_buf.va_addr + @as(u64, @intCast(entry.kernel.kd_offset));
        }

        // Only `segments` is temporary; ownership of `kernels` and `name_slab` moves to `HsacoModule`.
        self.allocator.free(parsed.segments);

        return .{
            .gpu_buf = gpu_buf,
            .kernels = parsed.kernels,
            .name_slab = parsed.name_slab,
            .allocator = self.allocator,
            .has_metadata = true,
        };
    }

    /// Allocates and initializes a fresh 64-byte aligned `AmdSignal` slot initialized
    /// to `kind = AMD_SIGNAL_KIND_USER (1)` and `value = 1` for completion polling.
    ///
    /// Returns `error.SignalPoolExhausted` rather than overwriting a slot whose
    /// value is still `> 0` (meaning an earlier signal has not yet completed).
    pub fn allocSignal(self: *KfdDevice) KfdError!KfdSignal {
        const slot: u32 = self.signal_cursor & @as(u32, @intCast(ring_mask));
        const off: usize = @as(usize, slot) * signal_slot_bytes;
        const cpu_addr: usize = @as(usize, @intCast(self.signal_buf.cpu_addr)) + off;
        const sig_ptr: *align(64) AmdSignal = @ptrFromInt(cpu_addr);

        if (@atomicLoad(i64, &sig_ptr.value, .acquire) > 0) {
            return error.SignalPoolExhausted;
        }
        self.signal_cursor +%= 1;

        sig_ptr.* = .{
            .kind = amd_signal_kind_user,
            .value = 1,
        };
        sfence();
        clflush(cpu_addr);
        sfence();

        return .{
            .slot = slot,
            .cpu_ptr = sig_ptr,
            .va_addr = self.signal_buf.va_addr + @as(u64, off),
        };
    }

    /// Resets an unsubmitted signal slot back to `value = 0` so it can be reused.
    ///
    /// Callers must only invoke this when the signal was never committed to the
    /// hardware queue (e.g., `doorbell_count` has not advanced since allocation).
    pub fn releaseSignal(self: *KfdDevice, sig: KfdSignal) void {
        _ = self;
        @atomicStore(i64, &sig.cpu_ptr.value, 0, .release);
        sfence();
        clflush(@intFromPtr(sig.cpu_ptr));
        sfence();
    }

    /// Rolls back packets enqueued since `(saved_packet_idx, saved_doorbell_count,
    /// saved_pending)` if and only if no doorbell was rung in between.
    ///
    /// Invalidates each unpublished slot header back to `aql_header_invalid` so
    /// subsequent batches never observe stale packet bodies. Returns `false`
    /// without mutating ring state if hardware already received any doorbell
    /// write (for example, from `waitRingSpace()` or `submitAndWait()`).
    pub fn discardPendingBatch(
        self: *KfdDevice,
        saved_packet_idx: u64,
        saved_doorbell_count: u64,
        saved_pending: bool,
    ) bool {
        if (self.doorbell_count != saved_doorbell_count) return false;
        const count = self.packet_idx -% saved_packet_idx;
        if (count > ring_capacity) return false;

        var p = saved_packet_idx;
        while (p != self.packet_idx) : (p +%= 1) {
            const slot: usize = @intCast(p & ring_mask);
            const ring_slot_addr: usize = @as(usize, @intCast(self.ring_buf.cpu_addr)) + slot * @sizeOf(AqlDispatchPacket);
            const header_ptr: *u16 = @ptrFromInt(ring_slot_addr);
            @atomicStore(u16, header_ptr, aql_header_invalid, .release);
            clflush(ring_slot_addr);
        }
        if (count > 0) sfence();
        self.packet_idx = saved_packet_idx;
        self.pending_doorbell = saved_pending;
        return true;
    }

    /// Writes an `AqlDispatchPacket` into the AQL ring without ringing the doorbell,
    /// using `.system` acquire and release fence scopes (full CPU <-> GPU coherence).
    ///
    /// Note: per the HSA AQL specification, `grid_xyz` is in total work-items
    /// (threads), NOT workgroup count.
    pub fn enqueue(
        self: *KfdDevice,
        kernel: HsacoKernel,
        grid_xyz: [3]u32,
        workgroup_xyz: [3]u32,
        kernargs_bytes: []const u8,
        barrier: bool,
        signal: ?KfdSignal,
    ) KfdError!void {
        return self.enqueueScoped(kernel, grid_xyz, workgroup_xyz, kernargs_bytes, barrier, .system, .system, signal);
    }

    /// Writes an `AqlDispatchPacket` into the AQL ring with explicit HSA acquire/release
    /// `FenceScope` bits (`none`, `agent`, or `system`).
    ///
    /// Why: Chained intra-GPU compute graphs only need `.system` acquire on the first
    /// dispatch reading host-written inputs and `.system` release on the final dispatch
    /// producing host-read outputs (or completion signals); intermediate dispatches stay
    /// GPU-L2 resident via `.agent` scopes without flushing/invalidating system memory.
    pub fn enqueueScoped(
        self: *KfdDevice,
        kernel: HsacoKernel,
        grid_xyz: [3]u32,
        workgroup_xyz: [3]u32,
        kernargs_bytes: []const u8,
        barrier: bool,
        acquire_scope: FenceScope,
        release_scope: FenceScope,
        signal: ?KfdSignal,
    ) KfdError!void {
        try validateDispatchArgs(kernel, grid_xyz, workgroup_xyz, kernargs_bytes);

        // Wait if the ring is full so we never overwrite an in-flight AQL packet.
        try self.waitRingSpace();

        const slot: usize = @intCast(self.packet_idx & ring_mask);
        const ka_off = slot * kernarg_slot_bytes;
        const ka_cpu_addr: usize = @as(usize, @intCast(self.kernarg_buf.cpu_addr)) + ka_off;
        const ka_va_addr: u64 = self.kernarg_buf.va_addr + @as(u64, ka_off);

        if (kernargs_bytes.len > 0) {
            const ka_dst: [*]u8 = @ptrFromInt(ka_cpu_addr);
            @memcpy(ka_dst[0..kernargs_bytes.len], kernargs_bytes);
            if (kernargs_bytes.len <= 64) {
                sfence();
                clflush(ka_cpu_addr);
            } else {
                flushCacheRange(ka_cpu_addr, kernargs_bytes.len);
            }
        }

        const dims: u16 = if (grid_xyz[2] > 1 or workgroup_xyz[2] > 1)
            3
        else if (grid_xyz[1] > 1 or workgroup_xyz[1] > 1)
            2
        else
            1;

        const pkt_header = aqlKernelHeader(barrier, acquire_scope, release_scope);
        const ring_slot_addr: usize = @as(usize, @intCast(self.ring_buf.cpu_addr)) + slot * @sizeOf(AqlDispatchPacket);
        const pkt_ptr: *align(64) AqlDispatchPacket = @ptrFromInt(ring_slot_addr);

        // Two-phase AQL publish: write body with header=INVALID first, sfence,
        // then publish the valid header with release ordering so CP MEC never
        // observes a half-written packet.
        pkt_ptr.* = .{
            .header = aql_header_invalid,
            .setup = dims,
            .workgroup_size_x = @intCast(workgroup_xyz[0]),
            .workgroup_size_y = @intCast(workgroup_xyz[1]),
            .workgroup_size_z = @intCast(workgroup_xyz[2]),
            .grid_size_x = grid_xyz[0],
            .grid_size_y = grid_xyz[1],
            .grid_size_z = grid_xyz[2],
            .private_segment_size = kernel.private_segment_size,
            .group_segment_size = kernel.group_segment_size,
            .kernel_object = kernel.kd_va_addr,
            .kernarg_address = if (kernargs_bytes.len > 0) ka_va_addr else 0,
            .completion_signal = if (signal) |s| s.va_addr else 0,
        };
        sfence();
        const header_ptr: *u16 = @ptrFromInt(ring_slot_addr);
        @atomicStore(u16, header_ptr, pkt_header, .release);
        sfence();
        clflush(ring_slot_addr);

        self.packet_idx +%= 1;
        self.pending_doorbell = true;
    }

    /// Flushes `wptr` in the GART control block and rings the hardware MMIO doorbell
    /// once for all packets enqueued since the previous ring.
    pub fn ringDoorbell(self: *KfdDevice) void {
        if (!self.pending_doorbell) return;

        const wptr_addr: usize = @as(usize, @intCast(self.gart_buf.cpu_addr)) + 56;
        const wptr_ptr: *u64 = @ptrFromInt(wptr_addr);
        @atomicStore(u64, wptr_ptr, self.packet_idx, .release);
        sfence();
        clflush(wptr_addr);
        sfence();

        const doorbell_ptr: *u64 = @ptrFromInt(self.doorbell_reg_addr);
        @atomicStore(u64, doorbell_ptr, self.packet_idx -% 1, .release);
        sfence();

        self.pending_doorbell = false;
        self.doorbell_count +%= 1;
    }

    /// Validates dispatch arguments, allocates a completion signal, enqueues one
    /// packet, rings the doorbell, and returns the signal handle for waiting.
    pub fn dispatch(
        self: *KfdDevice,
        kernel: HsacoKernel,
        grid_xyz: [3]u32,
        workgroup_xyz: [3]u32,
        kernargs_bytes: []const u8,
        barrier: bool,
    ) KfdError!KfdSignal {
        try validateDispatchArgs(kernel, grid_xyz, workgroup_xyz, kernargs_bytes);
        const sig = try self.allocSignal();
        errdefer self.releaseSignal(sig);
        try self.enqueue(kernel, grid_xyz, workgroup_xyz, kernargs_bytes, barrier, sig);
        self.ringDoorbell();
        return sig;
    }

    /// Rings the doorbell if any enqueued packets are pending, then polls `signal`
    /// with atomic acquire loads and a monotonic timeout guard (default 5 seconds).
    pub fn submitAndWait(self: *KfdDevice, signal: KfdSignal) KfdError!void {
        return self.submitAndWaitTimeout(signal, default_timeout_ns);
    }

    /// Rings any pending doorbell and waits for `signal.value <= 0` up to `timeout_ns`.
    pub fn submitAndWaitTimeout(self: *KfdDevice, signal: KfdSignal, timeout_ns: u64) KfdError!void {
        self.ringDoorbell();

        const val_ptr: *i64 = &signal.cpu_ptr.value;
        // Fast path: succeed immediately even when `timeout_ns == 0` if already complete.
        if (@atomicLoad(i64, val_ptr, .acquire) <= 0) return;
        if (timeout_ns == 0) return error.GpuTimeout;

        const start_opt = monotonicNowNs();
        var spins: u32 = 0;
        var flush_ctr: u8 = 0;
        var fallback_iters: u64 = 0;

        while (true) {
            if (@atomicLoad(i64, val_ptr, .acquire) <= 0) return;

            std.atomic.spinLoopHint();
            spins = @min(spins +| 1, max_wait_spins);
            flush_ctr +%= 1;
            if (flush_ctr == 0) {
                clflush(@intFromPtr(val_ptr));
                sfence();
                if (timedOut(start_opt, timeout_ns, &fallback_iters, 256)) {
                    return error.GpuTimeout;
                }
            }
            if (spins >= max_wait_spins) {
                sleepUs(5);
                if (timedOut(start_opt, timeout_ns, &fallback_iters, 1024)) {
                    return error.GpuTimeout;
                }
            }
        }
    }

    /// Convenience helper: dispatches one kernel and blocks until completion.
    pub fn dispatchSync(
        self: *KfdDevice,
        kernel: HsacoKernel,
        grid_xyz: [3]u32,
        workgroup_xyz: [3]u32,
        kernargs_bytes: []const u8,
        barrier: bool,
    ) KfdError!void {
        const sig = try self.dispatch(kernel, grid_xyz, workgroup_xyz, kernargs_bytes, barrier);
        try self.submitAndWait(sig);
    }

    /// Returns the discovered hardware topology metadata for scheduling and diagnostics.
    pub fn deviceCaps(self: *const KfdDevice) schedule.DeviceCaps {
        return self.topology.deviceCaps();
    }

    /// Blocks until the AQL ring has at least one free slot below `ring_capacity`.
    ///
    /// Uses modular subtraction `packet_idx -% rptr` to stay wraparound-safe and
    /// rings any pending doorbell mid-wait so CP MEC can drain queued packets.
    fn waitRingSpace(self: *KfdDevice) KfdError!void {
        const rptr_addr: usize = @as(usize, @intCast(self.gart_buf.cpu_addr)) + 128;
        const rptr_ptr: *u64 = @ptrFromInt(rptr_addr);
        var start_opt: ?u64 = null;
        var spins: u32 = 0;
        var flush_ctr: u8 = 0;
        var fallback_iters: u64 = 0;

        while (true) {
            const rptr = @atomicLoad(u64, rptr_ptr, .acquire);
            if ((self.packet_idx -% rptr) < ring_capacity) return;

            self.ringDoorbell();
            if (start_opt == null and spins == 0) start_opt = monotonicNowNs();
            std.atomic.spinLoopHint();
            spins = @min(spins +| 1, max_wait_spins);
            flush_ctr +%= 1;
            if (flush_ctr == 0) {
                clflush(rptr_addr);
                sfence();
                if (timedOut(start_opt, default_timeout_ns, &fallback_iters, 256)) {
                    return error.GpuTimeout;
                }
            }
            if (spins >= max_wait_spins) {
                sleepUs(5);
                if (timedOut(start_opt, default_timeout_ns, &fallback_iters, 1024)) {
                    return error.GpuTimeout;
                }
            }
        }
    }

    fn destroyQueueAndDoorbell(self: *KfdDevice) void {
        if (self.kfd_fd >= 0 and self.has_queue) {
            var destroy_args: KfdDestroyQueueArgs = .{ .queue_id = self.queue_id };
            _ = ioctlRetry(self.kfd_fd, Ioctl.destroy_queue, @intFromPtr(&destroy_args));
            self.queue_id = 0;
            self.has_queue = false;
        }
        if (self.doorbell_mmap_addr != 0) {
            const ptr: [*]const u8 = @ptrFromInt(self.doorbell_mmap_addr);
            _ = linux.munmap(ptr, doorbell_page_size);
            self.doorbell_mmap_addr = 0;
            self.doorbell_reg_addr = 0;
        }
    }

    /// Reserves an anonymous `PROT_NONE` VA range first, binds the KFD BO to it,
    /// and optionally overlays the DRM BO with `MAP_SHARED | MAP_FIXED` so CPU
    /// and GPU share the exact same 64-bit virtual address.
    fn allocGpuBufferRaw(
        self: *KfdDevice,
        aligned_size: usize,
        flags: u32,
        cpu_access: bool,
        kind: BufferKind,
    ) KfdError!KfdBuffer {
        const va_rc = linux.mmap(
            null,
            aligned_size,
            .{},
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        if (linux.errno(va_rc) != .SUCCESS or va_rc == 0) return error.MmapFailed;
        const va_addr: u64 = @intCast(va_rc);
        errdefer {
            const ptr: [*]const u8 = @ptrFromInt(va_rc);
            _ = linux.munmap(ptr, aligned_size);
        }

        var alloc_args: KfdAllocMemoryArgs = .{
            .va_addr = va_addr,
            .size = @intCast(aligned_size),
            .gpu_id = self.topology.gpu_id,
            .flags = flags,
        };
        if (ioctlRetry(self.kfd_fd, Ioctl.alloc_memory_of_gpu, @intFromPtr(&alloc_args)) != .SUCCESS) {
            return error.AllocMemoryFailed;
        }
        const handle = alloc_args.handle;
        errdefer {
            var free_args: KfdFreeMemoryArgs = .{ .handle = handle };
            _ = ioctlRetry(self.kfd_fd, Ioctl.free_memory_of_gpu, @intFromPtr(&free_args));
        }

        var cpu_addr: u64 = 0;
        if (cpu_access) {
            // Preserve all 64 bits of DRM's opaque page-aligned mmap offset token.
            const mmap_off: linux.off_t = @bitCast(alloc_args.mmap_offset);
            const hint: [*]u8 = @ptrFromInt(va_rc);
            const cpu_rc = linux.mmap(
                hint,
                aligned_size,
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .SHARED, .FIXED = true },
                self.drm_fd,
                mmap_off,
            );
            if (linux.errno(cpu_rc) != .SUCCESS or cpu_rc != va_rc) {
                return error.MmapFailed;
            }
            cpu_addr = @intCast(cpu_rc);
        }

        try self.mapMemoryToGpu(handle);

        return .{
            .va_addr = va_addr,
            .byte_size = aligned_size,
            .handle = handle,
            .cpu_addr = cpu_addr,
            .is_userptr = false,
            .kind = kind,
        };
    }

    /// Maps `handle` onto `self.topology.gpu_id`, retrying boundedly on `.INTR`/`.AGAIN`
    /// while preserving `n_success` per the `<linux/kfd_ioctl.h>` contract.
    fn mapMemoryToGpu(self: *KfdDevice, handle: u64) KfdError!void {
        var dev_ids = [1]u32{self.topology.gpu_id};
        var map_args: KfdMapMemoryArgs = .{
            .handle = handle,
            .device_ids_array_ptr = @intFromPtr(&dev_ids),
            .n_devices = 1,
            .n_success = 0,
        };
        var retries: u32 = 0;
        while (retries < max_map_retries) : (retries += 1) {
            const rc = linux.ioctl(self.kfd_fd, Ioctl.map_memory_to_gpu, @intFromPtr(&map_args));
            const err = linux.errno(rc);
            if (err == .INTR or err == .AGAIN) {
                if (map_args.n_success >= 1) return;
                continue;
            }
            if (err != .SUCCESS or map_args.n_success != 1) return error.MapMemoryFailed;
            return;
        }
        return error.MapMemoryFailed;
    }

    fn unmapMemoryFromGpu(self: *KfdDevice, handle: u64) void {
        if (self.kfd_fd < 0 or handle == 0) return;
        var dev_ids = [1]u32{self.topology.gpu_id};
        var unmap_args: KfdUnmapMemoryArgs = .{
            .handle = handle,
            .device_ids_array_ptr = @intFromPtr(&dev_ids),
            .n_devices = 1,
            .n_success = 0,
        };
        _ = ioctlRetry(self.kfd_fd, Ioctl.unmap_memory_from_gpu, @intFromPtr(&unmap_args));
    }

    /// Unmaps and frees a KFD BO handle; never calls `munmap` on `.userptr` buffers
    /// because those pages remain owned by the caller.
    fn freeGpuBufferRaw(self: *KfdDevice, buf: *KfdBuffer) void {
        if (buf.handle == 0) {
            buf.* = .{};
            return;
        }
        self.unmapMemoryFromGpu(buf.handle);
        if (buf.kind != .userptr and buf.va_addr != 0 and buf.byte_size > 0) {
            const ptr: [*]const u8 = @ptrFromInt(@as(usize, @intCast(buf.va_addr)));
            _ = linux.munmap(ptr, buf.byte_size);
        }
        if (self.kfd_fd >= 0) {
            var free_args: KfdFreeMemoryArgs = .{ .handle = buf.handle };
            _ = ioctlRetry(self.kfd_fd, Ioctl.free_memory_of_gpu, @intFromPtr(&free_args));
        }
        buf.* = .{};
    }

    fn trackBuffer(self: *KfdDevice, buf: KfdBuffer) KfdError!void {
        for (self.tracked.items) |*slot| {
            if (!slot.active) {
                slot.* = .{
                    .va_addr = buf.va_addr,
                    .byte_size = buf.byte_size,
                    .handle = buf.handle,
                    .kind = buf.kind,
                    .active = true,
                };
                return;
            }
        }
        self.tracked.append(self.allocator, .{
            .va_addr = buf.va_addr,
            .byte_size = buf.byte_size,
            .handle = buf.handle,
            .kind = buf.kind,
            .active = true,
        }) catch return error.OutOfMemory;
    }

    /// Deactivates `handle` if tracked and returns `true`; returns `false` if the
    /// handle is stale, copied, foreign, or already torn down by `deinit()`.
    fn untrackHandle(self: *KfdDevice, handle: u64) bool {
        for (self.tracked.items) |*slot| {
            if (slot.active and slot.handle == handle) {
                slot.active = false;
                return true;
            }
        }
        return false;
    }
};

// --- Dispatch & ELF64 `.hsaco` validation helpers ---

/// Validates kernel descriptor, dispatch geometry, and kernarg span before
/// allocating a signal slot or waiting for ring space.
pub fn validateDispatchArgs(
    kernel: HsacoKernel,
    grid_xyz: [3]u32,
    workgroup_xyz: [3]u32,
    kernargs_bytes: []const u8,
) KfdError!void {
    if (kernel.kd_va_addr == 0 or (kernel.kd_va_addr & 63) != 0) return error.InvalidKernel;
    if (kernel.private_segment_size > 0) return error.UnsupportedPrivateSegment;
    if (grid_xyz[0] == 0 or grid_xyz[1] == 0 or grid_xyz[2] == 0) return error.InvalidDispatchDims;
    if (workgroup_xyz[0] == 0 or workgroup_xyz[1] == 0 or workgroup_xyz[2] == 0) return error.InvalidDispatchDims;
    if (workgroup_xyz[0] > std.math.maxInt(u16) or
        workgroup_xyz[1] > std.math.maxInt(u16) or
        workgroup_xyz[2] > std.math.maxInt(u16))
    {
        return error.InvalidDispatchDims;
    }
    const wg_threads: u64 = @as(u64, workgroup_xyz[0]) * @as(u64, workgroup_xyz[1]) * @as(u64, workgroup_xyz[2]);
    if (wg_threads == 0 or wg_threads > 1024) return error.InvalidDispatchDims;
    if (kernargs_bytes.len > kernarg_slot_bytes) return error.KernargTooLarge;
    if (kernargs_bytes.len < kernel.kernarg_size) return error.InvalidKernargSize;
}

/// Validated ELF64 header metadata returned by `validateHsacoHeader`.
pub const HsacoHeader = struct {
    e_phoff: usize,
    e_phentsize: usize,
    e_phnum: usize,
    e_shoff: usize,
    e_shentsize: usize,
    e_shnum: usize,
};

/// Validates an ELF64 little-endian `ET_DYN` `EM_AMDGPU` header and table bounds.
pub fn validateHsacoHeader(elf_bytes: []const u8) KfdError!HsacoHeader {
    if (elf_bytes.len < 64) return error.InvalidHsaco;
    if (elf_bytes[0] != 0x7F or elf_bytes[1] != 'E' or elf_bytes[2] != 'L' or elf_bytes[3] != 'F') {
        return error.InvalidHsaco;
    }
    // ELFCLASS64 (2), ELFDATA2LSB (1), EV_CURRENT (1).
    if (elf_bytes[4] != 2 or elf_bytes[5] != 1 or elf_bytes[6] != 1) return error.InvalidHsaco;

    const e_type = readLe(u16, elf_bytes, 16);
    const e_machine = readLe(u16, elf_bytes, 18);
    if (e_type != 3 or e_machine != 224) return error.InvalidHsaco; // ET_DYN, EM_AMDGPU

    const e_phoff = std.math.cast(usize, readLe(u64, elf_bytes, 32)) orelse return error.InvalidHsaco;
    const e_shoff = std.math.cast(usize, readLe(u64, elf_bytes, 40)) orelse return error.InvalidHsaco;
    const e_phentsize: usize = readLe(u16, elf_bytes, 54);
    const e_phnum: usize = readLe(u16, elf_bytes, 56);
    const e_shentsize: usize = readLe(u16, elf_bytes, 58);
    const e_shnum: usize = readLe(u16, elf_bytes, 60);

    if (e_phnum == 0 or e_phentsize < 56 or e_phoff < 64) return error.InvalidHsaco;
    const ph_bytes = std.math.mul(usize, e_phnum, e_phentsize) catch return error.InvalidHsaco;
    const ph_end = std.math.add(usize, e_phoff, ph_bytes) catch return error.InvalidHsaco;
    if (ph_end > elf_bytes.len) return error.InvalidHsaco;

    if (e_shnum > 0) {
        if (e_shentsize < 64 or e_shoff < 64) return error.InvalidHsaco;
        const sh_bytes = std.math.mul(usize, e_shnum, e_shentsize) catch return error.InvalidHsaco;
        const sh_end = std.math.add(usize, e_shoff, sh_bytes) catch return error.InvalidHsaco;
        if (sh_end > elf_bytes.len) return error.InvalidHsaco;
    }

    return .{
        .e_phoff = e_phoff,
        .e_phentsize = e_phentsize,
        .e_phnum = e_phnum,
        .e_shoff = e_shoff,
        .e_shentsize = e_shentsize,
        .e_shnum = e_shnum,
    };
}

/// Pure, GPU-free ELF64 `.hsaco` validator and `.kd` descriptor parser.
///
/// Enforces non-overlapping `PT_LOAD` segments, `SHT_STRTAB` string tables,
/// in-bounds non-special section indices, `STT_OBJECT` `.kd` descriptors inside
/// initialized `PT_LOAD` data, and 4-byte-aligned code entry targets inside
/// initialized executable (`PF_X`) `PT_LOAD` segments.
pub fn parseHsaco(allocator: std.mem.Allocator, elf_bytes: []const u8) KfdError!ParsedHsaco {
    const hdr = try validateHsacoHeader(elf_bytes);

    var segments: std.ArrayList(PtLoadSegment) = .empty;
    errdefer segments.deinit(allocator);

    var max_vaddr_end: usize = 0;
    var p_idx: usize = 0;
    while (p_idx < hdr.e_phnum) : (p_idx += 1) {
        const ph_off = hdr.e_phoff + p_idx * hdr.e_phentsize;
        if (readLe(u32, elf_bytes, ph_off) != 1) continue; // PT_LOAD

        const p_flags = readLe(u32, elf_bytes, ph_off + 4);
        const p_offset = std.math.cast(usize, readLe(u64, elf_bytes, ph_off + 8)) orelse return error.InvalidHsaco;
        const p_vaddr = std.math.cast(usize, readLe(u64, elf_bytes, ph_off + 16)) orelse return error.InvalidHsaco;
        const p_filesz = std.math.cast(usize, readLe(u64, elf_bytes, ph_off + 32)) orelse return error.InvalidHsaco;
        const p_memsz = std.math.cast(usize, readLe(u64, elf_bytes, ph_off + 40)) orelse return error.InvalidHsaco;

        if (p_filesz > p_memsz) return error.InvalidHsaco;
        const file_end = std.math.add(usize, p_offset, p_filesz) catch return error.InvalidHsaco;
        if (file_end > elf_bytes.len) return error.InvalidHsaco;
        const seg_end = std.math.add(usize, p_vaddr, p_memsz) catch return error.InvalidHsaco;

        // Reject overlapping PT_LOAD virtual address ranges so later segments cannot clobber earlier code/descriptors.
        for (segments.items) |prev| {
            const prev_end = prev.p_vaddr + prev.p_memsz;
            if (p_vaddr < prev_end and prev.p_vaddr < seg_end) return error.InvalidHsaco;
        }
        segments.append(allocator, .{
            .p_offset = p_offset,
            .p_vaddr = p_vaddr,
            .p_filesz = p_filesz,
            .p_memsz = p_memsz,
            .p_flags = p_flags,
        }) catch return error.OutOfMemory;
        if (seg_end > max_vaddr_end) max_vaddr_end = seg_end;
    }
    if (max_vaddr_end == 0) return error.InvalidHsaco;
    const map_size = try alignUp4096(@max(max_vaddr_end, 16 * 1024));

    var entries: std.ArrayList(KernelEntry) = .empty;
    errdefer entries.deinit(allocator);
    var names: std.ArrayList(u8) = .empty;
    errdefer names.deinit(allocator);

    var s_idx: usize = 0;
    while (s_idx < hdr.e_shnum) : (s_idx += 1) {
        const sh_off = hdr.e_shoff + s_idx * hdr.e_shentsize;
        const sh_type = readLe(u32, elf_bytes, sh_off + 4);
        if (sh_type != 2 and sh_type != 11) continue; // SHT_SYMTAB / SHT_DYNSYM

        const sym_off = std.math.cast(usize, readLe(u64, elf_bytes, sh_off + 24)) orelse return error.InvalidHsaco;
        const sym_size = std.math.cast(usize, readLe(u64, elf_bytes, sh_off + 32)) orelse return error.InvalidHsaco;
        const str_sh_idx: usize = @intCast(readLe(u32, elf_bytes, sh_off + 40));
        const raw_entsize = std.math.cast(usize, readLe(u64, elf_bytes, sh_off + 56)) orelse return error.InvalidHsaco;
        const sym_entsize: usize = if (raw_entsize == 0) 24 else raw_entsize;
        if (sym_entsize < 24) return error.InvalidHsaco;

        const sym_end = std.math.add(usize, sym_off, sym_size) catch return error.InvalidHsaco;
        if (sym_end > elf_bytes.len) return error.InvalidHsaco;
        if (str_sh_idx == 0 or str_sh_idx >= hdr.e_shnum) return error.InvalidHsaco;

        const str_sh_off = hdr.e_shoff + str_sh_idx * hdr.e_shentsize;
        if (readLe(u32, elf_bytes, str_sh_off + 4) != 3) return error.InvalidHsaco; // SHT_STRTAB
        const str_off = std.math.cast(usize, readLe(u64, elf_bytes, str_sh_off + 24)) orelse return error.InvalidHsaco;
        const str_size = std.math.cast(usize, readLe(u64, elf_bytes, str_sh_off + 32)) orelse return error.InvalidHsaco;
        const str_end = std.math.add(usize, str_off, str_size) catch return error.InvalidHsaco;
        if (str_end > elf_bytes.len) return error.InvalidHsaco;
        const strtab = elf_bytes[str_off..str_end];

        const num_syms = sym_size / sym_entsize;
        var i: usize = 0;
        while (i < num_syms) : (i += 1) {
            const entry_off = sym_off + i * sym_entsize;
            const st_name: usize = readLe(u32, elf_bytes, entry_off + 0);
            const st_info: u8 = elf_bytes[entry_off + 4];
            const st_shndx: u16 = readLe(u16, elf_bytes, entry_off + 6);
            const st_value_u64 = readLe(u64, elf_bytes, entry_off + 8);
            const st_size = readLe(u64, elf_bytes, entry_off + 16);

            // Skip undefined entries; only inspect named `*.kd` entries.
            if (st_shndx == 0 or st_name == 0 or st_name >= strtab.len) continue;
            const nul_rel = std.mem.indexOfScalar(u8, strtab[st_name..], 0) orelse return error.InvalidHsaco;
            const full_name = strtab[st_name .. st_name + nul_rel];
            if (!std.mem.endsWith(u8, full_name, ".kd")) continue;
            const bare_name = full_name[0 .. full_name.len - 3];
            if (bare_name.len == 0) return error.InvalidHsaco;

            // Reject SHN_LORESERVE..0xFFFF (SHN_ABS, SHN_COMMON, SHN_XINDEX) and out-of-range section indices.
            if (st_shndx >= 0xFF00 or st_shndx >= hdr.e_shnum) return error.InvalidHsaco;
            // Require STT_OBJECT (1) and a full 64-byte descriptor when st_size is populated.
            if ((st_info & 0x0F) != 1) return error.InvalidHsaco;
            if (st_size != 0 and st_size < 64) return error.InvalidHsaco;

            // Deduplicate symbols present in both `.symtab` and `.dynsym`.
            var dup = false;
            for (entries.items) |existing| {
                const ex_name = names.items[existing.name_offset .. existing.name_offset + existing.name_len];
                if (std.mem.eql(u8, ex_name, bare_name)) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            const kd_off = std.math.cast(usize, st_value_u64) orelse return error.InvalidHsaco;
            if ((kd_off & 63) != 0) return error.InvalidHsaco;
            const kd_file_off = findInitializedFileOffset(segments.items, kd_off, 64, false) orelse {
                return error.InvalidHsaco;
            };

            const group_seg = readLe(u32, elf_bytes, kd_file_off + 0);
            const priv_seg = readLe(u32, elf_bytes, kd_file_off + 4);
            const kernarg_sz = readLe(u32, elf_bytes, kd_file_off + 8);
            const code_off = readLe(i64, elf_bytes, kd_file_off + 16);

            // Verify the signed code-entry offset lands on a 4-byte-aligned instruction inside an executable PT_LOAD segment.
            const target_i128: i128 = @as(i128, @intCast(kd_off)) + @as(i128, code_off);
            if (target_i128 < 0 or target_i128 > std.math.maxInt(usize)) return error.InvalidHsaco;
            const target_va: usize = @intCast(target_i128);
            if ((target_va & 3) != 0) return error.InvalidHsaco;
            if (findInitializedFileOffset(segments.items, target_va, 4, true) == null) {
                return error.InvalidHsaco;
            }

            const name_offset = std.math.cast(u32, names.items.len) orelse return error.OutOfMemory;
            const name_len = std.math.cast(u32, bare_name.len) orelse return error.OutOfMemory;
            names.appendSlice(allocator, bare_name) catch return error.OutOfMemory;
            entries.append(allocator, .{
                .name_offset = name_offset,
                .name_len = name_len,
                .kernel = .{
                    .kd_va_addr = 0,
                    .kd_offset = kd_off,
                    .group_segment_size = group_seg,
                    .private_segment_size = priv_seg,
                    .kernarg_size = kernarg_sz,
                    .entry_byte_offset = code_off,
                },
            }) catch return error.OutOfMemory;
        }
    }

    const owned_segments = segments.toOwnedSlice(allocator) catch return error.OutOfMemory;
    errdefer allocator.free(owned_segments);
    const owned_kernels = entries.toOwnedSlice(allocator) catch return error.OutOfMemory;
    errdefer allocator.free(owned_kernels);
    const owned_names = names.toOwnedSlice(allocator) catch return error.OutOfMemory;

    return .{
        .segments = owned_segments,
        .kernels = owned_kernels,
        .name_slab = owned_names,
        .map_size = map_size,
    };
}

/// Locates `[va, va + len)` strictly inside the initialized (`p_filesz`) portion
/// of a `PT_LOAD` segment, optionally requiring `PF_X` (`1`).
fn findInitializedFileOffset(
    segments: []const PtLoadSegment,
    va: usize,
    len: usize,
    require_exec: bool,
) ?usize {
    const end = std.math.add(usize, va, len) catch return null;
    for (segments) |seg| {
        if (require_exec and (seg.p_flags & 1) == 0) continue;
        const init_end = std.math.add(usize, seg.p_vaddr, seg.p_filesz) catch continue;
        if (va >= seg.p_vaddr and end <= init_end) {
            return seg.p_offset + (va - seg.p_vaddr);
        }
    }
    return null;
}

// --- Sysfs KFD topology discovery & parsing ---

/// Parses `key value` lines from a KFD topology node's `properties` file.
pub fn parseTopologyProperties(text: []const u8, topo: *TopologyInfo) void {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        const sp = std.mem.indexOfAny(u8, line, " \t") orelse continue;
        const key = line[0..sp];
        const val_str = std.mem.trim(u8, line[sp + 1 ..], " \t");
        const val = std.fmt.parseInt(u32, val_str, 10) catch continue;

        if (std.mem.eql(u8, key, "gfx_target_version")) {
            topo.gfx_target_version = val;
        } else if (std.mem.eql(u8, key, "simd_count")) {
            topo.simd_count = val;
        } else if (std.mem.eql(u8, key, "cu_per_simd_array")) {
            topo.cu_per_simd_array = val;
        } else if (std.mem.eql(u8, key, "simd_per_cu")) {
            topo.simd_per_cu = val;
        } else if (std.mem.eql(u8, key, "array_count")) {
            topo.array_count = val;
        } else if (std.mem.eql(u8, key, "simd_arrays_per_engine")) {
            topo.simd_arrays_per_engine = val;
        } else if (std.mem.eql(u8, key, "max_waves_per_simd")) {
            topo.max_waves_per_simd = val;
        } else if (std.mem.eql(u8, key, "lds_size_in_kb")) {
            topo.lds_size_in_kb = val;
        } else if (std.mem.eql(u8, key, "wave_front_size")) {
            topo.wave_front_size = val;
        } else if (std.mem.eql(u8, key, "vendor_id")) {
            topo.vendor_id = val;
        } else if (std.mem.eql(u8, key, "device_id")) {
            topo.device_id = val;
        } else if (std.mem.eql(u8, key, "drm_render_minor")) {
            topo.drm_render_minor = val;
        } else if (std.mem.eql(u8, key, "cwsr_size")) {
            topo.cwsr_size = val;
        } else if (std.mem.eql(u8, key, "ctl_stack_size")) {
            topo.ctl_stack_size = val;
        } else if (std.mem.eql(u8, key, "max_engine_clk_fcompute")) {
            topo.max_engine_clk_fcompute = val;
        }
    }
}

fn discoverGpuTopology() KfdError!TopologyInfo {
    var path_buf: [128]u8 = undefined;
    var text_buf: [4096]u8 = undefined;

    var node_id: u32 = 0;
    while (node_id < 64) : (node_id += 1) {
        const gid_path = std.fmt.bufPrintSentinel(
            &path_buf,
            "/sys/class/kfd/kfd/topology/nodes/{d}/gpu_id",
            .{node_id},
            0,
        ) catch continue;
        const gid_text = readSmallFile(gid_path, text_buf[0..64]) orelse continue;
        const gpu_id = std.fmt.parseInt(u32, std.mem.trim(u8, gid_text, " \t\r\n"), 10) catch continue;
        if (gpu_id == 0) continue; // Skip CPU-only topology nodes.

        const props_path = std.fmt.bufPrintSentinel(
            &path_buf,
            "/sys/class/kfd/kfd/topology/nodes/{d}/properties",
            .{node_id},
            0,
        ) catch continue;
        const props_text = readSmallFile(props_path, &text_buf) orelse continue;

        var topo: TopologyInfo = .{ .node_id = node_id, .gpu_id = gpu_id };
        parseTopologyProperties(props_text, &topo);
        if (topo.simd_count > 0) return topo;
    }
    return error.TopologyNotFound;
}

// --- Pure-Zig utility & low-level cache-coherency helpers ---

/// Rounds `size` up to the next 4096-byte page boundary with overflow checking.
pub fn alignUp4096(size: usize) KfdError!usize {
    const mask: usize = page_size - 1;
    const added = std.math.add(usize, size, mask) catch return error.OutOfMemory;
    return added & ~mask;
}

inline fn readLe(comptime T: type, bytes: []const u8, offset: usize) T {
    const n = @sizeOf(T);
    const slice = bytes[offset .. offset + n];
    return std.mem.readInt(T, slice[0..n], .little);
}

inline fn writeU32At(addr: usize, val: u32) void {
    const ptr: *volatile u32 = @ptrFromInt(addr);
    ptr.* = val;
}

inline fn writeU64At(addr: usize, val: u64) void {
    const ptr: *volatile u64 = @ptrFromInt(addr);
    ptr.* = val;
}

fn ioctlRetry(fd: linux.fd_t, req: u32, arg: usize) linux.E {
    while (true) {
        const rc = linux.ioctl(fd, req, arg);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        return err;
    }
}

fn readSmallFile(path: [:0]const u8, buf: []u8) ?[]const u8 {
    const fd_rc = linux.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return null;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var total: usize = 0;
    while (total < buf.len) {
        const n_rc = linux.read(fd, buf[total..].ptr, buf.len - total);
        const err = linux.errno(n_rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return null;
        if (n_rc == 0) break;
        total += n_rc;
    }
    return buf[0..total];
}

fn monotonicNowNs() ?u64 {
    var ts: linux.timespec = undefined;
    const rc = linux.clock_gettime(.MONOTONIC, &ts);
    if (linux.errno(rc) != .SUCCESS) return null;
    const sec: u64 = @intCast(@max(ts.sec, 0));
    const nsec: u64 = @intCast(@max(ts.nsec, 0));
    return sec * 1_000_000_000 + nsec;
}

/// Checks elapsed monotonic time, falling back to a bounded iteration cap if `clock_gettime` failed.
fn timedOut(start_opt: ?u64, timeout_ns: u64, fallback_iters: *u64, weight: u64) bool {
    if (start_opt) |start_ns| {
        if (monotonicNowNs()) |now_ns| {
            return (now_ns -% start_ns) >= timeout_ns;
        }
    }
    fallback_iters.* +|= weight;
    return fallback_iters.* >= clock_fallback_max_iters;
}

fn sleepUs(us: u64) void {
    var req: linux.timespec = .{
        .sec = @intCast(us / 1_000_000),
        .nsec = @intCast((us % 1_000_000) * 1_000),
    };
    _ = linux.nanosleep(&req, null);
}

inline fn sfence() void {
    if (builtin.target.cpu.arch == .x86_64) {
        asm volatile ("sfence" ::: .{ .memory = true });
    } else if (builtin.target.cpu.arch == .aarch64) {
        asm volatile ("dmb ishst" ::: .{ .memory = true });
    } else {
        asm volatile ("" ::: .{ .memory = true });
    }
}

inline fn mfence() void {
    if (builtin.target.cpu.arch == .x86_64) {
        asm volatile ("mfence" ::: .{ .memory = true });
    } else {
        // Portable full memory barrier (`dmb ish` / seq_cst atomic RMW) supported by
        // both LLVM and Zest's self-hosted AArch64/RISC-V backends without inline asm.
        var dummy: u32 = 0;
        _ = @atomicRmw(u32, &dummy, .Add, 0, .seq_cst);
    }
}

inline fn clflush(addr: usize) void {
    if (builtin.target.cpu.arch == .x86_64) {
        const ptr: *const u8 = @ptrFromInt(addr);
        // Pin operand to `rax` so the self-hosted x86_64 inline assembler can
        // parse the literal `(%%rax)` memory operand alongside LLVM.
        asm volatile ("clflush (%%rax)"
            :
            : [p] "{rax}" (ptr),
            : .{ .memory = true });
    }
}

/// Flushes and invalidates CPU cache lines spanning `[addr, addr + size_bytes)`
/// bracketed by full memory barriers (`mfence` on x86_64, `dmb ish` on aarch64).
///
/// Why `mfence` before AND after `clflush`: On x86_64, `clflush` is only ordered
/// by `mfence` (not `sfence` against subsequent CPU loads). The leading `mfence`
/// ensures prior host stores are globally visible before eviction; the trailing
/// `mfence` guarantees all `clflush` invalidations complete before any subsequent
/// host load reads GPU-written UMA pages or any GPU doorbell notifies MEC.
pub fn flushCacheRange(addr: u64, size_bytes: usize) void {
    if (size_bytes == 0) return;
    if (builtin.target.cpu.arch == .x86_64) {
        mfence();
        const start: usize = @as(usize, @intCast(addr)) & ~@as(usize, 63);
        const end: usize = @as(usize, @intCast(addr)) +| size_bytes;
        var cur: usize = start;
        while (cur < end) {
            clflush(cur);
            // Guard against `usize` overflow when `end` lies within 63 bytes of `maxInt(usize)`.
            if (end - cur <= 64) break;
            cur += 64;
        }
        mfence();
    } else {
        mfence();
    }
}
