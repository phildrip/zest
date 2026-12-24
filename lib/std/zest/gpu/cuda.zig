//! Thin dynamic NVIDIA CUDA Driver API runtime (`libcuda.so.1`) for Zest Layer 0.
//!
//! Why: Lets pure Zest executables load and execute ZestSSA-emitted PTX 7.8 kernels
//! on any Linux machine with standard NVIDIA display drivers — zero CUDA Toolkit,
//! zero `nvcc`, zero Python, zero LLVM, and zero link-time `libcuda`/`libcudart`
//! dependency (so binaries remain portable and degrade cleanly on CPU/AMD hosts).
//!
//! How:
//! - Uses `std.DynLib` to load `libcuda.so.1` at runtime (falling back to `libcuda.so`
//!   on Linux). Link executables with `-lc` on Linux so `std.DynLib` uses glibc's
//!   `dlopen` instead of `ElfDynLib`, which is required for `libcuda.so.1`'s TLS and
//!   `DT_NEEDED` dependencies on live NVIDIA systems.
//! - Stores all 18 resolved driver entry points in a flat `Api` struct inside
//!   `CudaDevice` (zero heap allocations, zero virtual dispatch).
//! - Captures NVIDIA JIT error logs on `cuModuleLoadDataEx` failure inside a fixed
//!   inline buffer on `CudaDevice` so callers can print actionable diagnostics.
//! - Checks all buffer byte-size calculations against `usize` and `u32` overflow
//!   (`GlobalSlice.len` is `u32`) and treats zero-length buffers as pure metadata
//!   without calling `cuMemAlloc_v2` or passing null device pointers to memcpy.

const std = @import("../../std.zig");
const builtin = @import("builtin");
const schedule = @import("schedule.zest");

/// CUDA Driver API result code (`CUresult` in `<cuda.h>`).
pub const CUresult = c_int;
/// CUDA device ordinal (`CUdevice` in `<cuda.h>`).
pub const CUdevice = c_int;
/// Opaque CUDA context handle (`CUcontext`).
pub const CUcontext = *opaque {};
/// Opaque CUDA module handle (`CUmodule`).
pub const CUmodule = *opaque {};
/// Opaque CUDA kernel function handle (`CUfunction`).
pub const CUfunction = *opaque {};
/// Optional CUDA stream handle (`CUstream`); `null` denotes the default stream.
pub const CUstream = ?*opaque {};
/// 64-bit CUDA device virtual address (`CUdeviceptr`).
pub const CUdeviceptr = u64;

const cuda_success: CUresult = 0;
const cuda_error_out_of_memory: CUresult = 2;

const cu_device_attr_max_threads_per_block: c_int = 1;
const cu_device_attr_max_shared_memory_per_block: c_int = 8;
const cu_device_attr_warp_size: c_int = 10;
const cu_device_attr_multiprocessor_count: c_int = 16;
const cu_device_attr_l2_cache_size: c_int = 38;
const cu_device_attr_cc_major: c_int = 75;
const cu_device_attr_cc_minor: c_int = 76;
const cu_device_attr_max_registers_per_multiprocessor: c_int = 82;

const cu_jit_info_log_buffer: c_int = 3;
const cu_jit_info_log_buffer_size_bytes: c_int = 4;
const cu_jit_error_log_buffer: c_int = 5;
const cu_jit_error_log_buffer_size_bytes: c_int = 6;

const max_device_name_bytes: usize = 256;
const max_jit_log_bytes: usize = 8192;

/// True iff `std.DynLib` can safely use glibc/dynamic-libc `dlopen` for `libcuda.so.1`.
///
/// Why:
/// - On Windows (and other non-Linux targets), `std.DynLib` does not expose `.openZ`/`.lookup`/`.close`.
/// - On Linux without dynamic libc (`!builtin.link_libc` or static musl), `std.DynLib`
///   falls back to `ElfDynLib`, which maps `libcuda.so.1` without resolving its `DT_NEEDED`
///   dependencies or TLS blocks and SIGSEGVs inside `cuInit(0)` on NVIDIA hosts.
pub const cuda_dynlib_supported = builtin.os.tag == .linux and
    builtin.link_libc and
    !(builtin.abi == .musl and builtin.link_mode == .static);

/// Errors returned by dynamic CUDA loading, memory transfers, and kernel launches.
pub const CudaError = error{
    CudaDriverUnavailable,
    CudaSymbolMissing,
    CudaCallFailed,
    CudaModuleLoadFailed,
    CudaOutOfMemory,
    CudaInvalidDevice,
    InvalidModule,
    InvalidBuffer,
    InvalidArgument,
    LengthMismatch,
    Overflow,
};

/// Hardware compute capability reported by `cuDeviceGetAttribute` (`sm_<major><minor>`).
pub const ComputeCapability = extern struct {
    major: i32,
    minor: i32,
};

/// Flat table of resolved CUDA Driver API entry points loaded via `std.DynLib`.
const Api = struct {
    cuInit: *const fn (flags: u32) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (count: *c_int) callconv(.c) CUresult,
    cuDeviceGet: *const fn (device: *CUdevice, ordinal: c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn (name: [*]u8, len: c_int, dev: CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (pi: *c_int, attrib: c_int, dev: CUdevice) callconv(.c) CUresult,
    cuCtxCreate_v2: *const fn (pctx: *CUcontext, flags: u32, dev: CUdevice) callconv(.c) CUresult,
    cuCtxDestroy_v2: *const fn (ctx: CUcontext) callconv(.c) CUresult,
    cuCtxSynchronize: *const fn () callconv(.c) CUresult,
    cuMemAlloc_v2: *const fn (dptr: *CUdeviceptr, bytesize: usize) callconv(.c) CUresult,
    cuMemFree_v2: *const fn (dptr: CUdeviceptr) callconv(.c) CUresult,
    cuMemcpyHtoD_v2: *const fn (dst: CUdeviceptr, src: *const anyopaque, byte_count: usize) callconv(.c) CUresult,
    cuMemcpyDtoH_v2: *const fn (dst: *anyopaque, src: CUdeviceptr, byte_count: usize) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (
        module: *CUmodule,
        image: *const anyopaque,
        num_options: u32,
        options: ?[*]c_int,
        option_values: ?[*]?*anyopaque,
    ) callconv(.c) CUresult,
    cuModuleUnload: *const fn (hmod: CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (hfunc: *CUfunction, hmod: CUmodule, name: [*:0]const u8) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (
        f: CUfunction,
        grid_dim_x: u32,
        grid_dim_y: u32,
        grid_dim_z: u32,
        block_dim_x: u32,
        block_dim_y: u32,
        block_dim_z: u32,
        shared_mem_bytes: u32,
        hstream: CUstream,
        kernel_params: ?[*]?*anyopaque,
        extra: ?[*]?*anyopaque,
    ) callconv(.c) CUresult,
    cuGetErrorName: *const fn (err: CUresult, p_str: *?[*:0]const u8) callconv(.c) CUresult,
    cuGetErrorString: *const fn (err: CUresult, p_str: *?[*:0]const u8) callconv(.c) CUresult,

    fn load(lib: *std.DynLib) CudaError!Api {
        if (comptime !cuda_dynlib_supported) return error.CudaDriverUnavailable;
        var api: Api = undefined;
        const info = @typeInfo(Api).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(api, name) = lib.lookup(T, name) orelse {
                return error.CudaSymbolMissing;
            };
        }
        return api;
    }
};

/// Opens the platform NVIDIA driver shared library with fallback candidates.
///
/// Linux with dynamic libc tries `libcuda.so.1` first (standard versioned SONAME
/// installed by NVIDIA drivers) and falls back to `libcuda.so`. Unsupported targets,
/// non-libc builds, and static musl builds return `error.CudaDriverUnavailable` at
/// comptime without referencing `std.DynLib` methods or triggering `ElfDynLib`.
fn openCudaDriver() CudaError!if (cuda_dynlib_supported) std.DynLib else void {
    if (comptime !cuda_dynlib_supported) return error.CudaDriverUnavailable;
    const candidates = [_][:0]const u8{ "libcuda.so.1", "libcuda.so" };
    for (candidates) |name| {
        if (std.DynLib.openZ(name.ptr)) |lib| return lib else |_| {}
    }
    return error.CudaDriverUnavailable;
}

/// Computes `count * @sizeOf(T)` in `usize`, returning `error.Overflow` on wraparound.
///
/// Zero-sized element types always return `0` regardless of `count`.
pub fn checkedByteSize(comptime T: type, count: usize) CudaError!usize {
    const elem_size: usize = @sizeOf(T);
    if (elem_size == 0) return 0;
    return std.math.mul(usize, count, elem_size) catch error.Overflow;
}

/// Validates that `count` fits in `u32` (matching Zest `GlobalSlice.len`).
pub fn checkedElementCount(count: usize) CudaError!u32 {
    if (count > std.math.maxInt(u32)) return error.Overflow;
    return @intCast(count);
}

/// Measures the length of a NUL-terminated string inside a fixed byte buffer.
fn cStrLenBounded(buf: []const u8) usize {
    return std.mem.indexOfScalar(u8, buf, 0) orelse buf.len;
}

/// Owning handle for a dynamically loaded CUDA driver library, device, and primary context.
///
/// Single-threaded / externally synchronized. Must outlive all `Buffer`, `Module`,
/// and `Function` handles created from it.
pub const CudaDevice = struct {
    lib: if (cuda_dynlib_supported) std.DynLib else void,
    api: Api,
    ctx: ?CUcontext,
    dev: CUdevice,
    name_buf: [max_device_name_bytes]u8 = @splat(0),
    name_len: u16 = 0,
    cc: ComputeCapability = .{ .major = 0, .minor = 0 },
    caps: schedule.DeviceCaps = .{
        .backend = .cuda,
        .arch_id = 0,
        .subgroup_size = 32,
        .cu_count = 0,
        .max_shared_mem_per_wg = 0,
        .max_threads_per_wg = 0,
        .regs_per_cu = 0,
        .l2_cache_bytes = 0,
    },
    last_error: CUresult = cuda_success,
    jit_log_buf: [max_jit_log_bytes]u8 = @splat(0),
    jit_log_len: u32 = 0,

    /// Dynamically loads `libcuda.so.1` (falling back to `libcuda.so`), initializes
    /// the driver, queries device metadata, and creates a CUDA context on `device_index`.
    ///
    /// Returns `error.CudaDriverUnavailable` when no NVIDIA driver is present or when
    /// `cuda_dynlib_supported` is `false`.
    pub fn init(device_index: i32) CudaError!CudaDevice {
        if (comptime !cuda_dynlib_supported) return error.CudaDriverUnavailable;

        var lib = try openCudaDriver();
        errdefer lib.close();

        const api = try Api.load(&lib);
        var self: CudaDevice = .{
            .lib = lib,
            .api = api,
            .ctx = null,
            .dev = 0,
        };

        try self.check(self.api.cuInit(0));

        var count: c_int = 0;
        try self.check(self.api.cuDeviceGetCount(&count));
        if (count <= 0 or device_index < 0 or device_index >= count) {
            return error.CudaInvalidDevice;
        }

        var dev: CUdevice = 0;
        try self.check(self.api.cuDeviceGet(&dev, device_index));
        self.dev = dev;

        try self.check(self.api.cuDeviceGetName(&self.name_buf, @intCast(self.name_buf.len), dev));
        self.name_len = @intCast(cStrLenBounded(&self.name_buf));

        var major: c_int = 0;
        var minor: c_int = 0;
        try self.check(self.api.cuDeviceGetAttribute(&major, cu_device_attr_cc_major, dev));
        try self.check(self.api.cuDeviceGetAttribute(&minor, cu_device_attr_cc_minor, dev));
        self.cc = .{ .major = major, .minor = minor };

        var sm_count: c_int = 0;
        var warp_size: c_int = 0;
        var max_smem: c_int = 0;
        var max_threads: c_int = 0;
        var regs_per_sm: c_int = 0;
        var l2_bytes: c_int = 0;
        try self.check(self.api.cuDeviceGetAttribute(&sm_count, cu_device_attr_multiprocessor_count, dev));
        try self.check(self.api.cuDeviceGetAttribute(&warp_size, cu_device_attr_warp_size, dev));
        try self.check(self.api.cuDeviceGetAttribute(&max_smem, cu_device_attr_max_shared_memory_per_block, dev));
        try self.check(self.api.cuDeviceGetAttribute(&max_threads, cu_device_attr_max_threads_per_block, dev));
        try self.check(self.api.cuDeviceGetAttribute(&regs_per_sm, cu_device_attr_max_registers_per_multiprocessor, dev));
        // L2 cache size may be unsupported on older virtualized GPUs; tolerate failure cleanly.
        if (self.api.cuDeviceGetAttribute(&l2_bytes, cu_device_attr_l2_cache_size, dev) != cuda_success) {
            l2_bytes = 0;
        }
        const arch_id: u32 = (@as(u32, @intCast(@max(major, 0))) *| 10) +| @as(u32, @intCast(@max(minor, 0)));
        self.caps = .{
            .backend = .cuda,
            .arch_id = arch_id,
            .subgroup_size = @intCast(@max(warp_size, 32)),
            .cu_count = @intCast(@max(sm_count, 1)),
            .max_shared_mem_per_wg = @intCast(@max(max_smem, 0)),
            .max_threads_per_wg = @intCast(@max(max_threads, 0)),
            .regs_per_cu = @intCast(@max(regs_per_sm, 0)),
            .l2_cache_bytes = @intCast(@max(l2_bytes, 0)),
        };

        var ctx: CUcontext = undefined;
        try self.check(self.api.cuCtxCreate_v2(&ctx, 0, dev));
        self.ctx = ctx;
        errdefer _ = self.api.cuCtxDestroy_v2(ctx);

        return self;
    }

    /// Destroys the CUDA context and closes the dynamically loaded driver library.
    /// Safe to call more than once; child handles safely no-op if freed afterwards.
    pub fn deinit(self: *CudaDevice) void {
        if (self.ctx) |ctx| {
            _ = self.api.cuCtxDestroy_v2(ctx);
            self.ctx = null;
            if (comptime cuda_dynlib_supported) {
                self.lib.close();
            }
        }
    }

    /// Returns the UTF-8 GPU name reported by `cuDeviceGetName`.
    pub fn deviceName(self: *const CudaDevice) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    /// Returns the GPU's compute capability (`major`, `minor`, e.g. `7, 5` for `sm_75`).
    pub fn computeCapability(self: *const CudaDevice) ComputeCapability {
        return self.cc;
    }

    /// Returns hardware capabilities queried from `cuDeviceGetAttribute` for scheduling.
    pub fn deviceCaps(self: *const CudaDevice) schedule.DeviceCaps {
        return self.caps;
    }

    /// Blocks until all work submitted on the current CUDA context completes.
    pub fn sync(self: *CudaDevice) CudaError!void {
        if (self.ctx == null) return error.CudaDriverUnavailable;
        try self.check(self.api.cuCtxSynchronize());
    }

    /// Returns the most recent non-success `CUresult` observed on this device.
    pub fn lastErrorCode(self: *const CudaDevice) CUresult {
        return self.last_error;
    }

    /// Returns the JIT error log captured by the most recent failed `Module.loadPtx`.
    pub fn jitErrorLog(self: *const CudaDevice) []const u8 {
        return self.jit_log_buf[0..self.jit_log_len];
    }

    /// Resolves a CUDA error code into its symbolic name (e.g. `"CUDA_ERROR_INVALID_VALUE"`).
    /// Returns `"CUDA_ERROR_UNKNOWN"` if the device context has already been destroyed.
    pub fn errorName(self: *const CudaDevice, code: CUresult) []const u8 {
        if (self.ctx == null) return "CUDA_ERROR_UNKNOWN";
        var ptr: ?[*:0]const u8 = null;
        if (self.api.cuGetErrorName(code, &ptr) == cuda_success) {
            if (ptr) |p| return std.mem.span(p);
        }
        return "CUDA_ERROR_UNKNOWN";
    }

    /// Resolves a CUDA error code into its human-readable driver description.
    /// Returns `"unknown CUDA error"` if the device context has already been destroyed.
    pub fn errorString(self: *const CudaDevice, code: CUresult) []const u8 {
        if (self.ctx == null) return "unknown CUDA error";
        var ptr: ?[*:0]const u8 = null;
        if (self.api.cuGetErrorString(code, &ptr) == cuda_success) {
            if (ptr) |p| return std.mem.span(p);
        }
        return "unknown CUDA error";
    }

    /// Translates a `CUresult` into `CudaError`, recording `last_error` on failure.
    fn check(self: *CudaDevice, res: CUresult) CudaError!void {
        if (res == cuda_success) return;
        self.last_error = res;
        return switch (res) {
            cuda_error_out_of_memory => error.CudaOutOfMemory,
            else => error.CudaCallFailed,
        };
    }
};

/// Typed device memory allocation owned by a `CudaDevice`.
///
/// Tracks `dptr` and element count so transfers are bounds-checked and byte sizes
/// cannot overflow. Zero-length buffers stay purely local (`dptr == 0`) without
/// invoking `cuMemAlloc_v2` or passing null pointers to driver memcpy calls.
pub fn Buffer(comptime T: type) type {
    return struct {
        const Self = @This();

        dev: ?*CudaDevice = null,
        dptr: CUdeviceptr = 0,
        count: usize = 0,

        /// Allocates device memory for `count` elements of `T` (checked for overflow).
        pub fn alloc(dev: *CudaDevice, count: usize) CudaError!Self {
            _ = try checkedElementCount(count);
            const bytes = try checkedByteSize(T, count);
            if (bytes == 0) {
                return .{ .dev = dev, .dptr = 0, .count = count };
            }
            if (dev.ctx == null) return error.CudaDriverUnavailable;
            var dptr: CUdeviceptr = 0;
            try dev.check(dev.api.cuMemAlloc_v2(&dptr, bytes));
            return .{ .dev = dev, .dptr = dptr, .count = count };
        }

        /// Allocates device memory and initializes it synchronously from `data`.
        pub fn allocInit(dev: *CudaDevice, data: []const T) CudaError!Self {
            var buf = try Self.alloc(dev, data.len);
            errdefer buf.deinit();
            try buf.upload(data);
            return buf;
        }

        /// Copies `data` synchronously from host RAM into this buffer.
        /// Rejects mismatched element counts with `error.LengthMismatch`.
        pub fn upload(self: *Self, data: []const T) CudaError!void {
            if (data.len != self.count) return error.LengthMismatch;
            if (self.count == 0 or @sizeOf(T) == 0) return;
            const dev = self.dev orelse return error.InvalidBuffer;
            if (dev.ctx == null) return error.CudaDriverUnavailable;
            if (self.dptr == 0) return error.InvalidBuffer;
            const bytes = try checkedByteSize(T, data.len);
            try dev.check(dev.api.cuMemcpyHtoD_v2(self.dptr, data.ptr, bytes));
        }

        /// Copies this buffer synchronously into host slice `out`.
        /// Rejects mismatched element counts with `error.LengthMismatch`.
        pub fn download(self: *const Self, out: []T) CudaError!void {
            if (out.len != self.count) return error.LengthMismatch;
            if (self.count == 0 or @sizeOf(T) == 0) return;
            const dev = self.dev orelse return error.InvalidBuffer;
            if (dev.ctx == null) return error.CudaDriverUnavailable;
            if (self.dptr == 0) return error.InvalidBuffer;
            const bytes = try checkedByteSize(T, out.len);
            try dev.check(dev.api.cuMemcpyDtoH_v2(out.ptr, self.dptr, bytes));
        }

        /// Returns the raw 64-bit GPU virtual address (`0` for empty or freed buffers).
        pub inline fn devicePtr(self: *const Self) u64 {
            return self.dptr;
        }

        /// Returns the buffer length in elements (guaranteed to fit in `u32`).
        pub inline fn len(self: *const Self) u32 {
            return @intCast(self.count);
        }

        /// Returns the allocated size in bytes.
        pub inline fn byteSize(self: *const Self) usize {
            return self.count * @sizeOf(T);
        }

        /// Frees device memory and clears this handle. Idempotent across repeated calls
        /// and safe even after `CudaDevice.deinit()` has unloaded `libcuda.so.1`.
        pub fn deinit(self: *Self) void {
            if (self.dptr != 0) {
                if (self.dev) |dev| {
                    if (dev.ctx != null) {
                        _ = dev.api.cuMemFree_v2(self.dptr);
                    }
                }
            }
            self.dptr = 0;
            self.count = 0;
        }
    };
}

/// Loaded CUDA module compiled in-driver from PTX text via `cuModuleLoadDataEx`.
pub const Module = struct {
    dev: *CudaDevice,
    handle: ?CUmodule = null,

    /// JIT-compiles a NUL-terminated PTX source string into a CUDA module.
    ///
    /// On failure, captures the driver's JIT error log in `dev.jitErrorLog()` and
    /// returns `error.CudaModuleLoadFailed`.
    pub fn loadPtx(dev: *CudaDevice, ptx_z: [:0]const u8) CudaError!Module {
        if (ptx_z.len == 0) return error.InvalidArgument;
        if (dev.ctx == null) return error.CudaDriverUnavailable;

        var info_log: [1024]u8 = @splat(0);
        dev.jit_log_buf = @splat(0);
        dev.jit_log_len = 0;

        var opts = [_]c_int{
            cu_jit_info_log_buffer,
            cu_jit_info_log_buffer_size_bytes,
            cu_jit_error_log_buffer,
            cu_jit_error_log_buffer_size_bytes,
        };
        var opt_vals = [_]?*anyopaque{
            &info_log,
            @ptrFromInt(info_log.len),
            &dev.jit_log_buf,
            @ptrFromInt(dev.jit_log_buf.len),
        };

        var hmod: CUmodule = undefined;
        const res = dev.api.cuModuleLoadDataEx(&hmod, ptx_z.ptr, opts.len, &opts, &opt_vals);
        if (res != cuda_success) {
            dev.last_error = res;
            dev.jit_log_len = @intCast(cStrLenBounded(&dev.jit_log_buf));
            return error.CudaModuleLoadFailed;
        }
        return .{ .dev = dev, .handle = hmod };
    }

    /// Unloads the CUDA module. Idempotent across repeated calls and safe even after
    /// `CudaDevice.deinit()` has unloaded `libcuda.so.1`.
    pub fn deinit(self: *Module) void {
        if (self.handle) |hmod| {
            if (self.dev.ctx != null) {
                _ = self.dev.api.cuModuleUnload(hmod);
            }
            self.handle = null;
        }
    }

    /// Resolves a `.visible .entry` kernel function by NUL-terminated name.
    pub fn getFunction(self: *const Module, name: [:0]const u8) CudaError!Function {
        const hmod = self.handle orelse return error.InvalidModule;
        if (self.dev.ctx == null) return error.CudaDriverUnavailable;
        var hfunc: CUfunction = undefined;
        try self.dev.check(self.dev.api.cuModuleGetFunction(&hfunc, hmod, name.ptr));
        return .{ .dev = self.dev, .handle = hfunc };
    }
};

/// Callable CUDA kernel entry point belonging to a live `Module`.
pub const Function = struct {
    dev: *CudaDevice,
    handle: CUfunction,

    /// Launches this kernel on the default stream with a single push-constant struct
    /// parameter matching ZestSSA's `.param .align 8 .b8 __zest_pc[N]` ABI.
    ///
    /// Copies misaligned buffers into an 8-byte-aligned stack scratch buffer before
    /// invoking `cuLaunchKernel`, which stages parameters synchronously prior to return.
    /// Trailing struct padding bytes (e.g. `SwiGluPush` 56 B vs PTX 52 B) are safely
    /// ignored because CUDA copies exactly the declared `.param` byte count from
    /// `kernelParams[0]`.
    pub fn launch(
        self: *const Function,
        grid: [3]u32,
        block: [3]u32,
        push_const_bytes: []const u8,
    ) CudaError!void {
        if (grid[0] == 0 or grid[1] == 0 or grid[2] == 0) return error.InvalidArgument;
        if (block[0] == 0 or block[1] == 0 or block[2] == 0) return error.InvalidArgument;

        var aligned_buf: [256]u8 align(8) = undefined;
        var params: [1]?*anyopaque = .{null};
        const kernel_params: ?[*]?*anyopaque = if (push_const_bytes.len == 0)
            null
        else blk: {
            if (@intFromPtr(push_const_bytes.ptr) % 8 != 0) {
                if (push_const_bytes.len > aligned_buf.len) return error.InvalidArgument;
                @memcpy(aligned_buf[0..push_const_bytes.len], push_const_bytes);
                params[0] = &aligned_buf;
            } else {
                params[0] = @constCast(push_const_bytes.ptr);
            }
            break :blk &params;
        };

        if (self.dev.ctx == null) return error.CudaDriverUnavailable;
        try self.dev.check(self.dev.api.cuLaunchKernel(
            self.handle,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            0,
            null,
            kernel_params,
            null,
        ));
    }

    /// Blocks until this kernel and all prior work on the context have finished.
    pub fn sync(self: *const Function) CudaError!void {
        try self.dev.sync();
    }
};
