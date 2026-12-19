# GPU Kernel & Runtime API Reference

Exact contracts for `std.zest.gpu.kernel` (safe Core `.zest` kernel primitives) and `std.zest.gpu` (Layer 0 host runtime, `SimGpu`, Vulkan 1.2+, AMD `/dev/kfd`, and `layout`).

> **Platform status (`v0.1.0` preview):** `SimGpu` runs on any CPU; `Device.initVulkan` targets Vulkan 1.2+ with `PhysicalStorageBuffer64` and timeline semaphores (tested on Linux `libvulkan.so.1`); `kfd.KfdDevice` targets bare-metal Linux AMD `/dev/kfd` (`gfx90c`). NVIDIA PTX and Apple Metal are planned.

---

## 1. Safe Kernel Substrate (`std.zest.gpu.kernel`)

`lib/std/zest/gpu/kernel.zig` sits at the `.zig` stdlib boundary so `.zest` compute kernels never write `@ptrFromInt`, `[*]T`, `@extern`, or `addrspace(...)`.

### Supported Scalar Element Types

`GlobalSlice(T)`, `ConstGlobalSlice(T)`, and `SharedBuf(T, N, name)` accept:
- 8-, 16-, 32-, or 64-bit signed/unsigned integers (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`)
- `f32`, `f64`

### `GlobalSlice(T)` & `ConstGlobalSlice(T)`

Length-tagged 64-bit `PhysicalStorageBuffer64` views.

```zig
// Exact ABI layout (16 bytes, 8-byte aligned, zero implicit padding):
extern struct {
    addr: u64,       // offset 0
    len: u32,        // offset 8
    _pad: u32 = 0,   // offset 12
}
```

| Method | Available On | Semantics & Safety Contract |
|---|---|---|
| `init(addr: u64, len: u32) Self` | Both (host `.zig` only) | Constructs a slice for host push-constant setup. **Forbidden inside `.zest` / `-fzest`** (`zest.core.untrusted_call`); Core Zest also blocks struct literals, direct `.addr`/`.len`/`._pad` access, `@bitCast`, and `std.mem.bytesToValue`. |
| `length(self: Self) u32` | Both | Returns `self.len`. |
| `asConst(self: Self) ConstGlobalSlice(T)` | `GlobalSlice(T)` | Widens a mutable slice to a read-only view over the same address and length. |
| `load(self: Self, idx: u32) T` | Both | Loads element `idx`. In `Debug`/`ReleaseSafe`, verifies `addr != 0`, natural alignment for `T`, `idx < len`, and no `u64` address wraparound; returns `0` on failure without emitting `OpUnreachable`. Unguarded in `ReleaseFast`. |
| `store(self: Self, idx: u32, val: T) void` | `GlobalSlice(T)` | Stores `val` at `idx`. In `Debug`/`ReleaseSafe`, drops invalid writes using the same overflow-free predicate. Unguarded in `ReleaseFast`. |

### `SharedBuf(T, N, name)`

Workgroup-shared SRAM array (`addrspace(.shared) [N]T`).

- **Compile-time rules:** `N > 0`, valid scalar `T`, and `N * @sizeOf(T) <= maxInt(u32)`.
- **Aliasing & collisions:** Zig memoizes `SharedBuf(T, N, name)` by exact `(T, N, name)`. Give independent workgroup buffers distinct `name` strings. Distinct `(T, N)` declarations sharing the same `name` are rejected by `ZestSSA` with `shared_name_collision`.
- **Methods:**
  - `load(idx: u32) T` — returns `0` if `idx >= N` in `Debug`/`ReleaseSafe`; caller must ensure `idx < N` in `ReleaseFast`.
  - `store(idx: u32, val: T) void` — drops write if `idx >= N` in `Debug`/`ReleaseSafe`; caller must ensure `idx < N` in `ReleaseFast`.
- **Concurrency contract:** Writes by one work-item are only visible to other work-items in the same workgroup after `Dispatch.barrierWorkgroup()`.

### `PushRoot(T, name)`

Descriptor-free push-constant / kernarg root wrapper.

- **Compile-time layout contract (`assertValidPushRoot`):**
  - `T` must be an `extern struct`.
  - `@sizeOf(T) <= 128` (Vulkan guaranteed minimum push-constant budget).
  - Zero implicit padding bytes (interior or trailing).
  - Every field must be `GlobalSlice(E)`, `ConstGlobalSlice(E)`, or a 32-bit / 64-bit POD integer or float scalar (no `comptime` fields).
- **Method:**
  - `field(comptime field_name: []const u8) @FieldType(T, field_name)` — reads one field directly into SSA (`gpu_push_const`). Splits `GlobalSlice`/`ConstGlobalSlice` into scalar `.addr` + `.len` loads without exposing `addrspace(.push_constant)` pointers.

### `Dispatch`

Compute-dispatch built-ins, barriers, and subgroup collectives.

| Method | Result Uniformity | Control-Flow Uniformity Requirement | Description |
|---|---|---|---|
| `globalIdX() u32` | `divergent` | Any | `groupIdX() *% workgroupSizeX() +% localIdX()` (1D global invocation ID). |
| `groupIdX() u32`, `groupIdY() u32` | `group_uniform` | Any | Workgroup coordinates along X or Y. |
| `localIdX() u32` | `divergent` | Any | Work-item X coordinate within its workgroup. |
| `workgroupSizeX() u32` | `grid_uniform` | Any | Workgroup X size (`LocalSize.x`). |
| `laneId() u32` | `divergent` | Any | Lane index `0..subgroupSize()-1` within the subgroup. |
| `subgroupId() u32` | `subgroup_uniform` | Any | Subgroup index `0..numSubgroups()-1` within the workgroup. |
| `numSubgroups() u32` | `grid_uniform` | Any | Number of subgroups per workgroup. |
| `subgroupSize() u32` | `grid_uniform` | Any | Hardware subgroup width (64 on AMD `gfx90c` Wave64, 32 on Wave32/NVIDIA). |
| `barrierWorkgroup() void` | — | **`group_uniform`** | Execution + shared-memory barrier for the entire workgroup. Rejected at compile time (`DivergentWorkgroupBarrier`) if control-dependent on `subgroup_uniform` or `divergent` values. |
| `barrierSubgroup() void` | — | **`subgroup_uniform`** | Execution + memory barrier across active lanes in the subgroup. Rejected (`DivergentSubgroupOp`) if control-dependent on `divergent` values. |
| `subgroupAdd(x: f32) f32` | `subgroup_uniform` | **`subgroup_uniform`** | Floating-point sum across all active lanes in the subgroup. |
| `subgroupMax(x: f32) f32` | `subgroup_uniform` | **`subgroup_uniform`** | Floating-point maximum across all active lanes in the subgroup. |

---

## 2. Layer 0 Host Runtime (`std.zest.gpu`)

`lib/std/zest/gpu.zig` exposes a tagged-union device abstraction (`BackendKind = enum { sim, vulkan }`) with zero descriptor pools, zero C headers, and zero link-time driver dependencies.

### Core Value Types

- **`DevicePtr(T)`:** 8-byte `extern struct { addr: u64 }` (`PhysicalStorageBuffer64` pointer). `null_ptr` (`addr == 0`), `isNull()`, `offset(count)` (traps on null advancement or overflow in safe builds), `cast(U)`.
- **`BufferUsage`:** `packed struct(u32)` with defaults `storage = true`, `transfer_src = true`, `transfer_dst = true`, `host_visible = true`, `host_coherent = true`, `device_local = false`, `host_cached = false`. Note: `host_visible = true` requires `host_coherent = true` (`error.UnsupportedNonCoherentMapping` otherwise).
- **`DispatchDims`:** `extern struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 }`; helpers `init(x, y, z)` and `linear(x)`.
- **`BarrierScope`:** `.compute_to_compute`, `.transfer_to_compute`, `.compute_to_transfer`, `.transfer_to_transfer`, `.compute_to_host`, `.host_to_compute`, `.all`.
- **`TimelineTicket`:** `struct { value: u64 = 0 }` (`0` is an empty, already-complete submission).
- **`DeviceInfo`:** Device identity (`name()`, `backend`, `device_type`, `api_version`, `vendor_id`, `device_id`, `max_push_constant_size`, `supports_buffer_device_address`, `supports_timeline_semaphore`, `has_external_memory_host`, `min_host_import_align`).

### `GpuBuffer(T)` & `GpuArena`

- **`GpuBuffer(T)`:** Affine owner for one GPU buffer allocation.
  - `devicePtr() DevicePtr(T)` — 64-bit GPU address of element 0.
  - `mappedSlice() []T` — persistent host mapping (panics if allocated with `host_visible = false`).
  - `byteSize() usize` — total allocated bytes.
  - `deinit(dev: *Device) void` — frees via `dev.freeBuffer(T, self)` and zeroes handle/pointers.
- **`GpuArena`:** O(1) bump suballocator over a single `GpuBuffer(u8)` slab.
  - `init(slab)`, `initAlloc(dev, capacity_bytes, slab_align, usage) !GpuArena`, `deinit(dev)`.
  - `alloc(T, count) !ArenaSlice(T)`, `allocAligned(T, count, alignment) !ArenaSlice(T)` → returns `.{ .ptr: DevicePtr(T), .host: []T }`.
  - `reset()` — rewinds cursor to 0 (caller must ensure all GPU work referencing previous slices has completed).
  - `bytesUsed()`, `bytesRemaining()`, `capacity()`.

### `Device` & `CmdBuf`

- **Lifecycle:** `Device.initSim(alloc, sim_gpu.Options)`, `Device.initVulkan(alloc, vulkan.Options)` (`lib_name = "libvulkan.so.1"`, `prefer_hardware = true`), `deinit()`, `deviceInfo()`.
- **Buffers:**
  - `allocBuffer(T, count, usage) !GpuBuffer(T)`
  - `allocBufferAligned(T, count, min_align, usage) !GpuBuffer(T)`
  - `importHostBuffer(T, host_slice, usage) !GpuBuffer(T)` — imports page-aligned cached host RAM without copying (`VK_EXT_external_memory_host` on Vulkan). **Ownership contract:** caller retains ownership of `host_slice` and must keep it mapped until after `freeBuffer`. **Performance note:** on AMD RADV with `bufferDeviceAddress`, every resident `USERPTR` buffer is re-validated on each `vkQueueSubmit` (~8.8 ms/GiB on Renoir); prefer `/dev/kfd` for multi-GiB zero-copy host weights.
  - `freeBuffer(T, &buf)`
- **Pipelines:**
  - `createComputePipeline(PipelineDesc) !Pipeline` — `.spirv = .{ .words, .entry_point = "main", .push_const_size }` or `.sim = .{ .kernel, .workgroup_dim, .shared_bytes = 0, .push_const_size = 0 }`.
  - `destroyPipeline(&pipe)`
- **Commands & synchronization:**
  - `beginCmd() !CmdBuf`, `endCmd(&cmd) !void`, `submit(&cmd) !TimelineTicket`, `pollTimeline(ticket) !bool`, `awaitTimeline(ticket) !void` (returns `error.InvalidTimelineTicket` for forged/future tickets).
  - `CmdBuf`: `dispatch(pipe, grid, push)` (verifies `std.zest.pod.isPod(@TypeOf(push))` at comptime), `dispatchBytes(pipe, grid, push_bytes)`, `barrier(scope)`, `copyBytes(dst, src, byte_len)`, `deinit(&dev)`.

---

## 3. Deterministic Simulator (`std.zest.gpu.sim_gpu`)

- **`Options`:** `.strategy: ScheduleStrategy = .fifo` (`.fifo`, `.lifo`, `.random = u64`), `.subgroup_size: u32 = 32`.
- **`SimGpu.traceHash() u64`:** Deterministic rolling FNV-1a hash over all dispatches, global/shared reads and writes, and barriers.
- **`SimDispatch`** (passed to `KernelFn = *const fn (*SimDispatch) anyerror!void`):
  - Coordinates: `globalId()`, `groupId()`, `localId()`, `laneId()`, `groupDim()`, `numGroups()`.
  - Arguments: `pushBytes()`, `pushAs(T)`.
  - Checked memory & sync: `read(T, ptr)`, `write(T, ptr, val)`, `sharedRead(T, elem_index)`, `sharedWrite(T, elem_index, val)`, `groupBarrier()`.
- **Hazards:** `SharedMemoryDataRace`, `DivergentBarrier`, `GpuOutOfBounds`, `GpuUseAfterFree`, `MissingDispatchBarrier`, `OverlappingCopy`.

---

## 4. Bare-Metal AMD `/dev/kfd` (`std.zest.gpu.kfd`)

`lib/std/zest/gpu/kfd.zig` drives AMD GPUs directly over Linux `/dev/kfd` and DRM render nodes with zero ROCm, HIP, Vulkan, or libc dependencies.

- **Concurrency contract:** `KfdDevice` owns one hardware AQL queue (1024-packet ring) and is **single-threaded / externally synchronized**.
- **Lifecycle:** `KfdDevice.init(alloc) !KfdDevice`, `deinit()`. `dev.topology` (`TopologyInfo`) exposes `cuCount()`, `gfxTargetName(&buf)`, `wave_front_size`, `lds_size_in_kb`, `max_waves_per_simd`.
- **Memory:**
  - `allocGtt(byte_size) !KfdBuffer` — page-aligned GPU+CPU mapped GTT buffer.
  - `registerUserPtr(host_slice) !KfdBuffer` — coherent cached host RAM (`USERPTR`).
  - `registerUserPtrNonCoherent(host_slice) !KfdBuffer` — non-coherent cached host RAM (`MTYPE_NC`) for read-only weights where L2 caching avoids snoop traffic.
  - `freeBuffer(&buf)` — **ownership contract:** for `USERPTR`, call `freeBuffer` (or `dev.deinit()`) strictly **before** unmapping or freeing the host pages.
- **Code objects:** `loadHsaco(elf_bytes) !HsacoModule`, `mod.getKernel("main") !HsacoKernel`, `mod.deinit(&dev)`.
- **Dispatch & batching:**
  - `allocSignal() !KfdSignal`, `releaseSignal(sig)`.
  - `enqueue(kernel, grid_xyz, workgroup_xyz, kernargs_bytes, barrier, signal)` — `.system` acquire/release fences.
  - `enqueueScoped(kernel, grid_xyz, workgroup_xyz, kernargs_bytes, barrier, acquire_scope, release_scope, signal)` — explicit `FenceScope` (`.none`, `.agent`, `.system`) so chained GPU dispatches stay L2-resident with `.agent` scopes.
  - `ringDoorbell()`, `discardPendingBatch(saved_packet_idx, saved_doorbell_count, saved_pending) bool`, `dispatch(...)`, `submitAndWait(sig)`, `submitAndWaitTimeout(sig, timeout_ns)`, `dispatchSync(...)`.
  - **HSA grid convention:** `grid_xyz` is specified in **total work-items** (threads), not workgroup count (unlike Vulkan `CmdBuf.dispatch`).

---

## 5. Comptime Tile & Swizzle Algebra (`std.zest.gpu.layout`)

`lib/std/zest/gpu/layout.zig` provides CuTe/Mojo-style zero-runtime-overhead memory layout algebra:

- **`Swizzle.init(bits, base, shift)` / `apply(offset) u32`:** XOR bank-swizzle mapping eliminating shared-memory bank conflicts.
- **`Layout(rank)`:** `rowMajor(shape)`, `colMajor(shape)`, `size()`, `cosize()`, `withSwizzle(swizzle)`, `offset(coords)`, `checkedOffset(coords)`, `logicalDivide2D(tile_shape)`, `localPartition2D(thread_shape, tid)`, `bankConflictFactor(...)`, `bankConflictFactorForLanes(...)`.
