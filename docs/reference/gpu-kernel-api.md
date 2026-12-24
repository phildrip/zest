# GPU Kernel & Runtime API Reference

Exact contracts for `std.zest.gpu.kernel` (safe Core `.zest` kernel primitives) and the `std.zest.gpu` stack (`Device`, `Buffer`, `Arena`, `SimGpu`, `cuda`, `kfd`, `schedule`, `autotune`, `graph`, `cpu_exec`, and `layout`).

> **Platform status (`v0.3.0`):** One Core `.zest` kernel language (`std.zest.gpu.kernel`, `-fzest`, zero raw pointers, zero LLVM) compiles directly through `ZestSSA` to **four GPU backends** — **NVIDIA PTX 7.8** (`ZEST_SSA_PTX=1` → pure-Zest `std.zest.gpu.cuda` via `dlopen("libcuda.so.1")`), **AMD AMDGCN `.hsaco`** (`ZEST_SSA_AMDGCN=1` → Linux `/dev/kfd`), **Apple Metal MSL 2.4** (`ZEST_SSA_MSL=1`), and **Vulkan SPIR-V 1.6** (`ZEST_SSA_SPIRV=1`) — alongside `SimGpu` deterministic CPU simulation and `std.zest.gpu.cpu_exec` SIMD CPU execution. Metal MSL codegen is verified via `clang++-17 -std=c++20 -Wall -Wextra -Werror` and 128-thread `std::barrier<>` `stages=2` parity; live Apple Silicon hardware testing is pending local hardware access.

---

## 1. Safe Kernel Substrate (`std.zest.gpu.kernel`)

`lib/std/zest/gpu/kernel.zig` sits at the `.zig` stdlib boundary so `.zest` compute kernels never write `@ptrFromInt`, `[*]T`, `@extern`, or `addrspace(...)`.

### Supported Scalar Element Types

`GlobalSlice(T)`, `ConstGlobalSlice(T)`, and `SharedBuf(T, N, name)` accept:
- 8-, 16-, 32-, or 64-bit signed/unsigned integers (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`)
- `f32`, `f64`

Global atomics (`atomicAdd`, `atomicMax`, `atomicMin`) accept unsigned `u32` or `u64`.

### `GlobalSlice(T)` & `ConstGlobalSlice(T)`

Length-tagged 64-bit `PhysicalStorageBuffer64` views.

```zig
// Exact ABI layout (16 bytes, 8-byte aligned, zero implicit padding):
extern struct {
    addr: u64,        // offset 0
    elem_count: u32,  // offset 8
    _pad: u32 = 0,    // offset 12
}
```

| Method | Available On | Semantics & Safety Contract |
|---|---|---|
| `init(addr: u64, count: u32) Self` | Both (host `.zig` only) | Constructs a slice for host push-constant setup. **Forbidden inside `.zest` / `-fzest`** (`zest.core.untrusted_call`); Core Zest also blocks struct literals, direct `.addr`/`.elem_count`/`._pad` access, `@bitCast`, and `std.mem.bytesToValue`. |
| `len(self: Self) u32` | Both | Returns `self.elem_count` (`length()` is preserved as a compatibility alias). |
| `isAligned(self: Self, comptime alignment: u32) bool` | Both | Returns `true` iff `self.addr` is aligned to power-of-two `alignment` bytes without exposing raw 64-bit GPU address bits to Core `.zest`. |
| `asConst(self: Self) ConstGlobalSlice(T)` | `GlobalSlice(T)` | Widens a mutable slice to a read-only view over the same address and length. |
| `load(self: Self, idx: u32) T` | Both | Loads element `idx`. In `Debug`/`ReleaseSafe`, verifies `addr != 0`, natural alignment for `T`, `idx < elem_count`, and no `u64` address wraparound; returns `0` on failure without emitting `OpUnreachable`. Unguarded in `ReleaseFast`. |
| `store(self: Self, idx: u32, val: T) void` | `GlobalSlice(T)` | Stores `val` at `idx`. In `Debug`/`ReleaseSafe`, drops invalid writes using the same overflow-free predicate. Unguarded in `ReleaseFast`. |
| `atomicAdd / atomicMax / atomicMin(self: Self, idx: u32, val: T) T` | `GlobalSlice(u32\|u64)` | Monotonic global atomic RMW returning the previous value. Predicated in `Debug`/`ReleaseSafe` (returns `0` on invalid access); unguarded in `ReleaseFast`. |

### `SharedBuf(T, N, name)`

Workgroup-shared SRAM array (`addrspace(.shared) [N]T`).

- **Compile-time rules:** `N > 0`, valid scalar `T`, and `N * @sizeOf(T) <= maxInt(u32)`.
- **Aliasing & collisions:** Zig memoizes `SharedBuf(T, N, name)` by exact `(T, N, name)`. Give independent workgroup buffers distinct `name` strings. Distinct `(T, N)` declarations sharing the same `name` are rejected by `ZestSSA` with `shared_name_collision`.
- **Scalar methods:**
  - `load(idx: u32) T` — returns `0` if `idx >= N` in `Debug`/`ReleaseSafe`; caller must ensure `idx < N` in `ReleaseFast`.
  - `store(idx: u32, val: T) void` — drops write if `idx >= N` in `Debug`/`ReleaseSafe`; caller must ensure `idx < N` in `ReleaseFast`.
- **Tensor Core async DMA & matrix load methods** (require `T == u32`, `N >= 4`, 16-byte-aligned indices; NVIDIA `sm_80+` / `sm_75+`):
  - `cpAsync16FromGlobal(dst_u32_idx: u32, src: ConstGlobalSlice(u16), src_u16_idx: u32) void` — 16-byte async global→shared copy (`cp.async.cg.shared.global.L2::128B`). Predicated in `Debug`/`ReleaseSafe` for 16-byte alignment and bounds.
  - `ldMatrixX4(u32_idx: u32) LdMatrix4` — warp-collective `ldmatrix.sync.aligned.m8n8.x4.shared.b16`, returning 4 packed `f16x2` (`u32`) registers (`r0..r3`).
  - `ldMatrixX4Trans(u32_idx: u32) LdMatrix4` — transposing variant `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16`.
  - `ldMatrixX2(u32_idx: u32) LdMatrix2` — warp-collective `ldmatrix.sync.aligned.m8n8.x2.shared.b16`, returning 2 packed `f16x2` registers (`r0`, `r1`).
  - `ldMatrixX2Trans(u32_idx: u32) LdMatrix2` — transposing variant `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16`.
- **Concurrency contract:** Writes by one work-item are only visible to other work-items in the same workgroup after `Dispatch.barrierWorkgroup()`.

### `PushRoot(T, name)`

Descriptor-free push-constant / kernarg root wrapper.

- **Compile-time layout contract (`assertValidPushRoot`):**
  - `T` must be an `extern struct`.
  - `@sizeOf(T) <= 128` (Vulkan guaranteed minimum push-constant budget).
  - Zero implicit padding bytes (interior or trailing).
  - Every field must be `GlobalSlice(E)`, `ConstGlobalSlice(E)`, or a 32-bit / 64-bit POD integer or float scalar (no `comptime` fields).
- **Method:**
  - `field(comptime field_name: []const u8) @FieldType(T, field_name)` — reads one field directly into SSA (`gpu_push_const`). Splits `GlobalSlice`/`ConstGlobalSlice` into scalar `.addr` + `.elem_count` loads without exposing `addrspace(.push_constant)` pointers.

### `Dispatch`

Compute-dispatch built-ins, barriers, subgroup/quad collectives, FP16 conversions, and warp-synchronous Tensor Core MMA ops.

| Method | Result Uniformity | Control-Flow Uniformity Requirement | Description |
|---|---|---|---|
| `globalIdX() u32` | `divergent` | Any | `groupIdX() *% workgroupSizeX() +% localIdX()` (1D global invocation ID). |
| `groupIdX() u32`, `groupIdY() u32`, `groupIdZ() u32` | `group_uniform` | Any | Workgroup coordinates along X, Y, or Z (`groupIdZ` is used for Split-K slices). |
| `localIdX() u32`, `localIdY() u32` | `divergent` | Any | Work-item X or Y coordinate within its workgroup. |
| `workgroupSizeX() u32`, `workgroupSizeY() u32` | `grid_uniform` | Any | Workgroup X or Y size (`LocalSize`). |
| `laneId() u32` | `divergent` | Any | Lane index `0..subgroupSize()-1` within the subgroup. |
| `subgroupId() u32` | `subgroup_uniform` | Any | Subgroup index `0..numSubgroups()-1` within the workgroup. |
| `numSubgroups() u32` | `grid_uniform` | Any | Number of subgroups per workgroup. |
| `subgroupSize() u32` | `grid_uniform` | Any | Hardware subgroup width (64 on AMD `gfx90c` Wave64, 32 on NVIDIA/Apple/RDNA Wave32). |
| `barrierWorkgroup() void` | — | **`group_uniform`** | Execution + shared-memory barrier for the entire workgroup. Rejected at compile time (`DivergentWorkgroupBarrier`) if control-dependent on `subgroup_uniform` or `divergent` values. |
| `barrierSubgroup() void` | — | **`subgroup_uniform`** | Execution + memory barrier across active lanes in the subgroup. Rejected (`DivergentSubgroupOp`) if control-dependent on `divergent` values. |
| `cpAsyncCommit() void` | — | **`subgroup_uniform`** | Commits prior `cpAsync16FromGlobal` transfers into one async group (`cp.async.commit_group`). |
| `cpAsyncWaitGroup(comptime n: u8) void` | — | **`subgroup_uniform`** | Waits until at most `n` committed `cp.async` groups remain in flight (`cp.async.wait_group n`). |
| `subgroupAdd(x: f32) f32`, `subgroupMax(x: f32) f32` | `subgroup_uniform` | **`subgroup_uniform`** | Floating-point sum or maximum across all active lanes in the subgroup. |
| `quadAdd(x: f32) f32`, `quadMax(x: f32) f32` | `divergent` | **`subgroup_uniform`** | 4-lane quad reduction (`shfl.sync.bfly` with XOR masks 1 and 2) matching `m16n8k16` per-row accumulator lane groups for Tensor Core FlashAttention-2 softmax. |
| `f16ToF32(bits: u32) f32`, `f16ToF32U16(bits: u16) f32` | Same as input | Any | Hardware IEEE-754 binary16 → `f32` conversion (`v_cvt_f32_f16` on AMDGCN, `cvt.f32.f16` on PTX, `as_type<half>` on MSL). |
| `packF16x2(lo: f32, hi: f32) u32` | Same as input | Any | Packs two `f32` values into one packed `f16x2` (`u32`) register via hardware `cvt.rn.f16x2.f32`. |
| `mmaM16N8K16F16(a: MmaFragA, b: MmaFragB, c: MmaAcc4) MmaAcc4` | `divergent` | **`subgroup_uniform`** | Warp-synchronous `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`D = A * B + C`); lowers to `metal::simdgroup_multiply_accumulate` on Apple Metal. |
| `mmaM16N8K16F16InPlace(a0..a3, b0..b1, c0..c3: *f32) void` | — | **`subgroup_uniform`** | Scalar-register variant updating `c0..c3` in place so `ZestSSA` `mem2reg` SROAs every accumulator cleanly into hardware float registers. |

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

### `Buffer(T)` & `Arena`

- **`Buffer(T)`** (compatibility alias `GpuBuffer`): Affine owner for one GPU buffer allocation.
  - `devicePtr() DevicePtr(T)` — 64-bit GPU address of element 0.
  - `mappedSlice() []T` — persistent host mapping (panics if allocated with `host_visible = false`).
  - `byteSize() usize` — total allocated bytes.
  - `deinit(dev: *Device) void` — frees via `dev.freeBuffer(T, self)` and zeroes handle/pointers.
- **`Arena`** (compatibility alias `GpuArena`): O(1) bump suballocator over a single `Buffer(u8)` slab.
  - `init(slab)`, `initAlloc(dev, capacity_bytes, slab_align, usage) !Arena`, `deinit(dev)`.
  - `alloc(T, count) !ArenaSlice(T)`, `allocAligned(T, count, alignment) !ArenaSlice(T)` → returns `.{ .ptr: DevicePtr(T), .host: []T }`.
  - `reset()` — rewinds cursor to 0 (caller must ensure all GPU work referencing previous slices has completed).
  - `bytesUsed()`, `bytesRemaining()`, `capacity()`.

### `Device` & `CmdBuf`

- **Lifecycle & capabilities:** `Device.initSim(alloc, sim_gpu.Options)`, `Device.initVulkan(alloc, vulkan.Options)` (`lib_name = "libvulkan.so.1"`, `prefer_hardware = true`), `deinit()`, `deviceInfo()`, `deviceCaps() schedule.DeviceCaps`.
- **Buffers:**
  - `allocBuffer(T, count, usage) !Buffer(T)`
  - `allocBufferAligned(T, count, min_align, usage) !Buffer(T)`
  - `importHostBuffer(T, host_slice, usage) !Buffer(T)` — imports page-aligned cached host RAM without copying (`VK_EXT_external_memory_host` on Vulkan). **Ownership contract:** caller retains ownership of `host_slice` and must keep it mapped until after `freeBuffer`. **Performance note:** on AMD RADV with `bufferDeviceAddress`, every resident `USERPTR` buffer is re-validated on each `vkQueueSubmit` (~8.8 ms/GiB on Renoir); prefer `/dev/kfd` for multi-GiB zero-copy host weights.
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

## 4. NVIDIA CUDA Driver Runtime (`std.zest.gpu.cuda`)

`lib/std/zest/gpu/cuda.zig` dynamically loads `libcuda.so.1` via `std.DynLib` (`dlopen`) at runtime — zero CUDA Toolkit, zero `nvcc`, zero LLVM, and zero link-time `libcuda` dependency. On Linux, link host binaries with `-lc` so `std.DynLib` uses glibc `dlopen` (required for `libcuda.so.1`'s TLS and `DT_NEEDED` libraries); non-Linux or non-dynamic-libc builds cleanly return `error.CudaDriverUnavailable`.

- **`Error`** (alias `CudaError`): `CudaDriverUnavailable`, `CudaSymbolMissing`, `CudaCallFailed`, `CudaModuleLoadFailed`, `CudaOutOfMemory`, `CudaInvalidDevice`, `InvalidModule`, `InvalidBuffer`, `InvalidArgument`, `LengthMismatch`, `Overflow`.
- **`Device`** (alias `CudaDevice`): Single-threaded / externally synchronized owner of a loaded driver library and primary CUDA context. Must outlive child handles.
  - `Device.init(device_index: i32) Error!Device`, `deinit()`
  - `deviceName() []const u8`, `computeCapability() ComputeCapability`, `deviceCaps() schedule.DeviceCaps` (queries opt-in dynamic shared memory up to `99 KiB` on Ampere/Ada and sets `.nvidia_mma_m16n8k16_f16` on `sm_80+`).
  - `sync() Error!void`, `lastErrorCode() CUresult`, `jitErrorLog() []const u8`, `errorName(code)`, `errorString(code)`.
- **`Buffer(T)`:** Bounds- and overflow-checked typed device allocation (`count <= maxInt(u32)` matching `GlobalSlice.len()`).
  - `alloc(dev, count) Error!Buffer(T)`, `allocInit(dev, data) Error!Buffer(T)`
  - `upload(data) Error!void`, `uploadAt(elem_offset, data) Error!void`, `download(out) Error!void`
  - `devicePtr() u64`, `len() u32`, `byteSize() usize`, `deinit()`
- **`Module`:** In-driver JIT-compiled PTX module.
  - `Module.loadPtx(dev, ptx_z: [:0]const u8) Error!Module` — captures NVIDIA JIT error logs into `dev.jitErrorLog()` on failure.
  - `getFunction(name: [:0]const u8) Error!Function`, `deinit()`
- **`Function`:** Callable `.visible .entry` kernel handle.
  - `setMaxDynamicSharedBytes(bytes: u32) Error!void` — opts `.extern .shared` kernels into `> 48 KiB` dynamic shared memory (up to `99 KiB` on Ampere/Ada).
  - `launch(grid: [3]u32, block: [3]u32, push_const_bytes: []const u8) Error!void`
  - `launchWithShared(grid: [3]u32, block: [3]u32, shared_mem_bytes: u32, push_const_bytes: []const u8) Error!void`
  - `sync() Error!void`
- **`Event`:** Hardware `CUevent` GPU timer (~0.5 µs resolution, isolating kernel execution from host jitter).
  - `Event.init(dev) Error!Event`, `record()`, `sync()`, `elapsedMs(start, end) Error!f32`, `elapsedUs(start, end) Error!f64`, `deinit()`.

---

## 5. Bare-Metal AMD `/dev/kfd` (`std.zest.gpu.kfd`)

`lib/std/zest/gpu/kfd.zig` drives AMD GPUs directly over Linux `/dev/kfd` and DRM render nodes with zero ROCm, HIP, Vulkan, or libc dependencies.

- **Concurrency contract:** `KfdDevice` owns one hardware AQL queue (1024-packet ring) and is **single-threaded / externally synchronized**.
- **Lifecycle:** `KfdDevice.init(alloc) !KfdDevice`, `deinit()`. `dev.topology` (`TopologyInfo`) exposes `cuCount()`, `gfxTargetName(&buf)`, `wave_front_size`, `lds_size_in_kb`, `max_waves_per_simd`. `dev.deviceCaps()` returns `schedule.DeviceCaps`.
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
  - **HSA grid convention:** `grid_xyz` is specified in **total work-items** (threads), not workgroup count (unlike Vulkan `CmdBuf.dispatch` and CUDA `Function.launch`).

---

## 6. Portable Capability Model & Analytical Scheduler (`std.zest.gpu.schedule`)

`lib/std/zest/gpu/schedule.zest` is a pure Core `.zest` (`-fzest`, zero `@import("std")`, zero heap allocation) capability and roofline ranking module using composable enums and integers with zero `bool` configuration fields.

### Core Enums

- **`Backend`:** `.sim`, `.vulkan`, `.kfd`, `.cuda`, `.metal`, `.cpu`.
- **`MatrixUnitKind`:** `.none`, `.nvidia_mma_m16n8k16_f16`, `.amd_wmma_m16n16k16_f16`, `.amd_mfma_m16n16k16_f16`, `.apple_simdgroup_8x8_f16`, `.vulkan_coop_matrix_f16`.
- **`MemoryTopology`:** `.unified_shared_bus`, `.discrete_pcie`, `.unified_high_bw`.
- **`DomainRelation`:** `.same_memory_domain`, `.independent_memory_domains`.
- **`ExecTarget`:** `.auto`, `.gpu_only`, `.cpu_only`, `.hetero_split`.
- **`WorkloadClass`:** `.launch_bound`, `.compute_bound`, `.bandwidth_bound`.
- **`OpProfile`:** `.gemm_f32`, `.gemm_f16`, `.gemv_q4`, `.moe_experts_q4`, `.rmsnorm`, `.elemwise` — method `op.workloadClass(m, n, k) WorkloadClass` classifies ops (`<= 1_000_000` FLOPs → `.launch_bound`; dense GEMM `>= 64^3` → `.compute_bound`; skinny GEMM / Q4 GEMV / MoE / norms → `.bandwidth_bound`).
- **`GemvVariant`:** `.single`, `.dual_gate_up`.
- **`MmaPipelineMode`:** `.sync_scalar`, `.staged2_reg_prefetch`, `.cp_async_ldmatrix`.

### Capability Descriptors & Schedule Types

- **`DeviceCaps`:** `{ backend, arch_id, subgroup_size, cu_count, max_shared_mem_per_wg, max_threads_per_wg, regs_per_cu, l2_cache_bytes, matrix_unit, memory_topology, memory_domain_id }`. Presets: `simDefault()`, `amdGfx90c()`, `nvidiaSm89(sm_count)`, `appleM3()`.
- **`CpuDeviceCaps`:** `{ physical_cores, logical_threads, simd_width_bits, l2_cache_bytes, l3_cache_bytes, memory_topology, memory_domain_id, est_peak_gflops_f32, est_mem_bw_gbps }`. Presets: `ryzen5700g()`, `hostDiscrete(cores, simd_bits)`. Methods: `cpu.domainRelation(gpu) DomainRelation`, `effectivePeakGflopsF32()`, `effectiveMemBwGbps()`.
- **`GemmSchedule`:** `{ bm, bn, bk, tm, tn, smem_pad }`. Methods: `wgX()`, `wgY()`, `threadsPerWg()`, `strideA()`, `strideB()`, `sharedBytesChecked()`, `estRegsPerThread()`, `gridDims(m, n)`, `isFeasible(caps)`, `score(caps, m, n, k)`. Curated bank: `default_gemm_schedules`.
- **`GemvSchedule`:** `{ rows_per_wg, wg_x }`. Methods: `gridX(rows)`, `smemElems(max_subgroups, variant)`, `estRegsPerThread(variant)`, `isFeasible(caps, variant)`, `score(caps, rows, k, variant)`. Curated banks: `default_q4_gemv_schedules`, `default_moe_gate_up_schedules`, `default_moe_down_schedules`.
- **`MmaGemmSchedule`:** `{ bm, bn, bk, warps_m, warps_n, smem_pad_u32, stages, pipeline, split_k }`. Methods: `warpCount()`, `threadsPerWg()`, `warpTileM()`, `warpTileN()`, `mmaM()`, `mmaN()`, `mmaK()`, `sharedBytesChecked()`, `effectiveSharedBytes(caps)` (adds `1,280 B/simdgroup` MSL staging overhead on `.apple_simdgroup_8x8_f16`), `dynamicSharedBytes()`, `gridDims(m, n)`, `isFeasible(caps)`, `score(caps, m, n, k)`. Helper: `swizzleChunk16(chunks_per_row, row, col_c16)`. Curated 32-entry bank: `default_mma_gemm_schedules`.
- **`HeteroPlan`:** `{ target, gpu_share_pct, domain_relation, workload_class, cpu_threads }`. Method: `splitRows(total_rows, align_rows) RowSplit` (`gpu_rows + cpu_rows == total_rows`, aligned to `align_rows`).

### Zero-Allocation Ranking Functions

All rankers sort feasible candidates in descending score order into a caller-owned slice and return the count written:

- `rankGemmSchedules(candidates, caps, m, n, k, out_indices) usize`
- `rankGemvSchedules(candidates, caps, rows, k, variant, out_indices) usize`
- `rankMmaGemmSchedules(candidates, caps, m, n, k, out_indices) usize`
- `rankHeteroPlans(cpu, gpu, op, m, n, k, policy, out_plans) usize`

---

## 7. Atomic Disk-Cached Auto-Tuner (`std.zest.gpu.autotune`)

`lib/std/zest/gpu/autotune.zig` pairs analytical ranking from `schedule.zest` with empirical benchmarking and 3-OS atomic disk persistence (`O_EXCL` temp file + `rename` via `std.Io.Dir`).

- **`Error`:** `NoViableCandidate`, `InvalidCacheDir`, `PathTooLong`, `BufferTooSmall`, `OutOfMemory`.
- **`CacheKey`:** `{ caps: schedule.DeviceCaps, kernel_name: []const u8, m: u32, n: u32, k: u32 }`. Every field of `DeviceCaps` plus `(kernel_name, m, n, k)` is folded into a 64-bit FNV-1a filename suffix so distinct devices never collide.
- **`TunePolicy`:** `.cached` (reuse valid disk entry) or `.force_retune` (ignore disk cache and re-measure).
- **`TuneSource`:** `.tuned` (live measurement) or `.cache_hit` (returned from disk with `trials_run = 0`).
- **`TuneOptions`:** `{ cache_dir: ?[]const u8 = null, io: ?std.Io = null, key: CacheKey, max_trials: usize = 8, policy: TunePolicy = .cached }`.
- **`TuneResult`:** `{ best_idx: usize, best_us: f64, source: TuneSource, trials_run: usize }`.
- **Functions:**
  - `tune(comptime Ctx: type, opts: TuneOptions, candidates: []const usize, ctx: Ctx, bench_fn: *const fn (Ctx, usize) anyerror!f64) Error!TuneResult`
  - `formatCacheKey(out, key) Error![]const u8`
  - `cacheFilePath(allocator, cache_dir, key) Error![]u8`
  - `resolveDefaultCacheDir(out) ?[]const u8` — checks `$ZEST_GPU_CACHE_DIR`, then OS cache directory (`$XDG_CACHE_HOME/zest/gpu-schedules`, `$HOME/Library/Caches/zest/gpu-schedules`, or `$HOME/.cache/zest/gpu-schedules`).

---

## 8. Compute-Graph Fusion & Static Arena Planner (`std.zest.gpu.graph`)

`lib/std/zest/gpu/graph.zest` is a pure Core `.zest` (`-fzest`, zero `@import("std")`, zero heap allocation) fixed-capacity compute-graph optimizer (`max_nodes = 256`, `max_bufs = 256`, `max_inputs = 4`, `max_outputs = 4`, `arena_align = 256`).

- **Enums:**
  - `OpKind`: primitive ops (`matmul`, `gemv_q4`, `rmsnorm`, `residual_add`, `residual_scale`, `rope`, `attention`, `geglu`, `silu`, `mul`, `add`, `copy`, `moe_router`, `moe_expert_gemv`, `lm_head`) and fused super-ops (`fused_residual_rmsnorm`, `fused_triple_rmsnorm`, `fused_ffn_post`, `fused_qkv_proj`, `fused_gate_up_geglu`, `fused_elemwise_chain`).
  - `BufRole`: `.input`, `.weight`, `.output`, `.scratch` (only `.scratch` tensors are aliased in `GpuArena`).
  - `NodeState`: `.active`, `.fused_away`.
  - `ExecHint`: `.auto`, `.gpu_only`, `.cpu_only`, `.hetero_split`.
- **`Graph` methods:**
  - `Graph.init() Graph`
  - `addBuf(size_bytes: u64, role: BufRole) Error!BufId`
  - `addOp(op: OpKind, inputs: []const BufId, outputs: []const BufId, m: u32, n: u32, k: u32) Error!NodeId` — enforces single-producer SSA on `.scratch` buffers and rejects writes to `.input`/`.weight`.
  - `setNodeHint(node_id: NodeId, hint: ExecHint) Error!void`
  - `countBufRefs(buf_id: BufId) u16`, `activeNodeCount() u16`, `verifyAcyclic() Error!void`
  - `fuse() Error!FusionStats` — collapses producer-consumer chains into fused super-ops while checking buffer roles, reference counts, `ExecHint` compatibility, and subgraph convexity (`isConvexSet`).
  - `planMemory() Error!ArenaPlan` — computes deterministic Kahn topological order, derives inclusive `[first_use, last_use]` liveness spans for live `.scratch` buffers, and packs them largest-first via 256-byte-aligned interval coloring (`savings_pct_x10` in tenths of a percent).
  - `verifyArenaPlan() Error!void` — independent `O(N^2)` verification of 256-byte alignment, arena bounds, liveness, and pairwise non-overlap.
- **Helper:** `alignUp256(size_bytes: u64) Error!u64`.

---

## 9. Multi-Threaded SIMD CPU Executor & Hetero Split (`std.zest.gpu.cpu_exec`)

`lib/std/zest/gpu/cpu_exec.zig` provides zero-allocation SIMD CPU kernels compiled by `ZestSSA` (AVX2 on `x86_64`, NEON on `aarch64`, zero fallback) and a concurrent CPU+GPU split coordinator:

- **`detectHostCpuCaps() schedule.CpuDeviceCaps`:** Probes host core/thread count (`std.Thread.getCpuCount()`), compile-time SIMD width (`avx512f`/`avx2`/`neon`/`sse2`), and memory domain (`memory_domain_id = 0`).
- **`gemmF32Rows(a, b, c, m_start, m_count, n, k, num_threads) void`:** Cache-blocked (`KC=84`, `NC=256`, 7-way K unroll) SIMD FMA GEMM over rows `[m_start .. m_start + m_count)` with zero heap allocations (`233 GFLOP/s` on 16t Ryzen 7 5700G).
- **`q4GemvRows(weights_q4, x, y, row_start, row_count, k, num_threads) void`:** Decodes 18-byte/32-weight Q4_0 (`2B f16 scale + 16B nibbles`, zero-point `-8`) with factored `-8.0 * x_sum` and dual FMA accumulators (`k % 32 == 0`).
- **`moeExpertsQ4(experts_q4, expert_ids, x, y, expert_start, expert_count, rows_per_expert, k, num_threads) void`:** Runs Q4_0 GEMV over a contiguous slice of selected MoE experts for independent-domain cold-expert offload.
- **`runHeteroSplit(GpuCtx, plan, total_work, align_work, gpu_ctx, gpu_fn, cpu_ctx, cpu_fn) anyerror!void`:** Partitions work via `plan.splitRows(total_work, align_work)`. Executes inline on CPU (`.cpu_only`), directly on GPU (`.gpu_only`), or concurrently across a spawned CPU thread + calling-thread GPU dispatch (`.hetero_split`) with `defer cpu_thread.join()` ensuring clean error propagation.

---

## 10. Comptime Tile & Swizzle Algebra (`std.zest.gpu.layout`)

`lib/std/zest/gpu/layout.zig` provides CuTe/Mojo-style zero-runtime-overhead memory layout algebra:

- **`Swizzle.init(bits, base, shift)` / `apply(offset) u32`:** XOR bank-swizzle mapping eliminating shared-memory bank conflicts.
- **`Layout(rank)`:** `rowMajor(shape)`, `colMajor(shape)`, `size()`, `cosize()`, `withSwizzle(swizzle)`, `offset(coords)`, `checkedOffset(coords)`, `logicalDivide2D(tile_shape)`, `localPartition2D(thread_shape, tid)`, `bankConflictFactor(...)`, `bankConflictFactorForLanes(...)`.
