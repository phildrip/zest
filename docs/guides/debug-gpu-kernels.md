# Debugging GPU Kernels Deterministically with `SimGpu`

GPU bugs are hard to reproduce on real hardware: an out-of-bounds write can corrupt an unrelated buffer silently, a missing barrier can pass 99 times and fail on the 100th run, and a divergent barrier can hang the GPU until the OS resets the driver.

Zest gives you two layers of deterministic defense before you touch real GPU silicon:

1. **`SimGpu` (`std.zest.gpu.sim_gpu`):** A single-threaded CPU simulator that executes workgroups and threads under deterministic schedules (`.fifo`, `.lifo`, or `.random = seed`) and checks memory, shared-memory races, barriers, and cross-dispatch hazards on every access.
2. **Compile-time uniformity & checked GPU builds:** `ZestSSA` statically rejects divergent barriers at compile time, and `-ODebug` / `-OReleaseSafe` emit predicated bounds, null, and alignment guards in `std.zest.gpu.kernel`.

---

## Hazards Caught by `SimGpu`

| Error | What Triggers It |
|---|---|
| `error.SharedMemoryDataRace` | Two distinct threads in the same workgroup access the same byte of shared memory in the same barrier phase, with at least one write (RAW, WAR, or WAW). Same-thread read-modify-write is allowed. |
| `error.DivergentBarrier` | Only a proper subset of threads in a workgroup calls `d.groupBarrier()`, **or** threads reach textually different `groupBarrier()` call sites (detected via `@returnAddress()`). |
| `error.GpuOutOfBounds` | Global read/write outside a live allocation (or null/unknown address), partial-tail spill past the end of a buffer, or shared-memory access `>= shared_bytes`. |
| `error.GpuUseAfterFree` | Read, write, or copy touching a freed buffer. `SimGpu` never reuses freed synthetic virtual addresses, so stale `DevicePtr`s are always caught. |
| `error.MissingDispatchBarrier` | Two dispatches (or a copy and a dispatch) touch the same buffer with RAW, WAR, or WAW without an intervening `cmd.barrier(scope)` covering that transfer/compute direction. |

---

## Recipe 1: Catching Shared-Memory Races and Divergent Barriers

Because `SimGpu` tracks per-byte read/write phases in shared memory and checks barrier call sites, you can write fast unit tests (`zest test`) that fail deterministically in milliseconds:

```zig
const std = @import("std");
const gpu = std.zest.gpu;
const SimDispatch = gpu.sim_gpu.SimDispatch;

fn rawRaceKernel(d: *SimDispatch) anyerror!void {
    const tid = d.localId().x;
    if (tid == 0) {
        try d.sharedWrite(u32, 0, 42);
    } else if (tid == 1) {
        // Bug: reading slot 0 written by thread 0 without a groupBarrier()!
        _ = try d.sharedRead(u32, 0);
    }
}

fn divergentBarrierKernel(d: *SimDispatch) anyerror!void {
    // Bug: only the first half of the workgroup reaches the barrier.
    if (d.localId().x < d.groupDim().x / 2) {
        try d.groupBarrier();
    }
}

test "SimGpu catches shared-memory RAW race and divergent barrier" {
    const gpa = std.testing.allocator;
    var dev = try gpu.Device.initSim(gpa, .{ .strategy = .fifo });
    defer dev.deinit();

    // 1. Shared-memory RAW race.
    var race_pipe = try dev.createComputePipeline(.{ .sim = .{
        .kernel = rawRaceKernel,
        .workgroup_dim = gpu.DispatchDims.linear(4),
        .shared_bytes = 16,
    } });
    defer dev.destroyPipeline(&race_pipe);

    var cmd1 = try dev.beginCmd();
    defer cmd1.deinit(&dev);
    try cmd1.dispatchBytes(race_pipe, gpu.DispatchDims.linear(1), &.{});
    try dev.endCmd(&cmd1);
    try std.testing.expectError(error.SharedMemoryDataRace, dev.submit(&cmd1));

    // 2. Divergent barrier.
    var div_pipe = try dev.createComputePipeline(.{ .sim = .{
        .kernel = divergentBarrierKernel,
        .workgroup_dim = gpu.DispatchDims.linear(4),
    } });
    defer dev.destroyPipeline(&div_pipe);

    var cmd2 = try dev.beginCmd();
    defer cmd2.deinit(&dev);
    try cmd2.dispatchBytes(div_pipe, gpu.DispatchDims.linear(1), &.{});
    try dev.endCmd(&cmd2);
    try std.testing.expectError(error.DivergentBarrier, dev.submit(&cmd2));
}
```

### Fixing Cross-Dispatch Hazards

If dispatch B reads a buffer written by dispatch A (or written by `cmd.copyBytes`), insert the matching `BarrierScope` between them:

```zig
try cmd.dispatch(write_pipe, grid, write_push);
try cmd.barrier(.compute_to_compute); // omitting this returns error.MissingDispatchBarrier
try cmd.dispatch(read_pipe, grid, read_push);
try cmd.barrier(.compute_to_host);
```

For copies feeding a compute dispatch, use `.transfer_to_compute`; for compute feeding a copy, use `.compute_to_transfer`.

---

## Recipe 2: Fuzzing Thread Interleavings & Replaying with `traceHash()`

A kernel that happens to pass under `.fifo` thread order can still hide a subtle ordering dependency. Run the same test across `.fifo`, `.lifo`, and multiple `.random = seed` schedules, and record `dev.sim.traceHash()`:

```zig
var dev = try gpu.Device.initSim(gpa, .{ .strategy = .{ .random = 42 } });
defer dev.deinit();
// ... run dispatches ...
const hash_run1 = dev.sim.traceHash();
```

`traceHash()` folds every dispatch, global read/write, shared read/write, and barrier into a 64-bit FNV-1a hash:

- **Same seed + same inputs** → identical `traceHash()` across runs and machines.
- **Different seeds** → explores different workgroup and thread interleavings deterministically. When a seed triggers an error or wrong output, pass that exact seed to replay the failure locally.

---

## Recipe 3: Compile-Time Uniformity & Checked `.zest` Kernels

When compiling real `.zest` kernels for SPIR-V 1.6 or AMDGCN `.hsaco`, `ZestSSA` runs a static 4-point uniformity analysis (`grid < group < subgroup < divergent`) before emitting code:

- Calling `gk.Dispatch.barrierWorkgroup()` inside a branch that depends on `localIdX()`, `globalIdX()`, `laneId()`, or `subgroupId()` is rejected with `DivergentWorkgroupBarrier`.
- Calling `gk.Dispatch.barrierSubgroup()`, `subgroupAdd()`, or `subgroupMax()` inside a branch that depends on `laneId()` or `localIdX()` is rejected with `DivergentSubgroupOp`.

To check a kernel with runtime bounds/null/alignment guards enabled, compile with `-ODebug` or `-OReleaseSafe`:

```bash
ZEST_SSA_SPIRV=1 ZEST_SSA_STATS=1 \
  zest build-obj -target spirv64-vulkan-none -OReleaseSafe -fzest \
  -femit-bin=kernel_safe.spv my_kernel.zest
```

In `Debug` and `ReleaseSafe`, `GlobalSlice.load`, `ConstGlobalSlice.load`, and `SharedBuf.load` guard against null addresses, misaligned pointers, `idx >= len`, and `u64` address wraparound by returning `0` (and `store` drops invalid writes) instead of emitting `OpUnreachable` traps. That keeps control flow structured so checked GPU shaders run cleanly on hardware without hanging the driver.

> **Tip:** Inside a checked `.zest` kernel, use wrapping integer arithmetic (`+%`, `*%`, `-%`) after your explicit uniform bounds guard (see `benchmarks/gpu_kernels_src/rmsnorm.zest`) so `-OReleaseSafe` does not inject divergent overflow traps before a workgroup barrier.

---

## Further Reading

- [Your First Safe GPU Kernel](../start/first-gpu-kernel.md)
- [GPU Kernel & Runtime API Reference](../reference/gpu-kernel-api.md)
- [Zero-LLVM GPU Pipeline](../under-the-bonnet/zero-llvm-gpu-pipeline.md)
