# Your First Safe GPU Kernel

This tutorial shows how to write a memory-safe GPU compute kernel in Core Zest (`.zest`), compile it without LLVM, and run it on CPU (`SimGpu`) and on a live GPU (Vulkan 1.2+ or bare-metal AMD `/dev/kfd`).

> **Current GPU backend support (`v0.3.0`):** One Core `.zest` kernel compiles zero-LLVM through `ZestSSA` to **NVIDIA PTX 7.8** (`ZEST_SSA_PTX=1` → `std.zest.gpu.cuda` via `dlopen("libcuda.so.1")`), bare-metal **AMD `/dev/kfd`** (`ZEST_SSA_AMDGCN=1`, `gfx90c`), **Apple Metal MSL 2.4** (`ZEST_SSA_MSL=1`, codegen verified via `clang++-17 -Werror` + 128-thread `std::barrier<>` parity), and **Vulkan 1.2+** (`ZEST_SSA_SPIRV=1`, `PhysicalStorageBuffer64`), alongside **`SimGpu`** deterministic CPU simulation.

---

## Background in One Paragraph

A GPU runs thousands of small parallel threads (**work-items** or **lanes**) grouped into **workgroups** (for example, 64 threads per workgroup). Instead of passing arrays through complex descriptor tables and binding slots, Zest uses a flat "no graphics API" model:

- Each buffer has a 64-bit GPU address.
- Your kernel receives one small `extern struct` of arguments (called **push constants** on Vulkan or **kernargs** on AMD KFD, up to 128 bytes) containing length-tagged slices (`ConstGlobalSlice`, `GlobalSlice`) and scalars.
- Inside a `.zest` kernel, `std.zest.gpu.kernel` wraps all low-level GPU pointers and built-ins so user code never touches `@ptrFromInt`, raw `[*]T` pointers, `@extern`, or `addrspace(...)`.

---

## Step 1: Write a Core `.zest` SAXPY Kernel

SAXPY computes `y[i] = a * x[i] + y[i]` across two `f32` arrays. Create `saxpy.zest`:

```zig
const gk = @import("std").zest.gpu.kernel;

const SaxpyPush = extern struct {
    x: gk.ConstGlobalSlice(f32),
    y: gk.GlobalSlice(f32),
    a: f32,
    n: u32,
};

const pc = gk.PushRoot(SaxpyPush, "pc");

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const idx = gk.Dispatch.globalIdX();
    const n = pc.field("n");
    const x = pc.field("x");
    const y = pc.field("y");
    const bad = (@intFromBool(idx >= n) | @intFromBool(n > x.length()) | @intFromBool(n > y.length())) != 0;
    if (bad) return;
    const a = pc.field("a");
    y.store(idx, a * x.load(idx) + y.load(idx));
}
```

What each piece guarantees:

- **`ConstGlobalSlice(f32)` / `GlobalSlice(f32)`:** 16-byte padding-free slices (`addr: u64`, `len: u32`, `_pad: u32`). Core Zest blocks `.init`, literal construction, field access, and `@bitCast` inside `.zest`, so a kernel can only obtain slices from `PushRoot.field(...)` and cannot forge addresses or strip `const`.
- **`PushRoot(SaxpyPush, "pc")`:** Verifies at compile time that `SaxpyPush` is an `extern struct`, has zero implicit padding, contains only global slices or 32/64-bit scalars, and fits within Vulkan's guaranteed 128-byte push-constant limit (`16 + 16 + 4 + 4 = 40` bytes here).
- **Checked vs fast builds:** In `Debug` and `ReleaseSafe`, `load`/`store` emit predicated bounds, null, alignment, and overflow checks (invalid reads return `0`; invalid writes are dropped instead of emitting undefined-behavior traps). In `ReleaseFast`, those guards compile away completely.

---

## Step 2: Compile Without LLVM

Compile `saxpy.zest` directly through `-fzest -> AIR -> ZestSSA -> gpu_uniformity`:

```bash
# SPIR-V 1.6 (for Vulkan 1.2+ with PhysicalStorageBuffer64)
ZEST_SSA_SPIRV=1 ZEST_SSA_STATS=1 \
  zest build-obj -target spirv64-vulkan-none -OReleaseFast -fzest \
  -femit-bin=saxpy.spv saxpy.zest

# Bare-metal AMD GCN5 / Vega (gfx90c) ELF64 .hsaco (for /dev/kfd)
ZEST_SSA_AMDGCN=1 ZEST_SSA_STATS=1 \
  zest build-obj -target spirv64-vulkan-none -OReleaseFast -fzest \
  -femit-bin=saxpy.hsaco saxpy.zest
```

With `ZEST_SSA_STATS=1`, `stderr` confirms that `ZestSSA` compiled the kernel directly without falling back to LLVM:

- SPIR-V: `ZEST_SSA compiled (spirv): saxpy.main (blocks=..., words=..., push=40, wg=64x1x1)`
- AMDGCN: `ZEST_SSA compiled (amdgcn): saxpy.main (blocks=..., code=...B, vgpr=..., sgpr=..., lds=0B, push=40, wg=64x1x1)`

You can also check the kernel in `-OReleaseSafe` or `-ODebug` with the same command to verify checked-mode bounds guards compile cleanly.

---

## Step 3: Verify on CPU with `SimGpu`

Before running on GPU hardware, test your host dispatch math, buffer layout, and barriers on CPU using `std.zest.gpu.Device.initSim`. Because host GPU runtimes map raw hardware memory and FFI loaders, the host harness lives in a small `.zig` boundary file while your actual GPU kernels stay in checked `.zest` files.

Create `saxpy_sim_test.zig`:

```zig
const std = @import("std");
const gpu = std.zest.gpu;

const SaxpyPush = extern struct {
    x_ptr: gpu.DevicePtr(f32),
    y_ptr: gpu.DevicePtr(f32),
    a: f32,
    n: u32,
};

fn simSaxpyKernel(d: *gpu.sim_gpu.SimDispatch) anyerror!void {
    const pc = d.pushAs(SaxpyPush);
    const gid = d.globalId().x;
    if (gid >= pc.n) return;

    const x_val = try d.read(f32, pc.x_ptr.offset(gid));
    const y_val = try d.read(f32, pc.y_ptr.offset(gid));
    try d.write(f32, pc.y_ptr.offset(gid), pc.a * x_val + y_val);
}

test "saxpy on deterministic SimGpu" {
    const gpa = std.testing.allocator;
    var dev = try gpu.Device.initSim(gpa, .{ .strategy = .{ .random = 42 } });
    defer dev.deinit();

    const n: u32 = 128;
    var x_buf = try dev.allocBuffer(f32, n, .{});
    defer x_buf.deinit(&dev);
    var y_buf = try dev.allocBuffer(f32, n, .{});
    defer y_buf.deinit(&dev);

    for (x_buf.mappedSlice(), y_buf.mappedSlice(), 0..) |*xv, *yv, i| {
        xv.* = @floatFromInt(i);
        yv.* = 1.0;
    }

    var pipe = try dev.createComputePipeline(.{ .sim = .{
        .kernel = simSaxpyKernel,
        .workgroup_dim = gpu.DispatchDims.linear(64),
        .push_const_size = @sizeOf(SaxpyPush),
    } });
    defer dev.destroyPipeline(&pipe);

    var cmd = try dev.beginCmd();
    defer cmd.deinit(&dev);

    const push: SaxpyPush = .{
        .x_ptr = x_buf.devicePtr(),
        .y_ptr = y_buf.devicePtr(),
        .a = 2.0,
        .n = n,
    };
    try cmd.dispatch(pipe, gpu.DispatchDims.linear((n + 63) / 64), push);
    try cmd.barrier(.compute_to_host);
    try dev.endCmd(&cmd);

    const ticket = try dev.submit(&cmd);
    try dev.awaitTimeline(ticket);

    for (y_buf.mappedSlice(), 0..) |yv, i| {
        const expected: f32 = 2.0 * @as(f32, @floatFromInt(i)) + 1.0;
        try std.testing.expectApproxEqAbs(expected, yv, 1e-5);
    }
}
```

Run it with:

```bash
zest test saxpy_sim_test.zig
```

---

## Step 4: Dispatch `saxpy.spv` on Live Vulkan 1.2+

To run the compiled `saxpy.spv` from Step 2 on a real Vulkan 1.2+ GPU, switch `Device.initSim` to `Device.initVulkan`, load the SPIR-V `[]const u32` words, and pass the exact `SaxpyPush` layout matching `saxpy.zest` (with `gk.ConstGlobalSlice(f32)` and `gk.GlobalSlice(f32)`):

```zig
const gk = std.zest.gpu.kernel;

const SaxpyPush = extern struct {
    x: gk.ConstGlobalSlice(f32),
    y: gk.GlobalSlice(f32),
    a: f32,
    n: u32,
};

var dev = try gpu.Device.initVulkan(gpa, .{ .prefer_hardware = true });
defer dev.deinit();

var pipe = try dev.createComputePipeline(.{ .spirv = .{
    .words = spv_words, // 32-bit little-endian words read from saxpy.spv
    .entry_point = "main",
    .push_const_size = @sizeOf(SaxpyPush),
} });
defer dev.destroyPipeline(&pipe);

const push: SaxpyPush = .{
    .x = gk.ConstGlobalSlice(f32).init(x_buf.devicePtr().addr, n),
    .y = gk.GlobalSlice(f32).init(y_buf.devicePtr().addr, n),
    .a = 2.0,
    .n = n,
};
try cmd.dispatch(pipe, gpu.DispatchDims.linear((n + 63) / 64), push);
```

On supported AMD Linux APUs/GPUs (`gfx90c`), you can also load `saxpy.hsaco` directly on bare-metal `/dev/kfd` with `std.zest.gpu.kfd.KfdDevice.loadHsaco` — note that HSA AQL dispatches take total work-items (`grid_xyz = .{ n_padded, 1, 1 }`) rather than workgroup count.

---

## Next Steps

- Catch shared-memory races and divergent barriers before touching silicon: [Debugging GPU Kernels with `SimGpu`](../guides/debug-gpu-kernels.md)
- Capture hardware Wave64 traces and Perfetto timelines: [Your First Zero-Sync GPU Trace](first-gpu-trace.md)
- Read the complete kernel and runtime contracts: [GPU Kernel & Runtime API Reference](../reference/gpu-kernel-api.md)
- Understand how the zero-LLVM GPU compiler works: [Zero-LLVM GPU Pipeline](../under-the-bonnet/zero-llvm-gpu-pipeline.md)
