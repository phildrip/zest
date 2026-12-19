# Your First Zero-Sync GPU Trace

This tutorial shows how to capture CPU and GPU Wave64 execution timelines with `std.zest.gpu.trace`, print a CLI bottleneck summary, and export a Chrome Trace / Perfetto JSON file for `ui.perfetto.dev`.

---

## What Is Being Measured?

On AMD GPUs (`gfx90c`), work-items execute in lockstep groups of 64 lanes called **Wave64** waves, scheduled across **Compute Units (CUs)** and their **SIMD** pipelines.

Traditional GPU profilers insert extra barriers or host waits to read timestamps, which distorts fast workloads. Zest's `std.zest.gpu.trace` takes a different approach:

- When compiled with `ZEST_SSA_AMDGCN_TRACE=1`, the compiler injects a small scalar prologue (`s_memrealtime` + `HW_REG_HW_ID`) and epilogue store into each kernel.
- Each wave writes one 32-byte `WaveRecord` directly into its own pre-assigned slot in a host-visible UMA ring buffer — no atomics, no extra AQL barriers, and no extra completion waits.
- `TraceSession` (itself written in `-fzest`-verified Core `.zest` in `lib/std/zest/gpu/trace.zest`) correlates host spans, dispatch metadata, and hardware wave records offline after your normal completion signal returns.

---

## Step 1: Compile a Kernel With Wave Tracing Enabled

To instrument an AMDGCN `.hsaco` kernel, add `ZEST_SSA_AMDGCN_TRACE=1` alongside `ZEST_SSA_AMDGCN=1`:

```bash
ZEST_SSA_AMDGCN=1 ZEST_SSA_AMDGCN_TRACE=1 \
  zest build-obj -target spirv64-vulkan-none -OReleaseFast -fzest \
  -femit-bin=saxpy.hsaco benchmarks/gpu_kernels_src/saxpy.zest
```

The compiled kernel expects a 24-byte `std.zest.gpu.trace.KernargTrailer` appended at `std.mem.alignForward(usize, push_const_size, 8)` in the kernarg buffer:

- `trace_ptr: u64` — GPU address of the `WaveRecord` ring (`0` disables trace writes dynamically for that dispatch with zero faults)
- `base_slot: u32` — starting `WaveRecord` index for this dispatch
- `dispatch_id: u32` — ID returned by `TraceSession.recordDispatch(...)`
- `grid_x: u32` — number of workgroups along X (for 2D `wg_id = wg_x + wg_y * grid_x`)
- `waves_per_wg: u32` — `ceil(workgroup_size_x / 64)`

---

## Step 2: Record, Summarize, and Export in Core `.zest`

The Core `.zest` test below creates a `TraceSession`, records a host span and two GPU dispatches, drains hardware `WaveRecord`s, formats the CLI bottleneck table, and generates Perfetto JSON. It runs on any machine without needing GPU hardware.

Create `trace_demo.zest`:

```zig
const std = @import("std");
const trace = std.zest.gpu.trace;

fn packHwId(cu: u32, simd: u32, wave: u32) u32 {
    return (wave & 0xf) | ((simd & 0x3) << 4) | ((cu & 0xf) << 8);
}

test "capture and summarize a CPU+GPU trace" {
    const gpa = std.testing.allocator;

    // 1. Calibrate GPU s_memrealtime ticks (100 MHz on gfx90c) to host nanoseconds.
    var calib = trace.ClockCalib.measureOrDefault(100_000_000);
    calib.anchor(1000, 10_000);

    var sess = trace.TraceSession.init(gpa, calib);
    defer sess.deinit();
    try sess.reserve(16, 16, 64);

    // 2. Intern names once upfront (zero heap strings on the hot path).
    const k_gemv = try sess.internName("q4_gemv");
    const k_norm = try sess.internName("rmsnorm");
    const h_prep = try sess.internName("host_enqueue");

    // 3. Record host work and GPU dispatch metadata.
    try sess.recordHostSpan(.{
        .name_id = h_prep,
        .kind = 1,
        .lane_id = 0,
        .bytes = 4096,
        .t_start_ns = 9_000,
        .t_end_ns = 9_800,
    });

    const d0 = try sess.recordDispatch(.{
        .name_id = k_gemv,
        .layer_idx = 0,
        .grid_x = 192,
        .wg_size_x = 64,
        .base_slot = 0,
        .wave_count = 3,
        .bytes_moved = 1_000_000,
        .t_enqueue_ns = 9_500,
        .t_submit_ns = 9_800,
    });
    const d1 = try sess.recordDispatch(.{
        .name_id = k_norm,
        .layer_idx = 0,
        .grid_x = 64,
        .wg_size_x = 64,
        .base_slot = 3,
        .wave_count = 1,
        .bytes_moved = 20_000,
        .t_enqueue_ns = 9_700,
        .t_submit_ns = 9_800,
    });

    // 4. After the normal completion signal returns, drain written WaveRecords.
    //    (On live /dev/kfd this slice is your registered USERPTR ring buffer.)
    const ring = [_]trace.WaveRecord{
        .{ .dispatch_id = d0, .wg_id = 0, .hw_id = packHwId(0, 0, 1), .wave_in_wg = 0, .t_start = 1000, .t_end = 2000 },
        .{ .dispatch_id = d0, .wg_id = 1, .hw_id = packHwId(0, 1, 2), .wave_in_wg = 0, .t_start = 1000, .t_end = 1500 },
        .{ .dispatch_id = d0, .wg_id = 2, .hw_id = packHwId(3, 0, 0), .wave_in_wg = 0, .t_start = 1000, .t_end = 2000 },
        .{ .dispatch_id = d1, .wg_id = 0, .hw_id = packHwId(1, 0, 0), .wave_in_wg = 0, .t_start = 2500, .t_end = 3000 },
    };
    const drained = try sess.drainWaves(&ring);
    try std.testing.expectEqual(@as(usize, 4), drained);

    // 5. Summarize offline and print the CLI table.
    var summary = try sess.summarize(gpa);
    defer summary.deinit(gpa);

    var table = std.Io.Writer.Allocating.init(gpa);
    defer table.deinit();
    try sess.writeSummaryTable(&table.writer, &summary);
    std.debug.print("\n{s}\n", .{table.written()});

    // 6. Export Chrome Trace / Perfetto JSON (write to a file to inspect in ui.perfetto.dev).
    var perfetto = std.Io.Writer.Allocating.init(gpa);
    defer perfetto.deinit();
    try sess.writePerfettoJson(gpa, &perfetto.writer, .{
        .max_wave_events = 50_000,
    });
    try std.testing.expect(perfetto.written().len > 0);
}
```

Run it:

```bash
zest test trace_demo.zest
```

---

## Step 3: Reading the CLI Summary

`writeSummaryTable` prints one row per kernel sorted by total GPU time, followed by global busy/bubble totals:

```text
------------------------------------------------------------------------------------------------
  Kernel                    Disp   GPU ms  Share    GB/s    Waves  Avg/Pk  CUs   Tail
------------------------------------------------------------------------------------------------
  q4_gemv                      1    0.010  66.7%   100.0        3  2.5/3     2  1.20x
  rmsnorm                      1    0.005  33.3%     4.0        1  1.0/1     1  1.00x
------------------------------------------------------------------------------------------------
  GPU Span: 0.020 ms | Busy: 0.015 ms (75.0%) | Bubble: 0.005 ms (25.0%)
  Peak    : 3 concurrent waves | 2 active CUs (3 unique CUs) | 4 waves across 2 dispatches
------------------------------------------------------------------------------------------------
```

Key columns to read first:

- **`GPU ms` & `Share`:** Exact wall-time span of each kernel from earliest wave start to latest wave end.
- **`GB/s`:** Achieved decimal bandwidth (`bytes_moved / total_gpu_ns`). Compare this against your hardware's memory bandwidth ceiling.
- **`Avg/Pk` & `CUs`:** Average vs peak concurrent waves and how many unique Compute Units the kernel used.
- **`Tail`:** Tail imbalance ratio (`sum(dispatch_span) / sum(ideal_balanced_span)`). `1.00x` means every wave finished together; `> 1.3x` means straggler waves are holding up the dispatch.
- **`Busy` vs `Bubble`:** Merged GPU active time vs idle gaps between dispatches.

---

## Step 4: Inspecting in Perfetto

Write `perfetto.written()` to a `.json` file (for example `trace.perfetto.json`) and drag-and-drop it into `https://ui.perfetto.dev` (runs locally in your browser):

- **`Host (CPU)` (`pid=1`):** Host spans (`HostSpan`) aligned with the GPU clock.
- **`GPU Dispatches` (`pid=2`):** Packed `GPU Queue 0..N` bars with flow arrows from host enqueue to GPU start and per-dispatch `gb_s`, `queue_wait_us`, `waves`, and `cus` metadata.
- **`GPU Wave64 (CU/SIMD/Wave)` (`pid=3`):** Individual hardware wave slots (`CU{gcu} SIMD{simd} W{wave_id}`).
- **`GPU Counters` (`pid=4`):** Derived sweep-line `Active Waves` and `Active CUs` graphs over time.

---

## Next Steps

- Learn the macro-first profiling workflow for real workloads: [Profiling CPU+GPU Traces in Perfetto](../guides/trace-cpu-gpu-perfetto.md)
- Read every struct layout and option: [GPU Trace API Reference](../reference/gpu-trace.md)
- Understand how the compiler emits zero-sync wave tracing: [Zero-Sync Wave64 Tracing](../under-the-bonnet/zero-sync-wave-tracing.md)
