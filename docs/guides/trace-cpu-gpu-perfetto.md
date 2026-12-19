# Profiling CPU+GPU Workloads in Perfetto

When a GPU workload is slower than expected, zooming straight into individual wave instructions wastes time. Use a **macro-first** workflow with `std.zest.gpu.trace`: check host bubbles first, then memory bandwidth, then CU/wave occupancy and tail imbalance.

---

## Step 1: Check Host-to-GPU Bubbles & Flow Arrows

Open the exported `.perfetto.json` in `https://ui.perfetto.dev` and inspect the top two process groups first:

- **`Host (CPU)` (`pid=1`)** vs **`GPU Dispatches` (`pid=2`)**
- **Flow arrows (`ph:"s"` → `ph:"f"`):** Every dispatch with `t_enqueue_ns > 0` draws an arrow from the host enqueue timestamp to the GPU dispatch start.

Look at two numbers from `writeSummaryTable` / `writeSummaryJson`:

- **`gpu_active_pct` / `gpu_bubble_ns`:** If `gpu_bubble_ns` is a large share of `total_gpu_span_ns`, the GPU is sitting idle waiting for the host to enqueue packets, ring doorbells, or finish CPU post-processing.
- **`queue_wait_us`** (in each `pid=2` dispatch slice's `args`):
  - High `queue_wait_us` with 100% GPU busy means the host is safely ahead of the GPU (good pipelining).
  - Near-zero `queue_wait_us` paired with visible gaps between `pid=2` bars means the host is starving the GPU — batch more packets per `KfdDevice.ringDoorbell()`, move CPU work off the critical path, or eliminate unnecessary `submitAndWait` stalls.

Make sure `ClockCalib.anchor(gpu_origin_ticks, host_origin_ns)` is called so host spans and GPU bars share one aligned timeline (for example, anchor the earliest drained wave's `t_start` against the dispatch's `t_submit_ns`).

---

## Step 2: Compare Achieved Bandwidth Against the Roofline

Most memory-bound kernels (GEMV, RMSNorm, elementwise activations, residual adds) are limited by memory bandwidth rather than ALU throughput.

`TraceSession.summarize` computes exact decimal bandwidth for every kernel:

```text
bw_gbs = total_bytes / total_gpu_ns   (bytes per nanosecond == decimal GB/s)
```

Pass accurate `bytes_moved` (bytes read + bytes written across global memory) in `DispatchMeta`, then compare `KernelSummary.bw_gbs` against your hardware's measured memory ceiling:

- **Example (Ryzen 7 5700G APU, dual-channel DDR4):** Peak practical GPU memory bandwidth is ~45–50 GB/s. A 262k-vocab Q4 LM head achieving `42.66 GB/s` is already near the roofline; optimizing ALU instructions inside it will barely move wall time, whereas shrinking weight bytes or fusing adjacent memory passes will.
- **Far below the ceiling (e.g., 5–15 GB/s on a large tensor):** Check Step 3 — the kernel is likely occupancy-starved, running on too few CUs, or uncoalesced.

---

## Step 3: Inspect CU/SIMD Concurrency, Occupancy & Tail Imbalance

Look at the `GPU Counters` (`pid=4`) tracks (`Active Waves`, `Active CUs`), the `GPU Wave64 (CU/SIMD/Wave)` (`pid=3`) swimlanes, and the per-kernel columns in `writeSummaryTable`:

| Signal | What It Means | What to Check |
|---|---|---|
| `unique_cus` < hardware CU count | Dispatch grid has too few workgroups to fill the GPU. | Increase grid parallelism (for example, split-K reduction or more output tiles per row). |
| Low `max_concurrent_waves` across all CUs | Register or LDS pressure is capping waves per SIMD. | Recompile with `ZEST_SSA_STATS=1` and inspect `vgpr=`, `sgpr=`, and `lds=`. On `gfx90c` (256 VGPRs per SIMD, up to 10 waves/SIMD), crossing 64 or 128 VGPRs cuts occupancy sharply. |
| High `tail_ratio` (`> 1.3x`) | Most waves finish early while a few straggler waves drag out the dispatch span (`sum(dispatch_span) / sum(ideal_balanced_span)`). | Check `pid=3` wave bars at the right edge of the dispatch: uneven work per workgroup, quantized wave remainder (e.g. 9 workgroups on 8 CUs), or divergent loops. |
| Overlapping bars across `GPU Queue 0`, `GPU Queue 1`, ... | Independent non-barrier dispatches are overlapping on the GPU. | Expected when `barrier = false` on `KfdDevice.enqueueScoped`. If two dependent dispatches overlap, you are missing a barrier. |

---

## Step 4: Keep Captures Fast and Bounded

Full Wave64 traces over long runs can produce millions of wave records. Keep capture overhead under 1% and Perfetto files quick to load:

1. **Capture targeted windows using `trace_ptr = 0`:**
   The compiler-injected epilogue checks `if (trace_ptr == 0) skip`. For warm-up iterations or non-captured tokens, pass `KernargTrailer{ .trace_ptr = 0, ... }` — the GPU executes zero trace memory stores while keeping the exact same `.hsaco` binary.
2. **Pre-reserve host buffers before opening the GPU hot loop:**
   Call `try sess.reserve(n_dispatches, n_host_spans, n_waves)` and intern all kernel/host names up front so hot-path recording allocates zero memory and never triggers `munmap()` while a `/dev/kfd` PASID is open.
3. **Close `KfdDevice` before exporting JSON:**
   Call `dev.deinit()` before `summarize()` and `writePerfettoJson()` so temporary sorting and JSON buffers can allocate and free freely, and unmap `USERPTR` ring pages strictly after `dev.deinit()`.
4. **Tune `PerfettoOptions` caps for large traces:**

```zig
try sess.writePerfettoJson(gpa, &writer, .{
    .max_wave_events = 25_000,    // cap pid=3 Wave64 bars (default: 50_000)
    .emit_waves = true,           // set false for ultra-compact dispatch + counter overview
    .emit_counters = true,        // pid=4 Active Waves / Active CUs sweep-line tracks
    .emit_flows = true,           // host -> GPU flow arrows
    .max_counter_events = 10_000, // monotonic downsampling cap (default: 20_000)
});
```

Setting `.emit_waves = false` keeps `pid=1` (Host), `pid=2` (GPU Dispatches), flow arrows, and `pid=4` (Active Waves / Active CUs) while cutting JSON size by an order of magnitude — ideal for multi-second macro captures before zooming into one iteration with `.emit_waves = true`.

---

## Further Reading

- [Your First Zero-Sync GPU Trace](../start/first-gpu-trace.md)
- [GPU Trace API Reference](../reference/gpu-trace.md)
- [Zero-Sync Wave64 Tracing](../under-the-bonnet/zero-sync-wave-tracing.md)
