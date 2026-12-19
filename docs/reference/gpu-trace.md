# GPU Trace Reference (`std.zest.gpu.trace`)

Exact binary layouts, APIs, environment variables, and Perfetto track schema for `lib/std/zest/gpu/trace.zest` (a `-fzest`-verified Core `.zest` module).

---

## Compiler Environment Variables

| Variable | Effect |
|---|---|
| `ZEST_SSA_AMDGCN=1` | Compile single-entry `spirv64-vulkan-none` compute kernels directly to native AMD `gfx90c` ELF64 `.hsaco` without LLVM. Cannot be combined with `ZEST_SSA_SPIRV=1`. |
| `ZEST_SSA_AMDGCN_TRACE=1` | Combined with `ZEST_SSA_AMDGCN=1`, injects the zero-sync Wave64 trace prologue (`s_memrealtime`, `HW_REG_HW_ID`) and epilogue (`global_store_dwordx4 glc`) and extends `.kd` `kernarg_size` by the aligned 24-byte `KernargTrailer`. Requires 1D workgroups (`workgroup_size.y == 1` and `.z == 1`). |
| `ZEST_SSA_STATS=1` | Prints `vgpr=`, `sgpr=`, `lds=`, `code=`, and `push=` telemetry on `stderr` for each compiled kernel. |

---

## ABI Data Structures (Exact Layouts)

All four structs are `extern struct`s with compile-time layout assertions matching `src/zest_ssa/arch/amdgcn/emit_amdgcn.zig`.

### `KernargTrailer` (24 bytes, `kernarg_trailer_bytes == 24`)

Appended at `trace_off = std.mem.alignForward(usize, push_const_size, 8)` in the kernarg buffer when a kernel is compiled with `ZEST_SSA_AMDGCN_TRACE=1`:

| Offset | Field | Type | Meaning |
|---:|---|---|---|
| `+0` | `trace_ptr` | `u64` | GPU virtual address of the `WaveRecord` ring. **`0` disables trace writes cleanly** with zero memory accesses or faults. |
| `+8` | `base_slot` | `u32` | Starting `WaveRecord` index in the ring for this dispatch. |
| `+12` | `dispatch_id` | `u32` | Dispatch index returned by `TraceSession.recordDispatch`. |
| `+16` | `grid_x` | `u32` | Grid width in **workgroups** along X (used to compute `wg_id = wg_x + wg_y * grid_x`). |
| `+20` | `waves_per_wg` | `u32` | Waves per workgroup (`ceil(workgroup_size_x / 64)`). |

Each wave writes to ring index:

```text
slot = base_slot + (wg_x + wg_y * grid_x) * waves_per_wg + wave_in_wg
```

### `WaveRecord` (32 bytes, 8-byte aligned)

Written once per wave by lane 0 in the compiler-injected epilogue:

| Offset | Field | Type | Meaning |
|---:|---|---|---|
| `+0` | `dispatch_id` | `u32` | Matches `KernargTrailer.dispatch_id`. |
| `+4` | `wg_id` | `u32` | Linear workgroup ID (`wg_x + wg_y * grid_x`). |
| `+8` | `hw_id` | `u32` | Raw `HW_REG_HW_ID` snapshot captured in prologue. |
| `+12` | `wave_in_wg` | `u32` | `0` for `<= 64`-thread workgroups, else `local_id_x >> 6`. |
| `+16` | `t_start` | `u64` | Prologue `s_memrealtime` 64-bit tick count. |
| `+24` | `t_end` | `u64` | Epilogue `s_memrealtime` 64-bit tick count. |

Helper methods on `WaveRecord`:
- `isEmpty() bool` — `t_start == 0 and t_end == 0` (unwritten ring slot).
- `waveId() u32` — `hw_id[3:0]` (wave slot `0..15` within SIMD).
- `simdId() u32` — `hw_id[5:4]` (SIMD `0..3` within CU).
- `pipeId() u32` — `hw_id[7:6]` (hardware ACE/pipe index).
- `cuId() u32` — `hw_id[11:8]` (CU index within shader array).
- `shId() u32` — `hw_id[12]` (shader array within shader engine).
- `seId() u32` — `hw_id[14:13]` (shader engine index).
- `globalCuId() u32` — `((seId() * 2 + shId()) * 16) + cuId()` (flat CU ID `0..127`).

### `DispatchMeta` (48 bytes, 8-byte aligned)

Host-side metadata recorded once per GPU dispatch:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name_id` | `u16` | — | Interned ID from `TraceSession.internName`. |
| `flags` | `u16` | `0` | Caller-defined dispatch flags. |
| `layer_idx` | `i16` | `-1` | Optional model layer or stage index (`-1` if unused). |
| `grid_y` | `u16` | `1` | Y grid extent (reported in Perfetto `args.grid`). |
| `grid_x` | `u32` | — | X grid extent. |
| `wg_size_x` | `u32` | — | Workgroup size along X. |
| `base_slot` | `u32` | — | Starting `WaveRecord` slot in the ring. |
| `wave_count` | `u32` | — | Expected total waves for this dispatch. |
| `bytes_moved` | `u64` | `0` | Total global bytes read + written (used for decimal GB/s roofline). |
| `t_enqueue_ns` | `u64` | `0` | Host timestamp when packet was enqueued (emits Perfetto flow arrow if `> 0`). |
| `t_submit_ns` | `u64` | `0` | Host timestamp when doorbell was rung (used for `queue_wait_us`). |

### `HostSpan` (32 bytes, 8-byte aligned)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name_id` | `u16` | — | Interned ID from `TraceSession.internName`. |
| `kind` | `u16` | `0` | Caller-defined category tag. |
| `lane_id` | `u32` | `0` | Perfetto `tid` under `pid=1` (`Host (CPU)`). |
| `bytes` | `u64` | `0` | Optional bytes processed (shown in Perfetto `args.bytes`). |
| `t_start_ns` | `u64` | — | Host start timestamp in nanoseconds. |
| `t_end_ns` | `u64` | — | Host end timestamp in nanoseconds. |

---

## Clock Calibration (`ClockCalib`)

Converts GPU `s_memrealtime` ticks to host-aligned nanoseconds using overflow-safe `u128` arithmetic:

- `ClockCalib.default_gfx90c_hz: u64 = 100_000_000` (100 MHz, 10 ns/tick).
- `ClockCalib.measureOrDefault(freq_hz_override: ?u64) ClockCalib` — defaults to `100_000_000` Hz if `null` or `0`.
- `anchor(self: *ClockCalib, gpu_origin_ticks: u64, host_origin_ns: u64) void` — aligns `gpu_origin_ticks` with `host_origin_ns`.
- `deltaTicksToNs(self: ClockCalib, dt: u64) u64` — saturating `u128` tick-delta conversion.
- `ticksToNs(self: ClockCalib, ticks: u64) u64` — maps an absolute GPU tick count to aligned host nanoseconds (saturating addition/subtraction).

---

## `TraceSession`, `TraceSummary`, `KernelSummary` & `PerfettoOptions`

### Ownership & Thread-Safety Contract

- `TraceSession` and `TraceSummary` are **Core Zest affine owners** (`deinit` consumes `self` by value).
- `TraceSession` is **single-threaded / externally synchronized**.
- Interned names live in one flat byte slab (`name_bytes` + `name_spans`), so `nameOf(name_id)` borrows from `self` and is valid only until the next `internName` or `deinit`.
- **KFD PASID rule:** Call `reserve(...)` and intern all names *before* GPU execution so hot-path recording performs zero allocations or `munmap()` calls while `/dev/kfd` is open. Close `KfdDevice` before calling `summarize` / `writePerfettoJson` if those allocate large temporary buffers.

### `TraceSession` Methods

| Method | Signature | Description |
|---|---|---|
| `init` | `(gpa: Allocator, calib: ClockCalib) TraceSession` | Initializes an empty trace collector. |
| `deinit` | `(self: TraceSession) void` | Consumes the session by value and frees all buffers. |
| `reserve` | `(*TraceSession, n_dispatches, n_host_spans, n_waves) !void` | Pre-allocates backing storage for zero-allocation hot-path recording. |
| `internName` | `(*TraceSession, name: []const u8) !u16` | Deduplicates `name` into the flat slab and returns its `u16` ID (`error.TooManyNames` above `65535` names — valid IDs `0..65534` — or `4 GiB` bytes). |
| `nameOf` | `(*const TraceSession, name_id: u16) []const u8` | Resolves `name_id` (returns `"<unknown>"` if out of range). |
| `recordDispatch` | `(*TraceSession, meta: DispatchMeta) !u32` | Appends `meta` and returns its monotonic `dispatch_id`. |
| `recordHostSpan` | `(*TraceSession, span: HostSpan) !void` | Appends a host span. |
| `drainWaves` | `(*TraceSession, records: []const WaveRecord) !usize` | Copies all non-empty (`!rec.isEmpty()`) records from UMA memory; returns count added. Never issues GPU barriers or waits. |
| `summarize` | `(*const TraceSession, allocator: Allocator) !TraceSummary` | Runs merged-interval busy/bubble analysis and O(W log W) sweep-line concurrency across all valid waves (`t_start != 0 and t_end >= t_start`). Kernels are sorted descending by `total_gpu_ns`. |
| `writeSummaryTable` | `(*const TraceSession, writer: *std.Io.Writer, summary: *const TraceSummary) !void` | Formats the compact CLI bottleneck table. |
| `writeSummaryJson` | `(*const TraceSession, writer: *std.Io.Writer, summary: *const TraceSummary) !void` | Emits machine-readable JSON summary (for CI regressions and autotuners). |
| `writePerfettoJson` | `(*const TraceSession, allocator: Allocator, writer: *std.Io.Writer, options: PerfettoOptions) !void` | Emits Perfetto / Chrome Trace JSON ready for `https://ui.perfetto.dev`. |

### `TraceSummary` & `KernelSummary`

- **`TraceSummary`:** `kernels: std.ArrayListUnmanaged(KernelSummary)`, `total_dispatches`, `total_waves`, `total_bytes`, `total_gpu_span_ns`, `gpu_busy_ns`, `gpu_bubble_ns`, `gpu_active_pct`, `max_concurrent_waves`, `max_concurrent_cus`, `unique_cus`, `gpu_min_ns`, `gpu_max_ns`. Release with `summary.deinit(allocator)` (consumes by value).
- **`KernelSummary`:** `name_id`, `dispatches`, `wave_count`, `total_gpu_ns`, `avg_gpu_ns`, `min_gpu_ns`, `max_gpu_ns`, `total_bytes`, `bw_gbs` (`total_bytes / total_gpu_ns`), `avg_concurrent_waves`, `max_concurrent_waves`, `unique_cus`, `tail_ratio` (`sum(dispatch_span) / sum(ideal_balanced_span)`, `1.0` = balanced).

### `PerfettoOptions`

```zig
pub const PerfettoOptions = struct {
    max_wave_events: usize = 50_000,    // cap on pid=3 Wave64 slice events
    emit_waves: bool = true,            // emit pid=3 per-CU/SIMD/Wave swimlanes
    emit_counters: bool = true,         // emit pid=4 Active Waves / Active CUs counters
    emit_flows: bool = true,            // emit host -> GPU dispatch flow arrows
    max_counter_events: usize = 20_000, // monotonic stride downsampling cap
};
```

---

## Perfetto PID / TID Track Schema

`writePerfettoJson` formats nanosecond timestamps as exact decimal microseconds (`{d}.{d:0>3}`, zero float drift) relative to the earliest event and guarantees zero partial Complete-event (`"X"`) overlaps on any `(pid, tid)` track:

| `pid` | Process Name | `tid` Mapping | Events Emitted |
|---:|---|---|---|
| `1` | `Host (CPU)` | `HostSpan.lane_id` (`tid=0`: `"Host Scheduler"`) | `"X"` (`cat:"host"`) spans in strict nesting order (partial spills clamped), plus `"s"` flow-start events for `t_enqueue_ns > 0`. |
| `2` | `GPU Dispatches` | Greedy non-overlapping lane `0..K` (`"GPU Queue {lane}"`) | `"X"` (`cat:"gpu_dispatch"`) bars with `dispatch_id`, `layer`, `grid`, `wg_size`, `bytes`, `gb_s`, `queue_wait_us`, `waves`, `cus`; plus `"f"` (`bp:"e"`) flow-end events. |
| `3` | `GPU Wave64 (CU/SIMD/Wave)` | `((gcu * 4 + simd) * 16) + wave_id` (`"CU{gcu} SIMD{simd} W{wave_id}"`) | `"X"` (`cat:"wave64"`) bars sorted chronologically per hardware wave slot with back-to-back 1-tick quantization clamping; `args` include `dispatch_id`, `wg_id`, `wave_in_wg`, `se`, `sh`, `cu`, `simd`, `pipe`. |
| `4` | `GPU Counters` | `0`: `"Active Waves"`, `1`: `"Active CUs"` | `"C"` counter samples computed via sweep-line across all 128 global CUs with monotonic threshold downsampling (always includes first and last timestamps). |
