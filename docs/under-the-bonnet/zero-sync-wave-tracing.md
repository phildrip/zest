# Zero-Sync Wave64 Tracing

Conventional GPU profilers measure kernel timings by inserting timestamp queries, extra command-buffer barriers, or host synchronization points around every dispatch. On a workload made of hundreds of short dispatches (such as a 30-layer transformer decode step), those extra barriers prevent independent dispatches from overlapping, drain the GPU L2 cache, and distort the very latency you are trying to measure.

Zest's `std.zest.gpu.trace` + `ZEST_SSA_AMDGCN_TRACE=1` eliminates observer distortion by recording exact per-wave hardware timestamps with **zero extra GPU barriers, zero extra completion waits, zero atomics, and zero persistent VGPR overhead** inside the kernel body.

---

## Architecture: Direct-Indexed Lock-Free UMA Ring

Every wave computes its own unique 32-byte slot index from immutable dispatch coordinates — no shared atomic counter and no contention between Compute Units:

```text
  Host (CPU)                                         GPU (gfx90c Wave64)
  ──────────                                         ───────────────────
  Kernarg buffer (per AQL packet):
  ┌──────────────────────────┬─────────────────────┐
  │ User PushRoot fields     │ 24 B KernargTrailer │  @ alignForward(push_const_size, 8)
  │ (GlobalSlice, scalars)   │  +0  trace_ptr  u64 │◄── 0 = skip writes dynamically
  │                          │  +8  base_slot  u32 │
  │                          │  +12 dispatch_id u32│
  │                          │  +16 grid_x     u32 │
  │                          │  +20 waves_per_wg   │
  └──────────────────────────┴─────────────────────┘
                                       │
                                       ▼  epilogue (lane 0 only, global_store_dwordx4 glc)
  Pre-registered cached UMA USERPTR ring (32 bytes / WaveRecord):
  ┌──────────────┬──────────────┬──────────────┬──────────────┬─── ...
  │ slot 0       │ slot 1       │ slot 2       │ slot 3       │
  │ disp=0,wg=0  │ disp=0,wg=1  │ disp=0,wg=2  │ disp=1,wg=0  │
  │ hw_id,w_in_wg│ hw_id,w_in_wg│ hw_id,w_in_wg│ hw_id,w_in_wg│
  │ t_start,t_end│ t_start,t_end│ t_start,t_end│ t_start,t_end│
  └──────────────┴──────────────┴──────────────┴──────────────┴─── ...
                                       │
                                       ▼  drained AFTER existing completion signal
  TraceSession (Core .zest, offline):
    • drainWaves() skips unwritten (t_start == 0 && t_end == 0) slots
    • ClockCalib maps 100 MHz s_memrealtime ticks → aligned host ns
    • summarize() merges intervals + sweep-lines Active Waves / Active CUs
    • writeSummaryTable() / writeSummaryJson() / writePerfettoJson()
```

Slot formula (computed purely in scalar SGPRs):

```text
wg_id      = wg_x + wg_y * grid_x         (simply wg_x for 1D grids)
wave_in_wg = local_id_x >> 6              (constant 0 when workgroup_size_x <= 64)
slot       = base_slot + wg_id * waves_per_wg + wave_in_wg
byte_addr  = trace_ptr + slot * 32        (64-bit add + addc, safe up to 128 GiB)
```

---

## Compiler-Injected Prologue & Epilogue (`emit_amdgcn.zig`)

When compiled with `ZEST_SSA_AMDGCN=1 ZEST_SSA_AMDGCN_TRACE=1`, `emit_amdgcn.zig` instruments the kernel automatically:

### 1. Prologue (2 scalar instructions)

```text
s_memrealtime s[t0:t1]         ; asynchronous 64-bit 100 MHz clock read (hidden behind initial loads)
s_getreg_b32  s[hwid], HW_ID   ; captures SE, SH, CU, pipe, SIMD, and hardware wave slot
```

Because `s_memrealtime` executes asynchronously through the SMEM unit while the kernel's own kernarg/global loads are already in flight, the prologue adds virtually no critical-path latency.

### 2. Kernel Body (Unchanged)

- **0 extra persistent VGPRs across the kernel body:** Only **3 persistent SGPRs** (`t_start[0:1]` + `hw_id`) are reserved across the kernel body, placed strictly above user/scratch SGPRs. On `gfx90c` (102 general SGPRs vs 256 VGPRs), VGPR count — not SGPR count — determines wave occupancy for almost all compute kernels, so live VGPR pressure inside kernel loops is unchanged.
- **Zero extra barriers or atomics:** The kernel's own instructions, `EXEC` masks, and memory fences are untouched.

### 3. Epilogue (Executed Once per Wave Before `s_endpgm`)

1. Forces lane 0 active (`s_mov_b64 exec, 1`) so even waves that took an early-exit return still record their timing.
2. Issues `s_memrealtime` for `t_end` and loads `trace_ptr` (`s_load_dwordx2`) concurrently via SMEM, then waits (`s_waitcnt lgkmcnt(0)`).
3. **Dynamic disable:** Compares `trace_ptr == 0` (`s_cmp_eq_u64`) and jumps straight to `s_endpgm` if zero — letting the host capture one targeted window (e.g., 1 decode token out of 100) using the same compiled `.hsaco` binary with zero trace writes on non-captured dispatches.
4. Reuses dead scratch SGPRs (`sc_s0`, `sc_s1`) and dead scratch VGPRs (`sc_v0+0..6`, 7 VGPRs total) after the kernel body is completely finished, computing the 64-bit slot byte address in SGPRs. Because the 7-VGPR epilogue raises the compiler's scratch VGPR pool from 6 to 8 when `fdiv`/`div_u`/`rem_u` are not already present (+2 total VGPRs in the kernel descriptor), it adds zero live VGPR pressure inside the kernel body and rarely crosses a `gfx90c` VGPR occupancy boundary.
5. Writes bytes `[16..31]` (`t_start`, `t_end`) via lane-0 `global_store_dwordx4 glc`, inserts one `s_nop 0` wait state for the GFX9 wide-VMEM-store→VALU WAR hazard, and writes bytes `[0..15]` (`dispatch_id`, `wg_id`, `hw_id`, `wave_in_wg`) via a second lane-0 `global_store_dwordx4 glc`.

Using `glc` routes both 16-byte writes through unified L2 so the host sees every `WaveRecord` in cached UMA `USERPTR` memory as soon as the workload's existing AQL completion signal release fence completes — no extra flush or barrier required.

---

## Offline Accuracy Without Runtime Cost

All expensive analytics happen offline on the host inside `lib/std/zest/gpu/trace.zest`:

- **Exact GPU busy vs bubble time:** Merges all wave `[t_start, t_end]` intervals (`O(W log W)`) to separate true GPU idle gaps from overlapping waves/dispatches.
- **Exact Active Waves & Active CUs counters:** Sweep-line over `(t_start, +1)` and `(t_end, -1)` events, sorting `.end` before `.start` at identical timestamps so back-to-back waves never inflate peak concurrency, and skipping open intervals for zero-duration waves so counters never leak.
- **Zero-overlap Perfetto sanitization:**
  - `pid=2` (`GPU Dispatches`) greedily packs parallel non-barrier dispatches onto `GPU Queue 0..N`.
  - `pid=3` (`GPU Wave64`) gives every hardware `(gcu, simd, wave_id)` slot its own `tid` and clamps 1-tick (10 ns) `s_memrealtime` boundary quantization between back-to-back waves on the same slot.
  - Timestamps emit exact decimal microseconds (`{d}.{d:0>3}`) directly from nanosecond integers, avoiding IEEE-754 float rounding drift on multi-second traces.

---

## Further Reading

- [Your First Zero-Sync GPU Trace](../start/first-gpu-trace.md)
- [Profiling CPU+GPU Workloads in Perfetto](../guides/trace-cpu-gpu-perfetto.md)
- [GPU Trace Reference](../reference/gpu-trace.md)
