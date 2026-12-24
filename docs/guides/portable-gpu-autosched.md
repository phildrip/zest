# Portable GPU Auto-Scheduling, Graph Fusion & Hetero CPU+GPU

A schedule that saturates a 128-SM NVIDIA RTX 4090 with 99 KiB of opt-in shared memory and `mma.sync.aligned.m16n8k16` Tensor Cores will not even fit on an 8-CU AMD Vega iGPU with Wave64 wavefronts or an Apple M3 with 32 KiB threadgroup memory. Hardcoding tile sizes or backend `#ifdef`s breaks portability as soon as you move between GPUs.

Zest separates kernel source from hardware tuning through four composable modules in `std.zest.gpu`:

1. **`std.zest.gpu.schedule` (`schedule.zest`)** — pure Core `.zest` hardware capability descriptors (`DeviceCaps`, `CpuDeviceCaps`) and zero-allocation analytical rankers.
2. **`std.zest.gpu.autotune` (`autotune.zig`)** — 3-OS atomic disk-cached auto-tuner that benchmarks top ranked schedules once and returns in O(1) on repeat runs.
3. **`std.zest.gpu.graph` (`graph.zest`)** — pure Core `.zest` compute-graph op-fusion (`fuse()`) and 256-byte-aligned interval-coloring `GpuArena` planner (`planMemory()`, `verifyArenaPlan()`).
4. **`std.zest.gpu.cpu_exec` (`cpu_exec.zig`)** — zero-allocation `ZestSSA` SIMD CPU kernels and concurrent `runHeteroSplit()` execution.

---

## Step 1: Query Hardware Capabilities

Every runtime exposes the same flat `schedule.DeviceCaps` struct (`backend`, `arch_id`, `subgroup_size`, `cu_count`, `max_shared_mem_per_wg`, `max_threads_per_wg`, `regs_per_cu`, `l2_cache_bytes`, `matrix_unit`, `memory_topology`, `memory_domain_id`), and `cpu_exec.detectHostCpuCaps()` probes the host CPU:

```zig
const std = @import("std");
const gpu = std.zest.gpu;
const sched = gpu.schedule;

// Query whichever backend is active:
//   const gpu_caps = cuda_dev.deviceCaps();
//   const gpu_caps = kfd_dev.deviceCaps();
//   const gpu_caps = vulkan_or_sim_dev.deviceCaps();
const cpu_caps = gpu.cpu_exec.detectHostCpuCaps();
```

On NVIDIA `sm_80+`, `cuda.Device.init` queries opt-in dynamic shared memory (up to `99 KiB` on Ampere/Ada) and sets `matrix_unit = .nvidia_mma_m16n8k16_f16`, `memory_topology = .discrete_pcie`, and `memory_domain_id = 1`. On AMD `/dev/kfd` (`gfx90c`), `KfdDevice` sets `subgroup_size = 64`, `matrix_unit = .none`, `memory_topology = .unified_shared_bus`, and `memory_domain_id = 0`.

---

## Step 2: Filter and Rank Schedules Analytically

Before timing anything on silicon, pass the device capabilities and tensor shape into the zero-allocation rankers. Infeasible candidates (wrong subgroup multiple, excessive shared memory, excessive VGPRs on AMDGCN, or missing hardware matrix unit) are filtered out automatically:

```zig
const gpu = @import("std").zest.gpu;
const sched = gpu.schedule;

pub fn pickTopSchedules(caps: sched.DeviceCaps, m: u32, n: u32, k: u32) void {
    // 1. Tensor Core / Apple simdgroup MMA schedules (returns 0 on non-MMA GPUs like gfx90c).
    var mma_ranked: [8]usize = undefined;
    const mma_count = sched.rankMmaGemmSchedules(
        &sched.default_mma_gemm_schedules,
        caps,
        m,
        n,
        k,
        &mma_ranked,
    );

    if (mma_count > 0) {
        const best = sched.default_mma_gemm_schedules[mma_ranked[0]];
        const dyn_smem = best.dynamicSharedBytes(); // > 0 if > 48 KiB opt-in SMEM needed
        const grid = best.gridDims(m, n); // [grid_x, grid_y, split_k]
        _ = .{ dyn_smem, grid };
        return;
    }

    // 2. Portable scalar register-blocked GEMM fallback for non-MMA GPUs.
    var gemm_ranked: [8]usize = undefined;
    const gemm_count = sched.rankGemmSchedules(
        &sched.default_gemm_schedules,
        caps,
        m,
        n,
        k,
        &gemm_ranked,
    );
    _ = gemm_count;
}
```

For bandwidth-bound quantized decode (`Q4_0`), use `rankGemvSchedules` with `GemvVariant` (`.single` or `.dual_gate_up` for fused MoE Gate+Up+GeGLU):

```zig
var gemv_ranked: [8]usize = undefined;
const count = sched.rankGemvSchedules(
    &sched.default_q4_gemv_schedules,
    caps,
    rows,
    k,
    .single,
    &gemv_ranked,
);
```

Notice that `default_q4_gemv_schedules` contains both Wave64 (`wg_x = 64/128/256`) and Wave32 (`wg_x = 32`) entries; `GemvSchedule.isFeasible` automatically excludes Wave32 schedules on AMD Wave64 hardware while keeping them available for NVIDIA and Apple Silicon.

---

## Step 3: Disk-Cached Empirical Auto-Tuning (`std.zest.gpu.autotune`)

Analytical ranking picks strong candidates immediately; empirical timing catches microarchitectural quirks (L2 bank hashing, wave scheduling, driver codegen). `autotune.tune()` benchmarks the top `max_trials` ranked indices once, atomically writes the winner via an `O_EXCL` temp file + `rename`, and skips benchmarking on subsequent runs:

```zig
const gpu = @import("std").zest.gpu;
const autotune = gpu.autotune;

var cache_dir_buf: [512]u8 = undefined;
const cache_dir = autotune.resolveDefaultCacheDir(&cache_dir_buf);

const result = try autotune.tune(
    *BenchCtx,
    .{
        .cache_dir = cache_dir, // honors $ZEST_GPU_CACHE_DIR or OS cache dir
        .key = .{
            .caps = gpu_caps,
            .kernel_name = "mma_gemm_f16_f32",
            .m = m,
            .n = n,
            .k = k,
        },
        .max_trials = 6,
        .policy = .cached, // use .force_retune to bypass disk cache
    },
    mma_ranked[0..mma_count],
    &bench_ctx,
    benchmarkCandidateUs,
);
// result.source is .cache_hit (trials_run == 0) or .tuned
// result.best_idx is the winning index into default_mma_gemm_schedules
```

Because `CacheKey` hashes every capability field of `DeviceCaps` (`backend`, `matrix_unit`, `memory_topology`, `memory_domain_id`, `arch_id`, `subgroup_size`, `cu_count`, `max_shared_mem_per_wg`, `max_threads_per_wg`, `regs_per_cu`) plus `(kernel_name, m, n, k)` into a 64-bit FNV-1a filename suffix, swapping GPUs or drivers never returns a stale schedule.

---

## Step 4: Collapse Dispatches & Alias Scratch Memory (`std.zest.gpu.graph`)

Transformer and MoE blocks submit dozens of short dependent kernels per layer and often allocate one persistent scratch buffer per intermediate activation. `std.zest.gpu.graph` captures a block in a fixed-capacity POD `Graph` (`max_nodes = 256`, `max_bufs = 256`, zero heap allocations), fuses producer-consumer chains, and packs non-overlapping `.scratch` tensors into a single 256-byte-aligned arena:

```zig
const graph_mod = @import("std").zest.gpu.graph;

var g = graph_mod.Graph.init();
const x = try g.addBuf(hidden_bytes, .input);
const w_q = try g.addBuf(q_weight_bytes, .weight);
const w_k = try g.addBuf(kv_weight_bytes, .weight);
const w_v = try g.addBuf(kv_weight_bytes, .weight);
const norm_out = try g.addBuf(hidden_bytes, .scratch);
const q_out = try g.addBuf(q_bytes, .scratch);
const k_out = try g.addBuf(kv_bytes, .scratch);
const v_out = try g.addBuf(kv_bytes, .scratch);

_ = try g.addOp(.rmsnorm, &.{x}, &.{norm_out}, seq_len, hidden, 1);
_ = try g.addOp(.matmul, &.{ norm_out, w_q }, &.{q_out}, seq_len, q_dim, hidden);
_ = try g.addOp(.matmul, &.{ norm_out, w_k }, &.{k_out}, seq_len, kv_dim, hidden);
_ = try g.addOp(.matmul, &.{ norm_out, w_v }, &.{v_out}, seq_len, kv_dim, hidden);
// ... rest of layer ...

const fstats = try g.fuse();         // collapses Q/K/V, residual+RMSNorm, Gate+Up+GeGLU, post-FFN
const plan = try g.planMemory();     // Kahn topological order + largest-first 256B interval coloring
try g.verifyArenaPlan();             // independent O(N^2) alignment, bounds, and non-overlap proof
// Allocate one slab of `plan.planned_arena_bytes` and index each scratch tensor at `g.bufs[id].arena_offset`.
```

Measured savings on full transformer blocks:
- **Gemma-4 26B-A4B MoE block:** collapses **`24 → 13` dispatches (`-45.8%`)** and cuts peak scratch memory by **`-70.6%`**.
- **Qwen3 blocks:** cuts peak scratch memory by **`-51.2%`** (`Qwen3-0.6B`) and **`-41.2%`** (`Qwen3-4B`).

Every fusion pass verifies buffer roles (`.input`, `.weight`, `.output`, `.scratch`), exact input-slot reference counts, `ExecHint` compatibility (`.gpu_only` and `.cpu_only` nodes never merge), and subgraph convexity so fusion cannot introduce cycles or drop an observable output.

---

## Step 5: Domain-Aware Heterogeneous CPU+GPU Execution

Not every operator belongs on the GPU, and splitting a memory-bound kernel across CPU and GPU on a unified-memory APU *hurts* performance by thrashing the shared memory controller. `rankHeteroPlans` models two physical facts:

1. **Workload class (`op.workloadClass(m, n, k)`):**
   - **`.launch_bound`** (`<= 1_000_000` FLOPs): GPU submission + fence latency dominates compute time. Ranks `.cpu_only` (1 thread, zero thread-spawn overhead) first.
   - **`.compute_bound`** (dense GEMM `>= 64^3`): CPU AVX2/NEON FMA units and GPU ALUs are independent execution engines even on unified-memory APUs. Ranks `.hetero_split` first, sized to `gpu_gflops / (gpu_gflops + cpu_gflops)`.
   - **`.bandwidth_bound`** (Q4 GEMV, MoE experts, skinny GEMM, RMSNorm): checks `cpu.domainRelation(gpu)`:
     - On **`.same_memory_domain`** (APU or Apple Silicon unified bus), omits splits and ranks `.gpu_only` first so CPU and GPU do not contend on the same DRAM channels.
     - On **`.independent_memory_domains`** (host DDR4/5 + discrete PCIe GPU VRAM), ranks `.hetero_split` first so cold experts can stream from host RAM while hot experts stream from VRAM.

Execute the winning `HeteroPlan` with `cpu_exec.runHeteroSplit`:

```zig
const gpu = @import("std").zest.gpu;
const sched = gpu.schedule;
const cpu_exec = gpu.cpu_exec;

var plans: [8]sched.HeteroPlan = undefined;
const n_plans = sched.rankHeteroPlans(
    cpu_caps,
    gpu_caps,
    .gemm_f32,
    m,
    n,
    k,
    .auto, // or explicit .gpu_only / .cpu_only / .hetero_split
    &plans,
);
const best_plan = plans[0];

// Runs inline on CPU (.cpu_only), directly on GPU (.gpu_only), or overlaps GPU
// on the calling thread with a joined CPU worker thread (.hetero_split).
try cpu_exec.runHeteroSplit(
    *GpuGemmCtx,
    best_plan,
    m,
    64, // align GPU row count to 64-row tile boundary (use 1 for discrete MoE experts)
    &gpu_ctx,
    runGpuGemmRows,
    &cpu_ctx,
    runCpuGemmRows,
);
```

### Live Verification on AMD Ryzen 7 5700G (`gfx90c` + 8c/16t Zen 3)

Warming `cpu_exec.warmThreadPool()` before `KfdDevice.init()` eliminates per-call `munmap()` thread-stack teardowns (which otherwise trigger Linux `mmu_notifier` CWSR wave preemptions on active `/dev/kfd` PASIDs):

| Workload | Scheduler Choice | Measured Result |
|---|---|---|
| `64^3` FP32 GEMM (`.launch_bound`) | `.cpu_only` (1 thread) | **`20.5 µs`** on CPU — **`1.90×` faster** than `/dev/kfd` dispatch |
| `2048^3` / `4096^3` FP32 GEMM (`.compute_bound`) | `.hetero_split` (`60% GPU + 40% CPU`) | **`523.0` / `530.7 GFLOP/s`** — **`1.63×` / `1.66×`** over GPU-only (`320 GFLOP/s`) |
| `Qwen3-0.6B` live 28-layer prefill (`T=256 / 266 / 512`) | `.hetero_split` (`60–65% GPU + 12t CPU`) | **`1.27×` / `1.45×` / `1.37–1.40×`** faster than GPU-only, **`12/12` exact greedy parity** |
| Q4_0 MoE experts (`.bandwidth_bound`, `.same_memory_domain`) | `.gpu_only` (avoids split) | **`33.75 GB/s`** GPU-only vs `5.76 GB/s` if forced to split across shared DDR4 |

---

## Further Reading

- [GPU Kernel & Runtime API Reference](../reference/gpu-kernel-api.md)
- [Zero-LLVM GPU Pipeline](../under-the-bonnet/zero-llvm-gpu-pipeline.md)
- [Benchmarks & Methodology](../under-the-bonnet/benchmarks.md)
