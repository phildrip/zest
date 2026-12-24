# Benchmarks & Reproducible Methodology

Every number on this page is measured on real hardware with exact parity checks and zero cherry-picking. Honest caveats and shapes where baselines remain faster are kept beside every table.

Primary host unless noted otherwise:
- **CPU / APU:** AMD Ryzen 7 5700G (8 cores / 16 threads, integrated AMD `gfx90c` GPU, 59.4 GiB dual-channel DDR4 RAM), Linux `x86_64`, `-mcpu=native`
- **Discrete NVIDIA GPUs:** NVIDIA RTX 4090 (`sm_89`, 450 W TDP, driver `595.112.13`, `ptxas 12.9.86`), NVIDIA RTX 2000 Ada (`sm_89`), NVIDIA A40 (`sm_86`)
- **Baselines:** Upstream Zig `0.17.1` (LLVM, shipping `Threaded` backend because upstream Zig `0.17.1`'s `std.Io.Uring` does not compile), Rust `1.99.1` (`tokio`, warm crate cache, ThinLTO), Go `1.25.4`, Pure C (`gcc -O3 -pthread`), `cublasGemmEx`, PyTorch (`torch.compile` CUDA graphs / eager / FlashAttn SDPA), and `llama.cpp` Vulkan RADV

---

## 1. NVIDIA RTX 4090 Zero-LLVM Tensor Core GEMM (`ZEST_SSA_PTX=1`)

FP16 × FP16 → FP32 output GEMM written in Core `.zest` (`std.zest.gpu.kernel`, zero raw pointers, zero LLVM, zero CUDA SDK), compiled with `ZEST_SSA_PTX=1` (`66/66` kernels assemble under `ptxas 12.9.86` with **0 register spills**) and timed with hardware CUDA Events on the same RTX 4090 (`sm_89`, 450 W TDP, driver `595.112.13`) against `cublasGemmEx(f16->f32)`:

| Shape | Zest PTX (`ZestSSA`) | `cublasGemmEx` (f16→f32) | Schedule | Relative |
|---|---:|---:|---|---|
| `512^3` | **35.06 TFLOP/s** (`7.66 µs`) | 20.36 TFLOP/s (`13.18 µs`) | `S20` (`64×64×32`, 3-stage `cp.async`) | **`1.72×` faster** |
| `1024^3` | **108.10 TFLOP/s** (`19.87 µs`) | 103.69 TFLOP/s (`20.71 µs`) | `S20` (`64×64×32`, 3-stage `cp.async`) | **`+4.3%` faster** |
| `2048^3` | 143.63 TFLOP/s (`119.62 µs`) | **150.34 TFLOP/s** (`114.27 µs`) | `S11` (`128×128×32`, 3-stage `cp.async`) | `95.5%` of cuBLAS |
| `4096^3` | **168.65 TFLOP/s** (`814.93 µs`) | 153.23 TFLOP/s (`896.92 µs`) | `S11` (`128×128×32`, 3-stage `cp.async`) | **`+10.1%` faster** (`102.1%` of nominal 165.2 TF/s boost peak) |

### Head-to-Head: Zest PTX vs Zest SPIR-V Vulkan (Identical `.zest` Kernels)

Compiling the exact same Core `.zest` kernels through `ZEST_SSA_PTX=1` (`std.zest.gpu.cuda`) vs `ZEST_SSA_SPIRV=1` (Vulkan):

| GPU & Kernel | Zest PTX (`libcuda.so.1`) | Zest SPIR-V (Vulkan) | Speedup |
|---|---:|---:|---|
| RTX 2000 Ada (`sm_89`) — dispatch + sync | **5.90 µs** | 33.06 µs | **`5.61×`** |
| RTX 2000 Ada (`sm_89`) — `swiglu_16M` | **207.9 GB/s** | 52.5 GB/s | **`3.96×`** |
| RTX 2000 Ada (`sm_89`) — FP32 `gemm_1024` | **959.5 GFLOP/s** | 651.9 GFLOP/s | **`1.47×`** |
| NVIDIA A40 — auto-tuned FP32 GEMM | **8.38 TFLOP/s** | 1.47 TFLOP/s | **`5.69×`** |

---

## 2. Cross-GPU Core `.zest` Qwen3 Inference (`0.6B` & `4B`, FP16) + FlashAttention-2

Full FP16 Qwen3 inference written in Core `.zest` with zero-LLVM Tensor Core FlashAttention-2 (`qwen3_flash_attn_mma.zest`: `178` registers, `48 KiB` SMEM, **0 spills**, **`16/16` exact multi-block greedy token parity**):

### RTX 4090 (`ZEST_SSA_PTX=1` → `std.zest.gpu.cuda`) vs PyTorch

| Model & Workload | Zest PTX (Zero-LLVM) | PyTorch Baseline | Relative |
|---|---:|---:|---|
| **Qwen3-0.6B** (28L, `1.14 GiB` FP16) — decode | **427.4 tok/s** (`479 tok/s` untraced) | 405.4 tok/s (`torch.compile` CUDA graphs) / 33.3 tok/s (eager) | **Beats CUDA graphs; `12.8×` > eager** |
| **Qwen3-0.6B** — prefill `T=128` | **31,878 tok/s** | 4,636 tok/s | **`6.88×` faster** |
| **Qwen3-0.6B** — prefill `T=512` | **42,571 tok/s** | 18,240 tok/s | **`2.33×` faster** |
| **Qwen3-0.6B** — prefill `T=1024` | **64,476 tok/s** | 32,816 tok/s (PyTorch FlashAttn SDPA) | **`1.96×` faster** |
| **Qwen3-4B** (36L, `7.67 GiB` FP16) — decode | **101.9 tok/s** (`820 GB/s`, `81.3%` GDDR6X peak) | 97.5 tok/s (`torch.compile` CUDA graphs) / 25.3 tok/s (eager) | **Beats CUDA graphs; `4.0×` > eager** |
| **Qwen3-4B** — prefill `T=128` | **8,088 tok/s** | 2,804 tok/s | **`2.88×` faster** |
| **Qwen3-4B** — prefill `T=512` | 12,790 tok/s (`92.9 TF/s`) | PyTorch SDPA (`97.8%` parity) | `97.8%` of PyTorch SDPA |
| **Qwen3-4B** — prefill `T=1024` | 13,051 tok/s (`94.8 TF/s`) | PyTorch SDPA (`84.7%` parity) | `84.7%` of PyTorch SDPA |

### Same Core `.zest` Kernels on AMD `/dev/kfd` (Ryzen 7 5700G `gfx90c`)

- **Qwen3-0.6B (FP16) on `/dev/kfd`:** **`28.1 tok/s`** (`33.5 GB/s`, **`12/12` exact greedy token parity**), compiled from the exact same `.zest` kernels with `ZEST_SSA_AMDGCN=1` (zero LLVM, zero ROCm, zero Mesa).

---

## 3. Bare-Metal AMD `/dev/kfd` Gemma-4 26B-A4B MoE (`gfx90c`)

End-to-end 30-layer Gemma-4 26B-A4B MoE inference in `Q4_0` with FP16 scales (`18 B / 32 weights`, saving `-1.47 GiB` over FP32 scales, decoded via hardware `v_cvt_f32_f16` verified 65,536/65,536 bit-exact on `/dev/kfd`), fused kernels, and portable auto-scheduling — compiled zero-LLVM with `ZEST_SSA_AMDGCN=1`:

| Metric | Zest `/dev/kfd` (`ZestSSA` `.hsaco`, `v0.3.0`) | `llama.cpp` Vulkan RADV |
|---|---:|---:|
| **30-layer decode speed** | **16.98 tok/s** (`58.89 ms/tok`) | 16.96 tok/s |
| **262k-vocab Q4 LM head bandwidth** | **44.27 GB/s** | — |
| **Prefill speed** | **20.88 tok/s** | — |
| **Exact greedy token parity** | **32 / 32 exact tokens** | — |
| **External GPU compiler / driver stack** | **None** (Linux `/dev/kfd` only) | Mesa RADV + LLVM/ACO |

---

## 4. Compute-Graph Fusion, Arena Planning & Hetero CPU+GPU

### Pure Core `.zest` Compute-Graph Optimization (`std.zest.gpu.graph`)

- **Gemma-4 26B-A4B MoE block:** collapses **`24 → 13` dispatches (`-45.8%`)** and cuts peak scratch memory by **`-70.6%`** via 256-byte-aligned largest-first interval coloring (`verifyArenaPlan()` proved).
- **Qwen3 blocks:** cuts peak scratch memory by **`-51.2%`** (`Qwen3-0.6B`) and **`-41.2%`** (`Qwen3-4B`).

### Heterogeneous CPU+GPU Scheduling (`std.zest.gpu.schedule` + `cpu_exec`)

Measured live on AMD Ryzen 7 5700G (8c/16t Zen 3 AVX2 + integrated `gfx90c` over `/dev/kfd`) using a persistent zero-`munmap` worker pool (eliminating KFD CWSR wave-preemption stalls during active GPU execution) and zero-fallback `ZestSSA` AVX2 kernels (`gemmF32Rows` at **`241.8 GFLOP/s`**, `gemmF16WeightNtRows` at **`222.8 GFLOP/s`**):

| Workload | Execution Plan | Measured Result |
|---|---|---|
| `64^3` FP32 GEMM (`.launch_bound`) | CPU-only (1t) | **`20.5 µs`** (**`1.90×` faster** than `/dev/kfd` dispatch) |
| `2048^3` FP32 GEMM (`.compute_bound`) | Simultaneous `60% GPU + 40% CPU (16t)` | **`523.0 GFLOP/s`** (**`1.63×`** over GPU-only `320.0 GFLOP/s`) |
| `4096^3` FP32 GEMM (sustained) | Simultaneous `60% GPU + 40% CPU (12t)` | **`530.7 GFLOP/s`** (**`1.66×`** over GPU-only `320.2 GFLOP/s`) |
| `Qwen3-0.6B` FFN `T=512` (`512×3072×1024`, FP16 weights) | Simultaneous `50% GPU + 50% CPU (12t)` | **`403.5 GFLOP/s`** (**`1.61×`** over GPU-only `250.7 GFLOP/s`) |
| `Qwen3-0.6B` live 28-layer prefill (`T=256 / 266 / 512`, zero-copy UMA) | Simultaneous `60–65% GPU + CPU (12t)` | **`819.5 ms` (`1.27×`)** / **`871.0 ms` (`1.45×`)** / **`1726 ms` (`1.37×`, `1693 ms` / `1.40×` peak)**, **`12/12` exact greedy parity** |
| Q4_0 MoE experts (`.bandwidth_bound`, `.same_memory_domain`) | GPU-only (domain-aware) | **`33.75 GB/s`** vs `5.76 GB/s` if forced to split across shared DDR4 |

---

## 5. Binary Size, Compiler Backend (`ZestSSA`) & Verified HTTP/1.1

### Binary Size Reductions (`v0.3.0`)

`v0.3.0` shrinks `ZestSSA`-emitted binaries by **`9×–164×`**:

| Binary | Before (`v0.2.0`) | `v0.3.0` | Reduction |
|---|---:|---:|---|
| Minimal executable | 4 MiB | **25 KiB** | **`~164×` smaller** |
| Benchmark kernel suite | 6.7 MiB | **728 KiB** | **`~9.4×` smaller** |

### Formally Verified HTTP/1.1 Parser (`zest2lean` → Lean 4)

- Core `.zest` HTTP/1.1 parser auto-exported to Lean 4 via `zest2lean`: **65 new Lean 4 theorems** (**115 total** across `proofs/lean4/`, **0 `sorry`**) executing at **`1.34 GB/s`** (**`92.5%` of `gcc -O3`**).

### Compiler Backend (`ZestSSA`) vs LLVM

| Workload | `ZestSSA` | Upstream Zig `0.17.1` (LLVM) | Result |
|---|---:|---:|---|
| 10 compute kernels (`x86_64`, `ReleaseFast`) | **129.3 ms** | 163.3 ms | **1.26× faster**, 10/10 bit-exact |
| `aarch64` NEON kernels (Cortex-A76 Linux) | **338.6 ms** | 354.3 ms | **1.05× faster**, bit-exact |
| Self-host compiler build | **~35 s** | 13m 21s | **~22× faster** |
| Clean HTTP server build (`-fzest`) | **901.4 ms** | 12.61 s | **14.0× faster** |
| Clean async suite build (`-fzest`) | **987.0 ms** | 13.41 s | **13.6× faster** |
| 1-function edit release rebuild | **1.46 s** (`22 ms` `--watch`) | 12.24 s | **8.4× faster** (`22 ms` incremental) |

Enabling `-fzest` adds **zero runtime overhead** and accelerates `matmul_f64` and `dot_f64` because the safety checker proves slice parameters do not alias, allowing `ZestSSA` to hoist loads and vectorize without runtime overlap checks.

---

## 6. Compile-Time Safety Suite (`benchmarks/safety_showcase/`)

Running `./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig -- --only safety` checks 8 memory, aliasing, initialization, data-race, and async-leak bug classes:

- **Zest (`-fzest` / `.zest`):** **8 / 8** bugs rejected at compile time (`alias_conflict`, `double_free`, `leak`, `return_borrow`, `zest.uninit.read`, `global_mut`, unawaited future), plus valid counterpart `09_safe_zest_counterpart.zest` passing.
- **Upstream Zig `0.17.1` (`ReleaseSafe`):** **0 / 7** applicable bugs caught at compile time.

---

## 7. Async HTTP/1.1 Server (`std.zest.Uring`) & `SimIo`

Keep-alive HTTP/1.1 server at concurrency `C = 2048`. The server process is restricted to cores `0–3` and the shared load generator to cores `4–7` via `taskset` (simulating a 4-vCPU host without per-thread pinning). All runs use 4 workers (`GOMAXPROCS=4`), verify response hashes bit-for-bit, and report 0 errors.

Zest's `std.zest.Uring` uses `IORING_RECV_MULTISHOT`, `IORING_SETUP_DEFER_TASKRUN`, `PBUF_RING`, and 8 KiB stack classes.

### Uniform Keep-Alive HTTP/1.1 (`C = 2048`)

| Runtime | req/s | p99 (µs) | Peak RSS (MiB) |
|---|---:|---:|---:|
| **Zest (`std.zest.Uring`, 4W)** | **255,800** | **13,820** | **12.30** |
| Zig (`Threaded`, LLVM) | 210,620 | 14,976 | 536.87 |
| Rust (`tokio` 4W `epoll`) | 253,518 | 15,104 | 13.07 |
| Go (4P `epoll`) | 221,841 | 14,976 | 20.25 |
| Pure C (4W `epoll`) | 247,506 | 16,640 | 17.68 |

### Mixed-Load HTTP/1.1 (`C = 2048`, 90% fast / 9% medium / 1% heavy)

Deterministic per-connection mix (`--mix 90:64,9:2000,1:200000`): 90% trivial requests, 9% medium work, 1% heavy CPU spikes (~300 µs). At `C = 64` and `C = 512`, Zest leads in both throughput (`270.1k` / `267.0k req/s`) and tail latency. At `C = 2048`, the numbers reflect a classic scheduler trade-off: `tokio`'s LIFO slot keeps hot connections in cache for 5.5% higher throughput at the cost of longer tail waits (`32.5 ms` p99, `46.6 ms` p99.9), while Zest's FIFO `io_uring` ring delivers the lowest p99 (`14.6 ms`) and p99.9 (`17.9 ms`) of all five runtimes:

| Runtime | req/s | p99 (µs) | p99.9 (µs) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| **Zest (`std.zest.Uring`, 4W)** | 236,728 | **14,592** | **17,920** | 20.55 |
| Zig (`Threaded`, LLVM) | 204,199 | 16,896 | 80,896 | 536.90 |
| Rust (`tokio` 4W `epoll`) | **249,817** | 32,512 | 46,592 | **12.81** |
| Go (4P `epoll`) | 216,153 | 15,488 | 18,688 | 20.29 |
| Pure C (4W `epoll`) | 241,744 | 17,152 | 21,248 | 17.56 |

### Deterministic Simulation (`SimIo`, `benchmarks/async_simio_demo.zest`)

50 randomized failure seeds × 24 virtual hours (1,200 virtual hours total) across 300 fibers and 15,684 context switches complete in **13.12 ms** with exact `traceHash()` replay and **4,000 B (3.91 KiB)** peak fiber stack watermark (`PROT_NONE` guard pages).

---

## 8. Honest Gaps & Caveats

- **RTX 4090 `2048^3` GEMM:** Zest PTX reaches `143.63 TFLOP/s` (`95.5%` of `cublasGemmEx`'s `150.34 TFLOP/s`), whereas it leads cuBLAS at `512^3` (`1.72×`), `1024^3` (`+4.3%`), and `4096^3` (`+10.1%`).
- **Qwen3-4B long-context prefill (`T=1024`):** `13,051 tok/s` (`94.8 TF/s`) is `84.7%` of PyTorch FlashAttn SDPA (at `T=512` it reaches `97.8%`, and at `T=128` it leads by `2.88×`).
- **Apple Metal MSL hardware run:** `ZEST_SSA_MSL=1` passes `12/12` `msl_test`, compiles cleanly under `clang++-17 -std=c++20 -Wall -Wextra -Werror`, and matches 128-thread `std::barrier<>` `stages=2` CPU parity, but has not yet been timed on local Apple Silicon hardware.
- **Switch-heavy state machines (e.g. `std.zig.Tokenizer.next`):** Still ~7.4% slower than LLVM (`795 ms` vs `741 ms`).
- **`aarch64` large struct returns (`sret`):** Returning 3- or 4-element float/vector structs by value on ARM64 still falls back to Zig's unoptimized codegen.

---

## Reproducing Locally

```bash
# Full 4-pillar suite (compile time, 10 kernels, safety checks, SimIo)
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig

# Fast smoke pass or single pillar
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig -- --quick
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig -- --only safety

# 5-way async HTTP & micro-suite (Zest, Zig, Rust, Go, C)
python3 benchmarks/async_bench/run_async_bench.py --cache-dir .async_bench_cache

# 5-way mixed-load HTTP benchmark (90% fast / 9% medium / 1% heavy)
python3 benchmarks/async_bench/run_async_bench.py --http-only --langs zest_native,zig,rust,go,c --mix 90:64,9:2000,1:200000 --cache-dir .async_bench_cache
```
