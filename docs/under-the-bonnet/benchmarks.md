# Benchmarks & Reproducible Methodology

Every number on this page is measured by the reproducible harnesses in `benchmarks/` with bit-exact output checksums and zero cherry-picking.

Reference hardware unless noted otherwise:
- **CPU / APU:** AMD Ryzen 7 5700G (8 cores / 16 threads, integrated AMD `gfx90c` GPU, 59.4 GiB dual-channel DDR4 RAM), `-mcpu=native`
- **OS:** Linux (`x86_64`)
- **Baselines:** Upstream Zig `0.17.1` (LLVM, shipping `Threaded` backend because upstream Zig `0.17.1`'s `std.Io.Uring` does not compile), Rust `1.99.1` (`tokio`, warm crate cache, ThinLTO), Go `1.25.4`, Pure C (`gcc -O3 -pthread`)

---

## 1. Compiler Backend (`ZestSSA`) vs LLVM

| Workload | `ZestSSA` | Upstream Zig `0.17.1` (LLVM) | Result |
|---|---:|---:|---|
| 10 compute kernels (`x86_64`, `ReleaseFast`) | **135.1 ms** | 159.0 ms | **1.18× faster**, 10/10 bit-exact |
| `aarch64` NEON kernels (Cortex-A76 Linux) | **338.6 ms** | 354.3 ms | **1.05× faster**, bit-exact |
| Self-host compiler build | **~35 s** | 13m 21s | **~22× faster** |
| Clean HTTP server build (`-fzest`) | **952.5 ms** | 12.22 s | **12.8× faster** |
| Clean async suite build (`-fzest`) | **1.09 s** | 12.98 s | **11.9× faster** |
| 1-function edit release rebuild | **1.46 s** (`22 ms` `--watch`) | 12.24 s | **8.4× faster** (`22 ms` incremental) |

Enabling `-fzest` adds **zero runtime overhead** and accelerates `matmul_f64` and `dot_f64` because the safety checker proves slice parameters do not alias, allowing `ZestSSA` to hoist loads and vectorize without runtime overlap checks.

### Cross-Platform Backend Verification

- **`x86_64-linux`:** ELF / SysV ABI. 10/10 bit-exact kernels. BLAKE3 incremental cache cuts rebuild codegen by ~35% (`22 ms` with `-fincremental` / `--watch`).
- **`x86_64-windows`:** COFF / Win64 ABI. 1,485 functions compiled in `kernels.exe`; 10/10 kernels bit-exact.
- **`aarch64-linux` & `aarch64-macos`:** ELF and Mach-O / AAPCS64 (platform register `x18` reserved for macOS ABI). NEON `v128` auto-vectorization beats LLVM on Cortex-A76 (`338.6 ms` vs `354.3 ms`).

---

## 2. Compile-Time Safety Suite (`benchmarks/safety_showcase/`)

Running `./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig -- --only safety` checks 8 memory, aliasing, initialization, data-race, and async-leak bug classes:

- **Zest (`-fzest` / `.zest`):** **8 / 8** bugs rejected at compile time (`alias_conflict`, `double_free`, `leak`, `return_borrow`, `zest.uninit.read`, `global_mut`, unawaited future), plus valid counterpart `09_safe_zest_counterpart.zest` passing.
- **Upstream Zig `0.17.1` (`ReleaseSafe`):** **0 / 7** applicable bugs caught at compile time.

---

## 3. Async HTTP/1.1 Server (`std.zest.Uring`) & `SimIo`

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

Deterministic per-connection mix (`--mix 90:64,9:2000,1:200000`): 90% trivial requests, 9% medium work, 1% heavy CPU spikes (~300 µs). At `C = 64` and `C = 512`, Zest leads in both throughput (`270.1k` / `267.0k req/s`) and tail latency. At `C = 2048`, the numbers reflect a classic scheduler trade-off: `tokio`'s LIFO slot keeps hot connections in cache for 5.5% higher throughput at the cost of much longer tail waits (`32.5 ms` p99, `46.6 ms` p99.9), while Zest's FIFO `io_uring` ring delivers the lowest p99 (`14.6 ms`) and p99.9 (`17.9 ms`) of all five runtimes:

| Runtime | req/s | p99 (µs) | p99.9 (µs) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| **Zest (`std.zest.Uring`, 4W)** | 236,728 | **14,592** | **17,920** | 20.55 |
| Zig (`Threaded`, LLVM) | 204,199 | 16,896 | 80,896 | 536.90 |
| Rust (`tokio` 4W `epoll`) | **249,817** | 32,512 | 46,592 | **12.81** |
| Go (4P `epoll`) | 216,153 | 15,488 | 18,688 | 20.29 |
| Pure C (4W `epoll`) | 241,744 | 17,152 | 21,248 | 17.56 |

### In-Process Async Micro-Suite & Build Times (4 Cores, Median of 5 Runs / 3 Builds)

| Workload | Zest (`Uring`) | Zig (`Threaded`) | Rust (`tokio`) |
|---|---:|---:|---:|
| HTTP server build (clean) | **952.5 ms** | 12,218.4 ms | 2,273.7 ms |
| Runtime suite build (clean) | **1,091.8 ms** | 12,982.1 ms | 2,710.1 ms |
| 1-fn edit release rebuild | **1,461.9 ms** (`22 ms` `--watch`) | 12,244.2 ms | 2,260.2 ms |
| `fanout_fanin` (50k tasks) | 12.23 ms | **7.31 ms** | 18.23 ms |
| `channel_ring` (200k hops) | **11.16 ms** | 99.07 ms | 13.65 ms |
| `mutex_cancel_race` (6.4k ops) | 6.40 ms | 77.94 ms | **3.84 ms** |

### Deterministic Simulation (`SimIo`, `benchmarks/async_simio_demo.zest`)

50 randomized failure seeds × 24 virtual hours (1,200 virtual hours total) across 300 fibers and 15,684 context switches complete in **14.16–15.27 ms** with exact `traceHash()` replay and **7,648 B** peak fiber stack watermark (`PROT_NONE` guard pages).

---

## 4. Bare-Metal GPU Compute (`std.zest.gpu.kfd` on AMD `gfx90c`)

End-to-end 30-layer Gemma-4 26B-A4B MoE inference (10 pure Core `.zest` compute kernels under `benchmarks/gpu_kernels_src/gemma4/`) compiled zero-LLVM with `ZEST_SSA_AMDGCN=1` and dispatched directly over Linux `/dev/kfd` (cached `USERPTR`, `MTYPE_NC`, AQL doorbells — zero LLVM, zero ROCm, zero Mesa, zero libc):

| Metric | Zest `/dev/kfd` (`ZestSSA` `.hsaco`) | Mesa RADV + LLVM (SPIR-V) |
|---|---:|---:|
| **30-layer decode speed** | **14.19 tok/s** | 13.68 tok/s |
| **262k-vocab Q4 LM head bandwidth** | **42.66 GB/s** | 41.9 GB/s |
| **Numerical parity vs reference** | `cos = 1.0` | `cos = 1.0` |
| **External GPU driver / compiler deps** | **None** (Linux kernel `/dev/kfd` only) | Mesa RADV + LLVM/ACO |

---

## 5. Honest Gaps Where LLVM Still Wins

- **Code size (`.text`):** `ZestSSA` binaries are currently larger than LLVM's due to aggressive inlining, no code outlining yet, and self-hosted linker section padding. Code outlining is planned for `v0.2.0`.
- **Zig lexer (`std.zig.Tokenizer.next`):** `795 ms` vs `741 ms` under LLVM (`+7.4%` slower).
- **`aarch64` large struct returns (`sret`):** NEON auto-vectorization has shipped and beats LLVM on Cortex-A76; large by-value struct returns (`sret`) remain in progress.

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
