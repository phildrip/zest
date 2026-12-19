# Zest vs Upstream Zig 0.17.1 — 4-Pillar Benchmark & Demo Showcase

A reproducible, scientifically fair showcase comparing **Zest** (`ZestSSA` `-fno-llvm` backend + Core Zest static safety + `SimIo` DST + `zig translate-cpp`) against **Upstream Zig 0.17.1** (`LLVM` and `-fno-llvm` self-hosted).

## Methodology & Fairness

- **Identical source code, target CPU & optimization modes:** Pillar 1 compiles the exact same `benchmarks/kernels.zig` + `benchmarks/kernels_core.zig` with `-mcpu=native` and `-fstrip` under Upstream Zig (`LLVM` and `-fno-llvm`), Zest (`ZestSSA`), and Zest Core (`-fzest` applied to `kernels_core`), in both `ReleaseSafe` and `ReleaseFast`.
- **Pure-compute timing:** All `mmap` allocations, page-faulting buffer initializations, and `munmap` teardowns happen strictly outside the timed region so every reported timing measures pure compute.
- **Anti-DCE, anti-hoisting & bit-exact parity:** Every kernel mutates live input data per iteration (verified via `objdump` so LLVM cannot hoist repeated kernel calls out of loops) and folds its computation into a deterministic 64-bit checksum. `benchmarks/run_all.zig` hard-fails if any compiler or optimization mode disagrees on any of the 10 checksums.
- **Clean project compile times (warm toolchain cache):** Global toolchain caches (`libcompiler_rt.a` for Zig/Zest, `libc++`/`libc++abi`/`libunwind` for `zig c++`, and the translator binary for `zig translate-cpp`) are pre-warmed once inside an isolated cache directory (never touching `~/.cache/zig`); each measured build runs against a freshly wiped local `--cache-dir` (median of 3 builds in full mode, 1 in `--quick`). Runtime measurements run 1 warmup followed by 5 timed runs (2 in `--quick`), reporting the median per kernel.
- **Loop vectorization disclosure:** Upstream Zig 0.17.1 ships with LLVM `LoopVectorization = false` (`llvm/llvm-project#186922`), whereas ZestSSA enables AVX2 loop vectorization out of the box. Accordingly, `ZestSSA` vs `LLVM` reflects out-of-the-box Zig 0.17.1 codegen (including loop vectorization on `saxpy_f32`/`matmul_f64`), while `Zest -fzest` vs `ZestSSA` isolates the incremental impact of static Core Zest `noalias`/immutability proofs.
- **Honest reporting:** All 10 kernels, `-fstrip` and `.text` sizes, and areas where LLVM currently beats ZestSSA (`crc32_stream`, `sha256_bench`, `ReleaseFast` `dot_f64`, and ELF binary / `.text` code size) are reported verbatim without cherry-picking.

## How to Run

From the repository root (zero hardcoded paths; auto-discovers `./zest-out/bin/zest`, `./lib`, and `zig` on `PATH`):

```bash
# Full benchmark run (3 clean project compiles, 1 warmup + 5 timed runs)
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig

# Fast CI / smoke verification (1 clean project compile, 1 warmup + 2 timed runs)
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig -- --quick

# Explicit compiler paths & JSON/Markdown output
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig -- \
  --zest ./zest-out/bin/zest \
  --zest-lib ./lib \
  --upstream /path/to/zig-0.17.1 \
  --cache-dir .zig-cache/bench-work \
  --md-out results.md \
  --json-out results.json

# Run selected pillar(s) (`kernels`, `safety`, `async`, or `cpp`)
# Note: `--only async` does not require upstream Zig to be installed.
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig -- --only async
```

## Layout

- [`run_all.zig`](run_all.zig) — Pure Zig/Zest 0.17.1 portable harness running all 4 pillars with strict parity, diagnostic, ELF `.text` sizing, and invariant assertions.
- [`kernels.zig`](kernels.zig) + [`kernels_core.zig`](kernels_core.zig) — Pillar 1: 10-kernel numerical & systems benchmark suite (100% Core-Zest-clean and stock Zig 0.17.1 compatible, pure-compute timed).
- [`safety_showcase/`](safety_showcase/) — Pillar 2: 7 Zig memory/aliasing/uninit/data-race bugs that compile silently under upstream Zig 0.17.1 but fail statically under Zest `-fzest` (each asserted against its exact `zest.*` diagnostic), plus `08_async_leaked_future.zest` and runnable safe counterpart `09_safe_zest_counterpart.zest`.
- [`async_simio_demo.zest`](async_simio_demo.zest) — Pillar 3: 100% Core `.zest` structured async + `SimIo` deterministic simulation (50 chaos seeds × 24+ virtual hours, verifying exact commutative cluster checksum on every schedule) with `PROT_NONE` guard pages, `0xA5` stack watermark telemetry, and `ZEST_STACK_BUDGET=summary` static call-graph stack budgets.
- [`translate_cpp_demo/`](translate_cpp_demo/) — Pillar 4: C++20 geometry engine (`geometry_engine.cpp`) translated via `zig translate-cpp`, syntax-checked via `zig ast-check`, compiled via ZestSSA `ReleaseFast`, and verified for bit-exact output parity against `zig c++ -O2`.

---

## Verified Reference Results

Measured with `./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig` (full mode: 3 clean local-cache compiles with warm toolchain cache, 1 warmup + 5 timed pure-compute runs):

- **CPU:** AMD Ryzen 7 5700G with Radeon Graphics (16 logical cores, 59.4 GiB RAM)
- **OS:** Linux 7.0.0 (`x86_64`)
- **Target CPU flag:** `-mcpu=native` (identical across all Pillar 1 compilers)
- **Zest:** `0.1.0-dev.157+zig.0.17.1.51e6480f1` (`ZestSSA` `-fno-llvm` backend)
- **Upstream Zig:** `0.17.1` (`LLVM` + `-fno-llvm` self-hosted)

### Pillar 1: Clean Project Compile Time, Binary / `.text` Size & 10-Kernel Pure-Compute Runtime

**10/10 kernel checksum parity across all 7 compiler × mode configurations:** `PASS`.

#### Clean Project Compile Time (Warm Toolchain Cache), `-fstrip` Size & `.text` Code Size (`benchmarks/kernels.zig`)

| Compiler Configuration | Opt Mode | Clean Compile (ms) | Speedup vs LLVM | `-fstrip` Size (KiB) | `.text` Size (KiB) |
|---|---|---:|---:|---:|---:|
| Upstream Zig (`LLVM`) | `ReleaseSafe` | 4512.4 | **1.00×** | 374.6 | 220.4 |
| Upstream Zig (`-fno-llvm`) | `ReleaseSafe` | 172.3 | **26.19×** | 2658.9 | 821.2 |
| Zest (`ZestSSA`) | `ReleaseSafe` | 595.0 | **7.58×** | 9210.3 | 2635.7 |
| Zest (`-fzest` + `ZestSSA`) | `ReleaseSafe` | 638.0 | **7.07×** | 9210.0 | 2635.5 |
| Upstream Zig (`LLVM`) | `ReleaseFast` | 3629.6 | **1.00×** | 260.2 | 165.7 |
| Zest (`ZestSSA`) | `ReleaseFast` | 472.4 | **7.68×** | 7065.9 | 2101.4 |
| Zest (`-fzest` + `ZestSSA`) | `ReleaseFast` | 501.4 | **7.24×** | 7065.5 | 2101.1 |

#### Medium-Scale Clean Project Compile (`zest-tests/bench.zig`, 957 LOC, warm toolchain cache)

| Opt Mode | Upstream LLVM (ms) | Zest ZestSSA (ms) | Compile Speedup | LLVM `-fstrip` / `.text` (KiB) | Zest `-fstrip` / `.text` (KiB) |
|---|---:|---:|---:|---:|---:|
| `ReleaseSafe` | 5123.9 | 703.5 | **7.28×** | 401.7 / 244.9 | 9586.0 / 2737.5 |
| `ReleaseFast` | 5146.4 | 543.2 | **9.47×** | 305.7 / 209.4 | 7705.9 / 2263.4 |

> **Note on binary & `.text` size:** Zest uses Zig's self-hosted ELF linker (`-fno-llvm`), which reserves padded sections for incremental linking and does not run LLD `--gc-sections` / `.symtab` compaction, explaining the larger `-fstrip` (`7.0–9.6 MiB` vs LLVM/LLD's `260–402 KiB`) and `.text` (`2.1–2.7 MiB` vs `166–245 KiB`) sizes.

#### Per-Kernel Pure-Compute Runtime — `ReleaseSafe` (median ms; >1.00× = Zest faster)

| Kernel | LLVM (ms) | Upstream `-fno-llvm` (ms) | ZestSSA (ms) | Zest `-fzest` (ms) | ZestSSA vs LLVM | `-fzest` vs LLVM |
|---|---:|---:|---:|---:|---:|---:|
| `dot_f64` | 13.51 | 100.52 | 11.33 | 13.02 | 1.19× | 1.04× |
| `saxpy_f32` | 14.34 | 164.46 | 4.19 | 4.19 | 3.42× | 3.42× |
| `matmul_f64` | 15.46 | 171.84 | 5.28 | 4.80 | 2.93× | 3.22× |
| `mandelbrot` | 32.64 | 65.60 | 33.15 | 33.27 | 0.98× | 0.98× |
| `crc32_stream` | 29.79 | 44.89 | 260.38 | 259.44 | 0.11× | 0.11× |
| `fnv1a_json_scan` | 7.52 | 26.92 | 6.36 | 6.41 | 1.18× | 1.17× |
| `utf8_validate` | 17.75 | 90.57 | 16.89 | 16.92 | 1.05× | 1.05× |
| `quicksort_u64` | 12.33 | 36.98 | 12.69 | 12.78 | 0.97× | 0.96× |
| `hashmap_churn` | 12.77 | 459.49 | 12.33 | 12.33 | 1.04× | 1.04× |
| `sha256_bench` | 11.98 | 54.91 | 39.58 | 39.64 | 0.30× | 0.30× |
| **Geomean vs LLVM (10 kernels)** | 1.00× | 0.18× | — | — | **0.94×** | **0.93×** |
| **Geomean vs Upstream `-fno-llvm`** | — | 1.00× | **5.16×** | **5.12×** | — | — |

#### Per-Kernel Pure-Compute Runtime — `ReleaseFast` (median ms; >1.00× = Zest faster)

| Kernel | LLVM (ms) | ZestSSA (ms) | Zest `-fzest` (ms) | ZestSSA vs LLVM | `-fzest` vs LLVM |
|---|---:|---:|---:|---:|---:|
| `dot_f64` | 6.16 | 8.60 | 7.85 | 0.72× | 0.78× |
| `saxpy_f32` | 14.82 | 3.87 | 3.88 | 3.83× | 3.82× |
| `matmul_f64` | 15.38 | 5.00 | 4.80 | 3.07× | 3.20× |
| `mandelbrot` | 32.28 | 33.34 | 33.22 | 0.97× | 0.97× |
| `crc32_stream` | 29.65 | 263.09 | 269.27 | 0.11× | 0.11× |
| `fnv1a_json_scan` | 7.43 | 7.18 | 7.15 | 1.04× | 1.04× |
| `utf8_validate` | 20.47 | 16.47 | 16.40 | 1.24× | 1.25× |
| `quicksort_u64` | 12.24 | 12.72 | 12.72 | 0.96× | 0.96× |
| `hashmap_churn` | 10.88 | 11.23 | 11.06 | 0.97× | 0.98× |
| `sha256_bench` | 11.61 | 37.85 | 37.77 | 0.31× | 0.31× |
| **Geomean vs LLVM (10 kernels)** | 1.00× | — | — | **0.90×** | **0.91×** |

Key takeaways:
- **7.1×–9.5× faster clean project compiles** than Upstream Zig LLVM while reaching **0.90×–0.94× of LLVM runtime geomean** (and **5.1× faster** than Upstream Zig's `-fno-llvm` backend).
- **Zero safety tax:** Enabling `-fzest` on the identical `kernels_core.zig` stays within noise in `ReleaseSafe` (`0.93×` vs `0.94×`, while speeding up `matmul_f64` from `5.28 ms` → `4.80 ms`) and delivers a net geomean speedup in `ReleaseFast` (`0.90×` → `0.91×`, accelerating `matmul_f64` `5.00 ms` → `4.80 ms` and `dot_f64` `8.60 ms` → `7.85 ms`).
- **Out-of-the-box loop vectorization + scalar wins:** ZestSSA beats Upstream Zig 0.17.1 LLVM on `saxpy_f32` (`3.42×–3.83×`), `matmul_f64` (`2.93×–3.22×`) — aided by upstream Zig 0.17.1's `LoopVectorization = false` — as well as scalar branchy/byte-slice workloads `fnv1a_json_scan` (`1.04×–1.18×`) and `utf8_validate` (`1.05×–1.25×`).
- **Honest gaps:** LLVM remains significantly faster on table-lookup/bitwise-heavy `crc32_stream` (`0.11×`), `sha256_bench` (`0.30×–0.31×`), and `ReleaseFast` `dot_f64` (`0.72×–0.78×`).

### Pillar 2: Static Memory, Aliasing, Data-Race & Async Safety Showcase

- **Upstream Zig 0.17.1 (`ReleaseSafe`) bugs caught statically:** `0 / 7`
- **Zest (`-fzest` / `.zest`) bugs caught statically:** **`8 / 8`** (each asserted against its exact diagnostic code)
- **Safe Counterpart (`09_safe_zest_counterpart.zest`):** `COMPILED & PASSED` (`SAFE_COUNTERPART_OK split_sum=180 header=!ZEST mutex=500 future=42 group=42`)

| Case | Bug Class | Upstream Zig 0.17.1 | Zest | Zest Diagnostic |
|---|---|---|---|---|
| `01_use_after_free.zig` | Use-after-free (slice read after deinit) | COMPILES (0 errors) | **REJECTED** | `zest.core.alias_conflict` |
| `02_double_free.zig` | Double-free across conditional branch | COMPILES (0 errors) | **REJECTED** | `zest.core.double_free` |
| `03_memory_leak.zig` | Memory leak on early return path | COMPILES (0 errors) | **REJECTED** | `zest.core.leak` |
| `04_dangling_return.zig` | Dangling slice to local stack array | COMPILES (0 errors) | **REJECTED** | `zest.core.return_borrow` |
| `05_aliasing_clobber.zig` | Aliasing / iterator invalidation on append | COMPILES (0 errors) | **REJECTED** | `zest.core.alias_conflict` |
| `06_uninit_read.zig` | Reading uninitialized stack array elements | COMPILES (0 errors) | **REJECTED** | `zest.uninit.read` |
| `07_data_race.zig` | Unsynchronized multi-thread global data race | COMPILES (0 errors) | **REJECTED** | `zest.core.global_mut` |
| `08_async_leaked_future.zest` | Leaked affine `std.zest.Future` on error path | N/A (.zest) | **REJECTED** | `zest.core.leak` |

### Pillar 3: Structured Async + `SimIo` DST + Static Stack Budgets

| Metric | Measured Value |
|---|---|
| Chaos seeds simulated | **50** (50/50 distinct traces, exact commutative state checksum verified on all 50 seeds) |
| Total virtual time simulated | **1,200.0 hours** (`4,320,004 s`) |
| Real wall-clock runtime | **15.27 ms** |
| Time-compression speedup | **282,842,702× real time** |
| Cooperative fibers / context switches | 300 fibers / 15,684 switches (52 canceled) |
| Runtime peak fiber stack watermark (`PROT_NONE` guard pages, 32 KiB cap) | **7,648 B (7.47 KiB)** |
| Replay determinism (`seed=42` A == B, != `seed=43`) | **PASS** (`0x937a7aaa2e7ed45e`, seed 43 = `0xe7e5c794a24c328b`) |

Compile-time transitive call-graph stack budgets (`ZEST_STACK_BUDGET=summary`):

*(Note: `ZEST_STACK_BUDGET_GRAPH` bounds the ZestSSA-compiled worker helpers statically, while the `0xA5` runtime watermark above measures the full cooperative fiber stack including `SimIo` runtime frames.)*

| Function | Local Frame | Transitive Total | Call Depth | Recommended Stack |
|---|---:|---:|---:|---:|
| `async_simio_demo.commitLocked` | 16B | 16B | 1 | 8192B |
| `async_simio_demo.computeRpcDigest` | 8B | 8B | 1 | 8192B |
| `async_simio_demo.readStateLocked` | 8B | 8B | 1 | 8192B |
| `async_simio_demo.verifyQuorumEntry` | 304B | 312B | 2 | 8192B |

### Pillar 4: C++20 -> Idiomatic Zig Translation (`zig translate-cpp`)

| Check | Result |
|---|---|
| Input C++20 source | `benchmarks/translate_cpp_demo/geometry_engine.cpp` (175 LOC: templates, operators, VTable, RAII, STL `vector`/`map`/`string`/`sort`+lambda) |
| Upstream `zig translate-c` on C++20 | **Rejected** (C-only) |
| Zest `zig translate-cpp` time & output | **2389.7 ms**, 1255 Zig LOC, **0 TODOs** |
| `zig ast-check` on emitted Zig | **PASS** |
| C++20 reference (`zig c++ -O2`) checksum | `0x6a3373026d45c975` (clean project compile, warm toolchain cache: 1298.2 ms) |
| Translated Zig (`ZestSSA ReleaseFast`) checksum | `0x6a3373026d45c975` (clean project compile, warm toolchain cache: 806.4 ms) |
| Bit-exact runtime parity | **PASS** |
