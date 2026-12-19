# Benchmarks & Reproducible Methodology

Every number on this page is measured directly by the reproducible benchmark suites in `benchmarks/` — with bit-exact checksum verification across all compilers and languages, warm toolchain caches, and zero cherry-picking.

Reference hardware for all tables below:
- **CPU:** AMD Ryzen 7 5700G (16 logical cores, 59.4 GiB RAM), `-mcpu=native`
- **OS:** Linux 7.0.0 (`x86_64`)
- **Compilers:** Zest `0.1.0-dev.157+zig.0.17.1` (baseline tables below) through Wave P4 `0.1.0-dev.185+zig.0.17.1` (`ZestSSA`), Upstream Zig `0.17.1` (`LLVM` & `-fno-llvm`), Rust `1.99.1` (`tokio 1.54.2`), Go `1.25.4`, Pure C (`gcc 15.2.0 -O3 -pthread`)

> **Wave P1–P4 Update (`2026-12-16`):** Subsequent `ZestSSA` optimization waves (loop rotation, scalar promotion, hot-path layout, counted unroll, `br_table` heuristics, and `bswap32`/BMI/AVX2 passes) lifted the 10-kernel `ReleaseFast` suite (`benchmarks/run_all.zig`) to **1.18× faster total runtime** and **1.28×–1.32× geomean speedup** vs Upstream Zig `0.17.1` LLVM, and achieved **3.6× faster cold compile time** (`39.2 s` vs `141.7 s`) with `0.98%` faster `hb-static.cc` runtime (`1.761 s` vs `1.778 s`) on 50k-LOC `winnow` (`benchmarks/winnow_vs_llvm.zig`). The detailed tables below reflect the pre-Wave-P1 baseline snapshot (`dev.157`).

---

## Suite 1: 4-Pillar Zest vs Upstream Zig 0.17.1

Reproduce with:
```bash
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig              # Full run (3 clean compiles, 1 warmup + 5 timed runs)
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig -- --quick   # Fast CI smoke pass
```

### Pillar 1 — Clean Project Compile Time & 10-Kernel Runtime (`benchmarks/kernels.zig`)

- **Clean compile (`ReleaseSafe`):** Zest `ZestSSA` **595.0 ms** (**7.58× faster** than Upstream Zig LLVM's `4,512.4 ms`); Zest `-fzest` **638.0 ms** (**7.07× faster**).
- **Clean compile (`ReleaseFast`):** Zest `ZestSSA` **472.4 ms** (**7.68× faster** than LLVM's `3,629.6 ms`); Zest `-fzest` **501.4 ms** (**7.24× faster**).
- **Medium-scale compile (`zest-tests/bench.zig`, 957 LOC):** `ReleaseSafe` **703.5 ms** vs `5,123.9 ms` (**7.28×**); `ReleaseFast` **543.2 ms** vs `5,146.4 ms` (**9.47×**).
- **10-kernel pure-compute geomean (10/10 bit-exact checksum parity):**
  - `ReleaseSafe`: ZestSSA **0.94×** LLVM (**5.16×** Upstream `-fno-llvm`); `-fzest` **0.93×** LLVM.
  - `ReleaseFast`: ZestSSA **0.90×** LLVM; `-fzest` **0.91×** LLVM (net speedup from static `noalias` proofs on `matmul_f64` `5.00 → 4.80 ms` and `dot_f64` `8.60 → 7.85 ms`).
- **Notable wins vs Upstream Zig 0.17.1 LLVM:** `saxpy_f32` (**3.42×–3.83×**), `matmul_f64` (**2.93×–3.22×**, aided by upstream Zig 0.17.1's `LoopVectorization = false`), `fnv1a_json_scan` (**1.04×–1.18×**), `utf8_validate` (**1.05×–1.25×**).
- **Honest gaps where LLVM wins:** `crc32_stream` (**0.11×**), `sha256_bench` (**0.30×–0.31×**), `ReleaseFast` `dot_f64` (**0.72×–0.78×**), and stripped ELF binary size (`7.0–9.6 MiB` vs LLVM/LLD's `260–402 KiB` due to self-hosted linker section padding).

### Pillar 2 — Static Memory, Aliasing, Uninit, Data-Race & Async Safety

- Upstream Zig 0.17.1 (`ReleaseSafe`): **0 / 7** bugs caught statically.
- Zest (`-fzest` / `.zest`): **8 / 8** bugs caught statically (`zest.core.alias_conflict`, `double_free`, `leak`, `return_borrow`, `global_mut`, `zest.uninit.read`), plus safe counterpart `09_safe_zest_counterpart.zest` passing.

### Pillar 3 — Structured Async + `SimIo` DST + Static Stack Budgets

| Metric | Measured Value (`benchmarks/async_simio_demo.zest`) |
|---|---|
| Chaos seeds simulated | **50** (50/50 distinct traces, identical commutative checksum) |
| Virtual time simulated | **1,200.0 hours** (`4,320,004 s`) |
| Real wall-clock runtime | **15.27 ms** (**282,842,702×** real time) |
| Fibers / context switches | 300 fibers / 15,684 switches (52 canceled) |
| Peak fiber stack watermark (`PROT_NONE` guard pages) | **7,648 B (7.47 KiB)** |
| Replay determinism (`seed=42` A == B, != `seed=43`) | **PASS** |

### Pillar 4 — C++20 → Idiomatic Zig Translation (`zig translate-cpp`)

- Input: `benchmarks/translate_cpp_demo/geometry_engine.cpp` (175 LOC: templates, VTables, RAII, STL).
- Output: 1,255 Zig LOC, **0 TODOs**, `zig ast-check` PASS, bit-exact checksum parity (`0x6a3373026d45c975`) against `zig c++ -O2`, clean compile **806.4 ms** (ZestSSA) vs `1,298.2 ms` (`zig c++ -O2`).

---

## Suite 2: 5-Way Async Benchmark (Zest vs Zig vs Rust Tokio vs Go vs C)

Reproduce with:
```bash
python3 benchmarks/async_bench/run_async_bench.py --cache-dir .async_bench_cache
```

Servers pinned to cores `0-3` via `taskset`; shared Go load generator pinned to cores `4-7`. Every HTTP response verified against golden hash `128a00e861ad1465` with 0 errors.

### Part A — Minimal Keep-Alive HTTP/1.1 Server (Concurrency C = 2048)

| Language / Runtime | Throughput (req/s) | p50 (µs) | p99 (µs) | p99.9 (µs) | Peak RSS `VmHWM` (MiB) |
|---|---:|---:|---:|---:|---:|
| **Zest (`-fzest` + ZestSSA, `Uring` 4W)** | **251,710** | 8,128 | **13,440** | 18,944 | **23.94** |
| Zest (`-fzest` + ZestSSA, `Threaded`) | 210,373 | 9,728 | 14,208 | 15,744 | 537.79 |
| Upstream Zig 0.17.1 (LLVM, `Threaded`) | 218,903 | 9,216 | 14,208 | 18,176 | 536.84 |
| Rust (`tokio`, 4W `epoll`) | 270,441 | 7,488 | 15,616 | 24,064 | 13.03 |
| Go (`goroutines`, 4P `epoll`) | 239,672 | 8,448 | 14,464 | 17,664 | 20.33 |
| Pure C (4W `epoll` `SO_REUSEPORT`) | 258,100 | 7,808 | 14,592 | 18,688 | 17.43 |

- Switching from `std.Io.Threaded` to Zest's Data-Oriented `Uring` cuts peak RSS **22.5×** at C=2048 (`23.94` vs `537.79 MiB`) and achieves the **lowest C=2048 p99 latency of all 6 runtimes** (`13,440 µs`).

### Part B — Pure In-Process Async Runtime Micro-Suite (Pinned 4 Cores)

| Runtime | `fanout_fanin` (ms) | `channel_ring` (ms) | `mutex_cancel_race` (ms) |
|---|---:|---:|---:|
| **Zest (`Uring` 4W)** | **11.92** (4.20M ops/s) | **11.06** (18.08M ops/s) | **6.11** (1.05M ops/s) |
| Zest (`SimIo` 1T fibers) | 15.31 | 12.72 | 8.84 |
| Upstream Zig 0.17.1 (`Threaded`) | 7.15 | 100.45 | 75.86 |
| Rust (`tokio` 4W) | 15.86 | 13.71 | 5.18 |
| Go (`goroutines` 4P) | 9.95 | 7.85 | 4.86 |
| Pure C (`pthreads`) | 9.61 | 102.68 | 122.14 |

### Clean Local Build Times (Async HTTP Server, Warm Toolchain/Crate Cache)

| Toolchain | Clean HTTP Server Build (ms) |
|---|---:|
| **Zest (`-fzest -fno-llvm` ZestSSA)** | **998.7** |
| Upstream Zig 0.17.1 (LLVM) | 12,029.7 |
| Rust (`--release`, ThinLTO, warm `tokio` deps) | 2,255.0 |
| Go (`go build`, warm stdlib) | 150.8 |
| Pure C (`cc -O3 -pthread`) | 129.2 |

See `benchmarks/README.md` and `benchmarks/async_bench/README.md` for full per-kernel and per-concurrency tables (`C=64`, `C=512`, `C=2048`).
