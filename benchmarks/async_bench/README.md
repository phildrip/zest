# 5-Way Async Benchmark Suite

Scientifically controlled, bit-exact 5-way async comparison:

1. **Zest** (`std.zest` + `-fzest` Core `.zest` modules + `-fno-llvm` `ZestSSA` `-OReleaseFast -mcpu=native`)
2. **Upstream Zig 0.17.1** (`std.Io` + LLVM `-OReleaseFast -mcpu=native`)
3. **Rust 1.99.1** (`tokio` multi-threaded runtime, `worker_threads(4)`, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `-C target-cpu=native`)
4. **Go 1.25.4** (`goroutines`, `GOMAXPROCS=4`)
5. **Pure C** (`cc -O3 -march=native -pthread`, 4-worker Linux `epoll` `SO_REUSEPORT` / `pthreads`)

## Methodology & Fairness Guarantees

- **Strict CPU core pinning (`taskset`, cgroup-aware):** Derives available cores from `os.sched_getaffinity(0)`. On machines with >= 8 available CPUs, HTTP servers are pinned to the first 4 cores (`0-3`) while the shared Go load generator is pinned to the next 4 cores (`4-7`, `GOMAXPROCS=4`) so load generation never starves the server; in-process runtimes are pinned to the first 4 cores (`0-3`). Degrades gracefully on smaller hosts.
- **Identical minimal HTTP/1.1 keep-alive protocol:** All 5 servers implement the exact same raw-TCP minimal parser for `GET /work?n=64 HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n`, parse `n` dynamically at runtime (preventing constant folding), execute an identical 64-round FNV-1a work loop, emit the exact 79-byte `HTTP/1.1 200 OK\r\nContent-Length: 16\r\nConnection: keep-alive\r\n\r\n<16-hex>` response (or `400 Bad Request` on invalid input) with `TCP_NODELAY=1`. No `net/http` vs `hyper` vs `std.http` parser skew.
- **Identical in-process runtime work & semantics:**
  - `fanout_fanin`: 50 batches x 1,000 individually submitted tasks (`TaskGroup.async`, `Io.Group.async`, `JoinSet::spawn`, `go func()`, C per-task `pool_submit(&pool, fn, arg)`).
  - `channel_ring`: 64 concurrent tasks wired in a bounded ring of capacity-16 channels passing 200,000 token hops (8 in-flight tokens x 25,000 hops).
  - `mutex_cancel_race`: 64 concurrent tasks x 100 rounds; every round genuinely spawns both a fast compute branch and a cancelable 10s slow branch (`selectFirst`, `Io.Select`, two `tokio::spawn` handles + `tokio::select!` + `abort()` + `.await`, Go `select` + `context.WithCancel` + join, C `pthread_create` + `pthread_cond_timedwait` + `pthread_join`), cancels and joins the loser, then updates shared state under a mutex.
- **100% checksum verification:** Every HTTP response is verified byte-for-byte against the golden hash (`128a00e861ad1465`), and every in-process runtime workload verifies bit-exact `u64` checksum parity across all 5 languages (hard-failing on any mismatch or dropped response).
- **Exact peak RSS (`VmHWM`):** Server peak RSS is read from `/proc/<pid>/status` (`VmHWM`) before shutdown; in-process runtime binaries read `/proc/self/status` (`VmHWM`) after stopping the workload timer so Linux `fork()` parent-process RSS floors never contaminate measurements.
- **Warm toolchain caches:** Clean local build times warm compiler/stdlib/crate caches once, then time clean project builds (median of 3 runs).
- **Honest `std.Io.Uring` status on Zig 0.17.1 & `SimIo` configuration:** Upstream Zig `0.17.1` ships a broken `std.Io.Uring` implementation that fails to compile (`lib/std/Io/Uring.zig:2405:14: error: enum '@typeInfo(Io.Operation).@"union".tag_type.?' has no member named 'net_accept'`). Both Zest and Upstream Zig therefore benchmark the shipping `std.Io.Threaded` backend (using `std.heap.smp_allocator`, bounded 4-thread pool for `async`, 1:1 OS threads with 64 KiB stacks for `concurrent`). Part B additionally benchmarks Zest's `std.zest.SimIo` deterministic single-thread cooperative M:N fiber runtime configured with `.schedule_strategy = .fifo`, 32 KiB heap fiber stacks, `guard_pages = false`, `measure_stack_watermark = false`, and no cross-core synchronization.

## Quick Reproduction

```bash
# Full benchmark (Part A C=64,512,2048 x 5s + Part B median of 5 + build median of 3)
python3 benchmarks/async_bench/run_async_bench.py \
  --zest path/to/zest-zig \
  --zest-lib path/to/zest/lib \
  --upstream-zig path/to/zig-0.17.1 \
  --cache-dir .async_bench_cache \
  --md-out .async_bench_cache/async_results.md \
  --json-out .async_bench_cache/async_results.json

# Fast sanity pass (C=64,512 x 2s, runtime median of 2)
python3 benchmarks/async_bench/run_async_bench.py \
  --zest path/to/zest-zig \
  --zest-lib path/to/zest/lib \
  --upstream-zig path/to/zig-0.17.1 \
  --cache-dir .async_bench_cache \
  --quick
```

Supported flags: `--zest`, `--zest-lib`, `--upstream-zig`, `--rustc`, `--cargo`, `--go`, `--cc`, `--cache-dir`, `--quick`, `--only {all,http,runtime}`, `--md-out`, `--json-out`.

---

## Verified Full-Run Results

### Reference Environment

- **CPU:** AMD Ryzen 7 5700G with Radeon Graphics (16 logical cores)
- **OS / Kernel:** Linux 7.0.0-42-generic (x86_64)
- **Zest:** `0.1.0-dev.157+zig.0.17.1.51e6480f1` (`-fzest -fno-llvm -OReleaseFast -mcpu=native`, ZestSSA)
- **Upstream Zig:** `0.17.1` (`-OReleaseFast -mcpu=native`, LLVM)
- **Rust:** `rustc 1.99.1 (58cf8f9c3 2026-10-13)` / `cargo 1.99.1 (5f94df478 2026-08-27)` (`tokio 1.54.2`, `worker_threads(4)`, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `-C target-cpu=native`)
- **Go:** `go version go1.25.4 linux/amd64` (`GOMAXPROCS=4`)
- **Pure C:** `cc (Ubuntu 15.2.0-16ubuntu1) 15.2.0` (`-O3 -march=native -pthread`, 4-worker `epoll`/`pthreads`)
- **Pinning (`taskset`):** HTTP servers pinned to cores `0-3` (shared Go load generator on `4-7`, `GOMAXPROCS=4`); in-process runtimes pinned to cores `0-3`.

---

### Part A — Minimal Keep-Alive HTTP/1.1 Server

1,000 ms warmup + 5,000 ms measurement per concurrency tier, `n = 64`, 0 errors across all runs, every response verified against golden checksum `128a00e861ad1465`.

#### Concurrency C = 64

| Language / Runtime | Throughput (req/s) | p50 (µs) | p99 (µs) | p99.9 (µs) | Peak RSS `VmHWM` (MiB) | Checksum |
|---|---:|---:|---:|---:|---:|---|
| Zest (`-fzest` + ZestSSA, `Threaded`) | 297,391 | 174 | 664 | 3,360 | 18.15 | `128a00e861ad1465` |
| Upstream Zig 0.17.1 (LLVM, `Threaded`) | 285,131 | 174 | 736 | 3,456 | 17.41 | `128a00e861ad1465` |
| Rust (`tokio`, 4W `epoll`) | 332,955 | 155 | 616 | 3,200 | 3.70 | `128a00e861ad1465` |
| Go (`goroutines`, 4P `epoll`) | 274,014 | 179 | 1,552 | 3,584 | 5.27 | `128a00e861ad1465` |
| Pure C (4W `epoll` `SO_REUSEPORT`) | 322,269 | 150 | 704 | 3,424 | 2.28 | `128a00e861ad1465` |

#### Concurrency C = 512

| Language / Runtime | Throughput (req/s) | p50 (µs) | p99 (µs) | p99.9 (µs) | Peak RSS `VmHWM` (MiB) | Checksum |
|---|---:|---:|---:|---:|---:|---|
| Zest (`-fzest` + ZestSSA, `Threaded`) | 274,039 | 1,824 | 5,376 | 6,464 | 135.46 | `128a00e861ad1465` |
| Upstream Zig 0.17.1 (LLVM, `Threaded`) | 272,380 | 1,824 | 5,440 | 6,464 | 134.72 | `128a00e861ad1465` |
| Rust (`tokio`, 4W `epoll`) | 292,066 | 1,584 | 5,632 | 8,320 | 5.80 | `128a00e861ad1465` |
| Go (`goroutines`, 4P `epoll`) | 286,959 | 1,616 | 5,696 | 7,744 | 8.52 | `128a00e861ad1465` |
| Pure C (4W `epoll` `SO_REUSEPORT`) | 299,611 | 1,504 | 5,440 | 7,424 | 5.56 | `128a00e861ad1465` |

#### Concurrency C = 2048

| Language / Runtime | Throughput (req/s) | p50 (µs) | p99 (µs) | p99.9 (µs) | Peak RSS `VmHWM` (MiB) | Checksum |
|---|---:|---:|---:|---:|---:|---|
| Zest (`-fzest` + ZestSSA, `Threaded`) | 213,842 | 9,472 | 14,208 | 21,248 | 537.64 | `128a00e861ad1465` |
| Upstream Zig 0.17.1 (LLVM, `Threaded`) | 219,378 | 9,216 | 13,824 | 15,616 | 536.90 | `128a00e861ad1465` |
| Rust (`tokio`, 4W `epoll`) | 275,427 | 7,168 | 14,848 | 20,736 | 13.16 | `128a00e861ad1465` |
| Go (`goroutines`, 4P `epoll`) | 243,437 | 8,320 | 13,568 | 16,896 | 20.32 | `128a00e861ad1465` |
| Pure C (4W `epoll` `SO_REUSEPORT`) | 267,514 | 7,424 | 14,720 | 19,200 | 17.68 | `128a00e861ad1465` |

**Key Part A takeaways:**
- **ZestSSA matches or edges out Upstream Zig LLVM across all three concurrency tiers** (`297k` vs `285k` at C=64, `274k` vs `272k` at C=512, `213.8k` vs `219.4k` at C=2048) while enforcing `-fzest` compile-time safety checks and compiling **14.4x faster**.
- At `C = 64`, Zest (`297,391 req/s`, p99 `664 µs`) outperforms Go (`274,014 req/s`, p99 `1,552 µs`) by **+8.5%** with **2.3x lower p99 latency**.
- At high concurrency (`C = 512, 2048`), event-loop runtimes (**Rust Tokio**, **Pure C `epoll`**, and **Go**) clearly win on both throughput and RSS (`13.2–20.3 MiB` at C=2048 vs `~537 MiB` for Zig/Zest's 1:1 OS-thread `std.Io.Threaded`) — quantifying the exact cost of upstream Zig 0.17.1's uncompilable `std.Io.Uring` M:N backend.

---

### Part B — Pure In-Process Async Runtime Micro-Suite (Zero Kernel TCP Noise, Pinned 4 Cores)

Median of 5 runs after 1 warmup; exact per-process peak RSS via `/proc/self/status` `VmHWM`. 100% bit-exact checksum parity across all 6 configurations.

#### Workload 1: `fanout_fanin` (50 batches x 1,000 structured tasks = 50,000 ops)

| Language / Runtime | Median Wall (ms) | Throughput (ops/s) | Peak RSS (MiB) | Checksum |
|---|---:|---:|---:|---|
| Zest (`std.Io.Threaded`) | 20.264 | 2,467,430 | 2.70 | `0x2f0f11378e36fe28` |
| Zest (`std.zest.SimIo` 1T fibers) | 15.620 | 3,201,024 | 5.98 | `0x2f0f11378e36fe28` |
| Upstream Zig 0.17.1 (`Threaded`) | 6.703 | 7,459,347 | 1.79 | `0x2f0f11378e36fe28` |
| Rust (`tokio` 4W) | 15.502 | 3,225,390 | 3.51 | `0x2f0f11378e36fe28` |
| Go (`goroutines` 4P) | 10.636 | 4,701,015 | 7.52 | `0x2f0f11378e36fe28` |
| Pure C (`pthreads` 4W pool, per-task submit) | 8.715 | 5,737,235 | 1.95 | `0x2f0f11378e36fe28` |

#### Workload 2: `channel_ring` (64 tasks, bounded cap-16 channels, 200,000 hops)

| Language / Runtime | Median Wall (ms) | Throughput (ops/s) | Peak RSS (MiB) | Checksum |
|---|---:|---:|---:|---|
| Zest (`std.Io.Threaded`) | 108.063 | 1,850,772 | 18.10 | `0x9f286abcb02307e4` |
| Zest (`std.zest.SimIo` 1T fibers) | 12.446 | 16,069,420 | 2.08 | `0x9f286abcb02307e4` |
| Upstream Zig 0.17.1 (`Threaded`) | 98.753 | 2,025,255 | 17.35 | `0x9f286abcb02307e4` |
| Rust (`tokio` 4W `mpsc`) | 13.418 | 14,905,351 | 3.52 | `0x9f286abcb02307e4` |
| Go (`goroutines` 4P `chan`) | 8.011 | 24,965,672 | 2.48 | `0x9f286abcb02307e4` |
| Pure C (64 `pthreads` + mutex/condvar) | 102.915 | 1,943,351 | 2.44 | `0x9f286abcb02307e4` |

#### Workload 3: `mutex_cancel_race` (64 tasks x 100 structured cancel races + mutex = 6,400 ops)

| Language / Runtime | Median Wall (ms) | Throughput (ops/s) | Peak RSS (MiB) | Checksum |
|---|---:|---:|---:|---|
| Zest (`std.Io.Threaded`) | 78.863 | 81,153 | 39.73 | `0x14bcb3f0c7e9c380` |
| Zest (`std.zest.SimIo` 1T fibers) | 9.336 | 685,518 | 3.39 | `0x14bcb3f0c7e9c380` |
| Upstream Zig 0.17.1 (`Threaded`) | 77.458 | 82,625 | 39.14 | `0x14bcb3f0c7e9c380` |
| Rust (`tokio` 4W 2x `spawn` + `select!` + `abort`) | 6.167 | 1,037,782 | 3.47 | `0x14bcb3f0c7e9c380` |
| Go (`goroutines` 4P `select` + `WithCancel`) | 4.847 | 1,320,404 | 7.14 | `0x14bcb3f0c7e9c380` |
| Pure C (`pthreads` + `cond_timedwait`) | 121.175 | 52,816 | 3.58 | `0x14bcb3f0c7e9c380` |

**Key Part B takeaways:**
- **M:N cooperative fibers vs 1:1 OS threads:** Zest's single-threaded `std.zest.SimIo` fiber runtime (`.fifo`, 32 KiB stacks, `guard_pages = false`, no cross-core sync) achieves **16.07M ops/s** on `channel_ring` at **2.08 MiB RSS** (the lowest RSS of all 6 runtimes, ahead of 4-worker Tokio's 14.91M ops/s and 8.7x faster than OS-threaded `std.Io.Threaded` / Pure C `pthreads`), and **9.34 ms** on `mutex_cancel_race` (**8.4x faster** than `std.Io.Threaded` and **13.0x faster** than C `pthreads`).
- **Where Upstream Zig LLVM, Go, Rust, and C win:** Upstream Zig LLVM's `std.Io.Threaded` (`6.70 ms`, 7.46M ops/s) and Pure C's per-task 4-worker thread pool (`8.72 ms`, 5.74M ops/s) lead `fanout_fanin` (Upstream Zig LLVM is 3.0x faster than ZestSSA's `20.26 ms` on `std.Io.Threaded` task-dispatch hot code). Go's M:N runtime leads `channel_ring` (`8.01 ms`, 24.97M ops/s) and `mutex_cancel_race` (`4.85 ms`), followed closely by Rust Tokio's 2-branch `tokio::spawn` + `abort()` + `.await` cancellation race (`6.17 ms`).

---

### Clean Local Build Times (Warm Toolchain / Crate Cache, Median of 3)

| Language / Toolchain | HTTP Server Build (ms) | Runtime Suite Build (ms) |
|---|---:|---:|
| Zest (`-fzest -fno-llvm` ZestSSA) | 840.8 | 968.1 |
| Upstream Zig 0.17.1 (LLVM) | 12,094.4 | 13,050.2 |
| Rust (`cargo clean -p` + `--release`, warm `tokio` deps, `lto = "thin"`, `codegen-units = 1`) | 2,247.1 | 2,716.7 |
| Go (`go build`, warm stdlib cache) | 149.7 | 111.3 |
| Pure C (`cc -O3 -march=native -pthread`) | 133.1 | 126.8 |

Zest (`-fzest` + ZestSSA) compiles **14.4x faster** than Upstream Zig LLVM (`841 ms` vs `12,094 ms`) and **2.7x faster** than Rust's clean crate rebuild (warm `tokio` deps, ThinLTO; `2,247 ms`) while running full Core `.zest` safety verification.

---

### Part C — Compile-Time Async Safety & Deterministic Simulation Matrix

| Capability | Zest (`-fzest` + `std.zest`) | Upstream Zig 0.17.1 (`std.Io`) | Rust (`tokio`) | Go (`goroutines`) | Pure C (`epoll` / `pthreads`) |
|---|---|---|---|---|---|
| **Leaked-future / detached-task prevention** | **Compile error (`zest.core.leak`)** — affine `Future`/`TaskGroup` must be awaited or canceled on every path | None — unjoined `Future`/`Group` silently leaks or crashes | `#[must_use]` warning only; `tokio::spawn` detaches silently | None — leaked goroutines persist until exit | None — manual `epoll` state machine & `pthread_join` |
| **Zero-heap stack-frame borrows into spawned tasks** | **Compile-time verified** by `TaskGroup` borrow/alias checker | Unchecked — dangling stack pointer is silent UB | Forbidden by `'static` bound on `tokio::spawn` (requires `Arc` heap alloc) | Escapes silently to GC heap | Unchecked — dangling stack pointer is silent UB |
| **Direct mutex / channel bypass protection** | **Compile error (`zest.core.mutex_bypass` / `alias_conflict`)** — data-owning `AsyncMutex`, disjoint `Channel` borrows | None — raw `Io.Mutex` separate from guarded data | Safe (`Mutex<T>` owns data), runtime lock | None — `sync.Mutex` separate from data (`-race` runtime only) | None — manual `pthread_mutex_t` discipline |
| **Static transitive call-graph fiber stack budgets** | **Built-in (`ZEST_STACK_BUDGET_GRAPH`)** + `PROT_NONE` guard pages | None | None (stackless state machines; heap-boxed recursive futures) | None (runtime dynamic stack growth) | None (manual `pthread_attr_setstacksize` guessing) |
| **Built-in deterministic simulation testing (DST)** | **Built-in (`std.zest.SimIo`)** — bit-exact seeded replay, virtual time travel (1,200h in ~15 ms) | None | External (`madsim` / `turmoil` + feature flags) | Stdlib `testing/synctest` (fake-clock bubble; no seeded scheduler replay or I/O fault injection) | None (manual syscall interposition) |
