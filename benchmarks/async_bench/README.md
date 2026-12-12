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
- **Honest `std.Io.Uring` status on Upstream Zig 0.17.1 vs Zest:** Stock upstream Zig `0.17.1` ships a broken `std.Io.Uring` implementation that fails to compile (`lib/std/Io/Uring.zig:2405:14: error: enum '@typeInfo(Io.Operation).@"union".tag_type.?' has no member named 'net_accept'`), so upstream Zig benchmarks its shipping `std.Io.Threaded` backend (using `std.heap.smp_allocator`, bounded 4-thread pool for `async`, 1:1 OS threads with 64 KiB stacks for `concurrent`). Zest fixes and hardens `std.Io.Uring` (full `io_uring` TCP/UDP networking, configurable fiber stack budgets, cancellation/group/idle-context safety fixes) and benchmarks **both** `std.Io.Uring` (4 OS threads, 64 KiB fiber stacks, `log2_ring_entries = 11` for HTTP / `10` for runtime) and `std.Io.Threaded` head-to-head — plus `std.zest.SimIo` deterministic single-thread cooperative M:N fibers in Part B (`.schedule_strategy = .fifo`, 32 KiB stacks, `guard_pages = false`, `measure_stack_watermark = false`, no cross-core sync).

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
| Zest (`-fzest` + ZestSSA, `Uring` 4W) | 308,284 | 159 | 832 | 3,392 | 4.09 | `128a00e861ad1465` |
| Zest (`-fzest` + ZestSSA, `Threaded`) | 290,057 | 176 | 696 | 3,392 | 18.28 | `128a00e861ad1465` |
| Upstream Zig 0.17.1 (LLVM, `Threaded`) | 305,045 | 173 | 648 | 3,136 | 17.41 | `128a00e861ad1465` |
| Rust (`tokio`, 4W `epoll`) | 298,208 | 170 | 648 | 3,264 | 3.59 | `128a00e861ad1465` |
| Go (`goroutines`, 4P `epoll`) | 272,158 | 178 | 1,936 | 3,648 | 5.26 | `128a00e861ad1465` |
| Pure C (4W `epoll` `SO_REUSEPORT`) | 319,791 | 152 | 696 | 3,392 | 2.29 | `128a00e861ad1465` |

#### Concurrency C = 512

| Language / Runtime | Throughput (req/s) | p50 (µs) | p99 (µs) | p99.9 (µs) | Peak RSS `VmHWM` (MiB) | Checksum |
|---|---:|---:|---:|---:|---:|---|
| Zest (`-fzest` + ZestSSA, `Uring` 4W) | 301,666 | 1,568 | 5,376 | 6,272 | 11.09 | `128a00e861ad1465` |
| Zest (`-fzest` + ZestSSA, `Threaded`) | 266,667 | 1,856 | 5,568 | 6,592 | 135.59 | `128a00e861ad1465` |
| Upstream Zig 0.17.1 (LLVM, `Threaded`) | 269,228 | 1,840 | 5,440 | 6,528 | 134.71 | `128a00e861ad1465` |
| Rust (`tokio`, 4W `epoll`) | 311,067 | 1,520 | 5,376 | 6,976 | 5.70 | `128a00e861ad1465` |
| Go (`goroutines`, 4P `epoll`) | 284,847 | 1,616 | 5,696 | 7,552 | 8.54 | `128a00e861ad1465` |
| Pure C (4W `epoll` `SO_REUSEPORT`) | 296,902 | 1,488 | 5,504 | 7,232 | 5.56 | `128a00e861ad1465` |

#### Concurrency C = 2048

| Language / Runtime | Throughput (req/s) | p50 (µs) | p99 (µs) | p99.9 (µs) | Peak RSS `VmHWM` (MiB) | Checksum |
|---|---:|---:|---:|---:|---:|---|
| Zest (`-fzest` + ZestSSA, `Uring` 4W) | 254,330 | 7,872 | 17,920 | 26,624 | 35.09 | `128a00e861ad1465` |
| Zest (`-fzest` + ZestSSA, `Threaded`) | 213,705 | 9,472 | 14,080 | 16,384 | 537.77 | `128a00e861ad1465` |
| Upstream Zig 0.17.1 (LLVM, `Threaded`) | 217,513 | 9,344 | 13,824 | 15,360 | 536.91 | `128a00e861ad1465` |
| Rust (`tokio`, 4W `epoll`) | 266,809 | 7,552 | 16,640 | 25,856 | 12.88 | `128a00e861ad1465` |
| Go (`goroutines`, 4P `epoll`) | 233,205 | 8,576 | 14,976 | 19,456 | 20.35 | `128a00e861ad1465` |
| Pure C (4W `epoll` `SO_REUSEPORT`) | 274,193 | 7,104 | 14,720 | 17,920 | 17.56 | `128a00e861ad1465` |

**Key Part A takeaways:**
- **Zest `std.Io.Uring` M:N fibers vs `std.Io.Threaded` (apples-to-apples jump):** Switching Zest from `std.Io.Threaded` (the only compiling backend in stock upstream Zig 0.17.1) to Zest's hardened `std.Io.Uring` cuts peak RSS by **4.5x at C=64** (`4.09` vs `18.28 MiB`), **12.2x at C=512** (`11.09` vs `135.59 MiB`), and **15.3x at C=2048** (`35.09` vs `537.77 MiB`) while boosting throughput by **+6.3% at C=64**, **+13.1% at C=512**, and **+19.0% at C=2048**.
- **Head-to-head against Rust Tokio, Go, and Pure C `epoll`:** Zest `std.Io.Uring` outperforms Go across all three tiers (`308k` vs `272k` at C=64, `302k` vs `285k` at C=512, `254k` vs `233k` at C=2048), beats Pure C `epoll` at C=512 (`301.7k` vs `296.9k`) with the lowest p99.9 latency of all 6 runtimes (`6,272 µs`), beats Rust Tokio at C=64 (`308.3k` vs `298.2k`), and stays within **4.7%** of Rust Tokio (`254.3k` vs `266.8k`) and **7.2%** of Pure C `epoll` (`274.2k`) at C=2048.
- **Where Rust Tokio & Pure C still win on memory:** Stackless futures (Rust `12.88 MiB` at C=2048) and manual state-machine C (`17.56 MiB` at C=2048) use ~2–2.7x less RSS at C=2048 than stackful 64 KiB fibers (`35.09 MiB` touched across 2,048 fibers), while Zest compiles **12.5x faster than Upstream Zig LLVM** and **2.3x faster than Rust** with full `-fzest` compile-time safety checks.

---

### Part B — Pure In-Process Async Runtime Micro-Suite (Zero Kernel TCP Noise, Pinned 4 Cores)

Median of 5 runs after 1 warmup; exact per-process peak RSS via `/proc/self/status` `VmHWM`. 100% bit-exact checksum parity across all 7 configurations.

#### Workload 1: `fanout_fanin` (50 batches x 1,000 structured tasks = 50,000 ops)

| Language / Runtime | Median Wall (ms) | Throughput (ops/s) | Peak RSS (MiB) | Checksum |
|---|---:|---:|---:|---|
| Zest (`std.Io.Uring` 4W) | 36.304 | 1,377,259 | 3.09 | `0x2f0f11378e36fe28` |
| Zest (`std.Io.Threaded`) | 20.950 | 2,386,635 | 2.79 | `0x2f0f11378e36fe28` |
| Zest (`std.zest.SimIo` 1T fibers) | 14.680 | 3,405,995 | 6.12 | `0x2f0f11378e36fe28` |
| Upstream Zig 0.17.1 (`Threaded`) | 7.538 | 6,633,059 | 1.76 | `0x2f0f11378e36fe28` |
| Rust (`tokio` 4W) | 15.501 | 3,225,598 | 3.50 | `0x2f0f11378e36fe28` |
| Go (`goroutines` 4P) | 9.493 | 5,267,039 | 7.47 | `0x2f0f11378e36fe28` |
| Pure C (`pthreads` 4W pool, per-task submit) | 9.804 | 5,099,959 | 1.96 | `0x2f0f11378e36fe28` |

#### Workload 2: `channel_ring` (64 tasks, bounded cap-16 channels, 200,000 hops)

| Language / Runtime | Median Wall (ms) | Throughput (ops/s) | Peak RSS (MiB) | Checksum |
|---|---:|---:|---:|---|
| Zest (`std.Io.Uring` 4W) | 81.819 | 2,444,420 | 3.71 | `0x9f286abcb02307e4` |
| Zest (`std.Io.Threaded`) | 102.509 | 1,951,048 | 18.07 | `0x9f286abcb02307e4` |
| Zest (`std.zest.SimIo` 1T fibers) | 12.805 | 15,618,899 | 2.07 | `0x9f286abcb02307e4` |
| Upstream Zig 0.17.1 (`Threaded`) | 102.111 | 1,958,653 | 17.32 | `0x9f286abcb02307e4` |
| Rust (`tokio` 4W `mpsc`) | 13.542 | 14,768,867 | 3.54 | `0x9f286abcb02307e4` |
| Go (`goroutines` 4P `chan`) | 8.448 | 23,674,242 | 2.48 | `0x9f286abcb02307e4` |
| Pure C (64 `pthreads` + mutex/condvar) | 103.109 | 1,939,695 | 2.45 | `0x9f286abcb02307e4` |

#### Workload 3: `mutex_cancel_race` (64 tasks x 100 structured cancel races + mutex = 6,400 ops)

| Language / Runtime | Median Wall (ms) | Throughput (ops/s) | Peak RSS (MiB) | Checksum |
|---|---:|---:|---:|---|
| Zest (`std.Io.Uring` 4W) | 8.595 | 744,619 | 4.26 | `0x14bcb3f0c7e9c380` |
| Zest (`std.Io.Threaded`) | 93.909 | 68,151 | 40.97 | `0x14bcb3f0c7e9c380` |
| Zest (`std.zest.SimIo` 1T fibers) | 8.899 | 719,182 | 3.43 | `0x14bcb3f0c7e9c380` |
| Upstream Zig 0.17.1 (`Threaded`) | 74.618 | 85,770 | 38.81 | `0x14bcb3f0c7e9c380` |
| Rust (`tokio` 4W 2x `spawn` + `select!` + `abort`) | 5.627 | 1,137,373 | 3.48 | `0x14bcb3f0c7e9c380` |
| Go (`goroutines` 4P `select` + `WithCancel`) | 4.634 | 1,381,096 | 7.01 | `0x14bcb3f0c7e9c380` |
| Pure C (`pthreads` + `cond_timedwait`) | 119.560 | 53,530 | 3.61 | `0x14bcb3f0c7e9c380` |

**Key Part B takeaways:**
- **Zest `std.Io.Uring` M:N cancellation & channel jump over `Threaded`:** On `mutex_cancel_race`, Zest `std.Io.Uring` achieves **8.60 ms** (**10.9x faster** than Zest `Threaded`'s 93.91 ms, **8.7x faster** than Upstream Zig 0.17.1 `Threaded`'s 74.62 ms, **13.9x faster** than Pure C `pthreads`'s 119.56 ms, and even ahead of single-threaded `SimIo`'s 8.90 ms) at **9.6x lower RSS** (`4.26` vs `40.97 MiB`). On `channel_ring`, `std.Io.Uring` cuts RSS by **4.9x** (`3.71` vs `18.07 MiB`) and runs **25% faster** than `Threaded` (`81.82` vs `102.51 ms`), though `Io.Queue` still routes wakeups through kernel `IORING_OP_FUTEX_WAIT`/`FUTEX_WAKE` whereas Go (`8.45 ms`), `SimIo` (`12.81 ms`), and Tokio (`13.54 ms`) park/wake purely in userspace.
- **Where Upstream Zig LLVM, Go, Rust, and C win:** Upstream Zig LLVM's `std.Io.Threaded` (`7.54 ms`) and Go (`9.49 ms`) / C (`9.80 ms`) lead `fanout_fanin` (Zest `std.Io.Uring` allocates/links a fiber per `group.async` task at `36.30 ms`, while `SimIo` finishes in `14.68 ms`, ahead of Tokio's `15.50 ms`). Go leads `channel_ring` (`8.45 ms`) and `mutex_cancel_race` (`4.63 ms`), followed by Rust Tokio (`5.63 ms`).

---

### Clean Local Build Times (Warm Toolchain / Crate Cache, Median of 3)

| Language / Toolchain | HTTP Server Build (ms) | Runtime Suite Build (ms) |
|---|---:|---:|
| Zest (`-fzest -fno-llvm` ZestSSA) | 960.3 | 1,076.4 |
| Upstream Zig 0.17.1 (LLVM) | 12,029.8 | 12,932.2 |
| Rust (`cargo clean -p` + `--release`, warm `tokio` deps, `lto = "thin"`, `codegen-units = 1`) | 2,233.8 | 2,681.5 |
| Go (`go build`, warm stdlib cache) | 145.5 | 110.6 |
| Pure C (`cc -O3 -march=native -pthread`) | 128.0 | 125.1 |

Zest (`-fzest` + ZestSSA) compiles **12.5x faster** than Upstream Zig LLVM (`960 ms` vs `12,030 ms`) and **2.3x faster** than Rust's clean crate rebuild (warm `tokio` deps, ThinLTO; `2,234 ms`) while running full Core `.zest` safety verification and compiling both `std.Io.Uring` and `std.Io.Threaded` backends.

---

### Part C — Compile-Time Async Safety & Deterministic Simulation Matrix

| Capability | Zest (`-fzest` + `std.zest`) | Upstream Zig 0.17.1 (`std.Io`) | Rust (`tokio`) | Go (`goroutines`) | Pure C (`epoll` / `pthreads`) |
|---|---|---|---|---|---|
| **Leaked-future / detached-task prevention** | **Compile error (`zest.core.leak`)** — affine `Future`/`TaskGroup` must be awaited or canceled on every path | None — unjoined `Future`/`Group` silently leaks or crashes | `#[must_use]` warning only; `tokio::spawn` detaches silently | None — leaked goroutines persist until exit | None — manual `epoll` state machine & `pthread_join` |
| **Zero-heap stack-frame borrows into spawned tasks** | **Compile-time verified** by `TaskGroup` borrow/alias checker | Unchecked — dangling stack pointer is silent UB | Forbidden by `'static` bound on `tokio::spawn` (requires `Arc` heap alloc) | Escapes silently to GC heap | Unchecked — dangling stack pointer is silent UB |
| **Direct mutex / channel bypass protection** | **Compile error (`zest.core.mutex_bypass` / `alias_conflict`)** — data-owning `AsyncMutex`, disjoint `Channel` borrows | None — raw `Io.Mutex` separate from guarded data | Safe (`Mutex<T>` owns data), runtime lock | None — `sync.Mutex` separate from data (`-race` runtime only) | None — manual `pthread_mutex_t` discipline |
| **Static transitive call-graph fiber stack budgets** | **Built-in (`ZEST_STACK_BUDGET_GRAPH`)** + `PROT_NONE` guard pages | None | None (stackless state machines; heap-boxed recursive futures) | None (runtime dynamic stack growth) | None (manual `pthread_attr_setstacksize` guessing) |
| **Built-in deterministic simulation testing (DST)** | **Built-in (`std.zest.SimIo`)** — bit-exact seeded replay, virtual time travel (1,200h in ~15 ms) | None | External (`madsim` / `turmoil` + feature flags) | Stdlib `testing/synctest` (fake-clock bubble; no seeded scheduler replay or I/O fault injection) | None (manual syscall interposition) |
