# Profiling CPU & Heap Memory with `std.zest.pprof`

`std.zest.pprof` (`lib/std/zest/pprof.zig`) is a built-in, libc-free CPU and heap profiler modeled after Go's `runtime/pprof`. It emits standard Google `perftools.profiles.Profile` `.pb.gz` files readable directly by `go tool pprof`, plus built-in `pprof -top` text tables.

Because CPU sampling uses Linux's per-process `ITIMER_PROF` + `SIGPROF` rather than `perf_event_open`, it requires **zero elevated privileges** — it works under `perf_event_paranoid=4`, inside unprivileged Docker/Podman containers, and on locked-down CI runners.

---

## CPU Profiling (`CpuProfile`)

`CpuProfile` installs an async-signal-safe `SIGPROF` handler that unwinds frame pointers into a static lock-free ring buffer (zero allocations, zero locks, zero syscalls inside the signal handler). On `stop()`, it resolves symbols from `/proc/self/maps` and `/proc/self/exe` ELF64 `.symtab`/`.strtab` (falling back cleanly to hex addresses on stripped binaries).

> **File boundary note:** Because `CpuProfile` installs Linux signal handlers (`SIGPROF`) and `pprof.Profile` owns raw slice tables for protobuf serialization, place your profiling entry point in a `.zig` harness file that imports and exercises your checked `.zest` application modules.

Create `cpu_profile_demo.zig`:

```zig
const std = @import("std");
const pprof = std.zest.pprof;

fn hotWork(iters: usize) u64 {
    var acc: u64 = 1;
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        acc = (acc *% 6364136223846793005) +% 1442695040888963407;
    }
    return acc;
}

test "profile CPU and print top table" {
    if (comptime @import("builtin").os.tag != .linux) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    var cpu = try pprof.CpuProfile.start(gpa, .{
        .hz = 250,
        .symbolize = true,
    });
    errdefer {
        if (cpu.stop()) |prof| {
            var p = prof;
            p.deinit();
        } else |_| {}
    }

    const res = hotWork(20_000_000);
    std.mem.doNotOptimizeAway(res);

    var profile = try cpu.stop();
    defer profile.deinit();

    // Render a built-in `pprof -top` summary without external tools.
    var top = std.Io.Writer.Allocating.init(gpa);
    defer top.deinit();
    try profile.formatTop(&top.writer, 10);
    std.debug.print("\n{s}\n", .{top.written()});

    // Or write a standard gzip-compressed profile for `go tool pprof`:
    // try profile.writeFile(io, "cpu.pb.gz");
}
```

Run it:

```bash
zest test -OReleaseFast cpu_profile_demo.zig
```

### Practical Notes for `CpuProfile`

- **Linux only:** Returns `error.Unsupported` on non-Linux OSes.
- **One active profiler per process:** Calling `CpuProfile.start` while another `CpuProfile` is running returns `error.AlreadyRunning`. After `stop()`, you can cleanly start another capture.
- **Sampling rate:** `hz` must be in `1..4000` (default `250`). `error.InvalidFrequency` is returned outside that range.
- **Frame pointers:** Unwinding walks frame pointers (`x86`, `x86_64`, `aarch64`). `ZestSSA` preserves frame pointers by default; if compiling with LLVM in `ReleaseFast`, pass `-fno-omit-frame-pointer` for deep stacks.
- **Non-trivial duration:** `ITIMER_PROF` ticks on CPU time (not wall sleep time). Sample at least ~50–100 ms of active CPU work at 250 Hz to gather meaningful counts.

---

## Heap & Allocator Profiling (`AllocProfiler`)

`AllocProfiler` wraps any `std.mem.Allocator` and tracks four standard `pprof` heap metrics per call stack:

- `alloc_objects` / `alloc_space` — cumulative allocations since `init`
- `inuse_objects` / `inuse_space` — live unfreed allocations at the moment of `snapshot()`

It is thread-safe, cross-platform, and allocates its own internal tables directly from the backing allocator (never recursing into itself).

Create `heap_profile_demo.zig`:

```zig
const std = @import("std");
const pprof = std.zest.pprof;

test "profile allocations with AllocProfiler" {
    const gpa = std.testing.allocator;

    // sample_rate = 0 records 100% of allocations (exact mode).
    // For low-overhead production sampling, use e.g. `.sample_rate = 512 * 1024`.
    var prof = pprof.AllocProfiler.init(gpa, .{
        .sample_rate = 0,
        .symbolize = true,
    });
    defer prof.deinit();

    const alloc = prof.allocator();

    var a = try std.zest.OwnedSlice(u8).init(alloc, 1024);
    defer a.deinit(alloc);
    var b = try std.zest.OwnedSlice(u8).init(alloc, 4096);
    defer b.deinit(alloc);

    const totals = prof.stats();
    try std.testing.expectEqual(@as(i64, 2), totals.inuse_objects);
    try std.testing.expectEqual(@as(i64, 5120), totals.inuse_space);

    var snap = try prof.snapshot(gpa);
    defer snap.deinit();

    var top = std.Io.Writer.Allocating.init(gpa);
    defer top.deinit();
    try snap.formatTop(&top.writer, 10);
    try std.testing.expect(top.written().len > 0);
}
```

---

## Writing `.pb.gz` Files & Inspecting with `go tool pprof`

Every `pprof.Profile` supports three output methods:

- `profile.formatTop(&writer, max_entries)` — prints a flat/cumulative `pprof -top` table directly to any `std.Io.Writer`.
- `profile.writePbGz(&writer)` / `profile.writePb(&writer)` — streams gzip-compressed or raw protobuf bytes.
- `profile.writeFile(io, "cpu.pb.gz")` — writes a gzip-compressed `.pb.gz` file directly using `std.Io`.

Inspect saved files with Go's standard `pprof` CLI:

```bash
# Flat & cumulative top functions
go tool pprof -top cpu.pb.gz

# Interactive flamegraph & callgraph web UI
go tool pprof -http=:8080 cpu.pb.gz

# Heap profiles: inspect live memory vs total allocation churn
go tool pprof -top -inuse_space heap.pb.gz
go tool pprof -top -alloc_space heap.pb.gz
```

---

## Further Reading

- [`std.zest` Standard Library Reference](../reference/std-zest.md#profiling-stdzestpprof)
- [Profiling CPU+GPU Traces in Perfetto](trace-cpu-gpu-perfetto.md)
