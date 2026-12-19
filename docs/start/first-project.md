# Your First Zest Project

This tutorial walks through three steps:

1. Writing a small Core `.zest` file with owned heap memory (`std.zest.OwnedSlice`).
2. Intentionally introducing a **use-after-free** (reading memory after freeing it) and watching `zest check` reject it at compile time.
3. Fixing the bug and building with `ZestSSA` in `ReleaseFast` mode.

Files ending in `.zest` are checked unconditionally by the Core Zest static analyzer — no extra flags required.

---

## Step 1: Catching a Real Use-After-Free

Create `hello_uaf.zest`:

```zig
const std = @import("std");

fn buggySum(alloc: std.mem.Allocator) !u32 {
    var buf = try std.zest.OwnedSlice(u32).init(alloc, 4);
    buf.slice()[0] = 10;
    buf.slice()[1] = 20;
    buf.slice()[2] = 30;
    buf.slice()[3] = 40;

    const view: []const u32 = buf.constSlice();
    buf.deinit(alloc);

    // Bug: reading `view` after `buf` was freed!
    return view[0] + view[3];
}

pub fn main() !void {
    const sum = try buggySum(std.heap.page_allocator);
    std.debug.print("sum = {d}\n", .{sum});
}

test "buggy sum" {
    _ = try buggySum(std.testing.allocator);
}
```

Run `zest check`:

```bash
zest check hello_uaf.zest
```

In stock Zig `0.17.1`, this compiles with zero errors and reads freed memory at runtime. Zest rejects it statically with `zest.core.alias_conflict` — pointing at the `deinit` call, where `view` borrowed `buf`, and where `view` is read afterward.

---

## Step 2: Fixing Ownership & Borrowing

Move `buf.deinit(alloc)` into a `defer` so `buf` is freed automatically on every exit path and `view` never outlives it. Create `hello_safe.zest`:

```zig
const std = @import("std");

fn safeSum(alloc: std.mem.Allocator) !u32 {
    var buf = try std.zest.OwnedSlice(u32).init(alloc, 4);
    defer buf.deinit(alloc);

    const items = buf.slice();
    items[0] = 10;
    items[1] = 20;
    items[2] = 30;
    items[3] = 40;

    var total: u32 = 0;
    for (buf.constSlice()) |v| {
        total += v;
    }
    return total;
}

pub fn main() !void {
    const sum = try safeSum(std.heap.page_allocator);
    std.debug.print("sum = {d}\n", .{sum});
}

test "safe sum" {
    const sum = try safeSum(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 100), sum);
}
```

Verify with `zest check` and run the test:

```bash
zest check hello_safe.zest
zest test hello_safe.zest
```

What Zest also proves automatically on `safeSum`:
- **No leak on early error return:** Remove the `defer` and Zest emits `zest.core.leak`.
- **No double-free:** Calling `buf.deinit(alloc)` twice emits `zest.core.double_free`.
- **No uninitialized read:** Reading uninitialized local memory emits `zest.uninit.read`.

---

## Step 3: Building with `ZestSSA`

Compile an executable with `ZestSSA` (default-on for Release builds, or explicitly `-fno-llvm`):

```bash
zest build-exe -OReleaseFast -fno-llvm hello_safe.zest
```

Because `hello_safe.zest` is checked Core Zest, the compiler feeds its static exclusivity and immutability proofs directly into `ZestSSA` — enabling `noalias`, bounds-check elimination in `ReleaseSafe`, and overlap-check-free SIMD loop vectorization.

To integrate `.zest` modules into a `build.zig` project (or scaffold one via `zest init --zest`), set `.zest = true` on any `std.Build.Module`:

```zig
const core_mod = b.createModule(.{
    .root_source_file = b.path("src/core.zest"),
    .target = target,
    .optimize = optimize,
    .zest = true,
});
```

---

## Where to Go Next

- Write a safe zero-LLVM GPU compute kernel: [Your First Safe GPU Kernel](first-gpu-kernel.md)
- Build trees and cyclic graphs without raw pointers: [Trees & Cyclic Graphs with `SlotMap(T)`](../guides/graphs-with-slotmap.md)
- Write deterministic async tests: [Deterministic Simulation with `SimIo`](../guides/deterministic-sim.md)
- Review every static rule and error code: [Safety Rules & Diagnostic Catalog](../reference/safety-rules.md)
