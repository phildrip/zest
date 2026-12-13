# Structuring the `.zest` / `.zig` Safety Boundary

Zest intentionally has **no inline `unsafe {}` block**. Instead, safety is enforced at the **module boundary**:

- **Core `.zest` modules** (or `.zig` modules built with `-fzest` / `.zest = true`) are statically verified with a fail-closed allowlist. They cannot declare `extern` functions, touch `std.posix`/`std.os`/`std.c`, write inline assembly, or cast raw pointers.
- **Substrate `.zig` modules** (plain `.zig` compiled without `-fzest`) compile identically to stock Zig 0.17.1. They isolate irreducible unsafe operations — C FFI, OS syscalls, `io_uring` ring buffers, `mmap` slabs, SIMD intrinsics — behind small, auditable interfaces.

```mermaid
flowchart LR
    A["Application & State Machines (.zest)<br/>100% Core Zest Verified"]
    B["Audited Substrate (.zig)<br/>FFI / Syscalls / Hardware"]
    C["OS Kernel / C Libraries"]
    A -->|"Value / View / std.zest APIs"| B
    B -->|"extern / syscalls / mmap"| C
```

---

## Real Examples in `lib/std/zest/`

Zest's own standard library follows this exact split:

| Subsystem | Core `.zest` Engine (Statically Verified) | Audited `.zig` Substrate (Irreducible Unsafe) |
|---|---|---|
| **`SlotMap(T)`** | `lib/std/zest/slot_map.zest` — `Handle(T)` bit layout, `SlotMeta`, generation retirement, disjointness proofs, cursor scan | `lib/std/zest/slot_map_arena.zig` — SoA `ArrayListUnmanaged` backing storage, OOM rollback, recursive `deinitOwned` |
| **`Uring`** | `lib/std/zest/uring_sched.zest` — `StackClass`, `FiberId`, `CancelStatusWord`, `IoReadyFifo`, `FutexBucketState`, `ProvidedPacketHandle` | `lib/std/zest/uring_kernel.zig` — `contextSwitch` trampolines, `mmap` `FiberSlab`, raw `io_uring` SQ/CQ + `PBUF_RING` |

Notice the pattern: **all state machines, index arithmetic, generation transitions, and protocol invariants live in `.zest`**, while the `.zig` shell is kept as thin as possible and audited line-by-line.

---

## How the Boundary Rule Works

Core Zest Rule 6 (`zest.core.untrusted_call`, `zest.raw.extern_ffi`) enforces two directions:

1. **`.zig` → `.zest` is always allowed:** A plain `.zig` entrypoint (`main.zig`, server shell, FFI wrapper) can import and call any `.zest` module directly.
2. **`.zest` → non-Zest `.zig` is rejected by default:** A `.zest` module cannot directly call functions in an unchecked user `.zig` module or `extern` C symbols. Instead:
   - Invert control: have the `.zig` substrate call into the `.zest` state machine (passing `[]const u8` / `[]u8` / `OutSlice` / `Value` structs), **or**
   - Pass standard Zig 0.17 capability interfaces (`std.mem.Allocator`, `std.Io`, `std.Io.Reader`, `std.Io.Writer`) from `.zig` into `.zest`.

### Inverted-Control Pattern (Recommended)

```zig
// protocol.zest — 100% Core Zest, zero unsafe code
const std = @import("std");

pub const Action = enum { need_more, reply_ok, close };

pub fn handleFrame(input: []const u8, out: *std.zest.OutSlice(u8)) !Action {
    if (input.len == 0) return .close;
    if (std.mem.eql(u8, input, "PING\n")) {
        try out.appendSlice("PONG\n");
        return .reply_ok;
    }
    return .need_more;
}
```

```zig
// driver.zig — thin unchecked substrate (or std.zest.Uring host)
const std = @import("std");
const protocol = @import("protocol.zest");

pub fn processSocketBytes(rx: []const u8, tx_backing: []u8) ![]const u8 {
    var out = std.zest.OutSlice(u8).init(tx_backing);
    const action = try protocol.handleFrame(rx, &out);
    if (action == .reply_ok) return out.written();
    return &.{};
}
```

Because `protocol.zest` takes only `[]const u8` and `*std.zest.OutSlice(u8)`, it is:
- 100% verified by `-fzest` (zero aliasing, zero uninit reads, zero leaks).
- Trivially fuzzable and unit-testable without sockets or FFI.
- Directly optimizable by `ZestSSA` using proven `noalias` facts.

---

## Checklist for Auditing `.zig` Substrates

When you do write an unchecked `.zig` substrate:
- Keep it small and isolated in its own directory (e.g., `src/sys/` or `src/ffi/`).
- Validate all lengths, alignments, and null pointers at the FFI boundary before constructing Zig slices (`[]T` / `[]const T`).
- Never expose `[*]T`, `[*c]T`, or `*anyopaque` across the boundary into `.zest`; expose `Value` handles (like `Handle(T)`), slices, or `std.Io` / `std.mem.Allocator` capabilities.
- Document every invariant at the top of the `.zig` file explaining *why* it cannot be `.zest`.
