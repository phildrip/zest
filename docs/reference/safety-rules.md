# Core Zest Safety Rules & Diagnostic Catalog

Core Zest static analysis runs unconditionally on `.zest` files and on `.zig` modules compiled with `-fzest` (or `.zest = true` on `std.Build.Module`).

---

## The Seven Core Zest Rules

To keep the checker small, fast, predictable, and free of lifetime syntax, Core Zest enforces seven rules:

1. **Three-Universe Type Wall (`Value`, `Owner`, `View`):** Every type belongs to one universe. Forbidden: `[*]T`, `[*c]T`, `*anyopaque`, `allowzero`, untagged unions, runtime function pointers, `**T`, recursive pointer cycles, and structs mixing `Owner` and `View` fields.
2. **Second-Class Borrows:** References and views (`*T`, `*const T`, `[]T`, `[]const T`) cannot be stored in heap containers or `Owner` structs, nor reassigned through `var` bindings.
3. **Single-Source Return Borrow:** A returned reference or view may only borrow from **parameter 0** (or static literals, `null`, or errors).
4. **Structured Concurrency & Async:** Raw `std.Thread` is disallowed. Concurrency uses `std.zest.Scope` or structured `std.Io` primitives (`Future`, `TaskGroup`, `Channel`, `AsyncMutex`, `selectFirst`, `SimIo`, `Uring`), with `Send`/sync checks and anti-clobber borrow proofs.
5. **Restricted Mutable Globals:** Mutable globals are restricted to `std.atomic.Value` and `std.zest.Mutex`.
6. **Module Boundary:** Core Zest modules cannot call `extern` declarations, `std.posix`/`std.os`/`std.c`, or unchecked user `.zig` modules directly.
7. **Fail-Closed Allowlist:** AIR operations not explicitly allowlisted by `src/zest_core.zig` are rejected by default.

---

## Diagnostic Catalog

### Core Ownership, Borrowing & Concurrency (`zest.core.*`)

| Code | Meaning | Typical Fix |
|---|---|---|
| `zest.core.alias_conflict` | Overlapping mutable borrow, iterator invalidation, use-after-free via live view, overlapping `@memcpy`, or mutating a place borrowed by an active task/scope. | Finish using the borrow before mutating, copy needed scalars first, or use `std.zest.splitAt` / `SlotMap.getTwoMut`. |
| `zest.core.const_interior_mut` | Attempting to mutate through `*const`, mutate `.len`/`.ptr` of a container, or pass `*const` to a mutating call (`deinitOwned`, `replace`). | Pass `*T` (mutable borrow) or use the container's safe mutating method. |
| `zest.core.dangling_return` | Returning a ref/view/allocator pointing to a local stack variable, returning a `Future` holding local borrows, or spawning a local borrow onto a borrowed `Scope`/`TaskGroup` parameter. | Await/cancel tasks before returning, return by `Value`, or move an `Owner` out. |
| `zest.core.double_free` | Calling `deinit`, `await`, `cancel`, or `release` on an already consumed/freed/moved `Owner`, or attempting to destroy a borrowed `Owner`. | Pair initialization with a single `defer`, or take ownership by value / `intoInner` / `pop` / `remove`. |
| `zest.core.global_mut` | Unsynchronized mutable global variable. | Wrap shared mutable globals in `std.atomic.Value` or `std.zest.Mutex(T)`. |
| `zest.core.indirect_call` | Calling through a runtime function pointer. | Use `comptime` function parameters or a tagged union `switch` dispatch. |
| `zest.core.leak` | An affine `Owner` (`Box`, `OwnedSlice`, `SlotMap`, `ArrayList`, `HashMap`, `Future`, `TaskGroup`, `Scope`, `SimIo`, `Uring`, `ProvidedPacket`) exits scope without being destroyed, awaited/canceled, released, or returned — including on `try` error paths. | Add `defer x.deinit(alloc);`, `defer _ = fut.cancel(io);`, `defer group.cancel(io);`, or `defer pkt.release();`. |
| `zest.core.loop_move` | Moving an outer `Owner` inside a loop body where it could execute more than once. | Pass a borrow (`*const T` / `*T`) into the loop, or move out via `std.zest.replace` / `swap`. |
| `zest.core.mutex_bypass` | Directly accessing `.value` or `.raw` on `std.zest.Mutex(T)` or `std.zest.AsyncMutex(T)`. | Access guarded state exclusively through `.withLock(...)` or `.withLockUncancelable(...)`. |
| `zest.core.raw_alloc` | Direct raw allocation (`alloc.alloc`, `alloc.create`, `alloc.free`, `alloc.destroy`) in Core Zest. | Use `std.zest.OwnedSlice(T)`, `std.zest.Box(T)`, `std.zest.SlotMap(T)`, `std.ArrayList`, or `std.HashMap`. |
| `zest.core.reassigned_ref` | Reassigning a `var` holding a borrowed reference/view (`*T`, `[]T`). | Use `const` lexical borrows, or track position with an integer index / `Handle(T)`. |
| `zest.core.return_borrow` | Returning a reference/view not derived from parameter 0 (or static/`null`/error). | Make the borrowed container parameter 0 (`self`), or return a `Value` / `Handle(T)`. |
| `zest.core.spawn_unsync` | Spawning a non-`Send` type or unsynchronized mutable alias into a concurrent task/thread. | Pass `Value` data, `*const T` (read-only), `*std.zest.Mutex(T)`, `*std.zest.AsyncMutex(T)`, `*std.zest.Channel(T)`, or `*std.atomic.Value(T)`. |
| `zest.core.stored_ref` | Storing a borrowed reference/view into a global, heap container, or `Owner` struct. | Store owned data (`OwnedSlice`), a `Handle(T)`, or `(offset, len)` indices. |
| `zest.core.type_wall` | Type violates the `Value` / `Owner` / `View` wall (e.g. mixing `Owner` + `View` in one struct, `**T`, recursive pointer cycle, untagged union). | Separate owners and views; use `SlotMap(T)` + `Handle(T)` for graphs or `?Box(Node)` for owned trees. |
| `zest.core.unsafe_cast` | Unsafe cast rejected in AIR checker. | Use `std.zest.pod` for byte views or checked integer conversions (`@intCast`). |
| `zest.core.unsafe_mem` | Unsafe memory operation bypassing bounds or ownership invariants. | Use safe slice/container operations (`@memcpy`, `@memmove`, `std.zest.pod`). |
| `zest.core.unsupported_op` | Fail-closed rejection of a non-allowlisted AIR instruction in Core Zest. | Rewrite with allowlisted Core Zest constructs, or isolate in a `.zig` substrate module. |
| `zest.core.untrusted_call` | Calling a non-Zest user `.zig` function, `std.posix`/`std.os`/`std.c`, or an unsafe `std.Io` method from Core Zest. | Move OS/FFI glue to a `.zig` substrate module or use `std.zest` / safe `std.Io` APIs. |
| `zest.core.use_after_move` | Using/returning/mutating an `Owner` after it was moved, moving a live `std.zest.Uring` by value, using an uninitialized `Uring`, or shallow-copying `Owner` elements from a container. | Borrow with `*const T` instead of moving; extract container owners via `pop`/`remove`/`fetchRemove`/`intoInner`/`replace`. |

### Raw Unsafe Escape Rejections (`zest.raw.*`)

Emitted by `src/zest_check.zig` during Sema when raw unsafe syntax appears in Core Zest:

| Code | Rejected Construct | Safe Alternative |
|---|---|---|
| `zest.raw.addrspace_cast` | `@addrSpaceCast` | Isolate in `.zig` substrate |
| `zest.raw.align_cast` | `@alignCast` | `std.zest.pod` |
| `zest.raw.const_cast` | `@constCast` | Pass mutable `*T` / `[]T` |
| `zest.raw.c_ptr` | `[*c]T` C pointers | Slice `[]T` / `[]const T` at `.zig` boundary |
| `zest.raw.extern_ffi` | `extern` declarations | Isolate FFI in `.zig` substrate |
| `zest.raw.field_parent_ptr` | `@fieldParentPtr` | `SlotMap(T)` + `Handle(T)` or pass parent explicitly |
| `zest.raw.inline_asm` | `asm` / inline assembly | Isolate in `.zig` substrate |
| `zest.raw.int_from_ptr` | `@intFromPtr` | Isolate in `.zig` substrate |
| `zest.raw.many_ptr` | `[*]T` unbounded many-item pointer | Bounded slice `[]T` / `[]const T` |
| `zest.raw.ptr_cast` | `@ptrCast`, `allowzero`, or non-POD/padded byte reinterpretation | `std.zest.pod` on padding-free POD types |
| `zest.raw.ptr_from_int` | `@ptrFromInt` | Isolate in `.zig` substrate |
| `zest.raw.runtime_safety_off` | `@setRuntimeSafety(false)` | Rely on `ZestSSA` range/BCE optimization |
| `zest.raw.volatile_cast` | `@volatileCast` | Isolate MMIO/hardware registers in `.zig` substrate |

### Definite Initialization (`zest.uninit.*`)

| Code | Meaning | Typical Fix |
|---|---|---|
| `zest.uninit.read` | Reading an `undefined` variable, uninitialized buffer, empty container backing buffer, or copying implicit struct padding bytes. | Initialize explicitly, or use `std.zest.OutSlice(T)`, `std.zest.BoundedArray(T, N)`, or `std.Io.Writer.fixed`. |
| `zest.uninit.conditional` | Reading a variable that was only initialized on some control-flow branches. | Initialize before the branch or ensure every branch assigns a value. |
