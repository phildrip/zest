---
name: zest
description: Write, check, test, and debug Core Zest (.zest) and hybrid .zig/.zest projects with Zest v0.1.2 / v0.2.
---

# Zest Development Skill

Zest is a memory-safe systems language built on Zig 0.17 with compile-time affine/linear ownership, definite initialization, and zero-`unsafe{}`-block safety verification (`-fzest`).

## 1. Quick CLI Inner Loop

```bash
# Fast static safety + type check on a single file
zest check src/main.zest

# Explain any diagnostic code with examples and fixes
zest explain zest.core.leak

# Check toolchain, native async I/O, cache, workspace, and GPU health
zest doctor

# Check for or install Zest toolchain updates
zest update --check

# Build and run project tests (filtered for fast iteration)
zest build test
zest test src/foo.zest --test-filter "handles empty"

# Format and validate syntax
zest fmt src/
zest ast-check src/foo.zest

# Scaffold a new Zest project (.zest = true in build.zig)
zest init --zest
```

## 2. Core `.zest` Mental Model: 3 Universes + File Boundary

Every value in Core `.zest` belongs to one of three universes:

| Universe | Semantics | Examples | Rules |
| :--- | :--- | :--- | :--- |
| **`Value`** | Plain copyable data | `u32`, `bool`, `f64`, POD structs, `BoundedArray`, `Cell(T)`, `Identity` | Freely copied; no cleanup needed |
| **`Owner`** | Affine/linear heap or resource owner | `Box(T)`, `Box(I)`, `Rc(T)`, `Rc(I)`, `Weak(T)`, `Weak(I)`, `RefCell(T)`, `OwnedSlice(T)`, `Arena`, `SlotMap`, `TaskGroup`, `Scope`, `Channel`, `Future`, `ProvidedPacket` | Single or ref-counted owner; must be moved or `deinit()`/`release()`d on every path |
| **`View`** | Non-owning borrow / handle / slice | `[]const T`, `[]T`, `*T`, `*const T`, `I`, `I.Const`, `*View` cursors, `OutSlice(T)`, `Handle`, `std.mem.Allocator` | Cannot outlive its owner; no aliasing mutable borrows |

### Strict File Boundary (Zero `unsafe {}` Blocks)

Zest has **no `unsafe {}` blocks**. Safety is enforced at the file/module boundary:
- **`.zest` files** (and `.zig` modules with `.zest = true` / `-fzest`): Safe Core Zest. Raw pointers (`[*]T`, `[*c]T`), `@ptrCast`, `@ptrFromInt`, `@intFromPtr`, `@extern`, and inline `asm` are rejected at compile time.
- **`.zig` substrate files** (without `-fzest`): Thin, audited OS/FFI/MMIO boundaries (`mmap`, syscalls, hardware rings) that expose safe `Owner`/`View` APIs to `.zest` callers.

## 3. Write This, Not That

| Instead of (Raw Zig) | Write This (Core `.zest`) | Why |
| :--- | :--- | :--- |
| `alloc.alloc(u8, n)` / `alloc.create(T)` | `std.zest.OwnedSlice(u8).init(alloc, n)` / `std.zest.Box(T).init(alloc, v)` | Affine ownership tracked by `-fzest`; prevents leaks & double-frees |
| `var x: [64]u8 = undefined;` | `std.zest.BoundedArray(u8, 64).init()` or `std.zest.OutSlice(u8).init(buf)` | Eliminates uninitialized reads (`zest.uninit.read`) |
| Overlapping `&buf[a..b], &buf[c..d]` | `std.zest.splitAt(u8, buf, mid)` | Disjoint mutable views without `zest.core.alias_conflict` |
| `@ptrCast(*Header, bytes.ptr)` | `std.zest.pod.readInt` / `std.zest.pod` helpers | Safe unaligned/endian byte decoding without `zest.raw.ptr_cast` |
| `std.Thread.spawn(...)` + raw globals | `std.zest.Scope` / `std.zest.TaskGroup` / `std.zest.SimIo` | Structured concurrency & deterministic simulated I/O |
| Ad-hoc pointer graphs | `std.zest.SlotMap` + `Handle` or `std.zest.Arena` | Generational handles prevent dangling pointers & ABA bugs |

## 4. Common `zest.*` Diagnostics & 1-Line Fixes

| Code | Meaning | 1-Line Fix |
| :--- | :--- | :--- |
| `zest.core.leak` | Affine/linear owner still live at scope exit | Add `defer owner.deinit(alloc);` (or `defer pkt.release();` / `return owner;`) |
| `zest.core.use_after_move` | Value read after ownership moved | Borrow a view before moving, or use the destination binding |
| `zest.core.double_free` | Owner destroyed twice or while borrowed | Remove duplicate `deinit()` or move ownership once |
| `zest.core.alias_conflict` | Two simultaneous mutable borrows of same data | Split with `std.zest.splitAt` or narrow the first borrow's scope |
| `zest.core.dangling_return` | Returning a view/pointer to a local | Return by value or return an `Owner` (`Box`/`OwnedSlice`) |
| `zest.core.raw_alloc` | Raw `allocator.alloc`/`create` in `.zest` | Use `std.zest.OwnedSlice`, `std.zest.Box`, or `std.zest.Arena` |
| `zest.uninit.read` | Reading `undefined` before assignment | Initialize with a concrete value (e.g., `0`, `false`, `.{}`) or `OutSlice` |
| `zest.raw.ptr_cast` | `@ptrCast` used in Core `.zest` | Use `std.zest.pod` for bytes, or move FFI cast into a `.zig` substrate |
| `zest.raw.ptr_from_int` | `@ptrFromInt` used in Core `.zest` | Keep MMIO/address-to-pointer conversions in a thin `.zig` substrate |
| `zest.raw.extern_ffi` | `@extern` / `extern fn` in Core `.zest` | Wrap C FFI in a `.zig` substrate exposing safe `.zest` types |

## 5. v0.2 Interfaces, Shared Ownership & Allocation Budgets

- **Structural `interface`:** Go-style structural satisfaction (no `implements` keyword), embedding with O(1) upcasting, default virtual methods, associated `pub const`/`pub fn`, `.as(Concrete)` downcasting, optional coercions (`?*T -> ?I`, `?Sub -> ?Super`), and read-only `I.Const` / `Self.Const` projections.
- **Owned polymorphism (`Box(I)`, `Rc(I)`, `Weak(I)`):**
  - `std.zest.Box(I).fromBox(box_t)` moves a `Box(T)` into `Box(I)` with zero reallocation (`defer b.deinit(alloc)`). Heap-owning concrete types in `Box(I)`/`Rc(I)` require a 1-arg `fn deinit(Self) void`.
  - `std.zest.Rc(T)` provides `.get()`, `.getMut()` (when unique), `.clone()`, `.downgrade() Weak(T)`, and `defer rc.deinit(alloc)`. `std.zest.Rc(I)` provides `.view()` (read-only `I` only), `.viewConst()` (`I.Const`), `.viewMut()` (`?I`, mutable `I` when unique), `Rc(I).fromRc(rc_t)`, `rc_sub.upcast(Super)`, and `.downgrade() Weak(I)`. `Weak(T)`/`Weak(I)` are affine owners requiring `defer weak.deinit(alloc)` with `.upgrade()` / `.isAlive()`, plus `std.zest.Identity` / `std.zest.identityOf(x)`.
- **Interior mutability & cursors:** `std.zest.Cell(T)` (zero-cost `get`/`set`/`replace` for `Value` types), `std.zest.RefCell(T)` (`borrow`/`borrowMut`/`tryBorrow`/`tryBorrowMut` with `defer guard.deinit()`, `guard.get().*`), and safe `*View` read-only cursor structs.
- **Allocation budgets in tests:** Wrap `std.testing.allocator` in `var budget = std.zest.AllocBudget.init(alloc, .{ .max_allocs = ..., .max_peak_bytes = ... });`, pass `budget.allocator()`, and assert `try budget.expectZeroAllocs()` or `try budget.expectMaxPeakBytes(n)`.
