# Safety Without Lifetimes

Most memory-safe systems languages choose between two extremes:
- **Garbage collection / reference counting** (Go, Swift): simple syntax, runtime overhead and pause/cycle costs.
- **First-class lifetimes** (Rust): zero runtime cost, but `'a` annotations, variance, HRTB, and borrow-checker complexity across struct graphs.

Core Zest takes a third path: **compile-time memory, aliasing, initialization, and concurrency safety with zero lifetime syntax**, achieved through three structural invariants.

---

## 1. The Three-Universe Type Wall

Every type in Core Zest is classified into exactly one of three universes:

```mermaid
flowchart TD
    V["Universe 1: Value<br/>u32, f64, POD structs, enums,<br/>Handle(T)<br/>Freely copyable"]
    O["Universe 2: Owner<br/>Box(T), OwnedSlice(T), SlotMap(T),<br/>BoundedArray(T, N) (non-heap, no deinit),<br/>ArrayList, HashMap, Future, TaskGroup,<br/>Scope, SimIo, Uring<br/>Affine (move-only; heap owners must consume)"]
    R["Universe 3: View (Ref)<br/>*T, *const T, []T, []const T,<br/>OutSlice(T), Channel(T)<br/>Second-class lexical borrow"]
    O -->|"borrows"| R
    V -->|"borrows"| R
```

- **`Value` types** are freely copied and contain no heap ownership or borrowed pointers.
- **`Owner` types** are **affine**: moving transfers ownership, using after move is `zest.core.use_after_move`, freeing twice is `zest.core.double_free`, and dropping without cleanup on any branch (including `try` early returns) is `zest.core.leak`.
- **`View` types** are **second-class borrows**: they exist only in lexical scopes, function parameters, and return values. They can **never** be stored inside an `Owner` struct, heap container, or global (`zest.core.stored_ref` / `zest.core.type_wall`), and `var` reference bindings cannot be reassigned (`zest.core.reassigned_ref`).

Because borrows never escape into heap structs, the compiler never needs lifetime parameters on struct definitions (`struct Foo<'a>` does not exist).

---

## 2. Single-Source Return Borrows

What about functions that return a borrowed slice or pointer (like `SlotMap.get(self, h) ?*const T` or `OwnedSlice.constSlice(self) []const T`)?

Core Zest uses a single deterministic rule (**Rule 3**):

> **A returned `View` may only borrow from parameter 0** (or static literals, `null`, or errors).

That one rule covers 99% of container methods (`self` is always parameter 0) while letting the checker resolve return-borrow provenance in O(1) without lifetime annotations or whole-program inference. If a function needs to return something derived from two different inputs, it returns a `Value` (such as a `Handle(T)` or index) or an `Owner`.

---

## 3. Local Exclusivity & Structured Concurrency

Within a function body, Core Zest tracks active shared and mutable borrows across control flow:

- **Exclusivity (`zest.core.alias_conflict`):** You cannot mutate or `deinit` an `Owner` while a `View` borrowing it is still live. Disjoint struct fields, constant indices/ranges, `std.zest.splitAt`, `SlotMap.getTwoMut`, `@memmove`, and read-only `std.Io.Reader.fixed` views are statically recognized as non-overlapping.
- **Anti-clobber concurrency:** When you pass `&local_state` into `std.zest.TaskGroup` or `std.zest.Scope`, Core Zest locks `local_state` against conflicting mutation until `.await(io)` / `.cancel(io)` / `.waitAll()` joins the task, and forbids returning the `Future` or `TaskGroup` while it holds local stack borrows (`zest.core.dangling_return`).
- **Definite initialization (`UninitChecker`):** Tracks initialization state across branches, loops, struct padding, and write-only buffers (`OutSlice`, `BoundedArray`, `std.Io.Writer.fixed`).

## The Trade-Off, Honestly Stated

You **cannot** write a zero-copy parser struct that stores `input: []const u8` inside an `Owner` struct alongside an `ArrayList`, nor an intrusive doubly-linked list of raw `*Node` pointers. Instead, you store `(offset, len)` ranges or `Handle(T)` indices in a `SlotMap(T)` — trading arbitrary reference graphs for zero lifetime annotations, fast compilation, and data-oriented memory layouts.
