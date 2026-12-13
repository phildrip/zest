# Trees, Back-Pointers & Cyclic Graphs with `SlotMap(T)`

Core Zest forbids raw pointer cycles (`prev: ?*Node, next: ?*Node`) and `**T` at compile time (`zest.core.type_wall`). Instead of fighting borrow-checker lifetimes or paying reference-counting overhead, store nodes in a **`std.zest.SlotMap(T)`** and connect them with 4-byte generational **`std.zest.Handle(T)`** values.

## Why `SlotMap(T)` + `Handle(T)`?

- **4-byte typed handles:** `Handle(T)` is a `packed struct(u32)` (`index: u20`, `gen: u12`) — half the size of a 64-bit pointer, copyable (`Value` universe), and type-isolated (`Handle(Node) != Handle(Edge)`).
- **ABA-proof retirement:** `gen == 0` is reserved as `Handle(T).invalid`. Removing a node increments its slot generation; when a slot reaches `maxInt(u12)` (`4095`), it is permanently retired (`gen = 0`, withheld from the freelist) so stale handles can never alias a recycled slot.
- **SoA cache locality:** `SlotMap(T)` separates hot 2-byte `SlotMeta` entries (32 slots per 64-byte cache line) from `values: ArrayListUnmanaged(?T)` payloads and `free_slots: ArrayListUnmanaged(u32)`.
- **Zero reference-cycle leaks:** Dropping the `SlotMap` via `defer map.deinit(alloc)` frees every node — even if nodes form arbitrary cycles — and recursively calls `std.zest.deinitOwned` when `T` itself is an `Owner`.

---

## Building a Tree with Parent Back-Pointers & Cyclic Edges

This complete Core `.zest` example builds a directed graph with parent back-pointers and a cycle, mutates two nodes simultaneously via `getTwoMut`, iterates safely with `nextHandle`, and verifies stale-handle rejection:

```zig
const std = @import("std");
const Handle = std.zest.Handle;
const SlotMap = std.zest.SlotMap;

const Node = struct {
    weight: i32,
    parent: Handle(Node) = .invalid,
    peer: Handle(Node) = .invalid,
};

test "SlotMap cyclic graph, getTwoMut, and borrow-free iteration" {
    const alloc = std.testing.allocator;
    var graph: SlotMap(Node) = .empty;
    defer graph.deinit(alloc);

    const root = try graph.insert(alloc, .{ .weight = 10 });
    const left = try graph.insert(alloc, .{ .weight = 20, .parent = root });
    const right = try graph.insert(alloc, .{ .weight = 30, .parent = root });

    // Wire a cycle: left <-> right, and root -> left.
    if (graph.getMut(root)) |r| r.peer = left;
    if (graph.getTwoMut(left, right)) |pair| {
        pair.first.peer = right;
        pair.second.peer = left;
        pair.first.weight += pair.second.weight;
    }

    try std.testing.expectEqual(@as(i32, 50), graph.get(left).?.weight);
    try std.testing.expect(graph.get(right).?.peer.eql(left));

    // Borrow-free iteration: nextHandle returns a copyable 4B Handle(Node),
    // releasing the borrow on `graph` immediately so getMut is legal in the loop.
    var cursor: usize = 0;
    while (graph.nextHandle(&cursor)) |h| {
        if (graph.getMut(h)) |n| {
            n.weight += 1;
        }
    }
    try std.testing.expectEqual(@as(i32, 11), graph.get(root).?.weight);

    // Removing `right` invalidates its handle immediately; back-pointers become safe null lookups.
    const removed = graph.remove(right);
    try std.testing.expect(removed != null);
    try std.testing.expect(graph.get(right) == null);

    // Reusing the freed slot bumps the generation so `right` stays stale.
    const fresh = try graph.insert(alloc, .{ .weight = 99 });
    try std.testing.expectEqual(right.index, fresh.index);
    try std.testing.expect(fresh.gen == right.gen + 1);
    try std.testing.expect(graph.get(right) == null);
    try std.testing.expectEqual(@as(i32, 99), graph.get(fresh).?.weight);
}
```

---

## Key Operations at a Glance

| Method | Signature | Notes |
|---|---|---|
| `insert` | `insert(*Self, alloc, value: T) !Handle(T)` | O(1); OOM-atomic pre-reservation of all 3 SoA buffers before moving `value`. |
| `remove` | `remove(*Self, h: Handle(T)) ?T` | O(1); moves `T` out (safe for `Owner` elements) and bumps/retires generation. |
| `get` / `getMut` | `get(*const Self, h) ?*const T` / `getMut(*Self, h) ?*T` | O(1) generation-checked lookup; returns `null` if invalid or stale. |
| `getTwoMut` | `getTwoMut(*Self, a, b) ?TwoMut` | Simultaneous disjoint mutable borrows `{ .first, .second }`; returns `null` if `a.index == b.index` or either is stale. |
| `swap` | `swap(*Self, a, b) bool` | In-place swap of two live slots. |
| `nextHandle` | `nextHandle(*const Self, cursor: *usize) ?Handle(T)` | Scans hot 2-byte `SlotMeta` array; returns copyable `Handle(T)` so you can mutate or remove inside the loop. |
| `clearRetainingCapacity` | `clearRetainingCapacity(*Self, alloc) void` | Destroys all live entries, invalidates all old handles, keeps allocated memory. |
| `deinit` | `deinit(*Self, alloc) void` | Recursively cleans up `Owner` elements (`std.zest.deinitOwnedList`) and frees backing buffers. |

## Fixed-Capacity Stack Alternative: `std.zest.Pool(T, capacity)`

If you want zero heap allocation and a compile-time fixed capacity, use `std.zest.Pool(T, capacity)` with `std.zest.PoolHandle(T, capacity)` (`u32` index + `u32` generation, permanent retirement at `maxInt(u32)`).

## Further Reading

- [Data-Oriented Design & Core Zest](../under-the-bonnet/data-oriented-design.md) — Why generational handle arenas outperform pointer-chasing graphs on modern CPUs.
- [`std.zest` Reference](../reference/std-zest.md) — Full API details for `SlotMap`, `Handle`, and `Pool`.
