# Interfaces & Polymorphism in Core `.zest`

Zest v0.2 adds Go-style **structural `interface` types** to Core `.zest` (`-fzest`), along with owned polymorphic containers (`Box(I)`, `Rc(I)`, `Weak(I)`), read-only projections (`I.Const`), interior mutability (`Cell`, `RefCell`), and safe read-only-borrowed `*View` cursors.

---

## 1. Structural `interface` Declarations & Satisfaction

An `interface` declares a set of method signatures using `Self` for the receiver. Any concrete `struct` (or `union`/`enum`) that implements those methods with matching signatures satisfies the interface **structurally**—there is no `implements` keyword or boilerplate.

```zig
const Greeter = interface {
    fn greet(self: *const Self) []const u8;
};

const Counter = interface {
    fn get(self: *const Self) i64;
    pub fn add(self: *Self, delta: i64) void;
};

const MemCounter = struct {
    value: i64,

    pub fn get(self: *const MemCounter) i64 {
        return self.value;
    }

    pub fn add(self: *MemCounter, delta: i64) void {
        self.value += delta;
    }
};

// Optional compile-time conformance assertion:
comptime {
    Counter.assertImpl(MemCounter);
}
```

- **Implicit coercion:** `&concrete` coerces implicitly to `I` (or `I.from(&concrete)` / `@as(I, &concrete)`).
- **Read-only vs. mutable receivers:** An interface whose virtual methods all take `*const Self` is read-only and accepts both `*const T` and `*T`. An interface with any `*Self` method requires a mutable `*T`.
- **Contextual keyword:** `interface` is a contextual keyword in `.zest`; existing identifiers or fields named `interface` continue to work.

---

## 2. Embedding, O(1) Upcasting, Associated Decls & Default Methods

Interfaces compose by **embedding** other interfaces. Diamond embedding is deduplicated automatically, and upcasting from a sub-interface to any direct or transitive super-interface is an O(1) vtable slice projection.

```zig
const Closer = interface {
    fn close(self: *Self) void;
};

const Reader = interface {
    fn readByte(self: *Self) ?u8;
};

const ReadCloser = interface {
    Reader;
    Closer;
};

fn takeReader(r: Reader) ?u8 {
    return r.readByte();
}

fn demo(rc: ReadCloser) ?u8 {
    defer rc.close();
    return takeReader(rc); // O(1) implicit upcast ReadCloser -> Reader
}
```

### Associated Declarations & Auto-Forwarding

Interfaces may contain `pub const` / `const` declarations and non-virtual `pub fn` helpers. Embedded interfaces' `pub const` and `pub fn` declarations are automatically forwarded onto the outer interface:

```zig
const Stream = interface {
    pub const Mode = enum { text, binary };
    pub const MAGIC: u32 = 0x5A45_5354;

    fn writeBlock(self: *Self, bytes: []const u8) usize;

    pub fn writeString(self: Self, s: []const u8) usize {
        return self.writeBlock(s);
    }
};
```

### Default Virtual Methods

Virtual methods inside an `interface` can provide a default body. Concrete types may omit those methods to inherit the default, or override them while still participating in polymorphic dispatch:

```zig
const BaseDriver = interface {
    fn getType(self: *const Self) u32;

    fn getScale(self: *const Self) u32 {
        return self.getType() * 2;
    }
};
```

---

## 3. Downcasting (`.as(T)`) & Optional Coercions

- **Safe downcasting:** `iface.as(Concrete)` checks the concrete type tag in O(1) and returns `?*Concrete` (or `?*const Concrete` for read-only interfaces / `I.Const`). It returns `null` when the dynamic type does not match, and preserves exact concrete identity even after upcasting (`Sub -> Super`).
- **Optional coercions:** `?*Concrete` coerces to `?I`, `null` coerces to `?I`, and `?Sub` coerces to `?Super`.

```zig
fn inspect(c: Counter) void {
    if (c.as(MemCounter)) |mc| {
        mc.value += 1;
    }
}
```

---

## 4. Read-Only `I.Const` Projection & `Self.Const`

Every interface `I` provides a built-in read-only projection `I.Const` without duplicating vtables:

- `I.Const` omits `*Self` virtual methods altogether at compile time (producing a missing-member error if called), while exposing `*const Self` virtual methods and `Self.Const` helpers without duplicating vtables.
- Both `I` and `*const T` / `*T` coerce to `I.Const`.
- Inside an `interface` body, `Self.Const` refers to the read-only projection of that interface, allowing `pub fn` helpers to declare read-only receivers (`self: Self.Const`).

```zig
const Evaluator = interface {
    fn initState(self: *Self, bias: i32) void;
    fn eval(self: *const Self, x: i32) i32;

    pub fn call(self: Self.Const, x: i32) i32 {
        return self.eval(x);
    }
};

fn evaluateReadOnly(f: Evaluator.Const, x: i32) i32 {
    return f.call(x);
}
```

---

## 5. Heap Ownership: `Box(I)`, `Rc(T)` / `Rc(I)`, `Weak` & `Identity`

An interface value `I` is a non-owning `View` fat pointer—it cannot outlive its backing storage or be stored in long-lived structs. For heap-allocated polymorphic ownership, use `std.zest.Box(I)` or `std.zest.Rc(I)`:

### `std.zest.Box(I)` (Unique Ownership)

- `std.zest.Box(I).init(alloc, concrete_val)` allocates a concrete value behind an interface vtable.
- `std.zest.Box(I).fromBox(concrete_box)` converts an existing `Box(Concrete)` into `Box(I)` with **zero reallocation**.
- Access via `.view()`, `.viewConst()`, and `.as(Concrete)`; clean up with `defer box.deinit(alloc);`.
- Heap-owning concrete types placed in `Box(I)` (or `Rc(I)`) must define a 1-arg consuming `pub fn deinit(self: Self) void` (or `*Self` where supported); allocator-taking `deinit(self, alloc)` hooks are rejected at compile time.

```zig
var concrete = try std.zest.Box(MemCounter).init(alloc, .{ .value = 41 });
var boxed = std.zest.Box(Counter).fromBox(concrete);
defer boxed.deinit(alloc);
boxed.view().add(1);
```

### `std.zest.Rc(T)` / `Rc(I)` & `Weak(T)` / `Weak(I)` (Shared Ownership)

- **`std.zest.Rc(T)`** (8 bytes, concrete): `.get() *const T`, `.getMut() ?*T` (returns `null` unless `strongCount() == 1 and weakCount() == 0`), `.clone()`, `.downgrade() Weak(T)`, `.identity() Identity`, `.strongCount()`, `.weakCount()`, and `defer rc.deinit(alloc);`.
- **`std.zest.Rc(I)`** (16 bytes, polymorphic):
  - `.view()` returns `I` (compile-error on mutable `I`; read-only `I` only, even while `strongCount() > 1`).
  - `.viewConst()` returns `I.Const` for shared reads of mutable `Rc(I)` even when `strongCount() > 1`.
  - `.viewMut()` returns `?I` (compile-error on read-only `I`; returns `null` unless `strongCount() == 1 and weakCount() == 0`).
  - `.as(Concrete) ?*const Concrete` and `.asMut(Concrete) ?*Concrete` (unique-owner check).
  - `Rc(I).fromRc(rc_concrete)` converts `Rc(Concrete)` to `Rc(I)` with zero copy; `rc_sub.upcast(Super)` upcasts while sharing the control block; `.downgrade() Weak(I)`, `.identity() Identity`, and `defer rc.deinit(alloc);`.
- **`std.zest.Weak(T)` / `Weak(I)`** (non-owning weak handle, affine `Owner` requiring `defer weak.deinit(alloc);`):
  - `.upgrade() ?Rc(...)` (returns `null` after the last strong `Rc` drops), `.isAlive() bool`, `.clone()`, `.identity() Identity`.
  - `Weak(I).fromWeak(w_concrete)` and `w_sub.upcast(Super)` support polymorphic weak references.

### `std.zest.Identity` & `std.zest.identityOf`

`std.zest.Identity` is an 8-byte opaque object identity token (`eql`, `hash`) suitable for `HashMap` cycle-detection sets without exposing raw pointer addresses:

```zig
const id = std.zest.identityOf(iface_or_ptr);
```

---

## 6. Interior Mutability & Safe `*View` Cursors

### `std.zest.Cell(T)` & `std.zest.RefCell(T)`

- `std.zest.Cell(T)` provides zero-overhead interior mutability (`.get()`, `.set(v)`, `.replace(v)`) for `Value` types through `*const` receivers, `I.Const`, or shared `Rc`.
- `std.zest.RefCell(T)` provides runtime-checked dynamic borrowing (`.borrow()`, `.borrowMut()`, `.tryBorrow()`, `.tryBorrowMut()`), returning RAII guards (`Ref` / `RefMut`) cleaned up with `defer guard.deinit();`. Access the inner value via `guard.get().*` (and `guard.getConst().*` on `RefMut`). If `T` owns heap resources, clean up the cell itself with `defer cell.deinit(alloc);`.
- Both `Cell` and `RefCell` must live in a runtime `var` or heap allocation (`Box`/`Rc`), not a `const` local or comptime constant.

### Safe `*View` Cursors

Core `.zest` classifies structs **structurally** (not by name suffix): any struct holding borrowed fields (such as `[]const T` or `*const T`) and no `Owner` fields is a `View`, regardless of its name (for example, `SpanReader`). A `*View` cursor is a mutable pointer `*V` to a `View`-universe cursor struct whose borrowed fields are all read-only (`[]const T`, `*const T`, or read-only interfaces). Multiple independent cursors can coexist over the same read-only backing slice, mutate their own cursor offsets or re-slice `self.span = self.span[n..]`, and implement mutable interfaces like `Reader`. By contrast, `*V` to a struct holding mutable borrows (`[]T` or `*T`) remains rejected by `zest.core.type_wall`.

```zig
const SpanReader = struct {
    span: []const u8,
    pos: usize = 0,

    pub fn readByte(self: *SpanReader) ?u8 {
        if (self.pos >= self.span.len) return null;
        const b = self.span[self.pos];
        self.pos += 1;
        return b;
    }
};
```

---

## 7. `-fzest` Safety Rules for Interfaces & Cursors

1. **Non-escaping `View` semantics:** `I` and `I.Const` are `View` fat pointers—they cannot be returned from functions unless tied to parameter 0 (`zest.core.return_borrow`) or stored in long-lived structs (`zest.core.stored_ref`). Use `Box(I)` or `Rc(I)` for owned polymorphic storage.
2. **No dangling locals:** Returning a view or `*View` cursor pointing to a local stack variable fails with `zest.core.dangling_return`.
3. **Aliasing exclusivity:** Mutable interface calls (`*Self`) require exclusive access to the underlying variable (`zest.core.alias_conflict`), while read-only `I.Const` / `*const Self` views allow simultaneous shared access.
4. **Const interior mutability:** `I.Const` omits `*Self` virtual methods altogether at compile time; `zest.core.const_interior_mut` fires when mutating through `*const` (such as `RefCell.Ref.get()` or a `*const` container), calling a `*Self` method inside a `*const Self` default method, or taking a pointer to / mutating a `const` local or comptime constant holding `Cell`/`RefCell`.
