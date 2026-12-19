# Migrating an Existing Zig 0.17 Project to Zest

Plain `.zig` files compile identically under Zest and stock Zig `0.17.1` (`builtin.zig_version` stays `0.17.1`, `builtin.zig_version_string` stays `"0.17.1"`). You do **not** need a flag-day rewrite — adopt `-fzest` incrementally, one module at a time.

---

## Step 1: Drop In the Zest Compiler

Build your existing Zig 0.17.1 project with Zest's `zest` binary without changing any code:

```bash
/path/to/zest/zest build
/path/to/zest/zest build test
```

Your existing `build.zig`, `build.zig.zon`, and `.zig` modules work as-is, and `ReleaseSafe`/`ReleaseFast` `x86_64` builds immediately benefit from `ZestSSA`'s compile speed.

---

## Step 2: Enable `-fzest` on One Leaf Module

Pick a pure logic module first (parser, codec, state machine, numerical kernel — anything without direct `std.posix` / `extern` calls).

You can opt in either via `build.zig` or by renaming the file to `.zest`:

```zig
// In build.zig:
const codec_mod = b.createModule(.{
    .root_source_file = b.path("src/codec.zig"),
    .target = target,
    .optimize = optimize,
    .zest = true, // Enables Core Zest static safety checks on this module
});
```

Or run `zest check` directly on a single file during exploration:

```bash
zest check -fzest src/codec.zig
```

---

## Step 3: Replace Common Unsafe Patterns

When `-fzest` flags an existing Zig pattern, use the idiomatic `std.zest` replacement:

| Existing Zig Pattern | Diagnostic | Idiomatic Core Zest Replacement |
|---|---|---|
| `const buf = try alloc.alloc(u8, n); defer alloc.free(buf);` | `zest.core.raw_alloc` | `var buf = try std.zest.OwnedSlice(u8).init(alloc, n); defer buf.deinit(alloc);` |
| `const p = try alloc.create(T); defer alloc.destroy(p);` | `zest.core.raw_alloc` | `var b = try std.zest.Box(T).init(alloc, val); defer b.deinit(alloc);` |
| `var raw: [64]u8 = undefined;` passed to writer & manually sliced | `zest.uninit.read` | `var out = std.zest.OutSlice(u8).init(&raw);` or `std.Io.Writer.fixed(&raw)` |
| `@as(*const Hdr, @ptrCast(@alignCast(bytes.ptr))).*` | `zest.raw.ptr_cast` / `align_cast` | `try std.zest.pod.readStruct(Hdr, bytes, 0)` |
| Mutating `buf[0..mid]` and `buf[mid..]` simultaneously | `zest.core.alias_conflict` | `const parts = try std.zest.splitAt(u8, buf, mid);` |
| Intrusive `prev: ?*Node, next: ?*Node` | `zest.core.type_wall` | `std.zest.SlotMap(Node)` + `std.zest.Handle(Node)` (or fixed `std.zest.Pool`) |
| `std.Thread.spawn` + raw `std.Thread.Mutex` | `zest.core.untrusted_call` / `global_mut` | `std.zest.Scope` + `std.zest.Mutex(T)` (or `std.zest.TaskGroup` + `AsyncMutex(T)`) |
| `var ref: *T = &a; ref = &b;` | `zest.core.reassigned_ref` | Use `const` borrows scoped to blocks, or store a `Handle(T)` / index `usize` |
| Storing `[]const u8` inside an `Owner` struct | `zest.core.stored_ref` / `type_wall` | Store `OwnedSlice(u8)` (owned) or `(offset, len)` indices into a shared buffer |
| Returning a borrow derived from parameter 1+ | `zest.core.return_borrow` | Reorder parameters so the borrowed source is parameter 0 (`self`), or return a `Value`/index |

---

## Step 4: Expand Outward & Keep FFI in `.zig`

Once leaf modules pass `zest check -fzest`:
1. Rename verified files from `.zig` to `.zest` (making safety checks unconditional even outside `build.zig`).
2. Keep OS/C/FFI glue in small unchecked `.zig` substrate modules (see [The `.zest` / `.zig` Safety Boundary](zest-zig-boundary.md)).
3. Add `zest check` (and `--error-format=json` if integrating with CI annotations) to your CI pipeline.

---

## Migrating C or C++20 Code Alongside Zig

Zest also ships two source-to-source translators:
- **C → Zig:** `zest translate-c -fidiomatic -lc file.c > file.zig` (lifts slices, enums, bitfields, comments, and `goto` state machines).
- **C++20 → Zig:** `zest translate-cpp file.cpp -I include -o file.zig` (translates classes, VTables, RAII, templates, and STL containers via Clang 22 AST).

Translate into `.zig` first, verify behavioral parity with tests, and then selectively harden hot or security-critical modules with `-fzest`.
