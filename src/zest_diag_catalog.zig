//! Shared Zest Diagnostic Catalog and `zest explain` CLI command.
//!
//! Why: Compiler diagnostics carry compact codes like `zest.core.leak` or
//! `zest.uninit.read`. Keeping a single flat, comptime-verified catalog in the
//! compiler binary lets `zest explain` and `zest lsp` share the
//! exact same plain-English explanations and idiomatic `.zest` before/after fixes
//! with zero runtime initialization or external dependencies.

const std = @import("std");
const Io = std.Io;
const mem = std.mem;
const process = std.process;
const Allocator = mem.Allocator;

const usage_explain =
    \\Usage: zest explain [code | --list]
    \\
    \\  Explain a Zest diagnostic code with a plain-English summary and before/after fix.
    \\  Accepts either a full code (e.g. 'zest.core.leak') or a short name (e.g. 'leak').
    \\
    \\Options:
    \\  --list           List all documented diagnostic codes (default when no code is given)
    \\  -h, --help       Print this help and exit
    \\
;

/// One documented Zest diagnostic code with plain-English explanation and
/// idiomatic `.zest` before/after fix snippets.
pub const Entry = struct {
    code: []const u8,
    title: []const u8,
    summary: []const u8,
    why: []const u8,
    fix_before: []const u8,
    fix_after: []const u8,
};

/// Flat comptime catalog covering every diagnostic code emitted by Core Zest.
/// Grouped by category (`zest.core.*`, `zest.uninit.*`, `zest.raw.*`) so `--list`
/// renders cleanly without runtime sorting or allocation.
pub const entries = [_]Entry{
    // ========================================================================
    // Core ownership, borrowing, and concurrency (`zest.core.*`)
    // ========================================================================
    .{
        .code = "zest.core.leak",
        .title = "Owned value left unfreed at scope exit",
        .summary = "An owned heap resource reaches the end of its scope without being freed or moved.",
        .why = "Every owned value (such as `std.zest.Box`, `std.zest.OwnedSlice`, `std.zest.SlotMap`, or `std.ArrayList`) must be explicitly cleaned up with `deinit` or transferred to a caller so memory and OS handles are never silently leaked.",
        .fix_before =
        \\pub fn makeBox(alloc: std.mem.Allocator) !u32 {
        \\    var b = try std.zest.Box(u32).init(alloc, 42);
        \\    return b.get().*;
        \\}
        ,
        .fix_after =
        \\pub fn makeBox(alloc: std.mem.Allocator) !u32 {
        \\    var b = try std.zest.Box(u32).init(alloc, 42);
        \\    defer b.deinit(alloc);
        \\    return b.get().*;
        \\}
        ,
    },
    .{
        .code = "zest.core.use_after_move",
        .title = "Value used after ownership was moved or freed",
        .summary = "An owned value was read, passed, or accessed after it was already moved or `deinit`'d.",
        .why = "Once ownership transfers to another variable, function, or `deinit`, the original binding no longer owns live storage. Using it afterward would access freed or stolen memory.",
        .fix_before =
        \\pub fn demo(alloc: std.mem.Allocator) !u32 {
        \\    var a = try std.zest.Box(u32).init(alloc, 7);
        \\    var b = a;
        \\    defer b.deinit(alloc);
        \\    return a.get().*;
        \\}
        ,
        .fix_after =
        \\pub fn demo(alloc: std.mem.Allocator) !u32 {
        \\    var a = try std.zest.Box(u32).init(alloc, 7);
        \\    var b = a;
        \\    defer b.deinit(alloc);
        \\    return b.get().*;
        \\}
        ,
    },
    .{
        .code = "zest.core.double_free",
        .title = "Destroying a borrowed or already-freed owner",
        .summary = "Code attempted to call `deinit` (or another destroying method) on an owner accessed through a borrow or container view.",
        .why = "Only the true owner of a value may destroy it. Calling `deinit` through a borrowed pointer or container element leaves the caller or outer container holding a dangling handle that will be freed again.",
        .fix_before =
        \\pub fn bad(box: *std.zest.Box(u32), alloc: std.mem.Allocator) void {
        \\    box.deinit(alloc);
        \\}
        ,
        .fix_after =
        \\pub fn good(box_val: std.zest.Box(u32), alloc: std.mem.Allocator) void {
        \\    var owned = box_val;
        \\    owned.deinit(alloc);
        \\}
        ,
    },
    .{
        .code = "zest.core.alias_conflict",
        .title = "Conflicting simultaneous borrows",
        .summary = "A value was mutated while another live borrow (shared or mutable) was still referencing it.",
        .why = "Mutating a container or variable while a slice, pointer, or active task still borrows it can invalidate pointers or cause data races. Finish using the borrow first, or copy out the scalar value you need.",
        .fix_before =
        \\pub fn bump(list: *std.ArrayList(u32), alloc: std.mem.Allocator) !u32 {
        \\    const first = &list.items[0];
        \\    try list.append(alloc, 99);
        \\    return first.*;
        \\}
        ,
        .fix_after =
        \\pub fn bump(list: *std.ArrayList(u32), alloc: std.mem.Allocator) !u32 {
        \\    const first = list.items[0];
        \\    try list.append(alloc, 99);
        \\    return first;
        \\}
        ,
    },
    .{
        .code = "zest.core.const_interior_mut",
        .title = "Mutating through a read-only reference",
        .summary = "Code attempted to mutate a value, field, or interior-mutable `Cell`/`RefCell` accessed through a `*const` view, `const` local, or comptime constant.",
        .why = "Read-only borrows (`*const`) guarantee that underlying data cannot change while shared, and comptime constants or `const` locals cannot hold mutable `Cell`/`RefCell` state. Note that `I.Const` omits `*Self` virtual methods altogether at compile time, whereas `zest.core.const_interior_mut` fires when mutating through `*const` (such as `RefCell.Ref.get()` or a `*const` container), calling a `*Self` method inside a `*const Self` default method, or mutating a `const`/comptime `Cell`/`RefCell`. Request a mutable `*T`/`I` parameter or bind to a runtime `var` or `Box`/`Rc`.",
        .fix_before =
        \\pub fn reset(b: *const std.zest.Box(u32)) void {
        \\    b.getMut().* = 0;
        \\}
        ,
        .fix_after =
        \\pub fn reset(b: *std.zest.Box(u32)) void {
        \\    b.getMut().* = 0;
        \\}
        ,
    },
    .{
        .code = "zest.core.dangling_return",
        .title = "Returning a reference to local stack memory",
        .summary = "A function returned a pointer, slice, `*View` cursor, allocator, or task-borrowed value backed by a local variable that dies on return.",
        .why = "Local stack variables are destroyed as soon as the function returns. Returning a view or `*View` cursor into local storage leaves the caller with a dangling pointer. Return by value, tie a `*View` cursor to parameter 0, write into a caller-supplied buffer, or allocate an owned result.",
        .fix_before =
        \\pub fn greeting() []const u8 {
        \\    var buf: [5]u8 = .{ 'h', 'e', 'l', 'l', 'o' };
        \\    return buf[0..];
        \\}
        ,
        .fix_after =
        \\pub fn greeting(alloc: std.mem.Allocator) !std.zest.OwnedSlice(u8) {
        \\    var out = try std.zest.OwnedSlice(u8).init(alloc, 5);
        \\    @memcpy(out.slice(), "hello");
        \\    return out;
        \\}
        ,
    },
    .{
        .code = "zest.core.return_borrow",
        .title = "Returned reference does not come from parameter 0",
        .summary = "A function returned a borrowed reference or slice whose origin could not be tied to its first parameter.",
        .why = "To track borrow lifetimes cleanly without lifetime annotations, functions that return a borrowed view tie the returned view's lifetime to parameter 0. Put the borrowed source first, or return an index/value instead.",
        .fix_before =
        \\pub fn pick(index: usize, data: []const u8) []const u8 {
        \\    return data[index..];
        \\}
        ,
        .fix_after =
        \\pub fn pick(data: []const u8, index: usize) []const u8 {
        \\    return data[index..];
        \\}
        ,
    },
    .{
        .code = "zest.core.stored_ref",
        .title = "Storing a borrowed reference in long-lived memory",
        .summary = "A borrowed pointer, slice, or non-owning `interface` view was stored into an owned struct field or non-local memory.",
        .why = "Owned values and containers can outlive the scope that created a temporary borrow. Store an owned copy, `std.zest.Box(I)` / `std.zest.Rc(I)`, a `std.zest.Handle`, or a numeric index/range into an owned buffer instead.",
        .fix_before =
        \\const Holder = struct {
        \\    view: []const u8,
        \\    buf: std.zest.OwnedSlice(u8),
        \\};
        ,
        .fix_after =
        \\const Holder = struct {
        \\    start: usize,
        \\    len: usize,
        \\    buf: std.zest.OwnedSlice(u8),
        \\};
        ,
    },
    .{
        .code = "zest.core.reassigned_ref",
        .title = "Reassigning a borrowed reference variable",
        .summary = "A local variable holding a borrowed pointer or slice was reassigned after initialization.",
        .why = "Reassigning a reference variable makes its backing owner depend on runtime control flow. Track a mutable index or length instead and re-slice the source on demand.",
        .fix_before =
        \\pub fn trimLeft(input: []const u8) []const u8 {
        \\    var cur = input;
        \\    while (cur.len > 0 and cur[0] == ' ') cur = cur[1..];
        \\    return cur;
        \\}
        ,
        .fix_after =
        \\pub fn trimLeft(input: []const u8) []const u8 {
        \\    var pos: usize = 0;
        \\    while (pos < input.len and input[pos] == ' ') pos += 1;
        \\    return input[pos..];
        \\}
        ,
    },
    .{
        .code = "zest.core.loop_move",
        .title = "Outer owned value consumed inside a loop",
        .summary = "An owned value declared outside a loop was moved or freed inside the loop body, where a later iteration could use it again.",
        .why = "A loop may execute more than once, so consuming an outer owner inside it would leave the binding dead on the next iteration. Create the owner inside the loop, borrow it with `&`, or move it out with `std.zest.replace`.",
        .fix_before =
        \\pub fn bad(alloc: std.mem.Allocator) !void {
        \\    var b = try std.zest.Box(u32).init(alloc, 1);
        \\    for (0..3) |_| {
        \\        consume(b, alloc);
        \\    }
        \\}
        ,
        .fix_after =
        \\pub fn good(alloc: std.mem.Allocator) !void {
        \\    for (0..3) |_| {
        \\        var b = try std.zest.Box(u32).init(alloc, 1);
        \\        consume(b, alloc);
        \\    }
        \\}
        ,
    },
    .{
        .code = "zest.core.raw_alloc",
        .title = "Direct raw allocator call in Core Zest",
        .summary = "Code called low-level allocation methods like `alloc.alloc`, `alloc.create`, or `alloc.free` directly.",
        .why = "Raw allocator calls return untracked pointers and slices that can easily leak or double-free. Use managed Core Zest containers (`std.zest.Box`, `std.zest.OwnedSlice`, `std.ArrayList`, `std.zest.SlotMap`, or `std.zest.Arena`) instead.",
        .fix_before =
        \\pub fn makeBuf(alloc: std.mem.Allocator, n: usize) ![]u8 {
        \\    return try alloc.alloc(u8, n);
        \\}
        ,
        .fix_after =
        \\pub fn makeBuf(alloc: std.mem.Allocator, n: usize) !std.zest.OwnedSlice(u8) {
        \\    return try std.zest.OwnedSlice(u8).init(alloc, n);
        \\}
        ,
    },
    .{
        .code = "zest.core.global_mut",
        .title = "Unsynchronized mutable global variable",
        .summary = "A module-level `var` was declared or mutated directly without synchronization.",
        .why = "Plain mutable globals create hidden shared state and data races across concurrent tasks. Pass state explicitly as parameters, make the global `const`, or wrap shared state in `std.atomic.Value` or `std.zest.Mutex`.",
        .fix_before =
        \\var request_count: u64 = 0;
        \\pub fn recordRequest() void {
        \\    request_count += 1;
        \\}
        ,
        .fix_after =
        \\var request_count: std.atomic.Value(u64) = .init(0);
        \\pub fn recordRequest() void {
        \\    _ = request_count.fetchAdd(1, .monotonic);
        \\}
        ,
    },
    .{
        .code = "zest.core.mutex_bypass",
        .title = "Escaping or bypassing a Mutex lock",
        .summary = "A reference into `std.zest.Mutex`-protected data escaped `withLock`, or the mutex value was copied/overwritten directly.",
        .why = "Data guarded by a mutex is only safe to access while the lock is held. Copy out plain values inside the `withLock` callback instead of returning pointers or spawning tasks that keep borrowing the guarded state.",
        .fix_before =
        \\pub fn readPtr(m: *std.zest.Mutex(u64)) *const u64 {
        \\    return m.withLock(struct {
        \\        fn run(v: *u64) *const u64 { return v; }
        \\    }.run, {});
        \\}
        ,
        .fix_after =
        \\pub fn readVal(m: *std.zest.Mutex(u64)) u64 {
        \\    return m.withLock(struct {
        \\        fn run(v: *u64) u64 { return v.*; }
        \\    }.run, {});
        \\}
        ,
    },
    .{
        .code = "zest.core.spawn_unsync",
        .title = "Sharing unsynchronized mutable state across tasks",
        .summary = "A spawned concurrent task received an unsynchronized mutable pointer/slice or a reference whose lifetime could not be proven.",
        .why = "Two tasks writing to the same unsynchronized memory causes data races. Pass plain values, read-only slices (`[]const T`), `std.Io`, or synchronized handles (`*std.atomic.Value`, `*std.zest.Mutex`, `*std.zest.Channel`).",
        .fix_before =
        \\pub fn run(total: *u64) !void {
        \\    var sc = std.zest.Scope.init();
        \\    defer sc.deinit();
        \\    try sc.spawn(worker, .{total});
        \\}
        ,
        .fix_after =
        \\pub fn run(total: *std.atomic.Value(u64)) !void {
        \\    var sc = std.zest.Scope.init();
        \\    defer sc.deinit();
        \\    try sc.spawn(worker, .{total});
        \\}
        ,
    },
    .{
        .code = "zest.core.type_wall",
        .title = "Unsafe or internal type used in Core Zest",
        .summary = "A declaration or expression used a type or internal struct field outside the safe Core Zest type subset.",
        .why = "Core Zest blocks raw unsafe pointer types and direct access to internal representation fields that could bypass bounds or ownership checks. Use the public safe wrapper methods or isolate raw interop in a `.zig` substrate module.",
        .fix_before =
        \\pub fn peekRaw(reader: *std.Io.Reader) []u8 {
        \\    return reader.buffer;
        \\}
        ,
        .fix_after =
        \\pub fn peekSafe(reader: *std.Io.Reader) []const u8 {
        \\    return reader.buffered();
        \\}
        ,
    },
    .{
        .code = "zest.core.untrusted_call",
        .title = "Calling an unchecked external or low-level function",
        .summary = "Core Zest code called an `extern` FFI function, a non-Core-Zest module function, or a restricted low-level stdlib routine.",
        .why = "Unchecked functions can violate ownership, aliasing, or bounds invariants. Use the safe `std.zest` equivalents, or wrap unavoidable FFI calls behind a small audited `.zig` substrate module.",
        .fix_before =
        \\extern "c" fn puts(s: [*:0]const u8) c_int;
        \\pub fn sayHi() void {
        \\    _ = puts("hi");
        \\}
        ,
        .fix_after =
        \\pub fn sayHi(io: std.Io) !void {
        \\    try std.Io.File.stdout().writeStreamingAll(io, "hi\n");
        \\}
        ,
    },
    .{
        .code = "zest.core.indirect_call",
        .title = "Indirect function-pointer call in Core Zest",
        .summary = "Code invoked a runtime function pointer directly instead of calling a known function, `interface`, or tagged dispatch.",
        .why = "Runtime function pointers hide the callee's ownership and aliasing contract from static checking. Use a structural `interface`, a `switch` on a tagged `enum`/`union`, or pass a `comptime` function parameter instead.",
        .fix_before =
        \\pub fn apply(f: *const fn (u32) u32, x: u32) u32 {
        \\    return f(x);
        \\}
        ,
        .fix_after =
        \\pub fn apply(comptime f: fn (u32) u32, x: u32) u32 {
        \\    return f(x);
        \\}
        ,
    },
    .{
        .code = "zest.core.unsafe_cast",
        .title = "Reinterpreting non-value types with a cast",
        .summary = "Code used `@bitCast` or a pointer conversion on types containing pointers, owners, or capabilities.",
        .why = "Reinterpreting raw bits of owned handles, pointers, or GPU capabilities can forge invalid addresses or break ownership tracking. Restrict `@bitCast` to plain scalar/POD value types, or use `std.zest.pod` helpers for byte serialization.",
        .fix_before =
        \\pub fn asInt(b: std.zest.Box(u32)) usize {
        \\    return @bitCast(b);
        \\}
        ,
        .fix_after =
        \\pub fn floatBits(x: f32) u32 {
        \\    return @bitCast(x);
        \\}
        ,
    },
    .{
        .code = "zest.core.unsafe_mem",
        .title = "Bulk memory copy on non-value elements",
        .summary = "`@memcpy`, `@memset`, or `@memmove` was called on slices whose elements own resources or contain pointers.",
        .why = "Raw byte copies duplicate or overwrite owned handles without updating ownership state, causing leaks or double frees. Only use bulk memory operations on plain value elements, or move elements one by one.",
        .fix_before =
        \\pub fn copyBoxes(dst: []std.zest.Box(u32), src: []const std.zest.Box(u32)) void {
        \\    @memcpy(dst, src);
        \\}
        ,
        .fix_after =
        \\pub fn copyScores(dst: []u32, src: []const u32) void {
        \\    @memcpy(dst, src);
        \\}
        ,
    },
    .{
        .code = "zest.core.unsupported_op",
        .title = "Operation outside the Core Zest safe subset",
        .summary = "An expression used a low-level operation or unsupported ownership pattern not permitted in Core Zest.",
        .why = "Some low-level operations (or overly deep nested ownership graphs) cannot be statically verified for memory safety. Simplify the data structure or isolate low-level hardware/OS code in a thin `.zig` substrate module.",
        .fix_before =
        \\pub fn swapBorrowed(a: *[]const u8, b: []const u8) []const u8 {
        \\    return std.zest.replace(a, b);
        \\}
        ,
        .fix_after =
        \\pub fn swapOwned(a: *std.zest.Box(u32), b: std.zest.Box(u32)) std.zest.Box(u32) {
        \\    return std.zest.replace(a, b);
        \\}
        ,
    },

    // ========================================================================
    // Uninitialized memory (`zest.uninit.*`)
    // ========================================================================
    .{
        .code = "zest.uninit.read",
        .title = "Reading uninitialized memory",
        .summary = "A variable, struct field, padding byte, or buffer element was read before being initialized.",
        .why = "Reading `undefined` memory or implicit struct padding bytes produces garbage values and can leak stale stack or heap data. Always initialize variables before reading them, and use `packed`/padding-free POD types when serializing bytes.",
        .fix_before =
        \\pub fn sum() u32 {
        \\    var total: u32 = undefined;
        \\    return total + 1;
        \\}
        ,
        .fix_after =
        \\pub fn sum() u32 {
        \\    var total: u32 = 0;
        \\    return total + 1;
        \\}
        ,
    },
    .{
        .code = "zest.uninit.conditional",
        .title = "Variable only initialized on some control-flow paths",
        .summary = "A variable declared as `undefined` was assigned inside a branch (such as an `if` without `else`) and then read afterward.",
        .why = "If the branch is skipped at runtime, the variable remains uninitialized when read. Give the variable an explicit default value at declaration or initialize it on every branch.",
        .fix_before =
        \\pub fn compute(flag: bool) u32 {
        \\    var result: u32 = undefined;
        \\    if (flag) result = 10;
        \\    return result;
        \\}
        ,
        .fix_after =
        \\pub fn compute(flag: bool) u32 {
        \\    const result: u32 = if (flag) 10 else 0;
        \\    return result;
        \\}
        ,
    },

    // ========================================================================
    // Forbidden raw / unsafe primitives (`zest.raw.*`)
    // ========================================================================
    .{
        .code = "zest.raw.ptr_cast",
        .title = "Raw pointer cast (`@ptrCast` / `allowzero`)",
        .summary = "Code used `@ptrCast`, `allowzero` pointers, or non-POD byte reinterpretation.",
        .why = "Arbitrary pointer casts bypass type safety, alignment, and nullability checks. Use typed slices, `std.zest.pod.readStruct`/`writeStruct` for binary data, or isolate unavoidable FFI casts in a `.zig` substrate.",
        .fix_before =
        \\pub fn readHeader(bytes: []const u8) *const u32 {
        \\    return @ptrCast(@alignCast(bytes.ptr));
        \\}
        ,
        .fix_after =
        \\pub fn readHeader(bytes: []const u8) !u32 {
        \\    return try std.zest.pod.readStruct(u32, bytes, 0);
        \\}
        ,
    },
    .{
        .code = "zest.raw.align_cast",
        .title = "Unchecked alignment cast (`@alignCast`)",
        .summary = "Code used `@alignCast` to assert a stronger pointer alignment at runtime.",
        .why = "An incorrect alignment cast causes undefined behavior or crashes on strict-alignment hardware. Keep data in properly aligned slices or decode unaligned bytes safely with `std.zest.pod.readStruct`.",
        .fix_before =
        \\pub fn readU64(bytes: []const u8) u64 {
        \\    const p: *const u64 = @ptrCast(@alignCast(bytes.ptr));
        \\    return p.*;
        \\}
        ,
        .fix_after =
        \\pub fn readU64(bytes: []const u8) !u64 {
        \\    return try std.zest.pod.readStruct(u64, bytes, 0);
        \\}
        ,
    },
    .{
        .code = "zest.raw.const_cast",
        .title = "Casting away `const` (`@constCast`)",
        .summary = "Code used `@constCast` to obtain a mutable pointer from a read-only pointer or slice.",
        .why = "Mutating data through a cast-away `const` violates immutability guarantees and can crash on read-only memory or race with concurrent readers. Accept a mutable `*T` / `[]T` parameter instead.",
        .fix_before =
        \\pub fn clear(buf: []const u8) void {
        \\    const mut: []u8 = @constCast(buf);
        \\    @memset(mut, 0);
        \\}
        ,
        .fix_after =
        \\pub fn clear(buf: []u8) void {
        \\    @memset(buf, 0);
        \\}
        ,
    },
    .{
        .code = "zest.raw.volatile_cast",
        .title = "Casting away `volatile` (`@volatileCast`)",
        .summary = "Code used `@volatileCast` to change the volatility qualifier of a pointer.",
        .why = "Volatile memory usually corresponds to memory-mapped hardware registers or signal state where stripping `volatile` breaks hardware ordering. Isolate MMIO access inside a thin `.zig` driver substrate.",
        .fix_before =
        \\pub fn readReg(reg: *volatile u32) *u32 {
        \\    return @volatileCast(reg);
        \\}
        ,
        .fix_after =
        \\// Isolate hardware register access in a `.zig` substrate module and
        \\// expose a typed safe function returning a plain value (e.g. `u32`).
        \\pub fn readStatus(raw_status: u32) bool {
        \\    return (raw_status & 1) != 0;
        \\}
        ,
    },
    .{
        .code = "zest.raw.addrspace_cast",
        .title = "Raw address-space cast (`@addrSpaceCast`)",
        .summary = "Code used `@addrSpaceCast` to reinterpret a pointer across hardware address spaces.",
        .why = "Address-space casts can forge invalid device or host pointers. On GPUs, use `std.zest.gpu.kernel` safe slice capabilities (`GlobalSlice`, `ConstGlobalSlice`) instead of raw address-space pointers.",
        .fix_before =
        \\pub fn toGeneric(p: *addrspace(.global) f32) *f32 {
        \\    return @addrSpaceCast(p);
        \\}
        ,
        .fix_after =
        \\const gk = @import("std").zest.gpu.kernel;
        \\pub fn scale(buf: gk.GlobalSlice(f32), idx: u32) void {
        \\    if (idx < buf.length()) buf.store(idx, buf.load(idx) * 2.0);
        \\}
        ,
    },
    .{
        .code = "zest.raw.ptr_from_int",
        .title = "Forging a pointer from an integer (`@ptrFromInt`)",
        .summary = "Code attempted to create a memory pointer directly from an integer address.",
        .why = "Turning arbitrary integers into pointers bypasses all memory-safety and provenance guarantees. Use slices, `std.zest.SlotMap` handles, or keep hardware MMIO addresses inside a `.zig` substrate.",
        .fix_before =
        \\pub fn peek(addr: usize) u32 {
        \\    const p: *const u32 = @ptrFromInt(addr);
        \\    return p.*;
        \\}
        ,
        .fix_after =
        \\pub fn peek(words: []const u32, index: usize) ?u32 {
        \\    if (index >= words.len) return null;
        \\    return words[index];
        \\}
        ,
    },
    .{
        .code = "zest.raw.int_from_ptr",
        .title = "Converting a pointer to a raw integer (`@intFromPtr`)",
        .summary = "Code converted a pointer into an integer address using `@intFromPtr`.",
        .why = "Exposing raw memory addresses defeats provenance tracking and leads to fragile pointer arithmetic. Compare slices/indices or use typed `std.zest.Handle` IDs for hashing and identity.",
        .fix_before =
        \\pub fn offsetOf(base: []const u8, elem: *const u8) usize {
        \\    return @intFromPtr(elem) - @intFromPtr(base.ptr);
        \\}
        ,
        .fix_after =
        \\pub fn indexAt(base: []const u8, index: usize) ?u8 {
        \\    if (index >= base.len) return null;
        \\    return base[index];
        \\}
        ,
    },
    .{
        .code = "zest.raw.field_parent_ptr",
        .title = "Recovering a container pointer (`@fieldParentPtr`)",
        .summary = "Code used `@fieldParentPtr` to compute an enclosing struct address from a field pointer.",
        .why = "`@fieldParentPtr` performs unchecked pointer subtraction and causes undefined behavior if the pointer did not come from that exact struct layout. Pass the enclosing struct directly or use a tagged union / `SlotMap` handle.",
        .fix_before =
        \\pub fn nodeFromLink(link: *Link) *Node {
        \\    return @fieldParentPtr("link", link);
        \\}
        ,
        .fix_after =
        \\pub fn getNode(nodes: *std.zest.SlotMap(Node), id: std.zest.Handle(Node)) ?*Node {
        \\    return nodes.getMut(id);
        \\}
        ,
    },
    .{
        .code = "zest.raw.many_ptr",
        .title = "Unbounded many-item pointer (`[*]T`)",
        .summary = "Code declared or used an unbounded many-item pointer `[*]T` without a length.",
        .why = "Many-item pointers carry no bounds metadata, so indexing them cannot be bounds-checked. Use a length-checked slice (`[]T` or `[]const T`) instead.",
        .fix_before =
        \\pub fn first(ptr: [*]const u8) u8 {
        \\    return ptr[0];
        \\}
        ,
        .fix_after =
        \\pub fn first(slice: []const u8) ?u8 {
        \\    if (slice.len == 0) return null;
        \\    return slice[0];
        \\}
        ,
    },
    .{
        .code = "zest.raw.c_ptr",
        .title = "Unchecked C pointer (`[*c]T`)",
        .summary = "Code used a C pointer `[*c]T`, which permits nullability, arbitrary indexing, and implicit conversions.",
        .why = "C pointers lack both bounds and non-null guarantees. Use slices (`[]T`) and optionals (`?*T`) in `.zest`, and convert C pointers at the boundary inside a `.zig` FFI substrate.",
        .fix_before =
        \\pub fn readByte(p: [*c]const u8) u8 {
        \\    return p[0];
        \\}
        ,
        .fix_after =
        \\pub fn readByte(bytes: []const u8) ?u8 {
        \\    if (bytes.len == 0) return null;
        \\    return bytes[0];
        \\}
        ,
    },
    .{
        .code = "zest.raw.extern_ffi",
        .title = "Extern FFI declaration inside Core Zest",
        .summary = "An `extern` function or variable declaration appeared inside a `.zest` module.",
        .why = "Foreign C/ABI symbols cannot be statically checked for Zest ownership or bounds rules. Place `extern` declarations in a small `.zig` substrate module that validates inputs and exposes a safe API to `.zest`.",
        .fix_before =
        \\extern "c" fn strlen(s: [*:0]const u8) usize;
        ,
        .fix_after =
        \\// In `.zest`, operate on bounds-checked slices directly:
        \\pub fn textLen(s: []const u8) usize {
        \\    return s.len;
        \\}
        ,
    },
    .{
        .code = "zest.raw.inline_asm",
        .title = "Inline assembly inside Core Zest",
        .summary = "An `asm` / `asm volatile` block was used directly in a Core Zest module.",
        .why = "Inline assembly bypasses type, bounds, and memory safety checks. Keep architecture-specific assembly isolated inside a minimal `.zig` substrate module.",
        .fix_before =
        \\pub fn pause() void {
        \\    asm volatile ("pause");
        \\}
        ,
        .fix_after =
        \\pub fn pause() void {
        \\    std.atomic.spinLoopHint();
        \\}
        ,
    },
    .{
        .code = "zest.raw.runtime_safety_off",
        .title = "Disabling runtime safety (`@setRuntimeSafety(false)`)",
        .summary = "Code attempted to disable bounds, overflow, or null checks with `@setRuntimeSafety(false)`.",
        .why = "Turning off runtime safety allows silent out-of-bounds reads, integer wraparound, and null dereferences. Keep safety checks enabled, or use explicit wrapping operators (`+%`, `-%`, `*%`) when wraparound arithmetic is intentional.",
        .fix_before =
        \\pub fn wrapAdd(a: u32, b: u32) u32 {
        \\    @setRuntimeSafety(false);
        \\    return a + b;
        \\}
        ,
        .fix_after =
        \\pub fn wrapAdd(a: u32, b: u32) u32 {
        \\    return a +% b;
        \\}
        ,
    },
};

// Comptime invariants: guarantee zero duplicate codes, zero duplicate short suffixes,
// valid `zest.` prefixes, and non-empty documentation fields at compile time.
comptime {
    @setEvalBranchQuota(20_000);
    for (entries, 0..) |a, i| {
        if (!mem.startsWith(u8, a.code, "zest.")) {
            @compileError("diagnostic code must start with 'zest.': " ++ a.code);
        }
        if (a.title.len == 0 or a.summary.len == 0 or a.why.len == 0 or
            a.fix_before.len == 0 or a.fix_after.len == 0)
        {
            @compileError("diagnostic catalog entry has empty field: " ++ a.code);
        }
        const a_short = shortName(a.code);
        for (entries[i + 1 ..]) |b| {
            if (mem.eql(u8, a.code, b.code)) {
                @compileError("duplicate diagnostic code in catalog: " ++ a.code);
            }
            if (mem.eql(u8, a_short, shortName(b.code))) {
                @compileError("duplicate shorthand diagnostic suffix in catalog: " ++ a_short);
            }
        }
    }
}

/// Returns the final dot-separated segment of a diagnostic code (e.g. `"leak"` for `"zest.core.leak"`).
pub fn shortName(code: []const u8) []const u8 {
    return if (mem.lastIndexOfScalar(u8, code, '.')) |dot|
        code[dot + 1 ..]
    else
        code;
}

/// Returns the category-and-name suffix after `"zest."` (e.g. `"core.leak"` for `"zest.core.leak"`).
fn withoutZestPrefix(code: []const u8) []const u8 {
    return if (mem.startsWith(u8, code, "zest.")) code["zest.".len..] else code;
}

/// Looks up a catalog entry by full code (`"zest.core.leak"`), category shorthand
/// (`"core.leak"`), or short name (`"leak"`), matching ASCII case-insensitively.
pub fn lookup(query: []const u8) ?*const Entry {
    const trimmed = mem.trim(u8, query, " \t\r\n:");
    if (trimmed.len == 0) return null;

    // 1. Exact full-code match first.
    for (&entries) |*e| {
        if (std.ascii.eqlIgnoreCase(e.code, trimmed)) return e;
    }
    // 2. Category + name match (e.g. `core.leak`, `uninit.read`, `raw.ptr_cast`).
    for (&entries) |*e| {
        if (std.ascii.eqlIgnoreCase(withoutZestPrefix(e.code), trimmed)) return e;
    }
    // 3. Unique short-name match (e.g. `leak`, `ptr_cast`, `read`).
    for (&entries) |*e| {
        if (std.ascii.eqlIgnoreCase(shortName(e.code), trimmed)) return e;
    }
    return null;
}

const max_edit_len: usize = 64;

/// Finds up to `out_buf.len` closest diagnostic entries for an unrecognized query,
/// using zero heap allocations.
///
/// How: scores each entry by combining substring matches (strong bonus) with bounded
/// ASCII case-insensitive Levenshtein distance against both the full code and short name,
/// then performs an insertion sort into `out_buf`. Queries longer than `max_edit_len`
/// only match by substring so truncated prefixes never produce bogus edit-distance hits.
pub fn findSuggestions(query: []const u8, out_buf: []*const Entry) []*const Entry {
    const trimmed = mem.trim(u8, query, " \t\r\n:");
    if (trimmed.len == 0 or out_buf.len == 0) return out_buf[0..0];

    var scores: [entries.len]u32 = undefined;
    var best_ptrs: [entries.len]*const Entry = undefined;
    var count: usize = 0;

    const eff_len: u32 = @intCast(@min(trimmed.len, max_edit_len));
    const max_reasonable_dist: u32 = @max(2, eff_len / 2 + 1);

    for (&entries) |*e| {
        const short = shortName(e.code);
        const is_substr = containsAsciiIgnoreCase(e.code, trimmed) or
            containsAsciiIgnoreCase(trimmed, short);

        if (!is_substr and trimmed.len > max_edit_len) continue;

        const d_full = editDistanceAsciiFold(trimmed, e.code);
        const d_short = editDistanceAsciiFold(trimmed, short);
        if (!is_substr and @min(d_full, d_short) > max_reasonable_dist) continue;

        var score: u32 = @min(d_full, d_short) * 4;
        if (is_substr) {
            score = if (score > 12) score - 12 else 0;
        }

        // Insertion sort into `best_ptrs[0..count]` by ascending score.
        var pos = count;
        while (pos > 0 and score < scores[pos - 1]) : (pos -= 1) {
            scores[pos] = scores[pos - 1];
            best_ptrs[pos] = best_ptrs[pos - 1];
        }
        scores[pos] = score;
        best_ptrs[pos] = e;
        count += 1;
    }

    const n = @min(count, out_buf.len);
    @memcpy(out_buf[0..n], best_ptrs[0..n]);
    return out_buf[0..n];
}

/// Bounded ASCII case-insensitive Levenshtein distance using fixed stack storage.
fn editDistanceAsciiFold(a_raw: []const u8, b_raw: []const u8) u32 {
    const a = a_raw[0..@min(a_raw.len, max_edit_len)];
    const b = b_raw[0..@min(b_raw.len, max_edit_len)];

    var prev: [max_edit_len + 1]u32 = undefined;
    var curr: [max_edit_len + 1]u32 = undefined;
    for (0..b.len + 1) |j| prev[j] = @intCast(j);

    for (a, 0..) |ac, i| {
        curr[0] = @intCast(i + 1);
        const al = std.ascii.toLower(ac);
        for (b, 0..) |bc, j| {
            const cost: u32 = if (al == std.ascii.toLower(bc)) 0 else 1;
            const del = prev[j + 1] + 1;
            const ins = curr[j] + 1;
            const sub = prev[j] + cost;
            curr[j + 1] = @min(@min(del, ins), sub);
        }
        @memcpy(prev[0 .. b.len + 1], curr[0 .. b.len + 1]);
    }
    return prev[b.len];
}

fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Formats a single diagnostic explanation with before/after `.zest` examples to `writer`.
pub fn writeEntry(writer: *Io.Writer, entry: *const Entry) Io.Writer.Error!void {
    try writer.print("{s} — {s}\n\n", .{ entry.code, entry.title });
    try writer.print("Summary:\n  {s}\n\n", .{entry.summary});
    try writer.print("Why:\n  {s}\n\n", .{entry.why});
    try writer.writeAll("Before (rejected):\n");
    try writeIndentedBlock(writer, entry.fix_before);
    try writer.writeAll("\nAfter (fixed):\n");
    try writeIndentedBlock(writer, entry.fix_after);
}

fn writeIndentedBlock(writer: *Io.Writer, block: []const u8) Io.Writer.Error!void {
    var it = mem.splitScalar(u8, block, '\n');
    while (it.next()) |line| {
        try writer.print("  {s}\n", .{line});
    }
}

/// Formats the complete catalog listing grouped by diagnostic category.
pub fn writeList(writer: *Io.Writer) Io.Writer.Error!void {
    try writer.print("Zest diagnostic codes ({d} documented):\n\n", .{entries.len});

    const groups = [_]struct { prefix: []const u8, heading: []const u8 }{
        .{ .prefix = "zest.core.", .heading = "Core ownership, borrowing, and concurrency:" },
        .{ .prefix = "zest.uninit.", .heading = "Uninitialized memory:" },
        .{ .prefix = "zest.raw.", .heading = "Forbidden raw / unsafe primitives:" },
    };

    for (groups) |g| {
        try writer.print("{s}\n", .{g.heading});
        for (entries) |e| {
            if (!mem.startsWith(u8, e.code, g.prefix)) continue;
            try writer.print("  {s:<32}  {s}\n", .{ e.code, e.title });
        }
        try writer.writeByte('\n');
    }

    try writer.writeAll("Run 'zest explain <code>' (or shorthand like 'zest explain leak') for details and fixes.\n");
}

/// Formats a helpful error message with closest code suggestions for an unknown query.
pub fn writeUnknownCode(writer: *Io.Writer, query: []const u8) Io.Writer.Error!void {
    try writer.print("error: unknown Zest diagnostic code '{s}'\n", .{query});
    var sugg_buf: [3]*const Entry = undefined;
    const suggs = findSuggestions(query, &sugg_buf);
    if (suggs.len > 0) {
        try writer.writeAll("\nDid you mean:\n");
        for (suggs) |s| {
            try writer.print("  {s:<32}  {s}\n", .{ s.code, s.title });
        }
    }
    try writer.writeAll("\nRun 'zest explain --list' to see all documented diagnostic codes.\n");
}

/// CLI entry point for `zest explain [code | --list]`.
pub fn run(gpa: Allocator, io: Io, args: []const []const u8) !void {
    var list_mode = false;
    var code_arg: ?[]const u8 = null;

    for (args) |arg| {
        if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) {
            try Io.File.stdout().writeStreamingAll(io, usage_explain);
            return process.cleanExit(io);
        } else if (mem.eql(u8, arg, "--list") or mem.eql(u8, arg, "-l")) {
            list_mode = true;
        } else if (mem.startsWith(u8, arg, "-")) {
            var err_buf: Io.Writer.Allocating = .init(gpa);
            defer err_buf.deinit();
            try err_buf.writer.print("error: unrecognized option for 'zest explain': '{s}'\n\n{s}", .{ arg, usage_explain });
            try Io.File.stderr().writeStreamingAll(io, err_buf.written());
            process.exit(1);
        } else if (code_arg == null) {
            code_arg = arg;
        } else {
            var err_buf: Io.Writer.Allocating = .init(gpa);
            defer err_buf.deinit();
            try err_buf.writer.print("error: unexpected extra argument for 'zest explain': '{s}'\n", .{arg});
            try Io.File.stderr().writeStreamingAll(io, err_buf.written());
            process.exit(1);
        }
    }

    var out_buf: Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();

    if (list_mode or code_arg == null) {
        try writeList(&out_buf.writer);
        try Io.File.stdout().writeStreamingAll(io, out_buf.written());
        return;
    }

    const query = code_arg.?;
    if (lookup(query)) |entry| {
        try writeEntry(&out_buf.writer, entry);
        try Io.File.stdout().writeStreamingAll(io, out_buf.written());
        return;
    }

    try writeUnknownCode(&out_buf.writer, query);
    try Io.File.stderr().writeStreamingAll(io, out_buf.written());
    process.exit(1);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "lookup resolves exact codes, category shorthands, and short names" {
    const leak = lookup("zest.core.leak").?;
    try std.testing.expectEqualStrings("zest.core.leak", leak.code);
    try std.testing.expectEqual(leak, lookup("core.leak").?);
    try std.testing.expectEqual(leak, lookup("leak").?);
    try std.testing.expectEqual(leak, lookup("ZEST.CORE.LEAK").?);
    try std.testing.expectEqual(leak, lookup("  leak: ").?);

    try std.testing.expectEqualStrings("zest.uninit.read", lookup("read").?.code);
    try std.testing.expectEqualStrings("zest.uninit.conditional", lookup("uninit.conditional").?.code);
    try std.testing.expectEqualStrings("zest.raw.ptr_cast", lookup("ptr_cast").?.code);
    try std.testing.expectEqualStrings("zest.raw.inline_asm", lookup("raw.inline_asm").?.code);

    try std.testing.expectEqual(@as(?*const Entry, null), lookup(""));
    try std.testing.expectEqual(@as(?*const Entry, null), lookup("zest.core.nonexistent"));
}

test "findSuggestions returns relevant closest matches for typos and partial queries" {
    var buf: [3]*const Entry = undefined;

    const typo = findSuggestions("leek", &buf);
    try std.testing.expect(typo.len >= 1);
    try std.testing.expectEqualStrings("zest.core.leak", typo[0].code);

    const partial = findSuggestions("ptr", &buf);
    try std.testing.expect(partial.len >= 2);
    for (partial) |s| {
        try std.testing.expect(mem.indexOf(u8, s.code, "ptr") != null);
    }

    const unrelated = findSuggestions("zzzzzzzzzzzz", &buf);
    try std.testing.expectEqual(@as(usize, 0), unrelated.len);

    // Very long garbage query (> 126 chars) must not trigger bogus suggestions.
    const long_garbage: [140]u8 = @splat('z');
    const long_res = findSuggestions(&long_garbage, &buf);
    try std.testing.expectEqual(@as(usize, 0), long_res.len);
}

test "writeEntry, writeList, and writeUnknownCode format cleanly" {
    const gpa = std.testing.allocator;

    var buf: Io.Writer.Allocating = .init(gpa);
    defer buf.deinit();

    try writeEntry(&buf.writer, lookup("zest.core.leak").?);
    const entry_text = buf.written();
    try std.testing.expect(mem.indexOf(u8, entry_text, "zest.core.leak —") != null);
    try std.testing.expect(mem.indexOf(u8, entry_text, "Before (rejected):") != null);
    try std.testing.expect(mem.indexOf(u8, entry_text, "After (fixed):") != null);
    try std.testing.expect(mem.indexOf(u8, entry_text, "defer b.deinit(alloc);") != null);

    buf.clearRetainingCapacity();
    try writeList(&buf.writer);
    const list_text = buf.written();
    try std.testing.expect(mem.indexOf(u8, list_text, "zest.core.leak") != null);
    try std.testing.expect(mem.indexOf(u8, list_text, "zest.uninit.read") != null);
    try std.testing.expect(mem.indexOf(u8, list_text, "zest.raw.ptr_cast") != null);

    buf.clearRetainingCapacity();
    try writeUnknownCode(&buf.writer, "double_fre");
    const err_text = buf.written();
    try std.testing.expect(mem.indexOf(u8, err_text, "Did you mean:") != null);
    try std.testing.expect(mem.indexOf(u8, err_text, "zest.core.double_free") != null);
}

test "catalog has zero duplicates and every documented code exists in compiler sources" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expect(entries.len >= 35);

    // Runtime duplicate check (in addition to comptime validation).
    for (entries, 0..) |a, i| {
        for (entries[i + 1 ..]) |b| {
            try std.testing.expect(!mem.eql(u8, a.code, b.code));
        }
    }

    // Verify every catalog entry is a real diagnostic code emitted by src/zest_core.zig,
    // src/zest_check.zig, or src/Sema.zig so stale/invented codes cannot drift in.
    const source_files = [_][]const u8{
        "src/zest_core.zig",
        "src/zest_check.zig",
        "src/Sema.zig",
    };

    var sources: [source_files.len][]u8 = undefined;
    var loaded: usize = 0;
    defer for (sources[0..loaded]) |s| gpa.free(s);

    for (source_files) |rel_path| {
        sources[loaded] = try Io.Dir.cwd().readFileAlloc(io, rel_path, gpa, .limited(32 * 1024 * 1024));
        loaded += 1;
    }

    for (entries) |entry| {
        const needle = try std.fmt.allocPrint(gpa, "\"{s}:", .{entry.code});
        defer gpa.free(needle);

        var found = false;
        for (sources[0..loaded]) |src| {
            if (mem.indexOf(u8, src, needle) != null) {
                found = true;
                break;
            }
        }
        if (!found) {
            std.debug.print("Catalog diagnostic code not emitted by compiler sources: {s}\n", .{entry.code});
        }
        try std.testing.expect(found);
    }
}

test "catalog explanations cover v0.2 interfaces, I.Const, Box(I)/Rc(I), Cell/RefCell, and *View cursors" {
    const const_mut = lookup("zest.core.const_interior_mut").?;
    try std.testing.expect(mem.indexOf(u8, const_mut.why, "I.Const") != null);
    try std.testing.expect(mem.indexOf(u8, const_mut.why, "Cell") != null);
    try std.testing.expect(mem.indexOf(u8, const_mut.why, "RefCell.Ref.get()") != null);
    try std.testing.expect(mem.indexOf(u8, const_mut.why, "omits `*Self`") != null);

    const stored = lookup("zest.core.stored_ref").?;
    try std.testing.expect(mem.indexOf(u8, stored.why, "Box(I)") != null);
    try std.testing.expect(mem.indexOf(u8, stored.why, "Rc(I)") != null);

    const indirect = lookup("zest.core.indirect_call").?;
    try std.testing.expect(mem.indexOf(u8, indirect.why, "interface") != null);

    const dangling = lookup("zest.core.dangling_return").?;
    try std.testing.expect(mem.indexOf(u8, dangling.why, "*View") != null);
}
