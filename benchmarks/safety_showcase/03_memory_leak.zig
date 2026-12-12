//! Safety Showcase 03: Memory Leak on Early Return / Error Path
//!
//! Upstream Zig 0.17.1 (`zig build-obj -OReleaseSafe -fno-emit-bin`): COMPILES SILENTLY.
//! Zest (`zig build-obj -fzest -fno-emit-bin`): REJECTED AT COMPILE TIME.
//!
//! Bug: An owned `ArrayList` is allocated, populated, and only freed on the
//! normal exit path — an early return leaks the heap allocation.

const std = @import("std");

fn leakOnEarlyReturn(abort_early: bool) !u32 {
    const alloc = std.heap.page_allocator;
    var list: std.ArrayList(u32) = .empty;
    try list.appendSlice(alloc, &.{ 1, 2, 3, 4 });

    if (abort_early) {
        // Missing `list.deinit(alloc)` (or `defer list.deinit(alloc)`)!
        return 0;
    }

    const total = list.items[0] + list.items[3];
    list.deinit(alloc);
    return total;
}

export fn demoMemoryLeak(flag: bool) u32 {
    return leakOnEarlyReturn(flag) catch 0;
}
