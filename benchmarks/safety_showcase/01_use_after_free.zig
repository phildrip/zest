//! Safety Showcase 01: Use-After-Free
//!
//! Upstream Zig 0.17.1 (`zig build-obj -OReleaseSafe -fno-emit-bin`): COMPILES SILENTLY.
//! Zest (`zig build-obj -fzest -fno-emit-bin`): REJECTED AT COMPILE TIME.
//!
//! Bug: A slice borrows `list.items`, `list.deinit(alloc)` frees the backing
//! buffer, and the caller reads through the dangling slice afterward.

const std = @import("std");

fn useAfterFree() !u32 {
    const alloc = std.heap.page_allocator;
    var list: std.ArrayList(u32) = .empty;
    try list.appendSlice(alloc, &.{ 10, 20, 30, 40 });

    const view: []const u32 = list.items;
    list.deinit(alloc);

    // Dangling read after deinit!
    return view[0] + view[3];
}

export fn demoUseAfterFree() u32 {
    return useAfterFree() catch 0;
}
