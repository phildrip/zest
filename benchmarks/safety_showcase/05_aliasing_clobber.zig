//! Safety Showcase 05: Aliasing / Iterator Invalidation Clobber
//!
//! Upstream Zig 0.17.1 (`zig build-obj -OReleaseSafe -fno-emit-bin`): COMPILES SILENTLY.
//! Zest (`zig build-obj -fzest -fno-emit-bin`): REJECTED AT COMPILE TIME.
//!
//! Bug: Holds a live slice borrow into an `ArrayList` while mutating the
//! container via `append` (which may reallocate and invalidate the slice).

const std = @import("std");

fn aliasingClobber() !u32 {
    const alloc = std.heap.page_allocator;
    var list: std.ArrayList(u32) = .empty;
    defer list.deinit(alloc);
    try list.appendSlice(alloc, &.{ 10, 20, 30, 40 });

    const borrowed: []const u32 = list.items[0..2];
    // Mutating `list` while `borrowed` is still live can reallocate!
    try list.append(alloc, 50);

    return borrowed[0] + borrowed[1];
}

export fn demoAliasingClobber() u32 {
    return aliasingClobber() catch 0;
}
