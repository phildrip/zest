//! Safety Showcase 02: Double-Free Across a Branch
//!
//! Upstream Zig 0.17.1 (`zig build-obj -OReleaseSafe -fno-emit-bin`): COMPILES SILENTLY.
//! Zest (`zig build-obj -fzest -fno-emit-bin`): REJECTED AT COMPILE TIME.
//!
//! Bug: An owned `ArrayList` is freed inside a conditional branch and then
//! freed a second time unconditionally on exit.

const std = @import("std");

fn doubleFree(early_cleanup: bool) !void {
    const alloc = std.heap.page_allocator;
    var list: std.ArrayList(u32) = .empty;
    try list.append(alloc, 42);

    if (early_cleanup) {
        list.deinit(alloc);
    }

    // Second deinit on the same live/freed owner!
    list.deinit(alloc);
}

export fn demoDoubleFree(flag: bool) void {
    doubleFree(flag) catch {};
}
