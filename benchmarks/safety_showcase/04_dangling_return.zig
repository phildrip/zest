//! Safety Showcase 04: Dangling Stack Slice Return
//!
//! Upstream Zig 0.17.1 (`zig build-obj -OReleaseSafe -fno-emit-bin`): COMPILES SILENTLY.
//! Zest (`zig build-obj -fzest -fno-emit-bin`): REJECTED AT COMPILE TIME.
//!
//! Bug: Returns a slice pointing directly into a local stack array whose
//! stack frame is popped the moment the function returns.

const std = @import("std");

fn makeDanglingSlice(seed: u8) []const u8 {
    var local_buf: [16]u8 = @splat(seed);
    local_buf[0] = seed ^ 0x55;
    // Escaping reference to local stack storage!
    return local_buf[0..8];
}

export fn demoDanglingReturn(seed: u8) u8 {
    const s = makeDanglingSlice(seed);
    return s[0];
}
