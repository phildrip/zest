//! Safety Showcase 06: Reading Uninitialized Stack Buffer
//!
//! Upstream Zig 0.17.1 (`zig build-obj -OReleaseSafe -fno-emit-bin`): COMPILES SILENTLY.
//! Zest (`zig build-obj -fzest -fno-emit-bin`): REJECTED AT COMPILE TIME.
//!
//! Bug: Only half of a stack buffer is initialized in a strided loop before
//! an uninitialized element is read back.

const std = @import("std");

fn readUninitBuffer() u32 {
    var buf: [8]u32 = undefined;
    var i: usize = 0;
    while (i < buf.len) : (i += 2) {
        buf[i] = @intCast(i * 10);
    }
    // `buf[3]` was never written!
    return buf[0] + buf[3];
}

export fn demoUninitRead() u32 {
    return readUninitBuffer();
}
