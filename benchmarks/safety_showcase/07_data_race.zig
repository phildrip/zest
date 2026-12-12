//! Safety Showcase 07: Unsynchronized Multi-Thread Data Race
//!
//! Upstream Zig 0.17.1 (`zig build-obj -OReleaseSafe -fno-emit-bin`): COMPILES SILENTLY.
//! Zest (`zig build-obj -fzest -fno-emit-bin`): REJECTED AT COMPILE TIME.
//!
//! Bug: Two raw OS threads increment a shared mutable global counter without
//! atomic operations or mutex synchronization.

const std = @import("std");

var shared_counter: u64 = 0;

fn racyWorker() void {
    var i: usize = 0;
    while (i < 10_000) : (i += 1) {
        shared_counter += 1;
    }
}

fn spawnDataRace() !u64 {
    const t1 = try std.Thread.spawn(.{}, racyWorker, .{});
    const t2 = try std.Thread.spawn(.{}, racyWorker, .{});
    t1.join();
    t2.join();
    return shared_counter;
}

export fn demoDataRace() u64 {
    return spawnDataRace() catch 0;
}
