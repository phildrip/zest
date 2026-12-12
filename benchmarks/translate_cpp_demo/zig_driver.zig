//! Driver executing the Zest-translated `geometry_engine.zig` module and
//! printing its 64-bit checksum in the exact format emitted by `cpp_driver.cpp`.

const std = @import("std");
const engine = @import("geometry_engine");

pub fn main() void {
    const checksum: u64 = engine.geom.run_geometry_demo();
    std.debug.print("GEOMETRY_CHECKSUM 0x{x:0>16}\n", .{checksum});
}
