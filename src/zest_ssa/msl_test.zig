//! Test entry point for `arch/msl/emit_msl_test.zig` rooted at `src/zest_ssa/`.
//!
//! Zig forbids relative `@import("../../ir.zig")` from escaping a standalone root file's
//! directory, so this shim lets:
//!   `zest test -fno-llvm --zig-lib-dir lib src/zest_ssa/msl_test.zig`
//! execute the full zero-LLVM `ZestSSA -> Apple Metal Shading Language (MSL 2.4+)` test suite.

comptime {
    _ = @import("arch/msl/emit_msl_test.zig");
}
