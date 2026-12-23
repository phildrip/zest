//! Test entry point for `arch/ptx/emit_ptx_test.zig` rooted at `src/zest_ssa/`.
//!
//! Zig forbids relative `@import("../../ir.zig")` from escaping a standalone root file's
//! directory, so this shim lets:
//!   `zest test -fno-llvm --zig-lib-dir lib src/zest_ssa/ptx_test.zig`
//! execute the full zero-LLVM `ZestSSA -> NVIDIA PTX 7.8 (sm_75+)` backend test suite.

comptime {
    _ = @import("arch/ptx/emit_ptx_test.zig");
}
