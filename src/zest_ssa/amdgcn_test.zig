//! Test entry point for `arch/amdgcn/emit_amdgcn_test.zig` rooted at `src/zest_ssa/`.
//!
//! Zig forbids relative `@import("../../ir.zig")` from escaping a standalone root file's
//! directory, so this shim lets:
//!   `timeout -k 2s 120s ./zest-out/bin/zest test --zig-lib-dir lib src/zest_ssa/amdgcn_test.zig`
//! execute the full zero-libc, zero-Vulkan, zero-LLVM AMDGCN (`gfx90c`) backend and
//! live `/dev/kfd` suite without modifying `src/zest_ssa/test.zig`.

comptime {
    _ = @import("arch/amdgcn/emit_amdgcn_test.zig");
}
