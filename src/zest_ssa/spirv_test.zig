//! Test entry point for `arch/spirv/emit_spv_test.zig` rooted at `src/zest_ssa/`.
//!
//! Zig forbids relative `@import("../../ir.zig")` from escaping a standalone root file's
//! directory, so this shim lets `zig test --zig-lib-dir lib src/zest_ssa/spirv_test.zig -lc`
//! execute the full live AMD RADV SPIR-V suite without requiring `-lc` in `src/zest_ssa/test.zig`.

comptime {
    _ = @import("arch/spirv/emit_spv_test.zig");
    _ = @import("arch/spirv/gpu_llm_bench.zig");
    _ = @import("arch/spirv/gpu_graph_test.zig");
}
