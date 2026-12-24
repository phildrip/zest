const std = @import("std");

/// Verifies freestanding x86_64 kernel builds with `+retpoline_external_thunk`
/// lower both ZestSSA and fallback CodeGen indirect calls through Linux's
/// `__x86_indirect_thunk_<reg>` symbols with zero bare indirect calls/jumps.
pub fn build(b: *std.Build) void {
    const test_step = b.step("test", "Test x86_64 retpoline external thunks");
    b.default_step = test_step;

    const host = b.graph.host;
    if (host.result.ofmt != .elf or host.result.os.tag != .linux or host.result.cpu.arch != .x86_64) {
        return;
    }

    const compile = b.addSystemCommand(&.{
        b.graph.zig_exe,
        "build-obj",
        "-target",
        "x86_64-freestanding-none",
        "-mcpu=x86_64-sse-sse2-mmx-avx+soft_float+ibt+return_thunk_extern+retpoline_external_thunk+retpoline_indirect_calls+retpoline_indirect_branches",
        "-mcmodel=kernel",
        "-fno-unwind-tables",
        "-fno-function-sections",
        "-fno-data-sections",
        "-OReleaseFast",
        "-fno-llvm",
    });
    const out_obj = compile.addPrefixedOutputFileArg("-femit-bin=", "retpoline_kernel.o");
    compile.addFileArg(b.path("subject.zig"));

    const verify = b.addExecutable(.{
        .name = "verify",
        .root_module = b.createModule(.{
            .root_source_file = b.path("verify.zig"),
            .target = host,
            .optimize = .Debug,
        }),
        .use_llvm = false,
        .use_lld = false,
    });

    const run_verify = b.addRunArtifact(verify);
    run_verify.addFileArg(out_obj);
    test_step.dependOn(&run_verify.step);
}
