const std = @import("std");

pub fn build(b: *std.Build) void {
    const test_step = b.step("test", "Test ELF symbol visibility on self-hosted Zig exports");
    b.default_step = test_step;

    const target = b.graph.host;
    if (target.result.ofmt != .elf or target.result.os.tag != .linux or target.result.cpu.arch != .x86_64) {
        return;
    }

    const subject = b.addExecutable(.{
        .name = "subject",
        .root_module = b.createModule(.{
            .root_source_file = b.path("subject.zig"),
            .target = target,
            .optimize = .Debug,
            .link_libc = true,
        }),
        .use_llvm = false,
        .use_lld = false,
    });
    subject.rdynamic = true;

    const verify = b.addExecutable(.{
        .name = "verify",
        .root_module = b.createModule(.{
            .root_source_file = b.path("verify.zig"),
            .target = target,
            .optimize = .Debug,
        }),
        .use_llvm = false,
        .use_lld = false,
    });

    const run_verify = b.addRunArtifact(verify);
    run_verify.addFileArg(subject.getEmittedBin());
    test_step.dependOn(&run_verify.step);
}
