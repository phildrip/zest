const std = @import("std");

/// Verifies that relocatable ELF output splits sections per nav by default and
/// honors explicit `-fno-function-sections` and `-fno-data-sections` flags.
pub fn build(b: *std.Build) void {
    const test_step = b.step("test", "Test ELF -fno-function-sections and -fno-data-sections");
    b.default_step = test_step;

    const target = b.graph.host;
    if (target.result.ofmt != .elf or target.result.os.tag != .linux or target.result.cpu.arch != .x86_64) {
        return;
    }

    const cases = [_]struct { name: []const u8, extra_flags: []const []const u8 }{
        .{ .name = "default", .extra_flags = &.{} },
        .{ .name = "no_func", .extra_flags = &.{"-fno-function-sections"} },
        .{ .name = "no_data", .extra_flags = &.{"-fno-data-sections"} },
        .{ .name = "no_both", .extra_flags = &.{ "-fno-function-sections", "-fno-data-sections" } },
    };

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
    for (cases) |c| {
        const cmd = b.addSystemCommand(&.{ b.graph.zig_exe, "build-obj", "-fno-llvm" });
        cmd.addArgs(c.extra_flags);
        const out_obj = cmd.addPrefixedOutputFileArg("-femit-bin=", b.fmt("{s}.o", .{c.name}));
        cmd.addFileArg(b.path("subject.zig"));
        run_verify.addFileArg(out_obj);
    }
    test_step.dependOn(&run_verify.step);
}
