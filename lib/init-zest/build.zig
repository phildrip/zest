const std = @import("std");

/// Build script for a Core Zest (`.zest`) starter project.
///
/// Both the library module (`src/root.zest`) and executable (`src/main.zest`)
/// enable `.zest = true` so static memory, aliasing, and initialization safety
/// checks run unconditionally during `build`, `run`, and `test`.
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("_NAME", .{
        .root_source_file = b.path("src/root.zest"),
        .target = target,
        .zest = true,
    });

    const exe = b.addExecutable(.{
        .name = "_NAME",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zest"),
            .target = target,
            .optimize = optimize,
            .zest = true,
            .imports = &.{
                .{ .name = "_NAME", .module = mod },
            },
        }),
    });

    b.installArtifact(exe);

    const run_step = b.step("run", "Run the app");
    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();

    const mod_tests = b.addTest(.{
        .root_module = mod,
    });
    const run_mod_tests = b.addRunArtifact(mod_tests);

    const exe_tests = b.addTest(.{
        .root_module = exe.root_module,
    });
    const run_exe_tests = b.addRunArtifact(exe_tests);

    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_mod_tests.step);
    test_step.dependOn(&run_exe_tests.step);
}
