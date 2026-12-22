const std = @import("std");

/// Builds the static Zest website and its `wasm32-freestanding` Core `.zest` demo
/// (`zest_demo.wasm`), keeping compiled binaries out of git.
///
/// Usage (from `website/`):
///   zest build test   # run strict `-fzest` unit tests on `wasm/zest_demo.zest`
///   zest build        # assemble the complete static site in `zest-out/site/`
pub fn build(b: *std.Build) void {
    const host_target = b.standardTargetOptions(.{});
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
    });

    // Compile `wasm/wasm_abi.zig` + `wasm/zest_demo.zest` to `wasm32-freestanding`.
    const wasm_exe = b.addExecutable(.{
        .name = "zest_demo",
        .root_module = b.createModule(.{
            .root_source_file = b.path("wasm/wasm_abi.zig"),
            .target = wasm_target,
            .optimize = .ReleaseSmall,
            .strip = true,
        }),
    });
    wasm_exe.entry = .disabled;
    wasm_exe.rdynamic = true;
    wasm_exe.bundle_compiler_rt = false;

    // Stage the complete static site into `zest-out/site/` (zero binaries tracked in git).
    const static_files = [_][]const u8{
        "index.html",
        "safety.html",
        "benchmarks.html",
        "changes.html",
        "install.html",
        "install.sh",
        "install.ps1",
        "style.css",
        "zest.js",
        "wasm/zest_demo.zest",
    };
    for (static_files) |rel_path| {
        const dest = b.fmt("site/{s}", .{rel_path});
        b.getInstallStep().dependOn(&b.addInstallFile(b.path(rel_path), dest).step);
    }

    const install_fonts = b.addInstallDirectory(.{
        .source_dir = b.path("fonts"),
        .install_dir = .prefix,
        .install_subdir = "site/fonts",
    });
    b.getInstallStep().dependOn(&install_fonts.step);

    const install_wasm = b.addInstallFile(wasm_exe.getEmittedBin(), "site/wasm/zest_demo.wasm");
    b.getInstallStep().dependOn(&install_wasm.step);

    // Also provide `zest build wasm-local` to drop `wasm/zest_demo.wasm` in-place for
    // serving `website/` directly during local editing (gitignored).
    const wasm_local_step = b.step("wasm-local", "Copy zest_demo.wasm into website/wasm/ for local serving");
    const update_local = b.addUpdateSourceFiles();
    update_local.addCopyFileToSource(wasm_exe.getEmittedBin(), "wasm/zest_demo.wasm");
    wasm_local_step.dependOn(&update_local.step);

    // Strict `-fzest` unit tests for `wasm/zest_demo.zest`.
    const demo_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("wasm/zest_demo.zest"),
            .target = host_target,
            .zest = true,
        }),
    });
    const run_demo_tests = b.addRunArtifact(demo_tests);
    const test_step = b.step("test", "Run Core .zest (-fzest) unit tests for the WASM demo");
    test_step.dependOn(&run_demo_tests.step);
}
