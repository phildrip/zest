//! Zest dual-versioning resolution and formatting.
//!
//! Zest separates its own product lifecycle (`0.1.0`) from the upstream Zig
//! compatibility baseline (`0.17.1`) by encoding the Zig baseline in SemVer 2.0
//! build metadata (`+zig.0.17.1`):
//!   - Release tag (`zest-0.1.0`):      `0.1.0+zig.0.17.1`
//!   - Prerelease tag (`zest-0.1.0-rc.1`): `0.1.0-rc.1+zig.0.17.1`
//!   - Development build:               `0.1.0-dev.<N>+zig.0.17.1.<sha>`
//!
//! Using `+` (build metadata) instead of `-` (prerelease) preserves strict
//! SemVer 2.0 monotonic ordering (`dev < rc < release`), while namespacing tags
//! under `zest-*` avoids colliding with upstream Zig's `0.1.0..0.17.1` tags.

const std = @import("std");
const assert = std.debug.assert;
const mem = std.mem;
const SemanticVersion = std.SemanticVersion;

pub const ResolveResult = union(enum) {
    /// Formatted, SemVer-validated Zest version string allocated from `allocator`.
    version: []u8,
    /// Exact tag on `HEAD` did not match `base_zest`.
    tag_mismatch: struct {
        expected: SemanticVersion,
        found_tag: []const u8,
    },
    /// Commits exist ahead of `ancestor`, which is `>= base_zest`.
    not_greater_than_ancestor: struct {
        base: SemanticVersion,
        ancestor: SemanticVersion,
    },
};

/// Formats a release (or no-git fallback) Zest version string:
/// `<zest_major>.<zest_minor>.<zest_patch>+zig.<zig_major>.<zig_minor>.<zig_patch>`.
pub fn formatReleaseVersion(
    allocator: mem.Allocator,
    base_zest: SemanticVersion,
    upstream_zig: SemanticVersion,
) mem.Allocator.Error![]u8 {
    assert(base_zest.pre == null and base_zest.build == null);
    assert(upstream_zig.pre == null and upstream_zig.build == null);
    return std.fmt.allocPrint(allocator, "{d}.{d}.{d}+zig.{d}.{d}.{d}", .{
        base_zest.major,
        base_zest.minor,
        base_zest.patch,
        upstream_zig.major,
        upstream_zig.minor,
        upstream_zig.patch,
    });
}

/// Formats a development Zest version string from commit count and abbreviated
/// hex SHA: `<zest>-dev.<count>+zig.<zig>.<sha>`.
///
/// Used both when commits sit ahead of a `zest-*` ancestor tag and as the
/// graceful fallback before the repository's first `zest-*` tag exists.
pub fn formatDevVersion(
    allocator: mem.Allocator,
    base_zest: SemanticVersion,
    upstream_zig: SemanticVersion,
    commit_count: []const u8,
    commit_sha: []const u8,
) (mem.Allocator.Error || error{InvalidGitMetadata})![]u8 {
    assert(base_zest.pre == null and base_zest.build == null);
    assert(upstream_zig.pre == null and upstream_zig.build == null);

    if (!isValidSemVerNumeric(commit_count)) return error.InvalidGitMetadata;
    if (!isValidShortSha(commit_sha)) return error.InvalidGitMetadata;

    return std.fmt.allocPrint(allocator, "{d}.{d}.{d}-dev.{s}+zig.{d}.{d}.{d}.{s}", .{
        base_zest.major,
        base_zest.minor,
        base_zest.patch,
        commit_count,
        upstream_zig.major,
        upstream_zig.minor,
        upstream_zig.patch,
        commit_sha,
    });
}

/// Resolves a `git describe --match "zest-*" --tags --abbrev=9` string into a
/// validated Zest SemVer string.
///
/// Parses from the right (`mem.findScalarLast`) rather than splitting on `-`
/// so hyphenated tags such as `zest-0.1.0-rc.1` and commits ahead of them
/// (`zest-0.1.0-rc.1-12-gabcdef123`) are handled unambiguously.
pub fn resolveFromGitDescribe(
    allocator: mem.Allocator,
    base_zest: SemanticVersion,
    upstream_zig: SemanticVersion,
    git_describe_raw: []const u8,
) (mem.Allocator.Error || error{UnexpectedGitDescribe})!ResolveResult {
    assert(base_zest.pre == null and base_zest.build == null);
    assert(upstream_zig.pre == null and upstream_zig.build == null);

    const git_describe = mem.trim(u8, git_describe_raw, " \t\n\r");
    const rest = mem.cutPrefix(u8, git_describe, "zest-") orelse
        return error.UnexpectedGitDescribe;
    if (rest.len == 0) return error.UnexpectedGitDescribe;

    // Inspect from the right for git-describe's `-<N>-g<sha>` suffix.
    if (mem.findScalarLast(u8, rest, '-')) |last_dash| {
        const tail = rest[last_dash + 1 ..];
        if (tail.len >= 2 and tail[0] == 'g') {
            if (mem.findScalarLast(u8, rest[0..last_dash], '-')) |prev_dash| {
                const count_str = rest[prev_dash + 1 .. last_dash];
                if (isAllAsciiDigits(count_str)) {
                    // Unambiguously a `-<digits>-g<...>` suffix: validate strictly
                    // instead of letting malformed git-describe output fall through
                    // as a bizarre exact prerelease tag.
                    if (!isPositiveSemVerNumeric(count_str) or !isValidShortSha(tail[1..])) {
                        return error.UnexpectedGitDescribe;
                    }
                    const tag_part = rest[0..prev_dash];
                    const ancestor_ver = SemanticVersion.parse(tag_part) catch
                        return error.UnexpectedGitDescribe;
                    if (ancestor_ver.build != null) return error.UnexpectedGitDescribe;

                    if (base_zest.order(ancestor_ver) != .gt) {
                        return .{ .not_greater_than_ancestor = .{
                            .base = base_zest,
                            .ancestor = ancestor_ver,
                        } };
                    }

                    // When commits sit ahead of a prerelease tag for the same
                    // major.minor.patch (e.g. `zest-0.1.0-rc.1-12-g<sha>` with
                    // `base_zest = 0.1.0`), preserve the ancestor prerelease prefix
                    // (`0.1.0-rc.1.dev.12+...`) so SemVer 2.0 ordering stays strictly
                    // monotonic: `0.1.0-dev.76 < 0.1.0-rc.1 < 0.1.0-rc.1.dev.12 < 0.1.0-rc.2 < 0.1.0`.
                    const same_core = ancestor_ver.major == base_zest.major and
                        ancestor_ver.minor == base_zest.minor and
                        ancestor_ver.patch == base_zest.patch;
                    const formatted = if (same_core and ancestor_ver.pre != null)
                        try std.fmt.allocPrint(allocator, "{d}.{d}.{d}-{s}.dev.{s}+zig.{d}.{d}.{d}.{s}", .{
                            base_zest.major,
                            base_zest.minor,
                            base_zest.patch,
                            ancestor_ver.pre.?,
                            count_str,
                            upstream_zig.major,
                            upstream_zig.minor,
                            upstream_zig.patch,
                            tail[1..],
                        })
                    else
                        formatDevVersion(
                            allocator,
                            base_zest,
                            upstream_zig,
                            count_str,
                            tail[1..],
                        ) catch |err| switch (err) {
                            error.OutOfMemory => return error.OutOfMemory,
                            error.InvalidGitMetadata => unreachable, // validated above
                        };
                    return .{ .version = formatted };
                }
            }
        }
    }

    // Otherwise, `rest` must be an exact Zest tag (`0.1.0` or `0.1.0-rc.1`).
    const tag_ver = SemanticVersion.parse(rest) catch return error.UnexpectedGitDescribe;
    if (tag_ver.build != null) return error.UnexpectedGitDescribe;

    if (tag_ver.major != base_zest.major or
        tag_ver.minor != base_zest.minor or
        tag_ver.patch != base_zest.patch)
    {
        return .{ .tag_mismatch = .{
            .expected = base_zest,
            .found_tag = git_describe,
        } };
    }

    const formatted = if (tag_ver.pre) |pre|
        try std.fmt.allocPrint(allocator, "{d}.{d}.{d}-{s}+zig.{d}.{d}.{d}", .{
            tag_ver.major,
            tag_ver.minor,
            tag_ver.patch,
            pre,
            upstream_zig.major,
            upstream_zig.minor,
            upstream_zig.patch,
        })
    else
        try formatReleaseVersion(allocator, base_zest, upstream_zig);

    return .{ .version = formatted };
}

fn isAllAsciiDigits(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (!std.ascii.isDigit(c)) return false;
    }
    return true;
}

/// SemVer 2.0 numeric identifier: `"0"` or `[1-9][0-9]*` (no leading zeros).
fn isValidSemVerNumeric(s: []const u8) bool {
    if (!isAllAsciiDigits(s)) return false;
    if (s.len > 1 and s[0] == '0') return false;
    return true;
}

/// Strictly positive SemVer numeric identifier (`[1-9][0-9]*`), as emitted by
/// `git describe` when `HEAD` is ahead of an ancestor tag.
fn isPositiveSemVerNumeric(s: []const u8) bool {
    if (!isAllAsciiDigits(s)) return false;
    return s[0] != '0';
}

/// Abbreviated lowercase hexadecimal git object ID (at least 4 hex chars).
fn isValidShortSha(s: []const u8) bool {
    if (s.len < 4) return false;
    for (s) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

const testing = std.testing;

test "Zest SemVer parsing and monotonic ordering" {
    const dev_early = try SemanticVersion.parse("0.1.0-dev.76+zig.0.17.1.6676cb837");
    const dev_later = try SemanticVersion.parse("0.1.0-dev.121+zig.0.17.1.6676cb837");
    const rc1 = try SemanticVersion.parse("0.1.0-rc.1+zig.0.17.1");
    const release = try SemanticVersion.parse("0.1.0+zig.0.17.1");
    const next_dev = try SemanticVersion.parse("0.1.1-dev.1+zig.0.17.1.abcdef123");
    const next_release = try SemanticVersion.parse("0.1.1+zig.0.17.1");

    try testing.expectEqual(@as(usize, 0), release.major);
    try testing.expectEqual(@as(usize, 1), release.minor);
    try testing.expectEqual(@as(usize, 0), release.patch);
    try testing.expect(release.pre == null);
    try testing.expectEqualStrings("zig.0.17.1", release.build.?);

    try testing.expectEqualStrings("dev.76", dev_early.pre.?);
    try testing.expectEqualStrings("zig.0.17.1.6676cb837", dev_early.build.?);

    try testing.expectEqualStrings("rc.1", rc1.pre.?);
    try testing.expectEqualStrings("zig.0.17.1", rc1.build.?);

    // Strict monotonic precedence: dev.76 < dev.121 < rc.1 < release < next_dev < next_release
    try testing.expectEqual(std.math.Order.lt, dev_early.order(dev_later));
    try testing.expectEqual(std.math.Order.lt, dev_later.order(rc1));
    try testing.expectEqual(std.math.Order.lt, rc1.order(release));
    try testing.expectEqual(std.math.Order.lt, release.order(next_dev));
    try testing.expectEqual(std.math.Order.lt, next_dev.order(next_release));
}

test "resolveFromGitDescribe exact release and prerelease tags" {
    const base: SemanticVersion = .{ .major = 0, .minor = 1, .patch = 0 };
    const zig_base: SemanticVersion = .{ .major = 0, .minor = 17, .patch = 1 };

    {
        const res = try resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.1.0\n");
        defer testing.allocator.free(res.version);
        try testing.expectEqualStrings("0.1.0+zig.0.17.1", res.version);
        const parsed = try SemanticVersion.parse(res.version);
        try testing.expect(parsed.pre == null);
        try testing.expectEqualStrings("zig.0.17.1", parsed.build.?);
    }

    {
        const res = try resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.1.0-rc.1");
        defer testing.allocator.free(res.version);
        try testing.expectEqualStrings("0.1.0-rc.1+zig.0.17.1", res.version);
        const parsed = try SemanticVersion.parse(res.version);
        try testing.expectEqualStrings("rc.1", parsed.pre.?);
        try testing.expectEqualStrings("zig.0.17.1", parsed.build.?);
    }

    {
        const res = try resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.2.0");
        try testing.expect(res == .tag_mismatch);
        try testing.expectEqualStrings("zest-0.2.0", res.tag_mismatch.found_tag);
    }
}

test "resolveFromGitDescribe ahead of tag and hyphenated tag safety" {
    const zig_base: SemanticVersion = .{ .major = 0, .minor = 17, .patch = 1 };

    // Ahead of release tag zest-0.1.0 when base_zest has been bumped to 0.2.0.
    {
        const base: SemanticVersion = .{ .major = 0, .minor = 2, .patch = 0 };
        const res = try resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.1.0-12-gabcdef123\n");
        defer testing.allocator.free(res.version);
        try testing.expectEqualStrings("0.2.0-dev.12+zig.0.17.1.abcdef123", res.version);
        const parsed = try SemanticVersion.parse(res.version);
        try testing.expectEqualStrings("dev.12", parsed.pre.?);
        try testing.expectEqualStrings("zig.0.17.1.abcdef123", parsed.build.?);
    }

    // Ahead of hyphenated prerelease tag zest-0.1.0-rc.1 when base_zest is 0.1.0:
    // must preserve the `rc.1` prerelease prefix so ordering stays strictly monotonic:
    //   0.1.0-dev.76 < 0.1.0-rc.1 < 0.1.0-rc.1.dev.12 < 0.1.0-rc.2 < 0.1.0
    {
        const base: SemanticVersion = .{ .major = 0, .minor = 1, .patch = 0 };
        const res = try resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.1.0-rc.1-12-gabcdef123");
        defer testing.allocator.free(res.version);
        try testing.expectEqualStrings("0.1.0-rc.1.dev.12+zig.0.17.1.abcdef123", res.version);

        const dev_pre = try SemanticVersion.parse("0.1.0-dev.76+zig.0.17.1.6676cb837");
        const rc1 = try SemanticVersion.parse("0.1.0-rc.1+zig.0.17.1");
        const rc1_dev = try SemanticVersion.parse(res.version);
        const rc2 = try SemanticVersion.parse("0.1.0-rc.2+zig.0.17.1");
        const release = try SemanticVersion.parse("0.1.0+zig.0.17.1");

        try testing.expectEqual(std.math.Order.lt, dev_pre.order(rc1));
        try testing.expectEqual(std.math.Order.lt, rc1.order(rc1_dev));
        try testing.expectEqual(std.math.Order.lt, rc1_dev.order(rc2));
        try testing.expectEqual(std.math.Order.lt, rc2.order(release));
    }

    // Ahead of older prerelease tag zest-0.1.0-rc.1 when base_zest was bumped to 0.2.0:
    // uses fresh 0.2.0-dev.12 (does not carry over 0.1.0's prerelease prefix).
    {
        const base: SemanticVersion = .{ .major = 0, .minor = 2, .patch = 0 };
        const res = try resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.1.0-rc.1-12-gabcdef123");
        defer testing.allocator.free(res.version);
        try testing.expectEqualStrings("0.2.0-dev.12+zig.0.17.1.abcdef123", res.version);
        _ = try SemanticVersion.parse(res.version);
    }

    // Violation: commits ahead of zest-0.1.0 while base_zest is still 0.1.0.
    {
        const base: SemanticVersion = .{ .major = 0, .minor = 1, .patch = 0 };
        const res = try resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.1.0-12-gabcdef123");
        try testing.expect(res == .not_greater_than_ancestor);
        try testing.expectEqual(@as(usize, 0), res.not_greater_than_ancestor.ancestor.major);
        try testing.expectEqual(@as(usize, 1), res.not_greater_than_ancestor.ancestor.minor);
        try testing.expectEqual(@as(usize, 0), res.not_greater_than_ancestor.ancestor.patch);
    }

    // Violation: ancestor tag is newer than base_zest.
    {
        const base: SemanticVersion = .{ .major = 0, .minor = 1, .patch = 0 };
        const res = try resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.2.0-5-gabcdef123");
        try testing.expect(res == .not_greater_than_ancestor);
    }
}

test "resolveFromGitDescribe rejects malformed descriptors" {
    const base: SemanticVersion = .{ .major = 0, .minor = 2, .patch = 0 };
    const zig_base: SemanticVersion = .{ .major = 0, .minor = 17, .patch = 1 };

    try testing.expectError(error.UnexpectedGitDescribe, resolveFromGitDescribe(testing.allocator, base, zig_base, "0.17.1-12-gabcdef123"));
    try testing.expectError(error.UnexpectedGitDescribe, resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-"));
    try testing.expectError(error.UnexpectedGitDescribe, resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-not-a-version"));
    try testing.expectError(error.UnexpectedGitDescribe, resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.2.0+extra"));
    try testing.expectError(error.UnexpectedGitDescribe, resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.1.0-0-gabcdef123"));
    try testing.expectError(error.UnexpectedGitDescribe, resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.1.0-01-gabcdef123"));
    try testing.expectError(error.UnexpectedGitDescribe, resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.1.0-12-gZZZZZZZZZ"));
    try testing.expectError(error.UnexpectedGitDescribe, resolveFromGitDescribe(testing.allocator, base, zig_base, "zest-0.1.0-12-gabc"));
}

test "no-tag and no-git fallback formatters" {
    const base: SemanticVersion = .{ .major = 0, .minor = 1, .patch = 0 };
    const zig_base: SemanticVersion = .{ .major = 0, .minor = 17, .patch = 1 };

    {
        const dev = try formatDevVersion(testing.allocator, base, zig_base, "121", "6676cb837");
        defer testing.allocator.free(dev);
        try testing.expectEqualStrings("0.1.0-dev.121+zig.0.17.1.6676cb837", dev);
        _ = try SemanticVersion.parse(dev);
    }

    {
        const dev0 = try formatDevVersion(testing.allocator, base, zig_base, "0", "6676cb837");
        defer testing.allocator.free(dev0);
        try testing.expectEqualStrings("0.1.0-dev.0+zig.0.17.1.6676cb837", dev0);
        _ = try SemanticVersion.parse(dev0);
    }

    {
        const rel = try formatReleaseVersion(testing.allocator, base, zig_base);
        defer testing.allocator.free(rel);
        try testing.expectEqualStrings("0.1.0+zig.0.17.1", rel);
        _ = try SemanticVersion.parse(rel);
    }

    try testing.expectError(error.InvalidGitMetadata, formatDevVersion(testing.allocator, base, zig_base, "01", "6676cb837"));
    try testing.expectError(error.InvalidGitMetadata, formatDevVersion(testing.allocator, base, zig_base, "", "6676cb837"));
    try testing.expectError(error.InvalidGitMetadata, formatDevVersion(testing.allocator, base, zig_base, "12", "nothex"));
}
