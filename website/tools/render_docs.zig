//! Thin `.zig` CLI wrapper that walks `docs/**/*.md` and invokes the `-fzest`-verified
//! Core `.zest` renderer (`md_html.zest`) to emit static HTML documentation pages.
//!
//! Why: Per `AGENTS.md`, OS directory traversal and file I/O live in this tiny `.zig`
//! substrate while 100% of Markdown parsing, HTML escaping, slug generation, link
//! rewriting, and HTML emission live in `-fzest`-verified `md_html.zest`.
//!
//! Usage:
//!   render_docs <docs_input_dir> <html_output_dir> <site_version>

const std = @import("std");
const md_html = @import("md_html");
const Dir = std.Io.Dir;

/// Renders every `.md` file under `docs_input_dir` into `html_output_dir` using the
/// shared `zestlang.org` chrome, relative root prefixes, and `site_version` branding.
pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const arena = init.arena.allocator();

    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 4) {
        std.debug.print("usage: {s} <docs_input_dir> <html_output_dir> <site_version>\n", .{args[0]});
        std.process.exit(2);
    }
    const docs_dir_path = args[1];
    const out_dir_path = args[2];
    const site_version = args[3];

    // Collect all `.md` relative paths and sort deterministically for reproducible builds.
    var rel_paths: std.ArrayList([]const u8) = .empty;
    {
        var docs_dir = try Dir.cwd().openDir(io, docs_dir_path, .{ .iterate = true });
        defer docs_dir.close(io);

        var walker = try docs_dir.walk(arena);
        defer walker.deinit();

        while (try walker.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.path, ".md")) continue;
            // Normalize any Windows path separators to `/` for URL/HTML consistency.
            const normalized = try arena.dupe(u8, entry.path);
            for (normalized) |*c| {
                if (c.* == '\\') c.* = '/';
            }
            try rel_paths.append(arena, normalized);
        }
    }

    std.mem.sort([]const u8, rel_paths.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    // Clear any prior generated files in the output directory so deleted docs never linger.
    try Dir.cwd().deleteTree(io, out_dir_path);
    try Dir.cwd().createDirPath(io, out_dir_path);

    // Reuse scratch buffers across all pages to minimize allocator churn.
    var body_html: std.ArrayList(u8) = .empty;
    defer body_html.deinit(gpa);
    var title_plain: std.ArrayList(u8) = .empty;
    defer title_plain.deinit(gpa);
    var title_html: std.ArrayList(u8) = .empty;
    defer title_html.deinit(gpa);
    var page_buf: std.ArrayList(u8) = .empty;
    defer page_buf.deinit(gpa);
    var escaped_title: std.ArrayList(u8) = .empty;
    defer escaped_title.deinit(gpa);

    for (rel_paths.items) |rel_md| {
        const in_path = try std.fs.path.join(arena, &.{ docs_dir_path, rel_md });
        const md_bytes = try Dir.cwd().readFileAlloc(io, in_path, gpa, .unlimited);
        defer gpa.free(md_bytes);

        const doc_depth = countSlashes(rel_md);
        const rel_html = try mapMdToHtmlRelPath(arena, rel_md);
        const is_docs_index = std.mem.eql(u8, rel_html, "index.html");

        body_html.clearRetainingCapacity();
        title_plain.clearRetainingCapacity();
        title_html.clearRetainingCapacity();
        try md_html.renderMarkdown(
            gpa,
            md_bytes,
            .{ .doc_depth = doc_depth, .strip_first_h1 = true },
            &body_html,
            &title_plain,
            &title_html,
        );

        if (title_plain.items.len == 0) {
            try title_plain.appendSlice(gpa, "Documentation");
            try title_html.appendSlice(gpa, "Documentation");
        }

        escaped_title.clearRetainingCapacity();
        try md_html.appendHtmlEscaped(gpa, &escaped_title, title_plain.items, true);

        const site_root = try repeatParentPrefix(arena, doc_depth + 1);
        const docs_root = try repeatParentPrefix(arena, doc_depth);

        page_buf.clearRetainingCapacity();
        try assemblePage(
            gpa,
            &page_buf,
            site_root,
            docs_root,
            site_version,
            escaped_title.items,
            title_html.items,
            body_html.items,
            is_docs_index,
        );

        const out_path = try std.fs.path.join(arena, &.{ out_dir_path, rel_html });
        if (std.fs.path.dirname(out_path)) |parent_dir| {
            try Dir.cwd().createDirPath(io, parent_dir);
        }
        try Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = page_buf.items });
    }
}

/// Counts `/` separators in a normalized relative path to determine nesting depth under `docs/`.
fn countSlashes(rel_path: []const u8) usize {
    var count: usize = 0;
    for (rel_path) |c| {
        if (c == '/') count += 1;
    }
    return count;
}

/// Maps `README.md` -> `index.html` and `<dir>/<name>.md` -> `<dir>/<name>.html`.
fn mapMdToHtmlRelPath(allocator: std.mem.Allocator, rel_md: []const u8) ![]u8 {
    const last_slash = std.mem.lastIndexOfScalar(u8, rel_md, '/');
    const dir_prefix = if (last_slash) |s| rel_md[0 .. s + 1] else "";
    const basename = if (last_slash) |s| rel_md[s + 1 ..] else rel_md;
    if (std.mem.eql(u8, basename, "README.md")) {
        return allocator.print("{s}index.html", .{dir_prefix});
    }
    return allocator.print("{s}.html", .{rel_md[0 .. rel_md.len - 3]});
}

/// Builds `n` repetitions of `"../"` so links work identically at `/` or under any subpath.
fn repeatParentPrefix(allocator: std.mem.Allocator, n: usize) ![]u8 {
    const out = try allocator.alloc(u8, n * 3);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        out[i * 3 + 0] = '.';
        out[i * 3 + 1] = '.';
        out[i * 3 + 2] = '/';
    }
    return out;
}

/// Emits the complete static HTML document matching `zestlang.org`'s header, hero, and footer.
fn assemblePage(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    site_root: []const u8,
    docs_root: []const u8,
    site_version: []const u8,
    escaped_title: []const u8,
    title_html: []const u8,
    body_html: []const u8,
    is_docs_index: bool,
) !void {
    try out.appendSlice(gpa,
        \\<!DOCTYPE html>
        \\<html lang="en">
        \\<head>
        \\  <meta charset="utf-8">
        \\  <meta name="viewport" content="width=device-width, initial-scale=1">
        \\  <title>
    );
    try out.appendSlice(gpa, escaped_title);
    try out.appendSlice(gpa, " &mdash; Zest Docs</title>\n  <meta name=\"description\" content=\"");
    try out.appendSlice(gpa, escaped_title);
    try out.appendSlice(gpa, " — Zest v");
    try out.appendSlice(gpa, site_version);
    try out.appendSlice(gpa, " documentation.\">\n  <link rel=\"stylesheet\" href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "style.css\">\n  <script defer src=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa,
        \\zest.js"></script>
        \\</head>
        \\<body>
        \\  <header class="site-header">
        \\    <div class="container header-inner">
        \\      <div class="header-top">
        \\        <a class="brand" href="
    );
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa,
        \\index.html">
        \\          <span class="brand-name">zest</span>
        \\          <span class="brand-ver">v
    );
    try out.appendSlice(gpa, site_version);
    try out.appendSlice(gpa,
        \\</span>
        \\        </a>
        \\      </div>
        \\      <nav class="site-nav" aria-label="Primary">
        \\        <a href="
    );
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "index.html\">Overview</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "safety.html\">Safety</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "gpu.html\">GPU</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "benchmarks.html\">Benchmarks</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "docs/index.html\" aria-current=\"page\">Docs</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "changes.html\">Changes</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa,
        \\install.html">Install</a>
        \\      </nav>
        \\    </div>
        \\  </header>
        \\
        \\  <section class="hero" aria-label="Documentation Header">
        \\    <div class="container hero-inner">
        \\
    );
    if (!is_docs_index) {
        try out.appendSlice(gpa, "      <p class=\"doc-breadcrumb\"><a href=\"");
        try out.appendSlice(gpa, docs_root);
        try out.appendSlice(gpa, "index.html\">&larr; Docs</a></p>\n");
    }
    try out.appendSlice(gpa, "      <h1>");
    try out.appendSlice(gpa, title_html);
    try out.appendSlice(gpa,
        \\</h1>
        \\    </div>
        \\  </section>
        \\
        \\  <main class="container doc-content">
        \\
    );
    try out.appendSlice(gpa, body_html);
    try out.appendSlice(gpa,
        \\  </main>
        \\
        \\  <footer class="site-footer">
        \\    <div class="container footer-inner">
        \\      <span>Zest v
    );
    try out.appendSlice(gpa, site_version);
    try out.appendSlice(gpa,
        \\ &middot; Self-hosted assets, zero external requests</span>
        \\      <div class="footer-links">
        \\        <a href="
    );
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "index.html\">Overview</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "safety.html\">Safety</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "gpu.html\">GPU</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "benchmarks.html\">Benchmarks</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "docs/index.html\">Docs</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa, "changes.html\">Changes</a>\n        <a href=\"");
    try out.appendSlice(gpa, site_root);
    try out.appendSlice(gpa,
        \\install.html">Install</a>
        \\      </div>
        \\    </div>
        \\  </footer>
        \\</body>
        \\</html>
        \\
    );
}
