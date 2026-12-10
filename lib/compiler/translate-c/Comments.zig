//! C source comment indexing and Zig-safe formatting for `-fidiomatic` mode.
//!
//! Each user C source file (`aro.Source.Kind.user`, excluding synthetic
//! `<builtin>` / `<command line>` buffers) is lexed forward once into a flat
//! sorted array of `CommentSpan`s. Lookups binary-search for contiguous
//! leading comments immediately preceding a declaration, field, enum variant,
//! or statement, mark spans monotonically emitted (preventing duplicates even
//! when AST nodes are visited out of source order), and sanitize every output
//! line so tabs, carriage returns, control characters, invalid UTF-8 bytes,
//! and accidental `///` / `//!` prefixes can never break Zig lexing or parsing.

const std = @import("std");
const mem = std.mem;
const aro = @import("aro");

const Comments = @This();

const CommentSpan = struct {
    start: u32,
    end: u32,
    is_block: bool,
    is_doc: bool,
    /// True iff only horizontal whitespace precedes `start` on its starting
    /// line. Prevents trailing same-line comments (`int a; /* about a */`)
    /// from being misattached as leading comments of the following line.
    is_leading_line: bool,
    emitted: bool = false,
};

const FileIndex = struct {
    buf: []const u8,
    spans: []CommentSpan,
};

pub const ExtractedComment = struct {
    /// Formatted `// ...` lines (newline-separated, no trailing newline).
    regular: ?[]const u8 = null,
    /// Formatted `/// ...` lines (newline-separated, no trailing newline).
    /// Guaranteed `null` whenever `allow_doc == false`.
    doc: ?[]const u8 = null,
};

files: std.AutoHashMapUnmanaged(aro.Source.Id, ?FileIndex) = .empty,

pub fn deinit(self: *Comments, gpa: mem.Allocator) void {
    var it = self.files.valueIterator();
    while (it.next()) |opt_idx| {
        if (opt_idx.*) |idx| {
            gpa.free(idx.spans);
        }
    }
    self.files.deinit(gpa);
    self.* = undefined;
}

/// Returns the cached comment index for `source_id`, scanning the file once
/// on first access. Returns `null` for system headers, `<builtin>` buffers,
/// and synthetic sources so glibc/system copyright headers are never emitted.
fn getOrScanFile(
    self: *Comments,
    gpa: mem.Allocator,
    comp: *const aro.Compilation,
    source_id: aro.Source.Id,
) mem.Allocator.Error!?*FileIndex {
    if (source_id.index == .unused or source_id.index == .generated) return null;
    const gop = try self.files.getOrPut(gpa, source_id);
    if (!gop.found_existing) {
        // Initialize slot before fallible scan so `deinit` never frees garbage on OOM.
        gop.value_ptr.* = null;
        const src = comp.getSource(source_id);
        if (src.kind != .user or (src.path.len > 0 and src.path[0] == '<')) {
            return null;
        }
        const spans = try scanSourceComments(gpa, src.buf);
        gop.value_ptr.* = .{
            .buf = src.buf,
            .spans = spans,
        };
    }
    return if (gop.value_ptr.*) |*idx| idx else null;
}

/// Single linear forward scan over a C source buffer collecting all `//` and
/// `/* ... */` comment spans while skipping string and character literals.
fn scanSourceComments(gpa: mem.Allocator, buf: []const u8) mem.Allocator.Error![]CommentSpan {
    var spans: std.ArrayList(CommentSpan) = .empty;
    errdefer spans.deinit(gpa);

    var i: usize = 0;
    var line_has_code = false;

    while (i < buf.len) {
        const c = buf[i];
        switch (c) {
            '\n' => {
                line_has_code = false;
                i += 1;
            },
            ' ', '\t', '\r' => {
                i += 1;
            },
            '"', '\'' => {
                const quote = c;
                line_has_code = true;
                i += 1;
                while (i < buf.len) {
                    if (buf[i] == '\\' and i + 1 < buf.len) {
                        // Handle CRLF line splice (`\\\r\n`) as well as LF splice / escape (`\\x`).
                        if (buf[i + 1] == '\r' and i + 2 < buf.len and buf[i + 2] == '\n') {
                            i += 3;
                        } else {
                            i += 2;
                        }
                        continue;
                    }
                    if (buf[i] == quote) {
                        i += 1;
                        break;
                    }
                    if (buf[i] == '\n') {
                        line_has_code = false;
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            },
            '/' => {
                if (i + 1 < buf.len and buf[i + 1] == '/') {
                    const start: u32 = @intCast(i);
                    const is_leading = !line_has_code;
                    const is_doc = i + 2 < buf.len and ((buf[i + 2] == '/' and (i + 3 >= buf.len or buf[i + 3] != '/')) or
                        buf[i + 2] == '!');
                    i += 2;
                    while (i < buf.len) {
                        if (buf[i] == '\n') {
                            // Continue `//` comment across C phase-2 line splices (`\\\n` or `\\\r\n`).
                            if (i >= start + 3 and buf[i - 1] == '\\') {
                                i += 1;
                                continue;
                            }
                            if (i >= start + 4 and buf[i - 1] == '\r' and buf[i - 2] == '\\') {
                                i += 1;
                                continue;
                            }
                            break;
                        }
                        i += 1;
                    }
                    try spans.append(gpa, .{
                        .start = start,
                        .end = @intCast(i),
                        .is_block = false,
                        .is_doc = is_doc,
                        .is_leading_line = is_leading,
                    });
                } else if (i + 1 < buf.len and buf[i + 1] == '*') {
                    const start: u32 = @intCast(i);
                    const is_leading = !line_has_code;
                    var is_doc = false;
                    if (i + 2 < buf.len) {
                        if (buf[i + 2] == '!') {
                            // `/*! ... */` (not `/*!*/`)
                            is_doc = !(i + 4 < buf.len and buf[i + 3] == '*' and buf[i + 4] == '/');
                        } else if (buf[i + 2] == '*') {
                            // `/** ... */` (not empty `/**/` and not decorative banner `/***`)
                            is_doc = !(i + 3 < buf.len and (buf[i + 3] == '/' or buf[i + 3] == '*'));
                        }
                    }
                    var crossed_nl = false;
                    i += 2;
                    while (i + 1 < buf.len) : (i += 1) {
                        if (buf[i] == '\n') crossed_nl = true;
                        if (buf[i] == '*' and buf[i + 1] == '/') {
                            i += 2;
                            break;
                        }
                    } else {
                        i = buf.len;
                    }
                    if (crossed_nl) line_has_code = false;
                    try spans.append(gpa, .{
                        .start = start,
                        .end = @intCast(i),
                        .is_block = true,
                        .is_doc = is_doc,
                        .is_leading_line = is_leading,
                    });
                } else {
                    line_has_code = true;
                    i += 1;
                }
            },
            else => {
                line_has_code = true;
                i += 1;
            },
        }
    }

    return spans.toOwnedSlice(gpa);
}

/// Walks backwards in `tree.tokens` from `tok_idx` to the first token of the
/// enclosing declaration, field, enum variant, or statement within the same
/// source file (stopping at `;`, `{`, `}`, `,`, `:` at zero nesting depth).
fn findStartLocation(tree: *const aro.Tree, tok_idx: aro.Tree.TokenIndex) ?aro.Source.Location {
    const tok_ids = tree.tokens.items(.id);
    const tok_locs = tree.tokens.items(.loc);
    if (tok_idx >= tok_locs.len) return null;

    const target_id = tok_locs[tok_idx].id;
    if (target_id.index == .unused or target_id.index == .generated) return null;

    var cur = tok_idx;
    var depth: u32 = 0;
    while (cur > 0) {
        const prev = cur - 1;
        const prev_loc = tok_locs[prev];
        if (prev_loc.id != target_id) break;
        if (prev_loc.byte_offset >= tok_locs[cur].byte_offset) break;

        switch (tok_ids[prev]) {
            .r_paren, .r_bracket => depth += 1,
            .l_paren, .l_bracket => {
                if (depth == 0) break;
                depth -= 1;
            },
            .semicolon, .l_brace, .r_brace, .comma, .colon, .eof, .nl => {
                if (depth == 0) break;
            },
            else => {},
        }
        cur = prev;
    }

    return tok_locs[cur];
}

/// Checks that `slice` consists exclusively of ASCII whitespace and contains
/// at most `max_newlines` newline characters (so unrelated file banners
/// separated by a blank line or `#include` directives are never attached).
fn isWhitespaceGap(slice: []const u8, max_newlines: u32) bool {
    var newlines: u32 = 0;
    for (slice) |b| {
        switch (b) {
            ' ', '\t', '\r' => {},
            '\n' => {
                newlines += 1;
                if (newlines > max_newlines) return false;
            },
            else => return false,
        }
    }
    return true;
}

/// Extracts and formats contiguous leading C comments immediately preceding
/// `tok_idx`, marking every extracted span emitted so comments are never
/// duplicated. When `allow_doc == true` (top-level declarations, struct/union
/// fields, enum variants), trailing Doxygen-style comments become Zig `///`
/// doc comments; when `allow_doc == false` (statements inside function bodies),
/// all comments are emitted as regular `//` lines so Zig never rejects them.
pub fn extractLeading(
    self: *Comments,
    arena: mem.Allocator,
    gpa: mem.Allocator,
    comp: *const aro.Compilation,
    tree: *const aro.Tree,
    tok_idx: aro.Tree.TokenIndex,
    allow_doc: bool,
) mem.Allocator.Error!ExtractedComment {
    const start_loc = findStartLocation(tree, tok_idx) orelse return .{};
    const file_idx = (try self.getOrScanFile(gpa, comp, start_loc.id)) orelse return .{};
    if (file_idx.spans.len == 0) return .{};

    // Binary search for the last comment whose `end <= start_loc.byte_offset`.
    var lo: usize = 0;
    var hi: usize = file_idx.spans.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (file_idx.spans[mid].end <= start_loc.byte_offset) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) return .{};
    const end_idx = lo - 1;

    const last_span = file_idx.spans[end_idx];
    if (last_span.emitted or !last_span.is_leading_line) return .{};
    if (!isWhitespaceGap(file_idx.buf[last_span.end..start_loc.byte_offset], 1)) return .{};

    // Extend backwards across contiguous leading comment spans (no blank lines or code).
    var first_idx = end_idx;
    while (first_idx > 0) {
        const prev = file_idx.spans[first_idx - 1];
        if (prev.emitted or !prev.is_leading_line) break;
        if (!isWhitespaceGap(file_idx.buf[prev.end..file_idx.spans[first_idx].start], 1)) break;
        first_idx -= 1;
    }

    // Mark all extracted spans emitted monotonically.
    const group = file_idx.spans[first_idx .. end_idx + 1];
    for (group) |*s| s.emitted = true;

    // Only a trailing suffix of `is_doc` spans may become Zig `///` doc comments
    // (Zig forbids regular `//` comments between `///` and its target declaration).
    var doc_start: usize = group.len;
    if (allow_doc) {
        while (doc_start > 0 and group[doc_start - 1].is_doc) {
            doc_start -= 1;
        }
    }

    var regular_buf: std.ArrayList(u8) = .empty;
    defer regular_buf.deinit(gpa);
    for (group[0..doc_start]) |span| {
        try formatCommentSpan(gpa, &regular_buf, file_idx.buf[span.start..span.end], span, false);
    }

    var doc_buf: std.ArrayList(u8) = .empty;
    defer doc_buf.deinit(gpa);
    for (group[doc_start..]) |span| {
        try formatCommentSpan(gpa, &doc_buf, file_idx.buf[span.start..span.end], span, true);
    }

    return .{
        .regular = if (regular_buf.items.len > 0) try arena.dupe(u8, regular_buf.items) else null,
        .doc = if (doc_buf.items.len > 0) try arena.dupe(u8, doc_buf.items) else null,
    };
}

/// Formats a single raw C comment slice (`//...` or `/*...*/`) into one or
/// more Zig-lexer-safe `//` or `///` lines appended to `out`.
fn formatCommentSpan(
    gpa: mem.Allocator,
    out: *std.ArrayList(u8),
    raw: []const u8,
    span: CommentSpan,
    emit_doc: bool,
) mem.Allocator.Error!void {
    if (!span.is_block) {
        var body = raw[2..];
        if (span.is_doc and body.len > 0 and (body[0] == '/' or body[0] == '!')) {
            body = body[1..];
        }
        // A `//` comment may span multiple physical lines via C `\` line splices.
        // Emit each physical line separately (stripping the trailing splice `\`) so
        // no raw newline can ever break out of a Zig `//` comment.
        var it = mem.splitScalar(u8, body, '\n');
        while (it.next()) |phys_line| {
            const has_more = it.peek() != null;
            var line = mem.trimEnd(u8, phys_line, "\r");
            if (has_more and line.len > 0 and line[line.len - 1] == '\\') {
                line = line[0 .. line.len - 1];
            }
            try appendFormattedLine(gpa, out, line, emit_doc);
        }
        return;
    }

    // Block comment `/* ... */` (or `/** ... */` / `/*! ... */`).
    var inner = raw[2..];
    if (inner.len >= 2 and inner[inner.len - 2] == '*' and inner[inner.len - 1] == '/') {
        inner = inner[0 .. inner.len - 2];
    }
    if (span.is_doc and inner.len > 0 and (inner[0] == '*' or inner[0] == '!')) {
        inner = inner[1..];
    }

    var lines: std.ArrayList([]const u8) = .empty;
    defer lines.deinit(gpa);
    var it = mem.splitScalar(u8, inner, '\n');
    while (it.next()) |line| {
        try lines.append(gpa, line);
    }

    // Trim leading empty line (`/**\n * ...`) and trailing empty line (`\n */`).
    var start_line: usize = 0;
    var end_line: usize = lines.items.len;
    while (start_line < end_line and mem.trim(u8, lines.items[start_line], " \t\r").len == 0) {
        start_line += 1;
    }
    while (end_line > start_line and mem.trim(u8, lines.items[end_line - 1], " \t\r").len == 0) {
        end_line -= 1;
    }

    for (lines.items[start_line..end_line], start_line..) |raw_line, idx| {
        var line = mem.trimEnd(u8, raw_line, " \t\r");
        if (idx > start_line or start_line > 0) {
            const trimmed_left = mem.trimStart(u8, line, " \t");
            if (trimmed_left.len > 0 and trimmed_left[0] == '*') {
                // Strip leading `*` decoration on multi-line C block comments.
                line = trimmed_left[1..];
            } else {
                line = trimmed_left;
            }
        } else {
            line = mem.trimStart(u8, line, " \t");
        }
        try appendFormattedLine(gpa, out, line, emit_doc);
    }
}

/// Appends one sanitized Zig comment line (`// ...` or `/// ...`) to `out`.
///
/// Enforces every Zig tokenizer invariant for comments:
/// - Expands `\t` to 4 spaces (Zig rejects literal TAB in comments).
/// - Strips `\r` and replaces ASCII control bytes (`< 0x20`, `0x7F`) with `' '`.
/// - Encodes any non-UTF-8 bytes (e.g. Latin-1 `©` 0xA9) as valid UTF-8.
/// - Guards against accidental `///` / `//!` (in regular mode) and `////` (in doc mode).
fn appendFormattedLine(
    gpa: mem.Allocator,
    out: *std.ArrayList(u8),
    raw_line: []const u8,
    emit_doc: bool,
) mem.Allocator.Error!void {
    if (out.items.len > 0) {
        try out.append(gpa, '\n');
    }

    var sanitized: std.ArrayList(u8) = .empty;
    defer sanitized.deinit(gpa);

    const valid_utf8 = std.unicode.utf8ValidateSlice(raw_line);
    for (raw_line) |b| {
        if (b == '\r') continue;
        if (b == '\t') {
            try sanitized.appendSlice(gpa, "    ");
        } else if (b < 0x20 or b == 0x7F) {
            try sanitized.append(gpa, ' ');
        } else if (!valid_utf8 and b >= 0x80) {
            // Transcode Latin-1 byte to 2-byte valid UTF-8 sequence.
            try sanitized.append(gpa, 0xC0 | (b >> 6));
            try sanitized.append(gpa, 0x80 | (b & 0x3F));
        } else {
            try sanitized.append(gpa, b);
        }
    }

    const clean = mem.trimEnd(u8, sanitized.items, " ");
    const prefix = if (emit_doc) "///" else "//";
    try out.appendSlice(gpa, prefix);
    if (clean.len == 0) return;

    // Ensure a space after `//` or `///` when needed (and ALWAYS before `/` or `!`
    // so Zig never mis-lexes a regular comment as `.doc_comment` / `.container_doc_comment`
    // or a doc comment `///` + `/` as a non-doc comment `////`).
    if (clean[0] == ' ') {
        try out.appendSlice(gpa, clean);
    } else {
        try out.append(gpa, ' ');
        try out.appendSlice(gpa, clean);
    }
}
