//! Anneal-style formal verification receipt generator and tamper checker (`zest_verify`).
//!
//! Why: Turns Zest's Lean 4 proof suite and `ZestSSA` differential harness into a
//! machine-checkable, cryptographically bound verification receipt. Any edit to a
//! proof file, toolchain, build config, IR definition, or exporter invalidates
//! the BLAKE3 receipt until `zest_verify` re-runs `lake build`, `#print axioms`,
//! and differential testing.
//!
//! How:
//! - Mode 1 (`--proofs-dir <dir> --out <receipt.json>`):
//!   1. Runs `lake build` in `<proofs-dir>`.
//!   2. Recursively scans every `*.lean` file under `<proofs-dir>` (excluding `.lake/`),
//!      stripping `--`, nested `/- ... -/`, char literals, and string literals to
//!      enforce `sorry_count == 0`, `axiom_count == 0`, zero forbidden soundness
//!      escapes (`sorryAx`, `opaque`, `unsafe`, `implemented_by`, `extern`,
//!      `native_decide`, `Lean.ofReduceBool`, `Lean.trustCompiler`, guillemets),
//!      and collects all public `theorem`/`lemma` declarations.
//!   3. Generates and runs a Lean `#print axioms` check on every discovered
//!      public theorem/lemma, strictly anchoring each output line to its exact
//!      theorem name and enforcing `{propext, Classical.choice, Quot.sound}` only.
//!   4. Runs the `ZestSSA` differential equivalence test (`src/zest_ssa/diff_lean.zig`)
//!      comparing Zest's `evalSsaFunc` against Lean's `SsaIr.evalFunc`.
//!   5. Computes BLAKE3 digests of all verified `.lean` files, `lean-toolchain`,
//!      `lakefile.toml`, and all Zig TCB sources (`ir.zig`, `eval.zig`,
//!      `export_lean.zig`, `diff_lean.zig`, `zest2lean.zig`, `zest_verify.zig`)
//!      and emits a deterministic JSON receipt (`schema_version: 1`).
//! - Mode 2 (`--check-receipt <receipt.json> --proofs-dir <dir>`):
//!   Re-hashes every file in `file_hashes`, verifies `lean_toolchain` matches
//!   `<proofs-dir>/lean-toolchain`, ensures every current `.lean` file and every
//!   required TCB file is covered by the receipt, and exits non-zero on any tamper.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Dir = Io.Dir;
const Blake3 = std.crypto.hash.Blake3;

/// Zig TCB files that MUST be BLAKE3-hashed in every verification receipt.
pub const zig_tcb_files = [_][]const u8{
    "src/zest_ssa/ir.zig",
    "src/zest_ssa/eval.zig",
    "src/zest_ssa/export_lean.zig",
    "src/zest_ssa/diff_lean.zig",
    "tools/zest2lean.zig",
    "tools/zest_verify.zig",
};

/// Result of lexically scanning a single `.lean` source file.
pub const LeanScanResult = struct {
    sorry_count: usize = 0,
    axiom_count: usize = 0,
    /// Count of forbidden soundness escapes (`opaque`, `unsafe`, `implemented_by`,
    /// `extern`, `native_decide`, `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, `«`).
    forbidden_count: usize = 0,
    /// Owned list of fully-qualified public theorem/lemma names.
    theorems: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *LeanScanResult, gpa: Allocator) void {
        for (self.theorems.items) |t| gpa.free(t);
        self.theorems.deinit(gpa);
    }
};

/// File path paired with its lowercase 64-char hex BLAKE3 digest.
pub const FileHashEntry = struct {
    path: []const u8,
    blake3: [64]u8,
};

/// In-memory representation of a verification receipt.
pub const Receipt = struct {
    schema_version: u32 = 1,
    lean_toolchain: []const u8,
    status: []const u8,
    theorem_count: usize,
    sorry_count: usize,
    axiom_count: usize,
    axiom_check: []const u8,
    differential_cases: usize,
    file_hashes: []const FileHashEntry,
};

/// Parsed CLI options for `zest_verify`.
pub const CliConfig = struct {
    proofs_dir: []const u8 = "proofs/lean4",
    repo_root: []const u8 = ".",
    work_dir: []const u8 = "/home/phil/scratch/zest-work/lean-diff",
    out_path: ?[]const u8 = null,
    check_receipt_path: ?[]const u8 = null,
};

/// Strips trailing `/` from a directory path so relative paths match consistently.
pub fn normalizeDirPath(p: []const u8) []const u8 {
    const trimmed = std.mem.trimEnd(u8, p, "/");
    return if (trimmed.len == 0) "." else trimmed;
}

/// Parses CLI arguments fail-closed, rejecting unknown flags or missing values.
pub fn parseArgs(args: []const []const u8) error{ UnknownFlag, MissingFlagValue }!CliConfig {
    var cfg: CliConfig = .{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--proofs-dir")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.proofs_dir = normalizeDirPath(args[i]);
        } else if (std.mem.eql(u8, args[i], "--repo-root")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.repo_root = normalizeDirPath(args[i]);
        } else if (std.mem.eql(u8, args[i], "--work-dir")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.work_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--out")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.out_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--check-receipt")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.check_receipt_path = args[i];
        } else {
            return error.UnknownFlag;
        }
    }
    return cfg;
}

/// Returns true iff `c` can appear inside a Lean 4 identifier token.
fn isLeanIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '\'' or c == '.';
}

/// Strips Lean 4 line comments (`--`), nested block comments (`/- ... -/`),
/// character literals (`'x'`, `'"'`, `'\''`, `'\\'`), and string literals (`"..."`)
/// so keyword scanning never triggers on comments/literals and `'"'` cannot desync
/// string-literal tracking.
pub fn stripLeanCommentsAndStrings(gpa: Allocator, src: []const u8) Allocator.Error![]u8 {
    var out = try gpa.alloc(u8, src.len);
    var i: usize = 0;
    var block_depth: usize = 0;
    var in_line_comment = false;
    var in_string = false;

    while (i < src.len) {
        const c = src[i];
        if (in_line_comment) {
            if (c == '\n') {
                in_line_comment = false;
                out[i] = '\n';
            } else {
                out[i] = ' ';
            }
            i += 1;
            continue;
        }
        if (block_depth > 0) {
            if (i + 1 < src.len and c == '/' and src[i + 1] == '-') {
                block_depth += 1;
                out[i] = ' ';
                out[i + 1] = ' ';
                i += 2;
                continue;
            }
            if (i + 1 < src.len and c == '-' and src[i + 1] == '/') {
                block_depth -= 1;
                out[i] = ' ';
                out[i + 1] = ' ';
                i += 2;
                continue;
            }
            out[i] = if (c == '\n') '\n' else ' ';
            i += 1;
            continue;
        }
        if (in_string) {
            if (c == '\\' and i + 1 < src.len) {
                out[i] = ' ';
                out[i + 1] = ' ';
                i += 2;
                continue;
            }
            if (c == '"') {
                in_string = false;
            }
            out[i] = if (c == '\n') '\n' else ' ';
            i += 1;
            continue;
        }
        if (i + 1 < src.len and c == '-' and src[i + 1] == '-') {
            in_line_comment = true;
            out[i] = ' ';
            out[i + 1] = ' ';
            i += 2;
            continue;
        }
        if (i + 1 < src.len and c == '/' and src[i + 1] == '-') {
            block_depth = 1;
            out[i] = ' ';
            out[i + 1] = ' ';
            i += 2;
            continue;
        }
        if (c == '"') {
            in_string = true;
            out[i] = ' ';
            i += 1;
            continue;
        }
        // Lean 4 character literal (`'a'`, `'"'`, `'\''`, `'\\'`): only when not
        // attached as a prime suffix to a preceding identifier (`env'`, `fuel'`).
        if (c == '\'' and (i == 0 or !isLeanIdentChar(src[i - 1]))) {
            if (i + 3 < src.len and src[i + 1] == '\\' and src[i + 3] == '\'') {
                out[i] = ' ';
                out[i + 1] = ' ';
                out[i + 2] = ' ';
                out[i + 3] = ' ';
                i += 4;
                continue;
            }
            if (i + 2 < src.len and src[i + 1] != '\\' and src[i + 1] != '\n' and src[i + 2] == '\'') {
                out[i] = ' ';
                out[i + 1] = ' ';
                out[i + 2] = ' ';
                i += 3;
                continue;
            }
        }
        out[i] = c;
        i += 1;
    }
    return out;
}

/// Returns true iff `tok` is a forbidden Lean 4 soundness/trust-escape keyword.
fn isForbiddenEscapeToken(tok: []const u8) bool {
    const forbidden = [_][]const u8{
        "sorryAx",
        "opaque",
        "unsafe",
        "implemented_by",
        "extern",
        "native_decide",
        "Lean.ofReduceBool",
        "ofReduceBool",
        "Lean.trustCompiler",
        "trustCompiler",
    };
    for (forbidden) |f| {
        if (std.mem.eql(u8, tok, f)) return true;
    }
    return false;
}

/// Scans stripped Lean 4 source for `sorry`, `axiom`, forbidden trust escapes,
/// and public `theorem`/`lemma` declarations, tracking `namespace` (including
/// dotted `namespace A.B`) and `end` (named or bare) scopes.
pub fn scanLeanSource(gpa: Allocator, src: []const u8) Allocator.Error!LeanScanResult {
    const cleaned = try stripLeanCommentsAndStrings(gpa, src);
    defer gpa.free(cleaned);

    var res: LeanScanResult = .{};
    errdefer res.deinit(gpa);

    // Reject guillemet-escaped identifiers (`«...»`, UTF-8 0xC2 0xAB) which could
    // bypass ASCII keyword matching.
    if (std.mem.indexOf(u8, cleaned, "\xC2\xAB") != null) {
        res.forbidden_count += 1;
    }

    var ns_stack: std.ArrayListUnmanaged([]const u8) = .empty;
    defer ns_stack.deinit(gpa);

    var prev_tok: []const u8 = "";
    var i: usize = 0;
    while (i < cleaned.len) {
        while (i < cleaned.len and std.ascii.isWhitespace(cleaned[i])) : (i += 1) {}
        if (i >= cleaned.len) break;

        const start = i;
        if (isLeanIdentChar(cleaned[i])) {
            while (i < cleaned.len and isLeanIdentChar(cleaned[i])) : (i += 1) {}
        } else {
            i += 1;
        }
        const tok = cleaned[start..i];

        if (std.mem.eql(u8, tok, "sorry")) {
            res.sorry_count += 1;
        } else if (std.mem.eql(u8, tok, "axiom")) {
            res.axiom_count += 1;
        } else if (isForbiddenEscapeToken(tok)) {
            res.forbidden_count += 1;
        } else if (std.mem.eql(u8, tok, "namespace")) {
            while (i < cleaned.len and std.ascii.isWhitespace(cleaned[i])) : (i += 1) {}
            const ns_start = i;
            while (i < cleaned.len and isLeanIdentChar(cleaned[i])) : (i += 1) {}
            if (i > ns_start) {
                var parts = std.mem.splitScalar(u8, cleaned[ns_start..i], '.');
                while (parts.next()) |part| {
                    if (part.len > 0) try ns_stack.append(gpa, part);
                }
            }
        } else if (std.mem.eql(u8, tok, "end")) {
            // Look ahead on the same line for an optional namespace name.
            var j = i;
            while (j < cleaned.len and (cleaned[j] == ' ' or cleaned[j] == '\t')) : (j += 1) {}
            if (j < cleaned.len and isLeanIdentChar(cleaned[j])) {
                const end_start = j;
                while (j < cleaned.len and isLeanIdentChar(cleaned[j])) : (j += 1) {}
                const end_name = cleaned[end_start..j];
                i = j;
                // Count dotted segments to pop matching suffixes from ns_stack.
                var segs: std.ArrayListUnmanaged([]const u8) = .empty;
                defer segs.deinit(gpa);
                var pit = std.mem.splitScalar(u8, end_name, '.');
                while (pit.next()) |p| {
                    if (p.len > 0) try segs.append(gpa, p);
                }
                if (segs.items.len > 0 and ns_stack.items.len >= segs.items.len) {
                    var matches = true;
                    for (segs.items, 0..) |seg, k| {
                        if (!std.mem.eql(u8, ns_stack.items[ns_stack.items.len - segs.items.len + k], seg)) {
                            matches = false;
                            break;
                        }
                    }
                    if (matches) {
                        ns_stack.items.len -= segs.items.len;
                    }
                }
            } else if (ns_stack.items.len > 0) {
                // Bare `end` pops one namespace level.
                _ = ns_stack.pop();
            }
        } else if (std.mem.eql(u8, tok, "theorem") or std.mem.eql(u8, tok, "lemma")) {
            const is_private = std.mem.eql(u8, prev_tok, "private");
            while (i < cleaned.len and std.ascii.isWhitespace(cleaned[i])) : (i += 1) {}
            const name_start = i;
            while (i < cleaned.len and isLeanIdentChar(cleaned[i])) : (i += 1) {}
            if (!is_private and i > name_start) {
                const short_name = cleaned[name_start..i];
                var qname: std.ArrayListUnmanaged(u8) = .empty;
                errdefer qname.deinit(gpa);
                for (ns_stack.items) |ns| {
                    try qname.appendSlice(gpa, ns);
                    try qname.append(gpa, '.');
                }
                try qname.appendSlice(gpa, short_name);
                try res.theorems.append(gpa, try qname.toOwnedSlice(gpa));
            }
        }

        prev_tok = tok;
    }

    return res;
}

/// Validates the stdout of `lake env lean AxiomCheck.lean` strictly 1-to-1 against
/// `expected_theorems`. Every expected theorem name must appear anchored as
/// `'<name>' does not depend on any axioms` or `'<name>' depends on axioms: [...]`
/// using ONLY `{propext, Classical.choice, Quot.sound}` (supporting multi-line wrapped lists).
pub fn validateAxiomsOutput(
    gpa: Allocator,
    stdout: []const u8,
    expected_theorems: []const []const u8,
) (Allocator.Error || error{ DisallowedAxiom, AxiomCheckIncomplete })!void {
    const allowed = [_][]const u8{ "propext", "Classical.choice", "Quot.sound" };
    var pos: usize = 0;

    for (expected_theorems) |thm| {
        const prefix = try std.fmt.allocPrint(gpa, "'{s}' ", .{thm});
        defer gpa.free(prefix);

        const found = std.mem.indexOfPos(u8, stdout, pos, prefix) orelse return error.AxiomCheckIncomplete;
        const after = found + prefix.len;

        const no_ax = "does not depend on any axioms";
        const dep_ax = "depends on axioms: [";

        if (std.mem.startsWith(u8, stdout[after..], no_ax)) {
            pos = after + no_ax.len;
        } else if (std.mem.startsWith(u8, stdout[after..], dep_ax)) {
            const start = after + dep_ax.len;
            const close = std.mem.indexOfScalarPos(u8, stdout, start, ']') orelse return error.DisallowedAxiom;
            const list_str = stdout[start..close];
            var items = std.mem.splitScalar(u8, list_str, ',');
            while (items.next()) |raw_ax| {
                const ax = std.mem.trim(u8, raw_ax, " \t\r\n");
                if (ax.len == 0) continue;
                var ok = false;
                for (allowed) |a| {
                    if (std.mem.eql(u8, ax, a)) {
                        ok = true;
                        break;
                    }
                }
                if (!ok) return error.DisallowedAxiom;
            }
            pos = close + 1;
        } else {
            return error.DisallowedAxiom;
        }
    }
}

/// Computes the lowercase 64-hex-char BLAKE3 digest of `data`.
pub fn blake3Hex(data: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    Blake3.hash(data, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

/// Writes a JSON-escaped string literal (`"..."`).
fn writeJsonString(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    for (s) |ch| {
        switch (ch) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => try w.writeByte(ch),
        }
    }
    try w.writeByte('"');
}

/// Serializes `receipt` into deterministic, pretty-printed JSON.
pub fn formatReceiptJson(gpa: Allocator, receipt: Receipt) (Allocator.Error || std.Io.Writer.Error)![]u8 {
    var out = std.Io.Writer.Allocating.init(gpa);
    errdefer out.deinit();
    const w = &out.writer;

    try w.writeAll("{\n");
    try w.print("  \"schema_version\": {d},\n", .{receipt.schema_version});
    try w.writeAll("  \"lean_toolchain\": ");
    try writeJsonString(w, receipt.lean_toolchain);
    try w.writeAll(",\n  \"status\": ");
    try writeJsonString(w, receipt.status);
    try w.print(",\n  \"theorem_count\": {d},\n", .{receipt.theorem_count});
    try w.print("  \"sorry_count\": {d},\n", .{receipt.sorry_count});
    try w.print("  \"axiom_count\": {d},\n", .{receipt.axiom_count});
    try w.writeAll("  \"axiom_check\": ");
    try writeJsonString(w, receipt.axiom_check);
    try w.print(",\n  \"differential_cases\": {d},\n", .{receipt.differential_cases});
    try w.writeAll("  \"file_hashes\": {\n");
    for (receipt.file_hashes, 0..) |fh, idx| {
        try w.writeAll("    ");
        try writeJsonString(w, fh.path);
        try w.print(": \"{s}\"", .{fh.blake3});
        if (idx + 1 < receipt.file_hashes.len) try w.writeByte(',');
        try w.writeByte('\n');
    }
    try w.writeAll("  }\n}\n");
    return out.toOwnedSlice();
}

/// Rejects unsafe paths (`..`, `.`, `//`, leading `/`, or `\\`) in untrusted receipt JSON.
pub fn isSafeRelativePath(p: []const u8) bool {
    if (p.len == 0 or p[0] == '/' or p[p.len - 1] == '/') return false;
    if (std.mem.indexOfScalar(u8, p, '\\') != null) return false;
    if (std.mem.indexOf(u8, p, "//") != null) return false;
    var it = std.mem.splitScalar(u8, p, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

/// Recursively collects all `*.lean` files under `<repo_root>/<rel_dir>`, skipping `.lake/`.
fn collectLeanFilesRecursive(
    gpa: Allocator,
    io: Io,
    repo_root: []const u8,
    rel_dir: []const u8,
    list: *std.ArrayListUnmanaged([]u8),
) !void {
    const full_dir = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ repo_root, rel_dir });
    defer gpa.free(full_dir);

    var dir = try Dir.cwd().openDir(io, full_dir, .{ .iterate = true });
    defer dir.close(io);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.eql(u8, entry.name, ".lake")) continue;
        const child_rel = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ rel_dir, entry.name });
        errdefer gpa.free(child_rel);
        switch (entry.kind) {
            .file => {
                if (std.mem.endsWith(u8, entry.name, ".lean")) {
                    try list.append(gpa, child_rel);
                } else {
                    gpa.free(child_rel);
                }
            },
            .directory => {
                defer gpa.free(child_rel);
                try collectLeanFilesRecursive(gpa, io, repo_root, child_rel, list);
            },
            else => gpa.free(child_rel),
        }
    }
}

/// Collects and deterministically sorts all `*.lean` files under `<proofs_dir>` (excluding `.lake/`).
pub fn collectAllProofLeanFiles(gpa: Allocator, io: Io, repo_root: []const u8, raw_proofs_dir: []const u8) ![][]u8 {
    const proofs_dir = normalizeDirPath(raw_proofs_dir);
    var list: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (list.items) |p| gpa.free(p);
        list.deinit(gpa);
    }
    try collectLeanFilesRecursive(gpa, io, repo_root, proofs_dir, &list);

    std.mem.sort([]u8, list.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    return list.toOwnedSlice(gpa);
}

/// Verifies a JSON receipt against files on disk under `repo_root`:
/// - Checks schema, status, zero sorry/axiom counts, and `standard_only` axiom check.
/// - Checks `lean_toolchain` matches `<proofs_dir>/lean-toolchain` on disk.
/// - Re-hashes every file in `file_hashes` with BLAKE3 and rejects any mismatch.
/// - Requires every `*.lean` file under `<proofs_dir>` (excluding `.lake/`),
///   `<proofs_dir>/lean-toolchain`, `<proofs_dir>/lakefile.toml`, and all `zig_tcb_files`
///   to be present in `file_hashes`.
pub fn verifyReceiptJson(
    gpa: Allocator,
    io: Io,
    receipt_json: []const u8,
    raw_repo_root: []const u8,
    raw_proofs_dir: []const u8,
) !void {
    const repo_root = normalizeDirPath(raw_repo_root);
    const proofs_dir = normalizeDirPath(raw_proofs_dir);

    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, receipt_json, .{});
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidReceipt,
    };

    const schema_v = root.get("schema_version") orelse return error.InvalidReceipt;
    if (schema_v != .integer or schema_v.integer != 1) return error.UnsupportedSchema;

    const tc_v = root.get("lean_toolchain") orelse return error.InvalidReceipt;
    if (tc_v != .string) return error.InvalidReceipt;

    const status_v = root.get("status") orelse return error.InvalidReceipt;
    if (status_v != .string or !std.mem.eql(u8, status_v.string, "verified")) return error.ReceiptNotVerified;

    const sorry_v = root.get("sorry_count") orelse return error.InvalidReceipt;
    if (sorry_v != .integer or sorry_v.integer != 0) return error.NonZeroSorryCount;

    const axiom_v = root.get("axiom_count") orelse return error.InvalidReceipt;
    if (axiom_v != .integer or axiom_v.integer != 0) return error.NonZeroAxiomCount;

    const ax_chk_v = root.get("axiom_check") orelse return error.InvalidReceipt;
    if (ax_chk_v != .string or !std.mem.eql(u8, ax_chk_v.string, "standard_only")) return error.InvalidAxiomCheck;

    const thm_v = root.get("theorem_count") orelse return error.InvalidReceipt;
    if (thm_v != .integer or thm_v.integer <= 0) return error.InvalidReceipt;

    const diff_v = root.get("differential_cases") orelse return error.InvalidReceipt;
    if (diff_v != .integer or diff_v.integer <= 0) return error.InvalidReceipt;

    const hashes_v = root.get("file_hashes") orelse return error.InvalidReceipt;
    const hashes_obj = switch (hashes_v) {
        .object => |o| o,
        else => return error.InvalidReceipt,
    };
    if (hashes_obj.count() == 0) return error.InvalidReceipt;

    // Verify lean_toolchain field matches `<proofs_dir>/lean-toolchain` on disk.
    const tc_disk_path = try std.fmt.allocPrint(gpa, "{s}/{s}/lean-toolchain", .{ repo_root, proofs_dir });
    defer gpa.free(tc_disk_path);
    const tc_disk_raw = Dir.cwd().readFileAlloc(io, tc_disk_path, gpa, .limited(1024)) catch return error.MissingHashedFile;
    defer gpa.free(tc_disk_raw);
    const tc_disk = std.mem.trim(u8, tc_disk_raw, " \t\r\n");
    if (!std.mem.eql(u8, tc_v.string, tc_disk)) return error.ToolchainMismatch;

    // Verify every listed file's BLAKE3 digest.
    var it = hashes_obj.iterator();
    while (it.next()) |entry| {
        const rel_path = entry.key_ptr.*;
        if (!isSafeRelativePath(rel_path)) return error.UnsafePath;
        const expected_hex = switch (entry.value_ptr.*) {
            .string => |s| s,
            else => return error.InvalidReceipt,
        };
        const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ repo_root, rel_path });
        defer gpa.free(full_path);

        const data = Dir.cwd().readFileAlloc(io, full_path, gpa, .limited(16 * 1024 * 1024)) catch return error.MissingHashedFile;
        defer gpa.free(data);

        const actual_hex = blake3Hex(data);
        if (!std.mem.eql(u8, expected_hex, &actual_hex)) {
            return error.HashMismatch;
        }
    }

    // Require every `*.lean` file recursively under `<proofs_dir>` (excluding `.lake/`).
    const lean_files = try collectAllProofLeanFiles(gpa, io, repo_root, proofs_dir);
    defer {
        for (lean_files) |f| gpa.free(f);
        gpa.free(lean_files);
    }
    for (lean_files) |rel_lean| {
        if (hashes_obj.get(rel_lean) == null) return error.UncoveredProofFile;
    }

    // Require `<proofs_dir>/lean-toolchain` and `<proofs_dir>/lakefile.toml`.
    const req_proof_meta = [_][]const u8{ "lean-toolchain", "lakefile.toml" };
    for (req_proof_meta) |mf| {
        const rel_meta = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ proofs_dir, mf });
        defer gpa.free(rel_meta);
        if (hashes_obj.get(rel_meta) == null) return error.UncoveredTcbFile;
    }

    // Require every Zig TCB file.
    for (zig_tcb_files) |zf| {
        if (hashes_obj.get(zf) == null) return error.UncoveredTcbFile;
    }
}

fn resolveLakeBin(arena: Allocator, io: Io, env_map: *const std.process.Environ.Map) []const u8 {
    if (env_map.get("HOME")) |home| {
        const candidate = std.fmt.allocPrint(arena, "{s}/.elan/bin/lake", .{home}) catch return "lake";
        if (Dir.cwd().statFile(io, candidate, .{})) |_| {
            return candidate;
        } else |_| {}
    }
    return "lake";
}

fn resolveZigBin(arena: Allocator, io: Io, repo_root: []const u8) []const u8 {
    const local = std.fmt.allocPrint(arena, "{s}/zest-out/bin/zest", .{repo_root}) catch return "zest";
    if (Dir.cwd().statFile(io, local, .{})) |_| {
        return local;
    } else |_| {}
    return "zest";
}

/// Parses `DIFF_OK cases=<N> funcs=<M>` from `diff_lean.zig` stdout.
pub fn parseDiffCases(stdout: []const u8) error{DiffParseError}!usize {
    const marker = "DIFF_OK cases=";
    const pos = std.mem.indexOf(u8, stdout, marker) orelse return error.DiffParseError;
    const rest = stdout[pos + marker.len ..];
    var end: usize = 0;
    while (end < rest.len and std.ascii.isDigit(rest[end])) : (end += 1) {}
    if (end == 0) return error.DiffParseError;
    return std.fmt.parseInt(usize, rest[0..end], 10) catch return error.DiffParseError;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    const cfg = parseArgs(args) catch |err| {
        std.log.err("invalid arguments ({s}): usage: zest_verify --proofs-dir <dir> --out <receipt.json> | --check-receipt <receipt.json> --proofs-dir <dir>", .{@errorName(err)});
        std.process.exit(1);
    };

    // Mode 2: Check an existing receipt against files on disk.
    if (cfg.check_receipt_path) |rpath| {
        const raw = try Dir.cwd().readFileAlloc(io, rpath, arena, .limited(4 * 1024 * 1024));
        verifyReceiptJson(arena, io, raw, cfg.repo_root, cfg.proofs_dir) catch |err| {
            std.log.err("RECEIPT CHECK FAILED ({s}): {s}", .{ rpath, @errorName(err) });
            std.process.exit(1);
        };
        var stdout_buf: [256]u8 = undefined;
        var stdout_w = Io.File.stdout().writer(io, &stdout_buf);
        try stdout_w.interface.print("RECEIPT_OK {s}\n", .{rpath});
        try stdout_w.interface.flush();
        return;
    }

    const receipt_out = cfg.out_path orelse {
        std.log.err("usage: zest_verify --proofs-dir <dir> --out <receipt.json> | --check-receipt <receipt.json> --proofs-dir <dir>", .{});
        std.process.exit(1);
    };

    const lake_bin = resolveLakeBin(arena, io, init.environ_map);
    const zig_bin = resolveZigBin(arena, io, cfg.repo_root);
    const full_proofs_dir = try std.fmt.allocPrint(arena, "{s}/{s}", .{ cfg.repo_root, cfg.proofs_dir });

    var child_env = try init.environ_map.clone(arena);
    if (child_env.get("LEAN_NUM_THREADS") == null) {
        try child_env.put("LEAN_NUM_THREADS", "3");
    }

    // 1. Run `lake build` in proofs_dir.
    const build_res = try std.process.run(arena, io, .{
        .argv = &.{ lake_bin, "build" },
        .cwd = .{ .path = full_proofs_dir },
        .environ_map = &child_env,
    });
    switch (build_res.term) {
        .exited => |code| if (code != 0) {
            std.log.err("lake build failed (exit {d}):\n{s}\n{s}", .{ code, build_res.stdout, build_res.stderr });
            std.process.exit(1);
        },
        else => {
            std.log.err("lake build crashed:\n{s}", .{build_res.stderr});
            std.process.exit(1);
        },
    }

    // 2. Recursively scan all `*.lean` files under `<proofs_dir>` (excluding `.lake/`).
    const lean_files = try collectAllProofLeanFiles(arena, io, cfg.repo_root, cfg.proofs_dir);
    var all_theorems: std.ArrayListUnmanaged([]const u8) = .empty;
    var total_sorry: usize = 0;
    var total_axiom: usize = 0;
    var total_forbidden: usize = 0;

    for (lean_files) |rel_path| {
        const full_path = try std.fmt.allocPrint(arena, "{s}/{s}", .{ cfg.repo_root, rel_path });
        const src = try Dir.cwd().readFileAlloc(io, full_path, arena, .limited(8 * 1024 * 1024));
        const scan = try scanLeanSource(arena, src);
        total_sorry += scan.sorry_count;
        total_axiom += scan.axiom_count;
        total_forbidden += scan.forbidden_count;
        for (scan.theorems.items) |t| try all_theorems.append(arena, t);
    }

    if (total_sorry != 0) {
        std.log.err("VERIFICATION FAILED: found {d} `sorry` occurrence(s) in {s}", .{ total_sorry, cfg.proofs_dir });
        std.process.exit(1);
    }
    if (total_axiom != 0) {
        std.log.err("VERIFICATION FAILED: found {d} custom `axiom` declaration(s) in {s}", .{ total_axiom, cfg.proofs_dir });
        std.process.exit(1);
    }
    if (total_forbidden != 0) {
        std.log.err("VERIFICATION FAILED: found {d} forbidden trust-escape construct(s) in {s}", .{ total_forbidden, cfg.proofs_dir });
        std.process.exit(1);
    }

    // 3. Run Lean `#print axioms` verification on every discovered public theorem/lemma.
    // Resolve work_dir to an absolute path so `lake env lean` (cwd = proofs_dir) finds AxiomCheck.lean.
    try Dir.cwd().createDirPath(io, cfg.work_dir);
    const abs_work_dir = try Dir.cwd().realPathFileAlloc(io, cfg.work_dir, arena);
    var ax_file = std.Io.Writer.Allocating.init(arena);
    try ax_file.writer.writeAll("import ZestProofs\n\n");
    for (all_theorems.items) |thm| {
        try ax_file.writer.print("#print axioms {s}\n", .{thm});
    }
    const ax_path = try std.fmt.allocPrint(arena, "{s}/AxiomCheck.lean", .{abs_work_dir});
    try Dir.cwd().writeFile(io, .{ .sub_path = ax_path, .data = ax_file.written() });

    const ax_res = try std.process.run(arena, io, .{
        .argv = &.{ lake_bin, "env", "lean", ax_path },
        .cwd = .{ .path = full_proofs_dir },
        .environ_map = &child_env,
    });
    switch (ax_res.term) {
        .exited => |code| if (code != 0) {
            std.log.err("Lean #print axioms check failed (exit {d}):\n{s}\n{s}", .{ code, ax_res.stdout, ax_res.stderr });
            std.process.exit(1);
        },
        else => {
            std.log.err("Lean #print axioms check crashed:\n{s}", .{ax_res.stderr});
            std.process.exit(1);
        },
    }
    validateAxiomsOutput(arena, ax_res.stdout, all_theorems.items) catch |err| {
        std.log.err("AXIOM CHECK FAILED: {s}\n{s}", .{ @errorName(err), ax_res.stdout });
        std.process.exit(1);
    };

    // 4. Run ZestSSA differential equivalence test (`evalSsaFunc` vs Lean `SsaIr.evalFunc`).
    const diff_res = try std.process.run(arena, io, .{
        .argv = &.{ zig_bin, "run", "src/zest_ssa/diff_lean.zig", "--", "--proofs-dir", cfg.proofs_dir, "--work-dir", abs_work_dir },
        .cwd = .{ .path = cfg.repo_root },
        .environ_map = &child_env,
    });
    switch (diff_res.term) {
        .exited => |code| if (code != 0) {
            std.log.err("Differential test failed (exit {d}):\n{s}\n{s}", .{ code, diff_res.stdout, diff_res.stderr });
            std.process.exit(1);
        },
        else => {
            std.log.err("Differential test crashed:\n{s}", .{diff_res.stderr});
            std.process.exit(1);
        },
    }
    const diff_cases = try parseDiffCases(diff_res.stdout);

    // 5. Read lean-toolchain and compute BLAKE3 hashes of all verified proof & TCB files.
    const tc_path = try std.fmt.allocPrint(arena, "{s}/lean-toolchain", .{full_proofs_dir});
    const tc_raw = try Dir.cwd().readFileAlloc(io, tc_path, arena, .limited(1024));
    const lean_toolchain = std.mem.trim(u8, tc_raw, " \t\r\n");

    var hash_paths: std.ArrayListUnmanaged([]const u8) = .empty;
    for (lean_files) |lf| try hash_paths.append(arena, lf);
    try hash_paths.append(arena, try std.fmt.allocPrint(arena, "{s}/lean-toolchain", .{cfg.proofs_dir}));
    try hash_paths.append(arena, try std.fmt.allocPrint(arena, "{s}/lakefile.toml", .{cfg.proofs_dir}));
    for (zig_tcb_files) |zf| try hash_paths.append(arena, zf);

    std.mem.sort([]const u8, hash_paths.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    var file_hashes = try arena.alloc(FileHashEntry, hash_paths.items.len);
    for (hash_paths.items, 0..) |rel_p, idx| {
        const full_p = try std.fmt.allocPrint(arena, "{s}/{s}", .{ cfg.repo_root, rel_p });
        const data = try Dir.cwd().readFileAlloc(io, full_p, arena, .limited(16 * 1024 * 1024));
        file_hashes[idx] = .{
            .path = rel_p,
            .blake3 = blake3Hex(data),
        };
    }

    const receipt: Receipt = .{
        .schema_version = 1,
        .lean_toolchain = lean_toolchain,
        .status = "verified",
        .theorem_count = all_theorems.items.len,
        .sorry_count = 0,
        .axiom_count = 0,
        .axiom_check = "standard_only",
        .differential_cases = diff_cases,
        .file_hashes = file_hashes,
    };

    const json = try formatReceiptJson(arena, receipt);
    try Dir.cwd().writeFile(io, .{ .sub_path = receipt_out, .data = json });

    var stdout_buf: [256]u8 = undefined;
    var stdout_w = Io.File.stdout().writer(io, &stdout_buf);
    try stdout_w.interface.print("VERIFIED theorems={d} diff_cases={d} files={d} receipt={s}\n", .{
        all_theorems.items.len,
        diff_cases,
        file_hashes.len,
        receipt_out,
    });
    try stdout_w.interface.flush();
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "zest_verify: scanLeanSource handles char literals like '\"', nested namespaces, bare end, and forbidden escapes" {
    const gpa = testing.allocator;

    // 1. Char literal '"' must NOT toggle in_string and hide a real `sorry`!
    const char_lit_sorry =
        \\def quote : Char := '"'
        \\theorem hidden : False := by sorry
    ;
    var scan1 = try scanLeanSource(gpa, char_lit_sorry);
    defer scan1.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), scan1.sorry_count);

    // 2. Prime-suffixed identifiers (env', fuel') + dotted namespace + bare end + lemma.
    const clean_src =
        \\/-! Doc comment: sorry axiom opaque unsafe -/
        \\namespace ZestProofs.Demo
        \\def f (env' : Nat) : Nat := env'
        \\theorem pub_one : True := trivial
        \\lemma pub_two : True := trivial
        \\end
        \\theorem top_level : True := trivial
    ;
    var scan2 = try scanLeanSource(gpa, clean_src);
    defer scan2.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), scan2.sorry_count);
    try testing.expectEqual(@as(usize, 0), scan2.axiom_count);
    try testing.expectEqual(@as(usize, 0), scan2.forbidden_count);
    try testing.expectEqual(@as(usize, 3), scan2.theorems.items.len);
    try testing.expectEqualStrings("ZestProofs.Demo.pub_one", scan2.theorems.items[0]);
    try testing.expectEqualStrings("ZestProofs.Demo.pub_two", scan2.theorems.items[1]);
    try testing.expectEqualStrings("ZestProofs.top_level", scan2.theorems.items[2]);

    // 3. Forbidden trust escapes caught everywhere (opaque, unsafe, implemented_by, extern, native_decide, guillemets).
    for ([_][]const u8{
        "opaque bad : Nat",
        "unsafe def bad : Nat := 0",
        "@[implemented_by foo] def bad : Nat := 0",
        "@[extern \"c_fn\"] def bad : Nat := 0",
        "theorem bad : True := by native_decide",
        "theorem «bad» : True := trivial",
    }) |snippet| {
        var s = try scanLeanSource(gpa, snippet);
        defer s.deinit(gpa);
        try testing.expect(s.forbidden_count > 0);
    }
}

test "zest_verify: validateAxiomsOutput anchors strictly to expected theorem names" {
    const gpa = testing.allocator;
    const expected = [_][]const u8{
        "ZestProofs.A.t1",
        "ZestProofs.A.t2",
        "ZestProofs.A.long_theorem_name",
    };
    const ok_out =
        \\'ZestProofs.A.t1' does not depend on any axioms
        \\'ZestProofs.A.t2' depends on axioms: [propext, Classical.choice, Quot.sound]
        \\'ZestProofs.A.long_theorem_name' depends on axioms: [propext,
        \\ Classical.choice,
        \\ Quot.sound]
        \\
    ;
    try validateAxiomsOutput(gpa, ok_out, &expected);

    // Spoofed/missing theorem name rejected even if count matches.
    const spoofed =
        \\'ZestProofs.A.t1' does not depend on any axioms
        \\'ZestProofs.A.WRONG' does not depend on any axioms
        \\'ZestProofs.A.long_theorem_name' does not depend on any axioms
        \\
    ;
    try testing.expectError(error.AxiomCheckIncomplete, validateAxiomsOutput(gpa, spoofed, &expected));

    const bad_sorry = "'ZestProofs.A.t1' depends on axioms: [propext, sorryAx]\n";
    try testing.expectError(error.DisallowedAxiom, validateAxiomsOutput(gpa, bad_sorry, &.{"ZestProofs.A.t1"}));

    const bad_reduce = "'ZestProofs.A.t1' depends on axioms: [propext,\n Lean.ofReduceBool]\n";
    try testing.expectError(error.DisallowedAxiom, validateAxiomsOutput(gpa, bad_reduce, &.{"ZestProofs.A.t1"}));
}

test "zest_verify: CLI parsing, path hardening, full TCB coverage, toolchain check, and single-byte tamper detection" {
    const gpa = testing.allocator;
    const io = testing.io;

    // 1. CLI arg validation & trailing-slash normalization.
    try testing.expectError(error.UnknownFlag, parseArgs(&.{ "zest_verify", "--bogus" }));
    try testing.expectError(error.MissingFlagValue, parseArgs(&.{ "zest_verify", "--proofs-dir" }));
    const parsed_cli = try parseArgs(&.{ "zest_verify", "--proofs-dir", "proofs/lean4/", "--out", "r.json" });
    try testing.expectEqualStrings("proofs/lean4", parsed_cli.proofs_dir);

    // 2. Path safety hardening.
    try testing.expect(isSafeRelativePath("proofs/lean4/ZestProofs/SsaIr.lean"));
    try testing.expect(!isSafeRelativePath("/etc/passwd"));
    try testing.expect(!isSafeRelativePath("../secret"));
    try testing.expect(!isSafeRelativePath("a/./b"));
    try testing.expect(!isSafeRelativePath("a//b"));
    try testing.expect(!isSafeRelativePath("a\\b"));

    // 3. Synthetic repo exercising full recursive `.lean` + TCB coverage + tamper + stripped receipt.
    const tmp_root = "/home/phil/scratch/zest-work/zest-verify-ut2";
    const proofs_sub = "proofs/lean4";
    try Dir.cwd().createDirPath(io, tmp_root ++ "/" ++ proofs_sub ++ "/ZestProofs/Sub");
    try Dir.cwd().createDirPath(io, tmp_root ++ "/src/zest_ssa");
    try Dir.cwd().createDirPath(io, tmp_root ++ "/tools");

    const files_to_create = [_]struct { rel: []const u8, data: []const u8 }{
        .{ .rel = proofs_sub ++ "/ZestProofs.lean", .data = "import ZestProofs.Sub.Sample\n" },
        .{ .rel = proofs_sub ++ "/ZestProofs/Sub/Sample.lean", .data = "theorem t : True := trivial\n" },
        .{ .rel = proofs_sub ++ "/lean-toolchain", .data = "leanprover/lean4:v4.37.0\n" },
        .{ .rel = proofs_sub ++ "/lakefile.toml", .data = "name = \"test\"\n" },
        .{ .rel = "src/zest_ssa/ir.zig", .data = "// ir\n" },
        .{ .rel = "src/zest_ssa/eval.zig", .data = "// eval\n" },
        .{ .rel = "src/zest_ssa/export_lean.zig", .data = "// export\n" },
        .{ .rel = "src/zest_ssa/diff_lean.zig", .data = "// diff\n" },
        .{ .rel = "tools/zest2lean.zig", .data = "// zest2lean\n" },
        .{ .rel = "tools/zest_verify.zig", .data = "// zest_verify\n" },
    };

    var entries: [files_to_create.len]FileHashEntry = undefined;
    for (files_to_create, 0..) |fc, idx| {
        const full = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ tmp_root, fc.rel });
        defer gpa.free(full);
        try Dir.cwd().writeFile(io, .{ .sub_path = full, .data = fc.data });
        entries[idx] = .{ .path = fc.rel, .blake3 = blake3Hex(fc.data) };
    }

    const receipt = Receipt{
        .schema_version = 1,
        .lean_toolchain = "leanprover/lean4:v4.37.0",
        .status = "verified",
        .theorem_count = 1,
        .sorry_count = 0,
        .axiom_count = 0,
        .axiom_check = "standard_only",
        .differential_cases = 10,
        .file_hashes = &entries,
    };
    const json = try formatReceiptJson(gpa, receipt);
    defer gpa.free(json);

    // Passes with trailing slash on proofs_dir!
    try verifyReceiptJson(gpa, io, json, tmp_root, proofs_sub ++ "/");

    // Stripped receipt missing `tools/zest_verify.zig` fails with UncoveredTcbFile.
    const stripped_receipt = Receipt{
        .schema_version = 1,
        .lean_toolchain = "leanprover/lean4:v4.37.0",
        .status = "verified",
        .theorem_count = 1,
        .sorry_count = 0,
        .axiom_count = 0,
        .axiom_check = "standard_only",
        .differential_cases = 10,
        .file_hashes = entries[0 .. entries.len - 1],
    };
    const stripped_json = try formatReceiptJson(gpa, stripped_receipt);
    defer gpa.free(stripped_json);
    try testing.expectError(error.UncoveredTcbFile, verifyReceiptJson(gpa, io, stripped_json, tmp_root, proofs_sub));

    // Single-byte tamper in nested `Sub/Sample.lean` fails with HashMismatch.
    const sub_sample = tmp_root ++ "/" ++ proofs_sub ++ "/ZestProofs/Sub/Sample.lean";
    try Dir.cwd().writeFile(io, .{ .sub_path = sub_sample, .data = "theorem t : True := trivial!\n" });
    try testing.expectError(error.HashMismatch, verifyReceiptJson(gpa, io, json, tmp_root, proofs_sub));
    try Dir.cwd().writeFile(io, .{ .sub_path = sub_sample, .data = "theorem t : True := trivial\n" });
}
