#!/bin/sh
# Zest toolchain installer for Linux (x86_64) and macOS (aarch64).
#
# Usage:
#   curl -fsSL https://zestlang.org/install.sh | sh
#   curl -fsSL https://zestlang.org/install.sh | sh -s -- --version 0.2.0 --dir "$HOME/.zest"
#
# Flags:
#   --version <ver>     Zest version to install (default: 0.2.0)
#   --dir <path>        Installation directory (default: $HOME/.zest)
#   --no-modify-path    Do not edit shell profile files
#   -h, --help          Show this help message and exit
#
# Environment variables:
#   ZEST_VERSION            Overrides default version (0.2.0)
#   ZEST_INSTALL_DIR        Overrides default install directory ($HOME/.zest)
#   ZEST_NO_MODIFY_PATH=1   Skips shell profile PATH updates
#   ZEST_RELEASE_BASE_URL   Overrides release download base URL

set -eu

DEFAULT_ZEST_VERSION="0.2.0"
DEFAULT_RELEASE_BASE_URL="https://github.com/phildrip/zest/releases/download"

CLEANUP_TMP=""
CLEANUP_STAGE=""

cleanup() {
  if [ -n "${CLEANUP_STAGE:-}" ] && [ -d "$CLEANUP_STAGE" ]; then
    rm -rf "$CLEANUP_STAGE"
  fi
  if [ -n "${CLEANUP_TMP:-}" ] && [ -d "$CLEANUP_TMP" ]; then
    rm -rf "$CLEANUP_TMP"
  fi
}

print_usage() {
  cat <<'EOF'
Zest toolchain installer

Usage:
  install.sh [options]

Options:
  --version <ver>     Zest version to install (default: 0.2.0)
  --dir <path>        Installation directory (default: $HOME/.zest)
  --no-modify-path    Do not modify shell profile files
  -h, --help          Show this help message and exit

Environment variables:
  ZEST_VERSION            Overrides default version
  ZEST_INSTALL_DIR        Overrides default install directory
  ZEST_NO_MODIFY_PATH=1   Skips shell profile PATH updates
  ZEST_RELEASE_BASE_URL   Overrides release download base URL
EOF
}

die() {
  printf 'error: %s\n' "$1" >&2
  exit 1
}

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    die "required command '$1' was not found in PATH"
  fi
}

normalize_version() {
  ver="$1"
  case "$ver" in
    zest-*) ver="${ver#zest-}" ;;
    v*) ver="${ver#v}" ;;
  esac
  case "$ver" in
    ""|*[!0-9A-Za-z._+-]*|*..*|/*|.*)
      die "invalid Zest version '$1': expected semver characters [0-9A-Za-z._+-]"
      ;;
  esac
  printf '%s' "$ver"
}

normalize_install_dir() {
  dir="$1"
  nl=$(printf '\n_')
  nl=${nl%_}
  cr=$(printf '\r')

  case "$dir" in
    ""|*"$nl"*|*"$cr"*)
      die "invalid install directory: cannot be empty or contain newline/CR characters"
      ;;
  esac

  # Reject whitespace-only paths
  trimmed=$(printf '%s' "$dir" | tr -d '[:space:]')
  if [ -z "$trimmed" ]; then
    die "invalid install directory: cannot be whitespace-only"
  fi

  while [ "$dir" != "/" ] && [ "${dir%/}" != "$dir" ]; do
    dir="${dir%/}"
  done

  if [ -z "$dir" ] || [ "$dir" = "/" ] || [ "$dir" = "." ] || [ "$dir" = ".." ]; then
    die "invalid install directory '${1:-}': cannot be empty, '/', '.', or '..'"
  fi

  parent_dir=$(dirname "$dir")
  base=$(basename "$dir")
  if [ -z "$base" ] || [ "$base" = "/" ] || [ "$base" = "." ] || [ "$base" = ".." ]; then
    die "invalid install directory '${1:-}'"
  fi

  mkdir -p "$parent_dir"
  abs_parent=$(cd "$parent_dir" && pwd -P)
  if [ "$abs_parent" = "/" ]; then
    dir="/${base}"
  else
    dir="${abs_parent}/${base}"
  fi

  if [ "$dir" = "/" ]; then
    die "invalid install directory: cannot be '/'"
  fi

  if [ -n "${HOME:-}" ] && [ -d "$HOME" ]; then
    abs_home=$(cd "$HOME" && pwd -P)
    if [ "$dir" = "$abs_home" ]; then
      die "invalid install directory '$dir': cannot be HOME directory"
    fi
  fi

  printf '%s' "$dir"
}

detect_target() {
  os=$(uname -s 2>/dev/null || printf 'unknown')
  arch=$(uname -m 2>/dev/null || printf 'unknown')

  case "$os:$arch" in
    Linux:x86_64|Linux:amd64)
      printf 'x86_64-linux'
      ;;
    Darwin:arm64|Darwin:aarch64)
      printf 'aarch64-macos'
      ;;
    *)
      die "unsupported platform '${os}/${arch}'. Supported prebuilt targets: x86_64-linux, aarch64-macos, and x86_64-windows (via install.ps1)."
      ;;
  esac
}

download_file() {
  url="$1"
  out="$2"
  case "$url" in
    https://*)
      curl -fsSL --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 "$url" -o "$out"
      ;;
    http://*)
      curl -fsSL --retry 3 --retry-delay 2 "$url" -o "$out"
      ;;
    *)
      die "unsupported release URL scheme: '$url'"
      ;;
  esac
}

compute_sha256() {
  file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print tolower($1)}'
  else
    die "neither 'sha256sum' nor 'shasum' was found in PATH"
  fi
}

extract_expected_sha256() {
  sums_file="$1"
  archive_name="$2"
  awk -v target="$archive_name" '
    {
      gsub(/\r$/, "")
      if (NF >= 2) {
        name = $2
        sub(/^\*/, "", name)
        if (name == target) {
          print tolower($1)
          exit
        }
      }
    }
  ' "$sums_file"
}

verify_sha256() {
  sums_file="$1"
  archive_path="$2"
  archive_name="$3"

  expected=$(extract_expected_sha256 "$sums_file" "$archive_name")
  if [ -z "$expected" ]; then
    die "no checksum entry found for '$archive_name' in $sums_file"
  fi
  if [ "${#expected}" -ne 64 ]; then
    die "malformed SHA-256 checksum for '$archive_name' in $sums_file"
  fi
  case "$expected" in
    *[!0-9a-f]*)
      die "malformed SHA-256 checksum for '$archive_name' in $sums_file"
      ;;
  esac

  actual=$(compute_sha256 "$archive_path")
  if [ "$actual" != "$expected" ]; then
    die "SHA-256 checksum mismatch for $archive_name (expected $expected, got $actual)"
  fi
}

quote_posix() {
  q_in="$1"
  q_out=""
  while :; do
    case "$q_in" in
      *"'"*)
        q_out="${q_out}${q_in%%"'"*}'\\''"
        q_in="${q_in#*"'"}"
        ;;
      *)
        q_out="${q_out}${q_in}"
        break
        ;;
    esac
  done
  printf "'%s'" "$q_out"
}

quote_fish() {
  q_in="$1"
  q_tmp=""
  while :; do
    case "$q_in" in
      *"\\"*)
        q_tmp="${q_tmp}${q_in%%"\\"*}"\\\\
        q_in="${q_in#*"\\"}"
        ;;
      *)
        q_tmp="${q_tmp}${q_in}"
        break
        ;;
    esac
  done
  q_out=""
  while :; do
    case "$q_tmp" in
      *"'"*)
        q_out="${q_out}${q_tmp%%"'"*}"\\"'"
        q_tmp="${q_tmp#*"'"}"
        ;;
      *)
        q_out="${q_out}${q_tmp}"
        break
        ;;
    esac
  done
  printf "'%s'" "$q_out"
}

append_line_if_missing() {
  rc_file="$1"
  line="$2"

  rc_dir=$(dirname "$rc_file")
  if [ ! -d "$rc_dir" ]; then
    mkdir -p "$rc_dir"
  fi
  if [ -f "$rc_file" ] && grep -Fqx -- "$line" "$rc_file" 2>/dev/null; then
    return 1
  fi
  if [ -s "$rc_file" ] && [ -n "$(tail -c 1 "$rc_file" 2>/dev/null || true)" ]; then
    printf '\n' >> "$rc_file"
  fi
  printf '\n# Added by Zest installer\n%s\n' "$line" >> "$rc_file"
  return 0
}

configure_path() {
  bin_dir="$1"
  no_modify="$2"

  quoted_posix=$(quote_posix "$bin_dir")
  quoted_fish=$(quote_fish "$bin_dir")
  posix_line="export PATH=${quoted_posix}:\"\$PATH\""
  fish_line="fish_add_path ${quoted_fish}"

  case ":${PATH:-}:" in
    *":${bin_dir}:"*)
      return 0
      ;;
  esac

  if [ "$no_modify" = "1" ]; then
    printf '\nAdd Zest to your PATH for this session:\n  %s\n' "$posix_line"
    return 0
  fi

  updated_any=0
  reload_cmd="$posix_line"

  if [ -n "${HOME:-}" ]; then
    case "${SHELL:-}" in
      */fish) is_fish=1 ;;
      *) is_fish=0 ;;
    esac
    if [ "$is_fish" = "1" ] || [ -f "$HOME/.config/fish/config.fish" ]; then
      fish_rc="$HOME/.config/fish/config.fish"
      if append_line_if_missing "$fish_rc" "$fish_line"; then
        printf 'Updated %s\n' "$fish_rc"
      fi
      updated_any=1
      if [ "$is_fish" = "1" ]; then
        reload_cmd="$fish_line"
      fi
    fi

    case "${SHELL:-}" in
      */zsh) is_zsh=1 ;;
      *) is_zsh=0 ;;
    esac
    if [ "$is_zsh" = "1" ] || [ -f "$HOME/.zshrc" ]; then
      zsh_rc="$HOME/.zshrc"
      if append_line_if_missing "$zsh_rc" "$posix_line"; then
        printf 'Updated %s\n' "$zsh_rc"
      fi
      updated_any=1
    fi

    case "${SHELL:-}" in
      */bash) is_bash=1 ;;
      *) is_bash=0 ;;
    esac
    if [ "$is_bash" = "1" ] || [ -f "$HOME/.bashrc" ]; then
      bash_rc="$HOME/.bashrc"
      if append_line_if_missing "$bash_rc" "$posix_line"; then
        printf 'Updated %s\n' "$bash_rc"
      fi
      updated_any=1
    fi

    if [ "$updated_any" = "0" ]; then
      profile_rc="$HOME/.profile"
      if append_line_if_missing "$profile_rc" "$posix_line"; then
        printf 'Updated %s\n' "$profile_rc"
      fi
    fi
  fi

  printf '\nTo use zest in your current shell, run:\n  %s\n' "$reload_cmd"
}

main() {
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  version="${ZEST_VERSION:-$DEFAULT_ZEST_VERSION}"
  if [ -n "${ZEST_INSTALL_DIR:-}" ]; then
    install_dir="$ZEST_INSTALL_DIR"
  elif [ -n "${HOME:-}" ]; then
    install_dir="${HOME}/.zest"
  else
    install_dir=""
  fi
  no_modify_path="${ZEST_NO_MODIFY_PATH:-0}"
  release_base_url="${ZEST_RELEASE_BASE_URL:-$DEFAULT_RELEASE_BASE_URL}"

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --version)
        shift
        [ "$#" -gt 0 ] || die "--version requires an argument"
        version="$1"
        ;;
      --version=*)
        version="${1#--version=}"
        ;;
      --dir)
        shift
        [ "$#" -gt 0 ] || die "--dir requires an argument"
        install_dir="$1"
        ;;
      --dir=*)
        install_dir="${1#--dir=}"
        ;;
      --no-modify-path)
        no_modify_path="1"
        ;;
      -h|--help)
        print_usage
        exit 0
        ;;
      *)
        die "unknown option '$1' (run with --help for usage)"
        ;;
    esac
    shift
  done

  if [ -z "$install_dir" ]; then
    die "cannot determine install directory: set --dir, ZEST_INSTALL_DIR, or HOME"
  fi

  version=$(normalize_version "$version")
  install_dir=$(normalize_install_dir "$install_dir")
  while [ "${release_base_url%/}" != "$release_base_url" ]; do
    release_base_url="${release_base_url%/}"
  done

  need_cmd curl
  need_cmd tar
  if ! command -v sha256sum >/dev/null 2>&1 && ! command -v shasum >/dev/null 2>&1; then
    die "required command 'sha256sum' or 'shasum' was not found in PATH"
  fi

  target=$(detect_target)
  archive_name="zest-${version}-${target}.tar.xz"
  sums_name="SHA256SUMS-${target}.txt"
  release_url="${release_base_url}/zest-${version}"

  CLEANUP_TMP=$(mktemp -d)
  archive_path="${CLEANUP_TMP}/${archive_name}"
  sums_path="${CLEANUP_TMP}/${sums_name}"

  printf 'Downloading Zest %s (%s)...\n' "$version" "$target"
  download_file "${release_url}/${archive_name}" "$archive_path"
  download_file "${release_url}/${sums_name}" "$sums_path"

  printf 'Verifying SHA-256 checksum...\n'
  verify_sha256 "$sums_path" "$archive_path" "$archive_name"

  parent_dir=$(dirname "$install_dir")
  mkdir -p "$parent_dir"
  CLEANUP_STAGE=$(mktemp -d "${parent_dir}/.zest-stage.XXXXXX")

  tar -xJf "$archive_path" -C "$CLEANUP_STAGE" --strip-components=1
  if [ ! -x "${CLEANUP_STAGE}/bin/zest" ]; then
    die "extracted archive is missing executable bin/zest"
  fi

  backup_dir=""
  if [ -e "$install_dir" ] || [ -L "$install_dir" ]; then
    backup_dir=$(mktemp -d "${parent_dir}/.zest-backup.XXXXXX")
    rmdir "$backup_dir"
    mv "$install_dir" "$backup_dir"
  fi

  if mv "$CLEANUP_STAGE" "$install_dir"; then
    CLEANUP_STAGE=""
    if [ -n "$backup_dir" ] && { [ -e "$backup_dir" ] || [ -L "$backup_dir" ]; }; then
      rm -rf "$backup_dir"
    fi
  else
    if [ -n "$backup_dir" ] && { [ -e "$backup_dir" ] || [ -L "$backup_dir" ]; } && [ ! -e "$install_dir" ] && [ ! -L "$install_dir" ]; then
      mv "$backup_dir" "$install_dir" || true
    fi
    die "failed to install into $install_dir"
  fi

  installed_ver=$("${install_dir}/bin/zest" version)
  printf 'Installed %s to %s\n' "$installed_ver" "$install_dir"

  configure_path "${install_dir}/bin" "$no_modify_path"
}

main "$@"
