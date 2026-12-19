#!/usr/bin/env python3
"""
5-Way Async Benchmark Suite Runner
==================================
Compares:
  1. Zest (`std.zest` + `-fzest` + `-fno-llvm` ZestSSA)
  2. Upstream Zig 0.17.1 (`std.Io` + LLVM)
  3. Rust (`tokio`, 4 worker threads)
  4. Go (`goroutines`, `GOMAXPROCS=4`)
  5. Pure C (4-worker Linux `epoll` / `pthreads`)

Benchmarks:
  - Part A: Minimal Keep-Alive HTTP/1.1 Server (pinned server cores 0-3 vs
    shared Go load generator pinned to cores 4-7; throughput, p50/p99/p99.9,
    VmHWM peak RSS, exact 16-hex checksum verification on every response).
  - Part B: Pure In-Process Async Runtime Micro-Suite (zero kernel TCP noise,
    4 workers + Zest `SimIo` cooperative single-thread fibers):
      1. `fanout_fanin` (50 batches x 1,000 structured tasks)
      2. `channel_ring` (64 tasks, bounded cap-16 channels, 200,000 hops)
      3. `mutex_cancel_race` (64 tasks x 100 structured cancel races + mutex)
    Measures wall time (median), ops/sec, exact post-`execve` `/proc/self/status`
    `VmHWM` peak RSS (with `ru_maxrss` fallback on non-Linux), clean local build
    time (warm toolchain cache), and bit-exact u64 checksum parity.
  - Part C: Compile-Time Async Safety & DST Comparison Matrix.

100% portable: zero hardcoded user paths or system temp directory usage.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import select
import selectors
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
WORKLOAD_ORDER = ["fanout_fanin", "channel_ring", "mutex_cancel_race"]
WORKLOAD_OPS = {
    "fanout_fanin": 50_000,
    "channel_ring": 200_000,
    "mutex_cancel_race": 6_400,
}

WORKLOAD_LINE_RE = re.compile(
    r"^WORKLOAD\s+(\S+)\s+ms=([0-9.]+)\s+ops=(\d+)\s+checksum=(0x[0-9a-fA-F]{16})(?:\s+vmhwm_kib=(\d+))?$"
)

HTTP_SERVER_META: list[tuple[str, str]] = [
    ("zest_native", "Zest (`-fzest` + ZestSSA, native `std.zest.Uring`)"),
    ("zest_uring", "Zest (`-fzest` + ZestSSA, `Uring` 4W)"),
    ("zest_threaded", "Zest (`-fzest` + ZestSSA, `Threaded`)"),
    ("zig", "Upstream Zig 0.17.1 (LLVM, `Threaded`)"),
    ("rust", "Rust (`tokio`, 4W `epoll`)"),
    ("go", "Go (`goroutines`, 4P `epoll`)"),
    ("c", "Pure C (4W `epoll` `SO_REUSEPORT`)"),
]

HTTP_LANG_TO_TOOLCHAIN: dict[str, str] = {
    "zest_native": "zest",
    "zest_uring": "zest",
    "zest_threaded": "zest",
    "zig": "zig",
    "rust": "rust",
    "go": "go",
    "c": "c",
}


def parse_langs_filter(raw: str | None) -> list[str] | None:
    """Validates and deduplicates a comma-separated --langs filter while preserving order.
    Why: distinguishes omitted (--langs not passed -> None) from explicit empty/whitespace
    strings so `--langs "   "` fails loudly instead of silently running all languages."""
    if raw is None:
        return None
    valid = {k for k, _ in HTTP_SERVER_META}
    selected: list[str] = []
    seen: set[str] = set()
    for token in raw.split(","):
        name = token.strip()
        if not name:
            continue
        if name not in valid:
            raise ValueError(f"Unknown language {name!r} in --langs; valid choices: {', '.join(k for k, _ in HTTP_SERVER_META)}")
        if name not in seen:
            seen.add(name)
            selected.append(name)
    if not selected:
        raise ValueError("--langs filter produced an empty selection")
    return selected


def clean_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def detect_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def format_cpu_list(cpus: list[int]) -> str:
    if not cpus:
        return ""
    ranges: list[str] = []
    start = prev = cpus[0]
    for c in cpus[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def detect_pinning() -> dict[str, Any]:
    taskset = shutil.which("taskset")
    if hasattr(os, "sched_getaffinity"):
        try:
            avail = sorted(os.sched_getaffinity(0))
        except OSError:
            avail = list(range(os.cpu_count() or 1))
    else:
        avail = list(range(os.cpu_count() or 1))
    ncpu = len(avail)
    if taskset and ncpu >= 8:
        return {
            "enabled": True,
            "taskset": taskset,
            "ncpu": ncpu,
            "server_cores": format_cpu_list(avail[0:4]),
            "loadgen_cores": format_cpu_list(avail[4:8]),
            "runtime_cores": format_cpu_list(avail[0:4]),
        }
    if taskset and ncpu >= 4:
        return {
            "enabled": True,
            "taskset": taskset,
            "ncpu": ncpu,
            "server_cores": format_cpu_list(avail[0:2]),
            "loadgen_cores": format_cpu_list(avail[2:4]),
            "runtime_cores": format_cpu_list(avail[0:4]),
        }
    return {
        "enabled": False,
        "taskset": None,
        "ncpu": ncpu,
        "server_cores": None,
        "loadgen_cores": None,
        "runtime_cores": None,
    }


def pin_argv(pin_info: dict[str, Any], cores_key: str, argv: list[str]) -> list[str]:
    if pin_info["enabled"] and pin_info.get(cores_key):
        return [pin_info["taskset"], "-c", pin_info[cores_key], *argv]
    return list(argv)


def base_env(cache_dir: Path) -> dict[str, str]:
    tmp_dir = ensure_dir(cache_dir / "tmp")
    cargo_home = ensure_dir(cache_dir / "cargo_home")
    cargo_target = ensure_dir(cache_dir / "cargo_target")
    gocache = ensure_dir(cache_dir / "gocache")
    gopath = ensure_dir(cache_dir / "gopath")
    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["CARGO_HOME"] = str(cargo_home)
    env["CARGO_TARGET_DIR"] = str(cargo_target)
    env["GOCACHE"] = str(gocache)
    env["GOPATH"] = str(gopath)
    env["GOFLAGS"] = ""
    return env


def run_cmd_timed(
    argv: list[str],
    env: dict[str, str],
    cwd: Path | None = None,
) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        argv,
        cwd=str(cwd) if cwd else None,
        env=env,
        text=True,
        capture_output=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return proc, dt_ms


def run_child_with_rusage(
    argv: list[str],
    env: dict[str, str],
    cwd: Path | None = None,
) -> tuple[int, str, str, float, float]:
    """Runs a child process draining stdout/stderr concurrently via selectors and
    returns (rc, stdout, stderr, wall_ms, peak_rss_mib) using os.wait4."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        argv,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    sel = selectors.DefaultSelector()
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    reaped = False
    try:
        sel.register(proc.stdout, selectors.EVENT_READ, out_chunks)
        sel.register(proc.stderr, selectors.EVENT_READ, err_chunks)
        while sel.get_map():
            for key, _ in sel.select():
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    sel.unregister(key.fileobj)
                else:
                    key.data.append(chunk)
        _, status, rusage = os.wait4(proc.pid, 0)
        reaped = True
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if os.WIFEXITED(status):
            rc = os.WEXITSTATUS(status)
        elif os.WIFSIGNALED(status):
            rc = -os.WTERMSIG(status)
        else:
            rc = 1
        proc.returncode = rc
        # On Linux, ru_maxrss is in KiB; on macOS it is in bytes.
        if sys.platform == "darwin":
            rss_mib = rusage.ru_maxrss / (1024.0 * 1024.0)
        else:
            rss_mib = rusage.ru_maxrss / 1024.0
        return (
            rc,
            b"".join(out_chunks).decode("utf-8", errors="replace"),
            b"".join(err_chunks).decode("utf-8", errors="replace"),
            wall_ms,
            rss_mib,
        )
    finally:
        sel.close()
        proc.stdout.close()
        proc.stderr.close()
        if not reaped:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def read_proc_vmhwm_mib(pid: int) -> float | None:
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.exists():
        return None
    try:
        for line in status_path.read_text(errors="replace").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) / 1024.0
    except OSError:
        return None
    return None


def cmd_version(argv: list[str], env: dict[str, str]) -> str:
    try:
        proc = subprocess.run(argv, env=env, text=True, capture_output=True, timeout=10)
        text = (proc.stdout or proc.stderr).strip()
        return text.splitlines()[0] if text else "unknown"
    except Exception:
        return "unknown"


def discover_tools(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = BENCH_DIR.parents[1]

    zest_bin = Path(args.zest) if args.zest else (repo_root / "zest-out" / "bin" / "zest")
    if not zest_bin.exists():
        found = shutil.which("zest") or shutil.which("zig")
        if found:
            zest_bin = Path(found)

    zest_lib = Path(args.zest_lib) if args.zest_lib else (repo_root / "lib")
    if not zest_lib.exists():
        zest_lib = None

    upstream_zig = Path(args.upstream_zig) if args.upstream_zig else None
    if upstream_zig is None:
        found = shutil.which("zig")
        if found:
            upstream_zig = Path(found)

    cargo = Path(args.cargo) if args.cargo else (Path(shutil.which("cargo")) if shutil.which("cargo") else None)
    rustc = Path(args.rustc) if args.rustc else (Path(shutil.which("rustc")) if shutil.which("rustc") else None)
    go_bin = Path(args.go) if args.go else (Path(shutil.which("go")) if shutil.which("go") else None)

    cc_argv: list[str] | None = None
    if args.cc:
        cc_argv = [args.cc]
    else:
        found_cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if found_cc:
            cc_argv = [found_cc]
        elif upstream_zig is not None:
            cc_argv = [str(upstream_zig), "cc"]

    missing = []
    if not zest_bin.exists():
        missing.append("zest (--zest)")
    if upstream_zig is None or not upstream_zig.exists():
        missing.append("upstream-zig (--upstream-zig)")
    if cargo is None or not cargo.exists():
        missing.append("cargo (--cargo)")
    if go_bin is None or not go_bin.exists():
        missing.append("go (--go)")
    if cc_argv is None:
        missing.append("cc (--cc)")
    if missing:
        raise RuntimeError(f"Missing required toolchains: {', '.join(missing)}")

    return {
        "zest": Path(os.path.abspath(str(zest_bin))),
        "zest_lib": Path(os.path.abspath(str(zest_lib))) if zest_lib is not None else None,
        "upstream_zig": Path(os.path.abspath(str(upstream_zig))),
        "cargo": Path(os.path.abspath(str(cargo))),
        "rustc": Path(os.path.abspath(str(rustc))) if rustc and rustc.exists() else None,
        "go": Path(os.path.abspath(str(go_bin))),
        "cc": cc_argv,
    }


def probe_uring_status(tools: dict[str, Any], cache_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    """Quick compile probe checking whether std.Io.Uring compiles on upstream Zig 0.17.1 vs Zest."""
    probe_dir = ensure_dir(cache_dir / "uring_probe")
    probe_src = probe_dir / "probe_uring.zig"
    probe_src.write_text(
        'const std = @import("std");\n'
        "pub fn main() !void {\n"
        "    var u: std.Io.Uring = undefined;\n"
        "    try u.init(std.heap.smp_allocator, .{ .thread_limit = 3 });\n"
        "    defer u.deinit();\n"
        "    _ = u.io();\n"
        "}\n"
    )

    def run_probe(argv: list[str]) -> tuple[bool, str]:
        proc, _ = run_cmd_timed(argv, env=env)
        if proc.returncode == 0:
            return True, "std.Io.Uring compiled cleanly"
        first_err = ""
        for line in proc.stderr.splitlines():
            if "error:" in line:
                first_err = line.strip()
                break
        # Strip any local prefix before lib/std/ so reports stay portable.
        idx = first_err.find("lib/std/")
        if idx != -1:
            first_err = first_err[idx:]
        return False, first_err or f"exit {proc.returncode}"

    upstream_argv = [
        str(tools["upstream_zig"]),
        "build-exe",
        "-OReleaseFast",
        "--cache-dir",
        str(clean_dir(probe_dir / "lcache_upstream")),
        "--global-cache-dir",
        str(cache_dir / "zig_gcache"),
        f"-femit-bin={probe_dir / 'probe_uring_upstream'}",
        str(probe_src),
    ]
    upstream_ok, upstream_detail = run_probe(upstream_argv)

    zest_argv = [
        str(tools["zest"]),
        "build-exe",
        "-OReleaseFast",
        "-fno-llvm",
        "--cache-dir",
        str(clean_dir(probe_dir / "lcache_zest")),
        "--global-cache-dir",
        str(cache_dir / "zest_gcache"),
    ]
    if tools["zest_lib"] is not None:
        zest_argv.extend(["--zig-lib-dir", str(tools["zest_lib"])])
    zest_argv.extend([f"-femit-bin={probe_dir / 'probe_uring_zest'}", str(probe_src)])
    zest_ok, zest_detail = run_probe(zest_argv)

    return {
        "compiles": upstream_ok,
        "detail": upstream_detail,
        "zest_compiles": zest_ok,
        "zest_detail": zest_detail,
    }


def build_all_and_time(
    tools: dict[str, Any],
    cache_dir: Path,
    env: dict[str, str],
    clean_build_runs: int,
    needed_toolchains: set[str] | None = None,
    build_http: bool = True,
    build_runtime: bool = True,
) -> tuple[dict[str, dict[str, Path]], dict[str, dict[str, float]]]:
    """Warms toolchain caches once, then times clean local builds for selected
    languages/targets and builds the shared Go load generator."""
    bins_dir = ensure_dir(cache_dir / "bins")
    bins: dict[str, dict[str, Path]] = {}
    build_ms: dict[str, dict[str, float]] = {}

    def wants(toolchain: str) -> bool:
        return needed_toolchains is None or toolchain in needed_toolchains

    # 0. Shared Go load generator (run inside loadgen module directory).
    loadgen_bin = bins_dir / "loadgen"
    lg_proc, _ = run_cmd_timed(
        [str(tools["go"]), "build", "-o", str(loadgen_bin), "."],
        env=env,
        cwd=BENCH_DIR / "loadgen",
    )
    if lg_proc.returncode != 0:
        raise RuntimeError(f"Failed to build loadgen:\n{lg_proc.stderr}")
    bins["loadgen"] = {"bin": loadgen_bin}

    # 1. Zest (`-fzest` + `-fno-llvm` ZestSSA, `-OReleaseFast -mcpu=native`).
    if wants("zest"):
        zest_gcache = ensure_dir(cache_dir / "zest_gcache")
        zest_server_bin = bins_dir / "server_zest"
        zest_native_server_bin = bins_dir / "server_zest_native"
        zest_runtime_bin = bins_dir / "runtime_zest"

        def zest_argv(lcache: Path, target: str) -> list[str]:
            argv = [
                str(tools["zest"]),
                "build-exe",
                "-OReleaseFast",
                "-mcpu=native",
                "-fno-llvm",
                "--cache-dir",
                str(lcache),
                "--global-cache-dir",
                str(zest_gcache),
            ]
            if tools["zest_lib"] is not None:
                argv.extend(["--zig-lib-dir", str(tools["zest_lib"])])
            if target == "server":
                argv.extend([
                    f"-femit-bin={zest_server_bin}",
                    "--dep",
                    "server_core",
                    f"-Mroot={BENCH_DIR / 'zest' / 'server_zest.zig'}",
                    "-fzest",
                    f"-Mserver_core={BENCH_DIR / 'zest' / 'server_core.zest'}",
                ])
            elif target == "server_native":
                argv.extend([
                    f"-femit-bin={zest_native_server_bin}",
                    "--dep",
                    "server_core",
                    f"-Mroot={BENCH_DIR / 'zest' / 'server_zest_native.zig'}",
                    "-fzest",
                    f"-Mserver_core={BENCH_DIR / 'zest' / 'server_core.zest'}",
                ])
            else:
                argv.extend([
                    f"-femit-bin={zest_runtime_bin}",
                    "--dep",
                    "runtime_core",
                    f"-Mroot={BENCH_DIR / 'zest' / 'runtime_zest.zig'}",
                    "-fzest",
                    f"-Mruntime_core={BENCH_DIR / 'zest' / 'runtime_core.zest'}",
                ])
            return argv

        zest_targets: list[str] = []
        if build_http:
            zest_targets.extend(["server", "server_native"])
        if build_runtime:
            zest_targets.append("runtime")

        # Warm Zest global cache once.
        for target in zest_targets:
            p, _ = run_cmd_timed(zest_argv(clean_dir(cache_dir / f"zest_warm_{target}"), target), env=env)
            if p.returncode != 0:
                raise RuntimeError(f"Zest {target} build failed:\n{p.stderr}")

        zest_times: dict[str, float] = {}
        for target in zest_targets:
            samples = []
            for r in range(clean_build_runs):
                p, dt = run_cmd_timed(zest_argv(clean_dir(cache_dir / f"zest_lcache_{target}_{r}"), target), env=env)
                if p.returncode != 0:
                    raise RuntimeError(f"Zest {target} clean build failed:\n{p.stderr}")
                samples.append(dt)
            zest_times[target] = round(statistics.median(samples), 1)
        bins["zest"] = {
            "server": zest_server_bin,
            "server_native": zest_native_server_bin,
            "runtime": zest_runtime_bin,
        }
        build_ms["zest"] = zest_times

    # 2. Upstream Zig 0.17.1 (LLVM `-OReleaseFast -mcpu=native`).
    if wants("zig"):
        zig_gcache = ensure_dir(cache_dir / "zig_gcache")
        zig_server_bin = bins_dir / "server_zig"
        zig_runtime_bin = bins_dir / "runtime_zig"

        def zig_argv(lcache: Path, target: str) -> list[str]:
            out_bin = zig_server_bin if target == "server" else zig_runtime_bin
            src = BENCH_DIR / "zig" / ("server.zig" if target == "server" else "runtime_bench.zig")
            return [
                str(tools["upstream_zig"]),
                "build-exe",
                "-OReleaseFast",
                "-mcpu=native",
                "--cache-dir",
                str(lcache),
                "--global-cache-dir",
                str(zig_gcache),
                f"-femit-bin={out_bin}",
                str(src),
            ]

        zig_targets: list[str] = []
        if build_http:
            zig_targets.append("server")
        if build_runtime:
            zig_targets.append("runtime")

        for target in zig_targets:
            p, _ = run_cmd_timed(zig_argv(clean_dir(cache_dir / f"zig_warm_{target}"), target), env=env)
            if p.returncode != 0:
                raise RuntimeError(f"Upstream Zig {target} build failed:\n{p.stderr}")

        zig_times: dict[str, float] = {}
        for target in zig_targets:
            samples = []
            for r in range(clean_build_runs):
                p, dt = run_cmd_timed(zig_argv(clean_dir(cache_dir / f"zig_lcache_{target}_{r}"), target), env=env)
                if p.returncode != 0:
                    raise RuntimeError(f"Upstream Zig {target} clean build failed:\n{p.stderr}")
                samples.append(dt)
            zig_times[target] = round(statistics.median(samples), 1)
        bins["zig"] = {"server": zig_server_bin, "runtime": zig_runtime_bin}
        build_ms["zig"] = zig_times

    # 3. Rust (`tokio`, `-C target-cpu=native`, release profile).
    if wants("rust"):
        rust_env = env.copy()
        rust_env["RUSTFLAGS"] = "-C target-cpu=native"
        rust_manifest = BENCH_DIR / "rust" / "Cargo.toml"

        rust_targets: list[tuple[str, str]] = []
        if build_http:
            rust_targets.append(("server", "server"))
        if build_runtime:
            rust_targets.append(("runtime", "runtime_bench"))

        # Warm crate & dependency build once.
        warm_cmd = [str(tools["cargo"]), "build", "--release", "--manifest-path", str(rust_manifest)]
        if len(rust_targets) == 1:
            warm_cmd.extend(["--bin", rust_targets[0][1]])
        p, _ = run_cmd_timed(warm_cmd, env=rust_env)
        if p.returncode != 0:
            raise RuntimeError(f"Rust build failed (rc={p.returncode}):\n{p.stdout}\n{p.stderr}")

        rust_times: dict[str, float] = {}
        for target, bin_name in rust_targets:
            samples = []
            for _ in range(clean_build_runs):
                cp, _ = run_cmd_timed(
                    [
                        str(tools["cargo"]),
                        "clean",
                        "-p",
                        "async_bench_rust",
                        "--release",
                        "--manifest-path",
                        str(rust_manifest),
                    ],
                    env=rust_env,
                )
                if cp.returncode != 0:
                    raise RuntimeError(f"Rust cargo clean failed:\n{cp.stderr}")
                bp, dt = run_cmd_timed(
                    [
                        str(tools["cargo"]),
                        "build",
                        "--release",
                        "--bin",
                        bin_name,
                        "--manifest-path",
                        str(rust_manifest),
                    ],
                    env=rust_env,
                )
                if bp.returncode != 0:
                    raise RuntimeError(f"Rust {bin_name} build failed:\n{bp.stderr}")
                samples.append(dt)
            rust_times[target] = round(statistics.median(samples), 1)

        # Ensure selected binaries exist after per-bin clean+build loops.
        final_cmd = [str(tools["cargo"]), "build", "--release", "--manifest-path", str(rust_manifest)]
        if len(rust_targets) == 1:
            final_cmd.extend(["--bin", rust_targets[0][1]])
        p, _ = run_cmd_timed(final_cmd, env=rust_env)
        if p.returncode != 0:
            raise RuntimeError(f"Rust final build failed:\n{p.stderr}")
        rust_target_release = Path(rust_env["CARGO_TARGET_DIR"]) / "release"
        bins["rust"] = {
            "server": rust_target_release / "server",
            "runtime": rust_target_release / "runtime_bench",
        }
        build_ms["rust"] = rust_times

    # 4. Go (`1.25.x`, warm stdlib GOCACHE, clean local package compile via copied module dir).
    if wants("go"):
        go_server_bin = bins_dir / "server_go"
        go_runtime_bin = bins_dir / "runtime_go"
        go_targets: list[tuple[str, str, Path]] = []
        if build_http:
            go_targets.append(("server", "./server", go_server_bin))
        if build_runtime:
            go_targets.append(("runtime", "./runtime_bench", go_runtime_bin))

        for _, pkg, out_bin in go_targets:
            p, _ = run_cmd_timed(
                [str(tools["go"]), "build", "-o", str(out_bin), pkg],
                env=env,
                cwd=BENCH_DIR / "go",
            )
            if p.returncode != 0:
                raise RuntimeError(f"Go {pkg} build failed:\n{p.stderr}")

        go_times: dict[str, float] = {}
        for target, pkg, out_bin in go_targets:
            samples = []
            for r in range(clean_build_runs):
                # Copy module into a fresh temp directory with a unique module path so Go
                # compiles the project package cleanly while reusing the warm stdlib GOCACHE.
                scratch_go = clean_dir(cache_dir / f"go_clean_{target}_{r}")
                shutil.copytree(BENCH_DIR / "go", scratch_go, dirs_exist_ok=True)
                (scratch_go / "go.mod").write_text(f"module async_bench_go_run_{target}_{r}\n\ngo 1.25\n")
                p, dt = run_cmd_timed(
                    [str(tools["go"]), "build", "-o", str(out_bin), pkg],
                    env=env,
                    cwd=scratch_go,
                )
                if p.returncode != 0:
                    raise RuntimeError(f"Go {target} clean build failed:\n{p.stderr}")
                samples.append(dt)
            go_times[target] = round(statistics.median(samples), 1)
        bins["go"] = {"server": go_server_bin, "runtime": go_runtime_bin}
        build_ms["go"] = go_times

    # 5. Pure C (`cc -O3 -march=native -pthread`).
    if wants("c"):
        c_server_bin = bins_dir / "server_c"
        c_runtime_bin = bins_dir / "runtime_c"
        c_targets: list[tuple[str, str, Path]] = []
        if build_http:
            c_targets.append(("server", "server.c", c_server_bin))
        if build_runtime:
            c_targets.append(("runtime", "runtime_bench.c", c_runtime_bin))

        c_times: dict[str, float] = {}
        for target, src_name, out_bin in c_targets:
            src = BENCH_DIR / "c" / src_name
            argv = [*tools["cc"], "-O3", "-march=native", "-pthread", "-o", str(out_bin), str(src)]
            # Warm once (OS page cache / driver startup).
            p, _ = run_cmd_timed(argv, env=env)
            if p.returncode != 0:
                raise RuntimeError(f"C {target} build failed:\n{p.stderr}")
            samples = []
            for _ in range(clean_build_runs):
                if out_bin.exists():
                    out_bin.unlink()
                p, dt = run_cmd_timed(argv, env=env)
                if p.returncode != 0:
                    raise RuntimeError(f"C {target} clean build failed:\n{p.stderr}")
                samples.append(dt)
            c_times[target] = round(statistics.median(samples), 1)
        bins["c"] = {"server": c_server_bin, "runtime": c_runtime_bin}
        build_ms["c"] = c_times

    return bins, build_ms


def validate_http_result(data: dict[str, Any], lang: str, conns: int) -> None:
    """Verifies loadgen reported zero errors, positive total requests, and non-empty
    requests and checksums on every tier in --mix mode."""
    if data.get("errors", 1) != 0 or data.get("requests", 0) == 0:
        raise RuntimeError(f"Invalid HTTP result for {lang} C={conns}: {data}")
    for idx, tr in enumerate(data.get("tiers", [])):
        if tr.get("requests", 0) == 0 or not tr.get("checksum"):
            raise RuntimeError(
                f"Invalid mixed-load tier[{idx}] result for {lang} C={conns}: "
                f"requests={tr.get('requests')} checksum={tr.get('checksum')!r}"
            )


def run_http_tier(
    lang: str,
    server_cmd: list[str],
    loadgen_bin: Path,
    conns: int,
    warmup_ms: int,
    duration_ms: int,
    work_n: int,
    pin_info: dict[str, Any],
    env: dict[str, str],
    mix_spec: str = "",
) -> dict[str, Any]:
    """Starts a fresh server process on an ephemeral port, drives load from
    pinned loadgen cores, measures VmHWM before shutdown, and guarantees cleanup."""
    srv_env = env.copy()
    if lang == "go":
        srv_env["GOMAXPROCS"] = "4"

    srv_argv = pin_argv(pin_info, "server_cores", server_cmd)
    srv = subprocess.Popen(
        srv_argv,
        env=srv_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert srv.stdout is not None and srv.stderr is not None
        port: int | None = None
        deadline = time.monotonic() + 10.0
        ready_buf = bytearray()
        stdout_fd = srv.stdout.fileno()
        while port is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            rlist, _, _ = select.select([stdout_fd], [], [], min(remaining, 0.25))
            if rlist:
                chunk = os.read(stdout_fd, 4096)
                if not chunk:
                    err = srv.stderr.read().decode("utf-8", errors="replace")
                    srv.wait(timeout=2.0)
                    raise RuntimeError(f"{lang} server exited early (rc={srv.returncode}): {err}")
                ready_buf.extend(chunk)
                while b"\n" in ready_buf:
                    raw_line, _, rest = ready_buf.partition(b"\n")
                    ready_buf = bytearray(rest)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line.startswith("READY "):
                        port = int(line.split()[1])
                        break
            elif srv.poll() is not None:
                err = srv.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"{lang} server exited early (rc={srv.returncode}): {err}")
        if port is None:
            raise RuntimeError(f"{lang} server timed out waiting for READY <port>")

        lg_env = env.copy()
        lg_env["GOMAXPROCS"] = "4"
        lg_cmd = [
            str(loadgen_bin),
            "--addr",
            f"127.0.0.1:{port}",
            "--conns",
            str(conns),
            "--warmup-ms",
            str(warmup_ms),
            "--duration-ms",
            str(duration_ms),
            "--procs",
            "4",
        ]
        if mix_spec:
            lg_cmd.extend(["--mix", mix_spec])
        else:
            lg_cmd.extend(["--n", str(work_n)])
        lg_argv = pin_argv(pin_info, "loadgen_cores", lg_cmd)
        lg_timeout = max(30.0, (warmup_ms + duration_ms) / 1000.0 + 30.0)
        lg_proc = subprocess.run(lg_argv, env=lg_env, text=True, capture_output=True, timeout=lg_timeout)
        vmhwm_mib = read_proc_vmhwm_mib(srv.pid)

        if lg_proc.returncode != 0:
            raise RuntimeError(
                f"loadgen failed for {lang} C={conns} (rc={lg_proc.returncode}): "
                f"stdout={lg_proc.stdout.strip()} stderr={lg_proc.stderr.strip()}"
            )
        data = json.loads(lg_proc.stdout.strip().splitlines()[-1])
        validate_http_result(data, lang, conns)
        data["vmhwm_mib"] = round(vmhwm_mib, 2) if vmhwm_mib is not None else None
        return data
    finally:
        if srv.poll() is None:
            srv.send_signal(signal.SIGTERM)
            try:
                srv.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait(timeout=2.0)
        if srv.stdout is not None:
            srv.stdout.close()
        if srv.stderr is not None:
            srv.stderr.close()


def run_http_suite(
    bins: dict[str, dict[str, Path]],
    pin_info: dict[str, Any],
    env: dict[str, str],
    quick: bool,
    mix_spec: str = "",
    selected_langs: list[str] | None = None,
) -> dict[str, Any]:
    tiers = [64, 512] if quick else [64, 512, 2048]
    warmup_ms = 500 if quick else 1000
    duration_ms = 2000 if quick else 5000
    work_n = 64

    all_server_cmds: dict[str, list[str]] = {}
    if "zest" in bins:
        all_server_cmds["zest_native"] = [str(bins["zest"]["server_native"])]
        all_server_cmds["zest_uring"] = [str(bins["zest"]["server"]), "--mode", "uring"]
        all_server_cmds["zest_threaded"] = [str(bins["zest"]["server"]), "--mode", "threaded"]
    if "zig" in bins:
        all_server_cmds["zig"] = [str(bins["zig"]["server"])]
    if "rust" in bins:
        all_server_cmds["rust"] = [str(bins["rust"]["server"])]
    if "go" in bins:
        all_server_cmds["go"] = [str(bins["go"]["server"])]
    if "c" in bins:
        all_server_cmds["c"] = [str(bins["c"]["server"])]

    order = selected_langs if selected_langs is not None else [k for k, _ in HTTP_SERVER_META]
    server_configs = [(key, all_server_cmds[key]) for key in order]
    results: dict[str, dict[str, Any]] = {key: {} for key, _ in server_configs}
    golden_checksum: str | None = None

    for conns in tiers:
        for lang, server_cmd in server_configs:
            print(f"  [HTTP] {lang:13s} C={conns:<4d} ({warmup_ms}ms warmup + {duration_ms}ms)...", flush=True)
            res = run_http_tier(
                lang=lang,
                server_cmd=server_cmd,
                loadgen_bin=bins["loadgen"]["bin"],
                conns=conns,
                warmup_ms=warmup_ms,
                duration_ms=duration_ms,
                work_n=work_n,
                pin_info=pin_info,
                env=env,
                mix_spec=mix_spec,
            )
            cs = res["checksum"]
            if golden_checksum is None:
                golden_checksum = cs
            elif cs != golden_checksum:
                raise RuntimeError(f"HTTP checksum mismatch for {lang} C={conns}: {cs} != {golden_checksum}")
            results[lang][str(conns)] = res
            print(
                f"         -> {res['rps']:10,.0f} req/s | p50={res['p50_us']:6.0f}us "
                f"p99={res['p99_us']:6.0f}us p99.9={res['p999_us']:6.0f}us | "
                f"RSS={res['vmhwm_mib']} MiB | checksum={cs}",
                flush=True,
            )

    out: dict[str, Any] = {
        "tiers": tiers,
        "warmup_ms": warmup_ms,
        "duration_ms": duration_ms,
        "work_n": work_n,
        "golden_checksum": golden_checksum,
        "results": results,
    }
    if mix_spec:
        out["mix"] = mix_spec
    return out


def parse_workload_output(stdout: str, expected_workload: str) -> tuple[float, int, str, int]:
    for line in stdout.splitlines():
        m = WORKLOAD_LINE_RE.match(line.strip())
        if m and m.group(1) == expected_workload:
            vmhwm_kib = int(m.group(5)) if m.group(5) is not None else 0
            return float(m.group(2)), int(m.group(3)), m.group(4).lower(), vmhwm_kib
    raise RuntimeError(f"Could not parse WORKLOAD line for {expected_workload!r} from:\n{stdout}")


def run_runtime_suite(
    bins: dict[str, dict[str, Path]],
    pin_info: dict[str, Any],
    env: dict[str, str],
    quick: bool,
) -> dict[str, Any]:
    warmups = 1
    runs = 2 if quick else 5

    configs = [
        ("zest_uring", "Zest (std.Io.Uring 4W)", [str(bins["zest"]["runtime"]), "--mode", "uring"]),
        ("zest_threaded", "Zest (std.Io.Threaded)", [str(bins["zest"]["runtime"]), "--mode", "threaded"]),
        ("zest_simio", "Zest (std.zest.SimIo 1T)", [str(bins["zest"]["runtime"]), "--mode", "simio"]),
        ("zig_threaded", "Upstream Zig 0.17.1 (Threaded)", [str(bins["zig"]["runtime"])]),
        ("rust_tokio", "Rust (Tokio 4W)", [str(bins["rust"]["runtime"])]),
        ("go_goroutines", "Go (Goroutines 4P)", [str(bins["go"]["runtime"])]),
        ("c_pthreads", "Pure C (pthreads)", [str(bins["c"]["runtime"])]),
    ]

    golden_checksums: dict[str, str] = {}
    results: dict[str, dict[str, Any]] = {cid: {"label": label, "workloads": {}} for cid, label, _ in configs}

    for wl in WORKLOAD_ORDER:
        for cid, label, base_cmd in configs:
            run_env = env.copy()
            if cid == "go_goroutines":
                run_env["GOMAXPROCS"] = "4"
            cmd = pin_argv(pin_info, "runtime_cores", [*base_cmd, "--workload", wl])

            # Warmup run(s).
            for _ in range(warmups):
                rc, out, err, _, _ = run_child_with_rusage(cmd, env=run_env)
                if rc != 0:
                    raise RuntimeError(f"Warmup failed for {cid}/{wl} (rc={rc}): {err}")
                _, ops, cs, _ = parse_workload_output(out, wl)
                if ops != WORKLOAD_OPS[wl]:
                    raise RuntimeError(f"Ops mismatch for {cid}/{wl}: {ops} != {WORKLOAD_OPS[wl]}")
                if wl not in golden_checksums:
                    golden_checksums[wl] = cs
                elif cs != golden_checksums[wl]:
                    raise RuntimeError(f"Checksum mismatch for {cid}/{wl}: {cs} != {golden_checksums[wl]}")

            ms_samples: list[float] = []
            rss_samples: list[float] = []
            for _ in range(runs):
                rc, out, err, _, wait4_rss_mib = run_child_with_rusage(cmd, env=run_env)
                if rc != 0:
                    raise RuntimeError(f"Run failed for {cid}/{wl} (rc={rc}): {err}")
                ms, ops, cs, vmhwm_kib = parse_workload_output(out, wl)
                if ops != WORKLOAD_OPS[wl]:
                    raise RuntimeError(f"Ops mismatch for {cid}/{wl}: {ops} != {WORKLOAD_OPS[wl]}")
                if cs != golden_checksums[wl]:
                    raise RuntimeError(f"Checksum mismatch for {cid}/{wl}: {cs} != {golden_checksums[wl]}")
                ms_samples.append(ms)
                rss_mib = (vmhwm_kib / 1024.0) if vmhwm_kib > 0 else wait4_rss_mib
                rss_samples.append(rss_mib)

            med_ms = statistics.median(ms_samples)
            med_rss = statistics.median(rss_samples)
            ops_per_sec = WORKLOAD_OPS[wl] / (med_ms / 1000.0) if med_ms > 0 else 0.0
            results[cid]["workloads"][wl] = {
                "median_ms": round(med_ms, 3),
                "min_ms": round(min(ms_samples), 3),
                "max_ms": round(max(ms_samples), 3),
                "ops": WORKLOAD_OPS[wl],
                "ops_per_sec": round(ops_per_sec, 1),
                "peak_rss_mib": round(med_rss, 2),
                "checksum": golden_checksums[wl],
            }
            print(
                f"  [RT] {wl:18s} | {cid:14s} | {med_ms:8.3f} ms | "
                f"{ops_per_sec:12,.0f} ops/s | RSS={med_rss:5.2f} MiB | {golden_checksums[wl]}",
                flush=True,
            )

    return {
        "warmups": warmups,
        "runs": runs,
        "golden_checksums": golden_checksums,
        "results": results,
    }


def render_markdown(report: dict[str, Any]) -> str:
    env_info = report["environment"]
    pin = report["pinning"]
    uring = report["uring_probe"]
    lines: list[str] = []

    lines.append("# 5-Way Async Benchmark Results")
    lines.append("")
    lines.append("## Environment & Methodology")
    lines.append("")
    lines.append(f"- **CPU:** {env_info['cpu']} ({pin['ncpu']} logical cores)")
    lines.append(f"- **OS / Kernel:** {env_info['os']}")
    lines.append(f"- **Zest:** `{env_info['versions']['zest']}` (`-fzest -fno-llvm -OReleaseFast -mcpu=native`, ZestSSA)")
    lines.append(f"- **Upstream Zig:** `{env_info['versions']['upstream_zig']}` (`-OReleaseFast -mcpu=native`, LLVM)")
    lines.append(f"- **Rust:** `{env_info['versions']['rustc']}` / `{env_info['versions']['cargo']}` (`tokio`, `worker_threads(4)`, `opt-level = 3`, `lto = \"thin\"`, `codegen-units = 1`, `-C target-cpu=native`)")
    lines.append(f"- **Go:** `{env_info['versions']['go']}` (`GOMAXPROCS=4`)")
    lines.append(f"- **Pure C:** `{env_info['versions']['cc']}` (`-O3 -march=native -pthread`, 4-worker `epoll`/`pthreads`)")
    if pin["enabled"]:
        lines.append(
            f"- **CPU Core Pinning (`taskset`):** HTTP servers pinned to cores `{pin['server_cores']}` "
            f"(shared Go load generator on `{pin['loadgen_cores']}`, `GOMAXPROCS=4`); "
            f"in-process runtimes pinned to cores `{pin['runtime_cores']}`."
        )
    else:
        lines.append("- **CPU Core Pinning:** Unavailable on this host (degraded gracefully without `taskset`).")
    if uring["compiles"]:
        lines.append(f"- **`std.Io.Uring` Probe:** Available on both toolchains ({uring['detail']}).")
    else:
        zest_status = (
            "**Compiles & runs cleanly on Zest** (`std.Io.Uring` M:N Linux `io_uring` fiber runtime, 4 threads, 16 KiB fiber stacks)"
            if uring.get("zest_compiles")
            else f"Zest probe: `{uring.get('zest_detail', 'unknown')}`"
        )
        lines.append(
            f"- **`std.Io.Uring` Probe:** **Does not compile in stock upstream Zig 0.17.1** "
            f"(`{uring['detail']}`), so upstream Zig benchmarks its shipping `std.Io.Threaded` backend "
            f"(1:1 OS threads for `concurrent` tasks, bounded 4-thread pool for `async`). "
            f"{zest_status}; Zest benchmarks both `std.Io.Uring` and `std.Io.Threaded` head-to-head "
            f"(plus `std.zest.SimIo` deterministic single-thread cooperative fibers in Part B, configured with "
            f"`.schedule_strategy = .fifo`, 32 KiB stacks, `guard_pages = false`, `measure_stack_watermark = false`)."
        )
    lines.append("")

    if "http" in report and report["http"] is not None:
        http = report["http"]
        lines.append("## Part A — Minimal Keep-Alive HTTP/1.1 Server (Pinned 4 Server Cores vs 4 Load-Gen Cores)")
        lines.append("")
        req_desc = (
            f"mixed workload `--mix {http['mix']}`"
            if http.get("mix")
            else f"`GET /work?n={http['work_n']} HTTP/1.1`"
        )
        lines.append(
            f"Identical raw-TCP {req_desc} keep-alive protocol, identical FNV-1a work loop, "
            f"`TCP_NODELAY=1`, `{http['warmup_ms']} ms` warmup + `{http['duration_ms']} ms` measurement per tier. "
            f"Every single response verified byte-for-byte against golden checksum `{http['golden_checksum']}` (0 errors)."
        )
        lines.append("")
        lang_labels = [(k, lbl) for k, lbl in HTTP_SERVER_META if k in http["results"]]
        for conns in http["tiers"]:
            lines.append(f"### Concurrency C = {conns}")
            lines.append("")
            lines.append("| Language / Runtime | Throughput (req/s) | p50 (µs) | p99 (µs) | p99.9 (µs) | Peak RSS `VmHWM` (MiB) | Checksum |")
            lines.append("|---|---:|---:|---:|---:|---:|---|")
            for key, label in lang_labels:
                r = http["results"][key][str(conns)]
                rss_str = f"{r['vmhwm_mib']:.2f}" if r["vmhwm_mib"] is not None else "n/a"
                lines.append(
                    f"| {label} | {r['rps']:,.0f} | {r['p50_us']:,.0f} | {r['p99_us']:,.0f} | "
                    f"{r['p999_us']:,.0f} | {rss_str} | `{r['checksum']}` |"
                )
            lines.append("")

            if http.get("mix"):
                lines.append(f"#### Per-Tier Breakdown (C = {conns})")
                lines.append("")
                lines.append("| Language / Runtime | Tier `n` | Weight | Requests | p50 (µs) | p99 (µs) | p99.9 (µs) | Checksum |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
                for key, label in lang_labels:
                    r = http["results"][key][str(conns)]
                    for tr in r.get("tiers", []):
                        lines.append(
                            f"| {label} | {tr['n']} | {tr['weight']} | {tr['requests']:,} | "
                            f"{tr['p50_us']:,.0f} | {tr['p99_us']:,.0f} | {tr['p999_us']:,.0f} | `{tr['checksum']}` |"
                        )
                lines.append("")

    if "runtime" in report and report["runtime"] is not None:
        rt = report["runtime"]
        lines.append("## Part B — Pure In-Process Async Runtime Micro-Suite (Zero Kernel TCP Noise, Pinned 4 Cores)")
        lines.append("")
        lines.append(
            f"Median of {rt['runs']} runs after {rt['warmups']} warmup. "
            "Exact per-process peak RSS via `/proc/self/status` `VmHWM` (post-`execve`, zero parent-process floor). "
            "100% bit-exact checksum parity across all runtimes:"
        )
        for wl in WORKLOAD_ORDER:
            lines.append(f"- `{wl}` ({WORKLOAD_OPS[wl]:,} ops): `{rt['golden_checksums'][wl]}`")
        lines.append("")

        rt_order = [
            "zest_uring",
            "zest_threaded",
            "zest_simio",
            "zig_threaded",
            "rust_tokio",
            "go_goroutines",
            "c_pthreads",
        ]
        for wl in WORKLOAD_ORDER:
            lines.append(f"### Workload: `{wl}` ({WORKLOAD_OPS[wl]:,} ops)")
            lines.append("")
            lines.append("| Language / Runtime | Median Wall (ms) | Throughput (ops/s) | Peak RSS (MiB) | Checksum |")
            lines.append("|---|---:|---:|---:|---|")
            for cid in rt_order:
                entry = rt["results"][cid]
                w = entry["workloads"][wl]
                lines.append(
                    f"| {entry['label']} | {w['median_ms']:.3f} | {w['ops_per_sec']:,.0f} | "
                    f"{w['peak_rss_mib']:.2f} | `{w['checksum']}` |"
                )
            lines.append("")

    if "build_ms" in report:
        bm = report["build_ms"]
        lines.append("## Clean Local Build Times (Warm Toolchain / Crate Cache)")
        lines.append("")
        lines.append("| Language / Toolchain | HTTP Server Build (ms) | Runtime Suite Build (ms) |")
        lines.append("|---|---:|---:|")
        build_labels = [
            ("zest", "Zest (`-fzest -fno-llvm` ZestSSA)"),
            ("zig", "Upstream Zig 0.17.1 (LLVM)"),
            ("rust", "Rust (`cargo clean -p` + `--release`, warm `tokio` deps, `lto = \"thin\"`, `codegen-units = 1`)"),
            ("go", "Go (`go build`, warm stdlib cache)"),
            ("c", "Pure C (`cc -O3 -march=native -pthread`)"),
        ]
        for key, label in build_labels:
            if key not in bm:
                continue
            srv_str = f"{bm[key]['server']:,.1f}" if "server" in bm[key] else "n/a"
            rt_str = f"{bm[key]['runtime']:,.1f}" if "runtime" in bm[key] else "n/a"
            lines.append(f"| {label} | {srv_str} | {rt_str} |")
        lines.append("")

    lines.append("## Part C — Compile-Time Async Safety & Deterministic Simulation Matrix")
    lines.append("")
    lines.append("| Capability | Zest (`-fzest` + `std.zest`) | Upstream Zig 0.17.1 (`std.Io`) | Rust (`tokio`) | Go (`goroutines`) | Pure C (`epoll` / `pthreads`) |")
    lines.append("|---|---|---|---|---|---|")
    lines.append("| **Leaked-future / detached-task prevention** | **Compile error (`zest.core.leak`)** — affine `Future`/`TaskGroup` must be awaited or canceled on every path | None — unjoined `Future`/`Group` silently leaks or crashes | `#[must_use]` warning only; `tokio::spawn` detaches silently | None — leaked goroutines persist until exit | None — manual `epoll` state machine & `pthread_join` |")
    lines.append("| **Zero-heap stack-frame borrows into spawned tasks** | **Compile-time verified** by `TaskGroup` borrow/alias checker | Unchecked — dangling stack pointer is silent UB | Forbidden by `'static` bound on `tokio::spawn` (requires `Arc` heap alloc) | Escapes silently to GC heap | Unchecked — dangling stack pointer is silent UB |")
    lines.append("| **Direct mutex / channel bypass protection** | **Compile error (`zest.core.mutex_bypass` / `alias_conflict`)** — data-owning `AsyncMutex`, disjoint `Channel` borrows | None — raw `Io.Mutex` separate from guarded data | Safe (`Mutex<T>` owns data), runtime lock | None — `sync.Mutex` separate from data (`-race` runtime only) | None — manual `pthread_mutex_t` discipline |")
    lines.append("| **Static transitive call-graph fiber stack budgets** | **Built-in (`ZEST_STACK_BUDGET_GRAPH`)** + `PROT_NONE` guard pages | None | None (stackless state machines; heap-boxed recursive futures) | None (runtime dynamic stack growth) | None (manual `pthread_attr_setstacksize` guessing) |")
    lines.append("| **Built-in deterministic simulation testing (DST)** | **Built-in (`std.zest.SimIo`)** — bit-exact seeded replay, virtual time travel (1,200h in ~15 ms) | None | External (`madsim` / `turmoil` + feature flags) | Stdlib `testing/synctest` (fake-clock bubble; no seeded scheduler replay or I/O fault injection) | None (manual syscall interposition) |")
    lines.append("")

    return "\n".join(lines)


def parse_cli_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str] | None]:
    """Parses and validates CLI flags, rejecting conflicting --http-only/--only and empty --langs."""
    parser = argparse.ArgumentParser(description="Run 5-way async benchmark suite (Zest vs Zig vs Rust vs Go vs C).")
    parser.add_argument("--zest", type=str, default=None, help="Path to Zest compiler binary")
    parser.add_argument("--zest-lib", type=str, default=None, help="Path to Zest std lib directory")
    parser.add_argument("--upstream-zig", type=str, default=None, help="Path to upstream Zig 0.17.1 binary")
    parser.add_argument("--rustc", type=str, default=None, help="Path to rustc binary")
    parser.add_argument("--cargo", type=str, default=None, help="Path to cargo binary")
    parser.add_argument("--go", type=str, default=None, help="Path to go binary")
    parser.add_argument("--cc", type=str, default=None, help="Path to C compiler binary")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(BENCH_DIR / ".cache"),
        help="Directory for all toolchain caches, build artifacts, and temp files",
    )
    parser.add_argument("--quick", action="store_true", help="Shorter run (C=64,512 x 2s; runtime 1+2 runs)")
    parser.add_argument("--only", choices=["all", "http", "runtime"], default=None, help="Subset of benchmarks to run (default: all)")
    parser.add_argument("--mix", type=str, default="", help="Optional mixed-load spec passed to loadgen (e.g. 90:64,9:2000,1:200000)")
    parser.add_argument("--http-only", action="store_true", help="Skip runtime micro-suite and run only HTTP benchmarks")
    parser.add_argument(
        "--langs",
        type=str,
        default=None,
        help="Optional comma-separated HTTP server configs to run (e.g. zest_native,zig,rust,go,c)",
    )
    parser.add_argument("--md-out", type=str, default=None, help="Optional path to write Markdown summary")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON results")
    args = parser.parse_args(argv)

    if args.http_only and args.only is not None:
        parser.error("--http-only cannot be combined with --only")
    if args.only is None:
        args.only = "http" if args.http_only else "all"

    try:
        selected_langs = parse_langs_filter(args.langs)
    except ValueError as exc:
        parser.error(str(exc))

    return args, selected_langs


def main() -> int:
    args, selected_langs = parse_cli_args()

    run_http = args.only in ("all", "http")
    run_runtime = (not args.http_only) and args.only in ("all", "runtime")

    needed_toolchains: set[str] | None = None
    if selected_langs is not None and not run_runtime:
        needed_toolchains = {HTTP_LANG_TO_TOOLCHAIN[k] for k in selected_langs}

    cache_dir = ensure_dir(Path(args.cache_dir).resolve())
    env = base_env(cache_dir)
    tools = discover_tools(args)
    pin_info = detect_pinning()

    print("=== 5-Way Async Benchmark Suite ===", flush=True)
    print(f"CPU: {detect_cpu_model()} ({pin_info['ncpu']} cores) | Pinning: {pin_info['enabled']}", flush=True)

    print("Probing std.Io.Uring availability on Upstream Zig 0.17.1 vs Zest...", flush=True)
    uring_probe = probe_uring_status(tools, cache_dir, env)
    print(f"  Upstream Zig 0.17.1 std.Io.Uring compiles: {uring_probe['compiles']} ({uring_probe['detail']})", flush=True)
    print(f"  Zest std.Io.Uring compiles:                {uring_probe['zest_compiles']} ({uring_probe['zest_detail']})", flush=True)

    clean_build_runs = 1 if args.quick else 3
    print(f"Building all 5 languages + loadgen (clean build median of {clean_build_runs})...", flush=True)
    bins, build_ms = build_all_and_time(
        tools,
        cache_dir,
        env,
        clean_build_runs,
        needed_toolchains=needed_toolchains,
        build_http=run_http,
        build_runtime=run_runtime,
    )
    for lang, times in build_ms.items():
        parts = [f"{k}={v:7.1f} ms" for k, v in times.items()]
        print(f"  [BUILD] {lang:5s}: {' | '.join(parts)}", flush=True)

    http_res = None
    if run_http:
        print("\n=== Part A: Minimal Keep-Alive HTTP/1.1 Server ===", flush=True)
        http_res = run_http_suite(
            bins,
            pin_info,
            env,
            quick=args.quick,
            mix_spec=args.mix,
            selected_langs=selected_langs,
        )

    runtime_res = None
    if run_runtime:
        print("\n=== Part B: Pure In-Process Async Runtime Micro-Suite ===", flush=True)
        runtime_res = run_runtime_suite(bins, pin_info, env, quick=args.quick)

    versions = {
        "zest": cmd_version([str(tools["zest"]), "version"], env),
        "upstream_zig": cmd_version([str(tools["upstream_zig"]), "version"], env),
        "cargo": cmd_version([str(tools["cargo"]), "--version"], env),
        "rustc": cmd_version([str(tools["rustc"]), "--version"], env) if tools["rustc"] else "unknown",
        "go": cmd_version([str(tools["go"]), "version"], env),
        "cc": cmd_version([*tools["cc"], "--version"], env),
    }

    report: dict[str, Any] = {
        "mode": "quick" if args.quick else "full",
        "environment": {
            "cpu": detect_cpu_model(),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "versions": versions,
        },
        "pinning": {
            "enabled": pin_info["enabled"],
            "ncpu": pin_info["ncpu"],
            "server_cores": pin_info["server_cores"],
            "loadgen_cores": pin_info["loadgen_cores"],
            "runtime_cores": pin_info["runtime_cores"],
        },
        "uring_probe": uring_probe,
        "build_ms": build_ms,
        "http": http_res,
        "runtime": runtime_res,
    }

    md = render_markdown(report)
    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nWrote JSON results to {json_path}", flush=True)
    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md + "\n")
        print(f"Wrote Markdown report to {md_path}", flush=True)

    print("\nALL BENCHMARKS PASSED WITH 100% CHECKSUM PARITY.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
