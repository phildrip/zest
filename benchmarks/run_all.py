#!/usr/bin/env python3
"""
Zest vs Upstream Zig 0.17.1 — Reproducible 4-Pillar Benchmark & Demo Showcase.

Pillars:
  1. kernels : Clean project compile time (warm toolchain global cache),
               `-fstrip` binary & `.text` code sizes, and 10-kernel pure-compute
               runtime speed (LLVM vs upstream -fno-llvm vs ZestSSA vs Zest -fzest)
               with `-mcpu=native` plus medium-scale clean project compile benchmark.
  2. safety  : Static compile-time safety showcase (7 Zig bug classes that
               compile silently under upstream Zig but fail under Zest -fzest
               with exact per-case `zest.*` diagnostics, plus affine async future
               leak and verified safe `.zest` counterpart).
  3. async   : Structured async + SimIo DST (50 chaos seeds x 24+ virtual hours,
               verifying exact commutative state checksum & replay determinism)
               + compile-time call-graph fiber stack budgets (`ZEST_STACK_BUDGET`).
  4. cpp     : C++20 -> idiomatic Zig translation (`zig translate-cpp` with
               isolated cache), `zig ast-check`, ZestSSA compilation, clean
               project compile comparison (warm toolchain cache), and bit-exact
               runtime parity.

100% portable: zero hardcoded user paths. All binaries and cache dirs are
auto-discovered relative to the repository root or supplied via CLI flags.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
EXE_EXT = ".exe" if os.name == "nt" else ""
READELF_BIN = shutil.which("readelf")

KERNEL_ORDER = [
    "dot_f64",
    "saxpy_f32",
    "matmul_f64",
    "mandelbrot",
    "crc32_stream",
    "fnv1a_json_scan",
    "utf8_validate",
    "quicksort_u64",
    "hashmap_churn",
    "sha256_bench",
]

# (filename, description, expected_diagnostic_code)
SAFETY_ZIG_CASES: list[tuple[str, str, str]] = [
    ("01_use_after_free.zig", "Use-after-free (slice read after deinit)", "zest.core.alias_conflict"),
    ("02_double_free.zig", "Double-free across conditional branch", "zest.core.double_free"),
    ("03_memory_leak.zig", "Memory leak on early return path", "zest.core.leak"),
    ("04_dangling_return.zig", "Dangling slice to local stack array", "zest.core.return_borrow"),
    ("05_aliasing_clobber.zig", "Aliasing / iterator invalidation on append", "zest.core.alias_conflict"),
    ("06_uninit_read.zig", "Reading uninitialized stack array elements", "zest.uninit.read"),
    ("07_data_race.zig", "Unsynchronized multi-thread global data race", "zest.core.global_mut"),
]


def detect_host_info() -> dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                _, _, val = line.partition(":")
                if val.strip():
                    cpu_model = val.strip()
                    break
    ram_gib: float | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    ram_gib = round(int(parts[1]) / (1024 * 1024), 1)
                break
    return {
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count() or 0,
        "ram_gib": ram_gib,
        "os": platform.platform(),
        "arch": platform.machine(),
    }


def run_cmd(
    argv: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float = 300.0,
) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        argv,
        env=env,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc, elapsed_ms


def make_env(
    *,
    zest_lib: Path | None = None,
    tmp_dir: Path,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("ZIG_LIB_DIR", None)
    env.pop("ZIG_LOCAL_CACHE_DIR", None)
    env.pop("ZIG_GLOBAL_CACHE_DIR", None)
    env.pop("ZEST_STACK_BUDGET", None)
    tmp_str = str(tmp_dir)
    env["TMPDIR"] = tmp_str
    env["TEMP"] = tmp_str
    env["TMP"] = tmp_str
    if zest_lib is not None:
        env["ZIG_LIB_DIR"] = str(zest_lib)
    if extra:
        env.update(extra)
    return env


def clean_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_version(exe: Path, env: dict[str, str]) -> str:
    proc, _ = run_cmd([str(exe), "version"], env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to run `{exe} version`: {proc.stderr.strip()}")
    return proc.stdout.strip()


def geomean(ratios: list[float]) -> float:
    valid = [r for r in ratios if r > 0.0]
    if not valid:
        return 0.0
    return math.exp(sum(math.log(r) for r in valid) / len(valid))


def read_elf_text_bytes(bin_path: Path) -> int | None:
    """Return `.text` section size in bytes via `readelf -S -W` if available."""
    if READELF_BIN is None:
        return None
    proc, _ = run_cmd([READELF_BIN, "-S", "-W", str(bin_path)])
    if proc.returncode != 0:
        return None
    # Example line:
    #   [ 4] .text             PROGBITS        000000000101af60 019f60 06c8e9 00  AX  0   0 16
    pattern = re.compile(r"\[\s*\d+\]\s+\.text\s+\S+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\b")
    for line in proc.stdout.splitlines():
        m = pattern.search(line)
        if m:
            return int(m.group(1), 16)
    return None


def parse_byte_value(val: str) -> int:
    if not val.endswith("B") or not val[:-1].isdigit():
        raise ValueError(f"Expected byte quantity like '312B', got {val!r}")
    return int(val[:-1])


def extract_zest_diag(stderr: str) -> str:
    for line in stderr.splitlines():
        m = re.search(r"error:\s*(zest\.[A-Za-z0-9_.]+:.*)", line)
        if m:
            return m.group(1).strip()
    for line in stderr.splitlines():
        if "error:" in line:
            return line.split("error:", 1)[1].strip()
    return stderr.strip().splitlines()[0] if stderr.strip() else "compile error"


# ---------------------------------------------------------------------------
# Pillar 1: Clean Project Compile Time & 10-Kernel Pure-Compute Runtime Speed
# ---------------------------------------------------------------------------

def parse_kernel_output(output: str) -> tuple[dict[str, float], dict[str, str], float]:
    times_ms: dict[str, float] = {}
    hashes: dict[str, str] = {}
    total_ms = 0.0
    for line in output.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0] == "KERNEL":
            name = parts[1]
            ns = int(parts[2])
            checksum = parts[3]
            times_ms[name] = ns / 1_000_000.0
            hashes[name] = checksum
        elif len(parts) == 2 and parts[0] == "TOTAL":
            total_ms = int(parts[1]) / 1_000_000.0
    return times_ms, hashes, total_ms


def build_and_time_kernels_config(
    *,
    config_id: str,
    compiler: Path,
    zest_lib: Path | None,
    opt_mode: str,
    use_nollvm: bool,
    use_fzest: bool,
    work_root: Path,
    tmp_dir: Path,
    compile_runs: int,
    warmup_runs: int,
    runtime_runs: int,
    optional: bool = False,
) -> dict[str, Any]:
    cfg_dir = clean_dir(work_root / config_id)
    bin_path = cfg_dir / f"kernels_bin{EXE_EXT}"
    env = make_env(zest_lib=zest_lib, tmp_dir=tmp_dir)
    global_cache = clean_dir(cfg_dir / "global_cache")

    def make_argv(local_cache: Path) -> list[str]:
        argv = [
            str(compiler),
            "build-exe",
            f"-O{opt_mode}",
            "-mcpu=native",
            "-fstrip",
            "--cache-dir",
            str(local_cache),
            "--global-cache-dir",
            str(global_cache),
            f"-femit-bin={bin_path}",
        ]
        if zest_lib is not None:
            argv.extend(["--zig-lib-dir", str(zest_lib)])
        if use_nollvm:
            argv.append("-fno-llvm")
        argv.extend([
            "--dep",
            "kernels_core",
            f"-Mroot={BENCH_DIR / 'kernels.zig'}",
        ])
        if use_fzest:
            argv.append("-fzest")
        argv.append(f"-Mkernels_core={BENCH_DIR / 'kernels_core.zig'}")
        return argv

    # Pre-warm this config's global toolchain cache (e.g. libcompiler_rt.a) once,
    # then discard the local cache before timing clean project compiles.
    warm_cache = clean_dir(cfg_dir / "warm_lcache")
    warm_proc, _ = run_cmd(make_argv(warm_cache), env=env)
    if warm_proc.returncode != 0:
        if optional:
            return {
                "skipped": True,
                "reason": warm_proc.stderr.strip().splitlines()[-1] if warm_proc.stderr.strip() else f"exit {warm_proc.returncode}",
            }
        raise RuntimeError(
            f"Failed to compile {config_id} during global-cache warmup (exit {warm_proc.returncode}):\n{warm_proc.stderr}"
        )
    shutil.rmtree(warm_cache, ignore_errors=True)

    compile_times_ms: list[float] = []
    for c_iter in range(compile_runs):
        local_cache = clean_dir(cfg_dir / f"cache_{c_iter}")
        if bin_path.exists():
            bin_path.unlink()
        proc, elapsed_ms = run_cmd(make_argv(local_cache), env=env)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile {config_id} (exit {proc.returncode}):\n{proc.stderr}"
            )
        compile_times_ms.append(elapsed_ms)

    bin_size_bytes = bin_path.stat().st_size
    text_bytes = read_elf_text_bytes(bin_path)

    # Warmup executions
    for _ in range(warmup_runs):
        proc, _ = run_cmd([str(bin_path)], env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"Warmup failed for {config_id}:\n{proc.stderr}")

    per_kernel_samples: dict[str, list[float]] = {k: [] for k in KERNEL_ORDER}
    total_samples: list[float] = []
    hashes: dict[str, str] | None = None

    for _ in range(runtime_runs):
        proc, _ = run_cmd([str(bin_path)], env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"Run failed for {config_id}:\n{proc.stderr}")
        combined = proc.stderr + "\n" + proc.stdout
        t_map, h_map, tot_ms = parse_kernel_output(combined)
        if set(t_map.keys()) != set(KERNEL_ORDER):
            raise RuntimeError(f"Unexpected kernel output for {config_id}:\n{combined}")
        if hashes is None:
            hashes = h_map
        elif hashes != h_map:
            raise RuntimeError(f"Non-deterministic checksum within {config_id}: {hashes} vs {h_map}")
        for k in KERNEL_ORDER:
            per_kernel_samples[k].append(t_map[k])
        total_samples.append(tot_ms)

    assert hashes is not None
    return {
        "skipped": False,
        "compile_ms_median": round(statistics.median(compile_times_ms), 2),
        "compile_ms_samples": [round(x, 2) for x in compile_times_ms],
        "bin_size_kib": round(bin_size_bytes / 1024.0, 1),
        "bin_size_bytes": bin_size_bytes,
        "text_size_kib": round(text_bytes / 1024.0, 1) if text_bytes is not None else None,
        "text_size_bytes": text_bytes,
        "kernels_ms": {k: round(statistics.median(per_kernel_samples[k]), 3) for k in KERNEL_ORDER},
        "total_ms_median": round(statistics.median(total_samples), 3),
        "hashes": hashes,
    }


def run_medium_compile_bench(
    *,
    zest_exe: Path,
    zest_lib: Path,
    upstream_zig: Path,
    work_root: Path,
    tmp_dir: Path,
    compile_runs: int,
) -> dict[str, Any]:
    medium_src = REPO_ROOT / "zest-tests" / "bench.zig"
    if not medium_src.exists():
        return {"skipped": True, "reason": "zest-tests/bench.zig not found"}

    med_dir = clean_dir(work_root / "medium_compile")
    results: dict[str, Any] = {
        "skipped": False,
        "source": str(medium_src.relative_to(REPO_ROOT)),
        "loc": len(medium_src.read_text(encoding="utf-8").splitlines()),
        "modes": {},
    }

    for opt_mode in ("ReleaseSafe", "ReleaseFast"):
        mode_res: dict[str, Any] = {}
        for label, exe, lib, nollvm in (
            ("upstream_llvm", upstream_zig, None, False),
            ("zest_ssa", zest_exe, zest_lib, True),
        ):
            env = make_env(zest_lib=lib, tmp_dir=tmp_dir)
            gcache = clean_dir(med_dir / f"{label}_{opt_mode}_gcache")
            bin_path = med_dir / f"{label}_{opt_mode}{EXE_EXT}"

            def make_argv(lcache: Path) -> list[str]:
                argv = [
                    str(exe),
                    "build-exe",
                    f"-O{opt_mode}",
                    "-mcpu=native",
                    "-fstrip",
                    "--cache-dir",
                    str(lcache),
                    "--global-cache-dir",
                    str(gcache),
                    f"-femit-bin={bin_path}",
                ]
                if lib is not None:
                    argv.extend(["--zig-lib-dir", str(lib)])
                if nollvm:
                    argv.append("-fno-llvm")
                argv.append(str(medium_src))
                return argv

            # Pre-warm global toolchain cache once.
            warm_lc = clean_dir(med_dir / f"{label}_{opt_mode}_warm")
            wproc, _ = run_cmd(make_argv(warm_lc), env=env)
            if wproc.returncode != 0:
                raise RuntimeError(f"Medium compile warmup failed ({label} {opt_mode}):\n{wproc.stderr}")
            shutil.rmtree(warm_lc, ignore_errors=True)

            samples: list[float] = []
            for i in range(compile_runs):
                lc = clean_dir(med_dir / f"{label}_{opt_mode}_c{i}")
                if bin_path.exists():
                    bin_path.unlink()
                proc, elapsed_ms = run_cmd(make_argv(lc), env=env)
                if proc.returncode != 0:
                    raise RuntimeError(f"Medium compile failed ({label} {opt_mode}):\n{proc.stderr}")
                samples.append(elapsed_ms)

            text_bytes = read_elf_text_bytes(bin_path)
            mode_res[label] = {
                "compile_ms_median": round(statistics.median(samples), 2),
                "bin_size_kib": round(bin_path.stat().st_size / 1024.0, 1),
                "text_size_kib": round(text_bytes / 1024.0, 1) if text_bytes is not None else None,
            }
        mode_res["compile_speedup_zest_vs_llvm"] = round(
            mode_res["upstream_llvm"]["compile_ms_median"] / mode_res["zest_ssa"]["compile_ms_median"],
            2,
        )
        results["modes"][opt_mode] = mode_res

    return results


def run_pillar_kernels(
    *,
    zest_exe: Path,
    zest_lib: Path,
    upstream_zig: Path,
    cache_dir: Path,
    tmp_dir: Path,
    quick: bool,
) -> dict[str, Any]:
    work_root = clean_dir(cache_dir / "pillar1_kernels")
    compile_runs = 1 if quick else 3
    warmup_runs = 1
    runtime_runs = 2 if quick else 5

    configs = [
        ("upstream_llvm_ReleaseSafe", upstream_zig, None, "ReleaseSafe", False, False, False),
        ("upstream_llvm_ReleaseFast", upstream_zig, None, "ReleaseFast", False, False, False),
        ("upstream_nollvm_ReleaseSafe", upstream_zig, None, "ReleaseSafe", True, False, True),
        ("zest_ssa_ReleaseSafe", zest_exe, zest_lib, "ReleaseSafe", True, False, False),
        ("zest_ssa_ReleaseFast", zest_exe, zest_lib, "ReleaseFast", True, False, False),
        ("zest_fzest_ReleaseSafe", zest_exe, zest_lib, "ReleaseSafe", True, True, False),
        ("zest_fzest_ReleaseFast", zest_exe, zest_lib, "ReleaseFast", True, True, False),
    ]

    out: dict[str, Any] = {
        "mcpu": "native",
        "compile_cache_policy": "clean local cache, pre-warmed global toolchain cache (compiler_rt)",
        "compile_runs": compile_runs,
        "warmup_runs": warmup_runs,
        "runtime_runs": runtime_runs,
        "configs": {},
        "geomean": {},
        "checksum_parity": False,
    }

    baseline_hashes: dict[str, str] | None = None
    for cid, exe, lib, mode, nollvm, fzest, opt in configs:
        print(f"  [Pillar 1] Running {cid}...", file=sys.stderr, flush=True)
        res = build_and_time_kernels_config(
            config_id=cid,
            compiler=exe,
            zest_lib=lib,
            opt_mode=mode,
            use_nollvm=nollvm,
            use_fzest=fzest,
            work_root=work_root,
            tmp_dir=tmp_dir,
            compile_runs=compile_runs,
            warmup_runs=warmup_runs,
            runtime_runs=runtime_runs,
            optional=opt,
        )
        out["configs"][cid] = res
        if not res["skipped"]:
            if baseline_hashes is None:
                baseline_hashes = res["hashes"]
            elif res["hashes"] != baseline_hashes:
                mismatches = {
                    k: (baseline_hashes[k], res["hashes"][k])
                    for k in KERNEL_ORDER
                    if baseline_hashes[k] != res["hashes"][k]
                }
                raise RuntimeError(f"CHECKSUM MISMATCH in {cid}: {mismatches}")

    out["checksum_parity"] = True
    out["reference_hashes"] = baseline_hashes

    for mode in ("ReleaseSafe", "ReleaseFast"):
        llvm_k = out["configs"][f"upstream_llvm_{mode}"]["kernels_ms"]
        zest_k = out["configs"][f"zest_ssa_{mode}"]["kernels_ms"]
        fzest_k = out["configs"][f"zest_fzest_{mode}"]["kernels_ms"]
        gm_entry: dict[str, Any] = {
            "zest_ssa_vs_llvm": round(geomean([llvm_k[k] / zest_k[k] for k in KERNEL_ORDER]), 3),
            "zest_fzest_vs_llvm": round(geomean([llvm_k[k] / fzest_k[k] for k in KERNEL_ORDER]), 3),
            "zest_fzest_vs_zest_ssa": round(geomean([zest_k[k] / fzest_k[k] for k in KERNEL_ORDER]), 3),
            "compile_speedup_zest_vs_llvm": round(
                out["configs"][f"upstream_llvm_{mode}"]["compile_ms_median"]
                / out["configs"][f"zest_ssa_{mode}"]["compile_ms_median"],
                2,
            ),
            "compile_speedup_fzest_vs_llvm": round(
                out["configs"][f"upstream_llvm_{mode}"]["compile_ms_median"]
                / out["configs"][f"zest_fzest_{mode}"]["compile_ms_median"],
                2,
            ),
        }
        if mode == "ReleaseSafe" and not out["configs"]["upstream_nollvm_ReleaseSafe"].get("skipped"):
            up_nl_k = out["configs"]["upstream_nollvm_ReleaseSafe"]["kernels_ms"]
            gm_entry["upstream_nollvm_vs_llvm"] = round(
                geomean([llvm_k[k] / up_nl_k[k] for k in KERNEL_ORDER]), 3
            )
            gm_entry["zest_ssa_vs_upstream_nollvm"] = round(
                geomean([up_nl_k[k] / zest_k[k] for k in KERNEL_ORDER]), 3
            )
            gm_entry["zest_fzest_vs_upstream_nollvm"] = round(
                geomean([up_nl_k[k] / fzest_k[k] for k in KERNEL_ORDER]), 3
            )
        out["geomean"][mode] = gm_entry

    print("  [Pillar 1] Running medium-scale clean project compile benchmark...", file=sys.stderr, flush=True)
    out["medium_compile"] = run_medium_compile_bench(
        zest_exe=zest_exe,
        zest_lib=zest_lib,
        upstream_zig=upstream_zig,
        work_root=work_root,
        tmp_dir=tmp_dir,
        compile_runs=compile_runs,
    )
    return out


# ---------------------------------------------------------------------------
# Pillar 2: Static Safety Showcase
# ---------------------------------------------------------------------------

def run_pillar_safety(
    *,
    zest_exe: Path,
    zest_lib: Path,
    upstream_zig: Path,
    cache_dir: Path,
    tmp_dir: Path,
) -> dict[str, Any]:
    work_root = clean_dir(cache_dir / "pillar2_safety")
    safety_dir = BENCH_DIR / "safety_showcase"
    up_env = make_env(zest_lib=None, tmp_dir=tmp_dir)
    zest_env = make_env(zest_lib=zest_lib, tmp_dir=tmp_dir)
    up_gcache = clean_dir(work_root / "up_gcache")
    zest_gcache = clean_dir(work_root / "zest_gcache")

    cases_out: list[dict[str, Any]] = []

    for fname, desc, expected_diag in SAFETY_ZIG_CASES:
        src = safety_dir / fname
        print(f"  [Pillar 2] Verifying {fname}...", file=sys.stderr, flush=True)
        up_proc, _ = run_cmd(
            [
                str(upstream_zig),
                "build-obj",
                "-OReleaseSafe",
                "-fno-emit-bin",
                "--cache-dir",
                str(clean_dir(work_root / f"up_{fname}")),
                "--global-cache-dir",
                str(up_gcache),
                str(src),
            ],
            env=up_env,
        )
        if up_proc.returncode != 0:
            raise RuntimeError(
                f"Expected upstream Zig to accept {fname}, but it failed:\n{up_proc.stderr}"
            )

        z_proc, _ = run_cmd(
            [
                str(zest_exe),
                "build-obj",
                "-fzest",
                "-fno-llvm",
                "-fno-emit-bin",
                "--zig-lib-dir",
                str(zest_lib),
                "--cache-dir",
                str(clean_dir(work_root / f"z_{fname}")),
                "--global-cache-dir",
                str(zest_gcache),
                str(src),
            ],
            env=zest_env,
        )
        if z_proc.returncode == 0:
            raise RuntimeError(f"Expected Zest -fzest to reject {fname}, but it compiled!")
        diag = extract_zest_diag(z_proc.stderr)
        if expected_diag not in diag:
            raise RuntimeError(
                f"Expected diagnostic `{expected_diag}` for {fname}, got `{diag}`:\n{z_proc.stderr}"
            )

        cases_out.append({
            "file": fname,
            "description": desc,
            "upstream_zig": "COMPILES (0 errors)",
            "zest": "REJECTED",
            "expected_diagnostic": expected_diag,
            "diagnostic": diag,
        })

    # 08: Zest-specific affine async future leak
    async_leak_src = safety_dir / "08_async_leaked_future.zest"
    print("  [Pillar 2] Verifying 08_async_leaked_future.zest...", file=sys.stderr, flush=True)
    z8_proc, _ = run_cmd(
        [
            str(zest_exe),
            "build-obj",
            "-fno-llvm",
            "-fno-emit-bin",
            "--zig-lib-dir",
            str(zest_lib),
            "--cache-dir",
            str(clean_dir(work_root / "z_08")),
            "--global-cache-dir",
            str(zest_gcache),
            str(async_leak_src),
        ],
        env=zest_env,
    )
    if z8_proc.returncode == 0:
        raise RuntimeError("Expected Zest to reject 08_async_leaked_future.zest, but it compiled!")
    diag8 = extract_zest_diag(z8_proc.stderr)
    if "zest.core.leak" not in diag8:
        raise RuntimeError(f"Expected zest.core.leak for 08_async_leaked_future.zest, got:\n{z8_proc.stderr}")
    cases_out.append({
        "file": "08_async_leaked_future.zest",
        "description": "Leaked affine `std.zest.Future` on error path",
        "upstream_zig": "N/A (.zest)",
        "zest": "REJECTED",
        "expected_diagnostic": "zest.core.leak",
        "diagnostic": diag8,
    })

    # 09: Safe Core Zest counterpart — must compile cleanly AND execute!
    safe_src = safety_dir / "09_safe_zest_counterpart.zest"
    safe_bin = work_root / f"safe_counterpart_bin{EXE_EXT}"
    print("  [Pillar 2] Compiling & running 09_safe_zest_counterpart.zest...", file=sys.stderr, flush=True)
    z9_build, _ = run_cmd(
        [
            str(zest_exe),
            "build-exe",
            "-OReleaseSafe",
            "-fno-llvm",
            "--zig-lib-dir",
            str(zest_lib),
            "--cache-dir",
            str(clean_dir(work_root / "z_09")),
            "--global-cache-dir",
            str(zest_gcache),
            f"-femit-bin={safe_bin}",
            str(safe_src),
        ],
        env=zest_env,
    )
    if z9_build.returncode != 0:
        raise RuntimeError(f"Safe counterpart failed to compile:\n{z9_build.stderr}")
    z9_run, _ = run_cmd([str(safe_bin)], env=zest_env)
    combined9 = (z9_run.stderr + "\n" + z9_run.stdout).strip()
    if z9_run.returncode != 0 or "SAFE_COUNTERPART_OK" not in combined9:
        raise RuntimeError(f"Safe counterpart failed at runtime (exit {z9_run.returncode}):\n{combined9}")

    return {
        "cases": cases_out,
        "safe_counterpart": {
            "file": "09_safe_zest_counterpart.zest",
            "status": "COMPILED & PASSED",
            "output": combined9,
        },
        "bugs_caught_by_upstream": 0,
        "bugs_caught_by_zest": len(cases_out),
    }


# ---------------------------------------------------------------------------
# Pillar 3: Structured Async + SimIo DST + Static Stack Budgets
# ---------------------------------------------------------------------------

def run_pillar_async(
    *,
    zest_exe: Path,
    zest_lib: Path,
    cache_dir: Path,
    tmp_dir: Path,
    quick: bool,
) -> dict[str, Any]:
    work_root = clean_dir(cache_dir / "pillar3_async")
    src = BENCH_DIR / "async_simio_demo.zest"
    bin_path = work_root / f"async_simio_demo{EXE_EXT}"
    env_budget = make_env(
        zest_lib=zest_lib,
        tmp_dir=tmp_dir,
        extra={"ZEST_STACK_BUDGET": "summary"},
    )

    print("  [Pillar 3] Compiling async_simio_demo.zest with ZEST_STACK_BUDGET=summary...", file=sys.stderr, flush=True)
    build_proc, compile_ms = run_cmd(
        [
            str(zest_exe),
            "build-exe",
            "-OReleaseFast",
            "-fno-llvm",
            "--zig-lib-dir",
            str(zest_lib),
            "--cache-dir",
            str(clean_dir(work_root / "cache")),
            "--global-cache-dir",
            str(clean_dir(work_root / "gcache")),
            f"-femit-bin={bin_path}",
            str(src),
        ],
        env=env_budget,
    )
    if build_proc.returncode != 0:
        raise RuntimeError(f"Failed to compile async_simio_demo.zest:\n{build_proc.stderr}")

    stack_budgets: list[dict[str, str]] = []
    for line in build_proc.stderr.splitlines():
        if line.startswith("ZEST_STACK_BUDGET_GRAPH: async_simio_demo."):
            rest = line[len("ZEST_STACK_BUDGET_GRAPH: ") :].strip()
            tokens = rest.split()
            fn_name = tokens[0]
            kv = dict(tok.split("=", 1) for tok in tokens[1:] if "=" in tok)
            stack_budgets.append({
                "function": fn_name,
                "local": kv.get("local", "?"),
                "total": kv.get("total", "?"),
                "depth": kv.get("depth", "?"),
                "rec_stack": kv.get("rec_stack", "?"),
            })
    if not stack_budgets:
        raise RuntimeError(f"No ZEST_STACK_BUDGET_GRAPH lines captured:\n{build_proc.stderr}")

    # Assert transitive call-graph budget on `verifyQuorumEntry` (calls `computeRpcDigest`).
    verify_entry = next(
        (sb for sb in stack_budgets if sb["function"] == "async_simio_demo.verifyQuorumEntry"),
        None,
    )
    if verify_entry is None:
        raise RuntimeError(f"Missing verifyQuorumEntry in ZEST_STACK_BUDGET_GRAPH: {stack_budgets}")
    v_local = parse_byte_value(verify_entry["local"])
    v_total = parse_byte_value(verify_entry["total"])
    v_depth = int(verify_entry["depth"])
    if not (v_total > v_local and v_depth >= 2):
        raise RuntimeError(
            f"Expected transitive stack budget total > local and depth >= 2 for verifyQuorumEntry, got {verify_entry}"
        )

    run_env = make_env(zest_lib=zest_lib, tmp_dir=tmp_dir)
    runs = 1 if quick else 3
    warm_proc, _ = run_cmd([str(bin_path)], env=run_env)
    if warm_proc.returncode != 0:
        raise RuntimeError(f"async_simio_demo warmup failed:\n{warm_proc.stderr}")

    wall_samples_ms: list[float] = []
    parsed: dict[str, str] = {}
    for _ in range(runs):
        proc, wall_ms = run_cmd([str(bin_path)], env=run_env)
        combined = proc.stderr + "\n" + proc.stdout
        if proc.returncode != 0 or "SIMIO_OK" not in combined:
            raise RuntimeError(f"async_simio_demo failed:\n{combined}")
        wall_samples_ms.append(wall_ms)
        for line in combined.splitlines():
            if line.startswith("SIMIO_OK "):
                parsed = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
                break

    seeds = int(parsed["seeds"])
    sim_seconds = int(parsed["sim_seconds"])
    total_fibers = int(parsed["total_fibers"])
    context_switches = int(parsed["context_switches"])
    tasks_canceled = int(parsed["tasks_canceled"])
    committed_ops = int(parsed["committed_ops"])
    peak_stack_bytes = int(parsed["peak_stack_bytes"])
    distinct_traces = int(parsed["distinct_traces"])
    seed42_a = parsed["seed42_a"]
    seed42_b = parsed["seed42_b"]
    seed43 = parsed["seed43"]

    fiber_stack_cap = 32 * 1024
    if seeds != 50 or sim_seconds < 4_320_000:
        raise RuntimeError(f"Unexpected SimIo workload counts: {parsed}")
    if seed42_a != seed42_b or seed42_a == seed43:
        raise RuntimeError(f"SimIo determinism check failed: {parsed}")
    if distinct_traces < 45 or not (0 < peak_stack_bytes <= fiber_stack_cap) or tasks_canceled < 50:
        raise RuntimeError(f"SimIo chaos/watermark invariants failed: {parsed}")

    wall_ms_median = statistics.median(wall_samples_ms)
    sim_hours = sim_seconds / 3600.0
    realtime_speedup = sim_seconds / max(wall_ms_median / 1000.0, 1e-6)

    return {
        "compile_ms": round(compile_ms, 2),
        "wall_ms_median": round(wall_ms_median, 2),
        "seeds": seeds,
        "sim_seconds": sim_seconds,
        "sim_hours": round(sim_hours, 2),
        "realtime_speedup": round(realtime_speedup, 0),
        "total_fibers": total_fibers,
        "context_switches": context_switches,
        "tasks_canceled": tasks_canceled,
        "committed_ops": committed_ops,
        "peak_stack_bytes": peak_stack_bytes,
        "fiber_stack_cap_bytes": fiber_stack_cap,
        "distinct_traces": distinct_traces,
        "seed42_a": seed42_a,
        "seed42_b": seed42_b,
        "seed43": seed43,
        "replay_bit_exact": seed42_a == seed42_b,
        "stack_budgets": stack_budgets,
    }


# ---------------------------------------------------------------------------
# Pillar 4: C++20 -> Idiomatic Zig Translation Demo
# ---------------------------------------------------------------------------

def parse_geometry_checksum(output: str) -> str:
    for line in output.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "GEOMETRY_CHECKSUM":
            return parts[1]
    raise RuntimeError(f"Missing GEOMETRY_CHECKSUM in output:\n{output}")


def run_pillar_cpp(
    *,
    zest_exe: Path,
    zest_lib: Path,
    upstream_zig: Path,
    cache_dir: Path,
    tmp_dir: Path,
) -> dict[str, Any]:
    work_root = clean_dir(cache_dir / "pillar4_cpp")
    demo_dir = BENCH_DIR / "translate_cpp_demo"
    cpp_src = demo_dir / "geometry_engine.cpp"
    cpp_driver = demo_dir / "cpp_driver.cpp"
    zig_driver = demo_dir / "zig_driver.zig"
    emitted_zig = work_root / "geometry_engine.zig"

    up_env = make_env(zest_lib=None, tmp_dir=tmp_dir)
    zest_env = make_env(zest_lib=zest_lib, tmp_dir=tmp_dir)

    # 1. Confirm upstream `zig translate-c` rejects C++20.
    print("  [Pillar 4] Confirming upstream `zig translate-c` rejects C++20...", file=sys.stderr, flush=True)
    tc_proc, _ = run_cmd(
        [
            str(upstream_zig),
            "translate-c",
            "--cache-dir",
            str(clean_dir(work_root / "tc_cache")),
            "--global-cache-dir",
            str(clean_dir(work_root / "tc_gcache")),
            str(cpp_src),
        ],
        env=up_env,
    )
    if tc_proc.returncode == 0:
        raise RuntimeError("Unexpected: upstream `zig translate-c` succeeded on C++20 file!")

    # 2. Pre-warm the isolated `translate-cpp` tool + C++ header cache once on a
    #    tiny dummy file (without touching ~/.cache/zig), then time translating `geometry_engine.cpp`.
    print("  [Pillar 4] Running Zest `zig translate-cpp`...", file=sys.stderr, flush=True)
    tcpp_gcache = clean_dir(work_root / "tcpp_gcache")
    tcpp_warm_src = work_root / "tcpp_warm.cpp"
    tcpp_warm_src.write_text("int warm_fn(int x) { return x + 1; }\n", encoding="utf-8")
    tcpp_warm_out = work_root / "tcpp_warm.zig"
    tcpp_warm_env = make_env(
        zest_lib=zest_lib,
        tmp_dir=tmp_dir,
        extra={
            "ZIG_LOCAL_CACHE_DIR": str(clean_dir(work_root / "tcpp_warm_lcache")),
            "ZIG_GLOBAL_CACHE_DIR": str(tcpp_gcache),
        },
    )
    tw_proc, _ = run_cmd(
        [
            str(zest_exe),
            "translate-cpp",
            "--zig-exe",
            str(upstream_zig),
            "--std=c++20",
            "-o",
            str(tcpp_warm_out),
            str(tcpp_warm_src),
        ],
        env=tcpp_warm_env,
    )
    if tw_proc.returncode != 0:
        raise RuntimeError(f"translate-cpp cache warmup failed:\n{tw_proc.stderr}")

    tcpp_env = make_env(
        zest_lib=zest_lib,
        tmp_dir=tmp_dir,
        extra={
            "ZIG_LOCAL_CACHE_DIR": str(clean_dir(work_root / "tcpp_lcache")),
            "ZIG_GLOBAL_CACHE_DIR": str(tcpp_gcache),
        },
    )
    tcpp_proc, translate_ms = run_cmd(
        [
            str(zest_exe),
            "translate-cpp",
            "--zig-exe",
            str(upstream_zig),
            "--std=c++20",
            "-o",
            str(emitted_zig),
            str(cpp_src),
        ],
        env=tcpp_env,
    )
    if tcpp_proc.returncode != 0 or not emitted_zig.exists():
        raise RuntimeError(f"translate-cpp failed:\n{tcpp_proc.stderr}")

    emitted_text = emitted_zig.read_text(encoding="utf-8")
    emitted_loc = len(emitted_text.splitlines())
    cpp_loc = len(cpp_src.read_text(encoding="utf-8").splitlines())
    todo_count = emitted_text.count("TODO")
    has_comptime_generic = "pub fn Vec2(comptime T: type) type" in emitted_text
    has_vtable = "pub const VTable = struct" in emitted_text
    has_defer = "defer a1.deinit();" in emitted_text

    # 3. Verify `zig ast-check` on emitted Zig.
    ast_proc, _ = run_cmd([str(zest_exe), "ast-check", str(emitted_zig)], env=zest_env)
    if ast_proc.returncode != 0:
        raise RuntimeError(f"zig ast-check failed on translated Zig:\n{ast_proc.stderr}")

    # 4. Pre-warm C++ toolchain global cache (libc++/libc++abi/libunwind), then time clean local compile.
    print("  [Pillar 4] Pre-warming C++ toolchain cache & compiling C++20 reference...", file=sys.stderr, flush=True)
    cpp_gcache = clean_dir(work_root / "cpp_gcache")
    cpp_warm_src = work_root / "cpp_warm.cpp"
    cpp_warm_src.write_text(
        "#include <algorithm>\n#include <cstdio>\n#include <map>\n#include <string>\n#include <vector>\n"
        "int main(){ std::vector<int> v{3,1,2}; std::sort(v.begin(), v.end()); std::map<int,int> m; m[1]=v[0]; "
        "std::string s = \"ok\"; return static_cast<int>(m.size() + s.size()) - 3; }\n",
        encoding="utf-8",
    )
    cpp_warm_bin = work_root / f"cpp_warm_bin{EXE_EXT}"
    cpp_warm_lcache = clean_dir(work_root / "cpp_warm_lcache")
    cpp_warm_env = make_env(
        zest_lib=None,
        tmp_dir=tmp_dir,
        extra={
            "ZIG_LOCAL_CACHE_DIR": str(cpp_warm_lcache),
            "ZIG_GLOBAL_CACHE_DIR": str(cpp_gcache),
        },
    )
    cw_proc, _ = run_cmd(
        [str(upstream_zig), "c++", "-std=c++20", "-O2", str(cpp_warm_src), "-o", str(cpp_warm_bin)],
        env=cpp_warm_env,
    )
    if cw_proc.returncode != 0:
        raise RuntimeError(f"C++ toolchain cache warmup failed:\n{cw_proc.stderr}")
    shutil.rmtree(cpp_warm_lcache, ignore_errors=True)

    cpp_bin = work_root / f"cpp_ref_bin{EXE_EXT}"
    cpp_env = make_env(
        zest_lib=None,
        tmp_dir=tmp_dir,
        extra={
            "ZIG_LOCAL_CACHE_DIR": str(clean_dir(work_root / "cpp_lcache")),
            "ZIG_GLOBAL_CACHE_DIR": str(cpp_gcache),
        },
    )
    cpp_build, cpp_compile_ms = run_cmd(
        [
            str(upstream_zig),
            "c++",
            "-std=c++20",
            "-O2",
            f"-I{demo_dir}",
            str(cpp_driver),
            "-o",
            str(cpp_bin),
        ],
        env=cpp_env,
    )
    if cpp_build.returncode != 0:
        raise RuntimeError(f"C++ reference compile failed:\n{cpp_build.stderr}")
    cpp_run, _ = run_cmd([str(cpp_bin)], env=cpp_env)
    if cpp_run.returncode != 0:
        raise RuntimeError(f"C++ reference run failed:\n{cpp_run.stderr}")
    cpp_checksum = parse_geometry_checksum(cpp_run.stdout + "\n" + cpp_run.stderr)

    # 5. Pre-warm Zest global cache (libcompiler_rt.a), then time clean local compile of translated Zig.
    print("  [Pillar 4] Pre-warming Zest toolchain cache & compiling translated Zig...", file=sys.stderr, flush=True)
    zig_gcache = clean_dir(work_root / "zig_gcache")
    zig_warm_src = work_root / "zig_warm.zig"
    zig_warm_src.write_text('const std = @import("std"); pub fn main() void { std.mem.doNotOptimizeAway(@as(u64, 1)); }\n', encoding="utf-8")
    zig_warm_bin = work_root / f"zig_warm_bin{EXE_EXT}"
    zig_warm_lcache = clean_dir(work_root / "zig_warm_lcache")
    zw_proc, _ = run_cmd(
        [
            str(zest_exe),
            "build-exe",
            "-OReleaseFast",
            "-fno-llvm",
            "-lc",
            "--zig-lib-dir",
            str(zest_lib),
            "--cache-dir",
            str(zig_warm_lcache),
            "--global-cache-dir",
            str(zig_gcache),
            f"-femit-bin={zig_warm_bin}",
            str(zig_warm_src),
        ],
        env=zest_env,
    )
    if zw_proc.returncode != 0:
        raise RuntimeError(f"Zest toolchain cache warmup failed:\n{zw_proc.stderr}")
    shutil.rmtree(zig_warm_lcache, ignore_errors=True)

    zig_bin = work_root / f"zig_translated_bin{EXE_EXT}"
    zig_build, zig_compile_ms = run_cmd(
        [
            str(zest_exe),
            "build-exe",
            "-OReleaseFast",
            "-fno-llvm",
            "-lc",
            "--zig-lib-dir",
            str(zest_lib),
            "--cache-dir",
            str(clean_dir(work_root / "zig_cache")),
            "--global-cache-dir",
            str(zig_gcache),
            f"-femit-bin={zig_bin}",
            "--dep",
            "geometry_engine",
            f"-Mroot={zig_driver}",
            f"-Mgeometry_engine={emitted_zig}",
        ],
        env=zest_env,
    )
    if zig_build.returncode != 0:
        raise RuntimeError(f"Translated Zig compile failed:\n{zig_build.stderr}")
    zig_run, _ = run_cmd([str(zig_bin)], env=zest_env)
    if zig_run.returncode != 0:
        raise RuntimeError(f"Translated Zig run failed:\n{zig_run.stderr}")
    zig_checksum = parse_geometry_checksum(zig_run.stdout + "\n" + zig_run.stderr)

    if cpp_checksum != zig_checksum:
        raise RuntimeError(f"C++ vs Zig checksum mismatch: C++={cpp_checksum} vs Zig={zig_checksum}")
    if todo_count != 0:
        raise RuntimeError(f"Expected 0 TODOs in translated Zig, got {todo_count}")
    if not (has_comptime_generic and has_vtable and has_defer):
        raise RuntimeError(
            f"Missing expected idiomatic Zig lowering: generic={has_comptime_generic}, "
            f"vtable={has_vtable}, defer={has_defer}"
        )

    return {
        "source_cpp": "benchmarks/translate_cpp_demo/geometry_engine.cpp",
        "cpp_loc": cpp_loc,
        "upstream_translate_c_rejected": tc_proc.returncode != 0,
        "translate_ms": round(translate_ms, 2),
        "emitted_zig_loc": emitted_loc,
        "todo_count": todo_count,
        "ast_check_passed": True,
        "features_verified": {
            "comptime_generic_Vec2": has_comptime_generic,
            "vtable_Shape": has_vtable,
            "raii_defer": has_defer,
        },
        "compile_cache_policy": "clean project compile (pre-warmed global toolchain cache)",
        "cpp_compile_ms": round(cpp_compile_ms, 2),
        "zig_compile_ms": round(zig_compile_ms, 2),
        "cpp_checksum": cpp_checksum,
        "zig_checksum": zig_checksum,
        "bit_exact_parity": cpp_checksum == zig_checksum,
    }


# ---------------------------------------------------------------------------
# Markdown Report Formatting
# ---------------------------------------------------------------------------

def fmt_opt_kib(val: float | None) -> str:
    return f"{val:.1f}" if val is not None else "n/a"


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = report["meta"]
    host = meta["host"]
    ram_str = f", {host['ram_gib']} GiB RAM" if host.get("ram_gib") else ""

    lines.append("# Zest vs Upstream Zig 0.17.1 — 4-Pillar Benchmark & Demo Report")
    lines.append("")
    lines.append("## Environment")
    lines.append("")
    lines.append(f"- **CPU:** {host['cpu_model']} ({host['cpu_cores']} logical cores{ram_str})")
    lines.append(f"- **OS:** {host['os']} (`{host['arch']}`)")
    lines.append(f"- **Target CPU flag:** `-mcpu=native` (identical across all Pillar 1 compilers)")
    lines.append(f"- **Zest:** `{meta['zest_version']}` (`ZestSSA` `-fno-llvm` backend)")
    lines.append(f"- **Upstream Zig:** `{meta['upstream_zig_version']}` (`LLVM` + `-fno-llvm` self-hosted)")
    lines.append(f"- **Mode:** `{'quick' if meta['quick'] else 'full'}`")
    lines.append("")

    if "kernels" in report["pillars"]:
        p1 = report["pillars"]["kernels"]
        cfgs = p1["configs"]
        lines.append("## Pillar 1: Clean Project Compile Time, Binary / `.text` Size & 10-Kernel Pure-Compute Runtime")
        lines.append("")
        lines.append(
            f"Identical source code (`benchmarks/kernels.zig` + `benchmarks/kernels_core.zig`, `-mcpu=native`). "
            f"Compile times measure clean local-cache project compiles with a pre-warmed global toolchain cache (`compiler_rt`, "
            f"median of {p1['compile_runs']} build(s)). Runtime measures pure compute (allocations/init/free outside the timed window; "
            f"median of {p1['runtime_runs']} run(s) after {p1['warmup_runs']} warmup). "
            f"**10/10 kernel checksum parity:** `{'PASS' if p1['checksum_parity'] else 'FAIL'}`."
        )
        lines.append("")
        lines.append(
            "> **Methodology disclosure (`LoopVectorization`):** Upstream Zig 0.17.1 ships with LLVM `LoopVectorization = false` "
            "(`llvm/llvm-project#186922`), whereas ZestSSA enables AVX2 loop vectorization out of the box. "
            "Accordingly, `ZestSSA` vs `LLVM` reflects out-of-the-box Zig 0.17.1 codegen (including loop vectorization on `saxpy_f32`/`matmul_f64`), "
            "while `Zest -fzest` vs `ZestSSA` isolates the incremental impact of static Core Zest `noalias`/immutability proofs."
        )
        lines.append("")
        lines.append("### Clean Project Compile Time (Warm Toolchain Cache), `-fstrip` Size & `.text` Code Size")
        lines.append("")
        lines.append("| Compiler Configuration | Opt Mode | Clean Compile (ms) | Speedup vs LLVM | `-fstrip` Size (KiB) | `.text` Size (KiB) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        summary_rows = [
            ("Upstream Zig (`LLVM`)", "ReleaseSafe", "upstream_llvm_ReleaseSafe"),
            ("Upstream Zig (`-fno-llvm`)", "ReleaseSafe", "upstream_nollvm_ReleaseSafe"),
            ("Zest (`ZestSSA`)", "ReleaseSafe", "zest_ssa_ReleaseSafe"),
            ("Zest (`-fzest` + `ZestSSA`)", "ReleaseSafe", "zest_fzest_ReleaseSafe"),
            ("Upstream Zig (`LLVM`)", "ReleaseFast", "upstream_llvm_ReleaseFast"),
            ("Zest (`ZestSSA`)", "ReleaseFast", "zest_ssa_ReleaseFast"),
            ("Zest (`-fzest` + `ZestSSA`)", "ReleaseFast", "zest_fzest_ReleaseFast"),
        ]
        for label, mode, cid in summary_rows:
            c = cfgs[cid]
            if c.get("skipped"):
                lines.append(f"| {label} | `{mode}` | *skipped* | — | — | — |")
                continue
            llvm_ms = cfgs[f"upstream_llvm_{mode}"]["compile_ms_median"]
            sp = llvm_ms / c["compile_ms_median"]
            lines.append(
                f"| {label} | `{mode}` | {c['compile_ms_median']:.1f} | **{sp:.2f}×** | "
                f"{c['bin_size_kib']:.1f} | {fmt_opt_kib(c.get('text_size_kib'))} |"
            )
        lines.append("")

        med = p1.get("medium_compile", {})
        if not med.get("skipped"):
            lines.append(f"### Medium-Scale Clean Project Compile (`{med['source']}`, {med['loc']} LOC, warm toolchain cache)")
            lines.append("")
            lines.append("| Opt Mode | Upstream LLVM (ms) | Zest ZestSSA (ms) | Compile Speedup | LLVM `-fstrip` / `.text` (KiB) | Zest `-fstrip` / `.text` (KiB) |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for mode in ("ReleaseSafe", "ReleaseFast"):
                m = med["modes"][mode]
                u = m["upstream_llvm"]
                z = m["zest_ssa"]
                lines.append(
                    f"| `{mode}` | {u['compile_ms_median']:.1f} | {z['compile_ms_median']:.1f} | "
                    f"**{m['compile_speedup_zest_vs_llvm']:.2f}×** | "
                    f"{u['bin_size_kib']:.1f} / {fmt_opt_kib(u.get('text_size_kib'))} | "
                    f"{z['bin_size_kib']:.1f} / {fmt_opt_kib(z.get('text_size_kib'))} |"
                )
            lines.append("")

        for mode in ("ReleaseSafe", "ReleaseFast"):
            lines.append(f"### Per-Kernel Pure-Compute Runtime — `{mode}` (median ms; >1.00× = Zest faster)")
            lines.append("")
            has_up_nollvm = mode == "ReleaseSafe" and not cfgs["upstream_nollvm_ReleaseSafe"].get("skipped")
            if has_up_nollvm:
                lines.append(
                    "| Kernel | LLVM (ms) | Upstream `-fno-llvm` (ms) | ZestSSA (ms) | Zest `-fzest` (ms) | ZestSSA vs LLVM | `-fzest` vs LLVM |"
                )
                lines.append("|---|---:|---:|---:|---:|---:|---:|")
            else:
                lines.append(
                    "| Kernel | LLVM (ms) | ZestSSA (ms) | Zest `-fzest` (ms) | ZestSSA vs LLVM | `-fzest` vs LLVM |"
                )
                lines.append("|---|---:|---:|---:|---:|---:|")

            llvm_k = cfgs[f"upstream_llvm_{mode}"]["kernels_ms"]
            zest_k = cfgs[f"zest_ssa_{mode}"]["kernels_ms"]
            fzest_k = cfgs[f"zest_fzest_{mode}"]["kernels_ms"]
            for k in KERNEL_ORDER:
                sp_z = llvm_k[k] / zest_k[k]
                sp_fz = llvm_k[k] / fzest_k[k]
                if has_up_nollvm:
                    up_nl = cfgs["upstream_nollvm_ReleaseSafe"]["kernels_ms"][k]
                    lines.append(
                        f"| `{k}` | {llvm_k[k]:.2f} | {up_nl:.2f} | {zest_k[k]:.2f} | {fzest_k[k]:.2f} | {sp_z:.2f}× | {sp_fz:.2f}× |"
                    )
                else:
                    lines.append(
                        f"| `{k}` | {llvm_k[k]:.2f} | {zest_k[k]:.2f} | {fzest_k[k]:.2f} | {sp_z:.2f}× | {sp_fz:.2f}× |"
                    )
            gm = p1["geomean"][mode]
            if has_up_nollvm:
                up_nl_vs_llvm = gm["upstream_nollvm_vs_llvm"]
                lines.append(
                    f"| **Geomean vs LLVM (10 kernels)** | 1.00× | {up_nl_vs_llvm:.2f}× | — | — | **{gm['zest_ssa_vs_llvm']:.2f}×** | **{gm['zest_fzest_vs_llvm']:.2f}×** |"
                )
                lines.append(
                    f"| **Geomean vs Upstream `-fno-llvm`** | — | 1.00× | **{gm['zest_ssa_vs_upstream_nollvm']:.2f}×** | **{gm['zest_fzest_vs_upstream_nollvm']:.2f}×** | — | — |"
                )
            else:
                lines.append(
                    f"| **Geomean vs LLVM (10 kernels)** | 1.00× | — | — | **{gm['zest_ssa_vs_llvm']:.2f}×** | **{gm['zest_fzest_vs_llvm']:.2f}×** |"
                )
            lines.append("")

    if "safety" in report["pillars"]:
        p2 = report["pillars"]["safety"]
        lines.append("## Pillar 2: Static Memory, Aliasing, Data-Race & Async Safety Showcase")
        lines.append("")
        lines.append(
            f"- **Upstream Zig 0.17.1 (`ReleaseSafe`) bugs caught statically:** {p2['bugs_caught_by_upstream']} / 7"
        )
        lines.append(
            f"- **Zest (`-fzest` / `.zest`) bugs caught statically:** **{p2['bugs_caught_by_zest']} / {len(p2['cases'])}**"
        )
        lines.append(
            f"- **Idiomatic Safe Counterpart (`{p2['safe_counterpart']['file']}`):** `{p2['safe_counterpart']['status']}` (`{p2['safe_counterpart']['output']}`)"
        )
        lines.append("")
        lines.append("| Case | Bug Class | Upstream Zig 0.17.1 | Zest | Zest Compile-Time Diagnostic |")
        lines.append("|---|---|---|---|---|")
        for c in p2["cases"]:
            diag_short = c["diagnostic"].split(":", 1)[0]
            lines.append(
                f"| `{c['file']}` | {c['description']} | {c['upstream_zig']} | **{c['zest']}** | `{diag_short}` |"
            )
        lines.append("")

    if "async" in report["pillars"]:
        p3 = report["pillars"]["async"]
        lines.append("## Pillar 3: Structured Async + `SimIo` DST + Static Stack Budgets")
        lines.append("")
        lines.append("| Metric | Measured Value |")
        lines.append("|---|---|")
        lines.append(f"| Chaos seeds simulated | **{p3['seeds']}** ({p3['distinct_traces']}/{p3['seeds']} distinct traces, exact commutative state checksum verified on all 50 seeds) |")
        lines.append(f"| Total virtual time simulated | **{p3['sim_hours']:,.1f} hours** ({p3['sim_seconds']:,} s) |")
        lines.append(f"| Real wall-clock runtime | **{p3['wall_ms_median']:.2f} ms** |")
        lines.append(f"| Time-compression speedup | **{p3['realtime_speedup']:,.0f}× real time** |")
        lines.append(f"| Cooperative fibers / context switches | {p3['total_fibers']:,} fibers / {p3['context_switches']:,} switches ({p3['tasks_canceled']} canceled) |")
        lines.append(f"| Runtime peak fiber stack watermark (`PROT_NONE` guard pages, 32 KiB cap) | **{p3['peak_stack_bytes']:,} B ({p3['peak_stack_bytes'] / 1024.0:.2f} KiB)** |")
        lines.append(f"| Replay determinism (`seed=42` A == B, != `seed=43`) | **PASS** (`{p3['seed42_a']}` == `{p3['seed42_b']}`, seed 43 = `{p3['seed43']}`) |")
        lines.append("")
        lines.append("### Compile-Time Transitive Call-Graph Stack Budgets (`ZEST_STACK_BUDGET=summary`)")
        lines.append("")
        lines.append(
            "*(Note: `ZEST_STACK_BUDGET_GRAPH` bounds the ZestSSA-compiled worker helpers statically, "
            "while the `0xA5` runtime watermark above measures the full cooperative fiber stack including `SimIo` runtime frames.)*"
        )
        lines.append("")
        lines.append("| Function | Local Frame | Transitive Total | Call Depth | Recommended Stack |")
        lines.append("|---|---:|---:|---:|---:|")
        for sb in p3["stack_budgets"]:
            lines.append(
                f"| `{sb['function']}` | {sb['local']} | {sb['total']} | {sb['depth']} | {sb['rec_stack']} |"
            )
        lines.append("")

    if "cpp" in report["pillars"]:
        p4 = report["pillars"]["cpp"]
        lines.append("## Pillar 4: C++20 -> Idiomatic Zig Translation (`zig translate-cpp`)")
        lines.append("")
        lines.append("| Check | Result |")
        lines.append("|---|---|")
        lines.append(f"| Input C++20 source | `{p4['source_cpp']}` ({p4['cpp_loc']} LOC: templates, operators, VTable, RAII, STL `vector`/`map`/`string`/`sort`+lambda) |")
        lines.append(f"| Upstream `zig translate-c` on C++20 | **Rejected** (C-only) |")
        lines.append(f"| Zest `zig translate-cpp` time & output | **{p4['translate_ms']:.1f} ms**, {p4['emitted_zig_loc']} Zig LOC, **{p4['todo_count']} TODOs** |")
        lines.append(f"| `zig ast-check` on emitted Zig | **PASS** |")
        lines.append(f"| C++20 reference (`zig c++ -O2`) checksum | `{p4['cpp_checksum']}` (clean project compile, warm toolchain cache: {p4['cpp_compile_ms']:.1f} ms) |")
        lines.append(f"| Translated Zig (`ZestSSA ReleaseFast`) checksum | `{p4['zig_checksum']}` (clean project compile, warm toolchain cache: {p4['zig_compile_ms']:.1f} ms) |")
        lines.append(f"| Bit-exact runtime parity | **{'PASS' if p4['bit_exact_parity'] else 'FAIL'}** |")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Zest vs Upstream Zig 0.17.1 4-pillar benchmark & demo showcase.",
    )
    parser.add_argument(
        "--zest",
        type=Path,
        default=REPO_ROOT / "zig-out" / "bin" / f"zig{EXE_EXT}",
        help="Path to Zest compiler binary (default: ./zig-out/bin/zig)",
    )
    parser.add_argument(
        "--zest-lib",
        type=Path,
        default=REPO_ROOT / "lib",
        help="Path to Zest lib directory (default: ./lib)",
    )
    parser.add_argument(
        "--upstream-zig",
        type=Path,
        default=None,
        help="Path to upstream Zig 0.17.1 binary (default: auto-discovered `zig` in PATH when required)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO_ROOT / ".zig-cache" / "bench-work",
        help="Working directory for caches and build outputs (default: ./.zig-cache/bench-work)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast verification mode (fewer iterations for CI/quick checks)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["kernels", "safety", "async", "cpp"],
        default=None,
        help="Run only selected pillar(s)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Write JSON results to this path")
    parser.add_argument("--md-out", type=Path, default=None, help="Write Markdown report to this path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    zest_exe = args.zest.resolve()
    zest_lib = args.zest_lib.resolve()
    if not zest_exe.is_file():
        print(f"ERROR: Zest binary not found at {zest_exe}. Pass --zest <path>.", file=sys.stderr)
        return 2
    if not zest_lib.is_dir():
        print(f"ERROR: Zest lib directory not found at {zest_lib}. Pass --zest-lib <path>.", file=sys.stderr)
        return 2

    selected = args.only if args.only else ["kernels", "safety", "async", "cpp"]
    needs_upstream = bool({"kernels", "safety", "cpp"} & set(selected))

    upstream_zig: Path | None = None
    if needs_upstream:
        if args.upstream_zig is not None:
            upstream_zig = args.upstream_zig.resolve()
        else:
            found = shutil.which("zig")
            if not found:
                print("ERROR: Upstream `zig` not found in PATH. Pass --upstream-zig <path>.", file=sys.stderr)
                return 2
            upstream_zig = Path(found).resolve()
        if not upstream_zig.is_file():
            print(f"ERROR: Upstream Zig binary not found at {upstream_zig}.", file=sys.stderr)
            return 2

    cache_dir = args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = clean_dir(cache_dir / "tmp")

    zest_version = get_version(zest_exe, make_env(zest_lib=zest_lib, tmp_dir=tmp_dir))
    upstream_version = (
        get_version(upstream_zig, make_env(zest_lib=None, tmp_dir=tmp_dir))
        if upstream_zig is not None
        else "not required (--only async)"
    )

    report: dict[str, Any] = {
        "meta": {
            "host": detect_host_info(),
            "mcpu": "native",
            "zest_version": zest_version,
            "upstream_zig_version": upstream_version,
            "quick": args.quick,
            "pillars": selected,
        },
        "pillars": {},
    }

    if "kernels" in selected:
        assert upstream_zig is not None
        report["pillars"]["kernels"] = run_pillar_kernels(
            zest_exe=zest_exe,
            zest_lib=zest_lib,
            upstream_zig=upstream_zig,
            cache_dir=cache_dir,
            tmp_dir=tmp_dir,
            quick=args.quick,
        )
    if "safety" in selected:
        assert upstream_zig is not None
        report["pillars"]["safety"] = run_pillar_safety(
            zest_exe=zest_exe,
            zest_lib=zest_lib,
            upstream_zig=upstream_zig,
            cache_dir=cache_dir,
            tmp_dir=tmp_dir,
        )
    if "async" in selected:
        report["pillars"]["async"] = run_pillar_async(
            zest_exe=zest_exe,
            zest_lib=zest_lib,
            cache_dir=cache_dir,
            tmp_dir=tmp_dir,
            quick=args.quick,
        )
    if "cpp" in selected:
        assert upstream_zig is not None
        report["pillars"]["cpp"] = run_pillar_cpp(
            zest_exe=zest_exe,
            zest_lib=zest_lib,
            upstream_zig=upstream_zig,
            cache_dir=cache_dir,
            tmp_dir=tmp_dir,
        )

    md = render_markdown(report)
    print(md)

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n", encoding="utf-8")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
