#!/usr/bin/env python3
"""
winnow_vs_llvm.py — Reproducible real-world ZestSSA vs Zig+LLVM (-Ofast) benchmark.

Compiles the 50k-LOC Winnow C++->Zest compiler in ReleaseFast using both:
  1. Zest (pure ZestSSA, zero LLVM)
  2. Upstream Zig + LLVM (-Ofast)

Then measures and records:
  - Build time (warm or cold), binary size, and defined .dynsym count (catching
    compiler_rt ELF visibility regressions like bcmp/memcpy interposition).
  - Single-threaded (-j 1, median of N runs) translation time on hb-static.cc
    and hb-subset.cc (low-noise micro-macro benchmark).
  - Multi-core (-j 6) full-library translation across 177 real C++ TUs
    (harfbuzz + libtesseract).
  - Appends a JSONL record to benchmarks/winnow_vs_llvm_history.jsonl and prints
    the delta against the previous recorded commit so speed changes are tracked
    across ZestSSA commits.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ZEST_ROOT = Path("/home/phil/git/zest")
WINNOW_ROOT = Path("/home/phil/git/winnow")
NATIVE_ROOT = Path("/home/phil/git/fp/platform/native")
DEFAULT_ZEST_BIN = ZEST_ROOT / "zig-out" / "bin" / "zig"
DEFAULT_WORK_DIR = Path("/home/phil/scratch/zest-work/winnow-bench")
DEFAULT_HISTORY = ZEST_ROOT / "benchmarks" / "winnow_vs_llvm_history.jsonl"

LEAKED_CRT_SYMS = {"bcmp", "memcpy", "memmove", "memset", "memcmp", "strlen"}


def git_rev(repo: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return f"{out}-dirty" if dirty else out
    except Exception:
        return "unknown"


def inspect_dynsym(bin_path: Path) -> tuple[int, list[str]]:
    """Returns (defined_dynsym_count, leaked_compiler_rt_symbols)."""
    out = subprocess.check_output(["nm", "-D", "--defined-only", str(bin_path)], text=True)
    defined = 0
    leaked: list[str] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            defined += 1
            sym = parts[-1].split("@")[0]
            if sym in LEAKED_CRT_SYMS:
                leaked.append(sym)
    return defined, sorted(leaked)


def build_winnow(
    compiler: str,
    jobs: int,
    dest_bin: Path,
    cold_cache_dir: Path | None,
) -> float:
    cmd = [compiler, "build", f"-j{jobs}", "-Doptimize=ReleaseFast"]
    if cold_cache_dir is not None:
        if cold_cache_dir.exists():
            shutil.rmtree(cold_cache_dir)
        cmd.extend(["--cache-dir", str(cold_cache_dir)])
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(WINNOW_ROOT), capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Build failed ({compiler}):\n{res.stderr[:1000]}")
    shutil.copy2(WINNOW_ROOT / "zig-out" / "bin" / "winnow", dest_bin)
    return dt


def bench_single_tu(
    bin_path: Path,
    cc_path: Path,
    out_dir: Path,
    runs: int,
) -> dict:
    times: list[float] = []
    for _ in range(runs):
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        res = subprocess.run(
            [str(bin_path), "--compile-commands", str(cc_path), "--out-dir", str(out_dir), "-j", "1"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            raise RuntimeError(f"winnow failed on {cc_path}: {res.stderr[:400]}")
        times.append(dt)
    return {
        "median_s": round(statistics.median(times), 4),
        "min_s": round(min(times), 4),
        "runs_s": [round(t, 4) for t in times],
    }


def bench_libs(
    bin_path: Path,
    libs: list[str],
    out_dir: Path,
    jobs: int,
) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_lib: dict[str, float] = {}
    total = 0.0
    for lib in libs:
        cc = NATIVE_ROOT / lib / "build-relwithdebinfo-x86_64-linux-gnu" / "compile_commands.json"
        if not cc.exists():
            raise FileNotFoundError(f"Missing compile_commands.json for {lib}: {cc}")
        lib_out = out_dir / lib
        lib_out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        res = subprocess.run(
            [
                str(bin_path),
                "--compile-commands",
                str(cc),
                "--out-dir",
                str(lib_out),
                "-j",
                str(jobs),
                "--keep-going",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            raise RuntimeError(f"winnow failed on {lib}: {res.stderr[:400]}")
        per_lib[lib] = round(dt, 4)
        total += dt
    return {"total_s": round(total, 4), "per_lib_s": per_lib}


def pct_delta(zest_val: float, llvm_val: float) -> float:
    return round(((zest_val - llvm_val) / llvm_val) * 100.0, 2) if llvm_val > 0 else 0.0


def load_last_history(history_path: Path) -> dict | None:
    if not history_path.exists():
        return None
    lines = [l for l in history_path.read_text().splitlines() if l.strip()]
    if not lines:
        return None
    return json.loads(lines[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark ZestSSA vs Zig+LLVM on Winnow")
    ap.add_argument("--zest-bin", default=str(DEFAULT_ZEST_BIN))
    ap.add_argument("--zig-bin", default="zig")
    ap.add_argument("--jobs", "-j", type=int, default=6)
    ap.add_argument("--runs", type=int, default=3, help="Runs per single-TU benchmark (median reported)")
    ap.add_argument("--single", default="hb-static.cc,hb-subset.cc", help="Comma-separated harfbuzz single TUs")
    ap.add_argument("--libs", default="harfbuzz,libtesseract", help="Comma-separated platform/native libs")
    ap.add_argument("--cold-build", action="store_true", help="Use fresh local cache dirs to time cold builds")
    ap.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    ap.add_argument("--history", default=str(DEFAULT_HISTORY))
    ap.add_argument("--no-save", action="store_true", help="Do not append result to history JSONL")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    history_path = Path(args.history)
    prev = load_last_history(history_path)

    zest_bin_out = work_dir / "winnow-zestssa"
    llvm_bin_out = work_dir / "winnow-llvm"

    print(f"Building winnow (ReleaseFast, -j{args.jobs}, cold={args.cold_build})...")
    zest_build_s = build_winnow(
        args.zest_bin,
        args.jobs,
        zest_bin_out,
        (work_dir / "cache-zest") if args.cold_build else None,
    )
    llvm_build_s = build_winnow(
        args.zig_bin,
        args.jobs,
        llvm_bin_out,
        (work_dir / "cache-llvm") if args.cold_build else None,
    )
    # Restore ZestSSA binary as default zig-out/bin/winnow
    shutil.copy2(zest_bin_out, WINNOW_ROOT / "zig-out" / "bin" / "winnow")

    zest_dynsym, zest_leaked = inspect_dynsym(zest_bin_out)
    llvm_dynsym, llvm_leaked = inspect_dynsym(llvm_bin_out)

    # Prepare 1-entry compile_commands.json for single-TU benchmarks
    hb_cc = json.loads(
        (NATIVE_ROOT / "harfbuzz" / "build-relwithdebinfo-x86_64-linux-gnu" / "compile_commands.json").read_text()
    )
    single_targets = [s.strip() for s in args.single.split(",") if s.strip()]
    single_results: dict[str, dict] = {}
    for tu in single_targets:
        entries = [e for e in hb_cc if e["file"].endswith(tu)]
        if not entries:
            raise ValueError(f"TU not found in harfbuzz compile_commands.json: {tu}")
        cc_one = work_dir / f"cc_{tu}.json"
        cc_one.write_text(json.dumps(entries[:1]))
        print(f"Benchmarking single TU {tu} ({args.runs} runs, -j 1)...")
        z_res = bench_single_tu(zest_bin_out, cc_one, work_dir / f"out-z-{tu}", args.runs)
        l_res = bench_single_tu(llvm_bin_out, cc_one, work_dir / f"out-l-{tu}", args.runs)
        single_results[tu] = {
            "zestssa": z_res,
            "llvm": l_res,
            "delta_pct": pct_delta(z_res["median_s"], l_res["median_s"]),
        }

    libs = [l.strip() for l in args.libs.split(",") if l.strip()]
    libs_results = {}
    if libs:
        print(f"Benchmarking libs {','.join(libs)} (-j {args.jobs})...")
        z_libs = bench_libs(zest_bin_out, libs, work_dir / "out-z-libs", args.jobs)
        l_libs = bench_libs(llvm_bin_out, libs, work_dir / "out-l-libs", args.jobs)
        libs_results = {
            "libs": libs,
            "zestssa": z_libs,
            "llvm": l_libs,
            "delta_pct": pct_delta(z_libs["total_s"], l_libs["total_s"]),
        }

    record = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zest_rev": git_rev(ZEST_ROOT),
        "winnow_rev": git_rev(WINNOW_ROOT),
        "jobs": args.jobs,
        "cold_build": args.cold_build,
        "build_s": {
            "zestssa": round(zest_build_s, 3),
            "llvm": round(llvm_build_s, 3),
        },
        "binary_bytes": {
            "zestssa": zest_bin_out.stat().st_size,
            "llvm": llvm_bin_out.stat().st_size,
        },
        "dynsym_defined": {
            "zestssa": zest_dynsym,
            "llvm": llvm_dynsym,
            "zestssa_leaked_crt": zest_leaked,
            "llvm_leaked_crt": llvm_leaked,
        },
        "single_tu": single_results,
        "multi_lib": libs_results,
    }

    print("\n=== ZestSSA vs Zig+LLVM (-Ofast) on Winnow ===")
    print(f"Zest rev: {record['zest_rev']} | Winnow rev: {record['winnow_rev']} | Jobs: {args.jobs}")
    print(
        f"Binary size: ZestSSA {record['binary_bytes']['zestssa']/1e6:.1f} MB vs LLVM {record['binary_bytes']['llvm']/1e6:.1f} MB"
    )
    print(
        f"Defined .dynsym: ZestSSA {zest_dynsym} (leaked crt: {zest_leaked}) vs LLVM {llvm_dynsym}"
    )
    print("\n| Workload | ZestSSA | Zig+LLVM | Delta vs LLVM | vs Prev |")
    print("|---|---:|---:|---:|---:|")
    for tu, r in single_results.items():
        prev_str = "-"
        if prev and tu in prev.get("single_tu", {}):
            prev_pct = prev["single_tu"][tu]["delta_pct"]
            diff = round(r["delta_pct"] - prev_pct, 2)
            prev_str = f"{diff:+.2f} pp"
        print(
            f"| `{tu}` (1 core, med/{args.runs}) | {r['zestssa']['median_s']:.3f}s | {r['llvm']['median_s']:.3f}s | **{r['delta_pct']:+.2f}%** | {prev_str} |"
        )
    if libs_results:
        prev_str = "-"
        if prev and prev.get("multi_lib"):
            prev_pct = prev["multi_lib"]["delta_pct"]
            diff = round(libs_results["delta_pct"] - prev_pct, 2)
            prev_str = f"{diff:+.2f} pp"
        label = "+".join(libs)
        print(
            f"| `{label}` ({args.jobs} cores) | {libs_results['zestssa']['total_s']:.2f}s | {libs_results['llvm']['total_s']:.2f}s | **{libs_results['delta_pct']:+.2f}%** | {prev_str} |"
        )

    if not args.no_save:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"\nAppended benchmark record to {history_path}")

    if zest_leaked:
        print(f"WARNING: compiler_rt symbols leaked into .dynsym: {zest_leaked}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
