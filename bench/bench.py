#!/usr/bin/env python3
"""Benchmark the fused-kernel GPU search against the pre-refactor baseline.

Designed for a CUDA machine (Google Colab T4/A100, or a Linux workstation).
The script builds the current checkout and the 740efd8 baseline in a temporary
git worktree, runs both binaries with the same pattern/device/window, and
reports median hashes per second plus the end-to-end speedup.

The legacy baseline is a two-stage kernel: it allocates five host arrays of
``window * 4`` bytes (one per SHA-1 state word), so a 2e9 window needs ~40 GB
and OOMs on a 16 GB T4 / 24 GB L4 / 40 GB A100. ``--window auto`` sizes the
window from the GPU's total memory so both binaries can run; the effective
window is recorded in the JSON and printed in ``--plan``.

The tool prints an average speed when it receives SIGINT, so each measured run
is a fixed-duration process; no pattern is expected to match (64-bit suffix).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import time

BASELINE_COMMIT = "740efd8"
PATTERN = "deadbeefdeadbeef"  # 64-bit suffix; no match is expected in 2e9 timestamps
BASE_TIME = "4102444800"  # 2100-01-01, leaves a full 2e9-second window above zero
MAX_WINDOW = "2000000000"  # largest window the harness will use on an >=80 GB device
TPB = "256"
OUTDIR = "/tmp/gpg-bench-out"
BASELINE_DIR = "/tmp/gpg-bench-baseline"
KEYGEN_WINDOW = "65536"

# Legacy baseline memory model: key_test.hpp declares `u32 *h[5]`; key_test.cpp mallocs
# batch_size = n_block * thread_per_block = window elements for every one of the five.
BASELINE_HOST_ARRAYS = 5
BYTES_PER_OFFSET = 4
MEMORY_HEADROOM = 0.5  # auto mode uses at most half of the device's total memory
FALLBACK_WINDOW = "100000000"  # no nvidia-smi / unknown memory: safe on a 16 GB T4


def detect_gpu_memory_mib() -> int | None:
    """Total memory of the first CUDA device, or None when nvidia-smi is unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        ).strip()
        first = out.splitlines()[0].split(",")[0].strip()
        return int(first)
    except Exception:  # noqa: BLE001 - best-effort probe; auto mode has a fallback
        return None


def resolve_window(requested: str, total_mib: int | None) -> str:
    """Explicit --window wins; 'auto' keeps the legacy 5-array baseline within budget."""
    if requested and requested.lower() != "auto":
        return str(int(requested))
    if total_mib and total_mib > 0:
        budget = int(total_mib * 1024 * 1024 * MEMORY_HEADROOM)
        max_by_memory = budget // (BASELINE_HOST_ARRAYS * BYTES_PER_OFFSET)
        window = min(int(MAX_WINDOW), max_by_memory)
        # Round down to 1e6 so the effective window is readable in logs/JSON.
        window = max(1_000_000, (window // 1_000_000) * 1_000_000)
        return str(window)
    return FALLBACK_WINDOW


def sh(cmd: list[str], cwd: str | None = None, timeout: int | None = None,
       check: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, timeout=timeout, check=check, env=env,
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def capture(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        return f"unavailable: {exc}"


def hps(value: str, unit: str) -> float:
    scale = {"GH/s": 1e9, "MH/s": 1e6, "kH/s": 1e3, "H/s": 1.0}[unit]
    return float(value) * scale


def parse_speed(output: str, version: str) -> float | None:
    if version == "current":
        matches = re.findall(r"(?:avg\s+)?([0-9.]+)\s*(GH/s|MH/s|kH/s|H/s)", output)
        return hps(*matches[-1]) if matches else None
    matches = re.findall(r"Speed:\s*([0-9.]+)\s*hashes / sec", output)
    return float(matches[-1]) if matches else None


def run_timed(binary: str, args: list[str], seconds: int, cwd: str,
              env: dict[str, str]) -> tuple[str, int]:
    os.makedirs(OUTDIR, mode=0o700, exist_ok=True)
    cmd = [binary, *args, PATTERN, OUTDIR]
    print("+", " ".join(cmd), f"(<= {seconds}s)", flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        out, _ = proc.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGINT)
        try:
            out, _ = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
    return out or "", proc.returncode


def make_env(cuda_path: str) -> dict[str, str]:
    env = os.environ.copy()
    lib = os.path.join(cuda_path, "lib64")
    env["LD_LIBRARY_PATH"] = lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def build(repo: str, cuda_path: str) -> None:
    jobs = str(max(1, os.cpu_count() or 1))
    build_dir = os.path.join(repo, "build")
    sh(["cmake", "-S", repo, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release"], cwd=repo, timeout=900)
    sh(["cmake", "--build", build_dir, "-j", jobs], cwd=repo, timeout=900)


def build_baseline(repo: str, cuda_path: str) -> str | None:
    if not os.path.isdir(BASELINE_DIR):
        sh(["git", "worktree", "add", "--detach", BASELINE_DIR, BASELINE_COMMIT],
           cwd=repo, timeout=120)
    jobs = str(max(1, os.cpu_count() or 1))
    libgcrypt = subprocess.check_output(["pkg-config", "--libs", "libgcrypt"], text=True).strip()
    libs = f"{libgcrypt} -lgcrypt -lnvrtc -lcuda -L{cuda_path}/lib64/stubs"
    env = make_env(cuda_path)
    env["NVCCFLAGS"] = "-O3 -std=c++17 --compiler-options -Wall,-Wextra"
    try:
        sh(["make", "-j", jobs, f"LIBS={libs}"], cwd=BASELINE_DIR, timeout=900, env=env)
    except subprocess.CalledProcessError as exc:
        print("baseline build failed:\n" + (exc.stdout or ""), file=sys.stderr)
        return None
    binary = os.path.join(BASELINE_DIR, "gpg-fingerprint-filter-gpu")
    return binary if os.access(binary, os.X_OK) else None


def bench_version(label: str, parse_mode: str, binary: str, algo: str, seconds: int,
                  runs: int, cwd: str, env: dict[str, str], window: str) -> list[dict]:
    if parse_mode == "current":
        args = ["-a", algo, "-b", BASE_TIME, "-t", window, "-w", TPB, "-n", "0",
                "--backend", "cuda"]
    else:
        args = ["-a", algo, "-b", BASE_TIME, "-t", window, "-w", TPB, "-m", "Y"]
    # Warm-up: JIT compilation, GPU clock ramp and first-key overhead.
    run_timed(binary, args, 4, cwd, env)
    rows = []
    for index in range(runs):
        out, rc = run_timed(binary, args, seconds, cwd, env)
        speed = parse_speed(out, parse_mode)
        rows.append({"algorithm": algo, "version": label, "run": index + 1,
                     "hashes_per_sec": speed, "returncode": rc,
                     "tail": "\n".join(out.strip().splitlines()[-4:])})
        print(f"  {algo} {label} run {index + 1}: {speed if speed else 'unparsed'}", flush=True)
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if row["hashes_per_sec"]:
            grouped.setdefault((row["algorithm"], row["version"]), []).append(row["hashes_per_sec"])
    summary = []
    for (algo, version), values in sorted(grouped.items()):
        summary.append({"algorithm": algo, "version": version,
                        "median_hps": statistics.median(values),
                        "min_hps": min(values), "max_hps": max(values),
                        "samples": len(values)})
    return summary


def keygen_probe(label: str, parse_mode: str, binary: str, algo: str, cwd: str,
                 env: dict[str, str]) -> dict:
    """Tiny-window run: GPU work per key is negligible, so speed is keygen-bound."""
    out, rc = run_timed(binary, (["-a", algo, "-b", BASE_TIME, "-t", KEYGEN_WINDOW,
                                  "-w", TPB, "-n", "0", "--backend", "cuda"]
                                 if parse_mode == "current" else
                                 ["-a", algo, "-b", BASE_TIME, "-t", KEYGEN_WINDOW,
                                  "-w", TPB, "-m", "Y"]), 8, cwd, env)
    speed = parse_speed(out, parse_mode)
    return {"version": label, "algorithm": algo,
            "hashes_per_sec": speed,
            "keys_per_sec_estimate": (speed / float(KEYGEN_WINDOW)) if speed else None,
            "returncode": rc}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    parser.add_argument("--seconds", type=int, default=15, help="measured duration per run")
    parser.add_argument("--runs", type=int, default=3, help="measured runs per algorithm/version")
    parser.add_argument("--algos", default="ed25519,cv25519", help="comma-separated algorithm list")
    parser.add_argument("--out", default="/tmp/gpg_bench.json")
    parser.add_argument("--window", default="auto",
                        help="timestamp window per key ('auto' fits the legacy baseline in "
                             "half the device memory, or an explicit integer)")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-keygen", action="store_true")
    parser.add_argument("--cuda-path", default=os.environ.get("CUDA_PATH", "/usr/local/cuda"))
    parser.add_argument("--plan", action="store_true", help="print the planned commands and exit")
    args = parser.parse_args()

    repo = os.path.abspath(args.repo)
    algos = [item.strip() for item in args.algos.split(",") if item.strip()]
    memory_mib = detect_gpu_memory_mib()
    window = resolve_window(args.window, memory_mib)
    if args.plan:
        print(f"repo={repo}\nbaseline={BASELINE_COMMIT}\nalgos={algos}\n"
              f"seconds={args.seconds} runs={args.runs}\n"
              f"pattern={PATTERN} window={window} (requested={args.window}, "
              f"memory={memory_mib} MiB) base={BASE_TIME}")
        return 0
    if not os.path.isdir(os.path.join(repo, ".git")):
        print(f"not a git checkout: {repo}", file=sys.stderr)
        return 2

    cuda_path = args.cuda_path
    env = make_env(cuda_path)
    build(repo, cuda_path)
    current_bin = os.path.join(repo, "build", "gpg-fingerprint-filter-gpu")
    if not os.access(current_bin, os.X_OK):
        print("current build produced no binary", file=sys.stderr)
        return 2

    baseline_bin = None if args.skip_baseline else build_baseline(repo, cuda_path)
    if not args.skip_baseline and not baseline_bin:
        print("warning: baseline build unavailable; measuring current build only", file=sys.stderr)

    binaries = [("current", current_bin)]
    if baseline_bin:
        binaries.insert(0, ("baseline_740efd8", baseline_bin))
    # Bump the baseline version label for parse_speed's legacy regex.
    parse_version = {"current": "current", "baseline_740efd8": "baseline"}
    if baseline_bin and memory_mib:
        baseline_bytes = int(window) * BASELINE_HOST_ARRAYS * BYTES_PER_OFFSET
        budget_bytes = memory_mib * 1024 * 1024
        if baseline_bytes > budget_bytes * 0.9:
            print(f"warning: legacy baseline needs {baseline_bytes / 1e9:.2f} GB for five "
                  f"host arrays at window={window}, but the device has {memory_mib} MiB; "
                  f"use --window auto or a smaller explicit window", file=sys.stderr)
    rows = []
    for algo in algos:
        for label, binary in binaries:
            rows.extend(bench_version(label, parse_version[label], binary, algo, args.seconds,
                                      args.runs, repo, env, window))

    keygen = []
    if not args.skip_keygen:
        for algo in algos:
            for label, binary in binaries:
                keygen.append(keygen_probe(label, parse_version[label], binary, algo, repo, env))

    summary = aggregate(rows)
    speedups = []
    for algo in algos:
        current = next((row["median_hps"] for row in summary
                        if row["algorithm"] == algo and row["version"] == "current"), None)
        baseline = next((row["median_hps"] for row in summary
                         if row["algorithm"] == algo and row["version"] == "baseline_740efd8"), None)
        if current and baseline:
            speedups.append({"algorithm": algo, "speedup": current / baseline,
                             "baseline_hps": baseline, "current_hps": current})

    gpu = capture(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,clocks.max.sm",
                   "--format=csv,noheader"])
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo_commit": capture(["git", "rev-parse", "HEAD"]),
        "baseline_commit": BASELINE_COMMIT,
        "parameters": {"pattern": PATTERN, "base_time": BASE_TIME, "window": window,
                       "window_requested": args.window,
                       "thread_per_block": TPB, "seconds": args.seconds, "runs": args.runs},
        "host": {"platform": platform.platform(), "cpu": platform.processor(),
                 "nproc": os.cpu_count(), "gpu": gpu,
                 "memory_total_mib": memory_mib,
                 "cuda": capture(["nvcc", "--version"]).splitlines()[-1] if capture(["nvcc", "--version"]) else ""},
        "runs": rows,
        "summary": summary,
        "speedups": speedups,
        "keygen_probe": keygen,
        "baseline_build_failed": baseline_bin is None and not args.skip_baseline,
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\nwrote {args.out}")

    if summary:
        print("\n| algorithm | version | median H/s | GH/s | samples |")
        print("|---|---|---:|---:|---:|")
        for row in summary:
            print(f"| {row['algorithm']} | {row['version']} | {row['median_hps']:.3g} | "
                  f"{row['median_hps'] / 1e9:.2f} | {row['samples']} |")
    for row in speedups:
        print(f"speedup {row['algorithm']}: {row['speedup']:.2f}x "
              f"({row['baseline_hps'] / 1e9:.2f} -> {row['current_hps'] / 1e9:.2f} GH/s)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
