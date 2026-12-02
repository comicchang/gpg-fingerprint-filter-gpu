#!/usr/bin/env python3
"""ABBA/cooldown benchmark for the local Metal/OpenCL/CPU backends.

ABBA (A B B A) cancels linear thermal drift within each algorithm.  A and B may
name different command-line variants; with no variants this measures A/A noise.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import time

PATTERN = "deadbeefdeadbeef"
BASE = ["-b", "4102444800", "-t", "200000000", "-n", "0", "-w", "256"]


def parse_speed(out: str) -> float | None:
    matches = re.findall(r"\(avg\s+([\d.]+)\s+([GMK]H/s)\)", out)
    if matches:
        value, unit = matches[-1]
        return float(value) * {"GH/s": 1e9, "MH/s": 1e6, "kH/s": 1e3}[unit]
    matches = re.findall(r"([\d.]+)\s+GH/s", out)
    return float(matches[-1]) * 1e9 if matches else None


def therm() -> str:
    try:
        return subprocess.check_output(["pmset", "-g", "therm"], text=True).strip()
    except Exception:
        return "unavailable"


def run(binary: str, algo: str, backend: str, variant: list[str],
        seconds: float) -> float | None:
    cmd = [binary, "-a", algo, *BASE, "--backend", backend, *variant,
           PATTERN, "/tmp/gpg-abba-out"]
    proc = subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    try:
        out, _ = proc.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGINT)
        try:
            out, _ = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
    return parse_speed(out or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    default_bin = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "gpg-fingerprint-filter-gpu"))
    ap.add_argument("--binary", default=default_bin, help="default binary when --binary-a/b omitted")
    ap.add_argument("--binary-a", default="", help="binary for arm A (e.g. default compile)")
    ap.add_argument("--binary-b", default="", help="binary for arm B (e.g. ablation macro build)")
    ap.add_argument("--backend", default="metal")
    ap.add_argument("--algos", default="ed25519,cv25519")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--warmup", type=float, default=2.0)
    ap.add_argument("--cooldown", type=float, default=4.0)
    ap.add_argument("--sequences", type=int, default=1, choices=(1, 2),
                    help="one ABBA block, or two blocks for a noise estimate")
    ap.add_argument("--variant-a", default="", help="optional extra CLI args for arm A")
    ap.add_argument("--variant-b", default="", help="optional extra CLI args for arm B")
    ap.add_argument("--out", default="/tmp/abba-matrix.json")
    args = ap.parse_args()
    bin_a = os.path.abspath(args.binary_a) if args.binary_a else args.binary
    bin_b = os.path.abspath(args.binary_b) if args.binary_b else args.binary
    va = args.variant_a.split() if args.variant_a else []
    vb = args.variant_b.split() if args.variant_b else []

    results = []
    for algo in [a.strip() for a in args.algos.split(",") if a.strip()]:
        time.sleep(args.cooldown)
        warm_a = run(bin_a, algo, args.backend, va, args.warmup)
        time.sleep(args.cooldown)
        warm_b = run(bin_b, algo, args.backend, vb, args.warmup)
        samples_a, samples_b = [], []
        sequences = [
            [("A", bin_a, va), ("B", bin_b, vb), ("B", bin_b, vb), ("A", bin_a, va)],
            [("B", bin_b, vb), ("A", bin_a, va), ("A", bin_a, va), ("B", bin_b, vb)],
        ][:args.sequences]
        for sequence in sequences:
            for tag, bpath, variant in sequence:
                time.sleep(args.cooldown)
                value = run(bpath, algo, args.backend, variant, args.seconds)
                (samples_a if tag == "A" else samples_b).append(value)
        clean_a = [v for v in samples_a if v]
        clean_b = [v for v in samples_b if v]
        row = {
            "algorithm": algo,
            "backend": args.backend,
            "variant_a": va,
            "variant_b": vb,
            "warmup_a": warm_a,
            "warmup_b": warm_b,
            "a_samples": samples_a,
            "b_samples": samples_b,
            "a_median": statistics.median(clean_a) if clean_a else None,
            "b_median": statistics.median(clean_b) if clean_b else None,
            "ratio_a_over_b": (statistics.median(clean_a) / statistics.median(clean_b))
            if clean_a and clean_b else None,
            "therm": therm(),
        }
        results.append(row)
        print(json.dumps(row), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"backend": args.backend, "results": results}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
