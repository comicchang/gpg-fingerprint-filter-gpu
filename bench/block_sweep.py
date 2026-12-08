#!/usr/bin/env python3
"""Sweep CUDA block sizes for a fixed algorithm/pattern and report GH/s.

The point is a controlled A/B on one machine: build the binary once, run each
block size for the same duration, and record the last kernel-reported rate.
Do not run this concurrently with a production search on the same GPU.
"""

import argparse
import json
import os
import pty
import re
import select
import statistics
import subprocess
import tempfile
import time

SPEED_RE = re.compile(r"Speed:\s*([0-9.]+)\s*GH/s")


def run_once(binary, algo, pattern, backend, block, seconds, base, window, grid_mult=None, maxrregcount=None):
    out_dir = tempfile.mkdtemp(prefix=f"gpg-sweep-{block}-")
    cmd = [
        binary, "-a", algo, "--backend", backend,
        "-w", str(block), "-n", "0", "-b", base, "-t", window,
        pattern, out_dir,
    ]
    env = os.environ.copy()
    if grid_mult is not None:
        env["GPG_CUDA_GRID_MULT"] = str(grid_mult)
    if maxrregcount is not None:
        env["GPG_CUDA_MAXRREGCOUNT"] = str(maxrregcount)
    start = time.monotonic()
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=slave, stderr=slave,
        env=env, close_fds=True,
    )
    os.close(slave)
    chunks = []
    timed_out = False
    try:
        while time.monotonic() - start < seconds:
            ready, _, _ = select.select([master], [], [], 0.2)
            if ready:
                try:
                    data = os.read(master, 65536)
                except OSError:
                    break
                if not data:
                    break
                chunks.append(data)
            if proc.poll() is not None:
                break
        else:
            timed_out = True
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        while True:
            ready, _, _ = select.select([master], [], [], 0.05)
            if not ready:
                break
            try:
                data = os.read(master, 65536)
            except OSError:
                break
            if not data:
                break
            chunks.append(data)
        os.close(master)
    elapsed = time.monotonic() - start
    output = b"".join(chunks).decode("utf-8", "replace")
    rates = [float(x) for x in SPEED_RE.findall(output or "")]
    return {
        "block": block,
        "ghs": rates[-1] if rates else None,
        "samples": len(rates),
        "elapsed_s": round(elapsed, 3),
        "timed_out": timed_out,
        "returncode": proc.returncode,
        "grid_mult": grid_mult,
        "maxrregcount": maxrregcount,
        "cmd": " ".join(cmd),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./build/gpg-fingerprint-filter-gpu")
    parser.add_argument("--algo", default="nistp384")
    parser.add_argument("--pattern", default="x{14}")
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--blocks", default="128,256,512,1024")
    parser.add_argument("--seconds", type=int, default=20)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--base", default="now")
    parser.add_argument("--window", default="5y")
    parser.add_argument("--grid-mult", type=int, default=None,
                        help="CUDA blocks per SM (GPG_CUDA_GRID_MULT); omit for binary default")
    parser.add_argument("--maxrregcount", type=int, default=None,
                        help="CUDA register cap (GPG_CUDA_MAXRREGCOUNT); omit for compiler default")
    parser.add_argument("--out", default="/tmp/gpg-block-sweep.json")
    args = parser.parse_args()

    binary = os.path.abspath(args.binary)
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        raise SystemExit(f"not executable: {binary}")
    blocks = [int(x) for x in args.blocks.split(",") if x.strip()]

    results = []
    for block in blocks:
        for rep in range(1, args.reps + 1):
            row = run_once(
                binary, args.algo, args.pattern, args.backend,
                block, args.seconds, args.base, args.window, args.grid_mult,
                args.maxrregcount,
            )
            row["rep"] = rep
            results.append(row)
            print(
                f"block={block:4d} rep={rep} "
                f"ghs={row['ghs'] if row['ghs'] is not None else 'ERR'} "
                f"samples={row['samples']} elapsed={row['elapsed_s']}s"
            )

    summary = []
    for block in blocks:
        rates = [r["ghs"] for r in results if r["block"] == block and r["ghs"] is not None]
        summary.append({
            "block": block,
            "median_ghs": statistics.median(rates) if rates else None,
            "min_ghs": min(rates) if rates else None,
            "max_ghs": max(rates) if rates else None,
            "samples": len(rates),
        })

    doc = {
        "algo": args.algo,
        "pattern": args.pattern,
        "backend": args.backend,
        "seconds": args.seconds,
        "reps": args.reps,
        "binary": binary,
        "summary": summary,
        "runs": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
