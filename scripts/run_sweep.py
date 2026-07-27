#!/usr/bin/env python3
"""Batch runner for the order-size generalisation sweep.

Runs evaluate_distribution.py for every (n, seed) pair, n = 1..max-n,
seeds 0..seeds-1, skipping episodes whose JSON already exists (the existing
protocol episodes are reused unchanged). Episodes are scheduled seed-major
(all n at seed s, then seed s+1) so a full success-rate curve at growing
seed depth is available while the sweep is still running.

Step cap: min(600_000, max(20_000, 6_000 * n)) — 2000 steps/product at
n = 100 (matching the original n = 100 protocol cap) and at least ~2x the
worst observed solved-episode throughput (~1015 steps/product) elsewhere.
Stalled episodes never recover (the triggering event can no longer fire),
so the cap only bounds the cost of failures; it does not change the
solved/failed classification.
"""

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
EVAL = ROOT / "scripts/evaluate_distribution.py"
OUT = ROOT / "results/dist"


def step_cap(n: int) -> int:
    return min(600_000, max(20_000, 6_000 * n))


def run_episode(n: int, seed: int) -> str:
    out = OUT / f"n{n}_seed{seed}.json"
    if out.exists() and out.stat().st_size > 0:
        return "cached"
    tmp = out.with_suffix(".json.tmp")
    cmd = [
        str(PYTHON), str(EVAL),
        "--counter", str(n), str(n), str(n),
        "--seed", str(seed),
        "--max-steps", str(step_cap(n)),
        "--out", str(tmp),
    ]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        return f"ERROR rc={result.returncode}: {result.stderr[-300:]}"
    tmp.rename(out)
    data = json.loads(out.read_text())
    status = "solved" if data["solved"] else "FAILED"
    return (
        f"{status} steps={data['steps']} "
        f"packed={data['products_packed']}/{data['products_total']} "
        f"wall={data['wall_seconds']}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--max-n", type=int, default=100)
    parser.add_argument(
        "--n", type=int, default=None,
        help="run only this order size (one SLURM array task per size)",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    sizes = [args.n] if args.n is not None else range(1, args.max_n + 1)
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [
        (n, s)
        for s in range(args.seeds)
        for n in sizes
    ]
    todo = [
        (n, s) for n, s in tasks
        if not (OUT / f"n{n}_seed{s}.json").exists()
    ]
    print(
        f"{len(tasks)} episodes total, {len(tasks) - len(todo)} cached, "
        f"{len(todo)} to run, {args.workers} workers",
        flush=True,
    )

    start = time.time()
    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_episode, n, s): (n, s) for n, s in todo}
        for future in as_completed(futures):
            n, s = futures[future]
            done += 1
            elapsed = (time.time() - start) / 3600
            print(
                f"[{done}/{len(todo)} {elapsed:.2f}h] n={n} seed={s}: "
                f"{future.result()}",
                flush=True,
            )
    print("SWEEP COMPLETE", flush=True)


if __name__ == "__main__":
    main()
