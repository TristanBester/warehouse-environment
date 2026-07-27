"""Demo: watch the pretrained policy pack the unseen order R^10 G^10 B^10.

Downloads the public checkpoint from Hugging Face (if not already present at
models/warehouse-policy.zip) and opens the PyBullet GUI with the full
warehouse scene while the policy packs the 30-product order. The policy was
trained only on the R^3 G^3 B^3 order; the demo order is solved zero-shot.

Usage:
    python scripts/demo.py                    # GUI demo, order (10, 10, 10)
    python scripts/demo.py --speed 8          # faster playback
    python scripts/demo.py --headless --n 100 # seeded headless reproduction

The --headless mode runs one bit-reproducible seeded episode through
scripts/evaluate_distribution.py (the exact script behind every episode
reported in the paper) and prints a summary from the resulting JSON.
"""

import argparse
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "models" / "warehouse-policy.zip"
CHECKPOINT_URL = (
    "https://huggingface.co/TristanBester/Warehouse-Order-Packer"
    "/resolve/main/warehouse-policy.zip"
)


def ensure_checkpoint() -> None:
    """Download the public checkpoint if it is not already present."""
    if MODEL_PATH.exists():
        print(f"Checkpoint already present: {MODEL_PATH}")
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading checkpoint from {CHECKPOINT_URL} ...")
    tmp_path = MODEL_PATH.with_suffix(".zip.part")
    urllib.request.urlretrieve(CHECKPOINT_URL, tmp_path)
    if not zipfile.is_zipfile(tmp_path):
        tmp_path.unlink(missing_ok=True)
        sys.exit("Download failed: file is not a valid zip archive.")
    tmp_path.rename(MODEL_PATH)
    print(f"Saved checkpoint to {MODEL_PATH} ({MODEL_PATH.stat().st_size:,} bytes)")


def run_gui(args: argparse.Namespace) -> None:
    """Open the PyBullet GUI and let the policy pack the order live."""
    max_steps = args.max_steps or max(20_000, 2_000 * 3 * args.n)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate.py"),
        "--counter", str(args.n), str(args.n), str(args.n),
        "--render", "human",
        "--scene", "fancy",
        "--stochastic",
        "--speed", str(args.speed),
        "--max-steps", str(max_steps),
        "--model", str(MODEL_PATH),
    ]
    print(f"Opening GUI demo: order R^{args.n} G^{args.n} B^{args.n} "
          f"({3 * args.n} products) at {args.speed:g}x real time ...")
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def run_headless(args: argparse.Namespace) -> None:
    """Run one bit-reproducible seeded episode and print a summary."""
    out_path = Path(
        args.out
        if args.out is not None
        else REPO_ROOT / "results" / "demo" / f"n{args.n}_seed{args.seed}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate_distribution.py"),
        "--counter", str(args.n), str(args.n), str(args.n),
        "--seed", str(args.seed),
        "--max-steps", str(args.max_steps or 600_000),
        "--model", str(MODEL_PATH),
        "--out", str(out_path),
    ]
    print(f"Running seeded evaluation (n={args.n}, {3 * args.n} products, "
          f"seed={args.seed}, stochastic policy) ...")
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    with open(out_path) as f:
        result = json.load(f)
    print()
    print("=" * 60)
    print(f"Order R^{args.n} G^{args.n} B^{args.n} "
          f"({result['products_total']} products), seed {result['seed']}")
    print(f"  solved:          {result['solved']}")
    print(f"  products packed: {result['products_packed']}/{result['products_total']}")
    print(f"  steps:           {result['steps']:,}")
    print(f"  wall time:       {result['wall_seconds']:.1f} s")
    print(f"  full JSON:       {out_path}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Watch the pretrained policy pack an unseen order in the "
        "PyBullet GUI (default: R^10 G^10 B^10), or reproduce a seeded "
        "headless episode with --headless."
    )
    parser.add_argument(
        "--n", type=int, default=10,
        help="Order size n: the order is R^n G^n B^n, i.e. 3n products "
        "(default: 10)",
    )
    parser.add_argument(
        "--speed", type=float, default=4.0,
        help="GUI playback as a multiple of real time (default: 4)",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="run a seeded episode without the GUI and print a summary",
    )
    parser.add_argument("--seed", type=int, default=0,
                        help="episode seed (headless mode, default: 0)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="step budget override")
    parser.add_argument("--out", default=None,
                        help="JSON output path (headless mode)")
    args = parser.parse_args()

    ensure_checkpoint()
    if args.headless:
        run_headless(args)
    else:
        run_gui(args)


if __name__ == "__main__":
    main()
