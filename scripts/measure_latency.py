"""End-to-end CPU latency at batch size 1 on this machine (LocNet + warp + recognizer).

    python scripts/measure_latency.py --images <folder with CCPD val images> [--n 200]

Uses validation images only: the test split is never read. Image loading is excluded, as in
`src.eval.evaluate`. Writes reports/results/latency_<name>.json (default name: laptop).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.evaluate import measure_latency  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--images", required=True, help="folder that contains ccpd_base/<val image>.jpg")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--name", default="laptop", help="output file: reports/results/latency_<name>.json")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(args.images)
    val = pd.read_csv(ROOT / cfg["paths"]["splits_dir"] / "val.csv", encoding="utf-8")
    val = val[val["path"].map(lambda p: (root / p).exists())].reset_index(drop=True)
    if val.empty:
        raise SystemExit(f"no val images found under {root}")
    if args.threads:
        torch.set_num_threads(args.threads)
    n = min(args.n, len(val))
    speed = measure_latency(cfg, val, root, n)
    info = {"cpu": platform.processor(), "machine": platform.machine(), "os": platform.platform(),
            "torch": torch.__version__, "threads": torch.get_num_threads(), "images": n, "split": "val"}
    out = ROOT / "reports" / "results" / f"latency_{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"machine": info, "latency": speed}, indent=2), encoding="utf-8")
    print(json.dumps({"machine": info, "latency": speed}, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
