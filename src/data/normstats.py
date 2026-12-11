"""Fit the per-channel mean/std on the train split only and write them into config.yaml.

    python -m src.data.normstats --config config.yaml
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from ..utils.config import load_config
from .dataset import fit_mean_std


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n", type=int, default=2000, help="train images to sample")
    args = ap.parse_args()
    cfg = load_config(args.config)
    mean, std = fit_mean_std(cfg, args.n)
    print(f"mean {mean} std {std}")
    path = Path(args.config)
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"(?m)^(\s+mean:).*$", rf"\1 {mean}", text, count=1)
    text = re.sub(r"(?m)^(\s+std:).*$", rf"\1 {std}", text, count=1)
    path.write_text(text, encoding="utf-8")
    print(f"updated {path}")


if __name__ == "__main__":
    main()
