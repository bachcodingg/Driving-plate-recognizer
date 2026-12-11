"""Copy 10 test images (a few per subset) into app/samples/ for the GUI.

    python scripts/pick_samples.py

Check CCPD's licence before committing these images or shipping them in the Docker image
(see docs/decisions.md). By default app/samples/*.jpg is git-ignored.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import load_config  # noqa: E402


def main(n: int = 10) -> None:
    cfg = load_config(ROOT / "config.yaml")
    test = pd.read_csv(ROOT / cfg["paths"]["splits_dir"] / "test.csv", encoding="utf-8")
    per = max(1, n // test["subset"].nunique())
    picks = test.groupby("subset", group_keys=False).apply(lambda g: g.sample(n=min(per, len(g)), random_state=7))
    out = ROOT / "app" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    root = ROOT / cfg["paths"]["ccpd_root"]
    for i, (_, row) in enumerate(picks.head(n).iterrows()):
        dst = out / f"{i:02d}_{row['subset']}.jpg"
        shutil.copy2(root / row["path"], dst)
        print(dst.name, row["text"])


if __name__ == "__main__":
    main()
