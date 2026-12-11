"""Run split -> train -> eval -> figures on a tiny synthetic dataset (about a minute on CPU).

    python scripts/smoke_pipeline.py [--out data/synthetic]

Checks that the whole chain works on a fresh machine before spending GPU time.
Numbers it prints are meaningless.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.synthetic import make_dataset, synthetic_config  # noqa: E402
from src.eval.evaluate import evaluate  # noqa: E402
from src.train import train_crnn, train_loc, train_svm  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "synthetic"))
    args = ap.parse_args()
    out = Path(args.out)
    make_dataset(out, n=48)
    cfg = synthetic_config(load_config(ROOT / "config.yaml"), out)
    train_loc.train(cfg)
    train_crnn.train(cfg)
    train_svm.train(cfg)
    evaluate(cfg, "val", workers=0)
    print(f"\nsmoke pipeline OK -> {out}")


if __name__ == "__main__":
    main()
