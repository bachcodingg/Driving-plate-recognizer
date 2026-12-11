"""Build the warped-crop caches once (train, val, test) so CRNN/SVM training skips JPEG decoding.

    python -m src.train.cache --config config.yaml --splits train val
"""
from __future__ import annotations

import argparse

from ..data.dataset import build_crop_cache
from ..utils.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--splits", nargs="*", default=["train", "val"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    for split in args.splits:
        print(build_crop_cache(cfg, split))


if __name__ == "__main__":
    main()
