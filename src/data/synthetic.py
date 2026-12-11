"""Tiny synthetic CCPD look-alike for smoke tests and CI (no real data needed).

Writes images whose file names follow the CCPD convention, plus split CSVs, so every
script in the repo can run end to end on a laptop in seconds. Numbers from it mean nothing.

    python -m src.data.synthetic --out data/synthetic --n 64
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .charset import ADS_CCPD, ALPHABETS_CCPD, PROVINCES_CCPD
from .split import records_from_paths

SUBSETS = ["base", "db", "blur", "fn", "rotate", "tilt", "challenge"]


def _plate_name(rng: np.random.Generator, corners: np.ndarray, idx: list[int]) -> str:
    x1, y1 = corners.min(axis=0).astype(int)
    x2, y2 = corners.max(axis=0).astype(int)
    tl, tr, br, bl = corners.astype(int)
    ccpd_corners = "_".join(f"{p[0]}&{p[1]}" for p in (br, bl, tl, tr))
    return (f"{int(rng.integers(1, 30)):03d}-90_90-{x1}&{y1}_{x2}&{y2}-{ccpd_corners}-"
            f"{'_'.join(map(str, idx))}-{int(rng.integers(20, 200))}-{int(rng.integers(0, 50))}.jpg")


def make_image(rng: np.random.Generator, size=(290, 180)):
    """One scene with a blue plate (W, H = size). Returns image (BGR), corners (TL,TR,BR,BL), indices."""
    w, h = size
    img = rng.integers(60, 140, size=(h, w, 3), dtype=np.uint8)
    pw, ph = int(rng.integers(90, 130)), 0
    ph = int(pw / 3.2)
    x0, y0 = int(rng.integers(5, w - pw - 5)), int(rng.integers(5, h - ph - 5))
    skew = int(rng.integers(-6, 7))
    corners = np.array([[x0, y0 + skew], [x0 + pw, y0], [x0 + pw, y0 + ph], [x0, y0 + ph + skew]], dtype=np.float32)
    idx = [int(rng.integers(0, len(PROVINCES_CCPD) - 1)), int(rng.integers(0, len(ALPHABETS_CCPD) - 1))]
    idx += [int(rng.integers(0, len(ADS_CCPD) - 1)) for _ in range(5)]
    cv2.fillPoly(img, [corners.astype(np.int32)], (180, 60, 10))  # blue in BGR
    text = "X" + ALPHABETS_CCPD[idx[1]] + "".join(ADS_CCPD[i] for i in idx[2:])
    step = pw / 7.5
    for k, ch in enumerate(text):
        org = (int(x0 + 4 + k * step), int(y0 + ph * 0.75))
        cv2.putText(img, ch, org, cv2.FONT_HERSHEY_SIMPLEX, ph / 40, (255, 255, 255), 1, cv2.LINE_AA)
    return img, corners, idx


def make_dataset(out: Path, n: int = 64, seed: int = 0) -> Path:
    """Create out/ccpd/<subset>/*.jpg, out/ccpd/splits/*.txt and out/splits/*.csv."""
    rng = np.random.default_rng(seed)
    root = out / "ccpd"
    lists: dict[str, list[str]] = {}
    for subset in SUBSETS:
        folder = root / f"ccpd_{subset}"
        folder.mkdir(parents=True, exist_ok=True)
        count = n if subset == "base" else max(4, n // 8)
        paths = []
        for _ in range(count):
            img, corners, idx = make_image(rng)
            name = _plate_name(rng, corners, idx)
            cv2.imencode(".jpg", img)[1].tofile(str(folder / name))
            paths.append(f"ccpd_{subset}/{name}")
        lists[subset] = paths
    split_dir = root / "splits"
    split_dir.mkdir(exist_ok=True)
    base = lists.pop("base")
    cut = int(len(base) * 0.75)
    files = {"train.txt": base[:cut], "val.txt": base[cut:]}
    files.update({f"ccpd_{s}.txt": p for s, p in lists.items()})
    for fname, paths in files.items():
        (split_dir / fname).write_text("\n".join(paths) + "\n", encoding="utf-8")

    csv_dir = out / "splits"
    csv_dir.mkdir(exist_ok=True)
    import pandas as pd

    records_from_paths(base[:cut], "base")[0].to_csv(csv_dir / "train.csv", index=False, encoding="utf-8")
    records_from_paths(base[cut:], "base")[0].to_csv(csv_dir / "val.csv", index=False, encoding="utf-8")
    test = pd.concat([records_from_paths(p, s)[0] for s, p in lists.items()], ignore_index=True)
    test.to_csv(csv_dir / "test.csv", index=False, encoding="utf-8")
    return out


def synthetic_config(cfg: dict, out: Path) -> dict:
    """Point a config at a synthetic dataset and shrink everything for a smoke run."""
    import copy

    c = copy.deepcopy(cfg)
    c["paths"].update({
        "ccpd_root": str(out / "ccpd"), "ccpd_green_root": str(out / "green"), "splits_dir": str(out / "splits"),
        "cache_dir": str(out / "cache"), "runs_dir": str(out / "runs"), "weights_dir": str(out / "weights"),
        "figures_dir": str(out / "figures"),
    })
    c["locnet"].update({"epochs": 1, "batch_size": 8, "num_workers": 0})
    c["crnn"].update({"epochs": 1, "batch_size": 8, "num_workers": 0, "amp": False})
    c["svm"].update({"train_plates": 32, "grid": {"C": [1], "gamma": ["scale"]}})
    c["eval"].update({"bootstrap_samples": 50, "latency_runs": 3})
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()
    print(make_dataset(Path(args.out), args.n))


if __name__ == "__main__":
    main()
