"""Error analysis of the release: which failures come from localization, which from recognition?

    python -m src.eval.error_analysis collect --weights build/release [--workers 3]
    python -m src.eval.error_analysis report

Runs on product_calib only. The holdout is reserved for the release gate, so no fix may be chosen on it.

collect  reads every image four ways and writes build/analysis/calib_reads.csv:
           base    the product path (LocNet, warp, CRNN with test-time augmentation)
           oracle  the same recognizer on the labelled corners: what perfect localization would give
           zoomZ   LocNet run a second time on a window around its first answer in which the plate
                   takes 1/Z of the window width (candidate fix)
report   prints failure causes, and coverage and accuracy of each candidate at its own threshold.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..data.dataset import load_image
from ..data.warp import bbox_from_corners, box_iou, corners_from_row
from ..engine import ReadEngine
from ..gate import normalize_plate, plausible_quad, valid_format
from ..utils.config import REPO_ROOT
from .release import pick_threshold

SPLIT = REPO_ROOT / "data" / "splits" / "product_calib.csv"
OUT = REPO_ROOT / "build" / "analysis"
ZOOMS = (2.0, 3.0)
IOU_OK = 0.7

_ENGINE: ReadEngine | None = None


def _init(weights: Path) -> None:
    global _ENGINE
    cv2.setNumThreads(1)
    _ENGINE = ReadEngine(REPO_ROOT / "config.yaml", weights, backend="onnx", threads=2)


def _analyse(row: dict) -> dict:
    image = load_image(REPO_ROOT / "data" / row["path"])
    r = _ENGINE.reader
    gt_corners = corners_from_row(row)
    first = r.localize_locnet(image)
    quads = {"base": first, "oracle": gt_corners}
    quads |= {f"zoom{z:g}": r.refine_corners(image, first, z) for z in ZOOMS}
    out = {"path": row["path"], "subset": row["subset"], "gt": row["text"]}
    for name, q in quads.items():
        crop = r.warp(image, q)
        read = _ENGINE._read_crnn(image, q, crop, "beam", True)
        text = normalize_plate(read.text)
        out |= {f"{name}_pred": text, f"{name}_conf": read.confidence,
                f"{name}_iou": box_iou(bbox_from_corners(q), bbox_from_corners(gt_corners)),
                f"{name}_eligible": valid_format(text) and plausible_quad(q, image.shape)[0]}
    return out


def collect(weights: Path, workers: int, limit: int | None = None) -> None:
    df = pd.read_csv(SPLIT)
    if limit:
        df = df.groupby("subset").sample(n=limit, random_state=0)
    rows = df.to_dict("records")
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(weights,)) as pool:
        out = list(tqdm(pool.map(_analyse, rows, chunksize=8), total=len(rows), mininterval=10))
    OUT.mkdir(parents=True, exist_ok=True)
    name = "calib_reads_quick.csv" if limit else "calib_reads.csv"      # a quick run never replaces the full one
    pd.DataFrame(out).to_csv(OUT / name, index=False, encoding="utf-8")


def error_kind(gt: str, pred: str) -> str:
    if len(gt) != len(pred):
        return "length"
    wrong = [i for i, (a, b) in enumerate(zip(gt, pred, strict=True)) if a != b]
    if not wrong:
        return "ok"
    if len(wrong) > 1:
        return "several characters"
    return "province only" if wrong == [0] else "one character"


def cause(df: pd.DataFrame) -> pd.Series:
    """Why a base read failed. It counts as localization when perfect corners would have fixed it."""
    fixed = df["oracle_pred"] == df["gt"]
    poor = df["base_iou"] < IOU_OK
    return pd.Series(np.select([fixed & poor, fixed, poor],
                               ["localization (IoU < 0.7)", "localization (small offset)", "both"],
                               "recognition"), index=df.index)


def view(df: pd.DataFrame, name: str) -> pd.DataFrame:
    return pd.DataFrame({"subset": df["subset"], "gt": df["gt"], "pred": df[f"{name}_pred"],
                         "conf": df[f"{name}_conf"], "eligible": df[f"{name}_eligible"],
                         "correct": df[f"{name}_pred"] == df["gt"], "iou": df[f"{name}_iou"]})


def report(target: float, quick: bool = False) -> None:
    df = pd.read_csv(OUT / ("calib_reads_quick.csv" if quick else "calib_reads.csv"), keep_default_na=False)
    base = view(df, "base")
    t, _, _ = pick_threshold(base, target)
    bad = df[~base["correct"]]
    print(f"{len(bad)} wrong of {len(df)} reads\n")
    print(pd.crosstab(bad["subset"], cause(bad), margins=True), "\n")
    print(pd.crosstab(bad["subset"], [error_kind(g, p) for g, p in zip(bad["gt"], bad["base_pred"], strict=True)],
                      margins=True), "\n")
    auto = df[base["eligible"] & (base["conf"] >= t) & ~base["correct"]]
    print(f"wrong automatic decisions at {t:.4f}:")
    print(auto.assign(cause=cause(auto))[["path", "subset", "gt", "base_pred", "base_conf", "base_iou",
                                           "oracle_pred", "cause"]]
          .assign(path=lambda d: d["path"].str.slice(0, 40)).to_string(index=False), "\n")
    rows = []
    for name in [c[:-5] for c in df.columns if c.endswith("_pred")]:
        v = view(df, name)
        t, cov, acc = pick_threshold(v, target)
        rows.append({"variant": name, "accuracy": v["correct"].mean(), "IoU>0.7": (v["iou"] > IOU_OK).mean(),
                     "mean IoU": v["iou"].mean(), "threshold": t, "coverage": cov, "auto accuracy": acc,
                     **{s: g["correct"].mean() for s, g in v.groupby("subset")}})
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["collect", "report"])
    ap.add_argument("--weights", type=Path, default=REPO_ROOT / "build" / "release")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--target", type=float, default=0.995)
    ap.add_argument("--limit", type=int, help="collect: images per condition, for a quick look (50 takes about a minute)")
    ap.add_argument("--quick", action="store_true", help="report on the last --limit run")
    a = ap.parse_args()
    if a.step == "collect":
        collect(a.weights, a.workers, a.limit)
    else:
        report(a.target, a.quick)


if __name__ == "__main__":
    main()
