"""Measure the whole chain on real, labelled photos of a country: find the plate, then read it.

    python -m src.eval.real_plates --country de --group test --labels data/germany/labels.csv
        --detector build/detector/detector.pt --weights build/de/crnn.pt

The labels file has one row per plate: source, group, path, x1, y1, x2, y2, text. The box says which plate
of the photo is meant; without a box the picture is a close-up of one plate. The text is the plate key with
its gap. The file names real cars, so it stays in data/ and is not committed; only the summary is.

A plate counts as read only if it was found and every character and the position of the gap are right.
Groups: "train" for fine-tuning, "dev" to try things out, "test" only to report, "final" for the one
measurement before a release. A car belongs to one group only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from ..countries import GAP, get_profile
from ..data.dataset import load_image, to_tensor
from ..data.warp import crops_for_reading
from ..models.crnn import build_recognizer
from ..models.decode import decode_batch
from ..models.detector import detect, iou, load_detector
from ..utils.config import REPO_ROOT
from .metrics import char_accuracy
from .release import wilson


def load(path: Path, country: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if get_profile(ckpt["config"].get("country")).code != country:
        raise SystemExit(f"{path} was trained for another country")
    model = build_recognizer(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["config"]


@torch.no_grad()
def read(model, cfg: dict, crops: list, profile, method: str = "beam", batch: int = 64) -> list[tuple[str, float]]:
    mean, std = cfg["preprocess"]["mean"], cfg["preprocess"]["std"]
    out = []
    for i in range(0, len(crops), batch):
        lp = model(torch.stack([to_tensor(c, mean, std) for c in crops[i:i + batch]])).float().numpy()
        out += [(d.text, float(d.confidence)) for d in decode_batch(lp, method, profile=profile)]
    return out


def find(detector, img: np.ndarray, box, min_score: float) -> tuple[np.ndarray, np.ndarray] | None:
    """(image, corners) of the detection on the labelled plate, or None if the plate was missed."""
    if box is None:                                      # a close-up without surroundings: add a border
        edge = max(img.shape[:2]) // 3
        img = cv2.copyMakeBorder(img, edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=(90, 90, 90))
        found = detect(detector, img, min_score)
        return (img, found[0].corners) if found else None
    best = max(detect(detector, img, min_score), key=lambda d: iou(d.box, box), default=None)
    return (img, best.corners) if best is not None and iou(best.box, box) >= 0.3 else None


def summarize(df: pd.DataFrame) -> dict:
    """Per source and in total: plates read completely right, ignoring only the gap, and characters right."""
    res = {}
    for name, g in [*df.groupby("source"), ("all", df)]:
        ok = g.read == g.text
        no_gap = g.read.str.replace(GAP, "") == g.text.str.replace(GAP, "")
        res[name] = {"n": len(g), "found": int(g.found.sum()), "plate_accuracy": round(float(ok.mean()), 4),
                     "ci95": [round(v, 4) for v in wilson(int(ok.sum()), len(g))],
                     "right_except_gap": int((no_gap & ~ok).sum()),
                     "char_accuracy": round(float(char_accuracy(g.read, g.text)), 4)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--country", required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--detector", type=Path, required=True)
    ap.add_argument("--min-score", type=float, default=0.3, help="detections below this score are ignored")
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--group", choices=["dev", "test", "final"], required=True)
    ap.add_argument("--out", type=Path, help="summary (JSON, no plates)")
    ap.add_argument("--reads", type=Path, help="every read with its label (CSV, keep it private)")
    a = ap.parse_args()
    profile = get_profile(a.country)
    model, cfg = load(a.weights, profile.code)
    df = pd.read_csv(a.labels, dtype={"text": str})
    df = df[df.group == a.group].reset_index(drop=True)
    if df.empty:
        raise SystemExit(f'{a.labels} has no plates in the group "{a.group}"')
    bad = [t for t in df.text if not profile.valid(t)]
    if bad:
        raise SystemExit(f"{len(bad)} labels are not valid {profile.code} plates, first: {bad[0]}")
    size = tuple(cfg["preprocess"]["crop_size"])
    detector = load_detector(a.detector)
    crops = []
    for r in df.itertuples():
        box = None if pd.isna(r.x1) else (r.x1, r.y1, r.x2, r.y2)
        hit = find(detector, load_image(REPO_ROOT / r.path), box, a.min_score)
        crops.append([] if hit is None else crops_for_reading(*hit, size, profile))
    df["found"] = [bool(c) for c in crops]
    reads = iter(read(model, cfg, [c for cs in crops for c in cs], profile))
    best = [max((next(reads) for _ in cs), key=lambda r: r[1], default=("", 0.0)) for cs in crops]
    df["read"], df["confidence"] = zip(*best)
    res = summarize(df)
    print(json.dumps(res, indent=2))
    for path, text in ((a.out, json.dumps(res, indent=2) + "\n"), (a.reads, df.to_csv(index=False))):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
