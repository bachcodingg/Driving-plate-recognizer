"""Measure the plate detector on the test photos of Open Images.

    python -m src.eval.detection --weights build/detector/detector.pt --threshold 0.35

The threshold must come from the validation photos (it is printed during training and stored in the
checkpoint, which is the default here). The test photos are never used to choose anything.
Reported: how many plates are found, how many detections are wrong, and how often a photo without a
visible plate gets one anyway. For the last number the plates of a photo are painted over.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import load_image
from ..models.detector import detect, iou, load_detector
from ..train.train_detector import read_boxes
from .release import wilson

WIDTHS = ((40, 80), (80, 160), (160, 10**6))


def paint_over(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """The photo with every plate replaced by the mean colour of its surroundings."""
    out = img.copy()
    h, w = img.shape[:2]
    for x1, y1, x2, y2 in boxes:
        mx, my = 0.15 * (x2 - x1), 0.25 * (y2 - y1)
        a, b, c, d = (int(max(x1 - mx, 0)), int(max(y1 - my, 0)), int(min(x2 + mx, w)), int(min(y2 + my, h)))
        ring = img[max(b - 6, 0):d + 6, max(a - 6, 0):c + 6].reshape(-1, 3)
        out[b:d, a:c] = np.median(ring, axis=0)
    return out


def measure(model, photos, threshold: float, zoom: bool = True) -> dict:
    found = {w: [0, 0] for w in WIDTHS}
    overlaps, right, wrong, false_alarm, ms = [], 0, 0, 0, []
    for path, boxes, usable in photos:
        img = load_image(path)
        px = boxes * np.tile([img.shape[1], img.shape[0]], 2)
        t0 = time.perf_counter()
        dets = detect(model, img, threshold, zoom=zoom)
        ms.append((time.perf_counter() - t0) * 1000)
        best = np.zeros(len(px))
        for d in dets:
            o = np.array([iou(d.box, b) for b in px])
            best = np.maximum(best, o)
            if d.box[2] - d.box[0] >= 40:
                right, wrong = right + (o.max() >= 0.5), wrong + (o.max() < 0.5)
        for b, o, ok in zip(px, best, usable):
            for lo, hi in WIDTHS:
                if ok and lo <= b[2] - b[0] < hi:
                    found[(lo, hi)][0] += int(o >= 0.5)
                    found[(lo, hi)][1] += 1
                    if o >= 0.5:
                        overlaps.append(o)
        false_alarm += bool(detect(model, paint_over(img, px), threshold, zoom=False))
    k, n = (sum(v[i] for v in found.values()) for i in (0, 1))

    def rate(a, b):
        return {"n": int(b), "share": round(a / max(b, 1), 4), "ci95": [round(v, 4) for v in wilson(int(a), int(b))]}

    return {"threshold": threshold, "photos": len(photos), "found": rate(k, n),
            "found_by_width_px": {f"{lo}-{hi if hi < 10**6 else ''}": rate(*v) for (lo, hi), v in found.items()},
            "detections_correct": rate(right, right + wrong), "mean_iou_of_found": round(float(np.mean(overlaps)), 4),
            "photos_with_plates_painted_over_still_detected": rate(false_alarm, len(photos)),
            "median_ms_per_photo": round(float(np.median(ms)), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--threshold", type=float, help="default: the one stored with the weights")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    stored = torch.load(a.weights, map_location="cpu", weights_only=True).get("val", {}).get("threshold")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = measure(load_detector(a.weights, dev), read_boxes("test")[:a.limit], a.threshold or stored) | {"device": dev}
    print(json.dumps(res, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
