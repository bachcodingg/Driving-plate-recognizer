"""Send labelled photos through the gate itself: does it pick the right plate, and what does it decide?

    python -m src.eval.gate_photos --release build/release/de --country de --group dev --labels data/germany/labels.csv

src/eval/real_plates.py is told which plate is meant and measures finding and reading. Here the gate gets only
the photo, as on site. Every labelled plate counts as registered. Prints counts, never a plate.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.dataset import load_image
from ..data.warp import bbox_from_corners, box_iou
from ..engine import ReadEngine
from ..utils.config import REPO_ROOT
from .detection import paint_over


def measure(engine: ReadEngine, df: pd.DataFrame, root: Path = REPO_ROOT, tta: bool = False) -> dict:
    registered, count, ms, painted = set(df.text), Counter(), [], Counter()
    for path, g in df.groupby("path"):
        img = load_image(root / path)
        r = engine.read_frames([img], registered, tta=tta, with_model_b=False)
        ms.append(r.total_ms)
        count[f"decision {r.decision.action}"] += 1
        count["several plates"] += r.best.rivals > 0
        if r.best.corners is None:
            count["no plate found"] += 1
            continue
        box = bbox_from_corners(r.best.corners)
        hit = g[[pd.isna(p.x1) or box_iou(box, (p.x1, p.y1, p.x2, p.y2)) >= 0.3 for p in g.itertuples()]]
        count["another plate than the labelled one" if hit.empty else
              "labelled plate, read right" if r.plate in set(hit.text) else "labelled plate, read wrong"] += 1
        boxes = g[["x1", "y1", "x2", "y2"]].dropna().to_numpy(float)
        if len(boxes):
            # only a hint: a painted patch still looks a little like an empty plate
            p = engine.read_frames([paint_over(img, boxes)], registered, tta=tta, with_model_b=False)
            again = p.best.corners is not None and any(
                box_iou(bbox_from_corners(p.best.corners), b) >= 0.3 for b in boxes)
            painted["photos"] += 1
            painted["painted plate still taken for a plate"] += again
            painted["read as a registered plate"] += p.plate in registered
    return {"photos": int(df.path.nunique()), **dict(sorted(count.items())), "median_ms": round(float(np.median(ms)), 1),
            "plates painted over": dict(painted)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--country", required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--group", choices=["dev"], default="dev", help="the other groups stay closed")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tta", action="store_true", help="read five views of the plate, as the gate does by default")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    engine = ReadEngine(REPO_ROOT / "config.yaml", a.release, verify=True, backend="onnx", threads=a.threads,
                        country=a.country)
    df = pd.read_csv(a.labels, dtype={"text": str})
    res = {"release": engine.version, "detector_min_score": engine.detector_min_score, "views": 5 if a.tta else 1,
           **measure(engine, df[df.group == a.group], tta=a.tta)}
    print(json.dumps(res, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
