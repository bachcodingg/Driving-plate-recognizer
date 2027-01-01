"""Set the confidence limit of a country's gate on real plates, and measure it once on the final ones.

    python -m src.eval.gate_threshold set   --release <folder> --country de --labels labels.csv --out threshold.json
    python -m src.eval.gate_threshold final --release <folder> --country de --labels labels.csv --out final.json

"set" uses the group dev without the photos the detector was trained on, "final" the group final. Both send the photo through the gate itself, with five views
of the plate. A limit is only written if enough plates support it: at least 99.5% of the automatic decisions
right, with the lower end of the 95% interval at 99.0%. Without any mistake that takes 381 automatic decisions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ..data.dataset import load_image
from ..data.warp import bbox_from_corners, box_iou
from ..engine import ReadEngine
from ..gate import REVIEW
from ..utils.config import REPO_ROOT
from .release import wilson

TARGET, LOWER = 0.995, 0.99


def reads(engine: ReadEngine, df: pd.DataFrame, root: Path = REPO_ROOT) -> pd.DataFrame:
    """One row per photo: confidence, right or wrong, and whether the gate could decide it at all."""
    rows = []
    for path, g in df.groupby("path"):
        r = engine.read_frames([load_image(root / path)], tta=True, with_model_b=False, min_confidence=0.0)
        if r.best.corners is None:
            rows.append({"path": path, "labelled": True, "conf": 0.0, "right": False, "automatic": False})
            continue
        box = bbox_from_corners(r.best.corners)
        hit = [p.text for p in g.itertuples() if pd.isna(p.x1) or box_iou(box, (p.x1, p.y1, p.x2, p.y2)) >= 0.3]
        rows.append({"path": path, "labelled": bool(hit), "conf": r.confidence, "right": r.plate in hit,
                     "automatic": r.decision.action != REVIEW})
    return pd.DataFrame(rows)


def choose(d: pd.DataFrame) -> dict:
    """The lowest limit whose automatic decisions are good enough, or None with the reason."""
    d = d[d.labelled]
    a = d[d.automatic].sort_values("conf", ascending=False).reset_index(drop=True)
    best = None
    for k in range(1, len(a) + 1):
        if k < len(a) and a.conf[k] == a.conf[k - 1]:
            continue                                            # equal confidences pass or fail together
        right = int(a.right[:k].sum())
        if right / k >= TARGET and wilson(right, k)[0] >= LOWER:
            best = {"threshold": float(a.conf[k - 1]), "decided": k, "right": right}
    res = {"plates": len(d), "automatic without a limit": len(a), "of these right": int(a.right.sum())}
    if best is None:
        return res | {"threshold": None, "why": "Too few plates, or too many mistakes among the confident reads: "
                                                "at least 381 automatic decisions without a mistake are needed."}
    return res | best


def at_limit(d: pd.DataFrame, limit: float) -> dict:
    d = d[d.labelled]
    a = d[d.automatic & (d.conf >= limit)]
    right, low_high = int(a.right.sum()), wilson(int(a.right.sum()), len(a))
    return {"plates": len(d), "threshold": limit, "decided": len(a), "right": right, "wrong": len(a) - right,
            "ci95": [round(v, 4) for v in low_high] if len(a) else None,
            "passed": bool(len(a) and right / len(a) >= TARGET and low_high[0] >= LOWER)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["set", "final"])
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--country", required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="result (JSON, no plates)")
    a = ap.parse_args()
    engine = ReadEngine(REPO_ROOT / "config.yaml", a.release, verify=True, backend="onnx", country=a.country)
    df = pd.read_csv(a.labels, dtype={"text": str})
    df = df[df.group == ("dev" if a.step == "set" else "final")]
    df = df[~df.path.str.contains("openimages/train/")]         # the detector was trained on those photos
    if df.empty:
        raise SystemExit("There are no plates for this step yet (weeks 10 and 11).")
    if a.step == "final" and engine.default_threshold() is None:
        raise SystemExit("This release has no confidence limit, so there is nothing to measure.")
    d = reads(engine, df)
    res = {"release": engine.version, "photos": len(d), "another plate chosen": int((~d.labelled).sum()),
           **(choose(d) if a.step == "set" else at_limit(d, engine.default_threshold()))}
    print(json.dumps(res, indent=2))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
