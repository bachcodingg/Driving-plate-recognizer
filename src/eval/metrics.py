"""Metrics for localization, recognition, rejection and speed (section 5 of the brief)."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from ..data.charset import ALNUM
from ..data.warp import bbox_from_corners, box_iou

# ---------------------------------------------------------------- localization


def localization_metrics(pred_corners: np.ndarray, gt_corners: np.ndarray, iou_threshold: float = 0.7) -> dict:
    """pred/gt: (N, 4, 2) pixel corners. A missing prediction (NaN) counts as IoU 0."""
    ious, errs = [], []
    for p, g in zip(pred_corners, gt_corners):
        if np.isnan(p).any():
            ious.append(0.0)
            errs.append(np.nan)
            continue
        ious.append(box_iou(bbox_from_corners(p), bbox_from_corners(g)))
        errs.append(float(np.linalg.norm(p - g, axis=1).mean()))
    ious = np.array(ious)
    return {
        "iou": float(ious.mean()),
        f"acc@{iou_threshold}": float((ious > iou_threshold).mean()),
        "corner_err_px": float(np.nanmean(errs)) if not np.isnan(errs).all() else float("nan"),
        "missed": int(np.isnan(np.asarray(errs, dtype=float)).sum()),
        "n": len(ious),
    }


def per_plate_iou(pred_corners: np.ndarray, gt_corners: np.ndarray) -> np.ndarray:
    return np.array([0.0 if np.isnan(p).any() else box_iou(bbox_from_corners(p), bbox_from_corners(g))
                     for p, g in zip(pred_corners, gt_corners)])

# ---------------------------------------------------------------- recognition


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (insertions, deletions, substitutions)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def plate_correct(preds, gts) -> np.ndarray:
    return np.array([p == g for p, g in zip(preds, gts)], dtype=bool)


def char_accuracy(preds, gts) -> float:
    """1 - CER, CER = edit distance / ground-truth length, averaged over plates."""
    return float(1.0 - np.mean([edit_distance(p, g) / max(len(g), 1) for p, g in zip(preds, gts)]))


def per_position_accuracy(preds, gts, length: int = 7) -> list[float]:
    out = []
    for k in range(length):
        out.append(float(np.mean([len(p) > k and p[k] == g[k] for p, g in zip(preds, gts)])))
    return out


def accuracy_without_province(preds, gts) -> float:
    return float(np.mean([p[1:] == g[1:] for p, g in zip(preds, gts)]))


def _aligned_pairs(preds, gts, null: str = "∅"):
    """Position-aligned (true, pred) character pairs; missing positions become `null`."""
    ys, ps = [], []
    for p, g in zip(preds, gts):
        for k, ch in enumerate(g):
            ys.append(ch)
            ps.append(p[k] if k < len(p) else null)
    return ys, ps


def macro_prf(preds, gts) -> dict:
    ys, ps = _aligned_pairs(preds, gts)
    labels = sorted(set(ys))
    p, r, f, _ = precision_recall_fscore_support(ys, ps, labels=labels, average="macro", zero_division=0)
    return {"macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f)}


def alnum_confusion(preds, gts) -> tuple[np.ndarray, list[str]]:
    """Confusion matrix over letters + digits (positions 2..7)."""
    ys, ps = [], []
    for p, g in zip(preds, gts):
        for k in range(1, len(g)):
            if k < len(p) and g[k] in ALNUM and p[k] in ALNUM:
                ys.append(g[k])
                ps.append(p[k])
    return confusion_matrix(ys, ps, labels=ALNUM), list(ALNUM)


def top_confusions(preds, gts, k: int = 10) -> list[tuple[str, str, int]]:
    """Most frequent (true, predicted) character substitutions, position aligned."""
    ys, ps = _aligned_pairs(preds, gts)
    cnt = Counter((y, p) for y, p in zip(ys, ps) if y != p)
    return [(y, p, n) for (y, p), n in cnt.most_common(k)]


def recognition_metrics(preds, gts) -> dict:
    correct = plate_correct(preds, gts)
    out = {
        "n": len(gts),
        "plate_acc": float(correct.mean()) if len(gts) else float("nan"),
        "plate_acc_no_province": accuracy_without_province(preds, gts),
        "char_acc": char_accuracy(preds, gts),
    }
    out.update(macro_prf(preds, gts))
    for k, v in enumerate(per_position_accuracy(preds, gts)):
        out[f"pos{k + 1}_acc"] = v
    return out

# ---------------------------------------------------------------- rejection (E7)


def coverage_curve(confidence: np.ndarray, correct: np.ndarray) -> pd.DataFrame:
    """Accept plates with confidence >= threshold. One row per distinct threshold."""
    order = np.argsort(-confidence, kind="stable")
    conf, corr = confidence[order], correct[order].astype(float)
    n = len(conf)
    cum_correct = np.cumsum(corr)
    accepted = np.arange(1, n + 1)
    # keep the last index of each run of equal confidences
    last = np.r_[conf[1:] != conf[:-1], True]
    return pd.DataFrame({
        "threshold": conf[last],
        "coverage": accepted[last] / n,
        "accepted_acc": cum_correct[last] / accepted[last],
    })


def choose_threshold(confidence: np.ndarray, correct: np.ndarray, target_acc: float) -> dict:
    """Lowest threshold (max coverage) whose accepted accuracy meets the target. Use on val only."""
    curve = coverage_curve(confidence, correct)
    ok = curve[curve["accepted_acc"] >= target_acc]
    if ok.empty:
        row = curve.iloc[0]
        return {"threshold": float(row["threshold"]), "coverage": float(row["coverage"]),
                "accepted_acc": float(row["accepted_acc"]), "target_met": False}
    row = ok.iloc[ok["coverage"].argmax()]
    return {"threshold": float(row["threshold"]), "coverage": float(row["coverage"]),
            "accepted_acc": float(row["accepted_acc"]), "target_met": True}


def apply_threshold(confidence: np.ndarray, correct: np.ndarray, threshold: float) -> dict:
    accepted = confidence >= threshold
    return {
        "coverage": float(accepted.mean()),
        "accepted_acc": float(correct[accepted].mean()) if accepted.any() else float("nan"),
        "n_accepted": int(accepted.sum()),
    }

# ---------------------------------------------------------------- speed


def latency_summary(ms: list[float] | np.ndarray) -> dict:
    ms = np.asarray(ms, dtype=float)
    return {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)), "mean_ms": float(ms.mean())}
