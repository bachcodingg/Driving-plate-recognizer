"""Release evaluation: calibrate the accept threshold, then measure the release on the holdout.

    python -m src.eval.release calibrate --weights build/release [--target 0.995] [--loc-zoom 3] [--device cuda]
    python -m src.eval.release holdout   --weights build/release --baseline weights/cn [--device cuda]
    python -m src.eval.release latency   --weights build/release

calibrate  runs the full product path (LocNet -> warp -> CRNN with test-time augmentation -> plate
           format check) on product_calib and picks the lowest threshold whose automatic decisions
           reach the target accuracy. Writes <weights>/calibration.json.
holdout    runs the same path on product_holdout (never used for training, model selection or
           calibration) and writes reports/results/holdout/: per-condition accuracy, coverage and
           accuracy at the calibrated threshold with 95% Wilson intervals, and the baseline for comparison.
latency    CPU latency of the product path, batch 1, p50/p95.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..data.dataset import load_image
from ..engine import ReadEngine
from ..gate import valid_format
from ..utils.config import REPO_ROOT

SPLITS = REPO_ROOT / "data" / "splits"
DATA = REPO_ROOT / "data"
OUT = REPO_ROOT / "reports" / "results" / "holdout"
NAMES = {"base": "easy daylight (base)", "blur": "blur", "db": "dark / bright", "fn": "far / near",
         "rotate": "rotation", "challenge": "challenge", "weather": "rain / snow / fog", "green": "green plates"}


_ENGINE: ReadEngine | None = None      # one engine per worker process


def _init_worker(weights: Path, device: str, threads: int, backend: str = "torch", loc_zoom: float | None = None) -> None:
    global _ENGINE
    if threads:
        cv2.setNumThreads(1)      # the processes already share the cores
    _ENGINE = ReadEngine(REPO_ROOT / "config.yaml", weights, device=device, threads=threads, backend=backend)
    _ENGINE.loc_zoom = loc_zoom


def _read(path: str, tta: bool) -> tuple[str, float, bool]:
    res = _ENGINE.read_frames([load_image(DATA / path)], None, tta=tta, with_model_b=False,
                              min_confidence=1.1)   # threshold applied afterwards
    return res.plate, res.confidence, res.best is not None and res.best.plausible


def run(weights: Path, split: str, tta: bool, limit: int | None = None, device: str = "cpu",
        workers: int = 1, backend: str = "torch", loc_zoom: float | None = None) -> pd.DataFrame:
    """Read every image of the split. With workers > 1 the images are shared out over processes;
    the rows stay in split order."""
    df = pd.read_csv(SPLITS / f"{split}.csv")
    if "synthetic" in set(df["subset"]):
        raise SystemExit(f"{split} contains synthetic images: calibrate and measure on real photos only")
    if limit:
        df = df.groupby("subset").head(limit)
    bar = dict(total=len(df), desc=f"{split} tta={tta}", mininterval=5)
    if workers > 1:
        threads = max(2, (os.cpu_count() or 4) // workers - 1)      # leave a few cores for the rest of the machine
        with ProcessPoolExecutor(workers, initializer=_init_worker,
                                 initargs=(weights, device, threads, backend, loc_zoom)) as pool:
            reads = list(tqdm(pool.map(_read, df["path"], repeat(tta), chunksize=8), **bar))
    else:
        _init_worker(weights, device, 0, backend, loc_zoom)
        reads = [_read(p, tta) for p in tqdm(df["path"], **bar)]
    rows = [{"path": r["path"], "subset": r["subset"], "gt": r["text"], "pred": plate, "conf": conf,
             "valid": valid_format(plate), "plausible": plausible}
            for (_, r), (plate, conf, plausible) in zip(df.iterrows(), reads, strict=True)]
    out = pd.DataFrame(rows)
    out["correct"] = out["pred"] == out["gt"]
    # a read the gate could auto-decide: valid plate format and a plausible plate region
    out["eligible"] = out["valid"] & out["plausible"]
    return out


def pick_threshold(df: pd.DataFrame, target: float) -> tuple[float, float, float]:
    """Lowest threshold t such that eligible reads with conf >= t are at least `target` correct."""
    d = df[df["eligible"]].sort_values("conf", ascending=False)
    if d.empty:
        return 1.0, 0.0, float("nan")
    acc = d["correct"].cumsum().to_numpy() / np.arange(1, len(d) + 1)
    ok = np.where(acc >= target)[0]
    if len(ok) == 0:
        return 1.0, 0.0, float("nan")
    k = ok.max()
    t = float(d["conf"].iloc[k])
    acc_at, cov = float(acc[k]), (k + 1) / len(df)
    return t, cov, acc_at


def at_threshold(df: pd.DataFrame, t: float) -> pd.Series:
    return df["eligible"] & (df["conf"] >= t)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; stays honest when there are no errors (k == n)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(centre - half), float(min(1.0, centre + half))


def summarize(df: pd.DataFrame, t: float) -> pd.DataFrame:
    rows = []
    for sub, g in [("all", df)] + sorted(df.groupby("subset"), key=lambda kv: list(NAMES).index(kv[0])
                                         if kv[0] in NAMES else 99):
        acc_mask = at_threshold(g, t)
        acc = g.loc[acc_mask, "correct"].to_numpy(dtype=float)
        lo, hi = wilson(int(acc.sum()), len(acc))
        rows.append({"condition": "all conditions" if sub == "all" else NAMES.get(sub, sub), "images": len(g),
                     "plate accuracy (every read)": round(g["correct"].mean(), 4),
                     "decided automatically": round(acc_mask.mean(), 4),
                     "accuracy when decided automatically": round(acc.mean(), 4) if len(acc) else None,
                     "95% CI": f"{lo:.3f} to {hi:.3f}" if len(acc) else "-",
                     "wrong automatic decisions": int((~g.loc[acc_mask, "correct"]).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["calibrate", "holdout", "latency"])
    ap.add_argument("--weights", type=Path, default=REPO_ROOT / "build" / "release")
    ap.add_argument("--baseline", type=Path, help="weights of the previous release, for comparison")
    ap.add_argument("--target", type=float, default=0.995)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=1, help="reader processes; on a 16 GB laptop with a GPU use 3 (about 2 GB of memory each)")
    ap.add_argument("--backend", choices=["onnx", "torch"], default="onnx", help="onnx is what the product runs; use torch with --device cuda")
    ap.add_argument("--loc-zoom", type=float, help="calibrate: second LocNet pass at this zoom, stored with the release")
    ap.add_argument("--reads", type=Path, help="calibrate: saved reads of product_calib made with these weights and settings")
    ap.add_argument("--baseline-reads", type=Path,
                    help="holdout: saved predictions.csv of the --baseline release, instead of reading the images again")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--limit", type=int, help="images per subset (quick runs)")
    a = ap.parse_args()
    if a.device != "cpu":
        a.backend = "torch"        # the ONNX sessions run on the CPU
    tta = not a.no_tta
    cfg_path = REPO_ROOT / "config.yaml"

    if a.step == "calibrate":
        if a.reads:
            df = pd.read_csv(a.reads, keep_default_na=False)
            if df["path"].tolist() != pd.read_csv(SPLITS / "product_calib.csv")["path"].tolist():
                raise SystemExit("--reads does not cover product_calib in order")
        else:
            df = run(a.weights, "product_calib", tta, a.limit, a.device, a.workers, a.backend, a.loc_zoom)
        t, cov, acc = pick_threshold(df, a.target)
        green = bool((df["subset"] == "green").any() and df.loc[df["subset"] == "green", "correct"].mean() > 0.5)
        cal = {"threshold": round(t, 6), "target_accuracy": a.target, "calib_coverage": round(cov, 4),
               "calib_accuracy": round(acc, 4), "tta": tta, "n": len(df), "green": green,
               "split": "product_calib", "plate_accuracy": round(float(df["correct"].mean()), 4)}
        if a.loc_zoom:
            cal["loc_zoom"] = a.loc_zoom
        (a.weights / "calibration.json").write_text(
            json.dumps(cal, indent=2) + "\n", encoding="utf-8", newline="\n")   # LF: git and the manifest hash must agree
        df.to_csv(a.weights / "calib_predictions.csv", index=False, encoding="utf-8")
        print(json.dumps(cal, indent=2))

    elif a.step == "holdout":
        cal = json.loads((a.weights / "calibration.json").read_text(encoding="utf-8"))
        OUT.mkdir(parents=True, exist_ok=True)
        df = run(a.weights, "product_holdout", cal.get("tta", tta), a.limit, a.device, a.workers,
                 a.backend, cal.get("loc_zoom"))
        df.to_csv(OUT / "predictions.csv", index=False, encoding="utf-8")
        table = summarize(df, cal["threshold"])
        table.to_csv(OUT / "rejection.csv", index=False, encoding="utf-8")
        summary = {"threshold": cal["threshold"], "target_accuracy": cal["target_accuracy"], "tta": cal.get("tta"),
                   "table": table.to_dict(orient="records"),
                   "note": (f"Product path: LocNet, warp, CRNN with test-time augmentation, plate format check. "
                            f"Threshold {cal['threshold']:.3f} chosen on product_calib for "
                            f"{cal['target_accuracy']:.1%} accuracy of automatic decisions; this holdout was never "
                            f"used for training, model selection or calibration.")}
        if a.baseline:
            bl = ReadEngine(cfg_path, a.baseline, device=a.device)
            if a.baseline_reads:
                bdf = pd.read_csv(a.baseline_reads, keep_default_na=False)
                if bdf["path"].tolist() != df["path"].tolist():
                    raise SystemExit("--baseline-reads does not cover the same images in the same order")
            else:
                bdf = run(a.baseline, "product_holdout", bl.calibration.get("tta", False), a.limit, a.device,
                          a.workers, a.backend, bl.loc_zoom)
            bdf.to_csv(OUT / "baseline_predictions.csv", index=False, encoding="utf-8")
            bt, bcov, bacc = pick_threshold(bdf, cal["target_accuracy"])   # baseline's best case (oracle)
            base_thr = bl.default_threshold() or 0.0
            summary["baseline"] = {
                "plate_accuracy": round(float(bdf["correct"].mean()), 4),
                "per_condition": bdf.groupby("subset")["correct"].mean().round(4).to_dict(),
                "at_frozen_threshold": {"threshold": base_thr,
                                        "coverage": round(float(at_threshold(bdf, base_thr).mean()), 4),
                                        "accuracy": round(float(bdf.loc[at_threshold(bdf, base_thr), "correct"].mean()), 4)},
                "oracle_coverage_at_target": round(bcov, 4)}
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(table.to_string(index=False))
        if "baseline" in summary:
            print("baseline:", json.dumps(summary["baseline"], indent=2, ensure_ascii=False))

    else:
        eng = ReadEngine(cfg_path, a.weights, device="cpu", backend=a.backend)
        df = pd.read_csv(SPLITS / "product_holdout.csv").sample(n=200, random_state=0)
        imgs = [load_image(DATA / p) for p in df["path"]]
        cal = json.loads((a.weights / "calibration.json").read_text(encoding="utf-8")) \
            if (a.weights / "calibration.json").exists() else {}
        use_tta = cal.get("tta", tta)
        for im in imgs[:10]:
            eng.read_frames([im], None, tta=use_tta, with_model_b=False)     # warm-up
        ms = []
        for im in imgs:
            t0 = time.perf_counter()
            eng.read_frames([im], None, tta=use_tta, with_model_b=False)
            ms.append((time.perf_counter() - t0) * 1000)
        out = {"p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
               "mean_ms": round(float(np.mean(ms)), 1), "tta": use_tta, "images": len(ms), "backend": a.backend,
               "cpu": platform.processor(), "machine": platform.platform()}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "latency.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(out)


if __name__ == "__main__":
    main()
