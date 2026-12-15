"""E5: collect the ablation runs (validation only) into one table.

Each ablation is a normal training run with config overrides, e.g.

    python -m src.train.train_crnn --set augment.enabled=false crnn.weights_name=crnn_noaug.pt
    python -m src.train.train_crnn --set crnn.head=multihead crnn.weights_name=crnn_7head.pt
    python -m src.train.train_crnn --set crnn.use_lstm=false crnn.weights_name=crnn_convonly.pt
    python -m src.train.train_svm  --set svm.pca_variance=null svm.weights_name=hog_svm_nopca.joblib

This script reads every run folder and reports the best validation score with the settings
that differ between runs. Test data is never touched.

    python -m src.eval.ablations
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from ..utils.config import load_config


def crnn_runs(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for run in sorted(runs_dir.glob("crnn-*")):
        if not (run / "log.jsonl").exists():
            continue
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        log = pd.read_json(run / "log.jsonl", lines=True)
        rows.append({
            "run": run.name, "head": cfg["crnn"]["head"], "bilstm": cfg["crnn"]["use_lstm"],
            "augment": cfg["augment"]["enabled"], "lr": cfg["crnn"]["lr"], "epochs_run": len(log),
            "best_val_plate_acc": float(log["val_plate_acc"].max()),
            "git": (run / "git_hash.txt").read_text().strip() if (run / "git_hash.txt").exists() else "",
        })
    return pd.DataFrame(rows)


def locnet_runs(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for run in sorted(runs_dir.glob("locnet-*")):
        if not (run / "log.jsonl").exists():
            continue
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        log = pd.read_json(run / "log.jsonl", lines=True)
        best = log.loc[log["val_iou"].idxmax()]
        rows.append({
            "run": run.name, "patience": cfg["locnet"]["patience"], "epochs_run": len(log),
            "best_epoch": int(best["epoch"]), "best_val_iou": float(best["val_iou"]),
            "best_val_acc@0.7": float(best["val_acc"]),
            "weights": cfg["locnet"].get("weights_name", "locnet.pt"),
        })
    return pd.DataFrame(rows)


def svm_runs(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for run in sorted(runs_dir.glob("svm*")):
        f = run / "svm_summary.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        rows.append({
            "run": run.name, "segmentation": s.get("segmentation", "projection"),  # older runs: projection
            "pca": s["pca_variance"], "linear": s["linear"], "train_plates": s["train_plates"],
            "val_plate_acc": s["val_plate_acc"], "fallback_rate_val": s["fallback_rate"]["val"],
            **{f"{g}_val_char_acc": v["best"]["val_acc"] for g, v in s["groups"].items()},
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    runs = Path(cfg["paths"]["runs_dir"])
    out = Path(cfg["paths"]["figures_dir"]).parent / "results" / "val"
    out.mkdir(parents=True, exist_ok=True)
    c, s, l = crnn_runs(runs), svm_runs(runs), locnet_runs(runs)
    l.to_csv(out / "e5_ablations_locnet.csv", index=False)
    print("LocNet runs:\n", l.to_string(index=False) if len(l) else "none", "\n")
    c.to_csv(out / "e5_ablations_crnn.csv", index=False)
    s.to_csv(out / "e5_ablations_svm.csv", index=False)
    print("CRNN runs:\n", c.to_string(index=False) if len(c) else "none")
    print("\nSVM runs:\n", s.to_string(index=False) if len(s) else "none")


if __name__ == "__main__":
    main()
