"""Run the experiments (E1-E4, E6-E9) on one split and write tables to reports/results/<split>/.

    python -m src.eval.evaluate --split val                      # weeks 2-4: tuning, threshold choice
    python -m src.eval.evaluate --split test --open-test-set     # week 5, ONCE, after models are frozen
    python -m src.eval.evaluate --split ood  --open-test-set     # week 5, CCPD-Green (E9)

On val, the accept/review thresholds for E7 are chosen and frozen to weights/cn/thresholds.json.
On test/ood they are only applied. Opening the test set leaves a marker file; a second run
is refused unless --force-reopen is given (and must then be declared in the report).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..data.dataset import image_root, load_image, read_split, to_tensor
from ..data.warp import corners_from_row, denormalize_corners, warp_plate
from ..models.decode import decode_batch
from ..models.hsv_localizer import localize_hsv
from ..pipeline import PlateReader
from ..utils.config import git_hash, load_config, set_seed
from . import metrics as M
from .stats import bootstrap_ci, mcnemar, paired_bootstrap_diff

MODELS = ("crnn", "svm")


class _LocInput(Dataset):
    """Full image -> LocNet tensor, original size and the HSV baseline's corners."""

    def __init__(self, df, root, cfg, run_hsv: bool):
        self.df, self.root, self.run_hsv = df, root, run_hsv
        self.h, self.w = cfg["preprocess"]["loc_size"]
        self.mean, self.std = cfg["preprocess"]["mean"], cfg["preprocess"]["std"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        import cv2

        img = load_image(self.root / self.df.iloc[i]["path"])
        h0, w0 = img.shape[:2]
        hsv = localize_hsv(img) if self.run_hsv else None
        hsv = np.full((4, 2), np.nan, np.float32) if hsv is None else hsv
        x = to_tensor(cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA), self.mean, self.std)
        return x, torch.tensor([w0, h0]), torch.from_numpy(hsv)


class _Crops(Dataset):
    """Ground-truth crop and predicted-corner crop of the same image."""

    def __init__(self, df, root, pred_corners, size):
        self.df, self.root, self.pred, self.size = df, root, pred_corners, size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = load_image(self.root / row["path"])
        gt = warp_plate(img, corners_from_row(row), self.size)
        p = self.pred[i] if self.pred is not None else None
        loc = warp_plate(img, p, self.size) if p is not None and not np.isnan(p).any() else np.zeros_like(gt)
        return gt, loc


def _transpose(batch):
    """Collate (gt, loc) pairs into two tuples. Module-level so Windows workers can pickle it."""
    return tuple(zip(*batch))


def localize_all(reader: PlateReader, df, root, cfg, workers: int, dev) -> tuple[np.ndarray | None, np.ndarray]:
    dl = DataLoader(_LocInput(df, root, cfg, run_hsv=True), batch_size=64, num_workers=workers)
    loc, hsv = [], []
    with torch.no_grad():
        for x, size, h in tqdm(dl, desc="localize"):
            hsv.append(h.numpy())
            if reader.locnet is not None:
                p = reader.locnet(x.to(dev)).cpu().numpy()
                loc += [denormalize_corners(pi, int(s[0]), int(s[1])) for pi, s in zip(p, size.numpy())]
    return (np.stack(loc) if loc else None), np.concatenate(hsv)


def recognize_all(reader: PlateReader, crops: list[np.ndarray], prefix: str, batch: int = 256) -> dict:
    out: dict[str, list] = {}
    if reader.crnn is not None:
        methods = ["multihead"] if reader.crnn_head == "multihead" else ["beam", "greedy"]
        for i in tqdm(range(0, len(crops), batch), desc=f"crnn {prefix}"):
            lp = reader.crnn_log_probs(crops[i:i + batch])
            for m in methods:
                dec = decode_batch(lp, m, reader.beam_width)
                key = "crnn" if m in ("beam", "multihead") else "crnn_greedy"
                out.setdefault(f"{prefix}_{key}", []).extend(d.text for d in dec)
                out.setdefault(f"{prefix}_{key}_conf", []).extend(d.confidence for d in dec)
    if reader.svm is not None:
        res = []
        for i in tqdm(range(0, len(crops), batch), desc=f"svm {prefix}"):
            res += reader.svm.predict_many(crops[i:i + batch])
        out[f"{prefix}_svm"] = [r.text for r in res]
        out[f"{prefix}_svm_conf"] = [r.confidence for r in res]
        out[f"{prefix}_svm_fallback"] = [r.fallback for r in res]
    return out


def failure_cause(row, model: str, source: str, blur_hi: float, iou_thr: float) -> str:
    gt, pred = row["text"], row[f"{source}_{model}"]
    if source == "loc" and row.get("loc_iou", 1.0) < iou_thr:
        return "localization"
    if model == "svm" and row.get(f"{source}_svm_fallback", False):
        return "segmentation"
    if len(pred) == len(gt) and pred[1:] == gt[1:] and pred[0] != gt[0]:
        return "wrong province"
    if row["subset"] == "blur" or row["blur"] >= blur_hi:
        return "blur"
    if row["subset"] in ("rotate", "tilt") or abs(row["tilt_h"] - 90) + abs(row["tilt_v"] - 90) > 30:
        return "tilt/rotation"
    return "other"


def summarize_recognition(pred: pd.DataFrame, sources: list[str], models: list[str], n_boot: int, seed: int):
    rows, tests = [], []
    groups = [("all", pred)] + list(pred.groupby("subset"))
    for subset, g in groups:
        for src in sources:
            for model in models:
                col = f"{src}_{model}"
                if col not in g:
                    continue
                m = M.recognition_metrics(g[col].tolist(), g["text"].tolist())
                ci = bootstrap_ci(M.plate_correct(g[col], g["text"]), n_boot, seed=seed)
                rows.append({"subset": subset, "crops": src, "model": model, **m,
                             "plate_acc_lo": ci["lo"], "plate_acc_hi": ci["hi"]})
            if f"{src}_crnn" in g and f"{src}_svm" in g:
                a = M.plate_correct(g[f"{src}_crnn"], g["text"])
                b = M.plate_correct(g[f"{src}_svm"], g["text"])
                tests.append({"subset": subset, "crops": src, **mcnemar(a, b),
                              **{f"diff_{k}": v for k, v in paired_bootstrap_diff(a, b, n_boot, seed=seed).items()}})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def measure_latency(cfg: dict, df, root, n: int) -> dict:
    """End-to-end CPU latency at batch size 1 (load excluded): LocNet + warp + recognizer."""
    torch.set_num_threads(max(1, torch.get_num_threads()))
    reader = PlateReader(cfg, device="cpu")
    if reader.locnet is None:
        return {}
    out = {}
    imgs = [load_image(root / p) for p in df["path"].head(n)]
    for model in MODELS:
        if (model == "crnn" and reader.crnn is None) or (model == "svm" and reader.svm is None):
            continue
        times = []
        for img in imgs:
            t0 = time.perf_counter()
            corners, _ = reader.localize(img, "locnet")
            crop = reader.warp(img, corners)
            reader.read_crnn(crop) if model == "crnn" else reader.read_svm(crop)
            times.append((time.perf_counter() - t0) * 1000)
        size = reader.sizes_mb.get("locnet", 0) + reader.sizes_mb.get(model, 0)
        out[model] = {**M.latency_summary(times[1:] if len(times) > 1 else times), "model_size_mb": size}
    return out


def guard_test(out_dir: Path, split: str, force: bool) -> None:
    marker = out_dir / "OPENED.txt"
    if marker.exists() and not force:
        raise SystemExit(f"{split} set was already opened ({marker.read_text().strip()}). "
                         "Re-running breaks the evaluation protocol; use --force-reopen and declare it.")
    out_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"opened {time.strftime('%Y-%m-%d %H:%M:%S')} at git {git_hash()}\n", encoding="utf-8")


def evaluate(cfg: dict, split: str, workers: int = 4, open_test: bool = False, force_reopen: bool = False,
             limit: int | None = None) -> Path:
    set_seed(cfg["seed"])
    out_dir = Path(cfg["paths"]["figures_dir"]).parent / "results" / split
    if split in ("test", "ood"):
        if not open_test:
            raise SystemExit(f"Evaluating on {split} needs --open-test-set (week 5, models frozen).")
        guard_test(out_dir, split, force_reopen)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = PlateReader(cfg, device=str(dev))
    if reader.crnn is None and reader.svm is None:
        raise SystemExit("no recognizer weights found in the weights folder")
    df = read_split(cfg, split)
    if limit:
        df = df.head(limit).reset_index(drop=True)
    root = image_root(cfg, split)
    n_boot, seed, iou_thr = cfg["eval"]["bootstrap_samples"], cfg["seed"], cfg["eval"]["iou_threshold"]
    gt_corners = np.stack([corners_from_row(r) for _, r in df.iterrows()])

    # ---- E1: localization
    loc_corners, hsv_corners = localize_all(reader, df, root, cfg, workers, dev)
    e1 = []
    for subset, idx in [("all", df.index)] + list(df.groupby("subset").groups.items()):
        idx = np.asarray(idx)
        if loc_corners is not None:
            e1.append({"subset": subset, "localizer": "locnet", **M.localization_metrics(loc_corners[idx], gt_corners[idx], iou_thr)})
        e1.append({"subset": subset, "localizer": "hsv", **M.localization_metrics(hsv_corners[idx], gt_corners[idx], iou_thr)})
    pd.DataFrame(e1).to_csv(out_dir / "e1_localization.csv", index=False)

    # ---- crops
    size = tuple(cfg["preprocess"]["crop_size"])
    dl = DataLoader(_Crops(df, root, loc_corners, size), batch_size=64, num_workers=workers,
                    collate_fn=_transpose)
    gt_crops, loc_crops = [], []
    for g, l in tqdm(dl, desc="warp"):
        gt_crops += list(g)
        loc_crops += list(l)

    # ---- E2 / E3 / E8: recognition
    pred = df[["path", "subset", "text", "blur", "tilt_h", "tilt_v"]].copy()
    sources = ["gt"]
    pred = pred.assign(**recognize_all(reader, gt_crops, "gt"))
    if loc_corners is not None:
        sources.append("loc")
        pred["loc_iou"] = M.per_plate_iou(loc_corners, gt_corners)
        pred = pred.assign(**recognize_all(reader, loc_crops, "loc"))
        pred[[f"loc_{c}" for c in ("tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y")]] = loc_corners.reshape(-1, 8)
    pred.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")

    models = [m for m in ("crnn", "crnn_greedy", "svm") if f"gt_{m}" in pred]
    rec, tests = summarize_recognition(pred, sources, models, n_boot, seed)
    rec.to_csv(out_dir / "e2_e3_e4_recognition.csv", index=False, encoding="utf-8")
    tests.to_csv(out_dir / "mcnemar.csv", index=False)
    print(rec[rec["model"] != "crnn_greedy"][["subset", "crops", "model", "plate_acc", "plate_acc_lo", "plate_acc_hi"]].to_string(index=False))

    # ---- E7: confidence and rejection (deployed system = LocNet crops when available)
    src = "loc" if "loc" in sources else "gt"
    thr_path = Path(cfg["paths"]["weights_dir"]) / "thresholds.json"
    target = cfg["eval"]["targets"]["accepted_accuracy"]
    e7, thresholds = [], {}
    for model in ("crnn", "svm"):
        if f"{src}_{model}" not in pred:
            continue
        conf = pred[f"{src}_{model}_conf"].to_numpy(float)
        corr = M.plate_correct(pred[f"{src}_{model}"], pred["text"])
        M.coverage_curve(conf, corr).to_csv(out_dir / f"e7_coverage_{model}.csv", index=False)
        if split == "val":
            thresholds[model] = {**M.choose_threshold(conf, corr, target), "crops": src}
        elif thr_path.exists():
            t = json.loads(thr_path.read_text(encoding="utf-8"))[model]["threshold"]
            for subset, g in [("all", pred)] + list(pred.groupby("subset")):
                c = g[f"{src}_{model}_conf"].to_numpy(float)
                k = M.plate_correct(g[f"{src}_{model}"], g["text"])
                e7.append({"subset": subset, "model": model, "threshold": t, **M.apply_threshold(c, k, t)})
    if split == "val" and thresholds:
        thresholds.update({"chosen_on": "val", "target_accepted_acc": target, "git": git_hash()})
        thr_path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
        print(f"thresholds frozen -> {thr_path}: {thresholds}")
    if e7:
        pd.DataFrame(e7).to_csv(out_dir / "e7_rejection.csv", index=False)

    # ---- confusions
    conf_out = {}
    for model in ("crnn", "svm"):
        if f"gt_{model}" in pred:
            cm, labels = M.alnum_confusion(pred[f"gt_{model}"].tolist(), pred["text"].tolist())
            pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_dir / f"confusion_{model}.csv")
            conf_out[model] = M.top_confusions(pred[f"gt_{model}"].tolist(), pred["text"].tolist(), 10)
    (out_dir / "top_confusions.json").write_text(json.dumps(conf_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- E6: error analysis, 30 failures per model
    blur_hi = float(pred["blur"].quantile(0.75))
    fails = []
    for model in ("crnn", "svm"):
        col = f"{src}_{model}"
        if col not in pred:
            continue
        wrong = pred[pred[col] != pred["text"]]
        for _, row in wrong.sample(n=min(30, len(wrong)), random_state=seed).iterrows():
            fails.append({"model": model, "path": row["path"], "subset": row["subset"], "gt": row["text"],
                          "pred": row[col], "cause": failure_cause(row, model, src, blur_hi, iou_thr)})
        if "svm" == model and f"{src}_svm_fallback" in pred:
            print(f"svm segmentation fallback rate ({src} crops): {pred[f'{src}_svm_fallback'].mean():.3%}")
    pd.DataFrame(fails).to_csv(out_dir / "e6_failures.csv", index=False, encoding="utf-8")

    # ---- speed, size and the targets table
    speed = measure_latency(cfg, df, root, cfg["eval"]["latency_runs"])
    (out_dir / "speed.json").write_text(json.dumps(_clean(speed), indent=2), encoding="utf-8")
    targets = check_targets(cfg, rec, e7, speed, src)
    (out_dir / "targets.json").write_text(json.dumps(_clean(targets), indent=2), encoding="utf-8")

    if split == "test":
        val_csv = out_dir.parent / "val" / "e2_e3_e4_recognition.csv"
        if val_csv.exists():
            val = pd.read_csv(val_csv)
            v = val[val["subset"] == "all"][["crops", "model", "plate_acc"]].rename(columns={"plate_acc": "val_acc"})
            t = rec[rec["subset"] == "all"][["crops", "model", "plate_acc"]].rename(columns={"plate_acc": "test_acc"})
            gap = v.merge(t, on=["crops", "model"]).assign(gap=lambda d: d["val_acc"] - d["test_acc"])
            gap.to_csv(out_dir / "e4_val_test_gap.csv", index=False)
    print(f"results -> {out_dir}")
    return out_dir


def _clean(obj):
    """Replace NaN with None so the JSON files stay valid."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, float) and obj != obj:
        return None
    return obj


def check_targets(cfg: dict, rec: pd.DataFrame, e7: list[dict], speed: dict, src: str) -> dict:
    t = cfg["eval"]["targets"]
    out = {}
    for model in ("crnn", "svm"):
        r = {}
        rej = [row for row in e7 if row["model"] == model and row["subset"] == "all"]
        if rej:
            acc = rej[0]["accepted_acc"]
            r["accepted_acc"] = {"value": acc, "target": t["accepted_accuracy"],
                                 "met": bool(acc == acc and acc >= t["accepted_accuracy"])}
            r["coverage"] = {"value": rej[0]["coverage"], "target": t["coverage"], "met": rej[0]["coverage"] >= t["coverage"]}
        row = rec[(rec["subset"] == "all") & (rec["model"] == model) & (rec["crops"] == src)]
        if len(row):
            r["plate_acc_no_rejection"] = float(row["plate_acc"].iloc[0])
        if model in speed:
            r["latency_p95_ms"] = {"value": speed[model]["p95_ms"], "target": t["latency_p95_ms"],
                                   "met": speed[model]["p95_ms"] < t["latency_p95_ms"]}
            r["model_size_mb"] = {"value": speed[model]["model_size_mb"], "target": t["model_size_mb"],
                                  "met": speed[model]["model_size_mb"] < t["model_size_mb"]}
        out[model] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test", "ood"])
    ap.add_argument("--open-test-set", action="store_true")
    ap.add_argument("--force-reopen", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N images")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    evaluate(load_config(args.config, args.set), args.split, args.workers, args.open_test_set, args.force_reopen, args.limit)


if __name__ == "__main__":
    main()
