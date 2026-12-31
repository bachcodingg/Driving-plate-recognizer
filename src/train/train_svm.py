"""Train Model B: segment ground-truth crops, extract HOG, grid-search three SVMs on val.

    python -m src.train.train_svm --config config.yaml [--linear] [--set svm.pca_variance=null]

Grid: C x gamma from config, each classifier (province / letter / alnum) tuned on its own
validation character accuracy. Writes the C x gamma heatmaps and the segmentation fallback
rate to the run folder; the best model goes to weights/cn/hog_svm.joblib.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from tqdm import tqdm  # noqa: E402

from ..data.charset import PLATE_LEN  # noqa: E402
from ..data.dataset import PlateDataset, read_split  # noqa: E402
from ..models.hog_svm import GROUPS, HOGSVMRecognizer, make_classifier, slot_group  # noqa: E402
from ..utils.config import load_config, new_run_dir, set_seed  # noqa: E402


def stratified_plates(df: pd.DataFrame, n: int, seed: int, min_per_class: int = 20) -> pd.DataFrame:
    """Subsample plates, stratified by province, keeping rare provinces represented."""
    if len(df) <= n:
        return df.reset_index(drop=True)
    frac = n / len(df)
    parts = []
    for _, g in df.groupby(df["text"].str[0]):
        k = min(len(g), max(min_per_class, int(round(len(g) * frac))))
        parts.append(g.sample(n=k, random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def char_dataset(cfg: dict, split: str, df: pd.DataFrame, rec: HOGSVMRecognizer):
    """Features and labels per classifier group, plus the segmentation fallback rate."""
    ds = PlateDataset(cfg, split, train=False, df=df, use_cache=False)
    X = {g: [] for g in GROUPS}
    y = {g: [] for g in GROUPS}
    fallbacks = 0
    for i in tqdm(range(len(ds)), desc=f"HOG {split}"):
        feats, seg = rec.features(ds.crop(i))
        fallbacks += seg.fallback
        text = df.iloc[i]["text"]
        for pos in range(PLATE_LEN):
            X[slot_group(pos)].append(feats[pos])
            y[slot_group(pos)].append(text[pos])
    return ({g: np.stack(v) for g, v in X.items()}, {g: np.array(v) for g, v in y.items()}, fallbacks / max(len(ds), 1))


def cap_per_class(X: np.ndarray, y: np.ndarray, cap: int | None, seed: int):
    if not cap:
        return X, y
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.nonzero(y == c)[0]
        keep.extend(rng.choice(idx, size=min(cap, len(idx)), replace=False))
    keep = np.sort(np.array(keep))
    return X[keep], y[keep]


def _fit_eval(Xtr, ytr, Xva, yva, C, gamma, pca, linear, seed):
    t0 = time.time()
    clf = make_classifier(C, gamma, pca, linear, seed).fit(Xtr, ytr)
    return C, gamma, float((clf.predict(Xva) == yva).mean()), time.time() - t0, clf


def heatmap(results: list[dict], group: str, out: Path) -> None:
    df = pd.DataFrame(results)
    pivot = df.pivot(index="C", columns="gamma", values="val_acc")
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(pivot.values, cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [str(c) for c in pivot.index])
    for (i, j), v in np.ndenumerate(pivot.values):
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="white" if v < pivot.values.max() else "black")
    ax.set_xlabel("gamma")
    ax.set_ylabel("C")
    ax.set_title(f"SVM grid search ({group}), val char accuracy")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def train(cfg: dict, linear: bool = False) -> str:
    set_seed(cfg["seed"])
    sc = cfg["svm"]
    run = new_run_dir(cfg, "svm-linear" if linear else "svm")
    rec = HOGSVMRecognizer.from_config(cfg)

    train_df = stratified_plates(read_split(cfg, "train"), sc["train_plates"], cfg["seed"])
    val_df = read_split(cfg, "val")
    if sc.get("val_plates"):
        val_df = val_df.sample(n=min(sc["val_plates"], len(val_df)), random_state=cfg["seed"]).reset_index(drop=True)
    Xtr, ytr, fb_tr = char_dataset(cfg, "train", train_df, rec)
    Xva, yva, fb_va = char_dataset(cfg, "val", val_df, rec)
    print(f"segmentation fallback rate: train {fb_tr:.3%}, val {fb_va:.3%}")

    grid = list(itertools.product(sc["grid"]["C"], [None] if linear else sc["grid"]["gamma"]))
    summary = {"fallback_rate": {"train": fb_tr, "val": fb_va}, "train_plates": len(train_df),
               "val_plates": len(val_df), "pca_variance": sc["pca_variance"], "linear": linear,
               "segmentation": rec.segmentation, "groups": {}}
    for group in GROUPS:
        Xg, yg = cap_per_class(Xtr[group], ytr[group], sc.get("max_per_class"), cfg["seed"])
        jobs = (delayed(_fit_eval)(Xg, yg, Xva[group], yva[group], C, g, sc["pca_variance"], linear, cfg["seed"])
                for C, g in grid)
        out = Parallel(n_jobs=sc.get("n_jobs", -1))(jobs)
        results = [{"C": C, "gamma": str(g), "val_acc": acc, "fit_seconds": s} for C, g, acc, s, _ in out]
        best = max(out, key=lambda r: r[2])
        rec.classifiers[group] = best[4]
        summary["groups"][group] = {"train_chars": int(len(yg)), "best": {"C": best[0], "gamma": str(best[1]),
                                                                          "val_acc": best[2]}, "grid": results}
        print(f"{group}: best C={best[0]} gamma={best[1]} val char acc={best[2]:.4f}")
        if not linear:
            heatmap(results, group, run / f"svm_grid_{group}.png")

    # validation full-plate accuracy with the selected classifiers
    ds = PlateDataset(cfg, "val", train=False, df=val_df, use_cache=False)
    preds = rec.predict_many([ds.crop(i) for i in range(len(ds))])
    summary["val_plate_acc"] = float(np.mean([p.text == t for p, t in zip(preds, val_df["text"])]))
    print(f"val full-plate accuracy: {summary['val_plate_acc']:.4f}")

    (run / "svm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    model_path = run / "hog_svm.joblib"
    rec.save(model_path)
    weights = Path(cfg["paths"]["weights_dir"]) / sc.get("weights_name", "hog_svm.joblib")
    rec.save(weights)
    print(f"weights -> {weights}; run -> {run}")
    return str(run)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--linear", action="store_true", help="LinearSVC instead of RBF SVC (fast first try)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. svm.pca_variance=null")
    args = ap.parse_args()
    train(load_config(args.config, args.set), linear=args.linear)


if __name__ == "__main__":
    main()
