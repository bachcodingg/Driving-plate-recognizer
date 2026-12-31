"""Generate the report figures from training logs and evaluation results.

    python -m src.eval.figures --split test

Writes to reports/figures/<split>/ (so the test run does not overwrite the val figures):
  loss_locnet.png, loss_crnn.png        train/val loss (+ val accuracy for the CRNN)
  svm_grid_<group>.png                  copied from the SVM run behind weights/cn/hog_svm.joblib
  results_table.md / results_table.png  model x subset full-plate accuracy with 95% CI
  confusion_<model>.png                 letters + digits confusion matrices
  coverage.png                          accuracy vs coverage, targets marked
  qualitative.jpg                       correct and failed predictions with corners drawn
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from ..data.dataset import image_root, load_image  # noqa: E402
from ..utils.config import load_config  # noqa: E402
from ..utils.fonts import font_path, pil_font  # noqa: E402

SUBSET_ORDER = ["all", "base", "db", "blur", "fn", "rotate", "tilt", "challenge", "green"]
MODEL_NAMES = {"crnn": "CRNN (A)", "svm": "HOG-SVM (B)", "crnn_greedy": "CRNN greedy"}


# Ablation runs publish under another weights_name; figures must show the published models.
DEFAULT_WEIGHTS = {"crnn": "crnn.pt", "svm": "hog_svm.joblib"}


def _is_main_run(run: Path) -> bool:
    section = run.name.split("-")[0]
    if section not in DEFAULT_WEIGHTS or not (run / "config.yaml").exists():
        return True
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8")) or {}
    default = DEFAULT_WEIGHTS[section]
    return cfg.get(section, {}).get("weights_name", default) == default


def latest_run(runs_dir: Path, prefix: str) -> Path | None:
    """Latest finished run with this prefix whose weights were published as the main model."""
    runs = sorted(runs_dir.glob(f"{prefix}-*"))
    runs = [r for r in runs if ((r / "log.jsonl").exists() or (r / "svm_summary.json").exists()) and _is_main_run(r)]
    return runs[-1] if runs else None


def read_log(run: Path) -> pd.DataFrame:
    return pd.read_json(run / "log.jsonl", lines=True)


def loss_curves(runs_dir: Path, out: Path) -> None:
    for prefix, name, acc_col in [("locnet", "locnet", "val_iou"), ("crnn-ctc", "crnn", "val_plate_acc")]:
        run = latest_run(runs_dir, prefix)
        if run is None:
            continue
        log = read_log(run)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(log["epoch"], log["train_loss"], label="train loss")
        ax.plot(log["epoch"], log["val_loss"], label="val loss")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax2 = ax.twinx()
        ax2.plot(log["epoch"], log[acc_col], color="tab:green", ls="--", label=acc_col)
        ax2.set_ylabel(acc_col)
        lines = ax.get_legend_handles_labels()
        lines2 = ax2.get_legend_handles_labels()
        ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="center right")
        ax.set_title(f"{name}: {run.name}")
        fig.tight_layout()
        fig.savefig(out / f"loss_{name}.png", dpi=130)
        plt.close(fig)


def copy_svm_heatmaps(runs_dir: Path, out: Path) -> None:
    run = latest_run(runs_dir, "svm")
    if run:
        for f in run.glob("svm_grid_*.png"):
            shutil.copy2(f, out / f.name)


def results_table(res_dir: Path, out: Path) -> pd.DataFrame | None:
    f = res_dir / "e2_e3_e4_recognition.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df = df[df["model"].isin(["crnn", "svm"])]
    df["cell"] = df.apply(lambda r: f"{r.plate_acc:.3f} [{r.plate_acc_lo:.3f}, {r.plate_acc_hi:.3f}]", axis=1)
    table = df.pivot_table(index=["crops", "model"], columns="subset", values="cell", aggfunc="first")
    table = table[[c for c in SUBSET_ORDER if c in table.columns]]
    try:
        text = table.to_markdown()
    except ImportError:  # tabulate not installed
        text = table.to_string()
    (out / "results_table.md").write_text(text, encoding="utf-8")
    # bar chart of the same numbers
    acc = df.pivot_table(index="subset", columns=["crops", "model"], values="plate_acc")
    acc = acc.reindex([s for s in SUBSET_ORDER if s in acc.index])
    ax = acc.plot.bar(figsize=(9, 4), rot=0)
    ax.set_ylabel("full-plate accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Full-plate accuracy per subset (gt = ground-truth crops, loc = LocNet crops)")
    ax.legend(title="crops, model", loc="upper left", bbox_to_anchor=(1.01, 1))  # outside: never covers bars
    plt.tight_layout()
    plt.savefig(out / "results_table.png", dpi=130)
    plt.close()
    return table


def confusion_plots(res_dir: Path, out: Path) -> None:
    for model in ("crnn", "svm"):
        f = res_dir / f"confusion_{model}.csv"
        if not f.exists():
            continue
        cm = pd.read_csv(f, index_col=0)
        norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(np.log10(norm.values + 1e-4), cmap="magma")
        ax.set_xticks(range(len(cm.columns)), cm.columns, fontsize=7)
        ax.set_yticks(range(len(cm.index)), cm.index, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{MODEL_NAMES[model]}: confusion (letters + digits, log10 row-normalized)")
        fig.colorbar(im, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{model}.png", dpi=130)
        plt.close(fig)


def coverage_plot(res_dir: Path, out: Path, cfg: dict) -> None:
    t = cfg["eval"]["targets"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    drew = False
    for model in ("crnn", "svm"):
        f = res_dir / f"e7_coverage_{model}.csv"
        if f.exists():
            c = pd.read_csv(f)
            ax.plot(c["coverage"], c["accepted_acc"], label=MODEL_NAMES[model])
            drew = True
    if not drew:
        plt.close(fig)
        return
    ax.axhline(t["accepted_accuracy"], color="grey", ls="--", lw=1)
    ax.axvline(t["coverage"], color="grey", ls=":", lw=1)
    ax.fill_between([t["coverage"], 1], t["accepted_accuracy"], 1.0, color="green", alpha=0.08, label="target region")
    ax.set_xlabel("coverage (share of plates accepted)")
    ax.set_ylabel("accuracy on accepted plates")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower left")
    ax.set_title("Accuracy vs coverage")
    fig.tight_layout()
    fig.savefig(out / "coverage.png", dpi=130)
    plt.close(fig)


def qualitative_grid(res_dir: Path, out: Path, cfg: dict, split: str, n: int = 6, seed: int = 42) -> None:
    f = res_dir / "predictions.csv"
    if not f.exists():
        return
    pred = pd.read_csv(f, encoding="utf-8")
    src = "loc" if "loc_crnn" in pred else "gt"
    if f"{src}_crnn" not in pred:
        return
    ok = pred[pred[f"{src}_crnn"] == pred["text"]]
    bad = pred[pred[f"{src}_crnn"] != pred["text"]]
    rows = pd.concat([ok.sample(n=min(n, len(ok)), random_state=seed), bad.sample(n=min(n, len(bad)), random_state=seed)])
    root = image_root(cfg, split)
    fp = font_path(cfg)
    font = pil_font(18, str(fp) if fp else None)
    tiles = []
    for _, r in rows.iterrows():
        img = Image.fromarray(load_image(root / r["path"]))
        draw = ImageDraw.Draw(img)
        if "loc_tl_x" in r:  # predicted LocNet quadrilateral
            pts = [(r[f"loc_{k}_x"], r[f"loc_{k}_y"]) for k in ("tl", "tr", "br", "bl")]
            draw.polygon(pts, outline=(0, 255, 0), width=4)
        img = img.resize((240, 386))
        canvas = Image.new("RGB", (240, 450), "white")
        canvas.paste(img, (0, 0))
        d = ImageDraw.Draw(canvas)
        d.text((4, 390), f"GT  {r['text']}", fill="black", font=font)
        colour = (0, 140, 0) if r[f"{src}_crnn"] == r["text"] else (200, 0, 0)
        d.text((4, 412), f"A   {r[f'{src}_crnn']}", fill=colour, font=font)
        if f"{src}_svm" in r:
            colour = (0, 140, 0) if r[f"{src}_svm"] == r["text"] else (200, 0, 0)
            d.text((124, 412), f"B {r[f'{src}_svm']}", fill=colour, font=font)
        tiles.append(canvas)
    if not tiles:
        return
    cols = min(6, len(tiles))
    nrows = (len(tiles) + cols - 1) // cols
    grid = Image.new("RGB", (cols * 240, nrows * 450), "white")
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % cols) * 240, (i // cols) * 450))
    grid.save(out / "qualitative.jpg", quality=90)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test", "ood"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg["paths"]["figures_dir"]) / args.split
    out.mkdir(parents=True, exist_ok=True)
    res_dir = out.parent.parent / "results" / args.split

    loss_curves(Path(cfg["paths"]["runs_dir"]), out)
    copy_svm_heatmaps(Path(cfg["paths"]["runs_dir"]), out)
    table = results_table(res_dir, out)
    if table is not None:
        print(table.to_string())
    confusion_plots(res_dir, out)
    coverage_plot(res_dir, out, cfg)
    qualitative_grid(res_dir, out, cfg, args.split)
    targets = res_dir / "targets.json"
    if targets.exists():
        print(json.dumps(json.loads(targets.read_text(encoding="utf-8")), indent=2))
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
