"""Week-1 exploratory data analysis (figures and tables go into the report).

    python -m src.data.eda --config config.yaml

Produces in reports/figures/eda/:
  counts.csv                exact counts per split / subset
  chars_per_position.png    character frequency at each of the 7 positions
  provinces.png             province distribution (train) - shows the Anhui dominance
  hist_<feature>.png        plate area ratio, tilt and brightness per test subset
  samples_<subset>.jpg      20 sample images per subset with ground-truth corners drawn
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..utils.config import load_config  # noqa: E402
from ..utils.fonts import cjk_font_properties  # noqa: E402
from .dataset import image_root, load_image, read_split  # noqa: E402
from .warp import corners_from_row  # noqa: E402


def counts_table(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in splits.items():
        for subset, n in df["subset"].value_counts().sort_index().items():
            rows.append({"split": name, "subset": subset, "images": int(n)})
    return pd.DataFrame(rows)


def chars_per_position(df: pd.DataFrame, out: Path, font) -> None:
    fig, axes = plt.subplots(7, 1, figsize=(14, 16))
    for pos, ax in enumerate(axes):
        cnt = Counter(t[pos] for t in df["text"])
        keys = sorted(cnt)
        ax.bar(range(len(keys)), [cnt[k] for k in keys], color="#4C72B0")
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(keys, fontproperties=font, fontsize=8)
        ax.set_ylabel(f"pos {pos + 1}")
    axes[0].set_title("Character frequency per plate position (train)")
    fig.tight_layout()
    fig.savefig(out / "chars_per_position.png", dpi=120)
    plt.close(fig)


def province_distribution(df: pd.DataFrame, out: Path, font) -> pd.Series:
    prov = df["text"].str[0].value_counts()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(len(prov)), prov.values, color="#4C72B0")
    ax.set_xticks(range(len(prov)))
    ax.set_xticklabels(prov.index, fontproperties=font)
    ax.set_yscale("log")
    ax.set_title(f"Province distribution (train), top share {prov.iloc[0] / prov.sum():.1%}")
    fig.tight_layout()
    fig.savefig(out / "provinces.png", dpi=120)
    plt.close(fig)
    return prov


def feature_histograms(test: pd.DataFrame, out: Path) -> None:
    test = test.assign(tilt=(test["tilt_h"] - 90).abs() + (test["tilt_v"] - 90).abs())
    for feat, label in [("area", "plate area ratio (%)"), ("tilt", "|tilt| sum (deg)"), ("brightness", "brightness")]:
        fig, ax = plt.subplots(figsize=(8, 4))
        for subset, g in test.groupby("subset"):
            ax.hist(g[feat], bins=40, histtype="step", label=subset, density=True)
        ax.set_xlabel(label)
        ax.set_ylabel("density")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"hist_{feat}.png", dpi=120)
        plt.close(fig)


def sample_grid(df: pd.DataFrame, root: Path, out_file: Path, n: int = 20, seed: int = 42) -> None:
    rows = df.sample(n=min(n, len(df)), random_state=seed)
    tiles = []
    for _, row in rows.iterrows():
        img = load_image(root / row["path"])
        cv2.polylines(img, [corners_from_row(row).astype(np.int32)], True, (0, 255, 0), 3)
        tiles.append(cv2.resize(img, (180, 290)))
    while len(tiles) % 5:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])
    cv2.imencode(".jpg", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))[1].tofile(str(out_file))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg["paths"]["figures_dir"]) / "eda"
    out.mkdir(parents=True, exist_ok=True)
    font = cjk_font_properties(cfg)

    splits = {n: read_split(cfg, n) for n in ("train", "val", "test")}
    counts = counts_table(splits)
    counts.to_csv(out / "counts.csv", index=False)
    print(counts.to_string(index=False))

    chars_per_position(splits["train"], out, font)
    prov = province_distribution(splits["train"], out, font)
    print("top provinces:\n", prov.head(5).to_string())
    feature_histograms(splits["test"], out)

    sample_grid(splits["train"], image_root(cfg, "train"), out / "samples_base.jpg")
    for subset, g in splits["test"].groupby("subset"):
        sample_grid(g, image_root(cfg, "test"), out / f"samples_{subset}.jpg")
    print(f"EDA written to {out}")


if __name__ == "__main__":
    main()
