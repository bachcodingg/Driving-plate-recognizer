"""Build the frozen train / val / test / OOD split CSVs (run once, in week 1).

    python -m src.data.split --config config.yaml

Reads the official CCPD2019 split files (splits/train.txt, splits/val.txt and one file per
test subset), parses every file name, drops plates with CCPD's "O" placeholder, subsamples
with the fixed seed and writes data/splits/{train,val,test,ood}.csv.

These CSVs are committed. Never regenerate val or test after week 1.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..utils.config import load_config
from .ccpd_parser import CCPDRecord, try_parse

TEST_SUBSET_FILES = {
    "db": "ccpd_db.txt",
    "blur": "ccpd_blur.txt",
    "fn": "ccpd_fn.txt",
    "rotate": "ccpd_rotate.txt",
    "tilt": "ccpd_tilt.txt",
    "challenge": "ccpd_challenge.txt",
}

COLUMNS = [
    "path", "subset", "text", "area", "tilt_h", "tilt_v", "brightness", "blur",
    "x1", "y1", "x2", "y2",
    "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y",
]


def record_to_row(rec: CCPDRecord, subset: str) -> dict:
    c = rec.corners
    return {
        "path": rec.path.replace("\\", "/"), "subset": subset, "text": rec.text, "area": rec.area,
        "tilt_h": rec.tilt_h, "tilt_v": rec.tilt_v, "brightness": rec.brightness, "blur": rec.blur,
        "x1": rec.bbox[0], "y1": rec.bbox[1], "x2": rec.bbox[2], "y2": rec.bbox[3],
        "tl_x": c[0, 0], "tl_y": c[0, 1], "tr_x": c[1, 0], "tr_y": c[1, 1],
        "br_x": c[2, 0], "br_y": c[2, 1], "bl_x": c[3, 0], "bl_y": c[3, 1],
    }


def read_list(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def records_from_paths(paths: list[str], subset: str) -> tuple[pd.DataFrame, int]:
    """Parse paths; returns (frame, number dropped as malformed or placeholder)."""
    rows, dropped = [], 0
    for p in paths:
        rec = try_parse(p)
        if rec is None or rec.has_placeholder:
            dropped += 1
            continue
        rows.append(record_to_row(rec, subset))
    return pd.DataFrame(rows, columns=COLUMNS), dropped


def sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).sort_values("path").reset_index(drop=True)


def list_green(root: Path) -> list[str]:
    """CCPD-Green paths relative to ``root`` (prefers its test folder)."""
    for sub in ("ccpd_green/test", "ccpd_green"):
        d = root / sub
        if d.is_dir():
            return sorted(str(p.relative_to(root)).replace("\\", "/") for p in d.rglob("*.jpg"))
    return []


def build_splits(cfg: dict) -> dict[str, pd.DataFrame]:
    root = Path(cfg["paths"]["ccpd_root"])
    split_dir = root / "splits"
    seed = cfg["seed"]
    scfg = cfg["split"]
    out: dict[str, pd.DataFrame] = {}
    report = []

    for name, size in (("train", scfg["train_size"]), ("val", scfg["val_size"])):
        df, dropped = records_from_paths(read_list(split_dir / f"{name}.txt"), "base")
        out[name] = sample(df, size, seed)
        report.append(f"{name}: {len(df)} usable, {dropped} dropped, kept {len(out[name])}")

    tests = []
    for subset in scfg["test_subsets"]:
        df, dropped = records_from_paths(read_list(split_dir / TEST_SUBSET_FILES[subset]), subset)
        tests.append(sample(df, scfg["test_per_subset"], seed))
        report.append(f"test/{subset}: {len(df)} usable, {dropped} dropped, kept {len(tests[-1])}")
    out["test"] = pd.concat(tests, ignore_index=True)

    green_root = Path(cfg["paths"]["ccpd_green_root"])
    green = list_green(green_root)
    if green:
        df, dropped = records_from_paths(green, "green")
        out["ood"] = sample(df, scfg["ood_size"], seed)
        report.append(f"ood/green: {len(df)} usable, {dropped} dropped, kept {len(out['ood'])}")
    else:
        report.append(f"ood/green: not found under {green_root}, skipped")

    print("\n".join(report))
    return out


def check_no_overlap(splits: dict[str, pd.DataFrame]) -> None:
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = set(splits[a]["path"]) & set(splits[b]["path"])
            if common:
                raise RuntimeError(f"{len(common)} images in both {a} and {b}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--force", action="store_true", help="overwrite existing CSVs (week 1 only!)")
    args = ap.parse_args()
    cfg = load_config(args.config)

    out_dir = Path(cfg["paths"]["splits_dir"])
    if (out_dir / "test.csv").exists() and not args.force:
        raise SystemExit(f"{out_dir}/test.csv exists: the split is frozen. Use --force only in week 1.")

    splits = build_splits(cfg)
    check_no_overlap(splits)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")
        print(f"wrote {out_dir / f'{name}.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    main()
