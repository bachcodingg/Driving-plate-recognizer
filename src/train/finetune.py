"""Product fine-tuning: adapt LocNet and the CRNN to hard conditions and green plates.

The course models were trained on `ccpd_base` only (easy daylight photos); hard conditions were
seen only through augmentation, which is why accuracy fell from 99.6% (val) to 70.3% (test).
This script fine-tunes both networks, starting from the course weights, on a mix of

  - hard CCPD2019 images (blur, db, fn, rotate, challenge, weather) that are NOT in any frozen split,
  - CCPD2020 green plates that are NOT in the OOD test split (the recognizer learns 8 characters),
  - base images from the original train split (so the easy case does not regress).

Splits are deterministic (hash of the file name) and disjoint:
  product_train  fine-tuning
  product_calib  model selection and threshold calibration
  product_holdout  release metrics only (never used for any choice)
The course's frozen val/test/ood splits are untouched; test is never opened again.

    python -m src.train.finetune splits                 # write data/splits/product_*.csv
    python -m src.train.finetune cache                  # crop cache for the CRNN
    python -m src.train.finetune loccache               # half-size image cache for LocNet (optional, faster)
    python -m src.train.finetune locnet --out build/release [--epochs 6]
    python -m src.train.finetune crnn   --out build/release [--epochs 14]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..data.ccpd_parser import try_parse
from ..data.dataset import CACHE_MARGIN, CACHE_SIZE, LocDataset, PlateDataset, collate_plates, load_image
from ..data.split import COLUMNS, record_to_row
from ..data.warp import corners_from_row, padded_warp
from ..models.decode import decode_batch
from ..utils.config import REPO_ROOT, JsonlLogger, load_config, new_run_dir, set_seed
from .common import device, save_checkpoint, set_epoch
from .train_crnn import compute_loss
from .train_loc import evaluate as eval_loc

HARD = ["ccpd_blur", "ccpd_db", "ccpd_fn", "ccpd_rotate", "ccpd_challenge", "ccpd_weather"]
HOLDOUT_PER_SUBSET, CALIB_PER_SUBSET = 1000, 500
BASE_HOLDOUT, BASE_CALIB = 600, 400
SPLITS = REPO_ROOT / "data" / "splits"
DATA = REPO_ROOT / "data"


def product_cfg(overrides: list[str] | None = None) -> dict:
    cfg = load_config(REPO_ROOT / "config.yaml", overrides)
    cfg["paths"]["ccpd_root"] = str(DATA)          # product CSV paths start with CCPD2019/ or CCPD2020/
    cfg["crnn"]["plate_lengths"] = [7, 8]
    return cfg


def _h(path: str) -> int:
    return int(hashlib.md5(path.encode("utf-8")).hexdigest()[:8], 16)


def _frame(paths: list[str], subset: str) -> pd.DataFrame:
    rows = []
    for p in paths:
        rec = try_parse(p)
        if rec is None or rec.has_placeholder:
            continue
        rows.append(record_to_row(rec, subset))
    return pd.DataFrame(rows, columns=COLUMNS)


def build_splits() -> dict[str, pd.DataFrame]:
    frozen = set()
    for name in ("train", "val", "test", "ood"):
        frozen |= set(pd.read_csv(SPLITS / f"{name}.csv")["path"])
    out = {"product_train": [], "product_calib": [], "product_holdout": []}

    def assign(df: pd.DataFrame, n_hold: int, n_cal: int):
        df = df.assign(_k=df["path"].map(_h)).sort_values("_k").drop(columns="_k")
        out["product_holdout"].append(df.iloc[:n_hold])
        out["product_calib"].append(df.iloc[n_hold:n_hold + n_cal])
        out["product_train"].append(df.iloc[n_hold + n_cal:])

    for sub in HARD:
        files = sorted((DATA / "CCPD2019" / sub).glob("*.jpg"))
        rel = [f"{sub}/{f.name}" for f in files if f"{sub}/{f.name}" not in frozen]
        df = _frame(rel, sub.replace("ccpd_", ""))
        df["path"] = "CCPD2019/" + df["path"]
        assign(df, HOLDOUT_PER_SUBSET, CALIB_PER_SUBSET)
        print(f"{sub}: {len(df)} images")
    green = sorted((DATA / "CCPD2020" / "ccpd_green").rglob("*.jpg"))
    rel = [f"ccpd_green/{f.parent.name}/{f.name}" for f in green]
    rel = [r for r in rel if r not in frozen]
    df = _frame(rel, "green")
    df["path"] = "CCPD2020/" + df["path"]
    assign(df, HOLDOUT_PER_SUBSET, CALIB_PER_SUBSET)
    print(f"green: {len(df)} images")
    # base (easy daylight): the original train and val rows whose images are on disk, pooled and
    # split like the rest, so the release is also checked for regressions on the easy case
    base = pd.concat([pd.read_csv(SPLITS / "train.csv"), pd.read_csv(SPLITS / "val.csv")], ignore_index=True)
    base = base[base["path"].map(lambda p: (DATA / "CCPD2019" / p).exists())]
    base = base.assign(path="CCPD2019/" + base["path"])
    assign(base, BASE_HOLDOUT, BASE_CALIB)
    print(f"base: {len(base)} images on disk")
    frames = {k: pd.concat(v, ignore_index=True) for k, v in out.items()}
    a, b, c = (set(frames[k]["path"]) for k in ("product_train", "product_calib", "product_holdout"))
    assert not (a & b or a & c or b & c), "product splits overlap"
    for k, df in frames.items():
        df.to_csv(SPLITS / f"{k}.csv", index=False, encoding="utf-8")
        print(f"wrote {k}.csv: {len(df)} rows; {df['subset'].value_counts().to_dict()}")
    return frames


class _CropSrc(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        crop, inner = padded_warp(load_image(DATA / row["path"]), corners_from_row(row), CACHE_SIZE, CACHE_MARGIN)
        return crop, inner


def _as_list(batch):
    return batch


def build_cache(split: str, workers: int = 6) -> Path:
    df = pd.read_csv(SPLITS / f"{split}.csv")
    out = DATA / "cache" / f"{split}_crops.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    crops = np.zeros((len(df), *CACHE_SIZE, 3), dtype=np.uint8)
    inner = np.zeros((len(df), 4, 2), dtype=np.float32)
    dl = DataLoader(_CropSrc(df), batch_size=64, num_workers=workers, collate_fn=_as_list)
    i = 0
    for batch in tqdm(dl, desc=f"cache {split}"):
        for c, q in batch:
            crops[i], inner[i] = c, q
            i += 1
    np.savez(out, crops=crops, corners=inner, paths=df["path"].to_numpy())
    return out


LOC_CACHE = DATA / "cache" / "loc"


def loc_cache_path(path: str, folder: Path | None = None) -> Path:
    return (folder or LOC_CACHE) / f"{hashlib.md5(path.encode('utf-8')).hexdigest()}.jpg"


def build_loc_cache(split: str = "product_train", workers: int = 6) -> Path:
    """Store every image of the split at half size (JPEG quality 95). Resumable: existing files are kept."""
    LOC_CACHE.mkdir(parents=True, exist_ok=True)

    def one(path: str) -> None:
        dst = loc_cache_path(path)
        if dst.exists():
            return
        img = load_image(DATA / path, reduce=2)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        assert ok, path
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(buf.tobytes())
        os.replace(tmp, dst)          # an interrupted run never leaves a truncated image behind

    paths = pd.read_csv(SPLITS / f"{split}.csv")["path"].tolist()
    with ThreadPoolExecutor(workers) as pool:
        for _ in tqdm(pool.map(one, paths), total=len(paths), desc=f"loc cache {split}", mininterval=5):
            pass
    return LOC_CACHE


class CachedLocDataset(LocDataset):
    """LocDataset that reads half-size training images from the cache when they are there."""

    def half_size_image(self, path: str) -> np.ndarray:
        cached = loc_cache_path(path)
        return load_image(cached) if cached.exists() else super().half_size_image(path)


def plate_ds(cfg: dict, split: str, train: bool) -> PlateDataset:
    df = pd.read_csv(SPLITS / f"{split}.csv")
    ds = PlateDataset(cfg, split, train=train, df=df, use_cache=False)
    cache = DATA / "cache" / f"{split}_crops.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        assert len(data["crops"]) == len(df), f"{cache} is stale: rebuild it"
        ds.cache = (data["crops"], data["corners"])
    return ds


class ReviewCrops(Dataset):
    """Operator-confirmed crops exported by scripts/export_reviews.py (tight 160 x 48 warps)."""

    def __init__(self, cfg: dict, folder: Path):
        from ..data import augment

        self.augment = augment
        self.cfg, self.folder = cfg, folder
        self.df = pd.read_csv(folder / "labels.csv", encoding="utf-8")
        self.mean, self.std = cfg["preprocess"]["mean"], cfg["preprocess"]["std"]
        self.epoch = 0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        from ..data.charset import encode
        from ..data.dataset import to_tensor

        row = self.df.iloc[i]
        img = load_image(self.folder / row["path"])
        img = self.augment.photometric(img, self.cfg["augment"], np.random.default_rng((self.epoch, i)))
        return to_tensor(img, self.mean, self.std), torch.tensor(encode(row["text"]), dtype=torch.long), row["text"]


class _Concat(torch.utils.data.ConcatDataset):
    """ConcatDataset that forwards set_epoch to its parts."""

    @property
    def epoch(self):
        return getattr(self.datasets[0], "epoch", 0)

    @epoch.setter
    def epoch(self, value):
        for d in self.datasets:
            d.epoch = value


def load_init(model: nn.Module, path: Path) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])


def finetune_locnet(cfg: dict, out: Path, epochs: int, lr: float, batch: int, workers: int,
                    resume: bool = False) -> Path:
    from ..models.locnet import build_locnet

    set_seed(cfg["seed"])
    dev = device()
    run = new_run_dir(cfg, "product-locnet")
    log = JsonlLogger(run / "log.jsonl")
    tr = CachedLocDataset(cfg, "product_train", train=True, df=pd.read_csv(SPLITS / "product_train.csv"))
    va = LocDataset(cfg, "product_calib", train=False, df=pd.read_csv(SPLITS / "product_calib.csv"))
    kw = dict(batch_size=batch, num_workers=workers, pin_memory=dev.type == "cuda")
    tdl = DataLoader(tr, shuffle=True, drop_last=True, **kw)   # not persistent: set_epoch must reach the workers
    vdl = DataLoader(va, shuffle=False, **kw)   # not persistent either: idle workers hold about 0.4 GB each
    model = build_locnet(cfg)
    load_init(model, REPO_ROOT / "weights" / "cn" / "locnet.pt")
    model.to(dev)
    state_path = out / "locnet_resume.pt"
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(state_path, map_location="cpu", weights_only=True) if resume and state_path.exists() else None
    plan = {"epochs": epochs, "lr": lr, "batch": batch}
    if state:
        assert state["plan"] == plan, f"{state_path} was written with {state['plan']}, not {plan}"
        base, best, best_state, first = state["base"], state["best"], state["best_state"], state["epoch"] + 1
        model.load_state_dict(state["model"])
        print(f"resuming at epoch {first}; best calib IoU so far {best:.4f}", flush=True)
    else:
        base = eval_loc(model, vdl, dev, cfg["eval"]["iou_threshold"])
        print(f"start: calib {base}", flush=True)
        best, best_state, first = base["iou"], copy.deepcopy(model.state_dict()), 0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tdl), pct_start=0.15)
    loss_fn = nn.SmoothL1Loss()
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    if state:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
    for epoch in range(first, epochs):
        set_epoch(tdl, epoch)
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y in tqdm(tdl, desc=f"locnet {epoch}", leave=False):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(x)
            n += len(x)
        val = eval_loc(model, vdl, dev, cfg["eval"]["iou_threshold"])
        log.log(epoch=epoch, train_loss=run_loss / n, **{f"calib_{k}": v for k, v in val.items()},
                seconds=time.time() - t0)
        print(f"epoch {epoch}: train {run_loss / n:.4f} calib {val} ({time.time() - t0:.0f}s)", flush=True)
        if val["iou"] > best:
            best, best_state = val["iou"], copy.deepcopy(model.state_dict())
        tmp = state_path.with_suffix(".tmp")
        torch.save({"plan": plan, "epoch": epoch, "base": base, "best": best, "best_state": best_state,
                    "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict()}, tmp)
        os.replace(tmp, state_path)          # after a crash or power loss: rerun with --resume
    model.load_state_dict(best_state)
    save_checkpoint(out / "locnet.pt", model.cpu(), cfg, epoch=-1, val={"calib_iou": best, "start_iou": base["iou"]})
    state_path.unlink(missing_ok=True)
    print(f"LocNet calib IoU {base['iou']:.4f} -> {best:.4f}; saved {out / 'locnet.pt'}")
    return out / "locnet.pt"


@torch.no_grad()
def eval_crnn(model, loader, dev) -> dict:
    model.eval()
    correct = total = 0
    by_sub: dict[str, list[int]] = {}
    for x, _, _, texts in loader:
        lp = model(x.to(dev)).float().cpu().numpy()
        for d, t in zip(decode_batch(lp, "greedy"), texts):
            ok = d.text == t
            correct += ok
            total += 1
            by_sub.setdefault("green" if len(t) == 8 else "blue", []).append(ok)
    return {"plate_acc": correct / total, **{k: float(np.mean(v)) for k, v in by_sub.items()}}


def finetune_crnn(cfg: dict, out: Path, epochs: int, lr: float, batch: int, workers: int) -> Path:
    from ..models.crnn import build_recognizer

    set_seed(cfg["seed"])
    dev = device()
    run = new_run_dir(cfg, "product-crnn")
    log = JsonlLogger(run / "log.jsonl")
    tr, va = plate_ds(cfg, "product_train", True), plate_ds(cfg, "product_calib", False)
    reviews = DATA / "reviews"
    if (reviews / "labels.csv").exists():   # active learning: operator-corrected reads from site
        extra = ReviewCrops(cfg, reviews)
        print(f"adding {len(extra)} operator-confirmed crops from {reviews}")
        tr = _Concat([tr, extra])
    kw = dict(batch_size=batch, num_workers=workers, collate_fn=collate_plates, pin_memory=dev.type == "cuda")
    tdl = DataLoader(tr, shuffle=True, drop_last=True, **kw)   # not persistent: set_epoch must reach the workers
    vdl = DataLoader(va, shuffle=False, persistent_workers=workers > 0, **kw)
    model = build_recognizer(cfg)
    load_init(model, REPO_ROOT / "weights" / "cn" / "crnn.pt")
    model.to(dev)
    base = eval_crnn(model, vdl, dev)
    print(f"start: calib {base}")
    best, best_state = base["plate_acc"], copy.deepcopy(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tdl), pct_start=0.15)
    ctc, ce = nn.CTCLoss(blank=0, zero_infinity=True), nn.NLLLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    head = cfg["crnn"]["head"]
    for epoch in range(epochs):
        set_epoch(tdl, epoch)
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y, lengths, _ in tqdm(tdl, desc=f"crnn {epoch}", leave=False):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss, _ = compute_loss(model, x, y, lengths, head, ctc, ce)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(x)
            n += len(x)
        val = eval_crnn(model, vdl, dev)
        log.log(epoch=epoch, train_loss=run_loss / n, **{f"calib_{k}": v for k, v in val.items()},
                seconds=time.time() - t0)
        print(f"epoch {epoch}: train {run_loss / n:.4f} calib {val} ({time.time() - t0:.0f}s)", flush=True)
        if val["plate_acc"] > best:
            best, best_state = val["plate_acc"], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    out.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out / "crnn.pt", model.cpu(), cfg, epoch=-1, val={"calib_plate_acc": best,
                                                                       "start_plate_acc": base["plate_acc"]})
    print(f"CRNN calib plate acc (GT crops, greedy) {base['plate_acc']:.4f} -> {best:.4f}; saved {out / 'crnn.pt'}")
    return out / "crnn.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["splits", "cache", "loccache", "locnet", "crnn"])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "build" / "release")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true", help="locnet: continue an interrupted run")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = product_cfg(a.set)
    if a.step == "splits":
        build_splits()
    elif a.step == "cache":
        for split in ("product_train", "product_calib"):
            print(build_cache(split, a.workers))
    elif a.step == "loccache":
        print(build_loc_cache(workers=a.workers))
    elif a.step == "locnet":
        finetune_locnet(cfg, a.out, a.epochs or 6, a.lr or 3e-4, a.batch or 32, a.workers, a.resume)
    else:
        finetune_crnn(cfg, a.out, a.epochs or 14, a.lr or 5e-4, a.batch or 128, a.workers)


if __name__ == "__main__":
    main()
