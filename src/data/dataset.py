"""PyTorch datasets for LocNet and the CRNN, plus the warped-crop cache.

Paths in the split CSVs are relative to ``paths.ccpd_root`` (or ``paths.ccpd_green_root`` for
the OOD set).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from ..countries import get_profile
from . import augment
from .warp import corners_from_row, crop_for_reading, normalize_corners, padded_warp

CACHE_SIZE = (64, 208)   # padded crop stored in the cache (H, W)
CACHE_MARGIN = 0.15


def read_split(cfg: dict, name: str) -> pd.DataFrame:
    path = Path(cfg["paths"]["splits_dir"]) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `make split` first")
    return pd.read_csv(path, encoding="utf-8")


def image_root(cfg: dict, split: str) -> Path:
    return Path(cfg["paths"]["ccpd_green_root" if split == "ood" else "ccpd_root"])


def load_image(path: str | Path, reduce: int = 1) -> np.ndarray:
    """Read an image as RGB uint8. Uses imdecode so non-ASCII paths work on Windows.

    ``reduce=2`` decodes at half size (JPEG DCT scaling), about twice as fast; used for LocNet
    training only, where the image is shrunk to 256 x 416 anyway.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    flags = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4}[reduce]
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_tensor(img: np.ndarray, mean, std) -> torch.Tensor:
    x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (x - m) / s


class LocDataset(Dataset):
    """Full image -> (3 x 256 x 416 tensor, 8 normalized corner coordinates).

    Training images are decoded at half size and the photometric augmentation runs after the
    resize to 256 x 416. Augmenting the full 720 x 1160 image cost about 80 ms per sample
    (14 min per epoch on Kaggle's 4 CPUs); this order costs about 7 ms. The geometric
    augmentation still runs before the (anisotropic) resize, so rotations stay rotations.
    Validation and inference keep the full-size decode.
    """

    def __init__(self, cfg: dict, split: str, train: bool = False, df: pd.DataFrame | None = None):
        self.cfg = cfg
        self.df = df if df is not None else read_split(cfg, split)
        self.root = image_root(cfg, split)
        self.train = train and cfg["augment"]["enabled"]
        self.h, self.w = cfg["preprocess"]["loc_size"]
        self.mean, self.std = cfg["preprocess"]["mean"], cfg["preprocess"]["std"]
        self.seed = cfg["seed"]
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.df)

    def half_size_image(self, path: str) -> np.ndarray:
        """Training image at half size; the product fine-tune overrides this to read a disk cache."""
        return load_image(self.root / path, reduce=2)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        corners = corners_from_row(row)
        if not self.train:
            img = load_image(self.root / row["path"])
            target = normalize_corners(corners, img.shape[1], img.shape[0])
            img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
            return to_tensor(img, self.mean, self.std), torch.from_numpy(target)

        rng = np.random.default_rng((self.seed, self.epoch, i))
        img = self.half_size_image(row["path"])
        corners = corners * np.float32(0.5)   # half-size decode; exact for even sizes (CCPD: 720 x 1160)
        img, corners = augment.geometric_full(img, corners, self.cfg["augment"], rng)
        target = normalize_corners(corners, img.shape[1], img.shape[0])
        img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
        img = augment.photometric(img, self.cfg["augment"], rng)
        return to_tensor(img, self.mean, self.std), torch.from_numpy(target)


def build_crop_cache(cfg: dict, split: str, out_path: str | Path | None = None) -> Path:
    """Warp every ground-truth plate once with a margin and store (N, 64, 208, 3) uint8 + corners."""
    df = read_split(cfg, split)
    root = image_root(cfg, split)
    out = Path(out_path or Path(cfg["paths"]["cache_dir"]) / f"{split}_crops.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    crops = np.zeros((len(df), *CACHE_SIZE, 3), dtype=np.uint8)
    inner = np.zeros((len(df), 4, 2), dtype=np.float32)
    for i, row in tqdm(df.iterrows(), total=len(df), desc=f"cache {split}"):
        crops[i], inner[i] = padded_warp(load_image(root / row["path"]), corners_from_row(row), CACHE_SIZE, CACHE_MARGIN)
    np.savez(out, crops=crops, corners=inner, paths=df["path"].to_numpy())
    return out


class PlateDataset(Dataset):
    """Warped plate -> (3 x 48 x 160 tensor, class ids, text).

    Sources, in order of preference:
      1. a crop cache from build_crop_cache (fast, used on Kaggle/Colab),
      2. the full image + ground-truth corners,
      3. the full image + externally predicted corners (`corners` argument, end-to-end eval).
    """

    def __init__(self, cfg: dict, split: str, train: bool = False, df: pd.DataFrame | None = None,
                 use_cache: bool = True, corners: np.ndarray | None = None):
        self.cfg = cfg
        self.df = df if df is not None else read_split(cfg, split)
        self.root = image_root(cfg, split)
        self.train = train and cfg["augment"]["enabled"]
        self.size = tuple(cfg["preprocess"]["crop_size"])
        self.mean, self.std = cfg["preprocess"]["mean"], cfg["preprocess"]["std"]
        self.seed = cfg["seed"]
        self.epoch = 0
        self.pred_corners = corners
        self.profile = get_profile(cfg.get("country"))
        self.cache = None
        cache_path = Path(cfg["paths"]["cache_dir"]) / f"{split}_crops.npz"
        # the cache stretches every plate to one shape, which hides whether it has one row or two
        one_row = all(lay.rows == 1 for lay in self.profile.layouts)
        if use_cache and one_row and corners is None and cache_path.exists():
            data = np.load(cache_path, allow_pickle=True)
            if len(data["crops"]) == len(self.df):
                self.cache = (data["crops"], data["corners"])

    def __len__(self) -> int:
        return len(self.df)

    def source(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        if self.cache is not None:
            return self.cache[0][i], self.cache[1][i]
        row = self.df.iloc[i]
        img = load_image(self.root / row["path"])
        corners = self.pred_corners[i] if self.pred_corners is not None else corners_from_row(row)
        return img, corners

    def crop(self, i: int) -> np.ndarray:
        img, corners = self.source(i)
        if self.train:
            rng = np.random.default_rng((self.seed, self.epoch, i))
            corners = augment.jitter_quad(corners, self.cfg["augment"], rng)
            crop = crop_for_reading(img, corners, self.size, self.profile)
            return augment.photometric(crop, self.cfg["augment"], rng)
        return crop_for_reading(img, corners, self.size, self.profile)

    def __getitem__(self, i: int):
        text = self.df.iloc[i]["text"]
        x = to_tensor(self.crop(i), self.mean, self.std)
        return x, torch.tensor(self.profile.encode(text), dtype=torch.long), text


def collate_plates(batch):
    """Stack images; concatenate targets for CTC (targets, lengths, texts)."""
    xs, ys, texts = zip(*batch)
    lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    return torch.stack(xs), torch.cat(ys), lengths, list(texts)


def fit_mean_std(cfg: dict, n: int = 2000) -> tuple[list[float], list[float]]:
    """Per-channel mean/std on a train subsample (train only, never val/test)."""
    df = read_split(cfg, "train")
    df = df.sample(n=min(n, len(df)), random_state=cfg["seed"])
    root = image_root(cfg, "train")
    h, w = cfg["preprocess"]["loc_size"]
    acc = np.zeros(3)
    acc2 = np.zeros(3)
    for p in tqdm(df["path"], desc="mean/std"):
        img = cv2.resize(load_image(root / p), (w, h)).astype(np.float64) / 255.0
        acc += img.mean(axis=(0, 1))
        acc2 += (img ** 2).mean(axis=(0, 1))
    mean = acc / len(df)
    std = np.sqrt(acc2 / len(df) - mean ** 2)
    return mean.round(4).tolist(), std.round(4).tolist()
