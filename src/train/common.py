"""Shared training helpers."""
from __future__ import annotations

import shutil
from pathlib import Path

import torch


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EarlyStopping:
    """Stop when the monitored metric has not improved for `patience` epochs (higher is better)."""

    def __init__(self, patience: int):
        self.patience = patience
        self.best = -float("inf")
        self.bad = 0

    def step(self, value: float) -> bool:
        """Returns True if this is a new best."""
        if value > self.best:
            self.best, self.bad = value, 0
            return True
        self.bad += 1
        return False

    @property
    def stop(self) -> bool:
        return self.bad >= self.patience


def save_checkpoint(path: Path, model: torch.nn.Module, cfg: dict, **meta) -> None:
    torch.save({"state_dict": model.state_dict(), "config": cfg, **meta}, path)


def publish(run_file: Path, weights_dir: str, name: str) -> Path:
    """Copy the best checkpoint of a run to weights/<name> (used by eval and the GUI)."""
    out = Path(weights_dir) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_file, out)
    return out


def set_epoch(loader, epoch: int) -> None:
    """Datasets seed their augmentation with (seed, epoch, index)."""
    ds = loader.dataset
    if hasattr(ds, "epoch"):
        ds.epoch = epoch
