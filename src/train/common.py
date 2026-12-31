"""Shared training helpers."""
from __future__ import annotations

import shutil
from pathlib import Path

import torch


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EarlyStopping:
    """Stop when the monitored score has not improved for `patience` epochs (higher is better).

    `score` may be a tuple compared lexicographically, e.g. (val_plate_acc, -val_loss): CTC
    training sits at 0% plate accuracy for the first epochs while the loss still falls, and a
    plain accuracy monitor would stop it during that plateau.
    """

    def __init__(self, patience: int):
        self.patience = patience
        self.best = None
        self.bad = 0

    def step(self, score) -> bool:
        """Returns True if this is a new best."""
        key = score if isinstance(score, tuple) else (score,)
        if self.best is None or key > self.best:
            self.best, self.bad = key, 0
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


class Resume:
    """Saves a step-based run at every evaluation, so that a crash costs at most one interval.

    `parts` are the objects with a state (model, optimizer, schedule, scaler). A run only continues a
    file that was written with the same plan.
    """

    def __init__(self, path: Path, plan: dict, **parts):
        self.path, self.plan, self.parts = path, plan, parts

    def load(self) -> tuple[int, dict | None]:
        """(steps already done, best result so far); (0, None) for a new run."""
        if not self.path.exists():
            return 0, None
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if state["plan"] != self.plan:
            raise SystemExit(f"{self.path} belongs to a run with {state['plan']}, not {self.plan}")
        for name, part in self.parts.items():
            part.load_state_dict(state[name])
        return state["step"], state["best"]

    def save(self, step: int, best: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        torch.save({"plan": self.plan, "step": step, "best": best,
                    **{name: part.state_dict() for name, part in self.parts.items()}}, tmp)
        tmp.replace(self.path)

    def done(self) -> None:
        self.path.unlink(missing_ok=True)


class From(torch.utils.data.Dataset):
    """A dataset without its first items, for a run that continues."""

    def __init__(self, data, first: int):
        self.data, self.first = data, first

    def __len__(self) -> int:
        return len(self.data) - self.first

    def __getitem__(self, i: int):
        return self.data[self.first + i]


def set_epoch(loader, epoch: int) -> None:
    """Datasets seed their augmentation with (seed, epoch, index)."""
    ds = loader.dataset
    if hasattr(ds, "epoch"):
        ds.epoch = epoch
