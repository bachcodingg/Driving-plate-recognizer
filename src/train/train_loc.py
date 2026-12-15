"""Train LocNet (corner regression). Early stopping on validation IoU.

    python -m src.train.train_loc --config config.yaml [--set locnet.epochs=5]
"""
from __future__ import annotations

import argparse
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data.dataset import LocDataset
from ..models.locnet import batch_iou, build_locnet, corners_to_boxes
from ..utils.config import JsonlLogger, load_config, new_run_dir, set_seed
from .common import EarlyStopping, device, publish, save_checkpoint, set_epoch


@torch.no_grad()
def evaluate(model, loader, dev, iou_threshold: float = 0.7) -> dict:
    model.eval()
    loss_fn = nn.SmoothL1Loss(reduction="sum")
    total, loss, ious = 0, 0.0, []
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        p = model(x)
        loss += loss_fn(p, y).item()
        ious.append(batch_iou(corners_to_boxes(p), corners_to_boxes(y)).cpu())
        total += len(x)
    ious = torch.cat(ious)
    return {"loss": loss / total, "iou": ious.mean().item(), f"acc@{iou_threshold}": (ious > iou_threshold).float().mean().item()}


def train(cfg: dict) -> str:
    set_seed(cfg["seed"])
    lc = cfg["locnet"]
    dev = device()
    run = new_run_dir(cfg, "locnet")
    log = JsonlLogger(run / "log.jsonl")

    train_ds = LocDataset(cfg, "train", train=True)
    val_ds = LocDataset(cfg, "val", train=False)
    kw = dict(batch_size=lc["batch_size"], num_workers=lc["num_workers"], pin_memory=dev.type == "cuda")
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > lc["batch_size"], **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)

    model = build_locnet(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lc["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=lc["epochs"])
    loss_fn = nn.SmoothL1Loss()
    stopper = EarlyStopping(lc["patience"])
    thr = cfg["eval"]["iou_threshold"]

    for epoch in range(lc["epochs"]):
        set_epoch(train_dl, epoch)
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for x, y in tqdm(train_dl, desc=f"loc epoch {epoch}", leave=False):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item() * len(x)
            n += len(x)
        sched.step()
        val = evaluate(model, val_dl, dev, thr)
        improved = stopper.step(val["iou"])
        log.log(epoch=epoch, train_loss=running / max(n, 1), val_loss=val["loss"], val_iou=val["iou"],
                val_acc=val[f"acc@{thr}"], lr=sched.get_last_lr()[0], seconds=time.time() - t0)
        print(f"epoch {epoch}: train {running / max(n, 1):.4f} val {val}")
        if improved:
            save_checkpoint(run / "best.pt", model, cfg, epoch=epoch, val=val)
        if stopper.stop:
            print(f"early stop at epoch {epoch}")
            break

    out = publish(run / "best.pt", cfg["paths"]["weights_dir"], lc.get("weights_name", "locnet.pt"))
    print(f"best val IoU {stopper.best[0]:.4f}; weights -> {out}; run -> {run}")
    return str(run)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. locnet.epochs=5")
    args = ap.parse_args()
    train(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
