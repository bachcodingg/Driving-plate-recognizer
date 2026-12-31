"""Train the recognizer (CRNN-CTC by default, 7-head with crnn.head=multihead).

Trains on ground-truth warped crops (with targeted augmentation); early stopping on
validation full-plate accuracy with greedy decoding (fast). Use the crop cache on Kaggle/Colab:

    python -m src.train.cache --config config.yaml       # once
    python -m src.train.train_crnn --config config.yaml [--set crnn.lr=3e-4]
"""
from __future__ import annotations

import argparse
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..countries import DEFAULT, CountryProfile, get_profile
from ..data.dataset import PlateDataset, collate_plates
from ..models.crnn import build_recognizer
from ..models.decode import decode_batch
from ..utils.config import JsonlLogger, load_config, new_run_dir, set_seed
from .common import EarlyStopping, device, publish, save_checkpoint, set_epoch


def compute_loss(model, x, y, lengths, head: str, ctc: nn.CTCLoss, ce: nn.NLLLoss):
    log_probs = model(x)                              # N, T, C  (or N, 7, C)
    if head == "multihead":
        return ce(log_probs.reshape(-1, log_probs.shape[-1]), y), log_probs
    n, t, _ = log_probs.shape
    input_lengths = torch.full((n,), t, dtype=torch.long)
    # CTCLoss wants (T, N, C) float32
    return ctc(log_probs.float().transpose(0, 1), y, input_lengths, lengths), log_probs


@torch.no_grad()
def evaluate(model, loader, dev, head: str, method: str = "greedy", profile: CountryProfile = DEFAULT) -> dict:
    model.eval()
    ctc, ce = nn.CTCLoss(blank=0, zero_infinity=True), nn.NLLLoss()
    correct, total, loss = 0, 0, 0.0
    for x, y, lengths, texts in loader:
        x, y = x.to(dev), y.to(dev)
        l, lp = compute_loss(model, x, y, lengths, head, ctc, ce)
        loss += l.item() * len(x)
        decoded = decode_batch(lp.float().cpu().numpy(), "multihead" if head == "multihead" else method, profile=profile)
        correct += sum(d.text == t for d, t in zip(decoded, texts))
        total += len(x)
    return {"loss": loss / total, "plate_acc": correct / total}


def train(cfg: dict) -> str:
    set_seed(cfg["seed"])
    rc = cfg["crnn"]
    dev = device()
    run = new_run_dir(cfg, f"crnn-{rc['head']}")
    log = JsonlLogger(run / "log.jsonl")

    train_ds = PlateDataset(cfg, "train", train=True)
    val_ds = PlateDataset(cfg, "val", train=False)
    print(f"train cache: {train_ds.cache is not None}, val cache: {val_ds.cache is not None}")
    kw = dict(batch_size=rc["batch_size"], num_workers=rc["num_workers"], collate_fn=collate_plates,
              pin_memory=dev.type == "cuda")
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > rc["batch_size"], **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)

    model = build_recognizer(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=rc["lr"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=rc["lr"], total_steps=rc["epochs"] * max(len(train_dl), 1))
    use_amp = rc["amp"] and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ctc, ce = nn.CTCLoss(blank=0, zero_infinity=True), nn.NLLLoss()
    stopper = EarlyStopping(rc["patience"])

    for epoch in range(rc["epochs"]):
        set_epoch(train_dl, epoch)
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for x, y, lengths, _ in tqdm(train_dl, desc=f"crnn epoch {epoch}", leave=False):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=use_amp):
                loss, _ = compute_loss(model, x, y, lengths, rc["head"], ctc, ce)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item() * len(x)
            n += len(x)
        val = evaluate(model, val_dl, dev, rc["head"], profile=get_profile(cfg.get("country")))
        improved = stopper.step((val["plate_acc"], -val["loss"]))
        log.log(epoch=epoch, train_loss=running / max(n, 1), val_loss=val["loss"], val_plate_acc=val["plate_acc"],
                lr=sched.get_last_lr()[0], seconds=time.time() - t0)
        print(f"epoch {epoch}: train {running / max(n, 1):.4f} val {val}")
        if improved:
            save_checkpoint(run / "best.pt", model, cfg, epoch=epoch, val=val)
        if stopper.stop:
            print(f"early stop at epoch {epoch}")
            break

    out = publish(run / "best.pt", cfg["paths"]["weights_dir"], rc.get("weights_name", "crnn.pt"))
    print(f"best val plate acc {stopper.best[0]:.4f}; weights -> {out}; run -> {run}")
    return str(run)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. crnn.head=multihead")
    args = ap.parse_args()
    train(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
