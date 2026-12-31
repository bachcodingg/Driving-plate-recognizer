"""Train a recognizer for a new country on synthetic plates that are drawn while training.

    python -m src.train.train_country --country de --out build/de [--steps 12000] [--workers 4]

Every batch is new: a random valid plate is drawn, worn, photographed at a random size and angle, and cut
out with the small errors a plate finder makes. The network starts from the Chinese release (trained on real
photos), except for the last layer, whose classes are the country's characters. After a crash the same
command continues from the last evaluation.

The checkpoint is chosen on synthetic plates the training never saw (another seed). That number only shows
that training worked; how well real plates are read is measured by src/eval/real_plates.py.

With --real, a share of every batch are real plates: the group "train" of a labels file, cut out where the
detector finds them, each time with another small error and another light.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..countries import CountryProfile, get_profile
from ..data.augment import motion_blur
from ..data.dataset import collate_plates, load_image, to_tensor
from ..data.plate_generator import default_fonts, random_plate, wear
from ..data.warp import crops_for_reading, warp_plate, warp_two_rows
from ..models.crnn import build_recognizer
from ..utils.config import REPO_ROOT, JsonlLogger, load_config, new_run_dir, set_seed
from .common import From, Resume, device, save_checkpoint
from .train_crnn import compute_loss, evaluate

VAL_SEED = 10**6


def photograph(plate: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A close-up of the plate as a camera would see it. Returns the image and the corners a plate finder
    would report, i.e. slightly wrong ones."""
    if rng.random() < 0.6:
        plate, frame = in_holder(plate, rng)
    else:
        frame = np.zeros(4)
    ph, pw = plate.shape[:2]
    width = float(np.exp(rng.uniform(np.log(55), np.log(330))))          # plate width in the photo, in pixels
    scale = width / pw * (1.35 if ph / pw > 0.4 else 1.0)                # two-row plates are narrower
    w, h = max(24, int(pw * scale * rng.uniform(0.55, 1.0) ** 0.5)), max(8, int(ph * scale))   # also from the side
    small = cv2.resize(plate, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    pad = max(6, int(0.25 * h))
    W, H = w + 2 * pad, h + 2 * pad
    quad = np.array([[pad, pad], [pad + w, pad], [pad + w, pad + h], [pad, pad + h]], np.float32)
    a = np.deg2rad(np.clip(rng.normal(0, 4), -14, 14))
    true = (quad - (W / 2, H / 2)) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (W / 2, H / 2)
    true = (true + rng.uniform(-0.09, 0.09, (4, 2)) * h).astype(np.float32)
    m = cv2.getPerspectiveTransform(np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32), true)
    bg = cv2.resize(rng.integers(0, 235, (3, 5, 3), dtype=np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), m, (W, H))[..., None]
    img = bg * (1 - mask) + cv2.warpPerspective(small, m, (W, H), borderMode=cv2.BORDER_REPLICATE) * mask
    # light: exposure, contrast, colour cast, gamma
    img = np.clip(img / 255, 0, 1) ** rng.uniform(0.6, 1.7)
    img = (img - 0.5) * rng.uniform(0.35, 1.15) + 0.5 + rng.uniform(-0.28, 0.22)
    img = (img * rng.uniform(0.85, 1.12, 3)).astype(np.float32)
    if rng.random() < 0.55:
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.3, 0.035 * h + 0.5)))
    if rng.random() < 0.2:
        img = motion_blur(img, rng) if h > 45 else cv2.blur(img, (3, 1))
    img += rng.standard_normal(img.shape, dtype=np.float32) * np.float32(rng.uniform(0, 0.05))
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if rng.random() < 0.6:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 90))])[1], 1)
    # the finder reports the plate, or the holder, or something in between, and sometimes leans to one side
    l, t, r, b = frame * rng.random(4)
    flat = np.array([[l * w, t * h], [w - r * w, t * h], [w - r * w, h - b * h], [l * w, h - b * h]], np.float32)
    found = cv2.perspectiveTransform(flat[None], m)[0] + rng.normal(0, 0.035, (4, 2)) * h
    found[:2, 0] += rng.normal(0, 0.1) * h
    return img, found.astype(np.float32)


def in_holder(plate: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The plate in its dark holder, often with a line of small print. Also the holder's share of the new
    picture on the left, top, right and bottom."""
    ph, pw = plate.shape[:2]
    l, t, r = (int(v * ph) for v in rng.uniform(0.02, 0.12, 3))
    b = int(rng.uniform(0.03, 0.24) * ph)
    out = np.full((ph + t + b, pw + l + r, 3), int(rng.integers(8, 70)), np.uint8)
    out[t:t + ph, l:l + pw] = plate
    if b > 0.12 * ph and rng.random() < 0.7:                             # the garage's name
        x, end = l + int(rng.uniform(0, 0.5) * pw), l + int(rng.uniform(0.6, 1) * pw)
        shade = int(rng.integers(120, 240))
        while x < end:
            step = int(rng.integers(2, 6))
            top = t + ph + int(b * rng.uniform(0.2, 0.4))
            out[top:t + ph + int(b * 0.8), x:x + step] = shade
            x += step + int(rng.integers(1, 5))
    H, W = out.shape[:2]
    return out, np.array([l / W, t / H, r / W, b / H])


class SyntheticPlates(Dataset):
    """Item i of seed s is always the same plate, so `start` moves on to new ones."""

    def __init__(self, cfg: dict, profile: CountryProfile, n: int, seed: int):
        self.profile, self.n, self.seed = profile, n, seed
        self.size = tuple(cfg["preprocess"]["crop_size"])
        self.mean, self.std = cfg["preprocess"]["mean"], cfg["preprocess"]["std"]
        self.fonts = default_fonts(profile)

    def __len__(self) -> int:
        return self.n

    def crop(self, i: int) -> tuple[np.ndarray, str]:
        rng = np.random.default_rng((self.seed, i))
        key, layout, _, plate = random_plate(self.profile, self.fonts, rng)
        img, corners = photograph(wear(plate, rng), rng)
        warp = warp_two_rows if layout.rows == 2 else warp_plate
        return warp(img, corners, self.size), key.rpartition(":")[2]

    def __getitem__(self, i: int):
        crop, text = self.crop(i)
        return to_tensor(crop, self.mean, self.std), torch.tensor(self.profile.encode(text)), text


def read_real(labels: Path, detector: Path, profile: CountryProfile, root: Path = REPO_ROOT) -> list:
    """(cut-out with a margin, corners in it, text) of every plate in the group "train" that the detector finds."""
    from ..eval.real_plates import find
    from ..models.detector import load_detector

    df = pd.read_csv(labels, dtype={"text": str})
    held_out = set(df[df.group != "train"].text)
    df = df[df.group == "train"]
    if df.empty:
        raise SystemExit(f'{labels} has no plates in the group "train"')
    if both := held_out & set(df.text):
        raise SystemExit(f"{len(both)} cars are in the group train and in another group: the test would be worthless")
    if bad := [t for t in df.text if not profile.valid(t)]:
        raise SystemExit(f"{len(bad)} labels are not valid {profile.code} plates")
    model, out = load_detector(detector), []
    for r in df.itertuples():
        box = None if pd.isna(r.x1) else (r.x1, r.y1, r.x2, r.y2)
        hit = find(model, load_image(root / r.path), box, 0.3)
        if hit is None:
            continue
        img, corners = hit
        margin = 0.4 * float(np.ptp(corners[:, 1]))
        lo = np.maximum(corners.min(0) - margin, 0).astype(int)
        hi = (corners.max(0) + margin).astype(int) + 1
        out.append((img[lo[1]:hi[1], lo[0]:hi[0]].copy(), (corners - lo).astype(np.float32), r.text))
    print(f"{len(out)} real plates for training; {len(df) - len(out)} not found by the detector", flush=True)
    return out


class Mixed(Dataset):
    """Drawn plates, with a share of real ones."""

    def __init__(self, drawn: SyntheticPlates, real: list, share: float):
        self.drawn, self.real, self.share = drawn, real, share

    def __len__(self) -> int:
        return len(self.drawn)

    def __getitem__(self, i: int):
        rng = np.random.default_rng((self.drawn.seed, i, 7))
        if rng.random() >= self.share:
            return self.drawn[i]
        d = self.drawn
        img, corners, text = self.real[int(rng.integers(len(self.real)))]
        h = float(np.ptp(corners[:, 1]))
        moved = corners + rng.normal(0, 0.035, (4, 2)) * h
        moved[:2, 0] += rng.normal(0, 0.05) * h
        # a short plate can have one row or two: the text says nothing about it, so use the clear cases only
        crops = crops_for_reading(img, moved.astype(np.float32), d.size, d.profile)
        if len(crops) > 1:
            return self.drawn[i]
        x = crops[0].astype(np.float32) / 255
        x = (np.clip(x, 0, 1) ** rng.uniform(0.7, 1.5) - 0.5) * rng.uniform(0.6, 1.15) + 0.5 + rng.uniform(-0.15, 0.15)
        if rng.random() < 0.3:
            x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.3, 1.2)))
        crop = (np.clip(x, 0, 1) * 255).astype(np.uint8)
        return to_tensor(crop, d.mean, d.std), torch.tensor(d.profile.encode(text)), text


def _one_thread(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def start_from(model: nn.Module, path: Path, country: str) -> None:
    """Start from a trained recognizer. The last layer is only kept if it was trained for the same country."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt["state_dict"]
    if get_profile(ckpt.get("config", {}).get("country")).code == country:
        model.load_state_dict(state)
        return
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")}, strict=False)


def train(country: str, out: Path, steps: int, batch: int, lr: float, workers: int, eval_every: int = 1000,
          init: Path | None = REPO_ROOT / "weights" / "cn" / "crnn.pt", seed: int = 42,
          real: Path | None = None, real_share: float = 0.3, detector: Path | None = None) -> dict:
    profile = get_profile(country)
    cfg = load_config(REPO_ROOT / "config.yaml", [f"country={profile.code}"])
    cfg["crnn"].pop("plate_lengths", None)
    set_seed(cfg["seed"])
    dev = device()
    out.mkdir(parents=True, exist_ok=True)
    log = JsonlLogger(new_run_dir(cfg, f"crnn-{profile.code}") / "log.jsonl")
    kw = dict(batch_size=batch, collate_fn=collate_plates, num_workers=workers, worker_init_fn=_one_thread,
              pin_memory=dev.type == "cuda")
    val = list(DataLoader(SyntheticPlates(cfg, profile, 1500, VAL_SEED), **kw))
    model = build_recognizer(cfg)
    if init is not None:
        start_from(model, init, profile.code)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ctc, ce = nn.CTCLoss(blank=0, zero_infinity=True), nn.NLLLoss()
    plan = {"steps": steps, "batch": batch, "lr": lr, "seed": seed}
    data = SyntheticPlates(cfg, profile, steps * batch, seed)
    if real is not None:
        data = Mixed(data, read_real(real, detector, profile), real_share)
        plan |= {"real": len(data.real), "real_share": real_share}
    resume = Resume(out / "resume.pt", plan, model=model, opt=opt,
                    sched=sched, scaler=scaler)
    first, best = resume.load()
    best = best or {"plate_acc": -1.0}
    if first:
        print(f"continuing after step {first}", flush=True)
    loader = DataLoader(From(data, first * batch), **kw)
    running, t0 = 0.0, time.time()
    for step, (x, y, lengths, _) in enumerate(loader, first + 1):
        model.train()
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            loss, _ = compute_loss(model, x.to(dev, non_blocking=True), y.to(dev), lengths, "ctc", ctc, ce)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        running += loss.item()
        if step % eval_every == 0 or step == steps:
            res = evaluate(model, val, dev, "ctc", profile=profile)
            n = step % eval_every or eval_every
            log.log(step=step, train_loss=running / n, seconds=time.time() - t0, **res)
            print(f"step {step}: train {running / n:.4f} synthetic val {res} ({time.time() - t0:.0f}s)", flush=True)
            running = 0.0
            if res["plate_acc"] > best["plate_acc"]:
                best = res | {"step": step}
                save_checkpoint(out / "crnn.pt", model, cfg, val=best)
            resume.save(step, best)
    resume.done()
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--country", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--init", type=Path, default=REPO_ROOT / "weights" / "cn" / "crnn.pt", help="weights to start from")
    ap.add_argument("--seed", type=int, default=42, help="another seed draws other plates")
    ap.add_argument("--real", type=Path, help='labels file whose group "train" is mixed in')
    ap.add_argument("--real-share", type=float, default=0.3)
    ap.add_argument("--detector", type=Path, help="needed with --real: finds the corners")
    a = ap.parse_args()
    if a.real and not a.detector:
        ap.error("--real needs --detector")
    print(train(a.country, a.out, a.steps, a.batch, a.lr, a.workers, a.eval_every, a.init, a.seed,
                a.real, a.real_share, a.detector))


if __name__ == "__main__":
    main()
