"""Train the plate detector.

    python -m src.train.train_detector --out build/detector [--steps 20000] [--workers 4]

Three kinds of training pictures, drawn at random:
- street photos from Open Images with a box around every plate. The box only tells how far the corners reach.
- the same photos with synthetic plates of all countries pasted over the real ones: exact corners.
- Chinese photos from product_train: exact corners.

After a crash the same command continues from the last evaluation.

The checkpoint is chosen on the validation photos of Open Images. The test photos are only used by
src/eval/detection.py.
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

from ..countries import PROFILES
from ..data.augment import gaussian_blur, motion_blur
from ..data.dataset import load_image
from ..data.plate_generator import default_fonts, random_plate, wear
from ..data.warp import corners_from_row
from ..models.detector import STRIDE, UNIT, PlateDetector, detect, iou, to_input
from ..utils.config import REPO_ROOT, JsonlLogger, load_config, new_run_dir, set_seed
from .common import From, Resume, device, save_checkpoint

OPEN_IMAGES = REPO_ROOT / "data" / "openimages"
SIZE = 512
MIN_WIDTH = 14        # narrower plates (pixels in the training picture) are neither right nor wrong


def read_boxes(split: str, root: Path = OPEN_IMAGES) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(photo path, boxes as fractions (n, 4), usable (n,)) for each photo that is on disk."""
    df = pd.read_csv(root / f"boxes_{split}.csv")
    df["usable"] = (df.IsGroupOf != 1) & (df.IsDepiction != 1)
    out = []
    for name, g in df.groupby("ImageID", sort=True):
        path = root / split / f"{name}.jpg"
        if path.exists():
            out.append((str(path), g[["XMin", "YMin", "XMax", "YMax"]].to_numpy(np.float32), g.usable.to_numpy()))
    return out


def box_to_quad(b) -> np.ndarray:
    return np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], np.float32)


def paste(img: np.ndarray, plate: np.ndarray, box: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw a plate over a real one, at least as large as it. Changes img and returns the corners."""
    x1, y1, x2, y2 = box
    ph, pw = plate.shape[:2]
    w = max(x2 - x1, (y2 - y1) * pw / ph) * rng.uniform(1.03, 1.25)
    h = w * ph / pw
    c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    q = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2
    a = np.deg2rad(rng.normal(0, 5))
    q = q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    q[[1, 2], 1] += rng.normal(0, 0.12) * w * 0.3                      # seen from the side
    q = (q * [rng.uniform(0.75, 1.0), 1] + rng.uniform(-0.05, 0.05, (4, 2)) * h + c).astype(np.float32)
    lo = np.maximum(np.floor(q.min(0)).astype(int) - 2, 0)
    hi = np.minimum(np.ceil(q.max(0)).astype(int) + 3, [img.shape[1], img.shape[0]])
    if (hi - lo < 4).any():
        return q
    region = img[lo[1]:hi[1], lo[0]:hi[0]]
    sw, sh = max(4, round(w)), max(4, round(h))
    small = cv2.resize(plate, (sw, sh), interpolation=cv2.INTER_AREA if sw < pw else cv2.INTER_LINEAR)
    m = cv2.getPerspectiveTransform(np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], np.float32), q - lo.astype(np.float32))
    size = (region.shape[1], region.shape[0])
    mask = cv2.warpPerspective(np.ones((sh, sw), np.float32), m, size)[..., None]
    top = cv2.warpPerspective(small, m, size, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    top *= np.clip(np.percentile(region, 90) / 215, 0.3, 1.1)          # as bright as the place it covers
    if rng.random() < 0.6:
        top = cv2.GaussianBlur(top, (0, 0), float(rng.uniform(0.3, 1.2)))
    region[:] = np.clip(region * (1 - mask) + top * mask, 0, 255).astype(np.uint8)
    return q


def light(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Another exposure, contrast and gamma, sometimes blur. A table per colour channel: about 1 ms."""
    x = np.arange(256, dtype=np.float32)[:, None] / 255
    mean = img[::8, ::8].mean() / 255
    x = np.clip((x + rng.uniform(-0.22, 0.22) - mean) * rng.uniform(0.55, 1.45) + mean, 0, 1)
    if rng.random() < 0.5:
        x = x ** rng.uniform(0.5, 2.0)
    table = np.clip(x * rng.uniform(0.92, 1.08, 3) * 255, 0, 255).astype(np.uint8)
    out = cv2.LUT(img, table[:, None, :])
    if rng.random() < 0.2:
        out = gaussian_blur(out, rng) if rng.random() < 0.5 else motion_blur(out, rng)
    return out


def targets(quads: np.ndarray, exact: np.ndarray, usable: np.ndarray, size: int = SIZE):
    """Training targets on the grid: score, score weight, corner offsets, kind (0 none, 1 box only, 2 exact)."""
    n = size // STRIDE
    heat, weight = np.zeros((n, n), np.float32), np.ones((n, n), np.float32)
    quad, kind = np.zeros((8, n, n), np.float32), np.zeros((n, n), np.int64)
    gx, gy = np.meshgrid((np.arange(n) + 0.5) * STRIDE, (np.arange(n) + 0.5) * STRIDE)
    for q, ex, ok in zip(quads, exact, usable):
        lo, hi = q.min(0), q.max(0)
        c, (w, h) = (lo + hi) / 2, hi - lo
        if not (0 <= c[0] < size and 0 <= c[1] < size) or not ok or w < MIN_WIDTH:
            x, y = np.abs(gx - c[0]) < w / 2 + STRIDE, np.abs(gy - c[1]) < h / 2 + STRIDE
            weight[x & y & (heat < 1)] = 0
            continue
        sx, sy = max(w * 0.12, 4.5), max(h * 0.18, 4.5)
        g = np.exp(-((gx - c[0]) ** 2 / (2 * sx ** 2) + (gy - c[1]) ** 2 / (2 * sy ** 2)))
        ix, iy = int(c[0] // STRIDE), int(c[1] // STRIDE)
        g[iy, ix] = 1.0
        near = g > 0.45
        rel = (q.reshape(8, 1, 1) - np.stack([gx, gy] * 4)) / UNIT
        quad[:, near] = rel[:, near]
        kind[near] = 2 if ex else 1
        weight[near] = 1
        heat = np.maximum(heat, g)
    return heat[None], weight[None], quad, kind


class DetectionData(Dataset):
    def __init__(self, n: int, seed: int, chinese: pd.DataFrame, root: Path):
        self.n, self.seed, self.root = n, seed, root
        self.photos = read_boxes("train")
        self.chinese = chinese
        self.fonts = {p: default_fonts(PROFILES[p]) for p in PROFILES}

    def __len__(self) -> int:
        return self.n

    def picture(self, i: int):
        rng = np.random.default_rng((self.seed, i))
        u = rng.random()
        if u < 0.2:
            row = self.chinese.iloc[int(rng.integers(len(self.chinese)))]
            img, quads = load_image(self.root / row.path), corners_from_row(row)[None]
            exact, usable = np.ones(1, bool), np.ones(1, bool)
        else:
            path, boxes, usable = self.photos[int(rng.integers(len(self.photos)))]
            img = load_image(path)
            px = boxes * np.tile([img.shape[1], img.shape[0]], 2)
            quads, exact = np.stack([box_to_quad(b) for b in px]), np.zeros(len(px), bool)
            if u < 0.55:                                             # paste synthetic plates over the real ones
                for k in range(len(px)):
                    if usable[k] and px[k, 2] - px[k, 0] > 12:
                        code = str(rng.choice(["de", "de", "de", "vn", "us"]))
                        plate = wear(random_plate(PROFILES[code], self.fonts[code], rng)[3], rng)
                        quads[k], exact[k] = paste(img, plate, px[k], rng), True
        return self.cut(img, quads, exact, usable, rng)

    @staticmethod
    def cut(img, quads, exact, usable, rng):
        """A random square of the photo around a random place, often with a plate, at a random scale."""
        k = int(rng.integers(len(quads)))
        w = float(np.ptp(quads[k][:, 0]))
        if rng.random() < 0.75:                                      # choose how large a plate will appear
            s = float(np.exp(rng.uniform(np.log(24), np.log(260)))) / max(w, 4)
            s = min(s, 3.0)
            centre = quads[k].mean(0) + rng.uniform(-0.42, 0.42, 2) * SIZE / s
        else:                                                        # the photo as it is seen at the gate
            s = SIZE / max(img.shape[:2]) * rng.uniform(0.9, 1.8)
            centre = rng.random(2) * [img.shape[1], img.shape[0]]
        full = np.array([img.shape[1], img.shape[0]], float)
        s = max(s, 0.7 * SIZE / full.max())
        half = np.minimum(SIZE / s, full) / 2                        # keep the cut inside the photo
        centre = np.clip(centre, half, full - half)
        a = np.deg2rad(rng.uniform(-10, 10)) if exact.all() and rng.random() < 0.5 else 0.0
        m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
        if s < 0.6:                                                  # shrink first, else small plates alias
            f = max(s / 0.9, 0.05)
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            img_m = m / f
        else:
            img_m = m
        shift = SIZE / 2 - m @ centre
        out = cv2.warpAffine(img, np.hstack([img_m, shift[:, None]]).astype(np.float32), (SIZE, SIZE),
                             borderValue=(114, 114, 114))
        return out, (quads @ m.T + shift).astype(np.float32), exact, usable

    def __getitem__(self, i: int):
        img, quads, exact, usable = self.picture(i)
        rng = np.random.default_rng((self.seed, i, 1))
        img = light(img, rng)
        if rng.random() < 0.4:
            img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])[1], 1)
        return (torch.from_numpy(img), *[torch.from_numpy(np.asarray(t)) for t in targets(quads, exact, usable)])


def loss_fn(heat, quad, t_heat, weight, t_quad, kind) -> tuple[torch.Tensor, torch.Tensor]:
    heat = heat.float()
    p = heat.sigmoid().clamp(1e-5, 1 - 1e-5)
    pos = (t_heat >= 1).float() * weight
    neg = (1 - t_heat).pow(4) * p.pow(2) * torch.log(1 - p) * (1 - (t_heat >= 1).float()) * weight
    n = pos.sum().clamp(min=1)
    score = -((1 - p).pow(2) * torch.log(p) * pos + neg).sum() / n
    mask = kind > 0
    if not mask.any():
        return score, score * 0
    q = quad.float().permute(0, 2, 3, 1)[mask].view(-1, 4, 2)
    t = t_quad.permute(0, 2, 3, 1)[mask].view(-1, 4, 2)
    ex = (kind[mask] == 2).float()
    size = (t.amax(1) - t.amin(1)).clamp(min=0.25)                   # errors relative to the plate's size
    corner = ((q - t).abs() / size[:, None]).mean((1, 2))
    # with a box only: the outermost corners must touch the box, and no corner may leave its own side
    q_box = torch.stack([torch.minimum(q[:, 0, 0], q[:, 3, 0]), torch.minimum(q[:, 0, 1], q[:, 1, 1]),
                         torch.maximum(q[:, 1, 0], q[:, 2, 0]), torch.maximum(q[:, 2, 1], q[:, 3, 1])], 1)
    t_box = torch.stack([t[:, 0, 0], t[:, 0, 1], t[:, 2, 0], t[:, 2, 1]], 1)
    box = ((q_box - t_box).abs() / size.repeat(1, 2)).mean(1)
    return score, (corner * ex + box * (1 - ex)).mean()


@torch.no_grad()
def score_photos(model, photos, min_px: int = 40, zoom: bool = False, min_score: float = 0.02) -> dict:
    """Recall and precision at IoU 0.5 over all thresholds. Plates narrower than min_px are left out."""
    hits, total = [], 0
    for path, boxes, usable in photos:
        img = load_image(path)
        px = boxes * np.tile([img.shape[1], img.shape[0]], 2)
        wide = usable & (px[:, 2] - px[:, 0] >= min_px)
        total += int(wide.sum())
        taken = set()
        for d in detect(model, img, min_score, zoom=zoom):
            overlap = [iou(d.box, b) for b in px]
            k = int(np.argmax(overlap))
            if overlap[k] >= 0.5 and k not in taken:
                taken.add(k)
                if wide[k]:
                    hits.append((d.score, 1))
            elif max(overlap) < 0.5 and d.box[2] - d.box[0] >= min_px:
                hits.append((d.score, 0))
    hits.sort(reverse=True)
    ok = np.cumsum([h for _, h in hits]) if hits else np.zeros(1)
    precision, recall = ok / np.arange(1, len(ok) + 1), ok / max(total, 1)
    best = np.maximum.accumulate(precision[::-1])[::-1]
    ap = float(np.sum(np.diff(np.concatenate([[0], recall])) * best))
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    k = int(np.argmax(f1))
    return {"ap50": ap, "f1": float(f1[k]), "threshold": float(hits[k][0]) if hits else 1.0,
            "precision": float(precision[k]), "recall": float(recall[k]), "plates": total, "photos": len(photos)}


def _one_thread(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def train(out: Path, steps: int, batch: int, lr: float, workers: int, eval_every: int, val_photos: int) -> dict:
    cfg = load_config(REPO_ROOT / "config.yaml")
    set_seed(cfg["seed"])
    dev = device()
    out.mkdir(parents=True, exist_ok=True)
    log = JsonlLogger(new_run_dir(cfg, "detector") / "log.jsonl")
    chinese = pd.read_csv(REPO_ROOT / "data" / "splits" / "product_train.csv",
                          usecols=["path"] + [f"{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in "xy"])
    data = DetectionData(steps * batch, cfg["seed"], chinese, REPO_ROOT / "data")
    val = read_boxes("validation")[:val_photos]
    print(f"{len(data.photos)} street photos, {len(chinese)} Chinese photos; {len(val)} validation photos", flush=True)
    model = PlateDetector().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    resume = Resume(out / "resume.pt", {"steps": steps, "batch": batch, "lr": lr}, model=model, opt=opt, sched=sched,
                    scaler=scaler)
    first, best = resume.load()
    best = best or {"ap50": -1.0}
    if first:
        print(f"continuing after step {first}", flush=True)
    loader = DataLoader(From(data, first * batch), batch_size=batch, num_workers=workers, worker_init_fn=_one_thread,
                        pin_memory=dev.type == "cuda")
    sums, t0 = np.zeros(2), time.time()
    for step, (x, *t) in enumerate(loader, first + 1):
        model.train()
        # contiguous(): with the permuted layout every step took 576 ms instead of 126 (RTX 3050 Ti)
        x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).contiguous().float().div_(127.5).sub_(1.0)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            heat, quad = model(x)
        a, b = loss_fn(heat, quad, *[v.to(dev, non_blocking=True) for v in t])
        opt.zero_grad(set_to_none=True)
        scaler.scale(a + 2.0 * b).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        sums += [a.item(), b.item()]
        if step % eval_every == 0 or step == steps:
            res = score_photos(model, val)
            mean = sums / (step % eval_every or eval_every)
            log.log(step=step, score_loss=mean[0], corner_loss=mean[1], seconds=time.time() - t0, **res)
            print(f"step {step}: loss {mean.round(4)} val { {k: round(v, 4) for k, v in res.items()} } "
                  f"({time.time() - t0:.0f}s)", flush=True)
            sums[:] = 0
            if res["ap50"] > best["ap50"]:
                best = res | {"step": step}
                save_checkpoint(out / "detector.pt", model, {}, val=best)
            resume.save(step, best)
    resume.done()
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--val-photos", type=int, default=300)
    a = ap.parse_args()
    print(train(a.out, a.steps, a.batch, a.lr, a.workers, a.eval_every, a.val_photos))


if __name__ == "__main__":
    main()
