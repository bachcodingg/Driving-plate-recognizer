"""Synthetic number plates for any country profile, for pre-training a recognizer.

    python -m src.data.plate_generator --country de --n 1000 --out data/synthetic/de [--font my.ttf] [--workers 4]

Draws random valid plates in the country's layouts and colours, wears them (dirt, fading, shadow), puts
them into a noisy scene at an angle and saves the photo. The CSV files have the columns of the CCPD splits
plus country, region, layout and style, so the training code reads them: train.csv and val.csv never
share a plate. The same seed gives the same images, whatever the number of workers.

What it is not: the state designs, seals and flags are plain stand-ins, and the default font is DejaVu
Sans Bold (free licence, ships with matplotlib), not an official plate font. Check the rights to a font
before using it with --font. Numbers measured on these images say nothing about real photos:
src/eval/release.py refuses them for calibration and holdout.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..countries import PROFILES, CountryProfile, Layout, Style, get_profile
from ..utils.fonts import DEFAULT_FONT

PX_PER_MM = 1.0
SCENE = (416, 256)                 # W, H
SUBSET = "synthetic"
COLUMNS = ["path", "subset", "text", "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y",
           "country", "region", "layout", "style"]


def default_font(profile: CountryProfile) -> Path:
    if profile.code == "cn":       # province characters need the CJK font
        if not DEFAULT_FONT.exists():
            raise SystemExit("run `python scripts/download_font.py` first: Chinese plates need its characters")
        return DEFAULT_FONT
    import matplotlib

    return Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"


@lru_cache(maxsize=512)
def _glyph(font: str, char: str, w: int, h: int) -> np.ndarray:
    """One character as an ink mask of exactly w x h pixels. Fails if the font does not have it."""
    f = ImageFont.truetype(font, 2 * h)
    missing = f.getmask("\uffff")
    mask = f.getmask(char)
    if mask.size == missing.size and bytes(mask) == bytes(missing):
        raise ValueError(f"{Path(font).name} has no character '{char}'")
    box = f.getbbox(char)
    img = Image.new("L", (box[2] - box[0], box[3] - box[1]))
    ImageDraw.Draw(img).text((-box[0], -box[1]), char, font=f, fill=255)
    if char in "1I":                                       # narrow characters keep their shape
        narrow = max(1, int(w * 0.45))
        out = Image.new("L", (w, h))
        out.paste(img.resize((narrow, h)), ((w - narrow) // 2, 0))
        return np.asarray(out)
    return np.asarray(img.resize((w, h)))


def draw_plate(profile: CountryProfile, key: str, layout: Layout, style: Style, font: str) -> np.ndarray:
    """A clean, flat plate as an RGB image."""
    W, H = int(layout.width_mm * PX_PER_MM), int(layout.height_mm * PX_PER_MM)
    img = Image.new("RGB", (W, H), style.background)
    d = ImageDraw.Draw(img)
    left = 8
    if profile.code == "de":                               # blue band with the country letter
        band = int(H * (0.4 if layout.rows == 1 else 0.22))
        d.rectangle((0, 0, band, H), fill=(0, 51, 153))
        letter = _glyph(font, "D", band // 2, band // 2)
        img.paste((255, 255, 255), (band // 4, H - band // 2 - 10), Image.fromarray(letter))
        left += band
    top = 8
    if profile.code == "us":                               # the state name sits in the upper strip
        size = H // 7
        f = ImageFont.truetype(font, size)
        name = f"STATE {key[:2]}"
        d.text(((W - d.textlength(name, font=f)) / 2, 8), name, font=f, fill=style.ink)
        top += size + 4
    d.rounded_rectangle((2, 2, W - 3, H - 3), radius=8, outline=style.ink, width=2)

    rows = profile.rows(key, layout)
    row_h = (H - top - 8) / len(rows)
    for r, text in enumerate(rows):
        ch = int(row_h * 0.86)
        small = {" ": 0.45, "-": 0.55, "·": 0.35, ".": 0.25}
        units = sum(small.get(c, 1.0) for c in text)
        cw = min((W - left - 10) / units, ch * 0.62)       # character pitch
        x = left + (W - left - 8 - cw * units) / 2
        y = int(top + r * row_h + (row_h - ch) / 2)
        for c in text:
            step = cw * small.get(c, 1.0)
            cx, cy = x + step / 2, y + ch / 2
            if c == "-" and profile.code == "de":          # inspection and state seals fill the gap
                for dy in (-0.22, 0.22):
                    rad = min(step * 0.42, ch * 0.18)
                    d.ellipse((cx - rad, cy + dy * ch - rad, cx + rad, cy + dy * ch + rad),
                              fill=(150, 160, 165), outline=(90, 95, 100))
            elif c == "-":
                d.rectangle((cx - step * 0.3, cy - ch * 0.05, cx + step * 0.3, cy + ch * 0.05), fill=style.ink)
            elif c in ".·":
                rad = ch * 0.05
                base = cy if c == "·" else y + ch - rad * 2
                d.ellipse((cx - rad, base - rad, cx + rad, base + rad), fill=style.ink)
            elif c != " ":
                g = _glyph(font, c, max(4, int(step * 0.84)), ch)
                img.paste(style.ink, (int(x + step * 0.08), y), Image.fromarray(g))
            x += step
    return np.asarray(img)


def wear(plate: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fading, a shadow edge, dirt spots, scratches and screws."""
    h, w = plate.shape[:2]
    x = plate.astype(np.float32)
    x = x * np.float32(rng.uniform(0.75, 1.0)) + np.float32(rng.uniform(0, 45))
    if rng.random() < 0.35:                                # shadow over one side
        edge = rng.uniform(0.2, 0.8) * w + np.arange(h)[:, None] * rng.uniform(-1, 1)
        x *= np.where(np.arange(w)[None, :] < edge, rng.uniform(0.45, 0.8), 1.0)[..., None].astype(np.float32)
    for _ in range(int(rng.integers(0, 5))):
        dirt = np.zeros((h, w), np.float32)
        centre = (int(rng.integers(w)), int(rng.integers(h)))
        cv2.ellipse(dirt, centre, (int(rng.integers(4, w // 8)), int(rng.integers(3, h // 5))), float(rng.uniform(0, 180)),
                    0, 360, float(rng.uniform(0.15, 0.6)), -1)
        dirt = cv2.GaussianBlur(dirt, (0, 0), 5)[..., None]
        x = x * (1 - dirt) + np.array([95, 80, 60], np.float32) * dirt
    for _ in range(int(rng.integers(0, 3))):
        p, q = [(int(rng.integers(w)), int(rng.integers(h))) for _ in range(2)]
        cv2.line(x, p, q, (170, 170, 170), 1, cv2.LINE_AA)
    if rng.random() < 0.6:
        for sx in (0.2, 0.8):
            cv2.circle(x, (int(w * sx), 7), 4, (120, 120, 120), -1, cv2.LINE_AA)
    return np.clip(x, 0, 255).astype(np.uint8)


def make_scene(plate: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The plate at an angle in front of a blurred background. Returns the photo and the corners (TL, TR, BR, BL)."""
    W, H = SCENE
    bg = cv2.resize(rng.integers(20, 200, (5, 8, 3), dtype=np.uint8), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    ph, pw = plate.shape[:2]
    scale = min(rng.uniform(0.35, 0.8) * W / pw, 0.6 * H / ph)
    half = np.array([pw, ph], np.float32) * scale / 2
    quad = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32) * half
    a = np.deg2rad(rng.normal(0, 5))
    quad = quad @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]], np.float32)
    quad += rng.uniform(-0.06, 0.06, (4, 2)) * half * 2
    lo, hi = quad.min(0), quad.max(0)
    room = np.maximum(np.array([W, H]) - (hi - lo) - 4, 0)
    quad = (quad - lo + 2 + rng.random(2) * room).astype(np.float32)
    # shrink first: warping a large plate down directly would alias
    small = cv2.resize(plate, (max(8, int(pw * scale)), max(8, int(ph * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    m = cv2.getPerspectiveTransform(np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], np.float32), quad)
    mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), m, (W, H))[..., None] / np.float32(255)
    img = bg * (1 - mask) + cv2.warpPerspective(small, m, (W, H), borderMode=cv2.BORDER_REPLICATE) * mask
    img *= np.float32(rng.uniform(0.35, 1.1))
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.4, 1.6)))
    if rng.random() < 0.2:                                 # motion blur
        k = int(rng.integers(3, 8))
        img = cv2.filter2D(img, -1, np.full((1, k), 1.0 / k))
    img += rng.standard_normal(img.shape, dtype=np.float32) * np.float32(rng.uniform(1, 9))
    return np.clip(img, 0, 255).astype(np.uint8), quad


def make_one(i: int, country: str, out: Path, font: str, seed: int, val_share: float) -> tuple[str, dict]:
    profile = get_profile(country)
    rng = np.random.default_rng((seed, i))
    key, fmt = profile.sample(rng)
    layout_name = rng.choice(fmt.layouts)
    layout = next(x for x in profile.layouts if x.name == layout_name)
    styles = [s for s in profile.styles if s.name in fmt.styles]
    share = np.array([s.share for s in styles])
    style = styles[int(rng.choice(len(styles), p=share / share.sum()))]
    img, quad = make_scene(wear(draw_plate(profile, key, layout, style, font), rng), rng)
    name = f"images/{i // 1000:04d}/{i:07d}.jpg"
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 95))])[1].tofile(str(path))
    corners = {f"{c}_{a}": round(float(v), 1) for c, p in zip(("tl", "tr", "br", "bl"), quad) for a, v in zip("xy", p)}
    # `text` is what the recognizer must read; the US state is not part of it and is in `region`
    row = {"path": name, "subset": SUBSET, "text": key.rpartition(":")[2], **corners, "country": profile.code,
           "region": profile.region(key), "layout": layout.name, "style": style.name}
    # the split depends on the plate alone, so a plate that is drawn twice stays on one side
    is_val = np.random.default_rng([ord(c) for c in key]).random() < val_share
    return ("val" if is_val else "train"), row


def generate(country: str, n: int, out: Path, seed: int = 0, font: str | None = None, val_share: float = 0.05,
             workers: int = 1) -> dict[str, int]:
    profile = get_profile(country)
    out = Path(out)
    if (out / "images").exists():
        raise SystemExit(f"{out} already has images: choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    font = str(font or default_font(profile))
    for c in profile.vocab:
        if c.isalnum():
            _glyph(font, c, 20, 40)                        # a missing character must fail now, not draw a box
    make = partial(make_one, country=profile.code, out=out, font=font, seed=seed, val_share=val_share)
    counts = {"train": 0, "val": 0}
    files = {k: open(out / f"{k}.csv", "w", newline="", encoding="utf-8") for k in counts}
    try:
        writers = {k: csv.DictWriter(f, COLUMNS) for k, f in files.items()}
        for w in writers.values():
            w.writeheader()
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                results = pool.map(make, range(n), chunksize=64)
                for split, row in results:
                    writers[split].writerow(row)
                    counts[split] += 1
        else:
            for split, row in map(make, range(n)):
                writers[split].writerow(row)
                counts[split] += 1
    finally:
        for f in files.values():
            f.close()
    if sum(counts.values()) != n:
        raise RuntimeError(f"made {sum(counts.values())} of {n} images")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--country", choices=sorted(PROFILES), required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--font", help="TTF or OTF file; check its licence")
    ap.add_argument("--val-share", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    print(generate(a.country, a.n, a.out, a.seed, a.font, a.val_share, a.workers), "->", a.out)


if __name__ == "__main__":
    main()
