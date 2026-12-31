"""Synthetic number plates for any country profile, for pre-training a recognizer.

    python -m src.data.plate_generator --country de --n 1000 --out data/synthetic/de [--font my.ttf] [--workers 4]

Draws random valid plates in the country's layouts and colours, wears them (dirt, fading, shadow), puts
them into a noisy scene at an angle and saves the photo. The CSV files have the columns of the CCPD splits
plus country, region, layout and style, so the training code reads them: train.csv and val.csv never
share a plate. The same seed gives the same images, whatever the number of workers.

What it is not: the state designs, seals and flags are plain stand-ins. German plates use GL-Nummernschild (free licence,
`python scripts/fetch_open_data.py font`) if it is there, a copy of the official typeface. All others, and
Germany without it, use DejaVu Sans Bold, which ships with matplotlib. Check the rights to a font before
using it with --font. Numbers measured on these images say nothing about real photos:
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
from ..countries.base import pick
from ..utils.fonts import DEFAULT_FONT

PX_PER_MM = 0.75
SCENE = (416, 256)                 # W, H
SUBSET = "synthetic"
COLUMNS = ["path", "subset", "text", "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y",
           "country", "region", "layout", "style"]


GERMAN_FONTS = tuple(DEFAULT_FONT.parent / "gl-nummernschild" / f"GL-Nummernschild-{cut}.ttf" for cut in ("Mtl", "Eng"))


def default_fonts(profile: CountryProfile) -> tuple[str, ...]:
    if profile.code == "de" and all(f.exists() for f in GERMAN_FONTS):
        return tuple(map(str, GERMAN_FONTS))
    if profile.code == "cn":       # province characters need the CJK font
        if not DEFAULT_FONT.exists():
            raise SystemExit("run `python scripts/download_font.py` first: Chinese plates need its characters")
        return (str(DEFAULT_FONT),)
    import matplotlib

    return (str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"),)


@lru_cache(maxsize=512)
def _glyph(font: str, char: str, w: int, h: int) -> np.ndarray:
    """One character as an ink mask, h pixels high and at most w wide. Fails if the font does not have it."""
    f = ImageFont.truetype(font, 2 * h)
    missing = f.getmask("\uffff")
    mask = f.getmask(char)
    if mask.size == missing.size and bytes(mask) == bytes(missing):
        raise ValueError(f"{Path(font).name} has no character '{char}'")
    box = f.getbbox(char)
    img = Image.new("L", (box[2] - box[0], box[3] - box[1]))
    ImageDraw.Draw(img).text((-box[0], -box[1]), char, font=f, fill=255)
    # squeeze a wide character into its cell, but never stretch a narrow one such as 1 or I
    w = max(2, min(w, round(img.width * h / img.height)))
    return np.asarray(img.resize((w, h)))


def draw_plate(profile: CountryProfile, key: str, layout: Layout, style: Style, fonts: tuple[str, ...],
               rng: np.random.Generator) -> np.ndarray:
    """A clean, flat plate as an RGB image. `fonts`: the normal cut, then optionally a narrow one for long texts."""
    german = profile.code == "de"
    rows = profile.rows(key, layout)
    small = {" ": 0.45, "-": 0.55, "·": 0.35, ".": 0.25}
    if german:
        small |= {" ": 0.35, "-": 0.95}                    # the gap holds a 45 mm seal
    units = max(sum(small.get(c, 1.0) for c in text) for text in rows)
    width_mm = layout.width_mm
    if german and layout.rows == 1:                        # short plates are cut shorter
        width_mm = int(rng.integers(max(340, min(int(units * 47 + 65), 519)), 521))
    W, H = int(width_mm * PX_PER_MM), int(layout.height_mm * PX_PER_MM)
    img = Image.new("RGB", (W, H), style.background)
    d = ImageDraw.Draw(img)
    left = int(8 * PX_PER_MM)
    if german:                                             # blue band with the country letter
        band = int(43 * PX_PER_MM)
        low = H if layout.rows == 1 else int(H * 0.44)     # two rows: only a small box beside the town code
        d.rectangle((0, 0, band, low), fill=(0, 51, 153))
        letter = _glyph(fonts[0], "D", band // 3, band // 2)
        img.paste((255, 255, 255), (band // 3, int(low * 0.93) - band // 2), Image.fromarray(letter))
        ring = (band / 2, min(band * 0.75, low * 0.3), band * 0.3)
        for k in range(12):
            t = k * np.pi / 6
            x, y = ring[0] + ring[2] * np.sin(t), ring[1] + ring[2] * np.cos(t)
            d.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(255, 204, 0))
        left += band
    top = int(8 * PX_PER_MM)
    if profile.code == "us":                               # the state name sits in the upper strip
        size = H // 7
        f = ImageFont.truetype(fonts[0], size)
        name = f"STATE {key[:2]}"
        d.text(((W - d.textlength(name, font=f)) / 2, top), name, font=f, fill=style.ink)
        top += size + 4
    d.rounded_rectangle((1, 1, W - 2, H - 2), radius=int(8 * PX_PER_MM), outline=style.ink, width=max(1, int(2 * PX_PER_MM)))

    row_h = (H - top - 8 * PX_PER_MM) / len(rows)
    front = rng.random() < 0.3                             # a front plate has the state seal only
    for r, text in enumerate(rows):
        ch = int(75 * PX_PER_MM) if german else int(row_h * 0.86)
        margin = left if not german or r == 0 else int(8 * PX_PER_MM)
        cw = min((W - margin - 6 * PX_PER_MM) / sum(small.get(c, 1.0) for c in text), ch * (0.71 if german else 0.62))
        font = fonts[-1] if cw < 0.62 * ch else fonts[0]
        slack = W - margin - 6 * PX_PER_MM - cw * sum(small.get(c, 1.0) for c in text)
        x = margin + slack * (rng.uniform(0.2, 0.8) if german else 0.5)
        y = int(top + r * row_h + (row_h - ch) / 2)
        if german and layout.rows == 2 and r == 0:         # the seals follow the town code
            _seals(d, x + cw * (len(text) + 0.6), y + ch / 2, ch, cw, rng, front)
        for c in text:
            step = cw * small.get(c, 1.0)
            cx, cy = x + step / 2, y + ch / 2
            if c == "-" and german:
                _seals(d, cx, cy, ch, step, rng, front)
            elif c == "-":
                d.rectangle((cx - step * 0.3, cy - ch * 0.05, cx + step * 0.3, cy + ch * 0.05), fill=style.ink)
            elif c in ".·":
                rad = ch * 0.05
                base = cy if c == "·" else y + ch - rad * 2
                d.ellipse((cx - rad, base - rad, cx + rad, base + rad), fill=style.ink)
            elif c != " ":
                g = _glyph(font, c, max(4, int(step * (0.92 if german else 0.84))), ch)
                img.paste(style.ink, (int(x + (step - g.shape[1]) / 2), y), Image.fromarray(g))
            x += step
    return np.asarray(img)


_STICKERS = ((230, 120, 30), (40, 100, 190), (245, 205, 40), (130, 75, 45), (225, 130, 170), (50, 150, 70))


def _seals(d: ImageDraw.ImageDraw, cx: float, cy: float, ch: float, step: float, rng: np.random.Generator,
           front: bool) -> None:
    """German gap: inspection sticker above, state seal below. Sometimes missing or worn."""
    rad = min(step * 0.47, ch * 0.25)
    if not front and rng.random() < 0.93:
        colour = _STICKERS[int(rng.integers(len(_STICKERS)))]
        q = rad * 0.72
        d.ellipse((cx - q, cy - ch * 0.27 - q, cx + q, cy - ch * 0.27 + q), fill=colour, outline=(60, 60, 60))
        d.line((cx - q * 0.7, cy - ch * 0.27, cx + q * 0.7, cy - ch * 0.27), fill=(50, 50, 50))
    if rng.random() < 0.95:
        y = cy + ch * 0.24
        d.ellipse((cx - rad, y - rad, cx + rad, y + rad), fill=(200, 205, 205), outline=(110, 115, 120))
        crest = tuple(int(v) for v in rng.integers(20, 230, 3))
        d.polygon([(cx - rad * 0.45, y - rad * 0.5), (cx + rad * 0.45, y - rad * 0.5), (cx + rad * 0.4, y + rad * 0.2),
                   (cx, y + rad * 0.65), (cx - rad * 0.4, y + rad * 0.2)], fill=crest)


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


def random_plate(profile: CountryProfile, fonts: tuple[str, ...], rng: np.random.Generator):
    """(key, layout, style, clean drawing) of a random valid plate."""
    key, fmt = profile.sample(rng)
    layout = pick([x for x in profile.layouts if x.name in fmt.layouts], rng)
    style = pick([s for s in profile.styles if s.name in fmt.styles], rng)
    return key, layout, style, draw_plate(profile, key, layout, style, fonts, rng)


def make_one(i: int, country: str, out: Path, fonts: tuple[str, ...], seed: int, val_share: float) -> tuple[str, dict]:
    profile = get_profile(country)
    rng = np.random.default_rng((seed, i))
    key, layout, style, plate = random_plate(profile, fonts, rng)
    img, quad = make_scene(wear(plate, rng), rng)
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


def generate(country: str, n: int, out: Path, seed: int = 0, fonts: tuple[str, ...] | None = None, val_share: float = 0.05,
             workers: int = 1) -> dict[str, int]:
    profile = get_profile(country)
    out = Path(out)
    if (out / "images").exists():
        raise SystemExit(f"{out} already has images: choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    fonts = tuple(map(str, fonts or default_fonts(profile)))
    for c in profile.vocab:
        if c.isalnum():
            for font in fonts:
                _glyph(font, c, 20, 40)                        # a missing character must fail now, not draw a box
    make = partial(make_one, country=profile.code, out=out, fonts=fonts, seed=seed, val_share=val_share)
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
    ap.add_argument("--font", action="append", help="TTF or OTF file; check its licence. Twice: normal and narrow cut")
    ap.add_argument("--val-share", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    print(generate(a.country, a.n, a.out, a.seed, tuple(a.font) if a.font else None, a.val_share, a.workers), "->", a.out)


if __name__ == "__main__":
    main()
