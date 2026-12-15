"""Character segmentation for Model B (HOG + SVM).

Both methods binarize (Otsu), trim the plate frame and work on the vertical projection profile.

- ``projection`` (first version): find character columns, then merge or split blobs until there
  are exactly 7; fall back to the fixed 7-slot layout of a standard 440 mm plate if that fails.
  On CCPD validation crops (160 x 48 px, characters ~16 px wide, gaps ~4 px) touching characters
  made the merge/split step shift later characters by one slot on many plates, even though it
  almost always reached 7 boxes (see docs/decisions.md, 2026-12-15).
- ``template`` (default): fit the standard plate layout to the projection profile (global shift
  and scale that put the most ink inside character slots and the least in the gaps), then
  centre each slot on its character within +-2 px. Every slot is cut the same way, so HOG sees
  consistent patches. ``fallback`` then means: the projection method disagrees with the fitted
  template (or the plate has no ink), which is the rate reported in E6.

Model B gets a fair segmenter, not a strawman.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..data.charset import PLATE_LEN

# Standard plate, in mm: 45 mm characters, 12 mm gaps, 34 mm between characters 2 and 3
# (holds the separator dot), 15.5 mm side margins. Total width 440 mm.
_STARTS_MM = [15.5, 72.5, 151.5, 208.5, 265.5, 322.5, 379.5]
_CHAR_MM = 45.0
_PLATE_MM = 440.0


@dataclass
class Segmentation:
    boxes: list[tuple[int, int, int, int]]   # x0, y0, x1, y1 per character (exclusive end)
    fallback: bool
    binary: np.ndarray


def binarize(crop_rgb: np.ndarray) -> np.ndarray:
    """Otsu threshold with characters white (255) on black."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = bw.shape
    inner = bw[h // 4: 3 * h // 4, w // 10: 9 * w // 10]
    if inner.mean() > 127:  # dark characters on a light plate (e.g. yellow / green): invert
        bw = 255 - bw
    return bw


def vertical_bounds(bw: np.ndarray) -> tuple[int, int]:
    """Rows that contain characters: drop the plate frame and rivets at top/bottom."""
    h = bw.shape[0]
    rows = (bw > 0).mean(axis=1)
    ink = np.nonzero((rows > 0.08) & (rows < 0.85))[0]
    if len(ink) < h * 0.3:
        return int(h * 0.1), int(h * 0.9)
    return int(ink[0]), int(ink[-1]) + 1


def fixed_slots(width: int, y0: int, y1: int) -> list[tuple[int, int, int, int]]:
    s = width / _PLATE_MM
    return [(int(round(x * s)), y0, int(round((x + _CHAR_MM) * s)), y1) for x in _STARTS_MM]


def _runs(mask: np.ndarray) -> list[list[int]]:
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(mask)])
    return runs


def _band(bw: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Character rows as a boolean mask, with thin frame lines at the left/right edges removed."""
    w = bw.shape[1]
    y0, y1 = vertical_bounds(bw)
    band = bw[y0:y1] > 0
    band[:, : int(w * 0.02)] = False
    band[:, w - int(w * 0.02):] = False
    return band, y0, y1


def projection_runs(band: np.ndarray, length: int = PLATE_LEN) -> list[list[int]] | None:
    """First version: character columns from the projection profile, merged/split to `length`."""
    w = band.shape[1]
    y_span = band.shape[0]
    col = band.mean(axis=0)
    runs = _runs(col > 0.05)

    # drop specks and the separator dot: too little ink height
    keep = []
    for a, b in runs:
        rows = np.nonzero(band[:, a:b].any(axis=1))[0]
        if len(rows) and (rows[-1] - rows[0] + 1) >= 0.4 * y_span and b - a >= 2:
            keep.append([a, b])
    runs = keep

    expected = w * (_CHAR_MM / _PLATE_MM)
    # merge: the province character is often several blobs; merge the narrowest adjacent pair
    while len(runs) > length:
        widths = [runs[i + 1][1] - runs[i][0] for i in range(len(runs) - 1)]
        i = int(np.argmin(widths))
        if widths[i] > 1.6 * expected:
            break
        runs[i] = [runs[i][0], runs[i + 1][1]]
        del runs[i + 1]
    # split: touching characters form one wide blob; split the widest in two
    while 0 < len(runs) < length:
        widths = [b - a for a, b in runs]
        i = int(np.argmax(widths))
        if widths[i] < 1.5 * expected:
            break
        a, b = runs[i]
        m = (a + b) // 2
        runs[i:i + 1] = [[a, m], [m, b]]

    return runs if len(runs) == length else None


def _template(w: int, scale: float, dx: float) -> np.ndarray:
    """(7, 2) slot edges in px for the standard layout, scaled about the plate centre and shifted."""
    k, c = w / _PLATE_MM, w / 2
    starts = np.array(_STARTS_MM) * k
    edges = np.stack([starts, starts + _CHAR_MM * k], axis=1)
    return c + (edges - c) * scale + dx


def fit_template(col: np.ndarray, scales=np.linspace(0.92, 1.08, 9), max_shift: float = 0.06,
                 refine: int = 2) -> np.ndarray:
    """Slot edges (7, 2) that best explain the ink profile `col` (ink fraction per column)."""
    w = len(col)
    cum = np.concatenate([[0.0], np.cumsum(col)])

    def ink(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = np.clip(np.round(a).astype(int), 0, w)
        b = np.clip(np.round(b).astype(int), 0, w)
        return cum[b] - cum[a], np.maximum(b - a, 1)

    best, best_score = None, -np.inf
    for scale in scales:
        for dx in np.arange(-max_shift * w, max_shift * w + 0.5, 1.0):
            e = _template(w, scale, dx)
            inside, n_in = ink(e[:, 0], e[:, 1])
            gaps, n_gap = ink(e[:-1, 1], e[1:, 0])
            score = inside.sum() / n_in.sum() - gaps.sum() / n_gap.sum()
            if score > best_score:
                best, best_score = e, score
    # centre each slot on its own character (touching neighbours, local warp error)
    out = best.copy()
    for i, (a, b) in enumerate(best):
        shifts = np.arange(-refine, refine + 1)
        gain = [ink(np.array([a + d]), np.array([b + d]))[0][0]
                - col[int(np.clip(round(a + d) - 1, 0, w - 1))] - col[int(np.clip(round(b + d), 0, w - 1))]
                for d in shifts]
        out[i] += shifts[int(np.argmax(gain))]
    return out


def segment(crop_rgb: np.ndarray, length: int = PLATE_LEN, method: str = "template") -> Segmentation:
    """Seven character boxes (x0, y0, x1, y1). See the module docstring for the two methods."""
    bw = binarize(crop_rgb)
    w = bw.shape[1]
    band, y0, y1 = _band(bw)
    runs = projection_runs(band, length)
    if method == "projection":
        if runs is None:
            return Segmentation(fixed_slots(w, y0, y1), True, bw)
        return Segmentation([(int(a), int(y0), int(b), int(y1)) for a, b in runs], False, bw)
    if method != "template":
        raise ValueError(f"unknown segmentation method {method!r}")

    col = band.mean(axis=0)
    if col.sum() < 1e-6:  # no ink at all: nothing to fit
        return Segmentation(fixed_slots(w, y0, y1), True, bw)
    edges = fit_template(col)
    boxes = [(int(max(0, round(a))), int(y0), int(min(w, round(b))), int(y1)) for a, b in edges]
    if runs is None:
        disagree = True
    else:
        slot_w = np.mean([b - a for a, b in edges])
        centres = np.array([(a + b) / 2 for a, b in runs])
        disagree = bool(np.any(np.abs(centres - edges.mean(axis=1)) > 0.4 * slot_w))
    return Segmentation(boxes, disagree, bw)


def char_images(crop_rgb: np.ndarray, seg: Segmentation, size: tuple[int, int] = (40, 20)) -> list[np.ndarray]:
    """Cut each character from the grayscale crop and resize to (H, W) = size."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    out = []
    for x0, y0, x1, y1 in seg.boxes:
        x0, x1 = max(0, x0 - 1), min(gray.shape[1], x1 + 1)
        patch = gray[y0:y1, x0:x1]
        if patch.size == 0:
            patch = np.zeros((size[0], size[1]), np.uint8)
        out.append(cv2.resize(patch, (size[1], size[0]), interpolation=cv2.INTER_AREA))
    return out
