"""Character segmentation for Model B (HOG + SVM).

Binarize (Otsu), trim the plate frame, find character columns from the vertical projection
profile, then merge or split blobs until there are exactly 7. Only if that fails does it fall
back to the fixed 7-slot layout of a standard 440 mm Chinese plate. The fallback is reported
(`Segmentation.fallback`) so its rate can be logged (E6): Model B gets a fair segmenter, not a
strawman.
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


def segment(crop_rgb: np.ndarray, length: int = PLATE_LEN) -> Segmentation:
    bw = binarize(crop_rgb)
    h, w = bw.shape
    y0, y1 = vertical_bounds(bw)
    band = bw[y0:y1] > 0
    # drop thin vertical frame lines at the left/right edges
    band[:, : int(w * 0.02)] = False
    band[:, w - int(w * 0.02):] = False
    col = band.mean(axis=0)
    runs = _runs(col > 0.05)

    # drop specks and the separator dot: too little ink height
    keep = []
    for a, b in runs:
        rows = np.nonzero(band[:, a:b].any(axis=1))[0]
        if len(rows) and (rows[-1] - rows[0] + 1) >= 0.4 * (y1 - y0) and b - a >= 2:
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

    if len(runs) != length:
        return Segmentation(fixed_slots(w, y0, y1), True, bw)
    boxes = [(int(a), int(y0), int(b), int(y1)) for a, b in runs]
    return Segmentation(boxes, False, bw)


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
