"""Classical localization baseline (no learning): HSV blue mask + morphology + contours.

Shows what LocNet buys on Blur, Rotate and Challenge (experiment E1).
"""
from __future__ import annotations

import cv2
import numpy as np

from ..data.warp import order_corners

BLUE_LOW = np.array([100, 80, 50], dtype=np.uint8)    # OpenCV hue range is 0..180
BLUE_HIGH = np.array([130, 255, 255], dtype=np.uint8)


def blue_mask(image_rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))


def localize_hsv(image_rgb: np.ndarray, min_area_frac: float = 0.002,
                 aspect_range: tuple[float, float] = (2.0, 5.0)) -> np.ndarray | None:
    """Return plate corners (TL, TR, BR, BL) or None when no candidate passes the filters."""
    mask = blue_mask(image_rgb)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = image_rgb.shape[:2]
    best, best_score = None, 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_frac * h * w:
            continue
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if min(rw, rh) < 1:
            continue
        aspect = max(rw, rh) / min(rw, rh)
        if not aspect_range[0] <= aspect <= aspect_range[1]:
            continue
        fill = area / (rw * rh)          # plates are solid rectangles
        score = area * fill
        if score > best_score:
            best, best_score = rect, score
    if best is None:
        return None
    return order_corners(cv2.boxPoints(best))
