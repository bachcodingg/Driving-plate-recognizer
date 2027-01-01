"""Corner geometry and perspective warping.

Corner arrays are (4, 2) float32 in the order top-left, top-right, bottom-right, bottom-left,
in pixel coordinates of the image they belong to.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..countries import CountryProfile

CROP_H, CROP_W = 48, 160


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Put 4 arbitrary points into TL, TR, BR, BL order (e.g. cv2.boxPoints output)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(d)], pts[np.argmax(d)]
    ordered = np.stack([tl, tr, br, bl])
    if len({tuple(p) for p in ordered.tolist()}) < 4:  # degenerate (e.g. 45 degree box)
        c = pts.mean(axis=0)
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        pts = pts[np.argsort(ang)]  # clockwise in image coords starting near -pi (left)
        start = np.argmin(pts.sum(axis=1))
        ordered = np.roll(pts, -start, axis=0)
    return ordered.astype(np.float32)


def warp_plate(image: np.ndarray, corners: np.ndarray, size: tuple[int, int] = (CROP_H, CROP_W)) -> np.ndarray:
    """Perspective-warp the plate quadrilateral to a fixed (H, W) crop."""
    h, w = size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(np.asarray(corners, dtype=np.float32), dst)
    return cv2.warpPerspective(image, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def warp_two_rows(image: np.ndarray, corners: np.ndarray, size: tuple[int, int] = (CROP_H, CROP_W)) -> np.ndarray:
    """Warp a two-row plate and put the lower row to the right of the upper one, so the recognizer
    reads every plate as one line. The rows are cut at half height."""
    h, w = size
    both = warp_plate(image, corners, (2 * h, w // 2))
    return np.hstack([both[:h], cv2.resize(both[h:], (w - w // 2, h))])


def quad_aspect(corners: np.ndarray) -> float:
    c = np.asarray(corners, dtype=float)
    width = np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])
    height = np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])
    return width / max(height, 1e-6)


def crop_for_reading(image: np.ndarray, corners: np.ndarray, size: tuple[int, int],
                     profile: CountryProfile) -> np.ndarray:
    """The crop the recognizer sees, in training and at the gate: one line of text. The shape of the
    quadrilateral tells whether the plate has one row or two."""
    two_rows = profile.layout_for(quad_aspect(corners)).rows == 2
    return (warp_two_rows if two_rows else warp_plate)(image, corners, size)


def crops_for_reading(image: np.ndarray, corners: np.ndarray, size: tuple[int, int],
                      profile: CountryProfile) -> list[np.ndarray]:
    """Like crop_for_reading, but both cuts if the shape does not settle it: from the side, a one-row plate
    looks as short as a two-row plate. The reader then keeps the more confident of the two reads."""
    return [cut(image, corners, size) for cut in cuts_for_reading(corners, profile)]


def cuts_for_reading(corners: np.ndarray, profile: CountryProfile) -> list:
    """The functions that make the crops of `crops_for_reading`."""
    rows = {x.rows for x in profile.layouts}
    aspect = quad_aspect(corners)
    if rows == {1, 2} and 1.4 < aspect < 3.6:
        return [warp_plate, warp_two_rows]
    return [warp_two_rows if profile.layout_for(aspect).rows == 2 else warp_plate]


def expand_quad(corners: np.ndarray, margin: float) -> np.ndarray:
    """Grow a quad around its centre by `margin` of its width/height on each side."""
    c = np.asarray(corners, dtype=np.float32)
    centre = c.mean(axis=0)
    return centre + (c - centre) * (1.0 + 2.0 * margin)


def padded_warp(image: np.ndarray, corners: np.ndarray, size: tuple[int, int], margin: float = 0.15):
    """Warp an enlarged region around the plate (for the crop cache).

    Returns the padded crop and the plate corners expressed in the crop's pixel frame, so
    corner-jitter augmentation can still be applied later without the full image.
    """
    h, w = size
    big = expand_quad(corners, margin)
    crop = warp_plate(image, big, size)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(big.astype(np.float32), dst)
    inner = cv2.perspectiveTransform(np.asarray(corners, np.float32)[None], m)[0]
    return crop, inner.astype(np.float32)


def bbox_from_corners(corners: np.ndarray) -> tuple[float, float, float, float]:
    c = np.asarray(corners)
    return float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())


def box_iou(a, b) -> float:
    """IoU of two (x1, y1, x2, y2) boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def normalize_corners(corners: np.ndarray, width: int, height: int) -> np.ndarray:
    """Pixel corners -> flat (8,) vector in [0, 1] (x / W, y / H)."""
    c = np.asarray(corners, dtype=np.float32) / np.array([width, height], dtype=np.float32)
    return c.reshape(-1)


def denormalize_corners(vec: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.asarray(vec, dtype=np.float32).reshape(4, 2) * np.array([width, height], dtype=np.float32)


def corners_from_row(row) -> np.ndarray:
    """Corners from a split-CSV row (pandas Series or dict)."""
    return np.array(
        [[row["tl_x"], row["tl_y"]], [row["tr_x"], row["tr_y"]], [row["br_x"], row["br_y"]], [row["bl_x"], row["bl_y"]]],
        dtype=np.float32,
    )
