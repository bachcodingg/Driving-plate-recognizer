"""Parse CCPD file names into labels.

A CCPD file name holds every label, separated by "-":

    025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg
    |   |      |               |                               |                    |  |
    |   |      bbox x1&y1_x2&y2 4 corners, starting bottom-right, clockwise   brightness blur
    |   tilt: horizontal_vertical (degrees)           7 character indices
    area ratio (plate area / image area, in percent)

Corners are returned in the canonical order used everywhere else in the repo:
top-left, top-right, bottom-right, bottom-left.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .charset import ADS_CCPD, ALPHABETS_CCPD, PLACEHOLDER, PROVINCES_CCPD


@dataclass
class CCPDRecord:
    path: str
    area: float
    tilt_h: int
    tilt_v: int
    bbox: tuple[int, int, int, int]          # x1, y1, x2, y2
    corners: np.ndarray = field(repr=False)  # (4, 2) float32: TL, TR, BR, BL
    char_indices: tuple[int, ...]
    text: str
    brightness: int
    blur: int

    @property
    def has_placeholder(self) -> bool:
        return PLACEHOLDER in self.text[1:] or self.text[0] == PLACEHOLDER

    @property
    def subset(self) -> str:
        """Parent folder name, e.g. 'ccpd_blur'."""
        return os.path.basename(os.path.dirname(self.path))


def indices_to_text(indices: tuple[int, ...] | list[int]) -> str:
    """Map CCPD character indices to the plate string."""
    if len(indices) < 2:
        raise ValueError(f"plate needs at least 2 characters, got {indices}")
    chars = [PROVINCES_CCPD[indices[0]], ALPHABETS_CCPD[indices[1]]]
    chars += [ADS_CCPD[i] for i in indices[2:]]
    return "".join(chars)


def _pair(token: str) -> tuple[int, int]:
    x, y = token.split("&")
    return int(x), int(y)


def parse_ccpd_name(path: str) -> CCPDRecord:
    """Parse one CCPD image path. Raises ValueError on malformed names."""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"not a CCPD file name (expected 7 fields): {path}")
    area_s, tilt_s, bbox_s, corners_s, chars_s, bright_s, blur_s = parts
    try:
        tilt_h, tilt_v = (int(t) for t in tilt_s.split("_"))
        p1, p2 = (_pair(t) for t in bbox_s.split("_"))
        raw = [_pair(t) for t in corners_s.split("_")]
        indices = tuple(int(i) for i in chars_s.split("_"))
    except (ValueError, IndexError) as exc:
        raise ValueError(f"malformed CCPD file name: {path}") from exc
    if len(raw) != 4:
        raise ValueError(f"expected 4 corners in {path}")

    # CCPD order: bottom-right, bottom-left, top-left, top-right -> TL, TR, BR, BL
    br, bl, tl, tr = raw
    corners = np.array([tl, tr, br, bl], dtype=np.float32)

    return CCPDRecord(
        path=path,
        area=float(area_s),
        tilt_h=tilt_h,
        tilt_v=tilt_v,
        bbox=(p1[0], p1[1], p2[0], p2[1]),
        corners=corners,
        char_indices=indices,
        text=indices_to_text(indices),
        brightness=int(bright_s),
        blur=int(blur_s),
    )


def try_parse(path: str) -> CCPDRecord | None:
    """Like parse_ccpd_name but returns None instead of raising (e.g. ccpd_np has no labels)."""
    try:
        return parse_ccpd_name(path)
    except ValueError:
        return None
