"""CJK font handling.

cv2.putText cannot draw Chinese characters, so text with a province character is rendered
with Pillow (GUI) or matplotlib font properties (figures) using Noto Sans SC.
Download it with `python scripts/download_font.py` (or `make font`).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

from .config import REPO_ROOT

DEFAULT_FONT = REPO_ROOT / "app" / "fonts" / "NotoSansSC-Regular.otf"


def font_path(cfg: dict | None = None) -> Path | None:
    p = Path(cfg["paths"]["font"]) if cfg else DEFAULT_FONT
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p if p.exists() else None


@lru_cache(maxsize=8)
def pil_font(size: int = 24, path: str | None = None):
    p = path or (str(DEFAULT_FONT) if DEFAULT_FONT.exists() else None)
    if p:
        return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def cjk_font_properties(cfg: dict | None = None):
    """matplotlib FontProperties for the CJK font, or None (falls back to default font)."""
    from matplotlib.font_manager import FontProperties

    p = font_path(cfg)
    return FontProperties(fname=str(p)) if p else None
