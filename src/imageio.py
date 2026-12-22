"""Safe image decoding for untrusted uploads (API and console)."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_PIXELS = 40_000_000          # 40 MP: far above any gate camera, far below a decompression bomb
MIN_SIDE = 64
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}


class ImageError(ValueError):
    pass


def decode_image(data: bytes, max_bytes: int = 15 * 2**20) -> np.ndarray:
    """Bytes -> RGB uint8 array. Rejects oversized, non-image, bomb and tiny inputs with ImageError."""
    if not data:
        raise ImageError("empty file")
    if len(data) > max_bytes:
        raise ImageError(f"file is {len(data) / 2**20:.1f} MB; the limit is {max_bytes / 2**20:.0f} MB")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ALLOWED_FORMATS:
                raise ImageError(f"unsupported image format {im.format}")
            w, h = im.size
            if w * h > MAX_PIXELS:
                raise ImageError(f"image is {w} x {h} px; the limit is {MAX_PIXELS // 1_000_000} MP")
            if min(w, h) < MIN_SIDE:
                raise ImageError(f"image is {w} x {h} px; at least {MIN_SIDE} px per side is needed")
            # phone photos store their rotation in EXIF; apply it so the plate is upright
            return np.array(ImageOps.exif_transpose(im).convert("RGB"))
    except ImageError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ImageError(f"not a readable image ({type(e).__name__})") from e


def encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
