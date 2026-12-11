"""Train-only augmentation aimed at the capture conditions of the CCPD test subsets.

- DB (dark/bright):      brightness, contrast, low-light gamma
- Blur:                  Gaussian and motion blur
- Rotate / Tilt:         rotation up to +-15 degrees, random perspective
- imperfect localization: corner jitter of a few pixels before warping

No horizontal flips: they mirror characters.
All functions take a numpy RNG so augmentation is reproducible per worker.
"""
from __future__ import annotations

import cv2
import numpy as np


def photometric(img: np.ndarray, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """Brightness / contrast / gamma / blur on a uint8 HxWx3 image."""
    out = img.astype(np.float32) / 255.0
    b = cfg.get("brightness", 0.0)
    c = cfg.get("contrast", 0.0)
    if b:
        out = out + rng.uniform(-b, b) * 0.5
    if c:
        mean = out.mean()
        out = (out - mean) * rng.uniform(1 - c, 1 + c) + mean
    out = np.clip(out, 0.0, 1.0)
    lo, hi = cfg.get("gamma_range", (1.0, 1.0))
    if rng.random() < 0.5 and (lo, hi) != (1.0, 1.0):
        out = out ** rng.uniform(lo, hi)
    out = (out * 255.0).astype(np.uint8)

    if rng.random() < cfg.get("blur_prob", 0.0):
        out = gaussian_blur(out, rng) if rng.random() < 0.5 else motion_blur(out, rng)
    return out


def gaussian_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    k = int(rng.choice([3, 5, 7]))
    return cv2.GaussianBlur(img, (k, k), 0)


def motion_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    k = int(rng.integers(5, 12))
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel)


def rotate_with_corners(img: np.ndarray, corners: np.ndarray, angle: float):
    """Rotate the whole image around its centre and move the corners with it."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    pts = np.hstack([corners, np.ones((4, 1), np.float32)]) @ m.T
    return out, pts.astype(np.float32)


def perspective_with_corners(img: np.ndarray, corners: np.ndarray, strength: float, rng: np.random.Generator):
    """Random perspective of the whole image (moves each image corner by up to strength * size)."""
    h, w = img.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    jitter = rng.uniform(-strength, strength, size=(4, 2)) * np.array([w, h], dtype=np.float32)
    dst = (src + jitter).astype(np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    pts = cv2.perspectiveTransform(corners[None].astype(np.float32), m)[0]
    return out, pts.astype(np.float32)


def geometric_full(img: np.ndarray, corners: np.ndarray, cfg: dict, rng: np.random.Generator):
    """Geometric augmentation of a full scene image for LocNet training."""
    max_rot = cfg.get("max_rotation_deg", 0)
    if max_rot and rng.random() < 0.5:
        img, corners = rotate_with_corners(img, corners, float(rng.uniform(-max_rot, max_rot)))
    strength = cfg.get("perspective_jitter", 0.0)
    if strength and rng.random() < 0.5:
        img, corners = perspective_with_corners(img, corners, strength, rng)
    h, w = img.shape[:2]
    corners = np.clip(corners, 0, [w - 1, h - 1]).astype(np.float32)
    return img, corners


def jitter_quad(corners: np.ndarray, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """Perturb plate corners before warping: per-corner jitter plus a small rotation and tilt.

    Simulates imperfect localization and residual rotation/tilt in the warped crop.
    """
    c = np.asarray(corners, dtype=np.float32).copy()
    px = cfg.get("corner_jitter_px", 0)
    if px:
        c += rng.uniform(-px, px, size=c.shape).astype(np.float32)
    max_rot = cfg.get("max_rotation_deg", 0)
    if max_rot and rng.random() < 0.3:
        # residual rotation inside the crop: a few degrees only, the warp undoes the rest
        a = np.deg2rad(rng.uniform(-max_rot, max_rot) / 3.0)
        centre = c.mean(axis=0)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
        c = (c - centre) @ rot.T + centre
    return c
