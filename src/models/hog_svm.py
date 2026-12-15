"""Model B: segmentation + HOG features + three SVMs matching the plate grammar.

Each segmented character -> grayscale 20 x 40 -> HOG (cell 5 x 5, 9 orientations)
-> StandardScaler -> optional PCA (95% variance) -> RBF SVC.
Slot 1 uses the province classifier, slot 2 the letter classifier, slots 3..7 the
alphanumeric classifier. Plate confidence = the smallest decision margin (top-1 minus top-2
one-vs-rest score) over the 7 characters, so Model B can also accept or reject.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from ..data.charset import PLATE_LEN
from .segment import char_images, segment

GROUPS = ("province", "letter", "alnum")


def slot_group(position: int) -> str:
    return GROUPS[min(position, 2)]


def hog(gray: np.ndarray, cell: tuple[int, int] = (5, 5), orientations: int = 9, eps: float = 1e-6) -> np.ndarray:
    """Histogram of Oriented Gradients, written out in NumPy.

    Unsigned gradients (0..180 deg) with linear interpolation between orientation bins,
    cells of `cell` pixels, blocks of 2 x 2 cells with a stride of one cell, L2-Hys
    normalization (clip at 0.2). A 40 x 20 character gives 7 x 3 blocks x 36 = 756 values.
    """
    g = gray.astype(np.float32)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    ch, cw = cell
    ny, nx = g.shape[0] // ch, g.shape[1] // cw
    mag, ang = mag[: ny * ch, : nx * cw], ang[: ny * ch, : nx * cw]
    bin_w = 180.0 / orientations
    pos = ang / bin_w - 0.5
    lo = np.floor(pos).astype(int) % orientations
    hi = (lo + 1) % orientations
    w_hi = pos - np.floor(pos)
    hist = np.zeros((ny, nx, orientations), np.float32)
    cy = np.arange(ny * ch)[:, None] // ch
    cx = np.arange(nx * cw)[None, :] // cw
    cy, cx = np.broadcast_to(cy, mag.shape), np.broadcast_to(cx, mag.shape)
    np.add.at(hist, (cy, cx, lo), mag * (1 - w_hi))
    np.add.at(hist, (cy, cx, hi), mag * w_hi)

    blocks = []
    for by in range(ny - 1):
        for bx in range(nx - 1):
            v = hist[by:by + 2, bx:bx + 2].ravel()
            v = v / np.sqrt((v ** 2).sum() + eps ** 2)
            v = np.minimum(v, 0.2)
            blocks.append(v / np.sqrt((v ** 2).sum() + eps ** 2))
    return np.concatenate(blocks)


class HOGExtractor:
    def __init__(self, char_size=(40, 20), cell=(5, 5), orientations=9):
        self.char_size = tuple(char_size)
        self.cell = tuple(cell)
        self.orientations = int(orientations)

    def __call__(self, chars: list[np.ndarray]) -> np.ndarray:
        return np.stack([hog(c, self.cell, self.orientations) for c in chars]).astype(np.float32)

    @property
    def _args(self):
        return (self.cell, self.orientations)


def make_classifier(C: float = 10.0, gamma="scale", pca_variance: float | None = 0.95,
                    linear: bool = False, seed: int = 42) -> Pipeline:
    steps = [("scale", StandardScaler())]
    if pca_variance:
        steps.append(("pca", PCA(n_components=pca_variance, random_state=seed)))
    if linear:
        steps.append(("svm", LinearSVC(C=C, dual="auto", random_state=seed)))
    else:
        steps.append(("svm", SVC(C=C, gamma=gamma, kernel="rbf", decision_function_shape="ovr", random_state=seed)))
    return Pipeline(steps)


def margins(clf: Pipeline, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predicted labels and top-1 minus top-2 decision score per sample."""
    scores = clf.decision_function(X)
    classes = clf.classes_
    if scores.ndim == 1:  # binary case
        pred = np.where(scores > 0, classes[1], classes[0])
        return pred, np.abs(scores)
    top2 = np.sort(scores, axis=1)[:, -2:]
    return classes[scores.argmax(axis=1)], top2[:, 1] - top2[:, 0]


@dataclass
class PlateResult:
    text: str
    char_margins: list[float]
    fallback: bool
    ms: float = 0.0

    @property
    def confidence(self) -> float:
        return float(min(self.char_margins)) if self.char_margins else 0.0


@dataclass
class HOGSVMRecognizer:
    extractor: HOGExtractor
    classifiers: dict[str, Pipeline] = field(default_factory=dict)
    segmentation: str = "template"

    @classmethod
    def from_config(cls, cfg: dict) -> "HOGSVMRecognizer":
        s = cfg["svm"]
        return cls(HOGExtractor(tuple(s["char_size"]), tuple(s["hog_cell"]), s["hog_orientations"]),
                   segmentation=s.get("segmentation", "template"))

    def features(self, crop_rgb: np.ndarray):
        seg = segment(crop_rgb, PLATE_LEN, self.segmentation)
        chars = char_images(crop_rgb, seg, self.extractor.char_size)
        return self.extractor(chars), seg

    def predict(self, crop_rgb: np.ndarray) -> PlateResult:
        t0 = time.perf_counter()
        X, seg = self.features(crop_rgb)
        chars, margs = [], []
        for pos in range(PLATE_LEN):
            pred, m = margins(self.classifiers[slot_group(pos)], X[pos:pos + 1])
            chars.append(str(pred[0]))
            margs.append(float(m[0]))
        return PlateResult("".join(chars), margs, seg.fallback, (time.perf_counter() - t0) * 1000)

    def predict_many(self, crops) -> list[PlateResult]:
        """Batched version: one decision_function call per classifier."""
        feats, segs = zip(*(self.features(c) for c in crops)) if len(crops) else ((), ())
        if not feats:
            return []
        X = np.stack(feats)  # N, 7, D
        texts = [[""] * PLATE_LEN for _ in feats]
        margs = np.zeros((len(feats), PLATE_LEN))
        for group in GROUPS:
            positions = [p for p in range(PLATE_LEN) if slot_group(p) == group]
            Xg = X[:, positions].reshape(-1, X.shape[-1])
            pred, m = margins(self.classifiers[group], Xg)
            pred = pred.reshape(len(feats), len(positions))
            m = m.reshape(len(feats), len(positions))
            for j, p in enumerate(positions):
                for i in range(len(feats)):
                    texts[i][p] = str(pred[i, j])
                margs[:, p] = m[:, j]
        return [PlateResult("".join(t), margs[i].tolist(), segs[i].fallback) for i, t in enumerate(texts)]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"char_size": self.extractor.char_size, "args": self.extractor._args,
                     "classifiers": self.classifiers, "segmentation": self.segmentation}, path, compress=3)

    @classmethod
    def load(cls, path: str | Path) -> "HOGSVMRecognizer":
        d = joblib.load(path)
        # models saved before 2026-12-15 were trained with the projection segmenter
        return cls(HOGExtractor(d["char_size"], *d["args"]), d["classifiers"], d.get("segmentation", "projection"))
