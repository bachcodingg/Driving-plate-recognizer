"""Plate detector: finds any number of plates, or none, and the four corners of each.

LocNet always answers with one quadrilateral, even for a photo without a plate, and has only seen Chinese
plates. This network gives every cell of an 8-pixel grid a score "a plate has its centre here" and, for that
cell, the offsets to the four corners. No cell above the threshold means no plate.

Written from scratch, no pretrained weights, like the other models here.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STRIDE = 8
SIDES = (768,)
UNIT = 32.0          # corner offsets are predicted in units of 32 pixels


def conv(cin: int, cout: int, k: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.a = conv(c, c)
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)))


class PlateDetector(nn.Module):
    def __init__(self, channels=(24, 48, 96, 160, 224), depth=(1, 2, 3, 2)):
        super().__init__()
        c1, c2, c3, c4, c5 = channels
        self.stem = conv(3, c1, stride=2)
        def stage(a, b, n):
            return nn.Sequential(conv(a, b, stride=2), *[Block(b) for _ in range(n)])
        self.s4, self.s8 = stage(c1, c2, depth[0]), stage(c2, c3, depth[1])
        self.s16, self.s32 = stage(c3, c4, depth[2]), stage(c4, c5, depth[3])
        self.l16, self.l8, self.up5, self.up4 = conv(c4, 96, 1), conv(c3, 96, 1), conv(c5, 96, 1), conv(96, 96)
        self.fuse = nn.Sequential(conv(96, 96), conv(96, 96))
        self.heat = nn.Sequential(conv(96, 64), nn.Conv2d(64, 1, 1))
        self.quad = nn.Sequential(conv(96, 96), nn.Conv2d(96, 8, 1))
        nn.init.constant_(self.heat[-1].bias, -4.6)          # start with "no plate" everywhere

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, 1, H/8, W/8) logits and (N, 8, H/8, W/8) corner offsets from the cell centre, in UNITs."""
        x8 = self.s8(self.s4(self.stem(x)))
        x16 = self.s16(x8)
        x32 = self.s32(x16)
        y = self.up4(F.interpolate(self.up5(x32), scale_factor=2.0, mode="nearest") + self.l16(x16))
        y = self.fuse(F.interpolate(y, scale_factor=2.0, mode="nearest") + self.l8(x8))
        return self.heat(y), self.quad(y)


@dataclass
class Detection:
    score: float
    corners: np.ndarray      # (4, 2): TL, TR, BR, BL in pixels of the image given to detect()

    @property
    def box(self) -> tuple[float, float, float, float]:
        (x1, y1), (x2, y2) = self.corners.min(0), self.corners.max(0)
        return float(x1), float(y1), float(x2), float(y2)


def to_input(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


@torch.no_grad()
def _run(model: PlateDetector, img: np.ndarray, side: int, min_score: float) -> list[Detection]:
    h, w = img.shape[:2]
    s = side / max(h, w)
    small = cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s))),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    sh, sw = small.shape[:2]
    canvas = np.full((-(-sh // 32) * 32, -(-sw // 32) * 32, 3), 114, np.uint8)
    canvas[:sh, :sw] = small
    x = to_input(canvas)[None]
    # the ONNX version is a plain function, see OnnxNets.run_detector
    heat, quad = model(x.to(next(model.parameters()).device)) if isinstance(model, nn.Module) else model(x)
    heat = heat.float().sigmoid()
    peak = (heat == F.max_pool2d(heat, 3, 1, 1)) & (heat >= min_score)
    ys, xs = np.nonzero(peak[0, 0].cpu().numpy())
    heat, quad = heat[0, 0].cpu().numpy(), quad[0].float().cpu().numpy()
    out = []
    for y, x in zip(ys, xs):
        c = quad[:, y, x].reshape(4, 2) * UNIT + (np.array([x, y]) + 0.5) * STRIDE
        out.append(Detection(float(heat[y, x]), (c * [w / sw, h / sh]).astype(np.float32)))
    return best_of(out)


def best_of(found: list[Detection]) -> list[Detection]:
    """Without the weaker one of two detections of the same plate."""
    keep: list[Detection] = []
    for d in sorted(found, key=lambda d: -d.score):
        if all(iou(d.box, k.box) < 0.4 for k in keep):
            keep.append(d)
    return keep


def detect(model: PlateDetector, img: np.ndarray, min_score: float = 0.3, sides: tuple[int, ...] = SIDES,
           zoom: bool = True, limit: int = 20) -> list[Detection]:
    """Plates in an RGB image, best first; an empty list if there is none. With `zoom` every plate is looked
    at again in a close-up, which gives more exact corners. The photo is searched once per entry of `sides`, its
    longer side in pixels. A second, smaller one found 1.6 points more plates on 250 validation photos, within
    the noise, but also raised more false alarms."""
    if isinstance(model, nn.Module):
        model.eval()
    found = best_of([d for side in sides for d in _run(model, img, side, min_score)])[:limit]
    return [refine(model, img, d) for d in found] if zoom else found


def refine(model: PlateDetector, img: np.ndarray, d: Detection, plate_px: int = 170) -> Detection:
    x1, y1, x2, y2 = d.box
    size = max(x2 - x1, 1.6 * (y2 - y1), 8.0)
    half = 1.1 * size
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h, w = img.shape[:2]
    a, b = int(max(cx - half, 0)), int(max(cy - half, 0))
    part = img[b:int(min(cy + half, h)), a:int(min(cx + half, w))]
    if min(part.shape[:2]) < 8:
        return d
    side = max(64, round(max(part.shape[:2]) * plate_px / size))
    near = [q for q in _run(model, part, side, 0.1)
            if iou((q.box[0] + a, q.box[1] + b, q.box[2] + a, q.box[3] + b), d.box) > 0.4]
    if not near:
        return d
    best = max(near, key=lambda q: q.score)
    return Detection(d.score, best.corners + np.array([a, b], np.float32))


def load_detector(path, device: str = "cpu") -> PlateDetector:
    model = PlateDetector()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    return model.to(device).eval()
