"""Plate detector: targets, decoding, and the answer "no plate"."""
import numpy as np
import pandas as pd
import torch

from src.eval.detection import paint_over
from src.eval.real_plates import summarize
from src.models.detector import STRIDE, UNIT, PlateDetector, detect, iou
from src.train.train_detector import SIZE, DetectionData, box_to_quad, loss_fn, paste, targets

QUAD = np.array([[100, 200], [220, 210], [218, 240], [99, 229]], np.float32)


class Oracle(torch.nn.Module):
    """Stands in for a trained network: answers with the training targets of known plates."""

    def __init__(self, quads):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        n = len(quads)
        heat, _, quad, _ = targets(np.array(quads, np.float32).reshape(n, 4, 2), np.ones(n, bool), np.ones(n, bool))
        self.heat = torch.logit(torch.tensor(heat)[None] * 0.98 + 0.01)
        self.quad = torch.tensor(quad)[None]

    def forward(self, x):
        assert x.shape[-2:] == (SIZE, SIZE)
        return self.heat, self.quad


def test_the_targets_lead_back_to_the_plates():
    other = QUAD + np.array([200, 150], np.float32)
    found = detect(Oracle([QUAD, other]), np.zeros((SIZE, SIZE, 3), np.uint8), 0.5, sides=(SIZE,), zoom=False)
    assert len(found) == 2
    for q in (QUAD, other):
        assert min(np.abs(d.corners - q).max() for d in found) < 0.01


def test_a_plate_seen_at_two_scales_is_one_plate():
    found = detect(Oracle([QUAD]), np.zeros((SIZE, SIZE, 3), np.uint8), 0.5, sides=(SIZE, SIZE), zoom=False)
    assert len(found) == 1


def test_no_plate_is_an_answer():
    img = np.zeros((SIZE, SIZE, 3), np.uint8)
    assert detect(Oracle([]), img, 0.3, sides=(SIZE,)) == []
    assert detect(PlateDetector(), np.zeros((90, 300, 3), np.uint8), 0.5, sides=(256, 128)) == []   # untrained: no plate


def test_tiny_and_unusable_plates_are_neither_right_nor_wrong():
    tiny = np.array([[50, 50], [58, 50], [58, 53], [50, 53]], np.float32)
    heat, weight, _, kind = targets(np.stack([tiny, QUAD]), np.ones(2, bool), np.array([True, False]))
    assert heat.max() == 0 and kind.max() == 0
    assert weight[0, 51 // STRIDE, 54 // STRIDE] == 0 and weight[0, 220 // STRIDE, 160 // STRIDE] == 0
    assert weight[0, 0, 0] == 1


def test_a_box_teaches_the_reach_of_the_corners_only():
    box = np.array([QUAD[:, 0].min(), QUAD[:, 1].min(), QUAD[:, 0].max(), QUAD[:, 1].max()])
    t = [torch.from_numpy(np.asarray(v))[None] for v in
         targets(box_to_quad(box)[None], np.zeros(1, bool), np.ones(1, bool))]
    tilted = targets(QUAD[None], np.ones(1, bool), np.ones(1, bool))[2]
    _, loss = loss_fn(torch.zeros(1, 1, 64, 64), torch.from_numpy(tilted)[None], *t)
    assert loss < 1e-5                                       # a tilted plate that fits the box is not punished
    _, loss = loss_fn(torch.zeros(1, 1, 64, 64), torch.from_numpy(tilted)[None] + 10 / UNIT, *t)
    assert loss > 0.05


def test_pasted_plate_covers_the_old_one_and_reports_its_corners():
    rng = np.random.default_rng(0)
    img = np.full((300, 400, 3), 200, np.uint8)
    q = paste(img, np.full((80, 380, 3), 30, np.uint8), np.array([150, 120, 250, 145], np.float32), rng)
    c = q.mean(0).astype(int)
    assert img[c[1], c[0]].max() < 60 and img[5, 5, 0] == 200
    assert iou((*q.min(0), *q.max(0)), (150, 120, 250, 145)) > 0.4


def test_the_cut_keeps_plate_and_corners_together():
    img = np.zeros((600, 900, 3), np.uint8)
    img[300:340, 400:560] = 255
    quad = box_to_quad(np.array([400, 300, 560, 340]))[None]
    seen = 0
    for i in range(20):
        out, q, _, _ = DetectionData.cut(img, quad, np.ones(1, bool), np.ones(1, bool), np.random.default_rng(i))
        c = q[0].mean(0)
        if (c > 5).all() and (c < SIZE - 5).all():
            seen += 1
            assert out.shape == (SIZE, SIZE, 3) and out[int(c[1]), int(c[0])].min() > 200
    assert seen > 10


def test_painting_over_removes_the_plate():
    img = np.full((200, 300, 3), 90, np.uint8)
    img[80:100, 100:180] = 255
    assert paint_over(img, np.array([[100, 80, 180, 100]])).max() == 90


def test_summary_counts_a_wrong_gap_as_a_wrong_plate():
    df = pd.DataFrame({"source": ["a", "a", "b"], "text": ["B-AB123", "M-X1", "K-A9"], "read": ["BA-B123", "M-X1", ""],
                       "found": [True, True, False]})
    res = summarize(df)
    assert res["a"]["plate_accuracy"] == 0.5 and res["a"]["right_except_gap"] == 1
    assert res["all"]["n"] == 3 and res["all"]["found"] == 2 and res["b"]["plate_accuracy"] == 0
