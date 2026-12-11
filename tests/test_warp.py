import cv2
import numpy as np
import pytest

from src.data.warp import (
    bbox_from_corners, box_iou, denormalize_corners, normalize_corners, order_corners, padded_warp, warp_plate,
)

CORNERS = np.array([[100, 200], [300, 210], [305, 270], [95, 262]], dtype=np.float32)


def _image_with_plate():
    img = np.zeros((400, 500, 3), dtype=np.uint8)
    cv2.fillPoly(img, [CORNERS.astype(np.int32)], (255, 0, 0))
    return img


def test_warp_shape_and_content():
    crop = warp_plate(_image_with_plate(), CORNERS, (48, 160))
    assert crop.shape == (48, 160, 3)
    # inside of the plate is blue almost everywhere
    assert (crop[4:-4, 4:-4, 0] > 200).mean() > 0.95


def test_warp_maps_corners_to_crop_corners():
    img = np.zeros((400, 500), dtype=np.uint8)
    for x, y in CORNERS.astype(int):
        cv2.circle(img, (int(x), int(y)), 3, 255, -1)
    crop = warp_plate(img, CORNERS, (48, 160))
    for cy, cx in [(0, 0), (0, 159), (47, 159), (47, 0)]:
        assert crop[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2].max() > 0


def test_order_corners_any_permutation():
    rng = np.random.default_rng(0)
    for _ in range(5):
        shuffled = CORNERS[rng.permutation(4)]
        np.testing.assert_array_equal(order_corners(shuffled), CORNERS)


def test_order_corners_box_points():
    rect = ((200.0, 150.0), (120.0, 40.0), 10.0)
    ordered = order_corners(cv2.boxPoints(rect))
    tl, tr, br, bl = ordered
    assert tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1]


def test_padded_warp_inner_corners():
    crop, inner = padded_warp(_image_with_plate(), CORNERS, (64, 208), margin=0.15)
    assert crop.shape == (64, 208, 3)
    assert inner.shape == (4, 2)
    assert (inner[:, 0] > 0).all() and (inner[:, 0] < 207).all()
    # re-warping the inner quad gives a mostly blue plate again
    again = warp_plate(crop, inner, (48, 160))
    assert (again[4:-4, 4:-4, 0] > 200).mean() > 0.9


def test_iou_and_bbox():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert box_iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    assert bbox_from_corners(CORNERS) == (95, 200, 305, 270)


def test_normalize_roundtrip():
    v = normalize_corners(CORNERS, 500, 400)
    assert v.shape == (8,) and v.max() <= 1.0
    np.testing.assert_allclose(denormalize_corners(v, 500, 400), CORNERS, atol=1e-4)
