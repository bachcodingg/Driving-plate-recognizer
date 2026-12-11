import cv2
import numpy as np
import torch

from src.data.charset import NUM_CLASSES
from src.models.crnn import CRNN, MultiHeadRecognizer, count_parameters
from src.models.hsv_localizer import localize_hsv
from src.models.locnet import LocNet, batch_iou, corners_to_boxes


def test_locnet_shapes_and_size():
    m = LocNet().eval()
    y = m(torch.randn(2, 3, 256, 416))
    assert y.shape == (2, 8) and (y >= 0).all() and (y <= 1).all()
    assert 1e6 < count_parameters(m) < 2.5e6


def test_crnn_sequence_length():
    m = CRNN().eval()
    y = m(torch.randn(2, 3, 48, 160))
    assert y.shape == (2, 40, NUM_CLASSES)
    torch.testing.assert_close(y.exp().sum(-1), torch.ones(2, 40))
    assert CRNN(use_lstm=False)(torch.randn(1, 3, 48, 160)).shape == (1, 40, NUM_CLASSES)


def test_multihead_shape():
    assert MultiHeadRecognizer()(torch.randn(2, 3, 48, 160)).shape == (2, 7, NUM_CLASSES)


def test_total_size_under_target():
    mb = sum(count_parameters(m) * 4 for m in (LocNet(), CRNN())) / 2**20
    assert mb < 20


def test_iou_helpers():
    a = torch.tensor([[0.1, 0.1, 0.3, 0.1, 0.3, 0.2, 0.1, 0.2]])
    boxes = corners_to_boxes(a)
    torch.testing.assert_close(boxes, torch.tensor([[0.1, 0.1, 0.3, 0.2]]))
    assert batch_iou(boxes, boxes).item() == 1.0


def test_hsv_localizer_finds_blue_plate():
    img = np.full((400, 600, 3), 90, np.uint8)
    cv2.rectangle(img, (200, 250), (340, 294), (20, 60, 200), -1)   # RGB blue
    corners = localize_hsv(img)
    assert corners is not None
    np.testing.assert_allclose(corners[0], [200, 250], atol=3)
    np.testing.assert_allclose(corners[2], [340, 294], atol=3)
    assert localize_hsv(np.full((100, 100, 3), 90, np.uint8)) is None
