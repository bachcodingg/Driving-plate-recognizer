import numpy as np
import torch

from src.data import augment
from src.data.dataset import LocDataset, PlateDataset, build_crop_cache, collate_plates


def test_loc_dataset_shapes(synth_cfg):
    ds = LocDataset(synth_cfg, "train", train=True)
    x, y = ds[0]
    assert x.shape == (3, 256, 416)
    assert y.shape == (8,) and float(y.min()) >= 0 and float(y.max()) <= 1


def test_plate_dataset_and_collate(synth_cfg):
    ds = PlateDataset(synth_cfg, "val", train=False)
    x, y, text = ds[0]
    assert x.shape == (3, 48, 160)
    assert len(y) == 7 and len(text) == 7
    xs, ys, lengths, texts = collate_plates([ds[0], ds[1]])
    assert xs.shape == (2, 3, 48, 160) and ys.shape == (14,) and lengths.tolist() == [7, 7]


def test_crop_cache_matches_shapes(synth_cfg):
    build_crop_cache(synth_cfg, "val")
    ds = PlateDataset(synth_cfg, "val", train=True)
    assert ds.cache is not None
    x, _, _ = ds[0]
    assert x.shape == (3, 48, 160) and torch.isfinite(x).all()


def test_augment_is_deterministic_and_keeps_shape():
    img = np.full((100, 200, 3), 128, np.uint8)
    corners = np.array([[50, 40], [150, 40], [150, 70], [50, 70]], np.float32)
    cfg = {"brightness": 0.4, "contrast": 0.4, "gamma_range": [0.5, 1.6], "blur_prob": 1.0,
           "max_rotation_deg": 15, "perspective_jitter": 0.06, "corner_jitter_px": 4}
    a = augment.geometric_full(img, corners, cfg, np.random.default_rng(1))
    b = augment.geometric_full(img, corners, cfg, np.random.default_rng(1))
    np.testing.assert_array_equal(a[1], b[1])
    assert a[0].shape == img.shape
    assert augment.photometric(img, cfg, np.random.default_rng(2)).shape == img.shape
    assert augment.jitter_quad(corners, cfg, np.random.default_rng(3)).shape == (4, 2)


def test_loc_train_path_matches_eval_targets_without_augmentation(synth_cfg):
    """The half-size training decode must give the same corner targets as the full-size path."""
    import copy
    cfg = copy.deepcopy(synth_cfg)
    cfg["augment"].update(brightness=0.0, contrast=0.0, gamma_range=[1.0, 1.0], blur_prob=0.0,
                          max_rotation_deg=0, perspective_jitter=0.0)
    train, full = LocDataset(cfg, "train", train=True), LocDataset(cfg, "train", train=False)
    assert train.train
    for i in range(3):
        (xt, yt), (xf, yf) = train[i], full[i]
        np.testing.assert_allclose(yt.numpy(), yf.numpy(), atol=2e-3)
        # small synthetic images with sharp edges; on a 720 x 1160 photo the gap is ~0.6 / 255
        assert float((xt - xf).abs().mean()) < 0.25
