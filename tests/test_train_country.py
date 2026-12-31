"""Synthetic plates drawn while training a recognizer for a new country."""
import numpy as np
import pytest
import torch

from src.countries import DE, PROFILES
from src.models.crnn import build_recognizer
from src.train.train_country import SyntheticPlates, start_from_china
from src.utils.config import REPO_ROOT, load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config(REPO_ROOT / "config.yaml", ["country=de"])


@pytest.mark.parametrize("code", ["de", "vn", "us"])
def test_items_are_valid_plates_and_repeatable(cfg, code):
    a, b = (SyntheticPlates(cfg, PROFILES[code], 6, seed) for seed in (1, 2))
    for i in range(6):
        x, y, text = a[i]
        assert x.shape == (3, *cfg["preprocess"]["crop_size"]) and torch.isfinite(x).all()
        assert PROFILES[code].decode_ids(y.tolist()) == text
        assert torch.equal(x, a[i][0])
    assert any(a[i][2] != b[i][2] for i in range(6))


def test_german_plates_keep_the_gap(cfg):
    ds = SyntheticPlates(cfg, DE, 20, 3)
    texts = [ds.crop(i)[1] for i in range(20)]
    assert all(DE.valid(t) and t.count("-") == 1 for t in texts)


def test_china_gives_everything_but_the_last_layer(cfg, tmp_path):
    china = build_recognizer(load_config(REPO_ROOT / "config.yaml"))
    torch.save({"state_dict": china.state_dict()}, tmp_path / "cn.pt")
    model = build_recognizer(cfg)
    before = model.state_dict()["fc.weight"].clone()
    start_from_china(model, tmp_path / "cn.pt")
    after = model.state_dict()
    assert torch.equal(after["fc.weight"], before)
    same = [k for k in after if not k.startswith("fc.")]
    assert same and all(np.array_equal(after[k], china.state_dict()[k]) for k in same)
