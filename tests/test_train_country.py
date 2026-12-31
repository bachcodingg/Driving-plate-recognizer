"""Synthetic plates drawn while training a recognizer for a new country."""
import numpy as np
import pytest
import torch

from src.countries import DE, PROFILES
from src.data.warp import crops_for_reading
from src.models.crnn import build_recognizer
from src.train.common import From, Resume
from src.train.train_country import SyntheticPlates, in_holder, start_from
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


def test_holder_shares_lead_back_to_the_plate():
    plate = np.full((80, 380, 3), 255, np.uint8)
    out, (l, t, r, b) = in_holder(plate, np.random.default_rng(1))
    H, W = out.shape[:2]
    inner = out[round(t * H):round(H - b * H), round(l * W):round(W - r * W)]
    assert inner.shape == plate.shape and inner.min() == 255 and out[0, 0].max() < 80


def test_a_plate_from_the_side_is_cut_both_ways():
    img = np.zeros((200, 400, 3), np.uint8)
    def quad(w, h):
        return np.array([[10, 10], [10 + w, 10], [10 + w, 10 + h], [10, 10 + h]], np.float32)
    china = PROFILES["cn"]
    assert len(crops_for_reading(img, quad(220, 100), (48, 160), DE)) == 2
    assert len(crops_for_reading(img, quad(300, 60), (48, 160), DE)) == 1
    assert len(crops_for_reading(img, quad(220, 100), (48, 160), china)) == 1


def test_a_run_continues_only_with_the_same_plan(tmp_path):
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    Resume(tmp_path / "r.pt", {"steps": 5}, model=a).save(3, {"plate_acc": 0.5})
    assert Resume(tmp_path / "r.pt", {"steps": 5}, model=b).load() == (3, {"plate_acc": 0.5})
    assert torch.equal(a.weight, b.weight)
    with pytest.raises(SystemExit):
        Resume(tmp_path / "r.pt", {"steps": 6}, model=b).load()
    assert Resume(tmp_path / "none.pt", {}, model=b).load() == (0, None)
    assert [From(list(range(6)), 4)[i] for i in range(len(From(list(range(6)), 4)))] == [4, 5]


def test_china_gives_everything_but_the_last_layer(cfg, tmp_path):
    china = build_recognizer(load_config(REPO_ROOT / "config.yaml"))
    torch.save({"state_dict": china.state_dict()}, tmp_path / "cn.pt")
    model = build_recognizer(cfg)
    before = model.state_dict()["fc.weight"].clone()
    start_from(model, tmp_path / "cn.pt", "de")
    after = model.state_dict()
    assert torch.equal(after["fc.weight"], before)
    same = [k for k in after if not k.startswith("fc.")]
    assert same and all(np.array_equal(after[k], china.state_dict()[k]) for k in same)
