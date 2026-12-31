"""Synthetic plates: labels, geometry, reproducibility, and the training code can use them."""
import numpy as np
import pandas as pd
import pytest

from src.countries import DE, PROFILES, US
from src.data.dataset import PlateDataset, collate_plates, load_image
from src.data.plate_generator import default_fonts, generate, make_one
from src.data.warp import corners_from_row, crop_for_reading
from src.utils.config import load_config
from src.utils.fonts import DEFAULT_FONT


@pytest.mark.parametrize("code", ["de", "vn", "us", "cn"])
def test_generated_set_is_consistent(code, tmp_path):
    if code == "cn" and not DEFAULT_FONT.exists():
        pytest.skip("CJK font not downloaded")
    p = PROFILES[code]
    counts = generate(code, 24, tmp_path / "a", seed=1, val_share=0.3)
    assert sum(counts.values()) == 24 and min(counts.values()) > 0
    a = {s: pd.read_csv(tmp_path / "a" / f"{s}.csv", keep_default_na=False, dtype={"region": str, "text": str})
         for s in counts}
    df = pd.concat(a.values())
    assert set(df["subset"]) == {"synthetic"} and set(df["country"]) == {code}
    for r in df.to_dict("records"):
        key = f"{r['region']}:{r['text']}" if code == "us" else r["text"]
        assert p.valid(key) and p.region(key) == r["region"]
        img = load_image(tmp_path / "a" / r["path"])
        quad = corners_from_row(r)
        assert (quad >= 0).all() and (quad <= [img.shape[1], img.shape[0]]).all()
        assert crop_for_reading(img, quad, (48, 160), p).std() > 3            # something is printed there
    keys = [set(d["region"] + d["text"]) for d in a.values()]
    assert not keys[0] & keys[1]                                              # split by plate, not by photo
    make_one(5, code, tmp_path / "b", default_fonts(p), 1, 0.3)           # same seed, any worker: same image
    name = "images/0000/0000005.jpg"
    assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    with pytest.raises(SystemExit, match="already has images"):
        generate(code, 1, tmp_path / "a")


def test_font_without_a_character_is_refused():
    from src.data.plate_generator import _glyph

    font = default_fonts(US)[0]
    assert _glyph(font, "1", 20, 40).shape[1] <= 20 == _glyph(font, "M", 20, 40).shape[1]
    assert _glyph(font, "Ü", 20, 40).max() == 255 and _glyph(font, "Đ", 20, 40).max() == 255
    with pytest.raises(ValueError, match="no character"):
        _glyph(font, "皖", 20, 40)


def test_german_recognizer_trains_and_loads(tmp_path):
    """Generator -> dataset -> CTC loss -> checkpoint -> reader, all with the German characters."""
    import torch

    from src.models.crnn import build_recognizer
    from src.pipeline import load_recognizer, plate_lengths
    from src.train.common import save_checkpoint
    from src.train.train_crnn import compute_loss, evaluate

    generate("de", 8, tmp_path, seed=3, val_share=0.0)
    cfg = load_config("config.yaml", ["country=de"])
    cfg["paths"].update({"ccpd_root": str(tmp_path), "splits_dir": str(tmp_path), "cache_dir": str(tmp_path)})
    ds = PlateDataset(cfg, "train", train=True)
    batch = collate_plates([ds[i] for i in range(8)])
    torch.manual_seed(0)
    model = build_recognizer(cfg)
    opt, losses = torch.optim.Adam(model.parameters(), 1e-3), []
    ctc, ce = torch.nn.CTCLoss(zero_infinity=True), torch.nn.NLLLoss()
    for _ in range(4):
        loss, lp = compute_loss(model, *batch[:3], "ctc", ctc, ce)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert lp.shape[-1] == DE.num_classes and np.isfinite(losses).all() and losses[-1] < losses[0]
    assert 0 <= evaluate(model, [batch], torch.device("cpu"), "ctc", profile=DE)["plate_acc"] <= 1
    save_checkpoint(tmp_path / "crnn.pt", model, cfg)
    assert load_recognizer(tmp_path / "crnn.pt", profile=DE)[1] == "ctc"
    assert plate_lengths(tmp_path / "crnn.pt", DE) is None
    with pytest.raises(ValueError, match="reads German plates"):
        load_recognizer(tmp_path / "crnn.pt")


def test_release_metrics_refuse_synthetic_images(tmp_path, monkeypatch):
    from src.eval import release

    pd.DataFrame([{"path": "a.jpg", "subset": "synthetic", "text": "B-AB123"}]).to_csv(tmp_path / "x.csv", index=False)
    monkeypatch.setattr(release, "SPLITS", tmp_path)
    with pytest.raises(SystemExit, match="synthetic"):
        release.run(tmp_path, "x", tta=False)
