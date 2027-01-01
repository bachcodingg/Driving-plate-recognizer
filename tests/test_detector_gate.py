"""The plate detector at the gate: no plate, several plates, and a release that holds it."""
import json

import numpy as np
import pytest
import torch

import src.engine as eng
from src import manifest
from src.countries import DE
from src.data.warp import crops_for_reading, cuts_for_reading
from src.engine import ReadEngine
from src.gate import OPEN, REVIEW
from src.models.crnn import build_recognizer
from src.models.detector import Detection, PlateDetector, detect, to_input
from src.utils.config import REPO_ROOT, load_config

CONFIG = REPO_ROOT / "config.yaml"
IMG = np.full((480, 640, 3), 90, np.uint8)
KEY = "B-AB123"


def quad(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)


@pytest.fixture
def gate(tmp_path, monkeypatch):
    """A German engine whose detector finds `gate.plates` and whose reader answers B-AB123 with confidence 0.99."""
    e = ReadEngine(CONFIG, tmp_path, country="de")
    e.reader.detector, e.reader.crnn, e.plates, e.cuts = object(), object(), [], []
    monkeypatch.setattr(eng, "detect", lambda m, img, s: [d for d in e.plates if d.score >= s])

    def read(image, corners, crop, decoding, tta, cut=None):
        e.cuts.append((cut.__name__, corners))
        return eng.Reading("crnn", KEY, [0.99] * 7, 0.99 if cut.__name__ == "warp_plate" else 0.5, 1.0)
    monkeypatch.setattr(e, "_read_crnn", read)
    return e


def decide(e, *plates, frames=1):
    e.plates = [Detection(s, q) for s, q in plates]
    return e.read_frames([IMG] * frames, {KEY}, min_confidence=0.9)


def test_one_registered_plate_opens(gate):
    r = decide(gate, (0.9, quad(200, 200, 200, 42)))
    assert (r.decision.action, r.plate) == (OPEN, KEY) and not r.warnings


def test_no_plate_goes_to_review_and_is_never_read(gate):
    for plates in ([], [(0.4, quad(200, 200, 200, 42))]):        # nothing, or only something unlikely
        r = decide(gate, *plates)
        assert (r.decision.action, r.decision.reason, r.plate) == (REVIEW, "No plate found", "")
        assert r.to_dict()["corners"] is None
    assert not gate.cuts


def test_the_nearest_plate_is_read_and_a_far_one_is_ignored(gate):
    r = decide(gate, (0.99, quad(20, 100, 80, 17)), (0.7, quad(300, 300, 200, 42)))
    assert r.decision.action == OPEN and r.best.corners[0, 0] == 300


def test_two_near_plates_need_a_person(gate):
    r = decide(gate, (0.9, quad(20, 200, 180, 38)), (0.9, quad(300, 200, 200, 42)))
    assert (r.decision.action, r.decision.reason) == (REVIEW, "More than one plate in the picture")
    assert r.plate == KEY and "more than one plate in the picture" in r.warnings


def test_a_wide_sign_does_not_hide_the_plate(gate):
    r = decide(gate, (0.9, quad(0, 20, 640, 30)), (0.9, quad(200, 300, 200, 42)))      # 21 times as wide as high
    assert r.decision.action == OPEN and r.best.corners[0, 1] == 300


def test_an_unclear_shape_is_read_both_ways(gate):
    decide(gate, (0.9, quad(200, 200, 200, 42)))
    assert [c for c, _ in gate.cuts] == ["warp_plate"]
    gate.cuts.clear()
    r = decide(gate, (0.9, quad(200, 200, 150, 65)))
    assert [c for c, _ in gate.cuts] == ["warp_plate", "warp_two_rows"] and r.confidence == 0.99


def test_cuts_give_the_crops_used_in_the_measurements():
    img = np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8)
    for q in (quad(50, 50, 208, 44), quad(50, 50, 150, 65), quad(50, 50, 90, 75)):
        a, b = crops_for_reading(img, q, (48, 160), DE), [c(img, q, (48, 160)) for c in cuts_for_reading(q, DE)]
        assert len(a) == len(b) and all((x == y).all() for x, y in zip(a, b))


def test_a_release_with_detector_loads_checked_and_gives_the_same_with_onnx(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_release", REPO_ROOT / "scripts" / "build_release.py")
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)
    torch.manual_seed(0)
    cfg, out = load_config(CONFIG, ["country=de"]), tmp_path / "de"
    torch.save({"config": cfg, "state_dict": build_recognizer(cfg).state_dict()}, tmp_path / "r.pt")
    torch.save({"state_dict": PlateDetector().state_dict()}, tmp_path / "d.pt")
    args = ("de", tmp_path / "r.pt", tmp_path / "d.pt", "0", out, 0.53)
    m = br.build(*args)
    assert {"detector.pt", "detector.onnx", "crnn.onnx"} <= set(m["files"]) and "Preview" in m["notes"]
    with pytest.raises(SystemExit, match="already holds"):
        br.build(*args)
    a, b = (ReadEngine(CONFIG, out, verify=True, backend=k, country="de") for k in ("onnx", "torch"))
    assert a.reader.backend == "onnx" and a.detector_min_score == 0.53 and a.default_threshold() is None
    img = np.random.default_rng(1).integers(0, 255, (300, 500, 3), np.uint8)
    # raw outputs: an untrained network has nearly equal scores everywhere, so the order of its detections is chance
    x = to_input(img[:288, :480])[None]
    with torch.no_grad():
        for p, q in zip(a.reader.detector(x), b.reader.detector(x)):
            assert p.shape == q.shape and (p - q).abs().max() < 1e-3
    assert detect(a.reader.detector, img, 0.005, sides=(256,))
    assert a.read_frames([img]).decision.action == REVIEW
    (out / "detector.onnx").write_bytes(b"swapped")
    with pytest.raises(manifest.ManifestError, match="detector.onnx"):
        ReadEngine(CONFIG, out, verify=True, country="de")


def test_the_chinese_release_has_no_detector():
    files = json.loads((REPO_ROOT / "weights/cn/manifest.json").read_text(encoding="utf-8"))["files"]
    assert "locnet.pt" in files and not any("detector" in f for f in files)
