"""The job runner for Colab: right commands, nothing overwritten, final plates used once."""
import ast
import importlib.util
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from src.countries import DE, VN
from src.models.detector import Detection
from src.train import train_country as tc
from src.utils.config import REPO_ROOT, load_config

spec = importlib.util.spec_from_file_location("colab_job", REPO_ROOT / "scripts" / "colab" / "job.py")
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)


@pytest.fixture
def drive(tmp_path):
    for f in ("models/detector.pt", "models/crnn_de.pt", "private/labels.csv", "private/china_reference.csv",
              "models/release_de/manifest.json"):
        (tmp_path / f).parent.mkdir(exist_ok=True, parents=True)
        (tmp_path / f).write_text("old")
    return tmp_path


def commands(monkeypatch):
    seen = []
    monkeypatch.setattr(job.Job, "sh", lambda self, *c: seen.append([str(x) for x in c]) or 1.0)
    return seen


@pytest.mark.parametrize("name", [j for j in job.JOBS if j != "keep"])
def test_every_command_exists_with_its_options(drive, monkeypatch, name):
    seen = commands(monkeypatch)
    job.main([name, "--drive", str(drive), "--dry-run", "--yes-final"])
    assert seen
    for c in seen:
        if c[0] == "bash":
            assert (REPO_ROOT / c[1]).exists()
            continue
        head = c[:3] if c[1] == "-m" else c[:2]
        text = subprocess.run([*head, "--help"], cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8").stdout
        for option in (x for x in c[len(head):] if x.startswith("--")):
            assert option in text, f"{head} has no {option}"


def test_a_finished_run_is_not_overwritten_and_a_cut_off_one_continues(drive, monkeypatch, capsys):
    seen = commands(monkeypatch)
    monkeypatch.setattr(job.Job, "sh", lambda self, *c: (_ for _ in ()).throw(SystemExit("disconnected")))
    with pytest.raises(SystemExit, match="disconnected"):
        job.main(["reader-de", "--drive", str(drive)])
    monkeypatch.setattr(job.Job, "sh", lambda self, *c: seen.append(c) or 1.0)
    job.main(["reader-de", "--drive", str(drive)])
    assert "Continuing" in capsys.readouterr().out and seen
    with pytest.raises(SystemExit, match="finished"):
        job.main(["reader-de", "--drive", str(drive)])
    with pytest.raises(SystemExit, match="belongs to"):
        job.main(["detector", "--drive", str(drive), "--name", "reader-de"])


def test_a_lost_connection_after_training_does_not_train_again(drive, monkeypatch):
    seen = []

    def sh(self, *c):
        seen.append(c)
        if "src.eval.real_plates" in c and len(seen) < 6:
            raise SystemExit("disconnected")
    monkeypatch.setattr(job.Job, "sh", sh)
    with pytest.raises(SystemExit, match="disconnected"):
        job.main(["finetune-de", "--drive", str(drive)])
    with pytest.raises(SystemExit, match="started with 4000 steps"):
        job.main(["finetune-de", "--drive", str(drive), "--steps", "9"])
    job.main(["finetune-de", "--drive", str(drive)])
    assert sum("src.train.train_country" in c for c in seen) == 1
    assert sum("src.eval.real_plates" in c for c in seen) == 2


def test_keep_needs_a_finished_run_and_saves_the_old_model(drive, monkeypatch):
    commands(monkeypatch)
    with pytest.raises(SystemExit):
        job.main(["keep", "--drive", str(drive), "--of", "v2"])
    job.main(["finetune-de", "--drive", str(drive), "--name", "v2"])
    (drive / "runs/v2/crnn.pt").write_text("new")
    job.main(["keep", "--drive", str(drive), "--of", "v2"])
    assert (drive / "models/crnn_de.pt").read_text() == "new"
    assert (drive / "models/crnn_de_before_v2.pt").read_text() == "old"


def test_final_plates_are_used_once(drive, monkeypatch):
    seen = commands(monkeypatch)
    with pytest.raises(SystemExit, match="only once"):
        job.main(["final-de", "--drive", str(drive)])
    assert not seen
    job.main(["final-de", "--drive", str(drive), "--yes-final"])
    with pytest.raises(SystemExit, match="already used"):
        job.main(["final-de", "--drive", str(drive), "--yes-final", "--name", "again"])


def test_missing_files_are_named(tmp_path):
    with pytest.raises(SystemExit, match="crnn_de.pt"):
        job.main(["measure-de", "--drive", str(tmp_path), "--dry-run"])


def test_the_notebook_is_valid_and_offers_every_job():
    nb = json.loads((REPO_ROOT / "notebooks/colab_training.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        ast.parse(c)
    choice = next(line for line in code[0].splitlines() if line.startswith("JOB"))
    assert json.loads(choice.partition("#@param ")[2]) == list(job.JOBS)


# ------------------------------------------------------------------ real plates in training
class _Finder:
    def __call__(self, model, img, score):
        return [Detection(0.9, np.array([[20, 20], [220, 20], [220, 64], [20, 64]], np.float32))]


def _labels(path, rows):
    pd.DataFrame(rows, columns=["source", "group", "path", "x1", "y1", "x2", "y2", "text"]).to_csv(path, index=False)
    return path


def test_real_plates_are_mixed_in(tmp_path, monkeypatch):
    import src.eval.real_plates as rp
    import src.models.detector as det
    monkeypatch.setattr(rp, "detect", _Finder())
    monkeypatch.setattr(det, "load_detector", lambda p: None)
    import cv2
    cv2.imwrite(str(tmp_path / "a.png"), np.full((90, 260, 3), 200, np.uint8))
    box = (20, 20, 220, 64)
    real = tc.read_real(_labels(tmp_path / "l.csv", [("x", "train", "a.png", *box, "B-AB123"),
                                                     ("x", "dev", "a.png", *box, "M-X1")]), None, DE, tmp_path)
    assert [r[2] for r in real] == ["B-AB123"]
    cfg = load_config(REPO_ROOT / "config.yaml", ["country=de"])
    data = tc.Mixed(tc.SyntheticPlates(cfg, DE, 60, 1), real, 0.5)
    items = [data[i] for i in range(60)]
    assert 15 < sum(t == "B-AB123" for *_, t in items) < 45
    assert all(torch.isfinite(x).all() and x.shape == items[0][0].shape for x, *_ in items)


def test_a_car_in_two_groups_is_refused(tmp_path):
    rows = [("x", g, "a.png", 1, 1, 2, 2, "B-AB123") for g in ("train", "test")]
    with pytest.raises(SystemExit, match="another group"):
        tc.read_real(_labels(tmp_path / "l.csv", rows), None, DE, tmp_path)


def test_vietnamese_training_draws_cars_only():
    rng = np.random.default_rng(0)
    from src.data.plate_generator import default_fonts, random_plate
    names = {VN.sample(rng)[1].name for _ in range(200)}
    assert names and not any("motorbike" in n for n in names)
    assert {random_plate(VN, default_fonts(VN), rng)[1].name for _ in range(80)} == {"long", "short"}
    assert VN.valid("29H1-23456")                            # still read as a format, for later
