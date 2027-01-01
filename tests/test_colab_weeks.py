"""The ten weeks on Colab: every week runs, labels keep cars apart, a limit needs enough plates."""
import ast
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest

from src.countries import DE
from src.data import label_queue as lq
from src.eval.gate_threshold import at_limit, choose
from src.utils.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts" / "colab"))
spec = importlib.util.spec_from_file_location("colab_week", REPO_ROOT / "scripts" / "colab" / "week.py")
week = importlib.util.module_from_spec(spec)
spec.loader.exec_module(week)


@pytest.fixture
def drive(tmp_path):
    for f in ("models/detector.pt", "models/crnn_de.pt", "private/labels.csv", "private/china_reference.csv",
              "private/label_queue/answers.csv", "models/release_de/manifest.json"):
        (tmp_path / f).parent.mkdir(exist_ok=True, parents=True)
        (tmp_path / f).write_text("old")
    return tmp_path


def record(monkeypatch):
    seen = []
    monkeypatch.setattr(week.job.Job, "sh", lambda self, *c: seen.append(" ".join(map(str, c))) or 1.0)
    return seen


@pytest.mark.parametrize("number", week.WEEKS)
def test_every_week_runs(drive, monkeypatch, capsys, number):
    seen = record(monkeypatch)
    week.main([str(number), "--drive", str(drive), "--dry-run"])
    assert bool(seen) == bool(week.WEEKS[number][1]) and "Next:" in capsys.readouterr().out


def test_week_12_trains_once_and_the_model_is_used_only_when_asked(drive, monkeypatch):
    seen = []

    def sh(self, *c):
        seen.append(" ".join(map(str, c)))
        if "train_detector" in seen[-1]:
            (self.run_dir / "detector.pt").write_text("new")
        return 1.0
    monkeypatch.setattr(week.job.Job, "sh", sh)
    for _ in range(2):
        week.main(["12", "--drive", str(drive)])
    assert sum("train_detector" in c for c in seen) == 1
    assert any("real_plates" in c and "w12-detector" in c for c in seen)
    assert (drive / "models/detector.pt").read_text() == "old"
    week.main(["12", "--drive", str(drive), "--use-new-model"])
    assert (drive / "models/detector.pt").read_text() == "new"
    with pytest.raises(SystemExit, match="No model"):
        week.main(["14", "--drive", str(drive), "--use-new-model"])


def test_the_final_test_needs_its_own_tick(drive, monkeypatch):
    seen = record(monkeypatch)
    week.main(["14", "--drive", str(drive), "--dry-run"])
    assert not any("gate_threshold final" in c for c in seen)
    with pytest.raises(SystemExit, match="week 14"):
        week.main(["13", "--drive", str(drive), "--yes-final"])
    week.main(["14", "--drive", str(drive), "--yes-final"])
    assert sum("gate_threshold final" in c for c in seen) == 1
    with pytest.raises(SystemExit, match="already used"):
        week.main(["14", "--drive", str(drive), "--yes-final"])


def test_the_notebook_fits():
    nb = json.loads((REPO_ROOT / "notebooks/colab_weeks_9_to_18.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        ast.parse(c)
    choice = next(x for x in code[0].splitlines() if x.startswith("WEEK"))
    assert json.loads(choice.partition("#@param ")[2].partition("]")[0] + "]") == list(week.WEEKS)


# ------------------------------------------------------------------ labels
def queue(tmp_path, old, new):
    folder = tmp_path / "label_queue"
    folder.mkdir()
    df = pd.DataFrame([("openimages", g, p, 1, 1, 9, 9, t) for g, p, t in old], columns=lq.COLUMNS)
    df.to_csv(folder / "labels_before.csv", index=False)
    rows = [{"id": f"old_{i:04d}", **r} for i, r in enumerate(df.rename(columns={"text": "known"}).to_dict("records"))]
    rows += [{"id": f"new_{i:04d}", "source": "openimages", "path": p, "x1": 1, "y1": 1, "x2": 9, "y2": 9, "known": ""}
             for i, p in enumerate(new)]
    pd.DataFrame(rows).to_csv(folder / "queue.csv", index=False)
    return tmp_path


def test_answers_become_labels_and_cars_stay_in_one_group(tmp_path):
    p = queue(tmp_path, [("test", "a/test/1.jpg", "B-AB123"), ("dev", "a/train/2.jpg", "M-X1")],
              ["a/train/3.jpg", "a/test/4.jpg", "a/validation/5.jpg", "a/train/6.jpg", "a/train/7.jpg", "a/test/8.jpg"])
    for k, v in {"old_0000": "B-AB124", "new_0000": "K-CD5", "new_0001": "K-CD5", "new_0002": "B-AB124",
                 "new_0003": "HH-Z9", "new_0004": lq.NOT_GERMAN}.items():
        lq.answer(p, k, v)
    first = lq.apply(p)
    assert (first["corrected"], first["new"], first["still open"]) == (1, 2, 2)
    df = pd.read_csv(p / "labels.csv")
    assert df.groupby("text").group.nunique().max() == 1
    got = {r.path: (r.group, r.text) for r in df.itertuples()}
    assert got["a/test/1.jpg"] == ("test", "B-AB124") and got["a/train/6.jpg"] == ("train", "HH-Z9")
    assert got["a/test/4.jpg"][0] in ("dev", "final") and "a/train/3.jpg" not in got     # same car: only for measuring
    assert "a/validation/5.jpg" not in got                                               # a car of the old test
    assert lq.apply(p) == first                                                          # repeating changes nothing
    lq.answer(p, "old_0000", lq.UNREADABLE)                                              # the last answer counts
    assert lq.apply(p)["removed"] == 1


def test_sorting_comes_before_typing(tmp_path):
    p = queue(tmp_path, [("dev", "a/train/2.jpg", "M-X1")], [f"a/test/{i}.jpg" for i in range(3)])
    q, a = lq.read_queue(p), lq.read_answers(p)
    assert len(lq.to_sort(q, a)) == 3
    for i, v in enumerate((lq.GERMAN, lq.NOT_GERMAN, lq.GERMAN)):
        lq.answer(p, f"new_{i:04d}", v)
    a = lq.read_answers(p)
    assert lq.to_sort(q, a).empty and lq.to_type(q, a).id.tolist() == ["old_0000", "new_0000", "new_0002"]
    assert lq.apply(p)["still open"] == 3 and lq.apply(p)["new"] == 0


def test_the_form_works(tmp_path):
    pytest.importorskip("ipywidgets")
    p = queue(tmp_path, [("dev", "a/train/2.jpg", "M-X1")], ["a/test/1.jpg", "a/test/2.jpg"])
    (p / "label_queue/images").mkdir()
    for i in lq.read_queue(p).id:
        lq.save(p / f"label_queue/images/{i}.jpg", np.zeros((50, 90, 3), np.uint8))
    import IPython.display as ipd
    shown = []
    ipd.display, keep = shown.append, ipd.display
    try:
        lq.show(p)
    finally:
        ipd.display = keep
    screen = shown[0]
    _, grid, go = screen.children
    grid.children[0].children[1].value = True
    go.click()
    _, image, message, row = screen.children
    text, save, _, unreadable, back = row.children
    assert text.value == "M-X1" and len(image.value) > 100
    save.click()
    text.value = "BAB123"
    save.click()
    assert "gap" in message.value and lq.read_answers(p)["new_0000"] == lq.GERMAN
    text.value = "B-AB 123"
    save.click()
    assert lq.read_answers(p) == {"new_0000": "B-AB123", "new_0001": lq.NOT_GERMAN, "old_0000": "M-X1"}
    assert "All done" in message.value
    back.click()
    assert lq.read_answers(p)["new_0000"] == lq.GERMAN


def test_an_unclear_plate_is_not_saved():
    assert lq.check_text("b ab 123", DE) == "B-AB123"
    with pytest.raises(ValueError, match="gap"):
        lq.check_text("BAB123", DE)


def test_blue_band():
    plate = np.full((48, 160, 3), 230, np.uint8)
    assert lq.blue_band(plate) == 0
    plate[:, :16] = (20, 60, 170)
    assert lq.blue_band(plate) == 1 and lq.whiteness(plate) == 1
    assert lq.whiteness(np.full((48, 160, 3), (230, 190, 20), np.uint8)) < 0.2       # Dutch and British rear plates


# ------------------------------------------------------------------ limit
def reads(n, wrong=(), conf=None):
    return pd.DataFrame({"path": range(n), "labelled": True, "conf": np.linspace(1, 0.5, n) if conf is None else conf,
                         "right": [i not in wrong for i in range(n)], "automatic": True})


def test_a_limit_needs_381_right_decisions():
    assert choose(reads(380))["threshold"] is None and choose(reads(381))["threshold"] == 0.5
    d = reads(1000, wrong=range(600, 1000))
    r = choose(d)
    assert r["decided"] >= 600 and r["right"] / r["decided"] >= 0.995
    assert at_limit(d, r["threshold"])["passed"] and not at_limit(d, 0.5)["passed"]


def test_equal_confidences_pass_or_fail_together():
    assert choose(reads(800, wrong=range(500, 800), conf=[0.9] * 800))["threshold"] is None


def test_another_plate_or_a_review_does_not_count():
    d = reads(400)
    d.loc[:30, "labelled"] = False
    assert choose(d)["threshold"] is None
