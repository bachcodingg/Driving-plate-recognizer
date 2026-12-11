import numpy as np
import pytest

from src.eval.metrics import (
    accuracy_without_province, alnum_confusion, apply_threshold, char_accuracy, choose_threshold, coverage_curve,
    edit_distance, latency_summary, localization_metrics, plate_correct, recognition_metrics, top_confusions,
)
from src.eval.stats import bootstrap_ci, mcnemar, paired_bootstrap_diff


def test_edit_distance():
    assert edit_distance("沪B12345", "沪B12345") == 0
    assert edit_distance("沪B12345", "沪B1234") == 1
    assert edit_distance("沪B12345", "沪8I2345") == 2
    assert edit_distance("", "abc") == 3


def test_recognition_metrics():
    gts = ["沪B12345", "皖A00000", "京C99999"]
    preds = ["沪B12345", "苏A00000", "京C9999"]
    assert plate_correct(preds, gts).tolist() == [True, False, False]
    assert accuracy_without_province(preds, gts) == pytest.approx(2 / 3)
    assert char_accuracy(preds, gts) == pytest.approx(1 - (0 + 1 / 7 + 1 / 7) / 3)
    m = recognition_metrics(preds, gts)
    assert m["plate_acc"] == pytest.approx(1 / 3) and m["pos1_acc"] == pytest.approx(2 / 3)
    assert m["pos7_acc"] == pytest.approx(2 / 3)
    assert 0 <= m["macro_f1"] <= 1


def test_confusions():
    gts = ["沪B00000", "沪B00000"]
    preds = ["沪BD0000", "沪BD0000"]
    assert top_confusions(preds, gts, 1) == [("0", "D", 2)]
    cm, labels = alnum_confusion(preds, gts)
    assert cm[labels.index("0"), labels.index("D")] == 2


def test_coverage_and_threshold():
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    correct = np.array([1, 1, 1, 0, 1], bool)
    curve = coverage_curve(conf, correct)
    assert curve["coverage"].tolist() == [0.2, 0.4, 0.6, 0.8, 1.0]
    t = choose_threshold(conf, correct, target_acc=0.99)
    assert t["threshold"] == 0.7 and t["coverage"] == 0.6 and t["target_met"]
    assert apply_threshold(conf, correct, 0.7)["accepted_acc"] == 1.0
    assert not choose_threshold(np.array([0.9]), np.array([False]), 0.98)["target_met"]


def test_localization_metrics():
    g = np.array([[[0, 0], [10, 0], [10, 10], [0, 10]]], float)
    m = localization_metrics(np.concatenate([g, np.full_like(g, np.nan)]), np.concatenate([g, g]))
    assert m["iou"] == 0.5 and m["acc@0.7"] == 0.5 and m["missed"] == 1 and m["corner_err_px"] == 0


def test_mcnemar():
    a = np.array([1] * 30 + [0] * 5 + [1] * 50, bool)
    b = np.array([0] * 30 + [1] * 5 + [1] * 50, bool)
    r = mcnemar(a, b)
    assert (r["b"], r["c"]) == (30, 5) and r["method"] == "chi2" and r["p_value"] < 0.001
    assert mcnemar(a, a)["p_value"] == 1.0
    small = mcnemar(np.array([1, 1, 0], bool), np.array([0, 1, 1], bool))
    assert small["method"] == "exact" and small["p_value"] == 1.0


def test_bootstrap():
    v = np.array([1] * 90 + [0] * 10)
    ci = bootstrap_ci(v, 500)
    assert ci["lo"] < 0.9 < ci["hi"] and ci["mean"] == 0.9
    d = paired_bootstrap_diff(v, np.zeros(100), 500)
    assert d["diff"] == 0.9 and d["lo"] > 0.8


def test_latency_summary():
    s = latency_summary(list(range(1, 101)))
    assert s["p50_ms"] == pytest.approx(50.5) and s["p95_ms"] == pytest.approx(95.05)
