"""Evaluation smoke test: train tiny models on synthetic data, then run the full evaluator."""
import json
from pathlib import Path

import pytest

from src.eval.evaluate import evaluate
from src.train import train_crnn, train_loc, train_svm


@pytest.fixture(scope="module")
def trained(synth_cfg):
    train_loc.train(synth_cfg)
    train_crnn.train(synth_cfg)
    train_svm.train(synth_cfg)
    return synth_cfg


def test_evaluate_val_then_test(trained):
    out = evaluate(trained, "val", workers=0)
    for f in ("e1_localization.csv", "e2_e3_e4_recognition.csv", "mcnemar.csv", "predictions.csv",
              "e6_failures.csv", "speed.json", "targets.json", "e7_coverage_crnn.csv"):
        assert (out / f).exists(), f
    thr = json.loads((Path(trained["paths"]["weights_dir"]) / "thresholds.json").read_text(encoding="utf-8"))
    assert thr["chosen_on"] == "val" and "crnn" in thr and "svm" in thr

    with pytest.raises(SystemExit):
        evaluate(trained, "test", workers=0)            # needs --open-test-set
    out = evaluate(trained, "test", workers=0, open_test=True)
    assert (out / "e7_rejection.csv").exists() and (out / "e4_val_test_gap.csv").exists()
    with pytest.raises(SystemExit):
        evaluate(trained, "test", workers=0, open_test=True)   # opened once only
