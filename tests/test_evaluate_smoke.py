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


def test_figures(trained):
    from src.eval import figures

    evaluate(trained, "val", workers=0)
    out = Path(trained["paths"]["figures_dir"])
    out.mkdir(parents=True, exist_ok=True)
    res = out.parent / "results" / "val"
    figures.loss_curves(Path(trained["paths"]["runs_dir"]), out)
    figures.copy_svm_heatmaps(Path(trained["paths"]["runs_dir"]), out)
    assert figures.results_table(res, out) is not None
    figures.confusion_plots(res, out)
    figures.coverage_plot(res, out, trained)
    figures.qualitative_grid(res, out, trained, "val")
    for f in ("loss_locnet.png", "loss_crnn.png", "results_table.png", "confusion_crnn.png", "coverage.png",
              "qualitative.jpg", "svm_grid_alnum.png"):
        assert (out / f).exists(), f
