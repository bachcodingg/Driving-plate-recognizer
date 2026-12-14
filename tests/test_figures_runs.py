"""Figures must show the published models, not the newest ablation run."""
from pathlib import Path

import yaml

from src.eval.figures import latest_run


def _run(root: Path, name: str, section: str, weights_name: str, log: str) -> Path:
    run = root / name
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump({section: {"weights_name": weights_name}}), encoding="utf-8")
    (run / log).write_text("{}\n", encoding="utf-8")
    return run


def test_latest_run_skips_ablations(tmp_path):
    main = _run(tmp_path, "crnn-ctc-20260101-000000", "crnn", "crnn.pt", "log.jsonl")
    _run(tmp_path, "crnn-ctc-20260102-000000", "crnn", "crnn_convonly.pt", "log.jsonl")
    assert latest_run(tmp_path, "crnn-ctc") == main


def test_latest_run_svm_and_locnet(tmp_path):
    svm = _run(tmp_path, "svm-20260101-000000", "svm", "hog_svm.joblib", "svm_summary.json")
    _run(tmp_path, "svm-20260102-000000", "svm", "hog_svm_nopca.joblib", "svm_summary.json")
    loc = _run(tmp_path, "locnet-20260101-000000", "locnet", "unused", "log.jsonl")
    assert latest_run(tmp_path, "svm") == svm
    assert latest_run(tmp_path, "locnet") == loc
