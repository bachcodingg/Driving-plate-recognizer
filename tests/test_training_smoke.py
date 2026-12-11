"""End-to-end smoke runs of every training script on the synthetic dataset (1 epoch, CPU)."""
from pathlib import Path

from src.train import train_crnn, train_loc, train_svm


def test_train_loc_smoke(synth_cfg):
    run = Path(train_loc.train(synth_cfg))
    assert (run / "best.pt").exists() and (run / "log.jsonl").exists()
    assert (Path(synth_cfg["paths"]["weights_dir"]) / "locnet.pt").exists()


def test_train_crnn_smoke(synth_cfg):
    run = Path(train_crnn.train(synth_cfg))
    assert (run / "best.pt").exists()
    assert (Path(synth_cfg["paths"]["weights_dir"]) / "crnn.pt").exists()


def test_train_multihead_smoke(synth_cfg):
    import copy

    cfg = copy.deepcopy(synth_cfg)
    cfg["crnn"]["head"] = "multihead"
    cfg["crnn"]["weights_name"] = "crnn_7head.pt"
    run = Path(train_crnn.train(cfg))
    assert (run / "best.pt").exists()


def test_train_svm_smoke(synth_cfg):
    run = Path(train_svm.train(synth_cfg))
    assert (run / "svm_summary.json").exists()
    assert (Path(synth_cfg["paths"]["weights_dir"]) / "hog_svm.joblib").exists()


def test_ablation_table(synth_cfg):
    from src.eval.ablations import crnn_runs, svm_runs

    runs = Path(synth_cfg["paths"]["runs_dir"])
    assert len(crnn_runs(runs)) >= 1 and "best_val_plate_acc" in crnn_runs(runs)
    assert len(svm_runs(runs)) >= 1
