"""GUI smoke test with Streamlit's AppTest (skipped when streamlit is not installed)."""
import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


def test_app_renders_without_weights():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("plate reader" in t.value.lower() for t in at.title)


def test_app_reads_sample_with_trained_weights(synth_cfg, tmp_path):
    from src.train import train_crnn, train_loc, train_svm

    wd = Path(synth_cfg["paths"]["weights_dir"])
    if not (wd / "crnn.pt").exists():
        train_loc.train(synth_cfg)
        train_crnn.train(synth_cfg)
        train_svm.train(synth_cfg)
    sample_dir = APP.parent / "samples"
    img = next(Path(synth_cfg["paths"]["ccpd_root"]).rglob("*.jpg"))
    dst = sample_dir / "zz_smoke_test.jpg"
    shutil.copy2(img, dst)
    try:
        at = AppTest.from_file(str(APP), default_timeout=120)
        at.run()
        at.text_input(key="weights_dir").set_value(str(wd)).run()
        at.radio(key="input_src").set_value("bundled sample").run()
        at.selectbox[0].set_value(dst).run()
        at.radio(key="localizer").set_value("LocNet (CNN)").run()
        assert not at.exception, at.exception
        subheaders = [s.value for s in at.subheader]
        assert "Model A: CRNN" in subheaders and "Model B: HOG + SVM" in subheaders
    finally:
        dst.unlink(missing_ok=True)
