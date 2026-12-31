"""GUI smoke test with Streamlit's AppTest (skipped when streamlit is not installed)."""
import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    # the console writes to the on-site event store: keep tests out of var/
    monkeypatch.setenv("PLATE_DB_PATH", str(tmp_path / "events.sqlite3"))


def test_app_renders_without_weights():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("plate reader" in t.value.lower() for t in at.title)


def test_app_reads_sample_with_trained_weights(synth_cfg, tmp_path):
    from src.store import Store
    from src.train import train_crnn, train_loc, train_svm

    wd = Path(synth_cfg["paths"]["weights_dir"])
    if not (wd / "crnn.pt").exists():
        train_loc.train(synth_cfg)
        train_crnn.train(synth_cfg)
        train_svm.train(synth_cfg)
    sample_dir = APP.parent / "samples"
    sample_dir.mkdir(exist_ok=True)
    img = next(Path(synth_cfg["paths"]["ccpd_root"]).rglob("*.jpg"))
    dst = sample_dir / "zz_smoke_test.jpg"
    shutil.copy2(img, dst)
    try:
        at = AppTest.from_file(str(APP), default_timeout=120)
        at.run()
        at.text_input(key="weights_dir").set_value(str(wd)).run()
        at.text_input(key="operator").set_value("tester").run()
        at.radio(key="input_src").set_value("bundled sample").run()
        at.selectbox[0].set_value(dst).run()
        at.radio(key="localizer").set_value("LocNet (CNN)").run()
        assert not at.exception, at.exception
        subheaders = [s.value for s in at.subheader]
        assert "Model A: CRNN" in subheaders and "Model B: HOG + SVM" in subheaders
        # every read lands in the on-site event store with a gate decision
        import os
        events = Store(os.environ["PLATE_DB_PATH"]).list_events()
        assert events and events[0]["decision"] in {"OPEN", "ACCEPT", "DENY", "REVIEW"}
        # engineer view, test-time augmentation and a stricter threshold never crash
        at.toggle(key="engineer").set_value(True).run()
        at.toggle(key="tta").set_value(True).run()
        if any(sl.key == "min_conf" for sl in at.slider):   # only drawn when a threshold exists
            at.slider(key="min_conf").set_value(0.99).run()
        assert not at.exception, at.exception
    finally:
        dst.unlink(missing_ok=True)


def test_console_login(monkeypatch):
    from src.auth import make_entry

    monkeypatch.setenv("PLATE_REQUIRE_LOGIN", "1")
    monkeypatch.setenv("PLATE_CONSOLE_USERS", "")
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert at.error and not at.tabs                          # no accounts: closed, not open
    monkeypatch.setenv("PLATE_CONSOLE_USERS", make_entry("alice", "correct horse"))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.tabs
    at.text_input(key="login_name").set_value("alice")
    at.text_input(key="login_password").set_value("wrong password")
    at.button[0].click().run()
    assert at.error and not at.tabs
    at.text_input(key="login_password").set_value("correct horse")
    at.button[0].click().run()
    assert not at.exception and at.tabs
    assert not any(t.key in ("operator", "weights_dir") for t in at.text_input)


def test_console_for_a_german_site(monkeypatch):
    monkeypatch.setenv("PLATE_COUNTRY", "de")
    monkeypatch.delenv("PLATE_WEIGHTS_DIR", raising=False)
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("No trained release" in m.value for m in at.markdown)
    at.text_input(key="operator").set_value("tester").run()

    def add(plate):
        next(t for t in at.text_input if t.placeholder == "B-AB 1234").set_value(plate)
        next(b for b in at.button if b.label == "Add or update").click().run()
        assert not at.exception, at.exception

    add("BAB123")
    assert any("Type the gap" in e.value for e in at.error)
    add("b ab 123")
    assert not at.error and any("**1** active plate" in m.value for m in at.markdown)
