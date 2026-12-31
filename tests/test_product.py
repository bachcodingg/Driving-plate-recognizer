"""Product layer: voting, store, safe decoding, weight manifest and the REST API."""
import io
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src import manifest
from src.engine import FrameRead, vote
from src.imageio import ImageError, decode_image
from src.store import Store

ROOT = Path(__file__).resolve().parents[1]


def fr(text, conf, chars=None, valid=True):
    return FrameRead(text, conf, chars or [conf] * len(text), valid, True, "", None, None, 1.0, 1.0)


# ---------------------------------------------------------------- voting
def test_vote_single_frame_is_identity():
    t, c, _, n = vote([fr("皖A12345", 0.9)])
    assert (t, round(c, 3), n) == ("皖A12345", 0.9, 1)


def test_vote_fixes_one_bad_frame():
    frames = [fr("皖A12345", 0.95), fr("皖A12845", 0.6), fr("皖A12345", 0.9)]
    t, c, shares, n = vote(frames)
    assert t == "皖A12345" and n == 2
    assert 0 < c < 0.95 and min(shares) < 1


def test_vote_ignores_invalid_reads():
    frames = [fr("皖UYN", 0.99, valid=False), fr("皖A12345", 0.7)]
    assert vote(frames)[0] == "皖A12345"


def test_vote_all_invalid_returns_best_guess():
    t, c, _, _ = vote([fr("皖UYN", 0.4, valid=False), fr("皖1R", 0.2, valid=False)])
    assert t == "皖UYN"


# ---------------------------------------------------------------- safe decoding
def _jpeg(w=320, h=200):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 20, 30)).save(buf, "JPEG")
    return buf.getvalue()


def test_decode_image_limits():
    assert decode_image(_jpeg()).shape == (200, 320, 3)
    with pytest.raises(ImageError):
        decode_image(b"not an image at all")
    with pytest.raises(ImageError):
        decode_image(_jpeg(40, 30))
    with pytest.raises(ImageError):
        decode_image(_jpeg(), max_bytes=100)
    with pytest.raises(ImageError):
        decode_image(b"")


# ---------------------------------------------------------------- manifest
def test_manifest_detects_tampering(tmp_path):
    (tmp_path / "thresholds.json").write_text("{}")
    with pytest.raises(manifest.ManifestError):
        manifest.verify(tmp_path)                       # no manifest
    (tmp_path / manifest.MANIFEST).write_text(json.dumps(manifest.build(tmp_path, "t")))
    assert manifest.verify(tmp_path)["version"] == "t"
    (tmp_path / "thresholds.json").write_text('{"evil": 1}')
    with pytest.raises(manifest.ManifestError):
        manifest.verify(tmp_path)


# ---------------------------------------------------------------- store
def _result(plate="皖A12345", decision="OPEN"):
    return {"plate": plate, "confidence": 0.97, "decision": decision, "reason": "r", "matched_plate": None,
            "model_b": "", "frames": 1, "latency_ms": 50.0, "model_version": "t"}


def test_store_events_reviews_and_audit():
    st = Store(":memory:")
    a = st.add_event(_result())
    b = st.add_event(_result("皖A12845", "REVIEW"), crop_jpeg=b"jpg")
    assert [e["id"] for e in st.pending_reviews()] == [b]
    e = st.resolve(b, "open", "alice", plate="皖A12345")
    assert e["status"] == "resolved" and e["final_plate"] == "皖A12345" and e["operator"] == "alice"
    assert st.pending_reviews() == []
    assert st.labelled_examples()[0]["final_plate"] == "皖A12345"
    assert st.stats()["operator_corrections"] == 1
    assert st.audit_log()[0]["action"] == "resolve_event"
    assert [x["id"] for x in st.list_events(plate="a12345")] == [b, a]
    with pytest.raises(ValueError):
        st.resolve(a, "maybe", "alice")
    with pytest.raises(KeyError):
        st.resolve(999, "open", "alice")


def test_store_allowlist_validity_and_purge():
    st = Store(":memory:")
    today = datetime.now(timezone.utc).date()
    st.upsert_plate("皖A12345", "admin")
    st.upsert_plate("皖B00001", "admin", valid_until=str(today - timedelta(days=1)))   # expired
    st.upsert_plate("皖C00002", "admin", valid_from=str(today + timedelta(days=1)))    # not yet
    st.upsert_plate("皖D00003", "admin", valid_from=str(today), valid_until=str(today))  # today only
    assert st.active_plates() == {"皖A12345", "皖D00003"}
    assert st.remove_plate("皖a 12345", "admin") and not st.remove_plate("皖A12345", "admin")
    st.add_event(_result())
    st._conn.execute("UPDATE events SET ts = '2000-01-01T00:00:00+00:00'")
    assert st.purge(30) == 1 and st.list_events() == []


# ---------------------------------------------------------------- API
@pytest.fixture(scope="module")
def api(tmp_path_factory):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.engine import ReadEngine
    from src.service.api import create_app
    from src.service.outputs import Outputs
    from src.settings import Settings

    wd = tmp_path_factory.mktemp("weights")
    for f in ("locnet.pt", "crnn.pt", "thresholds.json"):
        if (ROOT / "weights" / "cn" / f).exists():
            shutil.copy2(ROOT / "weights" / "cn" / f, wd / f)
    (wd / manifest.MANIFEST).write_text(json.dumps(manifest.build(wd, "test-1")))
    s = Settings(api_keys=("secret-key",), db_path=Path(":memory:"), weights_dir=wd, tta=False,
                 verify_weights=True)
    engine = ReadEngine(s.config_path, wd, verify=True)
    calls = []

    class Recorder(Outputs):
        def event(self, payload):
            calls.append(("event", payload))

        def open_gate(self, lane, event_id, reason):
            calls.append(("open", lane, event_id))

    app = create_app(s, engine=engine, store=Store(":memory:"), outputs=Recorder())
    with TestClient(app) as c:
        c.calls = calls
        yield c


H = {"X-API-Key": "secret-key", "X-Operator": "tester"}


def _plate_image():
    rng = np.random.default_rng(0)
    img = (rng.random((720, 1160, 3)) * 60).astype(np.uint8)
    img[500:560, 400:600] = (20, 60, 170)  # a blue rectangle where a plate would be
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG")
    return buf.getvalue()


def test_api_health_and_auth(api):
    assert api.get("/healthz").json() == {"status": "ok"}
    assert api.get("/readyz").json()["model_version"] == "test-1"
    assert api.get("/v1/events").status_code == 401
    assert api.get("/v1/events", headers={"X-API-Key": "wrong"}).status_code == 401
    assert api.get("/v1/events", headers=H).status_code == 200


def test_api_read_review_allowlist_flow(api):
    if not (ROOT / "weights" / "cn" / "crnn.pt").exists():
        pytest.skip("trained weights not present")
    img = _plate_image()
    r = api.post("/v1/reads", headers=H, files=[("images", ("a.jpg", img, "image/jpeg")),
                                                ("images", ("b.jpg", img, "image/jpeg"))],
                 data={"lane": "north"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["frames"] == 2 and body["lane"] == "north" and body["event_id"] > 0
    assert body["decision"] in {"OPEN", "ACCEPT", "DENY", "REVIEW"}
    assert api.get(f"/v1/events/{body['event_id']}", headers=H).json()["plate"] == body["plate"]
    assert api.get(f"/v1/events/{body['event_id']}/crop", headers=H).headers["content-type"] == "image/jpeg"
    # operator resolves it (manual open) -> audit trail + gate trigger
    res = api.post(f"/v1/events/{body['event_id']}/resolve", headers=H,
                   json={"action": "OPEN", "plate": "皖A12345", "note": "checked camera"})
    assert res.status_code == 200 and res.json()["final_plate"] == "皖A12345"
    assert ("open", "north", body["event_id"]) in api.calls
    assert api.get("/v1/audit", headers=H).json()[0]["actor"] == "tester"
    # allowlist CRUD
    assert api.put("/v1/allowlist/皖A12345", headers=H, json={"label": "staff"}).status_code == 200
    assert [p["plate"] for p in api.get("/v1/allowlist", headers=H).json()] == ["皖A12345"]
    assert api.delete("/v1/allowlist/皖A12345", headers=H).status_code == 200
    assert api.get("/v1/stats", headers=H).json()["events"] >= 1
    assert api.get("/v1/model", headers=H).json()["version"] == "test-1"


def test_api_rejects_bad_input(api):
    bad = api.post("/v1/reads", headers=H, files=[("images", ("x.jpg", b"garbage", "image/jpeg"))])
    assert bad.status_code == 422
    assert api.post("/v1/events/1/resolve", headers={"X-API-Key": "secret-key"},
                    json={"action": "OPEN"}).status_code == 422          # no operator
    assert api.post("/v1/events/99999/resolve", headers=H, json={"action": "OPEN"}).status_code == 404


def test_api_checks_key_and_size_before_reading_the_body(api):
    files = [("images", ("x.jpg", b"garbage", "image/jpeg"))]
    assert api.post("/v1/reads", files=files).status_code == 401
    assert api.get("/v1/events", headers={"X-API-Key": "sch\u00fcssel".encode("latin-1")}).status_code == 401
    assert api.post("/v1/reads", headers=H | {"Content-Length": str(10**10)}, content=b"x").status_code == 413
    assert api.post("/v1/reads", headers=H, content=iter([b"x"])).status_code == 411      # chunked, no length


def test_api_erases_a_plate(api, caplog):
    caplog.set_level("INFO", logger="plate")
    assert api.put("/v1/allowlist/皖E55555", headers=H, json={}).status_code == 200
    r = api.delete("/v1/plates/皖E55555?include_allowlist=true", headers=H)
    assert r.json() == {"events_deleted": 0, "allowlist_deleted": 1, "traces_removed": True}
    assert "皖E55555" not in api.get("/v1/audit", headers=H).text
    assert "皖E55555" not in caplog.text and "%E7" not in "".join(str(vars(x)) for x in caplog.records if x.name == "plate.api")
    assert api.put("/v1/allowlist/皖E55555", headers=H, json={"valid_until": "31.12.2026"}).status_code == 422


def test_erase_plate_leaves_no_trace(tmp_path):
    db = tmp_path / "e.sqlite3"
    st = Store(db)
    st.add_event(_result("皖A12345"), crop_jpeg=b"jpg")
    b = st.add_event(_result("皖A12845", "REVIEW"))
    st.resolve(b, "OPEN", "alice", plate="皖A12345", note="really 皖A12345")
    near = _result("皖A12346", "REVIEW") | {"matched_plate": "皖A12345",
                                            "reason": "One character away from registered plate 皖A12345"}
    c = st.add_event(near)
    assert st.erase_plate("皖a·12345", "dpo") == {"events_deleted": 2, "allowlist_deleted": 0, "traces_removed": True}
    assert [e["id"] for e in st.list_events()] == [c]
    st.close()
    for f in tmp_path.iterdir():
        assert "皖A12345".encode() not in f.read_bytes(), f.name


def test_erase_plate_cleans_index_pages(tmp_path):
    """secure_delete alone leaves old copies in index pages for some insert orders; seed 17 is one (4 copies)."""
    import random

    db, rnd = tmp_path / "e.sqlite3", random.Random(17)
    plates = ["皖A12345", "皖HX3635", "皖AAU362", "苏NWY771", "皖AX665W", "皖AMA355", "皖A018Q7", "皖ARP135",
              "皖AD56005", "皖AF08528", "皖AD41988"]
    st = Store(db)
    st._conn.execute("PRAGMA synchronous=OFF")      # speed only
    for i in range(3000):
        k = (i + rnd.choice([-1, 0, 1])) % 11
        st.add_event({"plate": plates[k], "confidence": 0.9, "decision": "REVIEW" if k == 4 else "ACCEPT", "reason": "r"})
    assert st.erase_plate("皖A12345", "dpo")["traces_removed"]
    st.close()
    assert "皖A12345".encode() not in db.read_bytes()


def test_erase_plate_touches_nothing_else(tmp_path):
    st = Store(tmp_path / "e.sqlite3")
    st.upsert_plate("皖AD12345", "admin", label="second car of 皖ad·1234")
    e = st.add_event(_result("皖AD12345", "REVIEW") | {"model_b": "皖AD1234"})
    st.resolve(e, "OPEN", "alice", note="not 皖A-D1234, but 皖AD12345")
    before = st.audit_log()
    for junk in ("OPEN", "12", '"', "12345"):        # not a stored plate: must not falsify the audit trail
        st.erase_plate(junk, "mallory")
    assert [a for a in st.audit_log() if a["action"] != "erase_plate"] == before
    st.erase_plate("皖AD1234", "dpo")
    ev = st.get_event(e)
    assert ev["plate"] == "皖AD12345" and ev["model_b"] is None and ev["note"] == "not [erased], but 皖AD12345"
    assert st.allowlist()[0]["label"] == "second car of [erased]"
    assert {a["detail"].get("plate") for a in st.audit_log() if a["action"] != "erase_plate"} == {"皖AD12345"}


def test_allowlist_dates():
    st = Store(":memory:")
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    st.upsert_plate("皖A12345", "admin", valid_until=day)     # compact ISO date: valid all day
    assert st.active_plates() == {"皖A12345"}
    for bad in ("0001-01-01T00:00+05:00", "31.12.2026", "soon"):
        with pytest.raises(ValueError):
            st.upsert_plate("皖A12345", "admin", valid_until=bad)


def test_audit_retention():
    st = Store(":memory:")
    st.upsert_plate("皖A12345", "admin")
    st._conn.execute("UPDATE audit SET ts = '2000-01-01T00:00:00+00:00'")
    st.purge(30)
    assert len(st.audit_log()) == 1
    st.purge(30, audit_days=365)
    assert st.audit_log() == []


# ---------------------------------------------------------------- accounts and limits
def test_login_hashes_and_locks():
    from src.auth import LOCK_SECONDS, MAX_FAILURES, Login, make_entry, parse_users

    now = [0.0]
    entry = make_entry("alice", "correct horse")
    assert "correct" not in entry
    login = Login(parse_users(entry), clock=lambda: now[0])
    assert login.check("alice", "correct horse") and not login.check("bob", "correct horse")
    for _ in range(MAX_FAILURES):
        assert not login.check("alice", "guess")
    assert not login.check("alice", "correct horse")        # locked
    now[0] += LOCK_SECONDS + 1
    assert login.check("alice", "correct horse")
    with pytest.raises(ValueError):
        parse_users("alice:plaintext")
    with pytest.raises(ValueError):
        make_entry("alice", "short")


def test_rate_limiter_is_per_key():
    from src.auth import RateLimiter

    now = [0.0]
    rl = RateLimiter(2, clock=lambda: now[0])
    assert rl.retry_after("a") == rl.retry_after("a") == 0
    assert 0 < rl.retry_after("a") <= 61 and rl.retry_after("b") == 0
    now[0] += 60
    assert rl.retry_after("a") == 0


def test_placeholder_key_is_not_a_key(monkeypatch):
    from src.settings import Settings

    monkeypatch.setenv("PLATE_API_KEYS", "change-me-to-a-long-random-string, real-key")
    assert Settings().api_keys == ("real-key",)


# ---------------------------------------------------------------- active learning
def test_export_reviews_feeds_training(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_reviews import export

    from src.imageio import encode_jpeg
    from src.train.finetune import ReviewCrops
    from src.utils.config import load_config

    db = tmp_path / "e.sqlite3"
    st = Store(db)
    crop = encode_jpeg(np.full((48, 160, 3), 120, np.uint8))
    a = st.add_event(_result("皖A12845", "REVIEW"), crop_jpeg=crop)
    st.add_event(_result("皖B11111", "REVIEW"), crop_jpeg=crop)          # never resolved: not exported
    st.resolve(a, "OPEN", "alice", plate="皖A12345")
    st.close()
    out = tmp_path / "reviews"
    assert export(db, out) == 1 and export(db, out) == 0                 # idempotent
    ds = ReviewCrops(load_config(ROOT / "config.yaml"), out)
    x, y, text = ds[0]
    assert x.shape == (3, 48, 160) and text == "皖A12345" and len(y) == 7


# ---------------------------------------------------------------- LocNet image cache
def test_loc_cache_matches_direct_decode(tmp_path, monkeypatch):
    import pandas as pd

    from src.data.dataset import LocDataset
    from src.imageio import encode_jpeg
    from src.train import finetune as ft

    yy, xx = np.mgrid[0:1160, 0:720]
    img = np.stack([xx * 255 // 719, yy * 255 // 1159, (xx + yy) * 255 // 1878], -1).astype(np.uint8)
    (tmp_path / "a.jpg").write_bytes(encode_jpeg(img, 95))
    row = {"path": "a.jpg", "tl_x": 200, "tl_y": 500, "tr_x": 400, "tr_y": 510,
           "br_x": 400, "br_y": 580, "bl_x": 200, "bl_y": 570}
    df = pd.DataFrame([row])
    df.to_csv(tmp_path / "product_train.csv", index=False)
    for name, value in (("DATA", tmp_path), ("SPLITS", tmp_path), ("LOC_CACHE", tmp_path / "loc")):
        monkeypatch.setattr(ft, name, value)
    cfg = ft.product_cfg()
    direct = LocDataset(cfg, "product_train", train=True, df=df)
    cached = ft.CachedLocDataset(cfg, "product_train", train=True, df=df)
    assert np.array_equal(cached.half_size_image("a.jpg"), direct.half_size_image("a.jpg"))   # no cache yet
    ft.build_loc_cache(workers=1)
    assert ft.loc_cache_path("a.jpg").exists()
    (x1, y1), (x2, y2) = direct[0], cached[0]
    assert np.array_equal(y1.numpy(), y2.numpy())                        # same target corners
    assert float((x1 - x2).abs().mean()) < 0.05                          # JPEG q95 noise only


def test_locnet_finetune_resumes_after_crash(tmp_path, monkeypatch):
    if not (ROOT / "weights" / "cn" / "locnet.pt").exists():
        pytest.skip("trained weights not present")
    import pandas as pd
    import torch

    from src.imageio import encode_jpeg
    from src.train import finetune as ft

    (tmp_path / "a.jpg").write_bytes(encode_jpeg(np.full((1160, 720, 3), 90, np.uint8)))
    row = {"path": "a.jpg", "tl_x": 200, "tl_y": 500, "tr_x": 400, "tr_y": 510,
           "br_x": 400, "br_y": 580, "bl_x": 200, "bl_y": 570}
    for split in ("product_train", "product_calib"):
        pd.DataFrame([row] * 4).to_csv(tmp_path / f"{split}.csv", index=False)
    for name, value in (("DATA", tmp_path), ("SPLITS", tmp_path), ("LOC_CACHE", tmp_path / "loc")):
        monkeypatch.setattr(ft, name, value)
    cfg = ft.product_cfg([f"paths.runs_dir={(tmp_path / 'runs').as_posix()}"])
    ious = iter([0.5, 0.6, None, 0.55])                # start, epoch 0 (best), crash in epoch 1, epoch 1 again

    def fake_eval(*_):
        iou = next(ious)
        if iou is None:
            raise RuntimeError("power loss")
        return {"loss": 0.0, "iou": iou}

    monkeypatch.setattr(ft, "eval_loc", fake_eval)
    out, args = tmp_path / "release", dict(epochs=2, lr=1e-4, batch=2, workers=0)
    with pytest.raises(RuntimeError, match="power loss"):
        ft.finetune_locnet(cfg, out, **args)
    saved = torch.load(out / "locnet_resume.pt", weights_only=True)
    assert saved["epoch"] == 0 and not (out / "locnet.pt").exists()
    ft.finetune_locnet(cfg, out, resume=True, **args)
    final = torch.load(out / "locnet.pt", weights_only=True)
    assert final["val"] == {"calib_iou": 0.6, "start_iou": 0.5}          # best epoch and start score survive
    assert all(torch.equal(v.cpu(), saved["best_state"][k].cpu()) for k, v in final["state_dict"].items())
    assert not (out / "locnet_resume.pt").exists()


# ---------------------------------------------------------------- ONNX backend
def test_onnx_backend_matches_torch(tmp_path):
    pytest.importorskip("onnxruntime")
    if not (ROOT / "weights" / "cn" / "crnn.pt").exists():
        pytest.skip("trained weights not present")
    from src.engine import ReadEngine
    from src.onnx_backend import export
    from src.utils.config import load_config

    for f in ("locnet.pt", "crnn.pt", "thresholds.json"):
        shutil.copy2(ROOT / "weights" / "cn" / f, tmp_path / f)
    export(tmp_path, load_config(ROOT / "config.yaml"))
    img = decode_image(_plate_image())
    t = ReadEngine(ROOT / "config.yaml", tmp_path, backend="torch").read_frames([img], tta=True, with_model_b=False)
    o_eng = ReadEngine(ROOT / "config.yaml", tmp_path, backend="onnx")
    assert o_eng.reader.backend == "onnx"
    o = o_eng.read_frames([img], tta=True, with_model_b=False)
    assert o.plate == t.plate and abs(o.confidence - t.confidence) < 1e-3
    assert np.abs(o.best.corners - t.best.corners).max() < 0.5


def test_refine_corners_stays_in_window_and_maps_back():
    """The zoomed pass must return photo coordinates, also when the plate touches the border."""
    from src.pipeline import PlateReader

    reader = PlateReader.__new__(PlateReader)
    seen = []

    def fake_locnet(window):
        h, w = window.shape[:2]
        seen.append((h, w))
        return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)

    reader.localize_locnet = fake_locnet
    image = np.zeros((1160, 720, 3), np.uint8)
    for x, y in [(300, 500), (-20, -10), (700, 1150)]:
        quad = np.array([[x, y], [x + 100, y], [x + 100, y + 30], [x, y + 30]], dtype=np.float32)
        out = reader.refine_corners(image, quad, 3.0)
        assert out.min() >= 0 and out[:, 0].max() <= 720 and out[:, 1].max() <= 1160
    assert seen[0][1] == 300 and abs(seen[0][0] / seen[0][1] - 1160 / 720) < 0.01
    out = reader.refine_corners(image, np.array([[300, 500], [400, 500], [400, 530], [300, 530]], np.float32), 3.0)
    assert np.allclose(out.mean(axis=0), [350, 515], atol=1.0)


# ---------------------------------------------------------------- country profiles
def test_vote_never_mixes_two_gaps():
    a = fr("B-AB123", 0.9, [0.9, 0.9, 0.5, 0.9, 0.9, 0.9, 0.9])
    b = fr("BA-B123", 0.8, [0.8, 0.6, 0.8, 0.8, 0.8, 0.8, 0.8])
    text, conf, _, n = vote([a, b])
    assert text == "B-AB123" and n == 1                                  # position by position: "B--B123"
    assert conf == pytest.approx(0.9 * 0.9 / 1.7)                        # half the evidence: goes to review
    assert vote([a, a, fr("B-AB128", 0.4)])[0] == "B-AB123"


def test_engine_refuses_weights_of_another_country(tmp_path, monkeypatch):
    from src.engine import ReadEngine
    from src.settings import Settings

    (tmp_path / "thresholds.json").write_text("{}")
    (tmp_path / manifest.MANIFEST).write_text(json.dumps(manifest.build(tmp_path, "t")))
    assert ReadEngine(ROOT / "config.yaml", tmp_path, verify=True).profile.code == "cn"
    with pytest.raises(manifest.ManifestError, match="PLATE_COUNTRY=de"):
        ReadEngine(ROOT / "config.yaml", tmp_path, verify=True, country="de")
    monkeypatch.setenv("PLATE_COUNTRY", "DE")
    monkeypatch.delenv("PLATE_WEIGHTS_DIR", raising=False)
    s = Settings()
    assert s.country == "de" and s.weights_dir == ROOT / "weights" / "de"
    with pytest.raises(manifest.ManifestError, match="no release yet"):
        ReadEngine(s.config_path, s.weights_dir, verify=True, country=s.country)
    monkeypatch.setenv("PLATE_COUNTRY", "atlantis")
    with pytest.raises(ValueError, match="unknown country"):
        Settings()


def test_two_row_plate_is_read_as_one_line():
    from src.countries import CN, VN
    from src.pipeline import PlateReader

    image = np.zeros((400, 400, 3), np.uint8)
    image[100:170, 100:290] = (255, 0, 0)          # upper row red, lower row blue
    image[170:240, 100:290] = (0, 0, 255)
    quad = np.array([[100, 100], [289, 100], [289, 239], [100, 239]], np.float32)
    reader = PlateReader.__new__(PlateReader)
    reader.crop_size, reader.profile = (48, 160), VN
    crop = reader.warp(image, quad)
    assert crop.shape == (48, 160, 3)
    assert crop[5:40, 5:75, 0].min() > 200 and crop[5:40, 85:155, 2].min() > 200
    reader.profile = CN
    assert reader.warp(image, quad)[5:20, :, 0].min() > 200                   # one row: whole plate at full width


def test_api_for_a_german_site(tmp_path):
    from fastapi.testclient import TestClient

    from src.engine import ReadEngine
    from src.service.api import create_app
    from src.settings import Settings

    s = Settings(api_keys=("secret-key",), country="de", weights_dir=tmp_path, db_path=tmp_path / "e.sqlite3")
    engine = ReadEngine(s.config_path, tmp_path, country="de")            # no release exists yet: empty reader
    with TestClient(create_app(s, engine=engine)) as c:
        assert c.get("/readyz").status_code == 503
        assert c.get("/v1/model", headers=H).json()["country"] == "de"
        assert c.put("/v1/allowlist/b-ab 123", headers=H, json={}).json()["plate"] == "B-AB123"
        r = c.put("/v1/allowlist/BAB123", headers=H, json={})
        assert r.status_code == 422 and "Type the gap" in r.json()["detail"]
        assert c.put("/v1/allowlist", headers=H, json={"plates": ["M-A 1", "BAB123"]}).status_code == 422
        assert c.put("/v1/allowlist", headers=H, json={"plates": ["M-A 1", "BA-B 123"]}).json() == {"count": 2}
        assert c.delete("/v1/allowlist/M A 1", headers=H).json() == {"deleted": "M-A1"}
