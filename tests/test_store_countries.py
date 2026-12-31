"""Country columns: migration of rc2 databases, allowlist rules and erasure outside China."""
import sqlite3

import pytest

from src.countries import CN, DE, US
from src.store import SCHEMA_VERSION, Store, StoreError

RC2_SCHEMA = """
CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, lane TEXT NOT NULL DEFAULT 'default',
    plate TEXT NOT NULL, confidence REAL, decision TEXT NOT NULL, reason TEXT, matched TEXT, model_b TEXT,
    frames INTEGER, latency_ms REAL, model_version TEXT, crop BLOB, status TEXT NOT NULL, final_action TEXT,
    final_plate TEXT, operator TEXT, resolved_ts TEXT, note TEXT);
CREATE INDEX ix_events_plate ON events(plate);
CREATE TABLE allowlist (plate TEXT PRIMARY KEY, label TEXT, valid_from TEXT, valid_until TEXT, created_ts TEXT NOT NULL);
CREATE TABLE audit (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL,
    detail TEXT);
INSERT INTO events (ts, plate, decision, status, crop) VALUES ('2026-12-30T10:00:00+00:00', '皖A12345', 'OPEN', 'auto', x'01');
INSERT INTO events (ts, plate, decision, status, final_plate, operator)
    VALUES ('2026-12-30T11:00:00+00:00', '皖UYN', 'REVIEW', 'resolved', '沪B12345', 'alice');
INSERT INTO events (ts, plate, decision, status) VALUES ('2026-12-30T12:00:00+00:00', '', 'REVIEW', 'pending');
INSERT INTO allowlist VALUES ('皖A12345', 'staff', '2026-01-01', '2099-12-31', '2026-01-01T00:00:00+00:00');
INSERT INTO allowlist VALUES ('YELLOW1', 'truck', NULL, NULL, '2026-01-01T00:00:00+00:00');
INSERT INTO audit (ts, actor, action, detail) VALUES ('2026-01-01T00:00:00+00:00', 'alice', 'allowlist_upsert', '{"plate": "皖A12345"}');
"""


def _rc2(path):
    c = sqlite3.connect(path)
    c.executescript(RC2_SCHEMA)
    c.close()


def _event(plate, decision="ACCEPT", **more):
    return {"plate": plate, "confidence": 0.9, "decision": decision, "reason": "r"} | more


def test_rc2_database_is_migrated(tmp_path):
    db = tmp_path / "e.sqlite3"
    _rc2(db)
    for _ in range(2):                                   # the second start finds nothing to do
        st = Store(db)
        assert [(e["plate"], e["country"], e["region"]) for e in st.list_events()] == [
            ("", "cn", None), ("皖UYN", "cn", "沪"), ("皖A12345", "cn", "皖")]
        assert st.get_event(1, with_crop=True)["crop"] == b"\x01" and len(st.pending_reviews()) == 1
        rows = {r["plate"]: r for r in st.allowlist()}
        assert set(rows) == {"皖A12345", "YELLOW1"} == st.active_plates()
        assert rows["皖A12345"]["valid_until"] == "2099-12-31" and rows["皖A12345"]["label"] == "staff"
        assert len(st.audit_log()) == 1
        assert st._query("PRAGMA user_version")[0][0] == SCHEMA_VERSION
        st.close()
    st = Store(db)
    st.upsert_plate("皖A12345", "bob", label="new")       # the upsert finds the migrated key
    assert len(st.allowlist()) == 2
    st.close()


def test_failed_migration_leaves_the_old_database(tmp_path, monkeypatch):
    db = tmp_path / "e.sqlite3"
    _rc2(db)
    with monkeypatch.context() as m:
        m.setattr("src.store.ALLOWLIST_TABLE", "CREATE TABLE broken (")
        with pytest.raises(sqlite3.OperationalError):
            Store(db)
    c = sqlite3.connect(db)
    assert c.execute("PRAGMA user_version").fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM allowlist").fetchone()[0] == 2
    assert "country" not in [r[1] for r in c.execute("PRAGMA table_info(events)")]
    c.close()
    assert len(Store(db).allowlist()) == 2


def test_two_processes_migrate_once(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    for i in range(12):                                  # often enough to meet the race
        db = tmp_path / f"{i}.sqlite3"
        _rc2(db)
        with ThreadPoolExecutor(4) as pool:              # API and console start together after an update
            stores = list(pool.map(Store, [db] * 4))
        assert all(len(s.list_events()) == 3 for s in stores)
        for s in stores:
            s.close()


def test_newer_database_is_refused(tmp_path):
    db = tmp_path / "e.sqlite3"
    Store(db).close()
    c = sqlite3.connect(db)
    c.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    c.close()
    with pytest.raises(StoreError, match="newer release"):
        Store(db)


def test_german_allowlist_and_search():
    st = Store(":memory:", DE)
    assert st.upsert_plate("b ab 123", "admin")["plate"] == "B-AB123"
    st.upsert_plate("BA-B 123", "admin")
    assert st.active_plates() == {"B-AB123", "BA-B123"}
    assert [r["region"] for r in st.allowlist()] == ["B", "BA"]
    with pytest.raises(ValueError, match="Type the gap"):
        st.upsert_plate("BAB123", "admin")
    with pytest.raises(ValueError):
        st.replace_allowlist({"M-A 1", "BAB123"}, "admin")
    assert len(st.active_plates()) == 2                  # nothing was replaced
    assert st.remove_plate("BA-B 123", "admin") and st.active_plates() == {"B-AB123"}
    e = st.add_event(_event("BAB123", "REVIEW"))
    assert st.get_event(e)["region"] is None
    assert st.resolve(e, "OPEN", "alice", plate="B-AB 123")["region"] == "B"
    assert [x["id"] for x in st.list_events(plate="bab12")] == [x["id"] for x in st.list_events(plate="b-ab 12")] == [e]


def test_countries_do_not_share_an_allowlist(tmp_path):
    a, b = Store(tmp_path / "e.sqlite3", CN), Store(tmp_path / "e.sqlite3", DE)
    a.upsert_plate("皖A12345", "admin")
    b.upsert_plate("B-AB 123", "admin")
    assert a.active_plates() == {"皖A12345"} and b.active_plates() == {"B-AB123"}
    a.replace_allowlist(set(), "admin")
    assert b.active_plates() == {"B-AB123"}


def test_erase_keeps_the_other_german_car(tmp_path):
    db = tmp_path / "e.sqlite3"
    st = Store(db, DE)
    st.add_event(_event("B-AB123"))
    other = st.add_event(_event("BA-B123", "REVIEW", matched_plate="B-AB123",
                                reason="Same characters as registered plate B-AB123, but not the same plate"))
    unclear = st.add_event(_event("BAB123", "REVIEW"))
    st.resolve(other, "DENY", "alice", note="not b ab 123, but BA-B 123")
    out = st.erase_plate("B-AB 123", "dpo")
    assert out["events_deleted"] == 1 and out["similar_events"] == [other, unclear] and out["traces_removed"]
    e = st.get_event(other)
    assert e["plate"] == "BA-B123" and e["note"] == "not [erased], but BA-B 123" and e["matched"] is None
    with pytest.raises(ValueError):                      # a mistyped request must not look finished
        st.erase_plate("MAB 77", "dpo")
    assert st.erase_plate("BAB123", "dpo")["events_deleted"] == 1      # the text as it was read
    st.close()
    assert b"B-AB123" not in db.read_bytes()


def test_erase_keeps_the_other_state():
    st = Store(":memory:", US)
    st.add_event(_event("CA:7ABC123"))
    nv = st.add_event(_event("NV:7ABC123"))
    st.resolve(nv, "OPEN", "alice", note="ca: 7abc 123 is a different car")
    out = st.erase_plate("CA:7ABC123", "dpo")
    assert out["events_deleted"] == 1 and out["similar_events"] == [nv]
    assert st.get_event(nv)["note"] == "[erased] is a different car"
