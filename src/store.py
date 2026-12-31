"""On-premise event store (SQLite): gate events, review queue, allowlist and audit trail.

SQLite keeps the product a single box with no database server. WAL mode lets the API and the
console read and write at the same time. Every change an operator makes (resolving a review,
editing the allowlist, a manual open) goes to the audit table with who did it and when.

Privacy: plate crops are stored only if enabled, and `purge` deletes events and crops older than the
retention period (run it daily; the API does it on start-up and every hour). `erase_plate` answers a deletion request.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .countries import DEFAULT, GAP, CountryProfile
from .countries.base import SEPARATORS
from .gate import REVIEW

SCHEMA_VERSION = 2      # PRAGMA user_version. 1.0.0-rc2 and older: no country columns, version 0

ALLOWLIST_TABLE = """
CREATE TABLE IF NOT EXISTS allowlist (
    country TEXT NOT NULL,
    plate TEXT NOT NULL,
    region TEXT,
    label TEXT,
    valid_from TEXT,
    valid_until TEXT,
    created_ts TEXT NOT NULL,
    PRIMARY KEY (country, plate)
)"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    lane TEXT NOT NULL DEFAULT 'default',
    plate TEXT NOT NULL,
    confidence REAL,
    decision TEXT NOT NULL,
    reason TEXT,
    matched TEXT,
    model_b TEXT,
    frames INTEGER,
    latency_ms REAL,
    model_version TEXT,
    crop BLOB,
    status TEXT NOT NULL,              -- auto | pending | resolved
    final_action TEXT,                 -- what the gate finally did (OPEN / DENY / ...)
    final_plate TEXT,                  -- plate after operator correction (training label)
    operator TEXT,
    resolved_ts TEXT,
    note TEXT,
    country TEXT NOT NULL DEFAULT 'cn',
    region TEXT                        -- province, town or US state of the plate, NULL if it is not a valid plate
);
CREATE INDEX IF NOT EXISTS ix_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS ix_events_plate ON events(plate);
CREATE INDEX IF NOT EXISTS ix_events_status ON events(status);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT
);
"""

EVENT_COLUMNS = ("id", "ts", "lane", "plate", "confidence", "decision", "reason", "matched", "model_b", "frames",
                 "latency_ms", "model_version", "status", "final_action", "final_plate", "operator", "resolved_ts",
                 "note", "country", "region")


class StoreError(RuntimeError):
    pass


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path, profile: CountryProfile = DEFAULT):
        self.path = str(path)
        self.profile = profile
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # one shared connection; sqlite3 serialises access with the lock below
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self._use_wal()
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA secure_delete=ON")   # overwrite deleted plates and crops on disk
        try:
            with self._tx() as c:
                self._migrate(c)
        except Exception:
            self._conn.close()
            raise

    def _use_wal(self, patience: float = 10.0) -> None:
        """Switch to WAL. SQLite does not wait for other processes here, whatever the timeout says, so the
        API and the console failed now and then when both opened a new database at the same moment."""
        end = time.monotonic() + patience
        while True:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) or time.monotonic() > end:
                    self._conn.close()
                    raise
                time.sleep(0.02)

    def _migrate(self, c: sqlite3.Connection) -> None:
        """Create the tables, or bring those of an older release up to date. One transaction: after a
        crash the old database is still there, and a second process waits and then finds the work done."""
        version = c.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise StoreError(f"{self.path} was written by a newer release (schema {version}, this one knows "
                             f"{SCHEMA_VERSION}): install that release again or restore a backup")
        if version == SCHEMA_VERSION:
            return
        if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone():
            # every database without a version comes from the China-only releases
            c.create_function("cn_region", 1, DEFAULT.region)
            c.execute("ALTER TABLE events ADD COLUMN country TEXT NOT NULL DEFAULT 'cn'")
            c.execute("ALTER TABLE events ADD COLUMN region TEXT")
            c.execute("UPDATE events SET region = cn_region(COALESCE(final_plate, plate))")
            c.execute("ALTER TABLE allowlist RENAME TO allowlist_old")
            c.execute(ALLOWLIST_TABLE)
            c.execute("INSERT INTO allowlist (country, plate, region, label, valid_from, valid_until, created_ts) "
                      "SELECT 'cn', plate, cn_region(plate), label, valid_from, valid_until, created_ts "
                      "FROM allowlist_old")
            c.execute("DROP TABLE allowlist_old")
        for statement in (*SCHEMA.split(";"), ALLOWLIST_TABLE):
            if statement.strip():
                c.execute(statement)
        c.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _tx(self):
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _query(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ audit
    def audit(self, actor: str, action: str, detail: dict | None = None, conn=None) -> None:
        sql = "INSERT INTO audit (ts, actor, action, detail) VALUES (?, ?, ?, ?)"
        args = (iso(now_utc()), actor, action, json.dumps(detail or {}, ensure_ascii=False))
        if conn is not None:
            conn.execute(sql, args)
        else:
            with self._tx() as c:
                c.execute(sql, args)

    def audit_log(self, limit: int = 200) -> list[dict]:
        rows = self._query("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) | {"detail": json.loads(r["detail"] or "{}")} for r in rows]

    # ------------------------------------------------------------------ events
    def add_event(self, result: dict, lane: str = "default", crop_jpeg: bytes | None = None) -> int:
        status = "pending" if result["decision"] == REVIEW else "auto"
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO events (ts, lane, plate, confidence, decision, reason, matched, model_b, frames, "
                "latency_ms, model_version, crop, status, final_action, country, region) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (iso(now_utc()), lane, result["plate"], result["confidence"], result["decision"], result["reason"],
                 result.get("matched_plate"), result.get("model_b"), result.get("frames"), result.get("latency_ms"),
                 result.get("model_version"), crop_jpeg, status, None if status == "pending" else result["decision"],
                 self.profile.code, self.profile.region(result["plate"])))
            return int(cur.lastrowid)

    def get_event(self, event_id: int, with_crop: bool = False) -> dict | None:
        rows = self._query("SELECT * FROM events WHERE id = ?", (event_id,))
        if not rows:
            return None
        d = dict(rows[0])
        if not with_crop:
            d.pop("crop", None)
        return d

    def list_events(self, *, plate: str | None = None, decision: str | None = None, status: str | None = None,
                    lane: str | None = None, since: str | None = None, until: str | None = None,
                    limit: int = 100, offset: int = 0) -> list[dict]:
        where, args = [], []
        if plate:
            # search the bare characters, so that part of a plate is found with or without its gap
            bare = "REPLACE(REPLACE({}, '-', ''), ':', '') LIKE ?"
            where.append(f"({bare.format('plate')} OR {bare.format('final_plate')})")
            p = f"%{self.profile.loose(plate)}%"
            args += [p, p]
        for col, val in (("decision", decision), ("status", status), ("lane", lane)):
            if val:
                where.append(f"{col} = ?")
                args.append(val)
        if since:
            where.append("ts >= ?")
            args.append(since)
        if until:
            where.append("ts <= ?")
            args.append(until)
        sql = f"SELECT {', '.join(EVENT_COLUMNS)} FROM events"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
        return [dict(r) for r in self._query(sql, (*args, max(1, min(limit, 1000)), max(0, offset)))]

    def pending_reviews(self, limit: int = 100) -> list[dict]:
        return self.list_events(status="pending", limit=limit)

    def resolve(self, event_id: int, action: str, operator: str, plate: str | None = None,
                note: str = "") -> dict:
        """An operator decides a pending event (or overrides an automatic one, e.g. a manual open)."""
        action = action.upper()
        if action not in ("OPEN", "DENY"):
            raise ValueError("action must be OPEN or DENY")
        if not operator.strip():
            raise ValueError("operator is required")
        with self._tx() as c:
            row = c.execute("SELECT id, plate, status FROM events WHERE id = ?", (event_id,)).fetchone()
            if row is None:
                raise KeyError(event_id)
            final_plate = self.profile.normalize(plate) if plate else row["plate"]
            c.execute("UPDATE events SET status='resolved', final_action=?, final_plate=?, operator=?, "
                      "resolved_ts=?, note=?, region=? WHERE id=?",
                      (action, final_plate, operator, iso(now_utc()), note, self.profile.region(final_plate), event_id))
            self.audit(operator, "resolve_event", {"event": event_id, "action": action, "plate": final_plate,
                                                   "read_as": row["plate"], "was": row["status"]}, conn=c)
        return self.get_event(event_id)

    def labelled_examples(self, limit: int = 10000) -> list[dict]:
        """Operator-confirmed plates with their crops: the active-learning training set."""
        rows = self._query("SELECT id, plate, final_plate, crop FROM events WHERE status='resolved' "
                           "AND crop IS NOT NULL AND final_plate IS NOT NULL AND country = ? ORDER BY id DESC LIMIT ?",
                           (self.profile.code, limit))
        return [dict(r) for r in rows]

    def stats(self, since: str | None = None) -> dict:
        args = (since,) if since else ()
        where = "WHERE ts >= ?" if since else ""
        rows = self._query(f"SELECT decision, status, COUNT(*) n, AVG(latency_ms) ms FROM events {where} "
                           "GROUP BY decision, status", args)
        total = sum(r["n"] for r in rows)
        by_decision: dict[str, int] = {}
        for r in rows:
            by_decision[r["decision"]] = by_decision.get(r["decision"], 0) + r["n"]
        corrected = self._query("SELECT COUNT(*) n FROM events WHERE status='resolved' AND final_plate != plate"
                                + (" AND ts >= ?" if since else ""), args)[0]["n"]
        review = by_decision.get(REVIEW, 0)
        return {"events": total, "by_decision": by_decision, "pending": sum(r["n"] for r in rows if r["status"] == "pending"),
                "auto_rate": (total - review) / total if total else None, "operator_corrections": corrected}

    # ------------------------------------------------------------------ allowlist
    def allowlist(self, include_expired: bool = True) -> list[dict]:
        rows = [dict(r) for r in self._query("SELECT * FROM allowlist WHERE country = ? ORDER BY plate",
                                                 (self.profile.code,))]
        if include_expired:
            return rows
        return [r for r in rows if _active(r)]

    def active_plates(self, at: datetime | None = None) -> set[str]:
        return {r["plate"] for r in self.allowlist() if _active(r, at)}

    def upsert_plate(self, plate: str, actor: str, label: str = "", valid_from: str | None = None,
                     valid_until: str | None = None) -> dict:
        p = self.profile.check_key(plate)
        for name, ts in (("valid_from", valid_from), ("valid_until", valid_until)):
            if ts:
                try:
                    _norm(ts, end_of_day=True, strict=True)
                except (ValueError, OverflowError):  # an unreadable end date would otherwise never expire
                    raise ValueError(f"{name} must be an ISO date or time, for example 2027-01-31") from None
        with self._tx() as c:
            c.execute("INSERT INTO allowlist (country, plate, region, label, valid_from, valid_until, created_ts) "
                      "VALUES (?,?,?,?,?,?,?) "
                      "ON CONFLICT(country, plate) DO UPDATE SET label=excluded.label, valid_from=excluded.valid_from, "
                      "valid_until=excluded.valid_until",
                      (self.profile.code, p, self.profile.region(p), label, valid_from, valid_until, iso(now_utc())))
            self.audit(actor, "allowlist_upsert", {"plate": p, "label": label, "valid_from": valid_from,
                                                   "valid_until": valid_until}, conn=c)
        return {"plate": p, "label": label, "valid_from": valid_from, "valid_until": valid_until}

    def remove_plate(self, plate: str, actor: str) -> bool:
        p = self.profile.normalize(plate)
        with self._tx() as c:
            n = c.execute("DELETE FROM allowlist WHERE country = ? AND plate = ?", (self.profile.code, p)).rowcount
            if n:
                self.audit(actor, "allowlist_remove", {"plate": p}, conn=c)
        return bool(n)

    def replace_allowlist(self, plates: set[str], actor: str) -> int:
        plates = {self.profile.check_key(p) for p in plates}      # all or nothing: one bad plate changes nothing
        with self._tx() as c:
            c.execute("DELETE FROM allowlist WHERE country = ?", (self.profile.code,))
            for p in sorted(plates):
                c.execute("INSERT INTO allowlist (country, plate, region, label, created_ts) VALUES (?, ?, ?, '', ?)",
                          (self.profile.code, p, self.profile.region(p), iso(now_utc())))
            self.audit(actor, "allowlist_replace", {"count": len(plates)}, conn=c)
        return len(plates)

    # ------------------------------------------------------------------ retention
    def erase_plate(self, plate: str, actor: str, include_allowlist: bool = False) -> dict:
        """Delete all events of a plate and mask it wherever else it is mentioned. The audit entry
        records that an erasure happened and how much was deleted, not which plate.

        Where the gap or state belongs to the plate, reads that lack it could be this car or another one.
        They are kept, and `similar_events` lists them for a person to check."""
        p = self.profile.normalize(plate)
        if not p:
            raise ValueError("empty plate")
        similar = None
        if self.profile.strict_keys:
            rows = self._query("SELECT id, plate, final_plate FROM events")
            exact = {r["id"] for r in rows if p in (r["plate"], r["final_plate"])}
            similar = [r["id"] for r in rows if r["id"] not in exact and
                       any(x and self.profile.confusable(x, p) for x in (r["plate"], r["final_plate"]))]
            if not exact:
                self.profile.check_key(p)      # a mistyped plate must not look like a finished erasure
        mask = "[erased]"
        with self._tx() as c:
            n = c.execute("DELETE FROM events WHERE plate = ? OR final_plate = ?", (p, p)).rowcount
            # other cars' events can name this plate: as a near match, as Model B's reading, or in a text
            c.execute("UPDATE events SET matched = NULL WHERE matched = ?", (p,))
            c.execute("UPDATE events SET model_b = NULL WHERE model_b = ?", (p,))
            c.create_function("mask_plate", 1, lambda text: _mask(text, p, mask))
            c.execute("UPDATE events SET reason = mask_plate(reason), note = mask_plate(note) "
                      "WHERE reason != mask_plate(reason) OR note != mask_plate(note)")
            listed = 0
            if include_allowlist:
                listed = c.execute("DELETE FROM allowlist WHERE plate = ?", (p,)).rowcount
            c.execute("UPDATE allowlist SET label = mask_plate(label) WHERE label != mask_plate(label)")
            # only the fields that hold plates or free text: the action and the event number must survive
            for row in c.execute("SELECT id, detail FROM audit").fetchall():
                old = json.loads(row["detail"] or "{}")
                new = {k: _mask(v, p, mask) if k in ("plate", "read_as", "label") else v for k, v in old.items()}
                if new != old:
                    c.execute("UPDATE audit SET detail = ? WHERE id = ?",
                              (json.dumps(new, ensure_ascii=False), row["id"]))
            out = {"events_deleted": n, "allowlist_deleted": listed}
            self.audit(actor, "erase_plate", out, conn=c)
        out |= {"traces_removed": self._rebuild_file()}
        return out if similar is None else out | {"similar_events": similar}

    def purge(self, retention_days: int, actor: str = "system", audit_days: int | None = None) -> int:
        cutoff = iso(now_utc() - timedelta(days=retention_days))
        with self._tx() as c:
            n = c.execute("DELETE FROM events WHERE ts < ? AND status != 'pending'", (cutoff,)).rowcount
            if n:
                self.audit(actor, "retention_purge", {"deleted": n, "before": cutoff}, conn=c)
            if audit_days:   # audit details name plates too
                c.execute("DELETE FROM audit WHERE ts < ?", (iso(now_utc() - timedelta(days=audit_days)),))
        self._truncate_wal()
        return n

    def _rebuild_file(self) -> bool:
        """secure_delete misses old copies in the unused part of index pages; only a rebuild removes them.
        False if another process kept the database busy: the rows are gone, but repeat the request later."""
        try:
            self._query("VACUUM")
            busy = self._query("PRAGMA wal_checkpoint(TRUNCATE)")[0][0]
            return not busy
        except sqlite3.OperationalError:
            return False

    def _truncate_wal(self) -> None:
        """Deleted rows live on in the write-ahead log until it is truncated. If the other process is
        reading right now, SQLite skips this and the hourly purge tries again."""
        self._query("PRAGMA wal_checkpoint(TRUNCATE)")


def _mask(text: str | None, plate: str, mask: str) -> str | None:
    """Replace `plate` in free text, also when typed with separators or in lower case, but never as part
    of a longer plate."""
    if not text:
        return text
    # a gap or a state colon must be there in the text too: without it, the text may mean another car
    parts = [rf"[{SEPARATORS}]*".join(map(re.escape, part)) for part in re.split(f"[{GAP}:]", plate)]
    body = (r"\s*:\s*" if ":" in plate else rf"[{SEPARATORS}]+").join(parts)
    word = "A-Za-z0-9ÄÖÜäöüĐđ"
    return re.sub(rf"(?<![{word}]){body}(?![{word}])", mask, text, flags=re.IGNORECASE)


def _active(row: dict, at: datetime | None = None) -> bool:
    t = iso(at or now_utc())
    if row.get("valid_from") and t < _norm(row["valid_from"], end_of_day=False):
        return False
    if row.get("valid_until") and t > _norm(row["valid_until"], end_of_day=True):
        return False
    return True


def _norm(ts: str, end_of_day: bool, strict: bool = False) -> str:
    """Accept '2026-12-31' or a full ISO time; compare as UTC ISO strings. A bare date means the
    start of that day for valid_from and its end for valid_until."""
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        if strict:
            raise
        return ts
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if end_of_day and _is_bare_date(ts):
        dt = dt.replace(hour=23, minute=59, second=59)
    return iso(dt)


def _is_bare_date(ts: str) -> bool:
    try:
        date.fromisoformat(ts)
        return True
    except ValueError:
        return False
