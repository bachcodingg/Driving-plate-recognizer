"""On-premise event store (SQLite): gate events, review queue, allowlist and audit trail.

SQLite keeps the product a single box with no database server. WAL mode lets the API and the
console read and write at the same time. Every change an operator makes (resolving a review,
editing the allowlist, a manual open) goes to the audit table with who did it and when.

Privacy: plate crops are stored only if enabled, and `purge` deletes events and crops older than the
retention period (run it daily; the API does it on start-up and every hour).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .gate import REVIEW, normalize_plate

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
    note TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS ix_events_plate ON events(plate);
CREATE INDEX IF NOT EXISTS ix_events_status ON events(status);
CREATE TABLE IF NOT EXISTS allowlist (
    plate TEXT PRIMARY KEY,
    label TEXT,
    valid_from TEXT,
    valid_until TEXT,
    created_ts TEXT NOT NULL
);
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
                 "note")


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # one shared connection; sqlite3 serialises access with the lock below
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)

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
                "latency_ms, model_version, crop, status, final_action) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (iso(now_utc()), lane, result["plate"], result["confidence"], result["decision"], result["reason"],
                 result.get("matched_plate"), result.get("model_b"), result.get("frames"), result.get("latency_ms"),
                 result.get("model_version"), crop_jpeg, status, None if status == "pending" else result["decision"]))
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
            where.append("(plate LIKE ? OR final_plate LIKE ?)")
            p = f"%{normalize_plate(plate)}%"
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
            final_plate = normalize_plate(plate) if plate else row["plate"]
            c.execute("UPDATE events SET status='resolved', final_action=?, final_plate=?, operator=?, "
                      "resolved_ts=?, note=? WHERE id=?",
                      (action, final_plate, operator, iso(now_utc()), note, event_id))
            self.audit(operator, "resolve_event", {"event": event_id, "action": action, "plate": final_plate,
                                                   "read_as": row["plate"], "was": row["status"]}, conn=c)
        return self.get_event(event_id)

    def labelled_examples(self, limit: int = 10000) -> list[dict]:
        """Operator-confirmed plates with their crops: the active-learning training set."""
        rows = self._query("SELECT id, plate, final_plate, crop FROM events WHERE status='resolved' "
                           "AND crop IS NOT NULL AND final_plate IS NOT NULL ORDER BY id DESC LIMIT ?", (limit,))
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
        rows = [dict(r) for r in self._query("SELECT * FROM allowlist ORDER BY plate")]
        if include_expired:
            return rows
        return [r for r in rows if _active(r)]

    def active_plates(self, at: datetime | None = None) -> set[str]:
        return {r["plate"] for r in self.allowlist() if _active(r, at)}

    def upsert_plate(self, plate: str, actor: str, label: str = "", valid_from: str | None = None,
                     valid_until: str | None = None) -> dict:
        p = normalize_plate(plate)
        if not p:
            raise ValueError("empty plate")
        with self._tx() as c:
            c.execute("INSERT INTO allowlist (plate, label, valid_from, valid_until, created_ts) VALUES (?,?,?,?,?) "
                      "ON CONFLICT(plate) DO UPDATE SET label=excluded.label, valid_from=excluded.valid_from, "
                      "valid_until=excluded.valid_until",
                      (p, label, valid_from, valid_until, iso(now_utc())))
            self.audit(actor, "allowlist_upsert", {"plate": p, "label": label, "valid_from": valid_from,
                                                   "valid_until": valid_until}, conn=c)
        return {"plate": p, "label": label, "valid_from": valid_from, "valid_until": valid_until}

    def remove_plate(self, plate: str, actor: str) -> bool:
        p = normalize_plate(plate)
        with self._tx() as c:
            n = c.execute("DELETE FROM allowlist WHERE plate = ?", (p,)).rowcount
            if n:
                self.audit(actor, "allowlist_remove", {"plate": p}, conn=c)
        return bool(n)

    def replace_allowlist(self, plates: set[str], actor: str) -> int:
        with self._tx() as c:
            c.execute("DELETE FROM allowlist")
            for p in sorted(plates):
                c.execute("INSERT INTO allowlist (plate, label, created_ts) VALUES (?, '', ?)", (p, iso(now_utc())))
            self.audit(actor, "allowlist_replace", {"count": len(plates)}, conn=c)
        return len(plates)

    # ------------------------------------------------------------------ retention
    def purge(self, retention_days: int, actor: str = "system") -> int:
        cutoff = iso(now_utc() - timedelta(days=retention_days))
        with self._tx() as c:
            n = c.execute("DELETE FROM events WHERE ts < ? AND status != 'pending'", (cutoff,)).rowcount
            if n:
                self.audit(actor, "retention_purge", {"deleted": n, "before": cutoff}, conn=c)
        return n


def _active(row: dict, at: datetime | None = None) -> bool:
    t = iso(at or now_utc())
    if row.get("valid_from") and t < _norm(row["valid_from"], end_of_day=False):
        return False
    if row.get("valid_until") and t > _norm(row["valid_until"], end_of_day=True):
        return False
    return True


def _norm(ts: str, end_of_day: bool) -> str:
    """Accept '2026-12-31' or a full ISO time; compare as UTC ISO strings. A bare date means the
    start of that day for valid_from and its end for valid_until."""
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return ts
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if len(ts) == 10 and end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59)
    return iso(dt)
