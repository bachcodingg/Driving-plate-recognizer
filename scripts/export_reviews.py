"""Export operator-confirmed reads from the event store as training data (active learning).

    python scripts/export_reviews.py [--db var/plate_events.sqlite3] [--out data/reviews]

Every event an operator resolved, with a stored crop and a valid plate, becomes one example:
data/reviews/<event id>.jpg (the 160 x 48 warped crop) plus a row in data/reviews/labels.csv.
`python -m src.train.finetune crnn` picks these up automatically, so the reads the model got wrong
on site are exactly what it trains on next.

Only export with the site operator's consent and within the agreed retention period: the crops are
personal data. The export skips events whose plate the operator left unconfirmed.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.countries import get_profile  # noqa: E402
from src.settings import get_settings  # noqa: E402
from src.store import Store  # noqa: E402


def export(db: Path, out: Path, country: str = "cn") -> int:
    store = Store(db, get_profile(country))
    out.mkdir(parents=True, exist_ok=True)
    labels = out / "labels.csv"
    known = set()
    if labels.exists():
        with open(labels, encoding="utf-8") as f:
            known = {r["path"] for r in csv.DictReader(f)}
    new = 0
    with open(labels, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not known:
            w.writerow(["path", "text", "read_as", "event_id"])
        for e in store.labelled_examples():
            name = f"{e['id']}.jpg"
            if name in known or not store.profile.valid(e["final_plate"]):
                continue
            (out / name).write_bytes(e["crop"])
            w.writerow([name, e["final_plate"], e["plate"], e["id"]])
            new += 1
    return new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", type=Path, default=get_settings().db_path)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "reviews")
    a = ap.parse_args()
    print(f"exported {export(a.db, a.out, get_settings().country)} new examples to {a.out}")


if __name__ == "__main__":
    main()
