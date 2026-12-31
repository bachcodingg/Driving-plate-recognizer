"""Write weights/<country>/manifest.json: the SHA-256 of every model file, a release version and its metrics.

    python scripts/make_manifest.py --version 1.0.0 [--country de] [--metrics reports/results/holdout/summary.json]

Run it after every training or calibration change. The product refuses to load weights that do
not match the manifest (PLATE_VERIFY_WEIGHTS=1, the default for the API and Docker image).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import manifest  # noqa: E402
from src.countries import PROFILES  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--country", choices=sorted(PROFILES), default="cn", help="whose plates the release reads")
    ap.add_argument("--weights", type=Path, help="release folder; default weights/<country>")
    ap.add_argument("--version", required=True)
    ap.add_argument("--metrics", type=Path, help="JSON file with the release metrics")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    a.weights = a.weights or ROOT / "weights" / a.country
    metrics = json.loads(a.metrics.read_text(encoding="utf-8")) if a.metrics else {}
    m = manifest.build(a.weights, a.version, metrics, a.notes, a.country)
    (a.weights / manifest.MANIFEST).write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{a.weights / manifest.MANIFEST}: version {a.version}, {len(m['files'])} files")


if __name__ == "__main__":
    main()
