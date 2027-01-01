"""Put trained models together as a release folder that the gate can load.

    python scripts/build_release.py --country de --reader build/de/crnn.pt --detector build/detector/detector.pt \
        --version 0.1.0-preview --out build/release/de

Exports both models to ONNX and writes the manifest. There is no confidence threshold unless one is given
with --calibration, and without it the gate never opens: every read goes to review.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import manifest  # noqa: E402
from src.countries import PROFILES  # noqa: E402
from src.onnx_backend import export  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def build(country: str, reader: Path, detector: Path, version: str, out: Path, min_score: float | None = None,
          calibration: Path | None = None) -> dict:
    import torch

    cfg = load_config(ROOT / "config.yaml", [f"country={country}"])
    trained = torch.load(reader, map_location="cpu", weights_only=True)["config"]["preprocess"]
    for key in ("crop_size", "mean", "std"):
        if list(trained[key]) != list(cfg["preprocess"][key]):
            raise SystemExit(f"{reader} was trained with another {key} than config.yaml has")
    if min_score is None:          # chosen on the validation photos at the end of the detector training
        min_score = torch.load(detector, map_location="cpu", weights_only=True).get("val", {}).get("threshold", 0.5)
    if (out / manifest.MANIFEST).exists():
        raise SystemExit(f"{out} already holds a release. Choose another folder.")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(reader, out / "crnn.pt")
    shutil.copyfile(detector, out / "detector.pt")
    cal = json.loads(calibration.read_text(encoding="utf-8")) if calibration else {}
    cal["detector_min_score"] = round(float(min_score), 4)
    (out / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8", newline="\n")
    export(out, cfg)
    notes = "" if "threshold" in cal else "Preview: no confidence threshold, every read goes to review."
    m = manifest.build(out, version, notes=notes, country=country)
    (out / manifest.MANIFEST).write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8", newline="\n")
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--country", choices=sorted(PROFILES), required=True)
    ap.add_argument("--reader", type=Path, required=True)
    ap.add_argument("--detector", type=Path, required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-score", type=float,
                    help="detections below are no plate (default: the value stored with the detector)")
    ap.add_argument("--calibration", type=Path, help='JSON with the "threshold" of the reader')
    a = ap.parse_args()
    m = build(a.country, a.reader, a.detector, a.version, a.out, a.min_score, a.calibration)
    print(f"{a.out}: {a.country} {m['version']}, {len(m['files'])} files. {m['notes']}")


if __name__ == "__main__":
    main()
