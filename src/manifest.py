"""Model release manifest: which weight files make up a release, their SHA-256, and its metrics.

Loading a checkpoint or a joblib file can run code if the file was tampered with (pickle). Before
the reader loads anything it checks every file against the manifest.json next to it, so a swapped or
corrupted file is refused instead of executed. Build the manifest with scripts/make_manifest.py.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

MANIFEST = "manifest.json"
MODEL_FILES = ("locnet.pt", "crnn.pt", "locnet.onnx", "crnn.onnx", "hog_svm.joblib", "thresholds.json",
               "calibration.json", "detector.pt", "detector.onnx")


class ManifestError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(weights_dir: Path, version: str, metrics: dict | None = None, notes: str = "",
          country: str = "cn") -> dict:
    files = {name: {"sha256": sha256(weights_dir / name), "bytes": (weights_dir / name).stat().st_size}
             for name in MODEL_FILES if (weights_dir / name).exists()}
    return {"version": version, "country": country, "files": files, "metrics": metrics or {}, "notes": notes}


def load(weights_dir: Path) -> dict | None:
    p = Path(weights_dir) / MANIFEST
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def verify(weights_dir: Path, required: bool = True) -> dict | None:
    """Check every model file present against the manifest. Raises ManifestError on a mismatch,
    on a model file the manifest does not list, or (if required) when there is no manifest."""
    weights_dir = Path(weights_dir)
    m = load(weights_dir)
    if m is None:
        if required:
            raise ManifestError(f"{weights_dir / MANIFEST} not found: this country has no release yet, or run "
                                "scripts/make_manifest.py "
                                "or set PLATE_VERIFY_WEIGHTS=0 for development")
        return None
    for name in MODEL_FILES:
        p = weights_dir / name
        if not p.exists():
            continue
        entry = m["files"].get(name)
        if entry is None:
            raise ManifestError(f"{name} is not listed in the manifest")
        if sha256(p) != entry["sha256"]:
            raise ManifestError(f"{name} does not match its SHA-256 in the manifest (tampered or corrupted)")
    return m
