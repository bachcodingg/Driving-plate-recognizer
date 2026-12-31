"""Check that a code change did not change a single read of a release.

    python scripts/check_identical.py --reference build/rc2/holdout/predictions.csv [--workers 2] [--limit 20]

Reads the holdout with the current code and the release weights and compares every plate, confidence,
validity and gate decision with the saved reads of the same release. It compares outputs only: nothing
may be tuned with it. Exit code 1 on any difference. The full set takes 15 to 30 minutes on a laptop CPU;
--limit reads that many photos per condition instead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import manifest  # noqa: E402
from src.eval.release import at_threshold, run  # noqa: E402


def compare(new: pd.DataFrame, ref: pd.DataFrame, threshold: float, tolerance: float = 0.0) -> dict:
    ref = ref.set_index("path").loc[new["path"]].reset_index()
    diff = (new["conf"] - ref["conf"]).abs()
    changed = {"plate": int((new["pred"] != ref["pred"]).sum()),
               "valid format": int((new["valid"] != ref["valid"]).sum()),
               "plausible region": int((new["plausible"] != ref["plausible"]).sum()),
               "automatic decision": int((at_threshold(new, threshold) != at_threshold(ref, threshold)).sum()),
               "confidence": int((diff > tolerance).sum())}
    return {"photos": len(new), "changed": changed, "largest confidence difference": float(diff.max()),
            "identical": not any(changed.values())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", type=Path, required=True, help="predictions.csv of the same release")
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "cn")
    ap.add_argument("--workers", type=int, default=2, help="about 2 GB of memory each")
    ap.add_argument("--limit", type=int, help="photos per condition (quick check)")
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="allowed difference in confidence; another processor rounds differently. Plates and "
                         "decisions must be identical in any case")
    ap.add_argument("--out", type=Path, help="write the result as JSON")
    a = ap.parse_args()
    release = manifest.verify(a.weights)
    cal = json.loads((a.weights / "calibration.json").read_text(encoding="utf-8"))
    new = run(a.weights, "product_holdout", cal["tta"], a.limit, workers=a.workers, backend="onnx",
              loc_zoom=cal.get("loc_zoom"))
    res = {"release": release["version"], "reference_sha256": hashlib.sha256(a.reference.read_bytes()).hexdigest()}
    res |= compare(new, pd.read_csv(a.reference, keep_default_na=False), cal["threshold"], a.tolerance)
    print(json.dumps(res, indent=2))
    if a.out:
        a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    sys.exit(0 if res["identical"] else 1)


if __name__ == "__main__":
    main()
