"""Build the submission archive Group21_LicensePlateRecognition.zip.

    python scripts/make_submission_zip.py [--video path/to/demo.mp4] [--out ../Group21_LicensePlateRecognition.zip]

The archive holds every file git tracks (code, README with the dataset instructions, split CSVs,
trained weights, results, figures and reports/report.pdf), taken from the working tree. Untracked
and ignored files are never included: no CCPD images, no data/, no runs/, no local notes. The demo
video, if given, goes in as video/<file name>.
"""
from __future__ import annotations

import argparse
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "Group21_LicensePlateRecognition"


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", type=Path, help="demo video to add under video/")
    ap.add_argument("--out", type=Path, default=ROOT.parent / f"{NAME}.zip")
    args = ap.parse_args()

    if not (ROOT / "reports" / "report.pdf").exists():
        raise SystemExit("reports/report.pdf is missing: run scripts/build_report.py first")
    if args.video and not args.video.is_file():
        raise SystemExit(f"video not found: {args.video}")

    files = tracked_files()
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            src = ROOT / rel
            if src.is_file():  # a tracked file deleted in the working tree is skipped
                z.write(src, f"{NAME}/{rel}")
        if args.video:
            z.write(args.video, f"{NAME}/video/{args.video.name}", compress_type=zipfile.ZIP_STORED)

    size = args.out.stat().st_size / 2**20
    print(f"{args.out} ({len(files)} files{', with video' if args.video else ', no video yet'}, {size:.1f} MB)")


if __name__ == "__main__":
    main()
