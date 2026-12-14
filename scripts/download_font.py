"""Download Noto Sans SC (SIL Open Font License) into app/fonts/.

    python scripts/download_font.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path
"""the exact link""" 
URL = "https://github.com/notofonts/noto-cjk/raw/main/Sans/SubsetOTF/SC/NotoSansSC-Regular.otf"
DEST = Path(__file__).resolve().parents[1] / "app" / "fonts" / "NotoSansSC-Regular.otf"


def main() -> None:
    if DEST.exists():
        print(f"{DEST} already present")
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    try:
        urllib.request.urlretrieve(URL, DEST)
    except OSError as exc:
        sys.exit(f"download failed: {exc}. Download the font manually to {DEST}")
    print(f"saved {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
