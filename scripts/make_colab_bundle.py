"""Pack what notebooks/finetune_colab.ipynb needs into build/colab/plate_colab.zip.

Contents: the half-size LocNet training cache, the product_calib images, and the saved training
state (if any). No holdout or course test images are included.

    python scripts/make_colab_bundle.py
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    from src.train.finetune import DATA, SPLITS, loc_cache_path

    train = pd.read_csv(SPLITS / "product_train.csv")["path"]
    calib = pd.read_csv(SPLITS / "product_calib.csv")["path"]
    files = [loc_cache_path(p) for p in train] + [DATA / p for p in calib]
    missing = [f for f in files if not f.exists()]
    if missing:
        sys.exit(f"{len(missing)} files missing, e.g. {missing[0]}; run `python -m src.train.finetune loccache`")
    state = ROOT / "build" / "release" / "locnet_resume.pt"
    if state.exists():
        files.append(state)
    out = ROOT / "build" / "colab" / "plate_colab.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:      # JPEGs do not compress further
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    tmp.replace(out)
    print(f"{out}: {len(files)} files, {out.stat().st_size / 2**30:.2f} GB, training state: {state.exists()}")


if __name__ == "__main__":
    main()
