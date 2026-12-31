"""Download the openly licensed photos used for Germany, with their licences and authors.

    python scripts/fetch_open_data.py openimages     # 5.5 GB of traffic, 2.5 GB on disk
    python scripts/fetch_open_data.py zenodo         # 3 MB
    python scripts/fetch_open_data.py font           # the German plate typeface, 0.1 MB

Open Images V7: the photos listed for the class "Vehicle registration plate". Boxes: Google, CC BY 4.0.
Photos: listed as CC BY 2.0, author and licence of each one go to data/openimages/credits.csv. Google
does not guarantee the licence of a photo, so check the original page before showing one in public.
Zenodo 3967850 (Adaptant Solutions): cropped plates, CC BY 4.0.
Font GL-Nummernschild (Gutenberg Labo): M+ licence, see the text inside the archives.

The photos show real plates, so they are personal data: they stay in data/ (never committed). Files
that are already there are not downloaded again.
"""
from __future__ import annotations

import argparse
import csv
import io
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OI = ROOT / "data" / "openimages"
LISTS = "https://storage.googleapis.com/openimages/"
PHOTOS = "https://open-images-dataset.s3.amazonaws.com/"
PLATE = b"/m/01jfm_"
BOXES = {"train": "v6/oidv6-train-annotations-bbox.csv", "validation": "v5/validation-annotations-bbox.csv",
         "test": "v5/test-annotations-bbox.csv"}
INFO = {"train": "2018_04/train/train-images-boxable-with-rotation.csv",
        "validation": "2018_04/validation/validation-images-with-rotation.csv",
        "test": "2018_04/test/test-images-with-rotation.csv"}
ZENODO = "https://zenodo.org/api/records/3967850/files/eu-license-plates-0.0.1.zip/content"
FONTS = ("https://fontlibrary.org/assets/downloads/gl-nummernschild-eng/4f3e5cf8cee170d2f8417523fc1cd592/"
         "gl-nummernschild-eng.zip",
         "https://fontlibrary.org/assets/downloads/gl-nummernschild-mtl/f6525b337f23f1b7c67953ebc35c6504/"
         "gl-nummernschild-mtl.zip")


def _open(url: str, headers: dict | None = None):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=120)


def filter_list(url: str, keep, parts: int = 12) -> list[bytes]:
    """The header and every line of a huge remote CSV for which keep(line) is true, without storing the file."""
    with _open(url, {"Range": "bytes=0-4095"}) as r:
        size = int(r.headers["Content-Range"].rpartition("/")[2])
        header = r.read().split(b"\n", 1)[0]
    step = size // parts + 1

    def part(i: int) -> list[bytes]:
        # a line belongs to the part in which it starts
        start, end = i * step, min((i + 1) * step, size)
        out, pos = [], max(start - 1, 0)
        with _open(url, {"Range": f"bytes={pos}-{size - 1}"}) as r:
            if start:
                pos += len(r.readline())
            while pos < end:
                line = r.readline()
                if not line:
                    break
                pos += len(line)
                if keep(line):
                    out.append(line.rstrip(b"\r\n"))
        return out

    with ThreadPoolExecutor(parts) as pool:
        rows = [x for p in pool.map(part, range(parts)) for x in p]
    return [header] + [r for r in rows if r != header]


def openimages(workers: int = 32, labels: Path | None = None) -> None:
    """All photos with a plate, or only those named in a labels file."""
    OI.mkdir(parents=True, exist_ok=True)
    ids: dict[str, str] = {}
    for split, name in BOXES.items():
        path = OI / f"boxes_{split}.csv"
        if not path.exists():
            path.write_bytes(b"\n".join(filter_list(LISTS + name, lambda x: PLATE in x)) + b"\n")
        with open(path, encoding="utf-8") as f:
            ids |= {r["ImageID"]: split for r in csv.DictReader(f)}
        print(f"{split}: {sum(s == split for s in ids.values())} photos with plates", flush=True)

    credits = OI / "credits.csv"
    if not credits.exists():
        wanted = {i.encode() for i in ids}
        rows = []
        for split, name in INFO.items():
            lines = filter_list(LISTS + name, lambda x: x[:16] in wanted)
            rows += [{"split": split, **r} for r in csv.DictReader(io.StringIO(b"\n".join(lines).decode("utf-8")))]
        cols = ["split", "ImageID", "OriginalLandingURL", "License", "Author", "AuthorProfileURL", "Title", "Rotation"]
        with open(credits, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"credits for {len(rows)} photos", flush=True)

    if labels:
        with open(labels, encoding="utf-8") as f:
            wanted_paths = {Path(r["path"]) for r in csv.DictReader(f) if "openimages" in r["path"]}
        ids = {p.stem: p.parent.name for p in wanted_paths}

    def photo(item: tuple[str, str]) -> str | None:
        name, split = item
        path = OI / split / f"{name}.jpg"
        if path.exists():
            return None
        path.parent.mkdir(exist_ok=True)
        for _ in range(3):
            try:
                with _open(f"{PHOTOS}{split}/{name}.jpg") as r:
                    data = r.read()
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(path)
                return None
            except OSError as e:
                error = str(e)
        return f"{name}: {error}"

    with ThreadPoolExecutor(workers) as pool:
        failed = [x for x in pool.map(photo, ids.items()) if x]
    print(f"{len(ids) - len(failed)} photos in {OI}; {len(failed)} failed {failed[:3]}")


def unpack(url: str, out: Path) -> None:
    done = out / f".{url.split('/')[-2]}.done"            # each address has its own folder name
    if done.exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    with _open(url) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
        z.extractall(out)          # zipfile strips absolute paths and ".."
        print(f"{out}: {len(z.namelist())} entries")
    done.touch()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["openimages", "zenodo", "font"])
    ap.add_argument("--labels", type=Path, help="openimages: only the photos named in this labels file")
    a = ap.parse_args()
    if a.what == "openimages":
        openimages(labels=a.labels)
    elif a.what == "zenodo":
        unpack(ZENODO, ROOT / "data" / "zenodo_eu")
    else:
        for url in FONTS:
            unpack(url, ROOT / "app" / "fonts" / "gl-nummernschild")


if __name__ == "__main__":
    main()
