"""Find real plates that are worth labelling, let a person read them, and add them to the labels file.

    python -m src.data.label_queue find  --private <drive>/private --detector detector.pt --reader crnn_de.pt
    python -m src.data.label_queue apply --private <drive>/private
    show("<drive>/private")            # in a notebook: the labelling form

Files in the private folder (they name real cars, never share them):
    label_queue/queue.csv, label_queue/images/    what is to be read
    label_queue/answers.csv                       every answer, saved at once; the last one counts
    label_queue/labels_before.csv                 the labels file as it was
    labels.csv                                    always made from labels_before.csv and the answers

The groups keep the measurements honest. The detector is trained on the Open Images photos "train", so new
plates from there are for training only; those from the other photos go to "dev" or "final". A car stays in
one group, and a car of the old test is not used again.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..countries import CountryProfile, get_profile
from ..utils.config import REPO_ROOT

COLUMNS = ["source", "group", "path", "x1", "y1", "x2", "y2", "text"]
NOT_GERMAN, UNREADABLE = "(not german)", "(unreadable)"
GERMAN = "(german)"              # sorted, but not typed yet
PAGE = 20


def blue_band(crop: np.ndarray) -> float:
    """Share of blue pixels at the left edge of a straightened RGB plate: the EU band."""
    edge = crop[4:-4, :max(4, crop.shape[1] // 10)].astype(int)
    r, g, b = edge[..., 0], edge[..., 1], edge[..., 2]
    return float(((b > r + 25) & (b > g + 10)).mean())


def whiteness(crop: np.ndarray) -> float:
    """Blue against red in the bright part of a straightened RGB plate: about 1 if white, near 0 if yellow."""
    body = crop[8:-8, 24:-8].reshape(-1, 3).astype(int)
    light = body.sum(1)
    r, _, b = body[light >= np.percentile(light, 60)].mean(0)
    return float(b / max(r, 1))


def may_be_german(blue: float, white: float, confidence: float) -> bool:
    """Loose on purpose: keeps all 61 development plates, and about one in five plates of other photos."""
    return blue >= 0.2 and white >= 0.7 and confidence >= 0.05


def picture(img: np.ndarray, box, width: int = 760) -> np.ndarray:
    """The plate with its surroundings, large enough to read."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    m = 0.35 * (x2 - x1)
    a, b, c, d = int(max(x1 - m, 0)), int(max(y1 - m, 0)), int(min(x2 + m, w)) + 1, int(min(y2 + m, h)) + 1
    part = img[b:d, a:c]
    s = width / max(part.shape[1], 1)
    return cv2.resize(part, (width, max(1, round(part.shape[0] * s))), interpolation=cv2.INTER_CUBIC)


def find(private: Path, detector_path: Path, reader_path: Path, limit: int = 1000, min_width: float = 45,
         min_score: float = 0.3, root: Path = REPO_ROOT,
         splits: tuple[str, ...] = ("validation", "test", "train")) -> pd.DataFrame:
    """Old labels to check, and new plates that may be German."""
    import torch

    from ..eval.real_plates import load, read
    from ..models.detector import detect, load_detector
    from .dataset import load_image
    from .warp import crops_for_reading, warp_plate

    profile = get_profile("de")
    folder = private / "label_queue"
    (folder / "images").mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(private / "labels.csv", dtype={"text": str})
    rows = []
    for r in old.itertuples():
        img = load_image(root / r.path)
        box = (0, 0, img.shape[1], img.shape[0]) if pd.isna(r.x1) else (r.x1, r.y1, r.x2, r.y2)
        name = f"old_{r.Index:04d}"
        save(folder / "images" / f"{name}.jpg", picture(img, box))
        rows.append({"id": name, "source": r.source, "path": r.path, "x1": r.x1, "y1": r.y1, "x2": r.x2, "y2": r.y2,
                     "known": r.text})
    print(f"{len(rows)} plates with a label to check", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector, (reader, cfg) = load_detector(detector_path, device), load(reader_path, "de")
    size, known = tuple(cfg["preprocess"]["crop_size"]), set(old.path)
    found, crops = [], []
    photos = [p for s in splits for p in sorted((root / "data/openimages" / s).glob("*.jpg"))]
    photos = [p for p in photos if p.relative_to(root).as_posix() not in known]
    t0 = time.time()
    for n, path in enumerate(photos, 1):
        img = load_image(path)
        for d in detect(detector, img, min_score):
            if d.box[2] - d.box[0] < min_width:
                continue
            cuts = crops_for_reading(img, d.corners, size, profile)
            flat = warp_plate(img, d.corners, size)
            found.append((path, d.box, blue_band(flat), whiteness(flat), len(cuts)))
            crops += cuts
        if n % 500 == 0:
            print(f"{n} of {len(photos)} photos, {len(found)} plates ({time.time() - t0:.0f}s)", flush=True)
    reads = iter(read(reader, cfg, crops, profile))
    sure = [max(next(reads)[1] for _ in range(n)) for *_, n in found]
    chosen = [f for f, c in zip(found, sure) if may_be_german(f[2], f[3], c)]
    # measuring needs new plates most, so those photos come first; inside each part the order is random
    order = np.random.default_rng(0).permutation(len(chosen))
    chosen = sorted((chosen[i] for i in order), key=lambda f: f[0].parent.name == "train")[:limit]
    for i, (path, box, *_rest) in enumerate(chosen):
        name = f"new_{i:04d}"
        save(folder / "images" / f"{name}.jpg", picture(load_image(path), box))
        rows.append({"id": name, "source": "openimages", "path": path.relative_to(root).as_posix(),
                     **dict(zip(("x1", "y1", "x2", "y2"), (round(float(v), 1) for v in box))), "known": ""})
    shutil.copyfile(private / "labels.csv", folder / "labels_before.csv")
    queue = pd.DataFrame(rows)
    queue.to_csv(folder / "queue.csv", index=False)           # last: with this file the queue is complete
    print(f"{len(found)} plates found, {len(chosen)} new ones to sort")
    return queue


def save(path: Path, img: np.ndarray) -> None:
    path.write_bytes(cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())


# ---------------------------------------------------------------- answers
def read_queue(private: Path) -> pd.DataFrame:
    path = private / "label_queue" / "queue.csv"
    if not path.exists():
        raise SystemExit("There is nothing to label yet: run week 10 first.")
    return pd.read_csv(path, dtype={"known": str}).fillna({"known": ""})


def read_answers(private: Path) -> dict[str, str]:
    path = private / "label_queue" / "answers.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["id"]: r["answer"] for r in csv.DictReader(f)}


def to_sort(queue: pd.DataFrame, answers: dict[str, str]) -> pd.DataFrame:
    """New plates nobody has looked at yet."""
    return queue[queue.id.str.startswith("new_") & ~queue.id.isin(answers)]


def to_type(queue: pd.DataFrame, answers: dict[str, str]) -> pd.DataFrame:
    """Plates whose text is missing, or an old label that nobody has checked."""
    return queue[[answers.get(i, GERMAN) == GERMAN for i in queue.id]]


def answer(private: Path, name: str, text: str) -> None:
    path = private / "label_queue" / "answers.csv"
    new = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["id", "answer", "time"])
        w.writerow([name, text, time.strftime("%Y-%m-%d %H:%M:%S")])
        f.flush()
        os.fsync(f.fileno())


def check_text(text: str, profile: CountryProfile) -> str:
    key = profile.normalize(text)
    if not profile.valid(key):
        raise ValueError("This is not a German plate as the reader knows it. " + profile.key_help)
    return key


def apply(private: Path) -> dict:
    """Make labels.csv from the old labels and all answers. Can be repeated at any time."""
    folder = private / "label_queue"
    queue, answers = read_queue(private), read_answers(private)
    old = pd.read_csv(folder / "labels_before.csv", dtype={"text": str})
    count = {"checked": 0, "corrected": 0, "removed": 0, "new": 0, "left out": 0, "still open": 0}
    rows, group_of = [], {}
    new = []
    for q in queue.itertuples():
        got = answers.get(q.id)
        got = None if got == GERMAN else got
        if q.id.startswith("old_"):
            r = old.iloc[int(q.id[4:])].to_dict()
            if got is None:
                count["still open"] += 1
            elif got in (NOT_GERMAN, UNREADABLE):
                count["removed"] += 1
                continue
            else:
                count["checked"] += 1
                count["corrected"] += got != r["text"]
                r["text"] = got
            rows.append(r)
            if group_of.get(r["text"]) != "test":
                group_of[r["text"]] = r["group"]
        elif got is None:
            count["still open"] += 1
        elif got not in (NOT_GERMAN, UNREADABLE):
            new.append((q, got))
        else:
            count["left out"] += 1
    # photos for measuring first, so that a car seen in both kinds is kept for measuring
    for q, text in sorted(new, key=lambda x: "/train/" in x[0].path):
        seen = group_of.get(text)
        trained_on = "/train/" in q.path
        if seen == "test" or (trained_on and seen in ("dev", "final")):
            count["left out"] += 1
            continue
        group = seen or ("train" if trained_on else ("dev", "final")[zlib.crc32(text.encode()) % 2])
        group_of[text] = group
        rows.append({"source": q.source, "group": group, "path": q.path, "x1": q.x1, "y1": q.y1, "x2": q.x2, "y2": q.y2,
                     "text": text})
        count["new"] += 1
    df = pd.DataFrame(rows, columns=COLUMNS)
    tmp = private / "labels.tmp"
    df.to_csv(tmp, index=False)
    tmp.replace(private / "labels.csv")
    return count | {"plates per group": {k: int(v) for k, v in df.group.value_counts().items()}}


def show(private: str | Path) -> None:
    """The labelling form in a notebook. Every answer is on Drive at once; stop and go on whenever you like."""
    import ipywidgets as W
    from IPython.display import display

    private, profile = Path(private), get_profile("de")
    queue, done = read_queue(private), read_answers(private)
    images, history = private / "label_queue" / "images", []
    screen = W.VBox()
    display(screen)

    def sort_page() -> None:
        left = to_sort(queue, done)
        if left.empty:
            type_plates()
            return
        page = left.id[:PAGE].tolist()
        ticks = [W.ToggleButton(value=False, description="German", layout=W.Layout(width="200px")) for _ in page]
        tiles = [W.VBox([W.Image(value=(images / f"{i}.jpg").read_bytes(), format="jpg", width=200), t])
                 for i, t in zip(page, ticks)]
        go = W.Button(description="Save and next page", button_style="success", layout=W.Layout(width="220px"))

        def save_page(_=None) -> None:
            go.disabled = True
            for i, t in zip(page, ticks):
                done[i] = GERMAN if t.value else NOT_GERMAN
                answer(private, i, done[i])
            sort_page()
        go.on_click(save_page)
        screen.children = [W.HTML(f"<b>Step 1: click every German plate</b> (letter D in the blue band). "
                                  f"{len(left)} pictures left. Plates nobody could read: leave them out."),
                           W.GridBox(tiles, layout=W.Layout(grid_template_columns="repeat(5, 210px)")), go]

    def type_plates() -> None:
        load()
        screen.children = [status, image, message, W.HBox([text, *buttons])]

    image, status, message = W.Image(format="jpg"), W.HTML(), W.HTML()
    text = W.Text(placeholder="for example B-AB 1234", layout=W.Layout(width="260px"))
    now = {}

    def load() -> None:
        left = to_type(queue, done)
        status.value = f"<b>Step 2: type the plates.</b> {len(left)} left"
        if left.empty:
            now.clear()
            image.layout.display, text.disabled = "none", True
            message.value = "All done. Go on with week 12."
            return
        now.update(row=left.iloc[0])
        image.value = (images / f"{now['row'].id}.jpg").read_bytes()
        text.value = now["row"].known
        message.value = ("This plate has a label already. Compare it letter by letter, correct it if needed."
                         if now["row"].known else "Type the plate. Leave a space or dash where the gap is.")

    def give(value: str) -> None:
        if now:
            answer(private, now["row"].id, value)
            done[now["row"].id] = value
            history.append(now["row"].id)
            load()

    def save_text(_=None) -> None:
        try:
            key = check_text(text.value, profile)
        except ValueError as e:
            message.value = f"<span style='color:#b91c1c'>{e}</span>"
            return
        give(key)

    def back(_=None) -> None:
        if history:
            name = history.pop()
            done[name] = GERMAN
            answer(private, name, GERMAN)
            load()

    buttons = [W.Button(description=d, button_style=s) for d, s in
               (("Save", "success"), ("Not a German plate", ""), ("Cannot be read", ""), ("Back", ""))]
    for b, f in zip(buttons, (save_text, lambda _: give(NOT_GERMAN), lambda _: give(UNREADABLE), back)):
        b.on_click(f)
    text.on_submit(save_text)
    sort_page()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["find", "apply"])
    ap.add_argument("--private", type=Path, required=True)
    ap.add_argument("--detector", type=Path)
    ap.add_argument("--reader", type=Path)
    ap.add_argument("--limit", type=int, default=1000, help="new plates in the queue")
    a = ap.parse_args()
    if a.step == "find":
        find(a.private, a.detector, a.reader, a.limit)
    else:
        for k, v in apply(a.private).items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
