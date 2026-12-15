"""Parking-gate plate reader: both recognizers side by side.

    streamlit run app/app.py

Functions (the four the brief requires):
  1. upload an image, or pick one of the bundled test samples
  2. show the input with the predicted plate quadrilateral, and the warped 160 x 48 crop
  3. run both recognizers (CRNN = Model A, HOG-SVM = Model B)
  4. show each string, per-character confidence, inference time and an Accept / Send to review
     badge from the threshold frozen on validation (E7)

Privacy: images are processed in memory and never written to disk.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import PlateReader, Reading  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.fonts import font_path, pil_font  # noqa: E402

SAMPLES = ROOT / "app" / "samples"
ACCEPT = "#1e8e3e"
REVIEW = "#e8a317"

st.set_page_config(page_title="Plate reader", layout="wide")


@st.cache_resource
def get_reader(weights_dir: str) -> tuple[PlateReader, dict]:
    cfg = load_config(ROOT / "config.yaml")
    wd = Path(weights_dir)
    if not wd.is_absolute():
        wd = ROOT / wd
    return PlateReader(cfg, wd, device="cpu"), cfg


def draw_result(image: np.ndarray, corners: np.ndarray | None, readings: dict, cfg: dict) -> Image.Image:
    """Draw the quadrilateral and plate strings. Pillow + CJK font: cv2.putText cannot draw Chinese."""
    img = Image.fromarray(image)
    d = ImageDraw.Draw(img)
    if corners is not None:
        d.polygon([tuple(map(float, p)) for p in corners], outline=(0, 255, 0), width=max(3, img.width // 200))
        fp = font_path(cfg)
        font = pil_font(max(18, img.width // 18), str(fp) if fp else None)
        x, y = float(corners[:, 0].min()), float(corners[:, 1].min())
        for k, (name, r) in enumerate(readings.items()):
            label = f"{'A' if name == 'crnn' else 'B'}: {r.text}"
            ty = max(0, y - (k + 1) * font.size * 1.3)
            box = d.textbbox((x, ty), label, font=font)
            d.rectangle(box, fill=(0, 0, 0))
            d.text((x, ty), label, fill=(255, 255, 255), font=font)
    return img


def badge(accept: bool | None) -> str:
    if accept is None:
        return "<span style='color:grey'>no threshold yet (run evaluation on val)</span>"
    colour, text = (ACCEPT, "Accept") if accept else (REVIEW, "Send to review")
    return (f"<span style='background:{colour};color:white;padding:4px 12px;border-radius:12px;"
            f"font-weight:600'>{text}</span>")


def show_reading(title: str, r: Reading | None, conf_label: str) -> None:
    st.subheader(title)
    if r is None:
        st.info("weights not found")
        return
    st.markdown(f"<div style='font-size:2.4rem;font-weight:700;letter-spacing:.15em'>{r.text or '-'}</div>",
                unsafe_allow_html=True)
    st.markdown(badge(r.accept), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.metric("inference", f"{r.ms:.1f} ms")
    c2.metric(conf_label, f"{r.confidence:.3f}")
    if r.char_conf:
        chars = list(r.text) + [""] * max(0, len(r.char_conf) - len(r.text))
        st.dataframe({"char": chars[: len(r.char_conf)], "confidence": [round(c, 3) for c in r.char_conf]},
                     hide_index=True, width="stretch")
    if r.extra.get("segmentation_fallback"):
        st.caption("Segmentation check: the projection profile disagrees with the fitted plate layout.")


def main() -> None:
    st.title("Parking gate plate reader")
    st.caption("Shared localizer + warp, then Model A (CRNN-CTC) and Model B (HOG + SVM) on the same crop.")

    with st.sidebar:
        st.header("Settings")
        weights_dir = st.text_input("weights folder", "weights", key="weights_dir")
        reader, cfg = get_reader(weights_dir)
        options = (["LocNet (CNN)"] if reader.locnet is not None else []) + ["Classical (HSV)"]
        loc_choice = st.radio("localization", options, key="localizer")
        decoding = st.radio("CRNN decoding", ["beam (grammar)", "greedy"], key="decoding")
        st.divider()
        st.caption(f"model sizes (MB): {', '.join(f'{k} {v:.1f}' for k, v in reader.sizes_mb.items()) or '-'}")
        if reader.thresholds:
            st.caption("thresholds (chosen on val): " + ", ".join(
                f"{m} {reader.thresholds[m]['threshold']:.3g}" for m in ("crnn", "svm") if m in reader.thresholds))
        st.caption("Images are processed in memory only and never stored.")

    samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    src = st.radio("input", ["upload", "bundled sample"], horizontal=True, key="input_src")
    image = None
    if src == "upload":
        f = st.file_uploader("plate image", type=["jpg", "jpeg", "png"])
        if f is not None:
            # phone photos store their rotation in EXIF; apply it so the plate is upright
            image = np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(f.read()))).convert("RGB"))
    elif samples:
        choice = st.selectbox("sample", samples, format_func=lambda p: p.name[:40])
        image = np.array(Image.open(choice).convert("RGB"))
    else:
        st.warning("No samples in app/samples/. Run `python scripts/pick_samples.py` after downloading CCPD.")

    if image is None:
        return

    method = "locnet" if loc_choice.startswith("LocNet") else "hsv"
    corners, loc_ms = reader.localize(image, method)
    left, right = st.columns([3, 2])
    if corners is None:
        left.image(image, caption="input", width="stretch")
        st.error("No plate found by the classical localizer. Try LocNet.")
        return

    crop = reader.warp(image, corners)
    readings: dict[str, Reading] = {}
    if reader.crnn is not None:
        readings["crnn"] = reader.read_crnn(crop, "beam" if decoding.startswith("beam") else "greedy")
    if reader.svm is not None:
        readings["svm"] = reader.read_svm(crop)

    left.image(draw_result(image, corners, readings, cfg), caption=f"input, localization {loc_ms:.1f} ms",
               width="stretch")
    right.image(crop, caption="warped crop (160 x 48)", width=480)

    a, b = st.columns(2)
    with a:
        show_reading("Model A: CRNN", readings.get("crnn"), "plate confidence")
    with b:
        show_reading("Model B: HOG + SVM", readings.get("svm"), "min margin")


main()
