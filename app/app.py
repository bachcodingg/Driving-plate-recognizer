"""Parking-gate plate reader: operator console.

    streamlit run app/app.py

Tabs
  Read plate    upload (one image or a burst of frames), camera or sample -> gate decision
                (open / accept / deny / review) with per-character confidence; Model B for comparison
  Review queue  uncertain reads waiting for an operator: confirm or correct the plate, open or deny
  Events        searchable history from the on-site event store, CSV export
  Batch         many images at once, summary and CSV export
  Allowlist     registered plates with labels and validity dates
  Model card    model version, measured performance and known limits

The console and the REST API (src/service/api.py) share the same engine (src/engine.py) and the same
event store (src/store.py), so reads, reviews and allowlist edits made in either show up in both.

The four functions the course brief requires are all still here (upload or sample, quadrilateral +
warped crop, both recognizers, string + per-character confidence + time + accept/review badge).
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import manifest  # noqa: E402
from src.auth import Login, parse_users  # noqa: E402
from src.countries import CountryProfile, get_profile  # noqa: E402
from src.engine import ReadEngine, ReadResult  # noqa: E402
from src.gate import ACCEPT, DENY, OPEN, REVIEW, GateDecision, parse_allowlist  # noqa: E402
from src.imageio import ImageError, decode_image, encode_jpeg  # noqa: E402
from src.pipeline import Reading  # noqa: E402
from src.settings import get_settings  # noqa: E402
from src.store import Store  # noqa: E402
from src.utils.fonts import font_path, pil_font  # noqa: E402

SAMPLES = ROOT / "app" / "samples"
RESULTS = ROOT / "reports" / "results"
IMAGE_TYPES = ["jpg", "jpeg", "png"]

ACTION_STYLE = {  # colour, label, one-line meaning for the operator
    OPEN: ("#15803d", "OPEN GATE", "Registered vehicle"),
    ACCEPT: ("#1d4ed8", "ACCEPTED", "Plate read and logged"),
    DENY: ("#b91c1c", "DENY ENTRY", "Not on the allowlist"),
    REVIEW: ("#b45309", "SEND TO REVIEW", "An operator must confirm"),
}
LOW_CHAR_CONF = 0.80  # CRNN per-character probability below which a character is highlighted

st.set_page_config(page_title="Plate reader", page_icon=":oncoming_automobile:", layout="wide")

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px;}
h1 {font-weight: 750; letter-spacing: -.02em; margin-bottom: 0;}
.app-sub {color: #64748b; margin: .1rem 0 1.0rem 0; font-size: .98rem;}
.card {border: 1px solid #e2e8f0; border-radius: 14px; padding: 1.1rem 1.2rem; background: #ffffff;
       box-shadow: 0 1px 2px rgba(15,23,42,.04); margin-bottom: .9rem;}
.card h4 {margin: 0 0 .6rem 0; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; color: #64748b;}
.decision {border-radius: 14px; padding: 1.0rem 1.2rem; color: #fff; margin-bottom: .9rem;}
.decision .label {font-size: 1.7rem; font-weight: 800; letter-spacing: .04em; line-height: 1.1;}
.decision .why {opacity: .92; font-size: .95rem; margin-top: .25rem;}
.plate-wrap {display: flex; justify-content: center; margin: .3rem 0 .2rem 0;}
.plate {display: inline-flex; align-items: flex-end; gap: .18rem; background: #1747a6; border: 3px solid #fff;
        outline: 2px solid #1747a6; border-radius: 10px; padding: .45rem .8rem .35rem .8rem;}
.plate .cell {display: flex; flex-direction: column; align-items: center; min-width: 2.05rem;}
.plate .ch {color: #fff; font-size: 2.35rem; font-weight: 700; line-height: 1;
            font-family: "Noto Sans SC", "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;}
.plate .ch.low {color: #fde047; text-decoration: underline wavy #fde047 2px; text-underline-offset: 5px;}
.plate .bar {height: 4px; width: 80%; border-radius: 2px; margin-top: .35rem; background: rgba(255,255,255,.25);}
.plate .bar > i {display: block; height: 100%; border-radius: 2px;}
.plate .dot {color: #fff; font-size: 2rem; line-height: 1.1; padding: 0 .05rem; align-self: center;}
.plate.green {background: linear-gradient(#f8fafc, #86efac); outline-color: #16a34a;}
.plate.green .ch, .plate.green .dot {color: #111827;}
.plate.white {background: #f8fafc; outline-color: #111827;}
.plate.white .ch, .plate.white .dot {color: #111827;}
.plate.green .ch.low, .plate.white .ch.low {color: #b45309; text-decoration-color: #b45309;}
.plate.white .bar {background: rgba(15,23,42,.15);}
.legend {text-align: center; color: #64748b; font-size: .8rem; margin-top: .35rem;}
.kv {display: grid; grid-template-columns: repeat(2, 1fr); gap: .6rem;}
.kv div {background: #f8fafc; border-radius: 10px; padding: .55rem .7rem;}
.kv b {display: block; font-size: 1.15rem; color: #0f172a;}
.kv span {font-size: .75rem; color: #64748b; text-transform: uppercase; letter-spacing: .06em;}
.pill {display: inline-block; padding: .15rem .6rem; border-radius: 999px; font-size: .8rem; font-weight: 600;}
.muted {color: #64748b; font-size: .85rem;}
[data-testid=stImage] img {max-height: 640px; object-fit: contain;}
</style>
"""


# --------------------------------------------------------------------------- resources
@st.cache_resource
def get_engine(weights_dir: str, country: str) -> tuple[ReadEngine, str | None]:
    """Load the models. Verified against weights/manifest.json when one exists; returns a warning
    when the weights are unverified (development) so the console can say so."""
    s = get_settings()
    wd = Path(weights_dir)
    if not wd.is_absolute():
        wd = ROOT / wd
    has_manifest = (wd / manifest.MANIFEST).exists()
    engine = ReadEngine(s.config_path, wd, verify=has_manifest and s.verify_weights, threads=s.threads,
                        backend=s.backend, country=country)
    warn = None if has_manifest else "Weights have no manifest: their integrity is not checked (development mode)."
    return engine, warn


@st.cache_resource
def get_store(db_path: str, country: str) -> Store:
    st_ = Store(db_path, get_profile(country))
    st_.purge(get_settings().retention_days, audit_days=get_settings().audit_retention_days)
    return st_


@st.cache_resource
def get_login(users: str) -> Login:
    return Login(parse_users(users))   # shared by all sessions, so the lockout counts across browsers


def require_login(users: str) -> str:
    """Signed-in user name; stops the page until someone signs in."""
    if not users:
        st.error("No console accounts are configured. Run `python -m src.auth <name>` and put the result in "
                 "`PLATE_CONSOLE_USERS` (see docs/operations.md).")
        st.stop()
    login = get_login(users)
    user = st.session_state.get("user")
    if user in login.users:
        return user
    with st.form("login", border=True):
        name = st.text_input("User", key="login_name")
        password = st.text_input("Password", type="password", key="login_password")
        if st.form_submit_button("Sign in", type="primary"):
            if login.check(name.strip(), password):
                st.session_state["user"] = name.strip()
                st.rerun()
            st.error("Wrong user or password. After 5 failures an account is locked for a minute.")
    st.stop()


@st.cache_data
def load_results(split: str) -> dict:
    d = RESULTS / split
    out: dict = {}
    for name in ("e7_rejection.csv", "e1_localization.csv", "e2_e3_e4_recognition.csv", "rejection.csv"):
        if (d / name).exists():
            out[name] = pd.read_csv(d / name)
    for name in ("targets.json", "speed.json", "summary.json"):
        if (d / name).exists():
            out[name] = json.loads((d / name).read_text(encoding="utf-8"))
    return out


# --------------------------------------------------------------------------- rendering helpers
def draw_result(image: np.ndarray, res: ReadResult, cfg: dict) -> Image.Image:
    """Quadrilateral and plate string in the decision colour. Pillow + CJK font: cv2 cannot draw Chinese."""
    img = Image.fromarray(image)
    best = res.best
    if best is None or best.corners is None:
        return img
    d = ImageDraw.Draw(img)
    colour = ACTION_STYLE[res.decision.action][0]
    d.polygon([tuple(map(float, p)) for p in best.corners], outline=colour, width=max(3, img.width // 180))
    if res.plate:
        fp = font_path(cfg)
        font = pil_font(max(18, img.width // 20), str(fp) if fp else None)
        x, y = float(best.corners[:, 0].min()), float(best.corners[:, 1].min())
        ty = max(0.0, y - font.size * 1.45)
        box = d.textbbox((x, ty), res.plate, font=font)
        pad = font.size // 5
        d.rounded_rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), radius=pad, fill=colour)
        d.text((x, ty), res.plate, fill=(255, 255, 255), font=font)
    return img


def conf_colour(c: float, low: float) -> str:
    if c >= max(low, 0.95):
        return "#4ade80"
    if c >= low:
        return "#facc15"
    return "#f87171"


def plate_html(text: str, char_conf: list[float], low: float, profile: CountryProfile, normalise: float = 1.0) -> str:
    """Render a read like a real plate; each character carries a confidence bar.
    `normalise` maps SVM margins onto 0..1 for the bar length."""
    text = text or "-"
    css, separators = profile.css(text)
    confs = list(char_conf) + [0.0] * max(0, len(text) - len(char_conf))
    cells = []
    for i, ch in enumerate(text):
        c = confs[i] if char_conf else 1.0
        width = max(6, min(100, int(100 * c / normalise)))
        cls = "ch low" if char_conf and c < low else "ch"
        cells.append(f"<div class='cell' title='confidence {c:.3f}'><span class='{cls}'>{html.escape(ch)}</span>"
                     f"<div class='bar'><i style='width:{width}%;background:{conf_colour(c / normalise, low / normalise)}'></i></div></div>")
        if i in separators:
            cells.append(f"<span class='dot'>{separators[i].replace(' ', '&nbsp;')}</span>")
    return f"<div class='plate-wrap'><div class='plate {css}'>{''.join(cells)}</div></div>"


def decision_html(dec: GateDecision) -> str:
    colour, label, meaning = ACTION_STYLE[dec.action]
    return (f"<div class='decision' style='background:{colour}'><div class='label'>{label}</div>"
            f"<div class='why'>{html.escape(meaning)} · {html.escape(dec.reason)}</div></div>")


def badge(accept: bool | None) -> str:
    if accept is None:
        return "<span class='pill' style='background:#e2e8f0;color:#334155'>no threshold yet (run evaluation on val)</span>"
    colour, text = ("#15803d", "Accept") if accept else ("#b45309", "Send to review")
    return f"<span class='pill' style='background:{colour};color:#fff'>{text}</span>"


def show_reading(title: str, profile: CountryProfile, r: Reading | None, conf_label: str, low: float, normalise: float,
                 accept: bool | None, detail: bool) -> None:
    st.subheader(title)
    if r is None:
        st.info("weights not found")
        return
    st.markdown(plate_html(r.text, r.char_conf, low, profile, normalise), unsafe_allow_html=True)
    st.markdown(badge(accept), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.metric("inference", f"{r.ms:.1f} ms")
    c2.metric(conf_label, f"{r.confidence:.3f}")
    if detail and r.char_conf:
        chars = list(r.text) + [""] * max(0, len(r.char_conf) - len(r.text))
        st.dataframe({"char": chars[: len(r.char_conf)], "confidence": [round(c, 3) for c in r.char_conf]},
                     hide_index=True, width="stretch")
    if r.extra.get("segmentation_fallback"):
        st.caption("Segmentation check: the projection profile disagrees with the fitted plate layout.")
    if r.extra.get("tta_views"):
        st.caption(f"Test-time augmentation: {r.extra['tta_views']} views of the crop voted.")


def crop_data_uri(jpeg: bytes | None) -> str | None:
    return None if not jpeg else "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def svm_scale(engine: ReadEngine) -> tuple[float, float]:
    """(low, normalise) for SVM margins: the frozen threshold marks 'low', 2x threshold is a full bar."""
    t = engine.reader.thresholds.get("svm", {}).get("threshold") or 1.0
    return float(t), float(2 * t)


def record(store: Store, res: ReadResult, lane: str, key: str, store_crop: bool) -> int | None:
    """Write a read to the event store once (Streamlit reruns the script on every click)."""
    seen = st.session_state.setdefault("recorded", {})
    if key in seen:
        return seen[key]
    crop = encode_jpeg(res.best.crop) if (store_crop and res.best is not None and res.best.crop is not None) else None
    seen[key] = store.add_event(res.to_dict(), lane, crop)
    return seen[key]


# --------------------------------------------------------------------------- tabs
def tab_read(ctx: dict) -> None:
    engine: ReadEngine = ctx["engine"]
    samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    src = st.radio("input", ["upload", "camera", "bundled sample"], horizontal=True, key="input_src",
                   format_func=lambda s: {"upload": "Upload image(s)", "camera": "Camera",
                                          "bundled sample": "Sample image"}[s],
                   label_visibility="collapsed")
    images: list[np.ndarray] = []
    digest = ""
    try:
        if src == "upload":
            files = st.file_uploader("plate image(s)", type=IMAGE_TYPES, accept_multiple_files=True,
                                     help="One photo, or several frames of the same car (they are voted). "
                                          "Processed in memory.")
            for f in files or []:
                data = f.getvalue()
                images.append(decode_image(data))
                digest += hashlib.sha1(data).hexdigest()[:12]
        elif src == "camera":
            f = st.camera_input("Point the camera at a plate")
            if f is not None:
                data = f.getvalue()
                images, digest = [decode_image(data)], hashlib.sha1(data).hexdigest()
        elif samples:
            choice = st.selectbox("sample", samples, format_func=lambda p: p.stem[:40])
            images, digest = [decode_image(choice.read_bytes())], str(choice)
        else:
            st.warning("No samples in app/samples/. Run `python scripts/pick_samples.py` after downloading CCPD.")
    except ImageError as e:
        st.error(f"Cannot read this file: {e}")
        return

    if not images:
        st.markdown("<div class='card muted'>Upload a photo of the car's front or rear (or several frames of the "
                    "same car), use the camera, or pick a sample. The reader finds the plate, straightens it and "
                    "reads it; the gate decision appears on the right.</div>", unsafe_allow_html=True)
        return
    if len(images) > ctx["max_frames"]:
        st.warning(f"Using the first {ctx['max_frames']} frames.")
        images = images[: ctx["max_frames"]]

    res = engine.read_frames(images, ctx["allowlist"], localizer=ctx["localizer"], decoding=ctx["decoding"],
                             tta=ctx["tta"], min_confidence=ctx["min_conf"])
    key = f"{digest}|{ctx['localizer']}|{ctx['decoding']}|{ctx['tta']}|{ctx['min_conf']}|{sorted(ctx['allowlist'])}"
    event_id = record(ctx["store"], res, ctx["lane"], key, ctx["store_crops"])
    dec = res.decision
    best = res.best

    left, right = st.columns([3, 2], gap="large")
    with left:
        idx = res.frames.index(best) if best in res.frames else 0
        cap = f"frame {idx + 1} of {len(images)}, " if len(images) > 1 else ""
        st.image(draw_result(images[idx], res, ctx["cfg"]),
                 caption=f"{cap}localization {best.loc_ms if best else 0:.1f} ms", width="stretch")
    with right:
        st.markdown(decision_html(dec), unsafe_allow_html=True)
        if best is None or best.corners is None:
            st.error("No plate found. Try another frame.")
            return
        chars = best.readings["crnn"].char_conf if "crnn" in best.readings else best.char_conf
        st.markdown("<div class='card'><h4>Plate read</h4>" + plate_html(res.plate, chars, LOW_CHAR_CONF, ctx["profile"])
                    + "<div class='legend'>bar = per-character confidence · "
                      "<span style='color:#ca8a04'>yellow</span> characters are uncertain</div></div>",
                    unsafe_allow_html=True)
        agree = {True: "<b style='color:#15803d'>yes</b>", False: "<b style='color:#b45309'>no</b>",
                 None: "<b>-</b>"}[res.models_agree]
        frames_txt = f"{res.agree_frames} / {len(res.frames)}" if len(res.frames) > 1 else "1"
        st.markdown(
            "<div class='card'><h4>Details</h4><div class='kv'>"
            f"<div><span>confidence</span><b>{res.confidence:.3f}</b></div>"
            f"<div><span>threshold</span><b>{(res.threshold or 0):.3f}</b></div>"
            f"<div><span>total time</span><b>{res.total_ms:.0f} ms</b></div>"
            f"<div><span>frames agreeing</span><b>{frames_txt}</b></div>"
            f"<div><span>model B agrees</span>{agree}</div>"
            f"<div><span>event</span><b>#{event_id}</b></div>"
            "</div></div>", unsafe_allow_html=True)
        for w in res.warnings:
            st.warning(w)
        st.image(best.crop, caption="warped crop (160 x 48), what the recognizer sees", width="stretch")
        if dec.action == REVIEW:
            st.info("This read is in the **Review queue** tab for an operator.")

    if len(res.frames) > 1:
        with st.expander(f"Per-frame reads ({len(res.frames)} frames voted)"):
            st.dataframe(pd.DataFrame([f.summary() for f in res.frames]), hide_index=True, width="stretch")

    with st.expander("Compare recognizers: Model A (CRNN) and Model B (HOG + SVM)", expanded=ctx["engineer"]):
        a, b = st.columns(2, gap="large")
        crnn, svm = best.readings.get("crnn"), best.readings.get("svm")
        thr = res.threshold
        with a:
            show_reading("Model A: CRNN", ctx["profile"], crnn, "plate confidence", LOW_CHAR_CONF, 1.0,
                         None if (crnn is None or thr is None) else crnn.confidence >= thr, ctx["engineer"])
        with b:
            low, norm = svm_scale(engine)
            show_reading("Model B: HOG + SVM", ctx["profile"], svm, "min margin", low, norm, None if svm is None else svm.accept,
                         ctx["engineer"])
        st.caption("Model A is the production recognizer. Model B is the classical baseline, kept for comparison: "
                   "it is slower and far less accurate on hard images (see Model card).")


def tab_review(ctx: dict) -> None:
    store: Store = ctx["store"]
    pending = store.pending_reviews(50)
    if not pending:
        st.success("Nothing to review. Uncertain reads from the console and the API appear here.")
        return
    st.markdown(f"**{len(pending)}** read(s) waiting. Check the crop, correct the plate if needed, then open or deny.")
    if not ctx["operator"]:
        st.warning("Enter your name under **Operator** in the sidebar: every decision is recorded with it.")
    for e in pending[:20]:
        full = store.get_event(e["id"], with_crop=True)
        with st.container(border=True):
            c1, c2, c3 = st.columns([2, 2, 2], gap="medium")
            with c1:
                if full and full.get("crop"):
                    st.image(full["crop"], width="stretch")
                st.caption(f"#{e['id']} · {e['ts'][:19].replace('T', ' ')} UTC · lane {e['lane']}")
            with c2:
                st.markdown(plate_html(e["plate"], [], LOW_CHAR_CONF, ctx["profile"]), unsafe_allow_html=True)
                st.caption(f"{e['reason']} · confidence {e['confidence'] or 0:.3f}")
            with c3:
                plate = st.text_input("Plate (correct if wrong)", e["plate"], key=f"rv_plate_{e['id']}")
                b1, b2 = st.columns(2)
                disabled = not ctx["operator"]
                if b1.button("Open", key=f"rv_open_{e['id']}", type="primary", width="stretch", disabled=disabled):
                    store.resolve(e["id"], "OPEN", ctx["operator"], plate)
                    st.rerun()
                if b2.button("Deny", key=f"rv_deny_{e['id']}", width="stretch", disabled=disabled):
                    store.resolve(e["id"], "DENY", ctx["operator"], plate)
                    st.rerun()


def tab_events(ctx: dict) -> None:
    store: Store = ctx["store"]
    s = store.stats()
    m = st.columns(5)
    m[0].metric("events", s["events"])
    m[1].metric("decided automatically", "-" if s["auto_rate"] is None else f"{s['auto_rate']:.0%}")
    m[2].metric("pending review", s["pending"])
    m[3].metric("operator corrections", s["operator_corrections"])
    m[4].metric("gate opened", s["by_decision"].get(OPEN, 0))
    f1, f2, f3 = st.columns([2, 1, 1])
    q = f1.text_input("Search plate", key="ev_q", placeholder="e.g. A123")
    dec = f2.selectbox("Decision", ["all", OPEN, ACCEPT, DENY, REVIEW], key="ev_dec")
    status = f3.selectbox("Status", ["all", "auto", "pending", "resolved"], key="ev_status")
    rows = store.list_events(plate=q or None, decision=None if dec == "all" else dec,
                             status=None if status == "all" else status, limit=500)
    if not rows:
        st.info("No events yet. Every read in the console or through the API is stored here.")
        return
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, width="stretch", height=min(36 * (len(df) + 1) + 4, 520))
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8-sig"), "gate_events.csv", "text/csv")
    with st.expander("Audit trail (who changed what)"):
        st.dataframe(pd.DataFrame(store.audit_log(200)), hide_index=True, width="stretch")


def tab_batch(ctx: dict) -> None:
    engine: ReadEngine = ctx["engine"]
    st.markdown("Read many images at once, e.g. a camera export, and download the results as CSV. "
                "Each image is read as its own vehicle.")
    files = st.file_uploader("images", type=IMAGE_TYPES, accept_multiple_files=True, key="batch_files",
                             label_visibility="collapsed")
    samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    c1, c2, c3 = st.columns([1, 1, 2])
    run_files = c1.button("Read uploaded images", disabled=not files, type="primary", width="stretch")
    run_samples = c2.button("Read all samples", disabled=not samples, width="stretch")
    save = c3.checkbox("Also store as events", value=False, key="batch_save")
    if run_files or run_samples:
        items = ([(f.name, f.getvalue()) for f in files] if run_files
                 else [(p.name, p.read_bytes()) for p in samples])
        rows, bar = [], st.progress(0.0, text="reading...")
        for i, (name, data) in enumerate(items, 1):
            try:
                res = engine.read_frames([decode_image(data)], ctx["allowlist"], localizer=ctx["localizer"],
                                         decoding=ctx["decoding"], tta=ctx["tta"], min_confidence=ctx["min_conf"])
                jpeg = encode_jpeg(res.best.crop) if res.best is not None and res.best.crop is not None else None
                if save:
                    ctx["store"].add_event(res.to_dict(), ctx["lane"], jpeg if ctx["store_crops"] else None)
                rows.append({"crop": crop_data_uri(jpeg), "file": name, "plate": res.plate,
                             "confidence": round(res.confidence, 3), "decision": res.decision.action,
                             "reason": res.decision.reason, "model_b": res.best.model_b if res.best else "",
                             "models_agree": res.models_agree, "latency_ms": round(res.total_ms, 1)})
            except Exception as e:  # one bad file must not stop the batch
                rows.append({"crop": None, "file": name, "plate": "", "confidence": None, "decision": "ERROR",
                             "reason": str(e)[:120], "model_b": "", "models_agree": None, "latency_ms": None})
            bar.progress(i / len(items), text=f"read {i} of {len(items)}")
        bar.empty()
        st.session_state["batch"] = pd.DataFrame(rows)

    df: pd.DataFrame | None = st.session_state.get("batch")
    if df is None or df.empty:
        return
    n = len(df)
    m = st.columns(4)
    m[0].metric("images", n)
    m[1].metric("decided automatically", f"{(df['decision'].isin([OPEN, ACCEPT, DENY])).mean():.0%}")
    m[2].metric("to review", int((df["decision"] == REVIEW).sum()))
    m[3].metric("median latency", f"{df['latency_ms'].median():.0f} ms" if df["latency_ms"].notna().any() else "-")
    st.dataframe(df, hide_index=True, width="stretch", height=min(36 * (n + 1) + 4, 640), column_config={
        "crop": st.column_config.ImageColumn("plate crop", width="medium"),
        "confidence": st.column_config.ProgressColumn("confidence", min_value=0.0, max_value=1.0, format="%.3f"),
    })
    st.download_button("Download CSV", df.drop(columns=["crop"]).to_csv(index=False).encode("utf-8-sig"),
                       "plate_reads.csv", "text/csv")


def tab_allowlist(ctx: dict) -> None:
    store: Store = ctx["store"]
    who = ctx["operator"]
    rows = store.allowlist()
    active = store.active_plates()
    st.markdown(f"**{len(active)}** active plate(s), {len(rows)} in total. Plates outside their validity "
                "dates are kept but do not open the gate. Leave the list empty for log-only mode (no gate control).")
    if rows:
        df = pd.DataFrame(rows)
        df.insert(1, "active", df["plate"].isin(active))
        st.dataframe(df, hide_index=True, width="stretch")
    if not who:
        st.warning("Enter your name under **Operator** in the sidebar to edit the allowlist (changes are audited).")
    with st.form("add_plate", clear_on_submit=True, border=True):
        c1, c2, c3, c4 = st.columns([2, 2, 1.3, 1.3])
        plate = c1.text_input("Plate", placeholder=ctx["profile"].example,
                              help=ctx["profile"].key_help or None)
        label = c2.text_input("Label", placeholder="e.g. tenant, visitor, staff")
        vf = c3.date_input("Valid from", value=None)
        vu = c4.date_input("Valid until", value=None)
        if st.form_submit_button("Add or update", type="primary", disabled=not who) and plate.strip():
            try:
                store.upsert_plate(plate, who, label, str(vf) if vf else None, str(vu) if vu else None)
            except ValueError as e:
                st.error(str(e))
            else:
                st.rerun()
    c1, c2 = st.columns([2, 1])
    with c1.form("remove_plate", clear_on_submit=True, border=False):
        r1, r2 = st.columns([3, 1])
        p = r1.text_input("Remove plate", label_visibility="collapsed", placeholder="plate to remove")
        if r2.form_submit_button("Remove", disabled=not who, width="stretch") and p.strip():
            if not store.remove_plate(p, who):
                st.warning(f"{ctx['profile'].normalize(p)} is not on the list.")
            st.rerun()
    with c2.expander("Bulk import"):
        raw = st.text_area("one plate per line or comma separated", key="allowlist_bulk", height=120)
        if st.button("Replace whole list", disabled=not who or not raw.strip(), key="bulk_replace"):
            try:
                store.replace_allowlist(parse_allowlist(raw, ctx["profile"]), who)
            except ValueError as e:
                st.error(f"Nothing was changed: {e}")
            else:
                st.rerun()


def tab_model_card(ctx: dict) -> None:
    engine: ReadEngine = ctx["engine"]
    m = engine.reader.manifest or {}
    st.markdown(f"#### Model release `{engine.version}`")
    if m.get("notes"):
        st.caption(m["notes"])
    if ctx["profile"].code != "cn":
        released = engine.reader.manifest is not None
        st.markdown(f"This site is set to **{ctx['profile'].name}** plates. " + (
            "The detector can answer \"no plate\"; with several near plates a person decides." if released else "No trained release exists for them yet, so nothing can be read; allowlist and "
                                "event log work."))
        return
    st.markdown(
        "- **Reads:** Chinese blue plates (7 characters)" + (" and green new-energy plates (8 characters)"
                                                          if engine.calibration.get("green") else "")
        + ", one plate per image; several frames of one car are voted.\n"
        "- **Does not read yet:** yellow, white or black plates, two-row plates, several plates in one image.\n"
        "- **Trained on:** CCPD (MIT licence), photos from car parks in one region, so most plates start with 皖. "
        "Accuracy on other provinces is not measured; calibrate on site data before going live.\n"
        "- **No-plate images:** the localizer always proposes a region; the shape check and the plate format "
        "check send such reads to review rather than accepting them.")
    hold = load_results("holdout")
    summary = hold.get("summary.json")
    if summary:
        st.markdown("#### Release metrics (held-out hard images, never used for training or calibration)")
        st.dataframe(pd.DataFrame(summary.get("table", [])), hide_index=True, width="stretch")
        if summary.get("note"):
            st.caption(summary["note"])
    test = load_results("test")
    rej = test.get("e7_rejection.csv")
    if rej is not None:
        st.markdown("#### Course baseline: frozen test set (12,000 images, opened once, before the product work)")
        crnn = rej[rej["model"] == "crnn"].copy()
        names = {"all": "all conditions", "blur": "blur", "challenge": "challenge", "db": "dark / bright",
                 "fn": "far / near", "rotate": "rotation", "tilt": "tilt"}
        crnn["condition"] = crnn["subset"].map(names).fillna(crnn["subset"])
        crnn["coverage"] *= 100
        crnn["accepted_acc"] *= 100
        st.dataframe(crnn[["condition", "coverage", "accepted_acc", "n_accepted"]], hide_index=True, width="stretch",
                     column_config={
                         "coverage": st.column_config.ProgressColumn("decided automatically", format="%.1f%%",
                                                                     min_value=0, max_value=100),
                         "accepted_acc": st.column_config.ProgressColumn("accuracy when decided automatically",
                                                                         format="%.1f%%", min_value=0, max_value=100),
                         "n_accepted": "images decided automatically"})
        st.caption("Model A of the course project with LocNet crops and the threshold chosen on easy validation "
                   "images: it accepted too many wrong reads on hard images. The product release replaces it.")
    if engine.reader.sizes_mb:
        st.caption("model files (MB): " + ", ".join(f"{k} {v:.1f}" for k, v in engine.reader.sizes_mb.items()))


# --------------------------------------------------------------------------- main
def main() -> None:
    s = get_settings()
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Parking gate plate reader")
    st.markdown("<div class='app-sub'>Find the plate, straighten it, read it, and decide whether the barrier "
                "opens. Runs on CPU on site; images never leave this machine.</div>", unsafe_allow_html=True)

    user = require_login(s.console_users) if s.require_login or s.console_users else None

    with st.sidebar:
        st.header("Gate")
        if user:
            operator = user   # decisions are recorded under the signed-in account
            st.markdown(f"Signed in as **{html.escape(user)}**")
            if st.button("Sign out", key="sign_out"):
                st.session_state.clear()
                st.rerun()
        else:
            operator = st.text_input("Operator", key="operator", placeholder="your name",
                                     help="Recorded with every review decision and allowlist change.").strip()
        lane = st.text_input("Lane", "default", key="lane")
        engineer = st.toggle("Engineer view", key="engineer", help="Expand model comparison and per-character tables")
        with st.expander("Advanced", expanded=engineer):
            weights_dir = str(s.weights_dir.relative_to(ROOT)) if s.weights_dir.is_relative_to(ROOT) else str(s.weights_dir)
            if not user:   # development only: an installed console runs the verified release and nothing else
                weights_dir = st.text_input("weights folder", weights_dir, key="weights_dir")
            engine, weights_warning = get_engine(weights_dir, s.country)
            options = ["Plate detector (CNN)"] if engine.reader.detector is not None else (["LocNet (CNN)"] if engine.reader.locnet is not None else []) + ["Classical (HSV)"]
            loc_choice = st.radio("localization", options, key="localizer")
            decoding = st.radio("CRNN decoding", ["beam (grammar)", "greedy"], key="decoding")
            tta = st.toggle("Test-time augmentation", value=s.tta, key="tta",
                            help="Read 5 slightly shifted views of the plate and vote. ~2x recognition time.")
            st.caption(f"model {engine.version} · {engine.reader.backend} backend · sizes (MB): "
                       f"{', '.join(f'{k} {v:.1f}' for k, v in engine.reader.sizes_mb.items()) or '-'}")
        default_thr = engine.default_threshold()
        min_conf = None
        if engine.reader.crnn is not None and default_thr is not None:
            min_conf = st.slider(
                "Auto-decide above confidence", 0.0, 1.0, float(round(s.min_confidence or default_thr, 3)), 0.01,
                key="min_conf",
                help=f"Reads below this go to the review queue. The release default is {default_thr:.3f}"
                     f"{' (calibrated on hard images)' if engine.calibration else ' (frozen on easy validation images)'}. "
                     "Raise it for fewer wrong automatic decisions at the cost of more reviews.")
        st.divider()
        st.caption(f"Events are stored on this machine for {s.retention_days} days, then deleted. "
                   f"{'Plate crops are kept with each event.' if s.store_crops else 'No images are kept.'}")

    if weights_warning:
        st.warning(weights_warning)
    if engine.reader.crnn is None and engine.reader.svm is None:
        st.warning("No recognizer weights found in the weights folder. Train the models or point "
                   "Advanced → weights folder at the trained weights.")

    store = get_store(str(s.db_path), s.country)
    ctx = {"engine": engine, "profile": engine.profile, "store": store, "cfg": engine.cfg, "allowlist": store.active_plates(),
           "localizer": "hsv" if loc_choice.startswith("Classical") else "locnet",
           "decoding": "beam" if decoding.startswith("beam") else "greedy", "tta": tta, "min_conf": min_conf,
           "engineer": engineer, "operator": operator, "lane": lane.strip() or "default",
           "store_crops": s.store_crops, "max_frames": s.max_frames}
    tabs = st.tabs(["Read plate", "Review queue", "Events", "Batch", "Allowlist", "Model card"])
    for tab, fn in zip(tabs, (tab_read, tab_review, tab_events, tab_batch, tab_allowlist, tab_model_card)):
        with tab:
            fn(ctx)


main()
