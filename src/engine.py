"""Read engine: one entry point for the console and the API.

    image(s) -> localize -> plausibility check -> warp -> recognize (Model A, Model B for comparison)
             -> optional test-time augmentation -> vote across frames -> gate decision

A gate camera sees the same car in many frames. `read_frames` reads each frame and combines them with
a confidence-weighted character vote (see `vote`), which removes most single-frame errors caused by
blur or a bad crop. A single image is just a burst of one frame.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .countries import DEFAULT, GAP, CountryProfile, get_profile
from .data.warp import cuts_for_reading
from .gate import REVIEW, GateDecision, decide, plausible_quad
from .models.detector import detect
from .pipeline import PlateReader, Reading
from .utils.config import load_config

# A second plate at least this wide, compared with the one that is read, may belong to the car at the barrier
# too: a person decides. A first guess; to be set with pictures from a site.
RIVAL_WIDTH = 0.6


@dataclass
class FrameRead:
    text: str
    confidence: float
    char_conf: list[float]
    valid: bool
    plausible: bool
    plausible_why: str
    corners: np.ndarray | None
    crop: np.ndarray | None
    loc_ms: float
    rec_ms: float
    model_b: str = ""
    readings: dict = field(default_factory=dict)
    rivals: int = 0          # other plates in the picture, about as near as this one

    def summary(self) -> dict:
        return {"text": self.text, "confidence": round(self.confidence, 4), "valid_format": self.valid,
                "plausible": self.plausible, "model_b": self.model_b,
                "latency_ms": round(self.loc_ms + self.rec_ms, 1)}


@dataclass
class ReadResult:
    plate: str
    confidence: float
    accept: bool | None
    decision: GateDecision
    frames: list[FrameRead]
    best: FrameRead | None
    agree_frames: int
    total_ms: float
    model_version: str
    threshold: float | None
    warnings: list[str] = field(default_factory=list)
    country: str = DEFAULT.code

    @property
    def models_agree(self) -> bool | None:
        if self.best is None or not self.best.model_b:
            return None
        return self.best.text == self.best.model_b

    def to_dict(self) -> dict:
        return {
            "plate": self.plate,
            "country": self.country,
            "region": get_profile(self.country).region(self.plate),
            "confidence": round(self.confidence, 4),
            "accepted": self.accept,
            "decision": self.decision.action,
            "reason": self.decision.reason,
            "matched_plate": self.decision.match,
            "frames": len(self.frames),
            "frames_agreeing": self.agree_frames,
            "per_frame": [f.summary() for f in self.frames],
            "corners": self.best.corners.round(1).tolist() if self.best is not None and self.best.corners is not None else None,
            "model_b": self.best.model_b if self.best else "",
            "models_agree": self.models_agree,
            "latency_ms": round(self.total_ms, 1),
            "threshold": self.threshold,
            "model_version": self.model_version,
            "warnings": self.warnings,
        }


def vote(frames: list[FrameRead]) -> tuple[str, float, list[float], int]:
    """Confidence-weighted character vote over frames.

    Only reads with a valid plate format vote (an invalid read is evidence of a bad frame, not of a
    plate). The winning length is the one with the most confidence mass; at each position every
    read adds its per-character confidence to its character. Plate confidence = the smallest
    per-position vote share times the best confidence among frames that read exactly the result,
    so a plate is only confident when the frames agree at every position.
    Where the plate has a gap, frames vote on the gap first: mixing B-AB123 and BA-B123 position by
    position would invent a third plate. A lost vote on the gap lowers the confidence.
    Returns (text, confidence, per-position shares, number of frames that read exactly the text).
    """
    voters = [f for f in frames if f.valid and f.text]
    if not voters:
        best = max(frames, key=lambda f: f.confidence, default=None)
        return (best.text, best.confidence, list(best.char_conf), 1) if best else ("", 0.0, [], 0)
    if len(voters) == 1:
        f = voters[0]
        return f.text, f.confidence, [1.0] * len(f.text), 1
    by_len: Counter = Counter()
    for f in voters:
        by_len[len(f.text)] += f.confidence
    length = by_len.most_common(1)[0][0]
    voters = [f for f in voters if len(f.text) == length]
    by_gap: Counter = Counter()
    for f in voters:
        by_gap[f.text.find(GAP)] += f.confidence
    gap, mass = by_gap.most_common(1)[0]
    gap_share = mass / sum(by_gap.values()) if len(by_gap) > 1 else 1.0
    voters = [f for f in voters if f.text.find(GAP) == gap]
    chars, shares = [], []
    for p in range(length):
        score: dict[str, float] = defaultdict(float)
        for f in voters:
            c = f.char_conf[p] if p < len(f.char_conf) else f.confidence
            score[f.text[p]] += max(c, 1e-6)
        ch, s = max(score.items(), key=lambda kv: kv[1])
        chars.append(ch)
        shares.append(s / sum(score.values()))
    text = "".join(chars)
    exact = [f for f in voters if f.text == text]
    base = max((f.confidence for f in exact), default=float(np.mean([f.confidence for f in voters])))
    return text, min(*shares, gap_share) * base, shares, len(exact)


class ReadEngine:
    def __init__(self, config_path: Path, weights_dir: Path, verify: bool = False, threads: int = 0,
                 device: str = "cpu", backend: str = "torch", country: str | CountryProfile | None = None):
        if threads:
            import torch
            torch.set_num_threads(threads)
        self.cfg = load_config(config_path)
        self.profile = get_profile(country)
        self.reader = PlateReader(self.cfg, weights_dir, device=device, verify=verify, backend=backend,
                                  threads=threads, profile=self.profile)
        self.weights_dir = Path(weights_dir)
        cal = self.weights_dir / "calibration.json"
        self.calibration = json.loads(cal.read_text(encoding="utf-8")) if cal.exists() else {}
        # detections below this score are no plate: part of the release as well
        self.detector_min_score = float(self.calibration.get("detector_min_score", 0.5))
        # second, zoomed localization pass: part of the release, because the threshold was calibrated with it
        self.loc_zoom: float | None = self.calibration.get("loc_zoom")
        m = self.reader.manifest or {}
        self.version = m.get("version", "unversioned")

    # ------------------------------------------------------------------ thresholds
    def default_threshold(self) -> float | None:
        """Site threshold if calibrated on hard data, else the value frozen on validation."""
        if "threshold" in self.calibration:
            return float(self.calibration["threshold"])
        t = self.reader.thresholds.get("crnn", {}).get("threshold")
        return None if t is None else float(t)

    # ------------------------------------------------------------------ one frame
    def read_frame(self, image: np.ndarray, localizer: str = "locnet", decoding: str = "beam",
                   tta: bool = False, with_model_b: bool = True) -> FrameRead:
        r = self.reader
        if r.detector is not None:
            return self._read_detected(image, decoding, tta)
        method = localizer if (localizer != "locnet" or r.locnet is not None) else "hsv"
        corners, loc_ms = r.localize(image, method)
        if self.loc_zoom and method == "locnet":
            t0 = time.perf_counter()
            corners = r.refine_corners(image, corners, self.loc_zoom)
            loc_ms += (time.perf_counter() - t0) * 1000
        if corners is None:
            return FrameRead("", 0.0, [], False, False, "no plate found", None, None, loc_ms, 0.0)
        ok, why = plausible_quad(corners, image.shape, self.profile)
        crop = r.warp(image, corners)
        t0 = time.perf_counter()
        readings: dict[str, Reading] = {}
        if r.crnn is not None:
            readings["crnn"] = self._read_crnn(image, corners, crop, decoding, tta)
        if with_model_b and r.svm is not None:
            readings["svm"] = r.read_svm(crop)
        primary = readings.get("crnn") or readings.get("svm")
        rec_ms = (time.perf_counter() - t0) * 1000 if "crnn" not in readings else readings["crnn"].ms
        text = self.profile.normalize(primary.text) if primary else ""
        return FrameRead(text, primary.confidence if primary else 0.0, list(primary.char_conf) if primary else [],
                         self.profile.valid(text), ok, why, corners, crop, loc_ms, rec_ms,
                         readings["svm"].text if "svm" in readings else "", readings)

    def _read_detected(self, image: np.ndarray, decoding: str, tta: bool) -> FrameRead:
        """One frame of a country with the plate detector. It can answer "no plate", and it can find several:
        then the widest believable one is read, because the car at the barrier is the nearest."""
        r = self.reader
        t0 = time.perf_counter()
        found = detect(r.detector, image, self.detector_min_score)
        loc_ms = (time.perf_counter() - t0) * 1000
        if not found:
            return FrameRead("", 0.0, [], False, False, "no plate found", None, None, loc_ms, 0.0)
        seen = [(d, *plausible_quad(d.corners, image.shape, self.profile), _width(d.corners)) for d in found]
        d, ok, why, width = max(seen, key=lambda s: (s[1], s[3]))
        rivals = sum(s[0] is not d and s[1] and s[3] >= RIVAL_WIDTH * width for s in seen)
        if r.crnn is None:
            return FrameRead("", 0.0, [], False, ok, why, d.corners, r.warp(image, d.corners), loc_ms, 0.0, rivals=rivals)
        # from the side, one row can look as short as two: read both ways, keep the more confident read
        t0 = time.perf_counter()
        reads = []
        for cut in cuts_for_reading(d.corners, self.profile):
            crop = cut(image, d.corners, r.crop_size)
            reads.append((self._read_crnn(image, d.corners, crop, decoding, tta, cut), crop))
        best, crop = max(reads, key=lambda x: x[0].confidence)
        text = self.profile.normalize(best.text)
        return FrameRead(text, best.confidence, list(best.char_conf), self.profile.valid(text), ok, why, d.corners, crop,
                         loc_ms, (time.perf_counter() - t0) * 1000, "", {"crnn": best}, rivals)

    def _read_crnn(self, image, corners, crop, decoding, tta, cut=None) -> Reading:
        r = self.reader
        if not tta:
            return r.read_crnn(crop, decoding)
        # test-time augmentation: the crop plus slightly shifted / scaled quads, read in one batch
        from .models.decode import decode_batch
        t0 = time.perf_counter()
        crops = [crop] + [cut(image, q, r.crop_size) if cut else r.warp(image, q) for q in _jitter_quads(corners)]
        lp = r.crnn_log_probs(crops)
        decoded = decode_batch(lp, "multihead" if r.crnn_head == "multihead" else decoding, r.beam_width,
                               r.plate_lengths, self.profile)
        norm = self.profile.normalize
        frames = [FrameRead(norm(d.text), d.confidence, list(d.char_probs), self.profile.valid(d.text),
                            True, "", None, None, 0, 0) for d in decoded]
        text, conf, _, _ = vote(frames)
        same = [d for d in decoded if norm(d.text) == text]
        char_conf = list(same[0].char_probs) if same else list(decoded[0].char_probs)
        ms = (time.perf_counter() - t0) * 1000
        return Reading("crnn", text, char_conf, conf, ms, None, {"tta_views": len(crops)})

    # ------------------------------------------------------------------ burst
    def read_frames(self, images: list[np.ndarray], allowlist: set[str] | None = None, *,
                    localizer: str = "locnet", decoding: str = "beam", tta: bool = False,
                    min_confidence: float | None = None, with_model_b: bool = True) -> ReadResult:
        t0 = time.perf_counter()
        frames = [self.read_frame(im, localizer, decoding, tta, with_model_b) for im in images]
        text, conf, _, n_exact = vote(frames)
        candidates = [f for f in frames if f.text == text] or frames
        best = max(candidates, key=lambda f: f.confidence) if candidates else None
        threshold = min_confidence if min_confidence is not None else self.default_threshold()
        accept = None if threshold is None else bool(conf >= threshold)
        plausible = best is not None and best.plausible
        warnings = []
        if best is not None and not best.plausible and best.plausible_why:
            warnings.append(f"plate region: {best.plausible_why}")
        if images and min(images[0].shape[:2]) < 240:
            warnings.append("low-resolution image")
        if best is None or best.corners is None:
            dec = GateDecision(REVIEW, "No plate found", "")
        else:
            dec = decide(text, accept, allowlist, plausible, self.profile)
        if any(f.rivals for f in frames):
            warnings.append("more than one plate in the picture")
            if dec.action != REVIEW:
                dec = GateDecision(REVIEW, "More than one plate in the picture", dec.plate, dec.match)
        total = (time.perf_counter() - t0) * 1000
        return ReadResult(text, conf, accept, dec, frames, best, n_exact, total, self.version, threshold, warnings,
                          self.profile.code)


def _width(corners: np.ndarray) -> float:
    return float(np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3])) / 2


def _jitter_quads(corners: np.ndarray) -> list[np.ndarray]:
    """Four extra views of the plate: grown, shrunk, shifted left and right by a few percent."""
    c = np.asarray(corners, dtype=np.float32)
    centre = c.mean(axis=0)
    w = np.linalg.norm(c[1] - c[0])
    out = [centre + (c - centre) * s for s in (1.06, 0.96)]
    for dx in (-0.03, 0.03):
        out.append(c + np.array([dx * w, 0], dtype=np.float32))
    return out

