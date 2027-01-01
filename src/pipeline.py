"""End-to-end inference: localize -> warp -> recognize with both models.

Used by the evaluation script (latency, E3) and the Streamlit GUI.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from . import manifest
from .countries import DEFAULT, CountryProfile, get_profile
from .data.dataset import to_tensor
from .data.warp import bbox_from_corners, crop_for_reading, denormalize_corners
from .models.crnn import CRNN, MultiHeadRecognizer
from .models.decode import Decoded, decode_batch
from .models.detector import load_detector
from .models.hog_svm import HOGSVMRecognizer
from .models.hsv_localizer import localize_hsv
from .models.locnet import LocNet


def load_locnet(path: str | Path, device="cpu") -> LocNet:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    lc = ckpt["config"]["locnet"]
    m = LocNet(lc["channels"], lc["dropout"])
    m.load_state_dict(ckpt["state_dict"])
    return m.to(device).eval()


def plate_lengths(path: str | Path, profile: CountryProfile = DEFAULT) -> tuple[int, ...] | None:
    """Plate lengths the recognizer was trained for (course model: 7; product model: 7 and 8).
    None: every format of the country."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    lengths = ckpt["config"]["crnn"].get("plate_lengths", profile.default_lengths)
    return tuple(lengths) if lengths else None


def load_recognizer(path: str | Path, device="cpu", profile: CountryProfile = DEFAULT) -> tuple[torch.nn.Module, str]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    trained_for = get_profile(ckpt["config"].get("country"))     # checkpoints before profiles are Chinese
    if trained_for is not profile:
        raise ValueError(f"{path} reads {trained_for.name} plates, not {profile.name} ones")
    rc = ckpt["config"]["crnn"]
    if rc["head"] == "multihead":
        m: torch.nn.Module = MultiHeadRecognizer()
    else:
        m = CRNN(profile.num_classes, hidden=rc["lstm_hidden"], use_lstm=rc["use_lstm"])
    m.load_state_dict(ckpt["state_dict"])
    return m.to(device).eval(), rc["head"]


def file_size_mb(path: str | Path) -> float:
    return Path(path).stat().st_size / 2**20


@dataclass
class Reading:
    model: str
    text: str
    char_conf: list[float]
    confidence: float
    ms: float
    accept: bool | None = None
    extra: dict = field(default_factory=dict)


class PlateReader:
    def __init__(self, cfg: dict, weights_dir: str | Path | None = None, device: str = "cpu",
                 verify: bool = False, backend: str = "torch", threads: int = 0, profile: CountryProfile = DEFAULT):
        self.cfg = cfg
        self.profile = profile
        self.device = torch.device(device)
        wd = Path(weights_dir or cfg["paths"]["weights_dir"])
        # verify=True (product): refuse weight files that do not match their manifest.json
        self.manifest = manifest.verify(wd, required=True) if verify else manifest.load(wd)
        if self.manifest and get_profile(self.manifest.get("country")) is not profile:
            raise manifest.ManifestError(f"{wd} holds the release for '{self.manifest.get('country', 'cn')}', "
                                         f"but this site reads {profile.name} plates (PLATE_COUNTRY={profile.code})")
        self.loc_size = tuple(cfg["preprocess"]["loc_size"])
        self.crop_size = tuple(cfg["preprocess"]["crop_size"])
        self.mean, self.std = cfg["preprocess"]["mean"], cfg["preprocess"]["std"]
        self.beam_width = cfg["crnn"]["beam_width"]

        self.locnet = load_locnet(wd / "locnet.pt", self.device) if (wd / "locnet.pt").exists() else None
        # finds any number of plates or none; a release has either this or LocNet
        self.detector = load_detector(wd / "detector.pt", self.device) if (wd / "detector.pt").exists() else None
        self.crnn, self.crnn_head = (load_recognizer(wd / "crnn.pt", self.device, profile)
                                     if (wd / "crnn.pt").exists() else (None, "ctc"))
        self.plate_lengths = plate_lengths(wd / "crnn.pt", profile) if self.crnn is not None else None
        self.svm = HOGSVMRecognizer.load(wd / "hog_svm.joblib") if (wd / "hog_svm.joblib").exists() else None
        tpath = wd / "thresholds.json"
        self.thresholds = json.loads(tpath.read_text(encoding="utf-8")) if tpath.exists() else {}
        # backend "onnx": run LocNet and the CRNN with ONNX Runtime (faster on CPU) when exported
        self.onnx = None
        finder = "locnet.onnx" if self.detector is None else "detector.onnx"
        if backend == "onnx" and (wd / "crnn.onnx").exists() and (wd / finder).exists():
            from .onnx_backend import OnnxNets
            self.onnx = OnnxNets(wd, threads)
            if self.detector is not None:
                self.detector = self.onnx.run_detector
        self.backend = "onnx" if self.onnx is not None else "torch"
        self.sizes_mb = {name: file_size_mb(wd / f) for name, f in
                         [("locnet", "locnet.pt"), ("detector", "detector.pt"), ("crnn", "crnn.pt"), ("svm", "hog_svm.joblib")] if (wd / f).exists()}

    # ------------------------------------------------------------ localization
    @torch.no_grad()
    def localize_locnet(self, image: np.ndarray) -> np.ndarray:
        h0, w0 = image.shape[:2]
        x = cv2.resize(image, (self.loc_size[1], self.loc_size[0]), interpolation=cv2.INTER_AREA)
        if self.onnx is not None:
            from .onnx_backend import normalize
            pred = self.onnx.run_locnet(normalize(x, self.mean, self.std)[None])[0]
            return denormalize_corners(pred, w0, h0)
        pred = self.locnet(to_tensor(x, self.mean, self.std)[None].to(self.device))[0].cpu().numpy()
        return denormalize_corners(pred, w0, h0)

    def refine_corners(self, image: np.ndarray, corners: np.ndarray, zoom: float) -> np.ndarray:
        """Second LocNet pass on a window around the first answer, in which the plate takes 1/zoom of the width.

        LocNet sees the whole photo at low resolution, so far plates cover few pixels. The window keeps
        the photo's aspect ratio, because LocNet was trained on whole photos.
        """
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox_from_corners(corners)
        ww = min(max(x2 - x1, 16.0) * zoom, w)
        wh = min(ww * h / w, h)
        left = int(np.clip((x1 + x2) / 2 - ww / 2, 0, w - ww))
        top = int(np.clip((y1 + y2) / 2 - wh / 2, 0, h - wh))
        window = image[top:top + max(int(wh), 1), left:left + int(ww)]
        return self.localize_locnet(window) + np.array([left, top], dtype=np.float32)

    def localize(self, image: np.ndarray, method: str = "locnet") -> tuple[np.ndarray | None, float]:
        t0 = time.perf_counter()
        if method == "locnet":
            if self.locnet is None:
                raise RuntimeError("locnet.pt not found in the weights folder")
            corners = self.localize_locnet(image)
        else:
            corners = localize_hsv(image)
        return corners, (time.perf_counter() - t0) * 1000

    def warp(self, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
        return crop_for_reading(image, corners, self.crop_size, self.profile)

    # ------------------------------------------------------------ recognition
    def _accept(self, model: str, confidence: float) -> bool | None:
        t = self.thresholds.get(model, {}).get("threshold")
        return None if t is None else bool(confidence >= t)

    @torch.no_grad()
    def crnn_log_probs(self, crops: list[np.ndarray]) -> np.ndarray:
        if self.onnx is not None:
            from .onnx_backend import normalize
            return self.onnx.run_crnn(np.stack([normalize(c, self.mean, self.std) for c in crops]))
        x = torch.stack([to_tensor(c, self.mean, self.std) for c in crops]).to(self.device)
        return self.crnn(x).float().cpu().numpy()

    def read_crnn(self, crop: np.ndarray, method: str = "beam") -> Reading:
        if self.crnn is None:
            raise RuntimeError("crnn.pt not found in the weights folder")
        t0 = time.perf_counter()
        lp = self.crnn_log_probs([crop])
        d: Decoded = decode_batch(lp, "multihead" if self.crnn_head == "multihead" else method, self.beam_width,
                                  self.plate_lengths, self.profile)[0]
        ms = (time.perf_counter() - t0) * 1000
        return Reading("crnn", d.text, d.char_probs, d.confidence, ms, self._accept("crnn", d.confidence))

    def read_svm(self, crop: np.ndarray) -> Reading:
        if self.svm is None:
            raise RuntimeError("hog_svm.joblib not found in the weights folder")
        r = self.svm.predict(crop)
        return Reading("svm", r.text, r.char_margins, r.confidence, r.ms, self._accept("svm", r.confidence),
                       {"segmentation_fallback": r.fallback})

    def read(self, image: np.ndarray, localizer: str = "locnet") -> dict:
        corners, loc_ms = self.localize(image, localizer)
        out = {"corners": corners, "loc_ms": loc_ms, "crop": None, "readings": {}}
        if corners is None:
            return out
        crop = self.warp(image, corners)
        out["crop"] = crop
        if self.crnn is not None:
            out["readings"]["crnn"] = self.read_crnn(crop)
        if self.svm is not None:
            out["readings"]["svm"] = self.read_svm(crop)
        return out
