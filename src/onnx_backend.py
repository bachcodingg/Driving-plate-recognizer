"""ONNX Runtime backend: export LocNet, the plate detector and the CRNN to ONNX and run them without PyTorch autograd.

    python -m src.onnx_backend export --weights build/release

ONNX Runtime is faster than eager PyTorch on CPU for these small networks and runs on edge boards
(ARM, NPUs via execution providers). The exported graphs are checked against PyTorch on random input
before they are written. PlateReader uses them when PLATE_BACKEND=onnx (the default when the files
exist in the release).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

OPSET = 17


def normalize(img: np.ndarray, mean, std) -> np.ndarray:
    """HWC uint8 -> CHW float32, the numpy twin of src.data.dataset.to_tensor."""
    x = img.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


class OnnxNets:
    def __init__(self, weights_dir: Path, threads: int = 0):
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        # The two sessions run in turn. Idle threads that busy-wait would take the cores from the other
        # session: on a 14-core laptop that made one read three times slower.
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self.locnet = ort.InferenceSession(str(weights_dir / "locnet.onnx"), so, providers=prov) \
            if (weights_dir / "locnet.onnx").exists() else None
        self.crnn = ort.InferenceSession(str(weights_dir / "crnn.onnx"), so, providers=prov) \
            if (weights_dir / "crnn.onnx").exists() else None
        self.detector = ort.InferenceSession(str(weights_dir / "detector.onnx"), so, providers=prov) \
            if (weights_dir / "detector.onnx").exists() else None

    def run_locnet(self, x: np.ndarray) -> np.ndarray:
        return self.locnet.run(None, {"image": x})[0]

    def run_detector(self, x):
        """Takes and gives PyTorch tensors, so that src.models.detector.detect can use it like the network."""
        import torch
        return tuple(torch.from_numpy(v) for v in self.detector.run(None, {"photo": x.numpy()}))

    def run_crnn(self, x: np.ndarray) -> np.ndarray:
        return self.crnn.run(None, {"crop": x})[0]


def export(weights_dir: Path, cfg: dict) -> list[Path]:
    import torch

    from .countries import get_profile
    from .pipeline import load_locnet, load_recognizer

    out = []
    h, w = cfg["preprocess"]["loc_size"]
    ch, cw = cfg["preprocess"]["crop_size"]
    jobs = []
    if (weights_dir / "locnet.pt").exists():
        jobs.append(("locnet", load_locnet(weights_dir / "locnet.pt"), torch.randn(1, 3, h, w), "image"))
    if (weights_dir / "crnn.pt").exists():
        jobs.append(("crnn", load_recognizer(weights_dir / "crnn.pt", profile=get_profile(cfg.get("country")))[0], torch.randn(1, 3, ch, cw), "crop"))
    for name, model, dummy, in_name in jobs:
        path = weights_dir / f"{name}.onnx"
        torch.onnx.export(model, dummy, str(path), input_names=[in_name], output_names=["out"],
                          dynamic_axes={in_name: {0: "batch"}, "out": {0: "batch"}}, opset_version=OPSET,
                          dynamo=False)
        # check numerics against PyTorch on a batch of 3
        import onnxruntime as ort

        x = torch.randn(3, *dummy.shape[1:])
        with torch.no_grad():
            ref = model(x).numpy()
        got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {in_name: x.numpy()})[0]
        err = float(np.abs(ref - got).max())
        if err > 1e-3:
            path.unlink()
            raise RuntimeError(f"{name}: ONNX output differs from PyTorch by {err:.2e}")
        print(f"{path}: max |diff| vs PyTorch {err:.2e}")
        out.append(path)
    if (weights_dir / "detector.pt").exists():
        out.append(export_detector(weights_dir))
    return out


def export_detector(weights_dir: Path) -> Path:
    """The detector takes photos of any size that is a multiple of 32, so height and width stay open."""
    import onnxruntime as ort
    import torch

    from .models.detector import load_detector

    model, path = load_detector(weights_dir / "detector.pt"), weights_dir / "detector.onnx"
    size = {2: "height", 3: "width"}
    torch.onnx.export(model, torch.randn(1, 3, 256, 320), str(path), input_names=["photo"], output_names=["heat", "quad"],
                      dynamic_axes={"photo": size, "heat": {2: "rows", 3: "columns"}, "quad": {2: "rows", 3: "columns"}},
                      opset_version=OPSET, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for h, w in ((256, 320), (448, 192)):
        x = torch.rand(1, 3, h, w) * 2 - 1
        with torch.no_grad():
            ref = [v.numpy() for v in model(x)]
        err = max(float(np.abs(a - b).max()) for a, b in zip(ref, session.run(None, {"photo": x.numpy()})))
        if err > 1e-3:
            path.unlink()
            raise RuntimeError(f"detector: ONNX output differs from PyTorch by {err:.2e}")
    print(f"{path}: max |diff| vs PyTorch {err:.2e}")
    return path


def main() -> None:
    from .utils.config import REPO_ROOT, load_config

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["export"])
    ap.add_argument("--weights", type=Path, default=REPO_ROOT / "weights" / "cn")
    a = ap.parse_args()
    export(a.weights, load_config(REPO_ROOT / "config.yaml"))


if __name__ == "__main__":
    main()
