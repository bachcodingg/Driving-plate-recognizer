import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.synthetic import make_dataset, synthetic_config  # noqa: E402
from src.utils.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def synth_cfg(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    make_dataset(out, n=24, seed=0)
    return synthetic_config(load_config(ROOT / "config.yaml"), out)
