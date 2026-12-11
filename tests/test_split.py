import pandas as pd
import pytest

from src.data.split import check_no_overlap, records_from_paths, sample

GOOD = "ccpd_base/025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg"
PLACEHOLDER = "ccpd_base/1-1_1-1&1_2&2-2&2_1&2_1&1_2&1-0_24_0_0_0_0_0-1-1.jpg"


def test_records_drop_bad_and_placeholder():
    df, dropped = records_from_paths([GOOD, PLACEHOLDER, "ccpd_np/x.jpg"], "base")
    assert len(df) == 1 and dropped == 2
    assert df.loc[0, "text"] == "皖AY339S"
    assert df.loc[0, "tl_x"] == 154


def test_sample_is_deterministic():
    df = pd.DataFrame({"path": [f"p{i}" for i in range(100)]})
    a, b = sample(df, 10, seed=42), sample(df, 10, seed=42)
    assert list(a["path"]) == list(b["path"])
    assert len(sample(df, 1000, seed=42)) == 100


def test_overlap_detected():
    a = pd.DataFrame({"path": ["x", "y"]})
    b = pd.DataFrame({"path": ["y", "z"]})
    with pytest.raises(RuntimeError):
        check_no_overlap({"train": a, "test": b})
