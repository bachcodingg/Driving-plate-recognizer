from src.data.dataset import read_split
from src.data.eda import counts_table


def test_counts_table(synth_cfg):
    splits = {n: read_split(synth_cfg, n) for n in ("train", "val", "test")}
    counts = counts_table(splits)
    assert set(counts["split"]) == {"train", "val", "test"}
    assert counts["images"].sum() == sum(len(d) for d in splits.values())
