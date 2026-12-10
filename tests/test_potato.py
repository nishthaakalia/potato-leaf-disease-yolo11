import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from potatocv import data  # noqa: E402


def test_dhash_identical_and_different(tmp_path):
    a = Image.fromarray(np.tile(np.arange(64, dtype=np.uint8) * 4, (64, 1)))
    b = Image.fromarray(np.tile(np.arange(64, dtype=np.uint8)[::-1] * 4, (64, 1)))
    a.save(tmp_path / "a.png"); a.save(tmp_path / "a2.png"); b.save(tmp_path / "b.png")
    ha, ha2, hb = (data.dhash(tmp_path / f) for f in ("a.png", "a2.png", "b.png"))
    assert ha == ha2 and bin(ha ^ hb).count("1") > 32


def test_groups_link_near_duplicates():
    h = np.array([0b0, 0b1, 0b1111111111111111, 0xFFFF000000000000], dtype=np.uint64)
    g, pairs = data.near_duplicate_groups(h, max_dist=4)
    assert g[0] == g[1] and len(set(g)) == 3 and pairs == 1


def test_group_split_keeps_groups_together():
    df = pd.DataFrame({"y": [0] * 60 + [1] * 40})
    groups = np.repeat(np.arange(50), 2)
    s = data.group_split(df, groups, seed=1)
    assert pd.Series(s).groupby(groups).nunique().max() == 1
    assert set(s) == {"train", "val", "test"}


@pytest.mark.skipif(not (ROOT / "outputs" / "results.json").exists(), reason="run python run.py first")
def test_results_consistent():
    r = json.loads((ROOT / "outputs" / "results.json").read_text())
    cm = np.array(r["metrics"]["confusion_matrix"])
    assert cm.sum() == r["metrics"]["test_images"]
    assert abs(np.trace(cm) / cm.sum() - r["metrics"]["test_top1"]) < 1e-9
    assert r["audit"]["cross_split_groups"] == 0
