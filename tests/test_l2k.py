"""X11b (`prompt_library/l2k.py`, design-L.md "X11b"): descriptive tables on L′ (a)'s records; refuses when its
known answers fail."""
import json

import numpy as np
import pytest

pytestmark = pytest.mark.deps  # l2 imports t5c, transformers
from prompt_library import l2k
from tests.test_l2p import _fake_recs


def test_percentile_of_is_a_mid_rank():
    pop = np.arange(10.0)
    assert l2k.percentile_of(4.5, pop) == 50.0 and l2k.percentile_of(-1, pop) == 0.0 and l2k.percentile_of(20, pop) == 100.0
    assert l2k.percentile_of(3.0, pop) == 35.0                 # 3 below, one tie counted half


def test_nearest_picks_the_smallest_largest_gap():
    best, d = l2k.nearest(np.array([0.1, 0.5]), {"a": np.array([0.1, 0.9]), "b": np.array([0.2, 0.4])})
    assert best == "b" and d["a"] == pytest.approx(0.4) and d["b"] == pytest.approx(0.1)


def test_item_mid_is_the_median_of_the_middle_states():
    A = np.array([[9.0, 1.0, 3.0, 2.0, 9.0], [0.0, 5.0, 4.0, 6.0, 0.0]])
    assert l2k.item_mid(A).tolist() == [2.0, 5.0]


def test_tables_on_fake_records(tmp_path):
    g = np.random.default_rng(0)
    recs = _fake_recs(g, 80)["pythia-70m"]
    for s in recs["steps"]:                               # T5 U2's per-prompt records for the fake steps
        d = tmp_path / "pythia-70m"
        d.mkdir(exist_ok=True)
        (d / f"step{s}.json").write_text(json.dumps({"rho_per_prompt": (0.5 + 0.1 * g.random((7, 5))).tolist()}))
    PP = l2k.prompt_series(tmp_path, "pythia-70m", recs["steps"])
    u2_series = l2k.series_of(PP).tolist()
    subsets = np.asarray(["A"] * 50 + ["B"] * 30)
    t = l2k.tables(recs, "pythia-70m", subsets, tmp_path, u2_series, recs["steps"][1], sub_min=30)
    assert set(t["gap_by_subset"]) == {"A", "B"} and len(t["percentile_of_each_prompt"]) == 7
    assert all(0 <= v <= 100 for v in t["percentile_of_each_prompt"].values())
    with pytest.raises(l2k.L2kRefused):                   # a wrong 7-series is refused
        l2k.tables(recs, "pythia-70m", subsets, tmp_path, [x + 0.01 for x in u2_series], recs["steps"][1], sub_min=30)
