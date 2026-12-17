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
    i512 = recs["prefix_set"].index(l2k.l2p.MAX_TOKENS)               # the count, recomputed from the records (CodeRabbit round 5)
    items_t = l2k.item_mid(recs["rho"][..., i512][recs["steps"].index(recs["steps"][1])])
    prompts_t = np.median(PP[1][:, l2k.MID], 1)
    assert t["n_above_library_median"] == int((prompts_t > np.median(items_t)).sum())
    with pytest.raises(l2k.L2kRefused):                   # a wrong 7-series is refused (restored: CodeRabbit on #486)
        l2k.tables(recs, "pythia-70m", subsets, tmp_path, np.asarray(u2_series) + 0.01, recs["steps"][1], sub_min=30)


def test_n_above_the_median_through_tables(tmp_path, monkeypatch):
    """CodeRabbit on #486: the bimodal counterexample through `tables` itself. Items at 0.2 and 0.4 (median 0.3): a
    prompt at 0.35 is counted, one exactly at the median is not (strict), the other five (0.1) are not."""
    g = np.random.default_rng(0)
    recs = _fake_recs(g, 80)["pythia-70m"]
    vals = np.r_[0.35, 0.3, np.full(5, 0.1)]
    PP = np.broadcast_to(vals[None, :, None], (len(recs["steps"]), 7, 5)).copy()
    monkeypatch.setattr(l2k, "prompt_series", lambda u2, name, steps: PP)
    monkeypatch.setattr(l2k, "item_mid", lambda A: np.r_[np.full(512, 0.2), np.full(512, 0.4)])
    subsets = np.asarray(["A"] * 50 + ["B"] * 30)
    t = l2k.tables(recs, "pythia-70m", subsets, tmp_path, l2k.series_of(PP).tolist(), recs["steps"][1], sub_min=30)
    assert t["n_above_library_median"] == 1
    assert t["percentile_of_each_prompt"][l2k.V1[0]] == 50.0     # the percentile alone would not count it


def test_n_above_the_median_is_a_comparison_with_the_median_not_the_fiftieth_percentile(tmp_path):
    """CodeRabbit round 5: with 512 items at 0.2 and 512 at 0.4 the median is 0.3 and a prompt at 0.35 is above it
    while its percentile is exactly 50. The count must read the value."""
    items = np.r_[np.full(512, 0.2), np.full(512, 0.4)]
    assert l2k.percentile_of(0.35, items) == 50.0 and 0.35 > np.median(items)


def test_modes_are_listed_in_a_fixed_order_on_a_tie():
    votes = ["Github", "DM Mathematics", "Github", "DM Mathematics", "Wikipedia (en)", "USPTO Backgrounds"]
    assert l2k.modal_votes(votes) == (["DM Mathematics", "Github"], 2)
    assert l2k.modal_votes(votes[::-1]) == (["DM Mathematics", "Github"], 2)          # input order does not matter
    assert l2k.modal_votes(["a"] * 5 + ["b"]) == (["a"], 5)
