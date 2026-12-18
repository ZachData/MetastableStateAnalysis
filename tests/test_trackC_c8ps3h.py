"""C8′ (s3h)'s rules (`trackC_writeup/c8ps3h.py`, X1c): the rank rule's interval and label, R_h, on planted values."""
import math

import numpy as np
import pytest

from trackC_writeup import c8ps3h as h

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

PTS = {"A": (0.21, 0.46), "F": (0.51, 0.97), "G": (0.55, 2.93)}     # the design's three points (c, S)


@pytest.mark.parametrize("c, lo, hi", [
    (0.10, -math.inf, 0.46),         # below A: open at the low end
    (0.35, 0.46, 0.97),              # between A and F
    (0.60, 2.93, math.inf),          # above G: open at the high end
    (0.50, 0.46, 2.93),              # ties F (0.01): both slots beside F
    (0.53, 0.46, math.inf),          # ties F and G (0.02 each): every slot beside either
    (0.22, -math.inf, 0.97),         # ties A from above
])
def test_predicted_interval(c, lo, hi):
    iv = h.predicted_interval(c, PTS)
    assert (iv["lo"], iv["hi"]) == (lo, hi)
    assert iv["order_by_c"] == ["A", "F", "G"] and iv["monotone_S_in_c"]


def test_predicted_interval_non_monotone_S_uses_min_max():
    iv = h.predicted_interval(0.4, {"A": (0.2, 3.0), "F": (0.6, 1.0)})
    assert (iv["lo"], iv["hi"]) == (1.0, 3.0) and not iv["monotone_S_in_c"]


def test_predicted_interval_refuses_nan_and_shared_c():
    with pytest.raises(h.C8ps3hRefused):
        h.predicted_interval(float("nan"), PTS)
    with pytest.raises(h.C8ps3hRefused):
        h.predicted_interval(0.3, {"A": (0.2, 1.0), "F": (0.2, 2.0)})


@pytest.mark.parametrize("ci, label", [
    ((1.0, 2.0), h.HOLDS), ((0.97, 2.93), h.HOLDS), ((3.0, 4.0), h.BROKEN), ((0.1, 0.4), h.BROKEN),
    ((0.5, 3.5), h.UNCLEAR), ((0.9, 1.2), h.UNCLEAR)])
def test_rank_rule(ci, label):
    assert h.rank_rule(ci, 0.97, 2.93) == label


def test_rank_rule_open_ends_and_bad_ci():
    assert h.rank_rule((5.0, 9.0), 2.93, math.inf) == h.HOLDS
    assert h.rank_rule((-1.0, 0.2), -math.inf, 0.46) == h.HOLDS
    with pytest.raises(h.C8ps3hRefused):
        h.rank_rule((2.0, 1.0), 0, 1)


def test_c_of_is_the_mean_of_three_group_medians():
    comp = {"mlp": {"dir_cos": 0.6, "sqrt_v_corr": 0.9}, "attn": {"dir_cos": 0.3}, "other": {"dir_cos": 0.0},
            "n": 3}
    assert h.c_of(comp) == pytest.approx(0.3)
    with pytest.raises(h.C8ps3hRefused):
        h.c_of({"mlp": {"dir_cos": 0.6}})


def test_r_h_labels_on_planted_s():
    S_E = 5.0
    assert h.r_h(True, np.full(64, 3.0), S_E)["R_h"] == "keeps"
    assert h.r_h(True, np.full(64, 0.2), S_E)["R_h"] == "damps"
    r = h.r_h(True, np.full(64, 1.0), S_E, sG=np.full(64, 2.93))
    assert r["R_h"] == "graded" and r["robust"] and r["H_against_G"] == "below"
    assert h.r_h(False, np.full(64, 1.0), S_E)["R_h"] != "graded"


def test_r_h_matches_s3gs_rule():
    from trackC_writeup import c8ps3g as g
    x = np.random.default_rng(1).normal(1.5, 2.0, 256)
    a, b = h.r_h(True, x, 5.0), g.r_g(True, x, 5.0)
    assert (a["R_h"], a["S_H"], a["ci_S_H"], a["robust"]) == (b["R_g"], b["S_G"], b["ci_S_G"], b["robust"])


def test_rooted_on_state_h():
    assert h.RUNS == ("XH_3", "XH0_3") and h.REBUILD == "H256" and h.ROOTS["XH_3"].parent.name == "s3h"
    assert h.ROOTS["XG_3"].parent.name == "s3g" and h.OUT.endswith("s3h")
