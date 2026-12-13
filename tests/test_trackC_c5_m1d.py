"""C5 M1d (`design-C5m1d.md`): the row sets, the survival rule and the planted checks (K3)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1d as d


def test_dedup_keeps_first_occurrence_in_position_order():
    ids = [5, 6, 5, 7, 6, 8]
    k = d.keep_dedup(ids)
    assert k.tolist() == [0, 1, 3, 5] and k[0] == 0
    assert len({ids[i] for i in k}) == len(k)


def test_sub_is_fixed_per_prompt_and_draw_and_has_dedup_size():
    a, b, c = d.keep_sub("p", 0, 50, 20), d.keep_sub("p", 0, 50, 20), d.keep_sub("p", 1, 50, 20)
    assert a.tolist() == b.tolist() and a.tolist() != c.tolist()
    assert len(a) == 20 and len(set(a.tolist())) == 20 and a.max() < 50


def test_survival_rule_order_and_bars():
    loc = lambda s: {"step": s, "reading": "located"}
    none = {"step": None, "reading": "no change"}
    full = [loc(512)] * 10
    assert d.survival(full, [loc(512)] * 8 + [loc(1000)] * 2)["label"] == "survives"
    assert d.survival(full, [loc(512)] * 2 + [loc(1000)] * 8)["label"] == "moves"
    assert d.survival(full, [loc(512)] * 5 + [loc(1000)] * 5)["label"] == "mixed"
    assert d.survival(full, [none] * 5 + [loc(512)] * 5)["label"] == "not read"


def test_frame_clouds_centre_over_the_kept_rows():
    rng = np.random.default_rng(0)
    U = rng.normal(size=(30, 8)) + 3.0
    U = (U / np.linalg.norm(U, axis=1, keepdims=True)).astype(np.float32)
    rows = np.arange(0, 30, 2)
    c = d.frame_clouds([U], rows, "cen")[0]
    assert c.shape == (15, 8) and np.allclose(np.linalg.norm(c, axis=1), 1.0)
    assert np.allclose(d.frame_clouds([U], rows, "raw")[0], U[rows])


def test_planted_checks_pass():
    r = d.planted_checks()
    assert all(r["checks"].values()) and r["V_by_arm"]["dedup"] == 0
