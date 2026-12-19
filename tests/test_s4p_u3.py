"""S4′ U3 (Qc′): the pure parts of `trackS_subspace/s4p_u3.py`."""
import numpy as np
import pytest

from trackS_subspace import s4p_u3 as u3

pytestmark = pytest.mark.pure


def test_qc_steps_snap_and_dedupe():
    grid = [0, 100, 200, 300, 600, 900, 1200, 40000]
    assert u3.qc_steps(600, grid) == [300, 600, 1200, 40000]
    assert u3.qc_steps(None, grid) == []
    assert u3.qc_steps(40000, grid) == [1200, 40000]          # 2 r and r both snap to the last


def test_rise_under_floor():
    grid = list(range(10))
    v = [0, 0, 0, 0.01, 0.05, 0.066, 0.06, 0.05, 0.04, 0.03]
    assert u3.rise_under(v, grid, 0.1)["rise"] is None
    assert u3.rise_under(v, grid, 0.011)["rise"] == 4          # med3 ≥ P/2 first at 4


def test_allowed_keys_and_picks():
    a = u3.allowed_keys(5, [2])
    assert not a[:, 0].any() and not a[:, 2].any()
    assert a[4, 1] and a[4, 4] and not a[3, 4]
    S = np.array([[0, 0, 0, 0, 0], [9, 1, 0, 0, 0], [9, 1, 5, 0, 0], [9, 1, 5, 2, 0], [9, 1, 5, 2, 3]], float)
    # row 3: keys 1, 3 allowed (0 and 2 out) → argmax 3; row 4: keys 1, 3, 4 → 4
    assert u3.picks(S, a, np.array([3, 4]), np.array([3, 4])).tolist() == [True, True]
    assert u3.picks(S, a, np.array([3]), np.array([1])).tolist() == [False]


def test_table_cells():
    p = np.array([1, 1, 0, 0, 1], bool)
    c = np.array([1, 0, 1, 0, 0], bool)
    assert u3.table_cells(p, c).tolist() == [2, 1, 1, 1]


def test_offset_class():
    assert u3.offset_class(np.array([0, 1, 2, 7])).tolist() == [0, 1, 2, 2]


def test_jackknife_matches_brute_force():
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 20, size=(10, 4))
    jk = u3.jackknife_fp(counts)
    f = counts[:, 0].sum() / counts[:, :2].sum()
    loo = [np.delete(counts, q, 0)[:, 0].sum() / np.delete(counts, q, 0)[:, :2].sum() for q in range(10)]
    se = np.sqrt(9 / 10 * ((np.array(loo) - np.mean(loo)) ** 2).sum())
    assert jk["f_P"] == pytest.approx(f)
    assert jk["se"] == pytest.approx(se)
    assert jk["ci"][0] < f < jk["ci"][1]


def test_read_class_rules():
    Q = 20
    pos = np.tile([10, 0, 0, 0], (Q, 1))
    assert u3.read_class(pos)["reading"] == "positional"
    con = np.tile([0, 10, 0, 0], (Q, 1))
    assert u3.read_class(con)["reading"] == "content"
    mix = np.tile([5, 5, 0, 0], (Q, 1))
    assert u3.read_class(mix)["reading"] == "mixed"
    few = np.tile([1, 1, 0, 0], (Q, 1))                         # 40 separable < 50
    assert u3.read_class(few)["reading"] == "not separable on this toy"
    both = np.tile([5, 0, 6, 0], (Q, 1))                        # both 120 of 220 > ½
    assert u3.read_class(both)["reading"] == "not separable on this toy"


def test_plant_check_and_verdict():
    ok = u3.plant_check("P", [60, 0, 30, 2])                   # cover 90/92, main 60/60
    assert ok["evaluable"] and ok["passed"]
    bad = u3.plant_check("P", [30, 30, 30, 0])                  # main 0.5, cover 60/90 < 0.95
    assert bad["evaluable"] and not bad["passed"]
    none = u3.plant_check("C", [10, 10, 0, 0])
    assert not none["evaluable"]
    assert u3.gate_verdict({"P": [ok, none], "C": [none]})["passed"] is False      # C: none evaluable
    good_c = u3.plant_check("C", [0, 60, 10, 0])
    assert u3.gate_verdict({"P": [ok], "C": [good_c, none]})["passed"] is True
    assert u3.gate_verdict({"P": [ok, bad], "C": [good_c]})["passed"] is False
