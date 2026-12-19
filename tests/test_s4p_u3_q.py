"""S4′ U3's re-reads (`trackS_subspace/s4p_u3_q.py`): the pure parts."""
import pytest

from trackS_subspace import s4p_u3_q as q

pytestmark = pytest.mark.pure


def test_rise_kind():
    assert q.rise_kind({"step": 120, "status": "read"}) == "read"
    assert q.rise_kind({"step": None, "status": "no rise"}) == "no rise"
    assert q.rise_kind({"step": 1778, "status": "refused by its gate"}) == "missing"


def test_positions_two_ways():
    kinds, pos = ["read", "no rise", "missing"], [10, None, None]
    assert q.positions(kinds, pos, 323, "missing") == [10]
    assert q.positions(kinds, pos, 323, "censored") == [10, 323]


def test_compare_needs_both_arms():
    assert q.compare([], [1, 2])["compared"] is False
    c = q.compare([1, 2], [10, 11])
    assert c["compared"] and c["separated"] and c["side"] == "before"


def test_rise_under_floor():
    v = [0, 0, 0, 0.01, 0.05, 0.066, 0.06, 0.05, 0.04, 0.03]
    g = list(range(10))
    assert q.rise_under(v, g, 0.1)["rise"] is None
    assert q.rise_under(v, g, 0.011)["rise"] == 4
