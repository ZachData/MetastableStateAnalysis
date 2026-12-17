"""X19g′'s plan and rule on constructed inputs (no model, no data)."""
import pytest

from trackC_writeup import x19p_g as g

pytestmark = pytest.mark.pure


def test_layer_mates_and_plan():
    cat = g.catalogue()
    members = [(5, 2), (7, 8), (12, 5), (8, 6)]
    assert len(g.layer_mates((5, 2), cat)) == 15
    assert len(g.layer_mates((7, 8), cat)) == 14          # L7H1 is in the catalogue too
    assert len(g.layer_mates((8, 6), cat)) == 14          # and L8H9
    assert all(c not in cat for m in members for c in g.layer_mates(m, cat))
    p = g.plan(members, cat)
    names = [n for n, _, _ in p]
    assert len(names) == len(set(names)) == 8 + 15 + 14 + 15 + 14
    assert all(len(w) == 1 for _, w, _ in p)


def test_reading():
    j = -0.029
    o = {"a": "survives", "b": "weakened", "c": "survives", "d": "survives"}
    assert g.reading(o, {"a": 0, "b": -0.02, "c": 0, "d": 0}, j) == "one head's"
    assert g.reading(o, {"a": 0, "b": -0.01, "c": 0, "d": 0}, j) == "graded"
    o2 = dict(o, c="lost")
    assert g.reading(o2, {"a": 0, "b": -0.02, "c": -0.02, "d": 0}, j) == "spread"
    assert g.reading({k: "survives" for k in o}, {k: 0 for k in o}, j) == "joint only"


def test_an_unread_cell_is_not_read_whatever_its_outcome():
    assert g.cell_outcome("weakened", True, True) == "weakened"
    assert g.cell_outcome("weakened", False, True) == "not read"
    assert g.cell_outcome("survives", False, True) == "not read"
    assert g.cell_outcome("survives", True, False) == "not resolvable"


def test_the_fingerprint_covers_n_heads(monkeypatch):
    """CodeRabbit on #486, round 2: N_HEADS sets the layer-mate controls, so it is part of the measurement."""
    m0 = g.meas_sha()
    monkeypatch.setattr(g, "N_HEADS", 12)
    assert g.meas_sha() != m0
