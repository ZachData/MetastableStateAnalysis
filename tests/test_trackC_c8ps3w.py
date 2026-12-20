"""C8′ (s3w)'s reader (`trackC_writeup/c8ps3w.py`): (s3t)'s rule with F/H in its F/G slots, relabelled; the pins."""
import numpy as np
import pytest

from trackC_writeup import c8ps3t as t3
from trackC_writeup import c8ps3t_train as tt
from trackC_writeup import c8ps3w as w

pytestmark = pytest.mark.deps  # imports the trainers' modules


def _cells(m_part, n=256, seed=1):
    rng = np.random.default_rng(seed)
    e = lambda: rng.normal(scale=0.3, size=n)
    return 1 + e(), 1 + 2 * (1 - m_part) + e(), 1 + 2 * m_part + e(), 3 + e(), 5 + e()


@pytest.mark.parametrize("m_part,want", [(1.0, t3.IN_M), (0.0, t3.IN_V), (0.5, t3.BOTH)])
def test_planted_splits_read_as_planted_and_relabelled(m_part, want):
    s = w.summarise(*_cells(m_part), gap=-0.094)
    assert s["wording"] == want
    assert set(s["S"]) == set(s["ci_S"]) == set(s["S_over_S_E"]) == {"FF", "FH", "HF", "HH"}
    assert abs(s["share_m"] - m_part) < 0.1
    assert np.isclose(s["allowance"], 0.094 / abs(s["D"]))


def test_relabel_matches_s3t_numbers():
    a = _cells(0.7)
    s, s0 = w.summarise(*a, gap=None), t3.summarise(*a)
    assert s["S"]["HF"] == s0["S"]["GF"] and s["S"]["FH"] == s0["S"]["FG"] and s["share_m"] == s0["share_m"]


def test_the_unit_s_runs_and_sources():
    assert w.RUNS == ("XFH_3", "XFH0_3", "XHF_3", "XHF0_3")
    assert w.CONTROL == {"XFH_3": "XFH0_3", "XHF_3": "XHF0_3"}
    assert all(w.ROOTS[r].parent.name == "s3w" for r in w.RUNS)
    assert "H256" not in tt.SOURCES                           # not extended at import (check() does it)
    assert t3.RUNS == ("XFG_3", "XFG0_3", "XGF_3", "XGF0_3")  # (s3t)'s reader unchanged
    assert w.DIAG["HH"][2] == "H" and w.DIAG["FF"] == t3.DIAG["FF"]


def test_pinned_refuses_another_file(tmp_path, monkeypatch):
    monkeypatch.setattr(w.s1, "DATA", tmp_path)
    (tmp_path / "x.json").write_text("{}")
    with pytest.raises(w.C8ps3wRefused):
        w._pinned(("x.json", "0" * 64))


@pytest.mark.parametrize("argv", [["check", "--run", "XFG_3"], ["read", "--run", "XFF_3"]])
def test_main_refuses_other_runs(argv):
    with pytest.raises(SystemExit):
        w.main(argv)
