"""C8′ (s3t)'s rule (`trackC_writeup/c8ps3t.py`): the 2 × 2's decomposition and the design's wording table."""
import numpy as np
import pytest

from trackC_writeup import c8ps3t as t3

pytestmark = pytest.mark.deps  # imports the trainers' modules


def test_cells_decompose_D_exactly():
    rng = np.random.default_rng(0)
    a, b, c, d = (rng.normal(size=50) for _ in range(4))
    x = t3.cells(a, b, c, d)
    assert np.allclose(x["dm"] + x["dv"], x["D"])
    assert np.allclose(x["D"], d - a)
    assert np.allclose(x["I"], d - c - b + a)


def test_wording_table():
    assert t3.describe([-0.1, 0.4], [0.6, 0.9]) == t3.NO_SPLIT       # D's CI crosses 0 first
    assert t3.describe([1.0, 3.0], None) == t3.NO_SPLIT
    assert t3.describe([1.0, 3.0], [0.6, 1.1]) == t3.IN_M
    assert t3.describe([1.0, 3.0], [-0.2, 0.4]) == t3.IN_V
    assert t3.describe([1.0, 3.0], [0.3, 0.8]) == t3.BOTH


def _cells(m_part, n=256, seed=1):
    """A planted 2 × 2: S = 1 + 2·[m is G]·m_part + 2·[v is G]·(1 − m_part) + noise."""
    rng = np.random.default_rng(seed)
    e = lambda: rng.normal(scale=0.3, size=n)
    FF = 1 + e()
    FG = 1 + 2 * (1 - m_part) + e()
    GF = 1 + 2 * m_part + e()
    GG = 1 + 2 + e()
    return FF, FG, GF, GG, 5 + e()


@pytest.mark.parametrize("m_part,want", [(1.0, t3.IN_M), (0.0, t3.IN_V), (0.5, t3.BOTH)])
def test_planted_splits_read_as_planted(m_part, want):
    s = t3.summarise(*_cells(m_part))
    assert s["wording"] == want
    assert abs(s["share_m"] - m_part) < 0.1
    assert s["ci_I"][0] < 0 < s["ci_I"][1]                           # additive plant: no interaction


def test_planted_null_reads_no_split():
    rng = np.random.default_rng(2)
    FF, FG, GF, GG, E = (1 + rng.normal(scale=0.3, size=256) for _ in range(5))
    assert t3.summarise(FF, FG, GF, GG, E + 4)["wording"] == t3.NO_SPLIT


def test_summarise_refuses_mismatched_shapes():
    with pytest.raises(t3.C8ps3tRefused):
        t3.summarise([1, 2], [1, 2], [1, 2], [1], [1, 2])


def test_wording_with_the_rerun_allowance():
    """Amended 2026-12-17: a share CI must clear 0.5 by the allowance to read m or v; inside it, a lean only."""
    assert t3.describe([1.0, 3.0], [0.6, 0.9], allow=0.05) == t3.IN_M
    assert t3.describe([1.0, 3.0], [0.55, 0.9], allow=0.09) == t3.IN_M_NOISE
    assert t3.describe([1.0, 3.0], [0.1, 0.45], allow=0.09) == t3.IN_V_NOISE
    assert t3.describe([1.0, 3.0], [0.1, 0.4], allow=0.09) == t3.IN_V
    assert t3.describe([1.0, 3.0], [0.45, 0.55], allow=0.09) == t3.BOTH
    assert t3.describe([-1.0, 3.0], [0.9, 1.0], allow=0.0) == t3.NO_SPLIT
    with pytest.raises(t3.C8ps3tRefused):
        t3.describe([1.0, 3.0], [0.6, 0.9], allow=float("nan"))


def test_allowance_is_the_gap_over_D():
    assert t3.allowance(0.18, 2.0) == pytest.approx(0.09)
    assert t3.allowance(-0.18, -2.0) == pytest.approx(0.09)
    for g, d in ((float("nan"), 2.0), (0.1, 0.0)):
        with pytest.raises(t3.C8ps3tRefused):
            t3.allowance(g, d)


def test_planted_m_split_inside_a_large_rerun_gap_reads_as_noise():
    """A planted m-heavy split (share 0.65) reads IN_M with no gap and IN_M_NOISE when the re-run gap is large."""
    plain = t3.summarise(*_cells(0.65, n=4000))
    assert plain["wording"] == t3.IN_M and plain["allowance"] == 0.0
    wide = t3.summarise(*_cells(0.65, n=4000), gap=1.0)
    assert wide["allowance"] == pytest.approx(1.0 / wide["D"])
    assert wide["wording"] == t3.IN_M_NOISE
    small = t3.summarise(*_cells(0.65, n=4000), gap=0.01)
    assert small["wording"] == t3.IN_M


def test_the_reader_keeps_the_rerun_apart_from_the_2x2():
    assert t3.RUNS == ("XFG_3", "XFG0_3", "XGF_3", "XGF0_3")
    assert t3.RERUN == ("XFF_3", "XFF0_3")
    assert t3.CONTROL == {"XFG_3": "XFG0_3", "XGF_3": "XGF0_3", "XFF_3": "XFF0_3"}
