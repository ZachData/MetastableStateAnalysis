"""B7′ (c″) (`trackB_circuit/design-B7pcpp.md`): the split halves each stratum at its prompt's median i,
keeps the row order and the prompt of each stratum; R_c″'s table; the patch is undone after a command."""
import numpy as np
import pytest

from trackB_circuit import b7pcp_position as bp
from trackB_circuit import b7pcpp_split as sp

pytestmark = pytest.mark.deps  # imports trackA_force.a1a via b7pcp_position


def test_split_strata_halves_by_prompt_median():
    i = np.array([16, 20, 40, 50, 16, 30, 90, 100])
    q = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    inv = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    q_of = np.array([0, 1])
    s = sp.split_strata(i, q, inv, q_of)
    assert s["median_i"] == {0: 30.0, 1: 60.0}
    assert s["half"].tolist() == [0, 0, 1, 1, 0, 0, 1, 1]
    assert s["S"] == 4 and s["inv"].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert s["q_of"].tolist() == [0, 0, 1, 1]


def test_split_never_merges_strata():
    rng = np.random.default_rng(0)
    i, q = rng.integers(16, 500, 400), rng.integers(0, 7, 400)
    inv = q * 10 + rng.integers(0, 10, 400)
    u, inv = np.unique(inv, return_inverse=True)
    s = sp.split_strata(i, q, inv, (u // 10).astype(np.int64))
    for k in range(s["S"]):
        m = s["inv"] == k
        assert len(set(inv[m].tolist())) == 1 and len(set(s["half"][m].tolist())) == 1
        assert set(q[m].tolist()) == {int(s["q_of"][k])}


@pytest.mark.parametrize("ok, summ, want", [
    (False, "beyond position (8 beyond position of 8)", sp.REFUSED),
    (True, "beyond position (7 beyond position, 1 too few of 8)", sp.SURVIVES),
    (True, "not beyond position (6 not beyond position, 2 beyond position of 8)", sp.POSITIONAL),
    (True, "mixed (4 beyond position, 4 no power of 8)", sp.MIXED)])
def test_r_cpp(ok, summ, want):
    assert sp.r_cpp(ok, summ) == want


def test_patch_is_undone():
    orig = (bp.rows_for, bp.code_sha)
    with sp._patched():
        assert bp.rows_for is sp.rows_for_split and bp.code_sha() == sp.code_sha()
    assert (bp.rows_for, bp.code_sha) == orig
    assert sp.code_sha() != bp.code_sha()
