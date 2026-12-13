"""C5 M1z (`design-C5m1z.md`): the placebo draw, the matrix and the reading rule on planted cells."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1z as z


def test_placebo_groups_avoid_real_members_and_have_distinct_ids():
    ids = [9, 5, 7, 5, 7, 5, 3, 4, 6, 8, 11, 12]       # id 5 at 1,3,5 (c=3); id 7 at 2,4 (c=2)
    rng = np.random.default_rng(0)
    groups, skipped = z.placebo_groups(ids, rng)
    assert skipped == 0 and sorted(len(g) for g in groups) == [2, 3]
    real = {1, 3, 5, 2, 4}
    flat = [int(x) for g in groups for x in g]
    assert not (set(flat) & real) and 0 not in flat and len(set(flat)) == len(flat)
    for g in groups:
        assert len({ids[int(x)] for x in g}) == len(g)


def test_placebo_group_is_skipped_when_there_is_no_room():
    ids = [9, 5, 5, 5, 3]                              # c = 3 but only position 4 is free
    groups, skipped = z.placebo_groups(ids, np.random.default_rng(0))
    assert groups == [] and skipped == 1


def test_matrix_ties_later_members_to_the_first():
    P, mem, first = z.matrix_of([np.array([6, 8, 9])], 11)
    assert mem.tolist() == [8, 9] and first.tolist() == [6, 6] and P[8, 6] == 1 and P[9, 6] == 1 and P[6, 6] == 1 and np.allclose(P.sum(1), 1.0)


def _cells(placebo, real, rho=1.0):
    row = {"R_placebo": placebo, "R_real": real}
    return {"512": {"0": {fr: {"A3-6": row, "rho": rho} for fr in z.FRAMES}}}


def test_reading_rule():
    assert z.reading(_cells(0.02, 0.8), "A3-6") == "local"
    assert z.reading(_cells(0.30, 0.8), "A3-6") == "not local"
    assert z.reading(_cells(0.12, 0.8), "A3-6") == "in between"
    assert z.reading(_cells(0.02, 0.1), "A3-6") == "local"


def test_reading_is_size_scaled():
    assert z.reading(_cells(0.09, 0.8, rho=0.5), "A3-6") == "local"          # 0.09 / 0.5 = 0.18 < 0.25 * 0.8 = 0.20
    assert z.reading(_cells(0.09, 0.8, rho=0.4), "A3-6") == "not local"      # 0.09 / 0.4 = 0.225 >= 0.20
