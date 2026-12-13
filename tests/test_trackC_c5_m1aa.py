"""C5 M1aa (`design-C5m1aa.md`): the random-order placebo draw and the reading rule on planted cells."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1aa as a


def test_draws_differ_and_obey_the_rules():
    ids = [9, 5, 7, 5, 7, 5, 3, 4, 6, 8, 11, 12, 13, 14, 15, 16]
    real = {1, 3, 5, 2, 4}
    sets = set()
    for d in range(8):
        groups, skipped = a.placebo_groups_random(ids, np.random.default_rng([1, 2, d]))
        flat = [int(x) for g in groups for x in g]
        assert skipped == 0 and not (set(flat) & real) and 0 not in flat and len(set(flat)) == len(flat)
        sets.add(tuple(sorted(flat)))
    assert len(sets) > 1


def test_only_one_group_fits_when_the_pool_is_small():
    ids = [9] + [5, 5, 5, 5] + [7, 7, 7, 7] + [3, 4, 6, 8]            # two groups of 4, free pool of 4 distinct ids: only one fits
    which = set()
    for d in range(12):
        groups, skipped = a.placebo_groups_random(ids, np.random.default_rng([0, 0, d]))
        assert skipped == 1 and len(groups) == 1
        which.add(len(groups[0]))
    assert which == {4}


def _cells(draws, real=0.8, rho=1.0):
    row = {"R_real": real, "draws": [{"R_placebo": p, "rho": rho} for p in draws], "E_real": 1.0, "E_placebo": [1.0] * len(draws)}
    return {"4000": {"0": {fr: {"A3-6": row} for fr in a.FRAMES}}}


def test_reading_needs_every_draw():
    assert a.reading(_cells([0.4, 0.5, 0.45]), "4000", "A3-6") == "not local"
    assert a.reading(_cells([0.02, 0.03]), "4000", "A3-6") == "local"
    assert a.reading(_cells([0.02, 0.5]), "4000", "A3-6") == "draw-dependent"


def test_edit_statement():
    c = _cells([0.1])
    for fr in a.FRAMES:
        c["4000"]["0"][fr]["A3-6"]["E_placebo"] = [1.5]
    c["4000"]["1"] = c["4000"]["0"]
    assert a.edit_statement(c, "4000", "A3-6")[0] == "placebo edits larger"
