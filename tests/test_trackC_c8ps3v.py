"""C8′ (s3v) (`design-C8ps3v.md`): R_v on planted pairs, and the reader's fixed states."""
import numpy as np
import pytest

from trackC_writeup import c8ps3v as v

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

S_E = 5.00


def _items(mean, n=256, seed=0, sd=1.0):
    """Per-item S with the given mean (integer-ish spread, as the counts give)."""
    x = np.random.default_rng(seed).normal(0, sd, n)
    return (x - x.mean() + mean).tolist()


@pytest.mark.parametrize("a,b,label", [(5.00, 0.09, v.WEIGHTS), (0.09, 5.00, v.OPTS), (0.2, 0.3, v.BOTH),
                                       (4.0, 4.0, v.EITHER), (1.5, 0.1, v.GRADED), (5.0, 1.0, v.GRADED),
                                       (0.5, 2.5, v.OPTS), (2.5, 0.5, v.WEIGHTS)])
def test_r_v_planted(a, b, label):
    r = v.r_v(True, _items(a, seed=1), _items(b, seed=2), S_E)
    assert r["R_v"] == label
    assert r["carry_at"] == 2.5 and r["none_at"] == 0.5
    assert abs(r["S_A"] - a) < 1e-9 and abs(r["S_B"] - b) < 1e-9


def test_robust_needs_every_ci_corner():
    tight = v.r_v(True, _items(5.0, sd=0.3), _items(0.09, sd=0.3), S_E)
    assert tight["R_v"] == v.WEIGHTS and tight["robust"]
    edge = v.r_v(True, _items(2.6, sd=3.0), _items(0.09, sd=0.3), S_E)
    assert edge["R_v"] == v.WEIGHTS and not edge["robust"] and v.GRADED in edge["corner_labels"]


def test_failed_check_is_descriptive_and_shapes_refused():
    from trackC_writeup import c8ps1 as s1
    assert v.r_v(False, _items(5.0), _items(0.0), S_E)["R_v"] == s1.CHECK_FAILED
    with pytest.raises(v.C8ps3vRefused):
        v.r_v(True, [1.0, 2.0], [1.0], S_E)


def test_states_are_the_offsets_p_and_pp_read():
    assert v.EARLY4 == (288, 304, 320, 352) and v.LATE4 == (320, 336, 352, 384)
    assert v.STATES["XA_3"] == v.STATES["XA0_3"] == v.EARLY4 and v.STATES["XB_3"] == v.STATES["XB0_3"] == v.LATE4
    from trackC_writeup import c8ps3v_train as tv
    for r in v.RUNS:
        assert set(v.STATES[r]) <= set(tv.SAVES[r])
    assert v.CONTROL == {"XA_3": "XA0_3", "XB_3": "XB0_3"}


def test_s_of_sums_the_paired_difference_over_states():
    cx = {"t": np.array([[1, 2, 0, 0], [0, 0, 0, 3]])}
    cb = {"t": np.array([[0, 1, 0, 0], [1, 0, 0, 0]])}
    assert v.s_of(cx, cb) == {"t": [2, 2]}
