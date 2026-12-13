"""C8′ (s3f) (`design-C8ps3f.md`): R_f on planted values, and the reader's fixed states."""
import numpy as np
import pytest

from trackC_writeup import c8ps3f as f

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

S_E = 5.00


def _items(mean, n=256, seed=0, sd=1.0):
    x = np.random.default_rng(seed).normal(0, sd, n)
    return (x - x.mean() + mean).tolist()


@pytest.mark.parametrize("val,label", [(5.0, f.KEEPS), (0.09, f.DAMPS), (1.5, f.GRADED), (2.5, f.KEEPS),
                                       (0.5, f.DAMPS), (0.51, f.GRADED), (2.49, f.GRADED)])
def test_r_f_planted(val, label):
    r = f.r_f(True, _items(val, seed=1, sd=0.05), S_E, 0.46)
    assert r["R_f"] == label
    assert r["keeps_at"] == 2.5 and r["damps_at"] == 0.5 and abs(r["S_F"] - val) < 1e-9
    assert r["S_A"] == 0.46 and r["S_A_over_S_E"] == pytest.approx(0.092)


def test_robust_needs_both_ci_ends():
    assert f.r_f(True, _items(5.0, sd=0.3), S_E)["robust"]
    edge = f.r_f(True, _items(2.6, sd=3.0), S_E)
    assert edge["R_f"] == f.KEEPS and not edge["robust"] and f.GRADED in edge["corner_labels"]


def test_failed_check_is_descriptive_and_shape_refused():
    from trackC_writeup import c8ps1 as s1
    assert f.r_f(False, _items(5.0), S_E)["R_f"] == s1.CHECK_FAILED
    with pytest.raises(f.C8ps3fRefused):
        f.r_f(True, [], S_E)


def test_states_and_controls_are_the_xa_pairs():
    from trackC_writeup import c8ps3f_train as tf
    from trackC_writeup import c8ps3v as v
    assert f.STATES["XF_3"] == f.STATES["XF0_3"] == v.EARLY4 == (288, 304, 320, 352)
    for r in f.RUNS:
        assert set(f.STATES[r]) <= set(tf.SAVES[r])
    assert f.CONTROL == {"XF_3": "XF0_3"} and f.RECS["XF_3"] == f.RECS["XF0_3"]
    assert f.KEEPS_F == v.CARRY_F and f.DAMPS_F == v.NONE_F      # (s3v)'s bars, as the design says
