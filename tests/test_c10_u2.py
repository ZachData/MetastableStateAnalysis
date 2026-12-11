"""C10 U2's description rules (`trackC_writeup/c10_u2.py`) on synthetic series."""
import numpy as np
import pytest

from trackC_writeup import c10_u2 as u

pytestmark = pytest.mark.pure

G18 = (0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000)


def test_reversal_reads_r_and_turned_back():
    E = np.full((40, len(G18)), 0.5)
    E[:, G18.index(1000)] = 0.3                   # the dip
    E[:, G18.index(16000):] = 0.7                 # back above ½ from 16000
    x = u.reversal(E, G18, np.random.default_rng(0), n_layers=4)
    assert x["s_star"] == 1000 and x["r"] == 16000 and x["above_half"]
    assert x["turned_back"] == 1.0 and x["from_dip"] == 1.0 and x["share_end"] == 1.0
    assert len(x["layer_median_end"]) == 4
    assert not x["below_half"] and x["p_up_given_dip"] == 1.0 and x["p_up_given_no_dip"] is None


def test_reversal_none():
    E = np.full((40, len(G18)), 0.5)
    E[:, G18.index(1000):] = 0.1
    x = u.reversal(E, G18, np.random.default_rng(0))
    assert x["r"] is None and not x["above_half"] and x["below_half"] and x["from_dip"] is None


def test_reversal_refuses_wrong_grid():
    with pytest.raises(u.C10U2Refused):
        u.reversal(np.zeros((4, 3)), (0, 1, 2), np.random.default_rng(0))


def test_paired_separates_only_the_planted_step():
    rng = np.random.default_rng(1)
    g = list(range(10))
    Er = rng.uniform(0.3, 0.7, size=(48, 10))
    Ef = Er.copy()
    Ef[:, 4] += 0.1
    Ef[:, 7] -= 0.1
    x = u.paired(Ef, Er, g, np.random.default_rng(2))
    assert x["steps_above"] == [4] and x["steps_below"] == [7] and x["first_above"] == 4
    assert u.paired(Er, Er, g, np.random.default_rng(2))["steps_above"] == []


def test_paired_refuses_shape():
    with pytest.raises(u.C10U2Refused):
        u.paired(np.zeros((4, 3)), np.zeros((5, 3)), [0, 1, 2], np.random.default_rng(0))
