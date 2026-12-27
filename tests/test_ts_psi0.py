"""`tools/ts_psi0.py` (MATH §21): the planted checks and the words."""
import numpy as np
import pytest

from tools import ts_psi0 as p0

pytestmark = pytest.mark.pure


def test_planted_checks_pass():
    assert p0.plant()["pass"]


def test_split_of_a_pure_identity_change_leaves_the_fingerprint():
    rng = np.random.default_rng(1)
    G = rng.standard_normal((8, 8))
    P = G + G.T
    s = p0.split(P + 3 * np.eye(8), P, P, 1.0)
    assert abs(s["c_f"] - 1) < 1e-9 and abs(s["cos"] - 1) < 1e-9


def test_words():
    assert p0.word(0.9, 0.1, 1.0, 0.5) == "kept"
    assert p0.word(0.3, 0.1, 1.0, 0.5) == "outweighed"
    assert p0.word(0.05, 0.1, 0.2, 0.5) == "eroded"
    assert p0.word(0.3, 0.1, 3.0, 0.5) == "other"
    assert p0.word(0.3, 0.1, 9.0, 0.001) == "kept" and p0.word(0.05, 0.1, 9.0, 0.001) == "gone"
