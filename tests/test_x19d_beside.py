"""trackC_writeup/x19d_beside.py: the core's energy shares on matrices with known spectra."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trackC_writeup import x19d_beside as b  # noqa: E402


def test_core_shares_on_known_spectra():
    r = b.core_shares(np.diag([2.0, -1.0, 1.0]))
    assert r["repulsive"] == pytest.approx(1 / 6) and r["near_zero"] == 0.0 and r["skew"] == 0.0
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])                  # λ = ±i: on the axis, all skew
    r = b.core_shares(rot)
    assert r["near_zero"] == pytest.approx(1.0) and r["skew"] == pytest.approx(1.0) and r["repulsive"] < 0.51
    r = b.core_shares(-np.eye(4))
    assert r["repulsive"] == pytest.approx(1.0) and r["near_zero"] == 0.0
