"""tests/test_p_st1_readability.py -- the readability sweep's fast path is the gate's statistic.

`tools/run/p_st1_readability.py` computes P-ST1's per-pair D from a cloud's singular values by
a rank-one eigen-update instead of the gate's SVD. These pin that it returns the same D as
`p7_motifs.steering_gate.pair_statistic` on explicit clouds, on enough informative pairs that
agreement is not agreement on zeros.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.deps  # torch

torch = pytest.importorskip("torch")


def test_fast_path_matches_the_gate_on_informative_pairs():
    from tools.run.p_st1_readability import check
    out = check("cpu", np.random.default_rng(0))
    assert out["all_agree"], out["rows"]
    assert out["informative_pairs_checked"] >= 20


def test_aligned_placement_fills_u_pos_with_the_largest_directions():
    """Aligned, with the cloud wider than U_pos (r = 20 > k = 16): U_pos is spanned by the
    cloud's 16 largest directions, so the attractive draw lies wholly in the cloud's span and on
    those directions; the repulsive draw meets only the 4 smallest (16..19)."""
    from tools.run.p_st1_readability import cell_D
    s = np.linspace(3.0, 1.0, 20)
    D, vp, vn, R = cell_D(s, 21, 16, 40, "aligned", 5, np.random.default_rng(1), "cpu")
    a_pos, a_neg = vp @ R, vn @ R
    assert np.allclose(np.linalg.norm(a_pos, axis=1), 1.0)
    assert np.allclose(a_pos[:, 16:], 0.0)
    assert np.allclose(a_neg[:, :16], 0.0)
    assert set(np.unique(D)) <= {-2.0, -1.0, 0.0, 1.0, 2.0}


def test_er_threshold_is_the_gate_alphas_entropy_bound():
    """exp(h(q)/q) with q = f^2/(1+f^2): 69.3 at the gate's 0.2, decreasing in f
    (tools/math_checks/p_st1_er_threshold.py proves the identity)."""
    from tools.run.p_st1_readability import er_threshold
    assert er_threshold(0.2) == pytest.approx(69.31, abs=0.01)
    assert er_threshold(0.13) > er_threshold(0.17) > er_threshold(0.24)
