"""C8′ (s2⁶): the plain Lanczos run on a planted spectrum (torch, so not in the pure tier)."""
import numpy as np
import pytest

from trackC_writeup import c8ps2s as ls

pytestmark = pytest.mark.deps


def _op_of(diag):
    import torch
    D = torch.tensor(diag, dtype=torch.float32)

    def op(v):
        return [D[:3].reshape(3) * v[0], D[3:].reshape(2, 2) * v[1]]
    like = [torch.zeros(3), torch.zeros(2, 2)]
    return op, like


def test_plain_lanczos_recovers_a_small_spectrum():
    eig = [-0.5, -0.05, 0.02, 0.3, 1.0, 4.0, 9.0]
    op, like = _op_of(eig)
    al, be = ls.lanczos_plain(op, like, m=7)
    th, w = ls.ritz(al, be)
    # float32 without reorthogonalisation: the extremes converge; interior values move with the CPU's
    # arithmetic (5e-3 on CI's runner, 6e-4 here), so only the extremes and the weights are asserted
    assert th[0] == pytest.approx(-0.5, abs=1e-4) and th[-1] == pytest.approx(9.0, abs=1e-4)
    assert w.sum() == pytest.approx(1.0, abs=1e-5)


def test_plain_lanczos_past_convergence_keeps_the_moments():
    """`/challenge-pr` on #473, round 3: m = 5× the distinct eigenvalues, the regime where orthogonality
    is lost and ghosts appear; the quadrature's low moments vᵀHᵏv must still hold."""
    import torch
    eig = [-0.5, -0.05, 0.02, 0.3, 1.0, 4.0, 9.0]
    op, like = _op_of(eig)
    al, be = ls.lanczos_plain(op, like, m=35)
    th, w = ls.ritz(al, be)
    g = torch.Generator().manual_seed(ls.SEED)
    v = (torch.randint(0, 2, (7,), generator=g).float() * 2 - 1).numpy()
    v = v / np.linalg.norm(v)
    for k in (1, 2, 3, 4):
        assert float(np.sum(w * th ** k)) == pytest.approx(float(np.sum(v ** 2 * np.asarray(eig) ** k)), rel=2e-3, abs=1e-4)
