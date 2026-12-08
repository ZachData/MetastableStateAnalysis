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
    assert np.allclose(sorted(th), eig, atol=2e-3)          # float32, no reorthogonalisation
    assert w.sum() == pytest.approx(1.0, abs=1e-5)
