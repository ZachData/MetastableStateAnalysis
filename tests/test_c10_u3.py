"""C10 U3's harness (`trackC_writeup/c10_u3.py`): the flip and the Gram-form norms."""
import numpy as np
import pytest

from trackC_writeup import c10_u3 as u
from trackC_writeup.c9_u2 import attractive_fraction

pytestmark = pytest.mark.pure


def test_flip_core_makes_every_head_attractive_keeping_rotation():
    rng = np.random.default_rng(0)
    for _ in range(10):
        E = rng.standard_normal((8, 8))
        Ep = u.flip_core(E)
        assert attractive_fraction(Ep) == pytest.approx(1.0)
        im = lambda A: np.sort(np.abs(np.linalg.eigvals(A).imag))
        assert np.allclose(im(Ep), im(E), atol=1e-8)
        assert np.allclose(np.sort(np.abs(np.linalg.eigvals(Ep))), np.sort(np.abs(np.linalg.eigvals(E))), atol=1e-8)


def test_flip_residual_reads_back_one_and_its_size_is_the_schur_change():
    rng = np.random.default_rng(1)
    O, V = rng.standard_normal((24, 4)), rng.standard_normal((4, 24))
    e2, rel = u.flip_residual(O, V)
    assert e2 == pytest.approx(1.0) and rel > 0
    # an already attractive head is not edited: K = O Oᵀ is PSD
    e2, rel = u.flip_residual(O, O.T)
    assert e2 == pytest.approx(1.0) and rel == pytest.approx(0.0, abs=1e-9)


def test_gram_norms_equal_the_dense_ones():
    rng = np.random.default_rng(2)
    O1, V1, O2, V2 = (rng.standard_normal(s) for s in ((20, 3), (3, 20), (20, 3), (3, 20)))
    A = rng.standard_normal((3, 3))
    assert u.fro_OAV(O1, A, V1) == pytest.approx(np.linalg.norm(O1 @ A @ V1))
    assert u.fro_diff(O1, V1, O2, V2) == pytest.approx(np.linalg.norm(O1 @ V1 - O2 @ V2))


def test_arm_t_in_s2_frame():
    from trackS_subspace.s2 import head_frame
    rng = np.random.default_rng(3)
    f = head_frame(rng.standard_normal((32, 4)), rng.standard_normal((4, 32)), np.abs(rng.standard_normal(32)) + 0.5)
    Kp, U, ev, ev2 = u.arm_t(f)
    assert u._e2(np.linalg.eigvals(U.T @ Kp @ U)) == pytest.approx(1.0)
    assert np.allclose(np.sort(np.abs(ev.imag)), np.sort(np.abs(ev2.imag)))
    assert np.allclose(np.sort(np.abs(ev)), np.sort(np.abs(ev2)))


def test_arm_t_eig_flips_real_parts_keeps_imag():
    from trackS_subspace.s2 import head_frame
    rng = np.random.default_rng(5)
    f = head_frame(rng.standard_normal((32, 4)), rng.standard_normal((4, 32)), np.abs(rng.standard_normal(32)) + 0.5)
    Ke, cond, resid = u.arm_t_eig(f)
    U = np.linalg.qr(f["Bq"])[0]
    ev, ev2 = np.linalg.eigvals(U.T @ f["K"] @ U), np.linalg.eigvals(U.T @ Ke @ U)
    assert resid < 1e-10 and np.isfinite(cond)
    assert np.allclose(np.sort(np.abs(ev.real)), np.sort(ev2.real), atol=1e-9)
    assert np.allclose(np.sort(np.abs(ev.imag)), np.sort(np.abs(ev2.imag)), atol=1e-9)
