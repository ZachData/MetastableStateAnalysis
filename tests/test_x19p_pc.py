"""X19a′'s rule, plant algebra and gate on constructed inputs (no model, no data)."""
import numpy as np
import pytest

from trackC_writeup import x19p_pc as pc

pytestmark = pytest.mark.pure


def test_label():
    T = [True] + [False] * 9
    assert pc.label(T, -0.1) == "PC 1 singled out"
    assert pc.label(T, 0.1) == "graded"
    assert pc.label([True] * 6 + [False] * 4, 0.1) == "a data subspace"
    assert pc.label([True] * 6 + [False] * 4, -0.1) == "a data subspace"
    assert pc.label([True, True, True, False] + [False] * 6, -0.1) == "PC 1 singled out"
    assert pc.label([True] * 4 + [False] * 6, -0.1) == "graded"
    assert pc.label([False] * 10, -0.5) == "PC 1 not targeted"
    assert pc.qualifier("graded", "graded") == "as variance alone gives"
    assert pc.qualifier("PC 1 singled out", "graded") == "beyond variance"


def test_a_of_beta_equals_direct():
    rng = np.random.default_rng(0)
    d, n = 50, 7
    U = rng.standard_normal((d, n))
    U /= np.linalg.norm(U, axis=0)
    Cm = rng.standard_normal((d, d)); Cm = Cm @ Cm.T
    G = rng.standard_normal((d, d))
    x, y = Cm @ U, G @ U
    for beta in (0.0, 0.3, 5.0):
        W = -beta * x + y
        direct = (U * W).sum(0) / np.linalg.norm(W, axis=0)
        assert np.allclose(pc.a_of_beta(pc.cos_parts(U, x, y), beta), direct, atol=1e-12)


def test_match_beta():
    f = lambda b: -b / (1 + b)
    b = pc.match_beta(-0.5, f)
    assert abs(b - 1.0) < 1e-6
    with pytest.raises(pc.Refused):
        pc.match_beta(-2.0, f)


def _pcs(P=7, L=3, d=128, seed=1):
    rng = np.random.default_rng(seed)
    return np.stack([[np.linalg.qr(rng.standard_normal((d, pc.K)))[0].T for _ in range(L)] for _ in range(P)])


def test_gate_plants_read_as_planted():
    pcs = _pcs()
    mask = np.ones((3, 12), bool)
    rng = np.random.default_rng(2)
    want = {"pc1": "PC 1 singled out", "sub": "a data subspace", "none": "PC 1 not targeted"}
    for kind, lab in want.items():
        a, p = pc.synthetic(pcs, mask, kind, rng, dh=8)
        assert pc.rule(p, a, rng)["label"] == lab, kind


def test_token_positions_fixed_and_in_range():
    a, b = pc.token_positions(300, 2), pc.token_positions(300, 2)
    assert np.array_equal(a, b) and a.min() >= pc.T_FROM and len(a) == pc.N_TOK
    assert len(pc.token_positions(20, 0)) == 4


def test_the_measurement_fingerprint_covers_its_configuration(monkeypatch):
    """CodeRabbit on #486, round 2: a changed position or sampling constant must change `meas`, so old records refuse."""
    m0 = pc.meas_sha()
    for name, v in (("N_TOK", pc.N_TOK + 1), ("T_FROM", pc.T_FROM + 1), ("SEED", pc.SEED + 1), ("K", pc.K + 1)):
        monkeypatch.setattr(pc, name, v)
        assert pc.meas_sha() != m0, name
        monkeypatch.undo()
    assert pc.meas_sha() == m0
    from trackC_writeup import x19a                       # x19a's direction constants are in it too (round 3)
    for name, v in (("N_DIR", x19a.N_DIR + 1), ("SEED", x19a.SEED + 1), ("T_MIN", x19a.T_MIN + 1)):
        monkeypatch.setattr(x19a, name, v)
        assert pc.meas_sha() != m0, f"x19a.{name}"
        monkeypatch.undo()
