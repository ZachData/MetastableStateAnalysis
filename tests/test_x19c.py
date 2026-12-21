"""X19c (`trackC_writeup/x19c.py`): the span projections, the strengths, the cores and the reading, on synthetic
frames and planted readouts (no model)."""
import numpy as np
import pytest

from trackC_writeup import x19c as x
from trackS_subspace.s2 import head_frame

pytestmark = pytest.mark.pure


class _Heads:
    def __init__(self, L=2, H=2, d=128, k=32, seed=0):
        rng = np.random.default_rng(seed)
        self.H = H
        self.frames = [[head_frame(rng.standard_normal((d, k)), rng.standard_normal((k, d)),
                                   np.abs(rng.standard_normal(d)) + 0.5) for _ in range(H)] for _ in range(L)]

    def each(self):
        for l, row in enumerate(self.frames):
            for h, f in enumerate(row):
                yield l, h, f


def _cal(L=2, d=128, seed=1):
    rng = np.random.default_rng(seed)
    U, S = [], []
    for _ in range(L):
        U.append(np.linalg.qr(rng.standard_normal((d, 50)))[0])
        A = rng.standard_normal((d, d))
        S.append(A @ A.T / d)
    return {"U": U, "S": S}


def test_span_proj_is_a_projection_of_rank_k_and_keeps_pc_order():
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((128, 64)))[0]
    U = np.linalg.qr(rng.standard_normal((128, 50)))[0]
    for k in (50, 10):
        P, r = x.span_proj(Q, U[:, :k])
        assert r == k and x.proj_err(P, r) < 1e-10
    W, _ = x.ordered_basis(Q.T @ U)
    a = Q.T @ U[:, 0]
    assert abs(abs(W[:, 0] @ a) - np.linalg.norm(a)) < 1e-10        # the first column is PC 1's restriction
    Pf, _ = x.span_proj(Q, U, x.fade_weights(50))
    ev = np.sort(np.linalg.eigvalsh((Pf + Pf.T) / 2))[::-1]
    assert np.allclose(ev[:50], np.sort(x.fade_weights(50))[::-1]) and np.allclose(ev[50:], 0, atol=1e-12)


def test_rank_deficient_span_falls_back_and_refuses_a_weighted_one():
    rng = np.random.default_rng(1)
    Q = np.linalg.qr(rng.standard_normal((128, 8)))[0]
    U = np.linalg.qr(rng.standard_normal((128, 50)))[0]
    P, r = x.span_proj(Q, U)
    assert r == 8 and x.proj_err(P, r) < 1e-10
    with pytest.raises(x.X19cError):
        x.span_proj(Q, U, x.fade_weights(50))


def test_strengths_on_a_planted_repulsive_projection():
    rng = np.random.default_rng(2)
    W = np.linalg.qr(rng.standard_normal((16, 5)))[0]
    P = W @ W.T
    A = rng.standard_normal((16, 16))
    S = A @ A.T
    D = -0.7 * P
    assert x.c_energy(D, P, S) == pytest.approx(0.7)
    assert x.c_ls(D, P, S) == pytest.approx(0.7)
    assert x.align(D, P, S) == pytest.approx(1.0)
    D2 = rng.standard_normal((16, 16))
    c = x.c_ls(D2, P, S)
    f = lambda t: x.energy(D2 + t * P, S)                       # noqa: E731
    assert f(c) <= min(f(c + 1e-3), f(c - 1e-3))
    assert x.energy(x.c_energy(D2, P, S) * P, S) == pytest.approx(x.energy(D2, S))


def test_plan_cores_known_answers():
    heads, cal = _Heads(), _cal()
    plan = x.Plan(heads, cal, 1000)
    assert plan.worst_proj < 1e-10
    for l, h, f in heads.each():
        Kp = plan.arms[(l, h)]["Kp"]
        assert np.allclose(plan.core("d", l, h), f["K"], atol=1e-12)
        assert np.allclose(plan.core("half", l, h), (Kp + f["K"]) / 2)
        row = plan.h[(l, h)]
        assert np.allclose(plan.core("r50", l, h) + plan.core("rp50", l, h), 2 * Kp)
        n1, n2 = plan.core("n50_3", l, h), plan.core("n50_3", l, h)
        assert np.array_equal(n1, n2) and not np.allclose(n1, plan.core("n50_4", l, h))
        # a null's projection has r's rank and r's strength
        Pn = (Kp - n1) / row["c50"] if row["c50"] > 0 else None
        if Pn is not None:
            assert x.proj_err(Pn, row["r50"]) < 1e-8
    cs = plan.cores("t", layers=(1,))
    assert np.array_equal(cs[0][0], heads.frames[0][0]["K"]) and np.allclose(cs[1][1], plan.arms[(1, 1)]["Kp"])
    s = plan.summary()
    assert s["n_heads"] == 4 and s["k50"]["rank_min"] == 50 and s["k10"]["rank_min"] == 10


def test_labels_and_directions():
    nulls = [5.0 + 0.01 * j for j in range(20)]                  # nulls recover a little (t = 5.2, base = 4.2)
    assert x.read_label(4.2, 5.2, 4.25, nulls, "nll")["label"] == x.REPLACED
    assert x.read_label(4.2, 5.2, 4.7, nulls, "nll")["label"] == x.PARTLY
    assert x.read_label(4.2, 5.2, 5.1, nulls, "nll")["label"] == x.NOT        # ρ 0.1
    assert x.read_label(4.2, 5.2, 5.05, [4.0] + nulls[1:], "nll")["label"] == x.NOT   # a null recovers more
    assert x.read_label(4.2, 4.1, 4.0, nulls, "nll")["label"] == x.NO_DAMAGE
    g = [7.0 - 0.01 * j for j in range(20)]                      # G: the flip lowers it; recovery raises it
    assert x.read_label(8.0, 6.0, 7.9, g, "G")["label"] == x.REPLACED
    assert x.read_label(8.0, 6.0, 6.9, g, "G")["label"] == x.NOT                # below the best null
    assert x.read_label(8.0, 6.0, 7.5, g, "G")["rho"] == pytest.approx(0.75)


def test_gate_passes_a_planted_effect_and_refuses_when_nulls_recover_fully():
    nulls = list(np.linspace(5.10, 5.19, 20))
    g = x.gate_read(4.2, 5.2, 4.2, 4.7, nulls, "nll")
    assert g["pass"] and g["effect"]["label"] == x.REPLACED and g["null_not"] >= 19
    full = list(np.linspace(4.0, 4.1, 20))                       # every null recovers beyond base
    assert not x.gate_read(4.2, 5.2, 4.2, 4.7, full, "nll")["pass"]
    assert not x.gate_read(4.2, 4.1, 4.2, 4.7, nulls, "nll")["pass"]           # no damage


def test_config_names_unique_and_complete():
    names = [n for n, _, _ in x.config_names()]
    assert len(names) == len(set(names)) == 49 + 47 * len(x.LAYERS_B)
    assert "A_r50_ls" in names and "L12_n10_19" in names and not any(n.startswith("L6_") for n in names)
