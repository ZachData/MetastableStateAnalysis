"""X19c′ (`trackC_writeup/x19cp.py`): the arms' geometry and energy matching on synthetic frames, and the frozen
reading and gate on planted ρ values (no model)."""
import numpy as np
import pytest

from trackC_writeup import x19c, x19cp as p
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


@pytest.fixture(scope="module")
def plan():
    # k = 32 per head gives a 64-dim frame: ranks 50 and 10 need a complement at least as large, so use k = 64
    return p.Plan(_Heads(k=64), _cal(), 1000)


def test_outside_draws_are_projections_of_rank_k_orthogonal_to_the_span(plan):
    for k in p.KS:
        N = plan.null_P(k, 3, 1, 0)
        W = plan.h[(1, 0)][f"W{k}"]
        assert np.linalg.norm(N @ N - N) < 1e-10 and abs(np.trace(N) - k) < 1e-10
        assert np.linalg.norm(W.T @ N @ W) < p.OUTSIDE_TOL and np.linalg.norm(N @ W) < 1e-10
    assert np.linalg.norm(plan.null_P(50, 3, 1, 0) - plan.null_P(50, 4, 1, 0)) > 1
    assert np.allclose(plan.null_P(50, 3, 1, 0), plan.null_P(50, 3, 1, 0))


def test_every_arm_writes_the_dose_energy_and_d_restores_the_head(plan):
    K = plan.heads.frames[0][1]["K"]
    assert np.allclose(plan.core("d", 0, 1)[0], K)
    row = plan.base.h[(0, 1)]
    E0 = x19c.energy(row["D"], row["S"])
    assert E0 > 0
    Kp = plan.arms[(0, 1)]["Kp"]
    for name in ("pl_0.25", "iso_0.5", "span50_1.0", "span10_2.0", "out50_7_1.0", "out10_19_0.25", "any50_4_1.0", "att_iso",
                 "att_span50", "anyout50_4_19_1.0", "anyout10_0_0_0.5"):
        M, ka = plan.core(name, 0, 1)
        lam = p.parse(name)[3]
        assert x19c.energy(M - Kp, row["S"]) == pytest.approx(lam * E0, rel=1e-9), name
        assert ka["energy_err"] < p.ENERGY_TOL and ka["outside_err"] < p.OUTSIDE_TOL
    assert np.allclose(plan.core("pl_1.0", 0, 1)[0], K)
    # signs: the span arm is repulsive (K′ − cP), its control attractive, and they mirror each other
    a, b = plan.core("span50_1.0", 0, 1)[0] - Kp, plan.core("att_span50", 0, 1)[0] - Kp
    assert np.allclose(a, -b) and np.trace(a) < 0


def test_cores_stack_and_known_answers_over_heads(plan):
    layers, ka = plan.cores("out10_2_2.0")
    assert len(layers) == 2 and layers[0].shape == (2, 128, 128)
    assert ka["energy_err"] < p.ENERGY_TOL and ka["outside_err"] < p.OUTSIDE_TOL and ka["c_max"] > 0


def test_a_frame_with_no_room_outside_the_span_is_refused():
    with pytest.raises(p.X19cpError):
        p.outside_proj(p.complement(np.linalg.qr(np.random.default_rng(0).standard_normal((64, 50)))[0]), 50,
                       np.random.default_rng(1))


def test_config_names_parse_and_count():
    names = p.config_names()
    assert len(names) == len(set(names)) == 2 + 4 + 4 + 2 * (20 + 5) * 4 + 2 * 5 * 20 * 3 + 2 * 4 + 2 + 1
    fams = {p.parse(n)[0] for n in names}
    assert fams == {"t", "d", "pl", "iso", "out", "any", "anyout", "span", "att_span", "att_iso"}
    assert p.parse("anyout10_3_17_0.5") == ("anyout", 10, (3, 17), 0.5)
    with pytest.raises(p.X19cpError):
        p.parse("nope_1.0")


def _rho(span, iso=0.5, out=0.4, pl=0.9, k=50, seed=0):
    """ρ per arm: ``span``, ``iso``, ``pl`` given per dose (or one number); bar draws at ``out`` ± a little jitter."""
    rng = np.random.default_rng(seed)
    per = lambda v, d: v[d] if isinstance(v, dict) else v                                        # noqa: E731
    r = {"t": 0.0, "d": 1.0, "att_iso": -0.3, "att_span50": -0.2, "att_span10": -0.1}
    for d in p.DOSES:
        r[f"iso_{d}"], r[f"pl_{d}"] = per(iso, d), per(pl, d)
        for kk in p.KS:
            r[f"span{kk}_{d}"] = per(span, d)
            for j in range(p.N_BAR):
                r[f"out{kk}_{j}_{d}"] = per(out, d) + 0.02 * rng.uniform()
            for j in range(p.N_ANY):
                r[f"any{kk}_{j}_{d}"] = per(out, d) + 0.02 * rng.uniform()
                for i in range(p.N_BAR):
                    r[f"anyout{kk}_{j}_{i}_{d}"] = per(out, d) + 0.02 * rng.uniform()
    return r


def test_labels_follow_the_frozen_rule():
    assert p.label(_rho(span=0.8), "span50", 50) == p.ADDS
    assert p.label(_rho(span=0.45), "span50", 50) == p.NOMORE                     # iso returns more
    assert p.label(_rho(span=0.41, iso=0.1), "span50", 50) == p.NOMORE            # a draw outside returns more
    assert p.label(_rho(span={0.25: 0.9, 0.5: 0.45, 1.0: 0.8, 2.0: 0.8}), "span50", 50) == p.MIXED
    assert p.label(_rho(span={0.25: 0.1, 0.5: 0.8, 1.0: 0.8, 2.0: 0.8}), "span50", 50) == p.ADDS   # 0.25 not scored


def test_gate_needs_the_planted_effect_at_every_planted_dose():
    assert p.gate(_rho(span=0.8), 50)["pass"]
    g = p.gate(_rho(span=0.8, pl={0.25: 0.3, 0.5: 0.9, 1.0: 0.9, 2.0: 0.9}), 50)
    assert not g["pass"] and g["planted_above"]["0.25"] is False
    assert p.gate(_rho(span=0.8, pl={0.25: 0.9, 0.5: 0.9, 1.0: 0.9, 2.0: 0.0}), 50)["pass"]   # λ = 2 not required


def test_gate_fails_only_when_a_span_beats_draws_in_its_own_complement():
    r = _rho(span=0.8, out=0.1, iso=0.3)
    for j in range(p.N_ANY):                                  # partial-overlap spans beating the DATA span's bar is
        for d in p.DOSES:                                     # not a fault: their own complements return as much
            r[f"any50_{j}_{d}"] = 0.7
            for i in range(p.N_BAR):
                r[f"anyout50_{j}_{i}_{d}"] = 0.75
    assert p.gate(r, 50)["pass"]
    for j in range(p.N_ANY):                                  # the rule reading a span with no data meaning is
        for d in p.DOSES:
            for i in range(p.N_BAR):
                r[f"anyout50_{j}_{i}_{d}"] = 0.2
    g = p.gate(r, 50)
    assert g["any_adds"] == p.N_ANY and not g["pass"]
    for j in range(1, p.N_ANY):
        for d in p.DOSES:
            r[f"any50_{j}_{d}"] = 0.05
    assert p.gate(r, 50)["pass"]                              # one of five may


def test_a_pseudo_span_bar_lies_outside_it(plan):
    R = plan.any_basis(50, 2, 1, 0)
    N = plan.anyout_P(50, 2, 7, 1, 0)
    assert np.linalg.norm(N @ N - N) < 1e-10 and abs(np.trace(N) - 50) < 1e-10
    assert np.linalg.norm(R.T @ N @ R) < p.OUTSIDE_TOL and np.allclose(R @ R.T, plan.any_P(50, 2, 1, 0))


def test_anywhere_spans_are_rank_k_and_share_part_of_the_data_span(plan):
    W = plan.h[(0, 0)]["W50"]
    R = plan.any_P(50, 0, 0, 0)
    assert np.linalg.norm(R @ R - R) < 1e-10 and abs(np.trace(R) - 50) < 1e-10
    assert 0.15 < np.trace(W.T @ R @ W) / 50 < 0.65          # about 50/128 of it, not zero and not all
    ratio = plan.cores("span50_1.0", _cal()["S"])[1]["v1_energy_over_dose_median"]
    assert ratio > 0 and "v1_energy_over_dose_median" not in plan.cores("span50_1.0")[1]


def test_read_cell_refuses_on_the_gate_and_on_no_damage():
    rho = _rho(span=0.8, pl=0.3)
    x_base, x_t = 4.0, 8.0
    x = {a: x_t - v * (x_t - x_base) for a, v in rho.items()}
    cell = p.read_cell(x, x_base, 50, "nll")
    assert cell["label"].startswith("refused") and cell["label_computed"] == p.ADDS
    assert cell["doses"]["1.0"]["span"] == pytest.approx(0.8)
    assert p.read_cell(dict(x, t=3.0), x_base, 50, "nll")["label"] == p.NO_DAMAGE
