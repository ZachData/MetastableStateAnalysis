"""X19g″'s pure readouts and rule (`design-X19g2.md`); the GPU pass is not run here."""
import numpy as np
import pytest

from trackC_writeup import x19g2 as x

pytestmark = pytest.mark.pure


def test_self_ranks_and_shares():
    lg = np.array([[0.0, -5.0, 1.0], [3.0, 2.0, 1.0]])
    r = x.self_ranks(lg, [1, 0])
    assert r.tolist() == [0, 2]
    sm, sp = x.s_pm(r, V=3, k=1)
    assert (sm, sp) == (0.5, 0.5)
    with pytest.raises(x.X19g2Error):
        x.s_pm(np.array([]), V=3)


def test_pred_sets_exclude_first_include_self():
    ids = [7, 3, 7, 5]
    top = np.array([[7], [7], [7], [7]])
    S = x.pred_sets(ids, top)
    assert S[0].size == 0
    assert S[1].tolist() == []            # position 0's 7 is excluded; id 3 not predicted
    assert S[2].tolist() == [2]           # self included
    assert S[3].tolist() == [2]


def _even(n, a0):
    A = np.zeros((n, n))
    for i in range(n):
        A[i, 0] = a0
        if i:
            A[i, 1:i + 1] = (1 - a0) / i
    A[0, 0] = 1.0
    return A


def test_even_spread_reads_one_and_pred_above():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 30, 60)
    top = rng.integers(0, 30, (60, 3))
    S = x.pred_sets(ids, top)
    P, C = x.pred_PC(_even(60, 0.3), S)
    assert P / C == pytest.approx(1.0)
    A = np.zeros((60, 60))
    A[:, 0] = 0.3
    for i in range(1, 60):
        if len(S[i]):
            A[i, S[i]] = 0.7 / len(S[i])
    P, C = x.pred_PC(A, S)
    assert P / C > x.R_BAR


def test_probe_classes():
    n = 2 * x.P_REP
    A = np.zeros((n, n))
    for i in range(n):
        A[i, max(i - x.P_REP + 1, 0) if i > x.P_REP else 0] = 1.0
    c = x.probe_classes(A)
    assert c["ind"] == pytest.approx(1.0)
    assert sum(c.values()) == pytest.approx(1.0)
    assert x.att_class(c) == "ind"
    B = np.tril(np.ones((n, n)))
    B /= B.sum(1, keepdims=True)
    assert sum(x.probe_classes(B).values()) == pytest.approx(1.0)
    with pytest.raises(x.X19g2Error):
        x.probe_classes(np.eye(10))


def test_rule_table():
    one = {c: 0.0 for c in x.CLASSES}
    ind, prev = dict(one, ind=1.0), dict(one, prev=1.0)
    assert x.label(0.9, 0.0, 3.0, prev) == "copy suppression"
    assert x.label(0.9, 0.0, 1.0, ind) == "anti-induction"
    assert x.label(0.9, 0.0, 1.0, prev) == "negative copying"
    assert x.label(0.0, 0.9, 3.0, ind) == "induction (copying)"
    assert x.label(0.0, 0.9, 3.0, prev) == "copying"
    assert x.label(0.3, 0.2, 3.0, prev) == "neither (attends: prev)"     # S− not ≥ 2 S+
    assert x.label(0.24, 0.0, 3.0, prev).startswith("neither")
    assert x.ov_class(0.25, 0.125) == "suppressor"


def test_minus_plant_lowers_its_own_id_most():
    rng = np.random.default_rng(1)
    V, d = 400, 24
    W_U, gam = rng.normal(size=(V, d)), rng.uniform(0.5, 1.5, d)
    L = x.readout_matrix(W_U, gam)
    assert np.allclose(L @ np.ones(d), 0)                                  # centring
    ids = rng.integers(0, V, 50)
    W = x.minus_plant(L, ids, norm=2.0)
    assert np.allclose(np.linalg.norm(W, axis=1), 2.0)
    r = x.self_ranks(W @ L.T, ids)
    sm, sp = x.s_pm(r, V)
    assert sm >= 0.9 and sp == 0.0
    sm2, sp2 = x.s_pm(x.self_ranks(-W @ L.T, ids), V)
    assert sp2 >= 0.9 and sm2 == 0.0
    G = rng.normal(size=(50, d))
    sm3, sp3 = x.s_pm(x.self_ranks(G @ L.T, ids), V)
    assert sm3 < 0.25 and sp3 < 0.25


def test_gate_step_passes_on_good_plants_and_refuses_bad_null():
    r = {"plants": {"minus": {"S_minus": 1.0, "S_plus": 0.0}, "plus": {"S_minus": 0.0, "S_plus": 1.0},
                    "null": {"S_minus": 0.0, "S_plus": 0.0}, "pred": {"R": 8.0}, "even": {"R": 1.0}}}
    assert x.gate_step(r)["passes"]
    r["plants"]["null"]["S_minus"] = 0.02
    assert not x.gate_step(r)["passes"]


def test_heads_cover_layer_and_control():
    assert x.TARGET in x.HEADS and x.CONTROL in x.HEADS
    assert sum(h.startswith("L7H") for h in x.HEADS) == 16
    assert x.parse("L12H12") == (12, 12)


def test_probe_dup_position_is_the_earlier_copy():
    """#489 finding 4: the dup class reads i − 96, the same id's first occurrence on S2's [s, s] probe."""
    n = 2 * x.P_REP
    A = np.zeros((n, n))
    A[:x.P_REP + 1, 0] = 1.0
    for i in range(x.P_REP + 1, n):
        A[i, i - x.P_REP] = 1.0
    c = x.probe_classes(A)
    assert c["dup"] == pytest.approx(1.0) and x.att_class(c) == "dup"


def test_dup_beside_separates_token_from_context():
    from trackC_writeup import x19g2_dup as d
    base = np.arange(2 * 10).reshape(2, 10) + 100
    sp, perms = d.shuffled_probe(base, seed=0)
    rep = 5
    assert (np.sort(sp[:, rep:], axis=1) == np.sort(sp[:, :rep], axis=1)).all()
    p = perms[0]
    A = np.zeros((10, 10))
    for k in range(1, rep):
        A[rep + k, p[k]] = 1.0                       # a pure token-matcher
    dup, ctx, n = d.shuffled_masses(A, p)
    assert dup == pytest.approx(1.0) and d.label(dup, ctx) == "token"
    B = np.zeros((10, 10))
    for k in range(1, rep):
        B[rep + k, p[k - 1] + 1] = 1.0               # a pure context-matcher (induction-like)
    dup, ctx, _ = d.shuffled_masses(B, p)
    assert ctx > 0.5 and d.label(dup, ctx) == "context"
    ids = np.array([9, 1, 2, 3, 2, 4, 2])
    T = np.zeros((7, 7))
    T[6, 2] = 1.0                                    # id 2 at 2 follows 1; destination 6's id 2 follows 4
    m = d.text_masses(T, ids)
    assert m["diff_pred"] > 0 and m["n_diff"] >= 1
