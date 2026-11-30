"""C8 U4 (`trackC_writeup/c8_stats_rules.py`, `c8_stats`): the tables, the bigram KL against a dense
computation, and rule (v)'s cells (CPU)."""
import numpy as np
import pytest

from trackC_writeup import c8_stats_rules as sr

pytestmark = pytest.mark.deps  # c8_stats imports torch for the KL; the rules import a1a


def _tables():
    from trackC_writeup import c8_stats as cs
    rows = np.array([[0, 1, 2, 1, 2], [2, 1, 0, 0, 1]], dtype=np.uint16)
    return cs, cs.build_tables(rows, 4)


def test_tables_match_counts():
    cs, T = _tables()
    assert T["unigram"] == pytest.approx(np.array([2, 4, 2, 0]) / 8)
    # pairs: 0→1, 1→2, 2→1, 1→2, 2→1, 1→0, 0→0, 0→1
    B = np.zeros((4, 4))
    for x in range(4):
        for j in range(T["indptr"][x], T["indptr"][x + 1]):
            B[x, T["cols"][j]] = T["probs"][j]
    want = np.array([[1 / 3, 2 / 3, 0, 0], [1 / 3, 0, 2 / 3, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
    assert B == pytest.approx(want, abs=1e-7)


def test_bigram_kl_against_dense():
    torch = pytest.importorskip("torch")
    cs, T = _tables()
    g = torch.Generator().manual_seed(0)
    logp = torch.log_softmax(torch.randn(5, 4, generator=g, dtype=torch.float64), -1)
    x = np.array([0, 1, 2, 3, 1])
    got = cs.kl_bigram_rows(logp, x, T, torch, "cpu").numpy()
    for i, xi in enumerate(x):
        lo, hi = T["indptr"][xi], T["indptr"][xi + 1]
        if hi == lo:
            assert np.isnan(got[i])
            continue
        b = T["probs"][lo:hi].astype(np.float64)
        lp = logp[i].numpy()[T["cols"][lo:hi]]
        assert got[i] == pytest.approx(float(np.sum(b * (np.log(b) - lp))), rel=1e-6)


def test_kl_unigram_zero_at_u():
    u = np.array([0.5, 0.25, 0.25, 0.0])
    lp = np.log(np.array([[0.5, 0.25, 0.25, 1e-30], [0.25, 0.25, 0.25, 0.25]]))
    k = sr.kl_unigram(lp, u)
    assert k[0] == pytest.approx(0.0, abs=1e-12) and k[1] > 0


ST = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]


def _ser(f):
    return {s: f(s) for s in ST}


def test_cell_held_and_broken():
    er = _ser(lambda s: abs(s - 8) + 1.0)                 # trough at 8
    ku = _ser(lambda s: abs(s - 8) * 0.1 + (0.5 if s >= 36 else 0))   # min at 8, rises in the window
    kb = _ser(lambda s: 3.0 - (0.5 if s >= 36 else 0))
    c = sr.cell(ku, kb, er, ST, (28, 48), "F1")
    assert c["t_c"] == 8 and c["V-a"] and c["V-b"] and c["label"] == "held"
    c2 = sr.cell(_ser(lambda s: abs(s - 24) * 0.1), kb, er, ST, (28, 48), "F1")   # KU's min far from t_c
    assert not c2["V-a"] and c2["label"] == "broken"
    assert sr.lean({"t": {"F1": c, "Fh": c}}) == "held"
    assert sr.lean({"t": {"F1": c, "Fh": c2}}) == "broken"


def test_branch_states_after_256():
    assert sr.before([256, 257, 258, 260, 264, 272], 264, "BP") == [257, 258, 260, 264]
    with pytest.raises(sr.C8StatsRuleRefused):
        sr.before([256], 256, "BP")
