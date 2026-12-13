"""Library L′ (a) (`prompt_library/l2p.py`, design-L.md "L′ (a)"): prefix statistics from cumulative sums
equal the direct formula; the share's arithmetic recovers a planted share and can fail."""
import numpy as np
import pytest

pytestmark = pytest.mark.deps  # l2 imports t5c, transformers
from prompt_library import l2, l2p


def direct(X, n):
    """ρ and ρ⁻⁰ of the first n rows, as `l2.stats_torch` computes them on that prefix."""
    U = X[:n] / np.linalg.norm(X[:n], axis=1)[:, None]

    def mc(V):
        s = V.sum(0)
        m = V.shape[0]
        return float((s @ s - m) / (m * (m - 1)))
    return mc(U), mc(U[1:])


@pytest.mark.parametrize("seed", [0, 1])
def test_prefix_rho_is_the_direct_formula(seed):
    X = np.random.default_rng(seed).normal(size=(40, 6)) + 0.5
    X[0] *= 9
    ns = [3, 4, 17, 39, 40]
    r, r0 = l2p.prefix_rho_np(X, ns)
    for i, n in enumerate(ns):
        a, b = direct(X, n)
        assert abs(r[i] - a) < 1e-12 and abs(r0[i] - b) < 1e-12, n


def test_prefix_rho_torch_is_numpy():
    torch = pytest.importorskip("torch")
    g = np.random.default_rng(3)
    H = g.normal(size=(5, 30, 7)).astype(np.float32) + 0.3
    ns = [3, 10, 30]
    got = l2p.prefix_stats_torch(torch.from_numpy(H), ns)
    for s in range(5):
        r, r0 = l2p.prefix_rho_np(H[s].astype(np.float64), ns)
        assert np.max(np.abs(got["rho"][s] - r)) < 1e-12 and np.max(np.abs(got["rho_no0"][s] - r0)) < 1e-12


def test_prefix_rho_refuses_bad_lengths_and_zero_rows():
    X = np.random.default_rng(0).normal(size=(10, 4))
    for bad in ([2], [11]):
        with pytest.raises(l2p.L2pRefused):
            l2p.prefix_rho_np(X, bad)
    X[3] = 0.0
    with pytest.raises(l2p.L2pRefused):
        l2p.prefix_rho_np(X, [5])


def test_item_ns_caps_and_appends_the_span():
    assert l2p.item_ns([32, 512], 511, 300) == [32, 511, 300]
    assert l2p.item_ns([32, 512], 512, None) == [32, 512]


def test_prefix_set_has_grid_the_sevens_and_full():
    p = l2p.prefix_set_of([465, 242, 562, 446])
    assert p == sorted(set(p)) and 512 in p and 242 in p and 465 in p and set(l2p.GRID) <= set(p)
    assert max(p) == 512                                 # 562 is capped at 512


def test_span_of_counts_tokens_ending_inside_the_cut():
    assert l2p.span_of([3, 7, 10, 14], 10) == 3
    assert l2p.span_of([3, 7, 10, 14], 2) == 0


def _XYZ(share, G=0.10, n=400, s=0.02, s_d=0.005, seed=0):
    g = np.random.default_rng(seed)
    F = np.zeros((n, 3))
    F[:, 1] = 0.40 + g.normal(0, s, n)
    M = np.zeros((n, 3))
    M[:, 1] = F[:, 1] + share * G + g.normal(0, s_d, n)
    return F, M, l2p.mid_of(F) + G


def test_share_recovers_a_planted_share():
    C = l2p.boot_counts(400, np.random.default_rng(1), 400)
    for share, label in ((0.0, "text"), (0.5, "both"), (1.0, "length")):
        F, M, s7 = _XYZ(share)
        r = l2p.share_of(F, M, s7, C)
        assert abs(r["share"] - share) < 0.1 and r["label"] == label, (share, r)


def test_no_gap_to_explain():
    F, M, _ = _XYZ(0.5)
    C = l2p.boot_counts(400, np.random.default_rng(1), 400)
    r = l2p.share_of(F, M, l2p.mid_of(F) + 0.01, C)
    assert r["share"] is None and r["label"] == "no gap to explain"


def test_labels_at_their_edges():
    assert l2p.share_label(0.68, 0.9) == "length" and l2p.share_label(-0.1, 0.32) == "text"
    assert l2p.share_label(0.34, 0.66) == "both" and l2p.share_label(0.2, 0.6) == "not told apart"
    assert l2p.length_label(0.021, 0.05) == "length matters" and l2p.length_label(-0.05, -0.021) == "length matters"
    assert l2p.length_label(-0.01, 0.01) == "length does not matter"
    assert l2p.length_label(-0.03, 0.01) == "not told apart"


def test_planted_gate_passes_and_can_fail():
    C = l2p.boot_counts(300, np.random.default_rng(2), 300)
    ok = l2p.planted_gate(0.10, 0.02, 0.005, C, 300, 5)
    assert ok["pass"], ok
    bad = l2p.planted_gate(0.04, 0.02, 0.5, C, 300, 5)       # item noise 12× the gap: the label cannot hold
    assert not bad["pass"], bad


def test_known_gate_refuses_other_code(tmp_path):
    p = tmp_path / "known.json"
    p.write_text('{"pass": true, "code": "aaa"}')
    assert l2p.gate(p, "bbb")["pass"] is False and l2p.gate(p, "aaa")["pass"] is True
    assert l2p.gate(tmp_path / "nope.json", "aaa")["pass"] is False
