"""Library L′ (a) (`prompt_library/l2p.py`, design-L.md "L′ (a)"): prefix statistics from cumulative sums
equal the direct formula; the share's arithmetic recovers a planted share and can fail."""
import json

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


def test_known_gate_refuses_other_code_k_library_span_or_texts(tmp_path):
    meta = {"code": "aaa", "k": 1024, "library_hash": "L", "span_sha": "S", "prompts_hash": "P"}
    p = tmp_path / "known.json"
    p.write_text(json.dumps({"pass": True, **meta}))
    assert l2p.gate(p, meta)["pass"] is True
    for key, other in (("code", "bbb"), ("k", 8), ("library_hash", "M"), ("span_sha", "T"), ("prompts_hash", "Q")):
        assert l2p.gate(p, {**meta, key: other})["pass"] is False, key
    assert l2p.gate(tmp_path / "nope.json", meta)["pass"] is False
    p.write_text('{"pass": true, "code": "aaa"}')              # a known.json from before these fields: refused
    assert l2p.gate(p, meta)["pass"] is False


def _fake_recs(g, n_items=60):
    """Two tiny trajectories as `collect` would give them: (steps, items, states, prefixes)."""
    steps = [0, 1, 2, 3]
    out = {}
    for name, tk in (("pythia-70m", "neox"), ("dodecahedron-32m", "32m"), ("pythia-160m", "neox"),
                     ("pythia-410m", "neox"), ("gpt-2-small", "neox"), ("dodecahedron-67m", "67m")):
        pset = l2p.prefix_set_of([300, 200, 512, 400, 250, 480, 450])
        P = len(pset)
        base = np.array([0.8, 0.5, 0.3, 0.6])[:, None, None, None]          # a fall in the middle states
        short = (np.arange(P) < pset.index(512))[None, None, None, :] * 0.05  # shorter prefixes read higher
        rho = base + short + g.normal(0, 0.01, (4, n_items, 5, P))
        r = {"steps": steps, "prefix_set": pset, "seven_lengths": [300, 200, 512, 400, 250, 480, 450],
             "tokenizer": tk, "n_tokens": np.full((4, n_items), 512), "rho": rho, "rho_no0": rho - 0.01}
        if tk == "neox":
            bump = np.array([0.05, 0, 0, 0])[:, None, None]                       # the span reads higher at the first step only
            r["rho_span"], r["rho_no0_span"] = rho[..., pset.index(512)] + bump, rho[..., pset.index(512)] + bump
        out[name] = r
    return out


def test_reading_and_k4_run_on_fake_records():
    g = np.random.default_rng(0)
    recs = _fake_recs(g)
    u2 = {n: {"series": {"rho_mid": [0.8, 0.5, 0.3, 0.6], "rho_mid_no0": [0.8, 0.5, 0.3, 0.6]}} for n in recs}
    res = l2p.reading(recs, u2)
    for n, v in res.items():
        sL = l2p.t5c.mid_series(recs[n]["rho"][..., recs[n]["prefix_set"].index(512)])
        gap = np.asarray(u2[n]["series"]["rho_mid"]) - sL
        assert v["q1"]["G"] == pytest.approx(float(gap.max()), abs=1e-12)
        assert v["q1"]["t_star_step"] == recs[n]["steps"][int(np.argmax(gap))]
    q = res["pythia-70m"]["q2"]
    assert q["dd"] == pytest.approx(0.05, abs=0.01) and q["label"] == "length matters"
    assert res["dodecahedron-32m"]["q2"] is None
    assert "family_share_beside" in res["pythia-70m"]
    C = l2p.boot_counts(60, np.random.default_rng(1), 100)
    assert isinstance(l2p.k4(res, recs, C, u2)["pass"], bool)
