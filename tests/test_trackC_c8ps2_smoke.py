"""C8′ (s2)'s statistics on real torch: closed forms on planted vectors, and the update unchanged
against `c4_train.step_once` on a tiny GPT-NeoX. Needs ``SMOKE_REAL_DEPS=1 pytest -m smoke``."""
import math

import numpy as np
import pytest

from trackC_writeup import c8ps2 as s2

pytestmark = pytest.mark.smoke

torch = pytest.importorskip("torch")


def test_stats_closed_forms():
    st = s2.Stats(["gpt_neox.layers.0.mlp.dense_h_to_4h.weight", "gpt_neox.embed_in.weight"])
    g1 = [torch.tensor([1.0, -2.0, 0.0]), torch.tensor([3.0])]
    st.take(g1, [x / 2 for x in g1], [torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0])], 8)
    g2 = [torch.tensor([-1.0, -2.0, 5.0]), torch.tensor([3.0])]
    half = [torch.tensor([0.0, -1.0, 2.0]), torch.tensor([1.0])]
    u2 = [torch.tensor([-1.0, 0.0, 0.0]), torch.tensor([0.0])]
    r = st.take(g2, half, u2, 8)
    a, b = np.array([-1, -2, 5, 3.0]), np.array([1, -2, 0, 3.0])
    assert r["c_g"] == pytest.approx(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    assert r["f"] == pytest.approx(1 / 3)            # coords nonzero in both: 0, 1, 3; flipped: 0
    assert r["c_u"] == pytest.approx(-1.0)
    assert r["g_norm"] == pytest.approx(np.linalg.norm(a))
    assert r["g_norm_group"]["B0"] == pytest.approx(math.sqrt(30)) and r["g_norm_group"]["E"] == pytest.approx(3)
    G1 = 2 * np.array([0, -1, 2, 1.0])
    G2 = 2 * (a - np.array([0, -1, 2, 1.0]))
    Gb2 = 0.5 * (G1 @ G1 + G2 @ G2)
    GB2 = a @ a
    G2e = (8 * GB2 - 4 * Gb2) / 4
    S = (Gb2 - GB2) / (1 / 4 - 1 / 8)
    assert r["G2_est"] == pytest.approx(G2e) and r["trS_est"] == pytest.approx(S)
    assert r["B_simple"] == pytest.approx(S / G2e)


def _tiny():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(vocab_size=50, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=32)
    return GPTNeoXForCausalLM(cfg)


def test_step_unchanged():
    from trackC_writeup import c4_train as ct
    m1, m2 = _tiny(), _tiny()
    m2.load_state_dict(m1.state_dict())
    o1, o2 = ct.make_opt(m1), ct.make_opt(m2)
    rows = torch.randint(0, 50, (4, 9))
    st = s2.Stats([n for n, _ in m2.named_parameters()])
    for _ in range(2):
        r1 = ct.step_once(m1, o1, rows, 1e-3, 4, amp=False)
        r2 = s2.step_stats(m2, m2, o2, rows, 1e-3, 4, st, amp=False)
        assert r1["loss"] == r2["loss"] and r1["grad_norm"] == r2["grad_norm"]
        assert r2["g_norm"] == pytest.approx(r2["grad_norm"], rel=1e-5)
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert torch.equal(p1, p2), n
    assert 0.5 < r2["c_g"] < 1.0                       # the same rows twice, after one update: close, not equal




def test_group_stats_match_whole_for_one_group():
    from trackC_writeup import c8ps2g as sg
    names = ["gpt_neox.layers.0.mlp.dense_h_to_4h.weight", "gpt_neox.layers.1.mlp.dense_h_to_4h.weight"]
    st = sg.GStats(names)
    g1 = [torch.tensor([1.0, -2.0]), torch.tensor([3.0])]
    st.take(g1, [x / 2 for x in g1], g1, 8)
    g2 = [torch.tensor([-1.0, -2.0]), torch.tensor([1.0])]
    r = st.take(g2, [x / 2 for x in g2], g2, 8)
    assert r["group"]["blocks"]["c_g"] == pytest.approx(r["c_g"]) and r["group"]["blocks"]["f"] == pytest.approx(r["f"])
    assert r["group"]["B0"]["c_g"] == pytest.approx((-1 + 4) / (math.sqrt(5) * math.sqrt(5)))
    assert r["group"]["B1"]["c_g"] == pytest.approx(1.0) and math.isnan(r["group"]["E"]["c_g"])


def test_slq_lanczos_recovers_a_planted_spectrum():
    from trackC_writeup import c8ps3 as s3
    eig = torch.tensor([50.0, 20.0, 5.0, 1.0, 0.0, -0.6, -4.0, -12.0])   # δ = 0.5: -0.6 counts, 0 does not
    op = lambda v: [eig * v[0]]
    al, be = s3.lanczos(op, [torch.zeros(8)], m=8)
    st = s3.slq_stats(al, be)
    assert st["top"] == pytest.approx(50.0, rel=1e-6) and st["bottom"] == pytest.approx(-12.0, rel=1e-6)
    # a Rademacher probe over 8 coordinates gives weight 1/8 to each eigenvalue
    assert st["N_neg"] == pytest.approx(3 / 8, abs=1e-6) and st["N_pos"] == pytest.approx(4 / 8, abs=1e-6)


def test_slq_fast_lanczos_matches_the_slow_one():
    from trackC_writeup import c8ps3 as s3
    from trackC_writeup import c8ps3s as s3s
    torch.manual_seed(1)
    Q, _ = torch.linalg.qr(torch.randn(12, 12))
    # δ·λ_top = 0.01 × 30 = 0.3: no planted eigenvalue within 0.2 of ±0.3. It once held −0.3, exactly
    # on the threshold, so ν₋ flipped (0.228 / 0.310) on rounding, by runner (smoke 2026-12-18).
    eig = torch.tensor([30.0, 9, 4, 2, 1, 0.5, 0, 0, -0.6, -1, -3, -7])
    A = Q @ torch.diag(eig) @ Q.T
    op = lambda v: [(A @ v[0].reshape(-1)).reshape(3, 4)]
    a1, b1 = s3.lanczos(op, [torch.zeros(3, 4)], m=12)
    a2, b2 = s3s.lanczos(op, [torch.zeros(3, 4)], m=12)
    st1, st2 = s3.slq_stats(a1, b1), s3.slq_stats(a2, b2)
    assert st2["top"] == pytest.approx(30.0, rel=1e-4) and st2["bottom"] == pytest.approx(-7.0, rel=1e-4)
    assert st2["nu_neg"] == pytest.approx(st1["nu_neg"], abs=1e-4)
