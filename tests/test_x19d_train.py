"""X19d's trainer (`trackC_writeup/x19d_train.py`): the cores, the projection's known answer, the
penalty's gradient and the frozen λ rule. CPU; two NeoX-shaped layers of plain weights (the
session's `transformers` is a stub, `conftest.py`)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from trackC_writeup import x19d_train as t  # noqa: E402
from trackC_writeup.c9_u2 import head_cores  # noqa: E402


pytestmark = pytest.mark.deps  # torch

H, DH, D = 4, 12, 48


def tiny(dtype=torch.float32):
    g = torch.Generator().manual_seed(0)
    w = lambda *shape: torch.nn.Parameter(0.02 * torch.randn(*shape, generator=g, dtype=dtype))
    layer = lambda: NS(attention=NS(query_key_value=NS(weight=w(3 * H * DH, D)), dense=NS(weight=w(D, H * DH)),
                                    num_attention_heads=H, head_size=DH))
    return NS(gpt_neox=NS(layers=[layer(), layer()]))


def test_cores_are_c9s():
    layers = tiny().gpt_neox.layers
    assert len(layers) == 2
    for layer in layers:
        want = np.stack(head_cores(layer, "neox", 4))
        np.testing.assert_allclose(t.cores(layer)[2].detach().numpy(), want, rtol=1e-12, atol=1e-15)


def test_projection_removes_repulsion_and_keeps_q_and_k():
    m = tiny()
    qkv = [l.attention.query_key_value.weight.detach().clone() for l in m.gpt_neox.layers]
    before = np.asarray(t.shares(m))
    assert before.min() > 0.0
    stats = t.project(m)
    assert np.asarray(t.shares(m)).max() < 1e-9 and stats["removed_med"] > 0.0
    for l, q in zip(m.gpt_neox.layers, qkv):
        assert torch.equal(l.attention.query_key_value.weight, q)
    again = t.project(m)                                  # idempotent up to float32 rounding
    assert again["removed_max"] < 1e-5


def test_penalty_gradient_lowers_it():
    m = tiny(torch.float64)
    p = t.penalty(m)
    assert 0.0 < float(p) < 8.0
    p.backward()
    with torch.no_grad():
        for l in m.gpt_neox.layers:
            for w in (l.attention.query_key_value.weight, l.attention.dense.weight):
                assert torch.isfinite(w.grad).all()
                w -= 1e-4 * w.grad
    assert float(t.penalty(m)) < float(p)


def test_pick_lambda():
    base = {"lam": 0.0, "share_med": 0.4, "loss": 2.0}
    row = lambda lam, share, loss=2.0: {"lam": lam, "share_med": share, "loss": loss}
    assert t.pick_lambda([base, row(0.1, 0.3), row(1.0, 0.1), row(3.0, 0.05)]) == {"lam": 1.0, "met": True}
    assert t.pick_lambda([base, row(0.1, 0.3), row(1.0, 0.25), row(3.0, 0.1, 3.0)]) == {"lam": 1.0, "met": False}
    with pytest.raises(t.X19dRefused):
        t.pick_lambda([base, row(0.1, 0.1, 3.0)])
