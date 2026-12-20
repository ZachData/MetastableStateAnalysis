"""c8p_c_spec: the full-reorthogonalised Lanczos finds a planted spectrum's top K; profiles sum to 1 and place heads."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.deps

from trackC_writeup import c8p_c_spec as s


def test_lanczos_full_planted_top_k():
    rng = np.random.default_rng(0)
    n = 300
    eig = np.concatenate([[50.0, 20.0, 10.0, 8.0, 6.0], rng.uniform(-1, 1, n - 5)])
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = torch.tensor((q * eig) @ q.T, dtype=torch.float32)
    th, S, beta, Q = s.lanczos_full(lambda v: A @ v, n, 60, seed=1)
    top = np.sort(th)[::-1][:5]
    assert np.allclose(top, [50, 20, 10, 8, 6], rtol=1e-3)
    j = int(np.argmax(th))
    u = (torch.from_numpy(S[:, j].astype(np.float32)) @ Q).numpy()
    assert abs(abs(u @ q[:, 0]) - 1) < 1e-3                 # the top Ritz vector is the planted one
    assert abs(beta * S[-1, j]) / th[j] < 1e-3


def test_profile_sums_and_places_heads():
    names = ["gpt_neox.embed_in.weight", "gpt_neox.layers.0.attention.query_key_value.weight",
             "gpt_neox.layers.0.attention.query_key_value.bias", "gpt_neox.layers.0.attention.dense.weight",
             "gpt_neox.layers.0.attention.dense.bias", "gpt_neox.layers.0.mlp.dense_h_to_4h.weight",
             "gpt_neox.final_layer_norm.weight", "embed_out.weight"]
    H, hd, d = 2, 3, 6
    shapes = [(10, d), (3 * H * hd, d), (3 * H * hd,), (d, H * hd), (d,), (4 * d, d), (d,), (10, d)]
    n = sum(int(np.prod(x)) for x in shapes)
    u = np.random.default_rng(1).standard_normal(n).astype(np.float32)
    u /= np.linalg.norm(u)
    pr = s.profile(u, names, shapes, H)
    assert abs(sum(pr["blocks"].values()) - 1) < 1e-5
    # a vector on head 1's K rows only (layout heads × 3 × head_dim) lands on L0H1's K
    e = np.zeros(n, np.float32)
    off = 10 * d
    row = (1 * 3 + 1) * hd                                   # head 1, K
    e[off + row * d: off + (row + hd) * d] = 1
    e /= np.linalg.norm(e)
    pr = s.profile(e, names, shapes, H)
    assert pr["heads_qkvo"]["L0H1"][1] == pytest.approx(1.0)
    # O: dense's input columns of head 0
    e = np.zeros(n, np.float32)
    off = 10 * d + 3 * H * hd * d + 3 * H * hd
    W = np.zeros((d, H * hd), np.float32)
    W[:, :hd] = 1
    e[off:off + W.size] = W.ravel()
    e /= np.linalg.norm(e)
    assert s.profile(e, names, shapes, H)["heads_qkvo"]["L0H0"][3] == pytest.approx(1.0)
