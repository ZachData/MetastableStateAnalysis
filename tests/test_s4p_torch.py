"""S4′'s trainer pieces that need real torch (`trackS_subspace/s4p_train.py`)."""
import numpy as np
import pytest

from trackS_subspace import s4p_train as tr

pytestmark = pytest.mark.deps


def _hapax_brute(x):
    B, n = x.shape
    out = np.zeros((B, n - 1), bool)
    for b in range(B):
        seen = set()
        for j in range(n - 1):
            big = (int(x[b, j]), int(x[b, j + 1]))
            out[b, j] = big in seen
            seen.add(big)
    return out


def test_hapax_mask_matches_brute_force():
    torch = pytest.importorskip("torch")
    x = torch.tensor(np.random.default_rng(0).integers(0, 6, (4, 50)))
    assert (tr.hapax_mask(x).numpy() == _hapax_brute(x.numpy())).all()
    x = torch.tensor([[1, 2, 1, 2, 3], [1, 2, 3, 4, 5]])          # sequences do not share bigrams
    assert tr.hapax_mask(x).tolist() == [[False, False, True, False], [False] * 4]


def test_fwd_train_equals_toy_forward():
    torch = pytest.importorskip("torch")
    from trackS_subspace import s4
    w = s4.toy_init("R2", 3, "cpu")
    x = torch.tensor(np.random.default_rng(1).integers(0, 4999, (2, 64)))
    with torch.no_grad():
        a = s4.toy_forward(w, x)[2]
        b = tr.fwd_train(w, x)
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_tied_arm_aliases_one_block():
    torch = pytest.importorskip("torch")
    p = tr.init_params("Tt4", 0, "cpu")
    assert not any(k.startswith("blocks.1.") for k in p)
    w = tr.expand(p, "Tt4")
    assert sum(k.endswith(".attn.W_Q") for k in w) == 4 and w["blocks.3.attn.W_Q"] is p["blocks.0.attn.W_Q"]
