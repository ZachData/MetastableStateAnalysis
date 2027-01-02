"""trackC_writeup/x22_stagec.py: the two init edits, the invariants and the fall count, on x19t's untrained H8.
Needs the real torch/transformers: ``SMOKE_REAL_DEPS=1 pytest -m smoke``."""
import numpy as np
import pytest

from trackC_writeup import x22_stagec as s

pytestmark = pytest.mark.smoke

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


def ov_maps(model):
    return [(parts[3] @ parts[2]).numpy() for parts in
            (s.parts(q, o, h, dh, d) for _, h, q, o, dh, d in s.heads_of(model))]


def build():
    model = s.x19t.build(s.x19t.cfg("H8"), 1)
    if not hasattr(model.config, "num_attention_heads"):
        pytest.skip("no head count on this transformers' config")
    return model.eval()


@pytest.mark.parametrize("kind", ["sym", "anti"])
def test_the_edit_adds_the_asked_part_at_the_asked_size(kind):
    plain, model = build(), build()
    s.edit(model, kind, 2.0)
    for M0, M1 in zip(ov_maps(plain), ov_maps(model)):
        add = M1 - M0
        size = np.linalg.norm(add)
        assert size == pytest.approx(2.0 * np.linalg.norm(M0), rel=1e-4)
        if kind == "sym":
            assert np.linalg.norm(add - add.T) < 1e-4 * size
            assert np.linalg.eigvalsh((add + add.T) / 2).max() < 1e-5 * size
        else:
            assert np.linalg.norm(add + add.T) < 1e-4 * size


def test_invariants_ignore_a_head_basis_change():
    model, turned = build(), build()
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for _, h, q, o, dh, d in s.heads_of(turned):
            R = torch.from_numpy(np.linalg.qr(rng.standard_normal((dh, dh)))[0]).to(q.dtype)
            rows = slice(h * 3 * dh + 2 * dh, h * 3 * dh + 3 * dh)
            q[rows] = R.T @ q[rows]
            o[:, h * dh:(h + 1) * dh] = o[:, h * dh:(h + 1) * dh] @ R
    a, b = s.invariants(model), s.invariants(turned)
    for k in a:
        assert np.allclose(a[k], b[k], atol=1e-4), k


def test_energy_matches_the_repo_and_the_hook_is_removed():
    from core.metrics import interaction_energies_batched
    model = build()
    x = torch.randint(0, 100, (2, 16))
    states = s.states(model, x)
    assert len(states) == 5
    U = states[2][0].detach().double().numpy()
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    assert float(s.energy(states[2])[0]) == pytest.approx(interaction_energies_batched(U @ U.T, [1.0])[1.0], rel=1e-9)
    assert not model.gpt_neox.final_layer_norm._forward_pre_hooks


def test_words():
    assert s.word([5, 5, 5, 5], [1, 1, 1, 1], 1) == "more"
    assert s.word([1, 1, 1, 1], [5, 5, 5, 1], 1) == "less"
    assert s.word([1, 1, 1, 9], [1, 1, 1, 1], 1) == "same"
    assert s.word([9, 9, -9, 1], [1, 1, 1, 1], 1) == "mixed"
