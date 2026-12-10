"""C8′ (s3d) (`trackC_writeup/c8ps3d_replay.py`): the Adam direction, the label, the masks."""
import numpy as np
import pytest

from trackC_writeup import c8ps3d_replay as r

pytestmark = pytest.mark.deps


def test_adam_direction_matches_torch_first_step():
    torch = pytest.importorskip("torch")
    p = torch.nn.Parameter(torch.zeros(5, dtype=torch.float64))
    opt = torch.optim.Adam([p], lr=1.0, betas=(0.9, 0.95), eps=1e-8)
    for g in (torch.tensor([1., -2, 3, 0.5, -1], dtype=torch.float64),
              torch.tensor([0.5, 1, -1, 2, 0.1], dtype=torch.float64)):
        p.grad = g
        opt.step()
    st = opt.state[p]
    d = r.adam_direction(st["exp_avg"].numpy(), st["exp_avg_sq"].numpy(), int(st["step"]))
    q = p.detach().clone()
    p.grad = torch.zeros(5, dtype=torch.float64)     # a zero gradient: the step is the state's own
    opt.step()
    assert np.allclose((p.detach() - q).numpy() / d, 0.9 * (1 - 0.9 ** 2) / (1 - 0.9 ** 3)
                       / np.sqrt(0.95 * (1 - 0.95 ** 2) / (1 - 0.95 ** 3)), rtol=1e-6)


def test_label():
    flat = [0.6] * 16
    assert r.label(0.8, 0.5, 0.3, flat)["label"] == "momentum-led, not recovering"
    up = [0.3] * 4 + [0.5] * 8 + [0.6] * 4
    assert r.label(0.8, 0.3, 0.3, up)["label"] == "momentum-led, recovering"
    assert r.label(0.4, 0.5, 0.3, up)["label"] == "not momentum-led"
    assert r.label(0.4, 0.3, 0.5, up)["label"] == "not momentum-led"
    with pytest.raises(r.C8ps3dRefused):
        r.label(0.8, 0.5, 0.3, flat[:-1])


def test_cos_and_masks():
    assert r.cos([1, 0], [1, 1]) == pytest.approx(2 ** -0.5)
    with pytest.raises(r.C8ps3dRefused):
        r.cos([0, 0], [1, 1])
    m, a = r._masks([("x.mlp.w", 2), ("x.attention.w", 3), ("embed", 1)])
    assert m.tolist() == [True, True, False, False, False, False]
    assert a.tolist() == [False, False, True, True, True, False]
