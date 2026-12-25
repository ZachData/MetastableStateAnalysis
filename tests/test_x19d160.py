"""X19d at 160m: the schedule, the reading rule, its planted gates and the sham's projection (CPU)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
import torch  # noqa: E402

from trackC_writeup import x19d160 as x  # noqa: E402

pytestmark = pytest.mark.deps
SEEDS = [3.00, 3.01, 3.02, 2.99, 3.005, 3.015, 2.995, 3.01, 3.0, 3.008]      # range 0.03


def test_the_schedule_is_160ms():
    assert x.lr160(0) == 0 and x.lr160(1430) == pytest.approx(6e-4)
    assert x.lr160(143000) == pytest.approx(6e-5)
    assert len(x.SAVE_STEPS) == 26 and x.SAVE_STEPS[-1] == 2000


def test_every_reading_is_reachable():
    r = lambda pi, pir: x.r1(3.0, pi, pir, 3.0, SEEDS)["label"]               # noqa: E731
    assert r(3.02, 3.02) == "no cost larger than the bar"
    assert r(3.20, 3.01) == "costs, and more than the rotated constraint"
    assert r(3.20, 3.19) == "costs, as a constraint of that size does"
    assert r(3.05, 3.025) == "costs, not separated from the sham"
    assert r(3.05, 3.20) == "sham harder: no reading"
    assert x.r1(3.2, 3.3, 3.3, 3.0, SEEDS)["bar"] == pytest.approx(0.2)       # a harness gap widens the bar
    assert [x.onset_word(a, 1000) for a in (1000, 1250, 768, None)] == ["same step", "later", "earlier",
                                                                        "not formed by 2000"]


def test_the_planted_gates():
    assert x.loader_null(3.0001, 3.0)["pass"]
    assert not x.loader_null(3.01, 3.0)["pass"]                               # another row set or precision
    assert x.effect_gate(3.5, 3.4, 3.0, SEEDS)["pass"]
    assert not x.effect_gate(3.01, 3.4, 3.0, SEEDS)["pass"]


def test_the_sham_projects_the_rotated_core_and_the_rotations_have_det_one():
    rng = np.random.default_rng(0)
    for n in (6, 64):
        assert np.linalg.det(x.draw_rotation(rng, n)) == pytest.approx(1.0)

    d, H, dh = 24, 3, 8

    class Attn:
        def __init__(self):
            self.num_attention_heads = H
            self.query_key_value = torch.nn.Linear(d, 3 * H * dh, bias=False).double()
            self.dense = torch.nn.Linear(H * dh, d, bias=False).double()

    class Layer:
        def __init__(self):
            self.attention = Attn()

    class Model:
        def __init__(self):
            self.gpt_neox = type("G", (), {"layers": [Layer()]})()

    torch.manual_seed(0)
    m = Model()
    R = [torch.from_numpy(np.stack([x.draw_rotation(np.random.default_rng([1, h]), dh) for h in range(H)]))]
    before = x.x19d.cores(m.gpt_neox.layers[0])[2].clone()
    info = x.project_rotated(m, R)
    after = x.x19d.cores(m.gpt_neox.layers[0])[2]
    M = R[0] @ after
    assert torch.linalg.eigvalsh((M + M.mT) / 2).min() > -1e-8
    assert info["removed_med"] > 0
    assert torch.allclose(after - before, R[0].mT @ x._negative_part(R[0] @ before), atol=1e-10)
    assert x.removal(m, R) < 1e-8


def test_a_record_from_another_step_function_is_refused():
    x.require_same_code({"code": x.CODE, "deps": x.DEPS}, "here")
    for rec in ({"code": x.CODE}, {"code": x.CODE, "deps": {**x.DEPS, "c4_train": "0" * 12}},
                {"code": "0" * 12, "deps": x.DEPS}):
        with pytest.raises(x.X19d160Refused):
            x.require_same_code(rec, "there")


def test_the_held_loss_is_c4s_mean_at_any_batch(monkeypatch):
    import torch

    class Fake:
        def __call__(self, input_ids):
            g = torch.Generator().manual_seed(0)
            table = torch.randn(32, 32, generator=g)
            return type("O", (), {"logits": table[input_ids]})

    rows = np.random.default_rng(0).integers(0, 32, (6, 9))
    monkeypatch.setattr(x.ct, "HELD_OUT", (0, 6))
    want = x.ct.held_loss(Fake(), rows, "cpu")
    for b in (1, 2, 4):
        assert x.held_loss(Fake(), rows, "cpu", b) == pytest.approx(want, rel=1e-6)
