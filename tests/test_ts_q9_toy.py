"""tools/ts_q9_toy.py: the rescaling leaves the function unchanged, the onset and the comparison rules."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.deps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import ts_q9_toy as q  # noqa: E402

torch = pytest.importorskip("torch")


def test_rescaling_v_and_o_leaves_the_function_and_moves_only_the_imbalance():
    a, b = q.init(0, 1.0), q.init(0, 4.0)
    ids = q.batch(np.random.default_rng(0), 4)
    with torch.no_grad():
        la, _ = q.forward(a, ids)
        lb, _ = q.forward(b, ids)
    assert torch.allclose(la, lb, atol=1e-5)
    Pa, Pb = q.psi(a, 0, "ov")[0], q.psi(b, 0, "ov")[0]
    assert torch.linalg.norm(Pb - Pa) > torch.linalg.norm(Pa)
    assert torch.allclose(q.psi(a, 0, "qk")[0], q.psi(b, 0, "qk")[0])


def test_onset_needs_two_checks_and_compare_needs_complete_separation():
    bar = q.ONSET * np.log(q.V)
    c = [{"step": s, "loss": x} for s, x in ((0, bar + 1), (25, bar - 0.1), (50, bar + 0.1), (75, 0.1), (100, 0.1))]
    assert q.onset(c) == 75
    assert q.onset(c[:4]) is None
    assert q.compare([10, 20], [30, 40])["word"] == "faster"
    assert q.compare([30, 40], [10, 20])["word"] == "slower"
    assert q.compare([10, 35], [30, 40])["word"] == "not shown"
    assert q.compare([None, None], [30, 40])["word"] == "slower"
    assert q.compare([10, 20], [30, 40])["median_ratio"] == pytest.approx(35 / 15)


def test_every_condition_is_listed_once():
    names = [n for n, *_ in q.conditions()]
    assert len(names) == len(set(names)) == 2 * (3 * 5 + 5 + 5)


def test_a_run_that_diverges_after_onset_keeps_its_onset(monkeypatch):
    monkeypatch.setattr(q, "ONSET", 10.0)                     # every finite loss counts as formed
    monkeypatch.setattr(q, "EVERY", 1)
    real = q.second_loss
    n = {"k": 0}

    def loss(logits, ids):
        n["k"] += 1
        out = real(logits, ids)
        return out * float("nan") if n["k"] > 10 and torch.is_grad_enabled() else out

    monkeypatch.setattr(q, "second_loss", loss)
    r = q.train(0, 1.0, "sgd", 0.1, max_steps=200)
    assert r["diverged_at"] is not None and r["onset"] is not None
